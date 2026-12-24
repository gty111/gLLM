"""Paged sparse attention and compressed index-cache updates on GPU."""

import warnings

import torch
import triton
import triton.language as tl

from gllm.layers.ops.fp8_e4m3 import E4M3_HALF_SCALE, e4m3_to_half


@triton.jit
def _compress_index(
    K,
    Table,
    Pos,
    Req,
    Norm,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    TS: tl.constexpr,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    DIM: tl.constexpr,
    ROT: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Cache arenas exceed 4 GB; widen physical page IDs before stride products.
    token = tl.program_id(0)
    position = tl.load(Pos + token)
    if (position + 1) % RATIO == 0:
        request = tl.load(Req + token)
        first = position + 1 - RATIO
        d = tl.arange(0, BLOCK)
        pooled = tl.full((BLOCK,), 0, tl.float32)
        for offset in range(RATIO):
            logical = first + offset
            page = tl.load(Table + request * TS + logical // PAGE).to(tl.int64)
            pooled += tl.load(
                K + page * KS0 + (logical % PAGE) * KS1 + d, d < DIM, 0
            ).to(tl.float32)
        pooled = (pooled / RATIO).to(K.dtype.element_ty).to(tl.float32)
        inv = tl.rsqrt(tl.sum(pooled * pooled, 0) / DIM + EPS)
        weight = tl.load(Norm + d, d < DIM, 0).to(tl.float32)
        normed = (pooled * inv * (weight + 1)).to(K.dtype.element_ty).to(tl.float32)
        # Rotate the normalized pooled key with the first token's frequency pairs.
        page = tl.load(Table + request * TS + first // PAGE).to(tl.int64)
        base = K + page * KS0 + (first % PAGE) * KS1
        paired = tl.where(d < ROT // 2, d + ROT // 2, d - ROT // 2)
        other = tl.full((BLOCK,), 0, tl.float32)
        # Recompute the paired normalization without a cross-warp gather.
        for offset in range(RATIO):
            logical = first + offset
            source_page = tl.load(Table + request * TS + logical // PAGE).to(tl.int64)
            other += tl.load(
                K + source_page * KS0 + (logical % PAGE) * KS1 + paired, d < ROT, 0
            ).to(tl.float32)
        other = (other / RATIO).to(K.dtype.element_ty).to(tl.float32)
        other_w = tl.load(Norm + paired, d < ROT, 0).to(tl.float32)
        other = (other * inv * (other_w + 1)).to(K.dtype.element_ty).to(tl.float32)
        cos = tl.load(base + 2 * DIM + d % (ROT // 2), d < ROT, 0).to(tl.float32)
        sin = tl.load(base + 2 * DIM + ROT // 2 + d % (ROT // 2), d < ROT, 0).to(
            tl.float32
        )
        rotated = normed * cos + tl.where(d < ROT // 2, -other, other) * sin
        tl.store(base + DIM + d, tl.where(d < ROT, rotated, normed), d < DIM)


@triton.jit
def _index_scores(
    Q,
    K,
    Table,
    Pos,
    Requests,
    Scores,
    Lengths,
    Offsets,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    TS: tl.constexpr,
    NB: tl.constexpr,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BD: tl.constexpr,
    BB: tl.constexpr,
    USE_DOT: tl.constexpr = False,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    blocks = tile * BB + tl.arange(0, BB)
    d = tl.arange(0, BD)
    visible = (tl.load(Pos + row) + 1) // RATIO
    if tile == 0:
        # Publish mutable GPU row lengths in the scoring launch. Graph replay
        # can select every block directly when this prefix fits the budget.
        tl.store(Lengths + row, tl.minimum(tl.maximum(visible, 0), NB))
        tl.store(Offsets + row, 0)
    valid = (blocks < NB) & (blocks < visible)
    score = tl.full((BB,), -float("inf"), tl.float32)
    # A full-range graph must retain its score shape as contexts grow, but
    # tiles beyond this row's visible prefix need no key loads or dot products.
    if tile * BB < visible:
        request = tl.load(Requests + row)
        logical = blocks * RATIO
        page = tl.load(Table + request * TS + logical // PAGE, valid, 0).to(tl.int64)
        keys = tl.load(
            K
            + page[:, None] * KS0
            + (logical % PAGE)[:, None] * KS1
            + DIM
            + d[None, :],
            valid[:, None] & (d[None, :] < DIM),
            0,
        )
        if USE_DOT:
            heads = tl.arange(0, 16)
            query = tl.load(
                Q + row * Q0 + heads[:, None] * Q1 + d[None, :],
                (heads[:, None] < HEADS) & (d[None, :] < DIM),
                0,
            )
            dots = tl.dot(query, tl.trans(keys))
            score = tl.sum(tl.maximum(dots, 0), 0)
        else:
            keys = keys.to(tl.float32)
            score = tl.full((BB,), 0, tl.float32)
            for head in range(HEADS):
                query = tl.load(Q + row * Q0 + head * Q1 + d, d < DIM, 0).to(tl.float32)
                score += tl.maximum(tl.sum(keys * query[None, :], 1), 0)
        score *= DIM**-0.5
    tl.store(
        Scores + row * NB + blocks, tl.where(valid, score, -float("inf")), blocks < NB
    )


@triton.jit
def _index_scores_prefill(
    Q,
    K,
    Table,
    Pos,
    QueryStart,
    Scores,
    Lengths,
    Offsets,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    TS: tl.constexpr,
    NB: tl.constexpr,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BD: tl.constexpr,
    ROWS: tl.constexpr,
    BB: tl.constexpr,
    TILES: tl.constexpr,
):
    """Score a request's query rows in tiles that share every key load.

    A program owns ``ROWS`` consecutive rows of one request and ``TILES``
    block tiles; each key tile is loaded once and multiplied against all
    rows' heads together. Only columns below a row's visible prefix are
    written; top-k reads each row up to its published length.
    """
    request, row_tile, column_tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(QueryStart + request)
    end = tl.load(QueryStart + request + 1)
    first = start + row_tile * ROWS
    if first >= end:
        return
    rows = first + tl.arange(0, ROWS)
    live = rows < end
    visible = tl.minimum(tl.maximum((tl.load(Pos + rows, live, 0) + 1) // RATIO, 0), NB)
    if column_tile == 0:
        tl.store(Lengths + rows, visible, live)
        tl.store(Offsets + rows, 0, live)
    widest = tl.max(tl.where(live, visible, 0), 0)
    begin = column_tile * TILES
    if begin * BB >= widest:
        return
    HP: tl.constexpr = triton.next_power_of_2(HEADS)
    d = tl.arange(0, BD)
    m = tl.arange(0, ROWS * HP)
    q_rows = first + m // HP
    heads = m % HP
    query = tl.load(
        Q + q_rows[None, :] * Q0 + heads[None, :] * Q1 + d[:, None],
        (heads[None, :] < HEADS) & (q_rows[None, :] < end) & (d[:, None] < DIM),
        0,
    )
    blocks0 = tl.arange(0, BB)
    for tile in range(begin, tl.minimum(begin + TILES, tl.cdiv(widest, BB))):
        blocks = tile * BB + blocks0
        valid = blocks < widest
        logical = blocks * RATIO
        page = tl.load(Table + request * TS + logical // PAGE, valid, 0).to(tl.int64)
        keys = tl.load(
            K + page[:, None] * KS0 + (logical % PAGE)[:, None] * KS1 + DIM + d[None, :],
            valid[:, None] & (d[None, :] < DIM),
            0,
        )
        dots = tl.dot(keys, query)
        score = tl.sum(tl.reshape(tl.maximum(dots, 0), (BB, ROWS, HP)), 2) * DIM**-0.5
        tl.store(
            Scores + rows[None, :] * NB + blocks[:, None],
            score,
            live[None, :] & (blocks[:, None] < visible[None, :]),
        )


@triton.jit
def _paged_sparse(
    Q,
    K,
    V,
    Table,
    Indices,
    Requests,
    O,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    TS: tl.constexpr,
    NI: tl.constexpr,
    PAGE: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BD: tl.constexpr,
    BS: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    request = tl.load(Requests + row)
    d = tl.arange(0, BD)
    s = tl.arange(0, BS)
    query = tl.load(Q + row * Q0 + head * Q1 + d, d < DIM, 0).to(tl.float32)
    maximum = tl.full((), -1.0e30, tl.float32)
    denominator = tl.full((), 0, tl.float32)
    accumulator = tl.full((BD,), 0, tl.float32)
    for tile in range(triton.cdiv(NI, BS)):
        ordinal = tile * BS + s
        logical = tl.load(Indices + row * NI + ordinal, ordinal < NI, -1)
        valid = (ordinal < NI) & (logical >= 0)
        page = tl.load(Table + request * TS + logical // PAGE, valid, 0).to(tl.int64)
        offsets = (
            page[:, None] * KS0
            + (logical % PAGE)[:, None] * KS1
            + (head // GROUP) * KS2
            + d[None, :]
        )
        keys = tl.load(K + offsets, valid[:, None] & (d[None, :] < DIM), 0).to(
            tl.float32
        )
        values = tl.load(V + offsets, valid[:, None] & (d[None, :] < DIM), 0).to(
            tl.float32
        )
        scores = tl.where(valid, tl.sum(keys * query[None, :], 1) * SCALE, -1.0e30)
        updated = tl.maximum(maximum, tl.max(scores, 0))
        alpha = tl.exp(maximum - updated)
        probabilities = tl.where(valid, tl.exp(scores - updated), 0)
        denominator = denominator * alpha + tl.sum(probabilities, 0)
        accumulator = accumulator * alpha + tl.sum(probabilities[:, None] * values, 0)
        maximum = updated
    tl.store(
        O + row * Q0 + head * Q1 + d,
        accumulator / tl.maximum(denominator, 1.0e-20),
        d < DIM,
    )


def update_compressed_index(
    cache, table, positions, requests, norm, *, page_size, ratio, rotary_dim, eps
):
    dim = norm.numel()
    _compress_index[(positions.numel(),)](
        cache,
        table,
        positions,
        requests,
        norm,
        cache.stride(0),
        cache.stride(1),
        table.stride(0),
        page_size,
        ratio,
        dim,
        rotary_dim,
        eps,
        triton.next_power_of_2(dim),
    )


@triton.jit(do_not_specialize=["ROWS"])
def _paged_gqa(
    Q,
    K,
    V,
    Table,
    IndicesOrPositions,
    Requests,
    O,
    Partial,
    Max,
    Den,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    V2: tl.constexpr,
    TS: tl.constexpr,
    ROWS,
    HEADS: tl.constexpr,
    NI: tl.constexpr,
    PAGE: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    SCALE: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DIRECT_PREFIX: tl.constexpr = False,
    K_SCALE=1.0,
    V_SCALE=1.0,
    FP8: tl.constexpr = False,
    STAGED_FP8: tl.constexpr = False,
):
    row, kv_head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    h = kv_head * GROUP + tl.arange(0, BM)
    d = tl.arange(0, DIM)
    n = tl.arange(0, BN)
    request = tl.load(Requests + row)
    if STAGED_FP8:
        page_base = tl.load(Table + request)
    q = tl.load(
        Q + row * Q0 + h[:, None] * Q1 + d[None, :],
        tl.arange(0, BM)[:, None] < GROUP,
        0,
    )
    maximum = tl.full((BM,), -1.0e30, tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    accumulator = tl.full((BM, DIM), 0, tl.float32)
    tiles = triton.cdiv(NI, BN)
    if DIRECT_PREFIX:
        position = tl.load(IndicesOrPositions + row).to(tl.int32)
        row_length = tl.minimum(tl.maximum(position + 1, 0), NI)
        tiles = tl.cdiv(row_length, BN)
    for tile in range(split, tiles, SPLITS):
        ordinal = tile * BN + n
        if DIRECT_PREFIX:
            logical = ordinal
            valid = ordinal < row_length
        else:
            logical = tl.load(IndicesOrPositions + row * NI + ordinal, ordinal < NI, -1)
            valid = (ordinal < NI) & (logical >= 0)
        # Every tile in a direct prefix has visible K/V; sparse selections
        # can contain entire padding tiles before the open block's tail.
        if DIRECT_PREFIX or tl.max(logical) >= 0:
            logical_page = tl.maximum(logical, 0) // PAGE
            if STAGED_FP8:
                page = (page_base + logical_page).to(tl.int64)
            else:
                page = tl.load(Table + request * TS + logical_page, valid, 0).to(tl.int64)
            offset = tl.maximum(logical, 0) % PAGE
            k = tl.load(
                K
                + page[None, :] * K0
                + offset[None, :] * K1
                + kv_head * K2
                + d[:, None],
                valid[None, :],
                0,
            )
            v = tl.load(
                V
                + page[:, None] * V0
                + offset[:, None] * V1
                + kv_head * V2
                + d[None, :],
                valid[:, None],
                0,
            )
            if FP8:
                # K_SCALE / V_SCALE carry the cache scales and the decode's 256.
                k = e4m3_to_half(k).to(q.dtype)
                v = e4m3_to_half(v).to(q.dtype)
            scores = tl.dot(q, k) * (SCALE * 1.4426950408889634)
            if FP8 or STAGED_FP8:
                scores = scores * K_SCALE
            scores = tl.where(valid[None, :], scores, -1.0e30)
            updated = tl.maximum(maximum, tl.max(scores, 1))
            alpha = tl.exp2(maximum - updated)
            probability = tl.where(
                valid[None, :], tl.exp2(scores - updated[:, None]), 0
            )
            accumulator = tl.dot(
                probability.to(v.dtype), v, accumulator * alpha[:, None]
            )
            denominator = denominator * alpha + tl.sum(probability, 1)
            maximum = updated
    if FP8 or STAGED_FP8:
        accumulator = accumulator * V_SCALE
    if SPLITS == 1:
        tl.store(
            O + row * Q0 + h[:, None] * Q1 + d[None, :],
            accumulator / tl.maximum(denominator[:, None], 1.0e-20),
            tl.arange(0, BM)[:, None] < GROUP,
        )
    else:
        head_row = (split * ROWS + row) * HEADS + h
        tl.store(
            Partial + head_row[:, None] * DIM + d[None, :],
            accumulator,
            tl.arange(0, BM)[:, None] < GROUP,
        )
        tl.store(Max + head_row, maximum, tl.arange(0, BM) < GROUP)
        tl.store(Den + head_row, denominator, tl.arange(0, BM) < GROUP)


@triton.jit(do_not_specialize=["ROWS"])
def _merge_gqa(
    Partial,
    Max,
    Den,
    O,
    ROWS,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    BS: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    s = tl.arange(0, BS)
    d = tl.arange(0, DIM)
    offset = (s * ROWS + row) * HEADS + head
    maximum = tl.load(Max + offset, s < SPLITS, -1.0e30)
    weight = tl.exp2(maximum - tl.max(maximum, 0))
    denominator = tl.load(Den + offset, s < SPLITS, 0)
    values = tl.load(
        Partial + offset[:, None] * DIM + d[None, :], s[:, None] < SPLITS, 0
    )
    total = tl.sum(denominator * weight, 0)
    output = tl.sum(values * weight[:, None], 0) / tl.maximum(total, 1.0e-20)
    tl.store(O + (row * HEADS + head) * DIM + d, output)


@triton.jit
def _expand_selected_blocks(
    Chosen,
    Positions,
    Output,
    COUNT: tl.constexpr,
    RATIO: tl.constexpr,
    WIDTH: tl.constexpr,
    B: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    column = tile * B + tl.arange(0, B)
    selected = column < COUNT * RATIO
    ordinal = column // RATIO
    chosen = tl.load(Chosen + row * COUNT + ordinal, selected, -1)
    position = tl.load(Positions + row)
    tail = ((position + 1) // RATIO) * RATIO + column - COUNT * RATIO
    logical = tl.where(selected, chosen * RATIO + column % RATIO, tail)
    valid = tl.where(selected, chosen >= 0, tail <= position)
    tl.store(
        Output + row * WIDTH + column, tl.where(valid, logical, -1), column < WIDTH
    )


@triton.jit
def _select_visible_tokens(Pos, Out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ids = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    position = tl.load(Pos + row)
    tl.store(Out + row * WIDTH + ids, tl.where(ids <= position, ids, -1), ids < WIDTH)


_WINDOWED_TOPK = {}


def _windowed_topk(count, max_blocks):
    """FlashInfer's windowed varlen top-k for ``count`` of ``max_blocks``.

    Available on SM100 for 512/1024/2048 selected blocks. Its engines are
    compiled for every width bucket on first use (an eager prefill), so no
    later request compiles. Returns ``None`` when unsupported.
    """
    key = (count, max_blocks)
    if key not in _WINDOWED_TOPK:
        run = None
        if (
            count in (512, 1024, 2048)
            and max_blocks > count
            and torch.cuda.get_device_capability()[0] == 10
        ):
            try:
                from flashinfer.topk_varlen.kernels.gvr2_topk_host import (
                    run_varlen,
                    warmup_prefill,
                )

                warmup_prefill(top_k=count, max_cols=max_blocks)
                run = run_varlen
            except (ImportError, RuntimeError) as exc:
                warnings.warn(f"windowed top-k unavailable, using ragged top-k: {exc}")
        _WINDOWED_TOPK[key] = run
    return _WINDOWED_TOPK[key]


def selection_extent(max_context, search_context, *, page_size, ratio, budget):
    """``(context, count)`` scanned and selected by :func:`select_paged_query`.

    Allocated page-table width bounds every GPU-patched position. It is
    bucketed to keep the eager kernel cache small. Captured graphs use the
    full range; their query positions may grow without changing the replay
    signature. ``count`` is the number of blocks selected per query.
    """
    context = (
        max_context
        if search_context is None
        else min(max_context, triton.next_power_of_2(max(page_size, search_context)))
    )
    return context, min(budget // ratio, max(1, triton.cdiv(context, ratio)))


# Selection scores are fp32 ``[rows, blocks]``; a step whose rows and context
# would need more than this scores in row slices.
_SCORES_BYTES = 512 << 20


def _choose_blocks(
    query, cache, table, positions, requests, prefill_layout,
    *, blocks, count, max_context, page_size, ratio, windowed_rows,
):
    """The ``count`` top-scoring visible blocks of each query row.

    ``windowed_rows``: the step has rows enough for the windowed top-k.
    """
    scores = torch.empty(
        query.shape[0], blocks, device=query.device, dtype=torch.float32
    )
    # The prefill scorer publishes lengths only for rows inside a request;
    # padding rows past the last request select nothing.
    lengths = (torch.zeros if prefill_layout is not None else torch.empty)(
        query.shape[0], device=query.device, dtype=torch.int32
    )
    offsets = torch.zeros_like(lengths) if prefill_layout is not None else torch.empty_like(lengths)
    use_dot = (
        query.dtype in (torch.bfloat16, torch.float16)
        and query.shape[0] >= 8
        and query.dtype == cache.dtype
        and query.shape[1] <= 16
        and query.shape[2] >= 16
    )
    if use_dot and prefill_layout is not None:
        # Ragged prefill: rows of one request share key tiles.
        query_start, max_query_len = prefill_layout
        rows_per_tile, block_tile, tiles = 64, 64, 16
        _index_scores_prefill[
            (
                query_start.shape[0] - 1,
                triton.cdiv(max_query_len, rows_per_tile),
                triton.cdiv(blocks, block_tile * tiles),
            )
        ](
            query,
            cache,
            table,
            positions,
            query_start,
            scores,
            lengths,
            offsets,
            query.stride(0),
            query.stride(1),
            cache.stride(0),
            cache.stride(1),
            table.stride(0),
            blocks,
            page_size,
            ratio,
            query.shape[1],
            query.shape[2],
            triton.next_power_of_2(query.shape[2]),
            rows_per_tile,
            block_tile,
            tiles,
            num_warps=4,
            num_stages=2,
        )
    else:
        tile = 64 if use_dot else 16
        _index_scores[(query.shape[0], triton.cdiv(blocks, tile))](
            query,
            cache,
            table,
            positions,
            requests,
            scores,
            lengths,
            offsets,
            query.stride(0),
            query.stride(1),
            cache.stride(0),
            cache.stride(1),
            table.stride(0),
            blocks,
            page_size,
            ratio,
            query.shape[1],
            query.shape[2],
            triton.next_power_of_2(query.shape[2]),
            tile,
            use_dot,
        )
    windowed = (
        _windowed_topk(count, triton.cdiv(max_context, ratio))
        if prefill_layout is not None and blocks % 4 == 0 and windowed_rows
        else None
    )
    if windowed is not None:
        # Eager prefill rows: FlashInfer's windowed top-k over each row's
        # visible prefix. Exact like the ragged kernel; output order differs.
        chosen = torch.empty(query.shape[0], count, device=query.device, dtype=torch.int32)
        windowed(
            scores, None, lengths, chosen, next_n=1, compress_ratio=1,
            max_seq_len=blocks, top_k=count, row_starts=offsets,
        )
    else:
        from flashinfer import top_k_ragged_transform

        chosen = top_k_ragged_transform(
            scores,
            offsets,
            lengths,
            count,
            deterministic=True,
            tie_break=1,
            dsa_graph_safe=True,
        )
    return chosen


def select_paged_query(
    query,
    cache,
    table,
    positions,
    requests,
    *,
    max_context,
    page_size,
    ratio,
    budget,
    search_context=None,
    block_ids=False,
    prefill_layout=None,
):
    """Return each query's selected logical tokens, -1 padded.

    ``prefill_layout`` is ``(query_start_loc, max_query_len)`` for a ragged
    eager batch whose rows are grouped by request; scoring then shares key
    loads across each request's rows.

    With ``block_ids`` it returns the selected completed blocks instead, as
    int32 ``[queries, count]`` with the valid IDs first; the caller appends
    the open block's causal tail itself.
    """
    context, count = selection_extent(
        max_context, search_context, page_size=page_size, ratio=ratio, budget=budget
    )
    blocks = max(1, triton.cdiv(context, ratio))
    width = count * ratio + ratio - 1
    if block_ids and search_context is not None and context <= budget:
        # Every completed visible block fits the budget, in order.
        ids = torch.arange(count, device=query.device, dtype=torch.int32)
        visible = (positions[:, None] + 1) // ratio
        return torch.where(ids[None, :] < visible, ids[None, :], -1).to(torch.int32)
    selected = torch.empty(
        (query.shape[0], width), device=query.device, dtype=torch.int64
    )
    if search_context is not None and context <= budget:
        # Every visible token fits. Scores cannot remove any key, so skip the
        # index GEMM/top-k and emit the complete causal prefix directly.
        _select_visible_tokens[(query.shape[0], triton.cdiv(width, 256))](
            positions, selected, width, 256
        )
        return selected
    rows = query.shape[0]
    # The windowed engine has a fixed cost (~40 us) and only wins from about
    # a thousand rows; small mixed steps stay on the ragged kernel. Decided
    # for the whole step, so row slices pick (and break ties) as one pass.
    windowed_rows = rows >= 1024
    step = rows
    if rows * blocks * 4 > _SCORES_BYTES:
        step = max(64, _SCORES_BYTES // (blocks * 4) // 64 * 64)
    if step >= rows:
        chosen = _choose_blocks(
            query, cache, table, positions, requests, prefill_layout,
            blocks=blocks, count=count, max_context=max_context, page_size=page_size, ratio=ratio,
            windowed_rows=windowed_rows,
        )
    else:
        # A long context scores in row slices: rows are independent, and the
        # fp32 scores stay bounded whatever the context length.
        chosen = None
        for first in range(0, rows, step):
            last = min(rows, first + step)
            layout = None
            if prefill_layout is not None:
                starts, longest = prefill_layout
                layout = (starts.clamp(first, last) - first, min(longest, last - first))
            part = _choose_blocks(
                query[first:last], cache, table, positions[first:last],
                None if requests is None else requests[first:last], layout,
                blocks=blocks, count=count, max_context=max_context, page_size=page_size, ratio=ratio,
                windowed_rows=windowed_rows,
            )
            if chosen is None:
                chosen = part.new_empty((rows, part.shape[1]))
            chosen[first:last] = part
    if block_ids:
        return chosen.to(torch.int32).contiguous()
    _expand_selected_blocks[(query.shape[0], triton.cdiv(width, 256))](
        chosen, positions, selected, count, ratio, width, 256
    )
    return selected


_QSA_FP8_STAGING_BYTES = 64 * 1024 * 1024


@triton.jit
def _stage_fp8_kv(
    K, V, Table, PageOffsets, StagedK, StagedV,
    TABLE_STRIDE: tl.constexpr, REQUESTS: tl.constexpr, REQUEST_BLOCK: tl.constexpr,
    K_PAGE_STRIDE: tl.constexpr, V_PAGE_STRIDE: tl.constexpr,
    PAGE_ELEMENTS: tl.constexpr, BLOCK: tl.constexpr,
):
    destination = tl.program_id(0)
    rows = tl.arange(0, REQUEST_BLOCK)
    ends = tl.load(PageOffsets + rows + 1, rows < REQUESTS, other=0)
    row = tl.sum(((rows < REQUESTS) & (ends <= destination)).to(tl.int32), 0)
    column = destination - tl.load(PageOffsets + row)
    page = tl.load(Table + row * TABLE_STRIDE + column)
    chunk = tl.program_id(1)

    offset = chunk * BLOCK + tl.arange(0, BLOCK)
    in_page = offset < PAGE_ELEMENTS
    valid = in_page & (page >= 0)
    source = page.to(tl.int64)
    key = tl.load(K + source * K_PAGE_STRIDE + offset, valid, other=0)
    value = tl.load(V + source * V_PAGE_STRIDE + offset, valid, other=0)
    target = destination * PAGE_ELEMENTS + offset
    tl.store(StagedK + target, e4m3_to_half(key).to(tl.bfloat16), in_page)
    tl.store(StagedV + target, e4m3_to_half(value).to(tl.bfloat16), in_page)


def fp8_prefill_staging_pages(page_size, kv_heads, dim):
    return _QSA_FP8_STAGING_BYTES // (4 * page_size * kv_heads * dim)


def stage_prefill_fp8_kv(keys, values, table, page_offsets, pages):
    """Unpack live pages once so each prefill query can read staged BF16 K/V."""
    page_size, heads, dim = keys.shape[1:]
    page_elements = page_size * heads * dim
    page_strides = (heads * dim, dim, 1)
    max_pages = fp8_prefill_staging_pages(page_size, heads, dim)
    requests = table.shape[0]
    if (
        page_offsets.numel() != requests + 1
        or not 0 < pages <= max_pages
        or keys.stride()[1:] != page_strides
        or values.stride()[1:] != page_strides
        or table.stride(1) != 1
    ):
        return None

    # Give the startup profile the same workspace bound as later prefills.
    staged_keys = torch.empty(
        (max_pages, page_size, heads, dim), device=keys.device, dtype=torch.bfloat16
    )
    staged_values = torch.empty_like(staged_keys)
    block = 2048
    _stage_fp8_kv[(pages, triton.cdiv(page_elements, block))](
        keys.view(torch.uint8), values.view(torch.uint8), table, page_offsets,
        staged_keys, staged_values, table.stride(0), requests, triton.next_power_of_2(requests),
        keys.stride(0), values.stride(0),
        page_elements, block,
    )
    return staged_keys, staged_values


def paged_sparse_attention(
    query, keys, values, table, selected, requests, *, page_size, scale,
    prefill_num_warps=4, causal_positions=None, k_scale=1.0, v_scale=1.0, staged_page_offsets=None,
):
    """Attend sparse token indices or read a complete causal prefix from the page table.

    ``float8_e4m3fn`` K/V hold each value divided by ``k_scale`` / ``v_scale``.
    """
    query = query.contiguous()
    output = torch.empty_like(query)
    fp8 = keys.dtype == torch.float8_e4m3fn
    if fp8:
        keys, values = keys.view(torch.uint8), values.view(torch.uint8)
    if query.dtype in (torch.bfloat16, torch.float16) and query.shape[2] in (
        64,
        128,
        256,
    ):
        rows, heads, dim = query.shape
        kv_heads = keys.shape[2]
        # Small decode/verify grids split the sparse KV work to fill the GPU.
        # Prefill already has enough query rows and avoids the merge launch.
        programs = rows * kv_heads
        target_splits = (
            16
            if programs <= 16
            else (
                8
                if programs <= 32
                else 4
                if programs <= 64
                else 2
                if programs <= 128
                else 1
            )
        )
        direct_prefix = causal_positions is not None
        indices = causal_positions if direct_prefix else selected
        width = table.shape[1] * page_size if direct_prefix else selected.shape[1]
        splits = 1 if direct_prefix else min(triton.cdiv(width, 64), target_splits)
        partial = (
            torch.empty(
                (splits, rows, heads, dim), device=query.device, dtype=torch.float32
            )
            if splits > 1
            else output
        )
        maximum = (
            torch.empty((splits, rows, heads), device=query.device, dtype=torch.float32)
            if splits > 1
            else output
        )
        denominator = torch.empty_like(maximum) if splits > 1 else output
        _paged_gqa[(rows, kv_heads, splits)](
            query,
            keys,
            values,
            table if staged_page_offsets is None else staged_page_offsets,
            indices,
            requests,
            output,
            partial,
            maximum,
            denominator,
            query.stride(0),
            query.stride(1),
            *keys.stride()[:3],
            *values.stride()[:3],
            table.stride(0),
            rows,
            heads,
            width,
            page_size,
            heads // kv_heads,
            dim,
            scale,
            splits,
            max(16, triton.next_power_of_2(heads // kv_heads)),
            64,
            DIRECT_PREFIX=direct_prefix,
            K_SCALE=k_scale * E4M3_HALF_SCALE,
            V_SCALE=v_scale * E4M3_HALF_SCALE,
            FP8=fp8,
            STAGED_FP8=staged_page_offsets is not None,
            num_warps=prefill_num_warps if splits == 1 else 4,
        )
        if splits > 1:
            _merge_gqa[(rows, heads)](
                partial,
                maximum,
                denominator,
                output,
                rows,
                heads,
                dim,
                splits,
                triton.next_power_of_2(splits),
            )
        return output
    if causal_positions is not None:
        raise ValueError("Direct-prefix GQA requires a supported FP16 or BF16 head dimension")
    if fp8:
        raise ValueError("FP8 K/V requires a BF16 or FP16 query with head dimension 64, 128 or 256")
    _paged_sparse[(query.shape[0], query.shape[1])](
        query,
        keys,
        values,
        table,
        selected,
        requests,
        output,
        query.stride(0),
        query.stride(1),
        keys.stride(0),
        keys.stride(1),
        keys.stride(2),
        table.stride(0),
        selected.shape[1],
        page_size,
        query.shape[1] // keys.shape[2],
        query.shape[2],
        scale,
        triton.next_power_of_2(query.shape[2]),
        32,
        num_warps=4,
    )
    return output


@triton.jit
def _zero_open_block_tails(
    K,
    V,
    Table,
    SeqLens,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    V2: tl.constexpr,
    TS: tl.constexpr,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
):
    request = tl.program_id(0)
    length = tl.load(SeqLens + request)
    end = (length + RATIO - 1) // RATIO * RATIO
    d = tl.arange(0, DIM)
    for i in tl.static_range(RATIO - 1):
        slot = length + i
        if slot < end:
            page = tl.load(Table + request * TS + slot // PAGE).to(tl.int64)
            offset = slot % PAGE
            for head in tl.static_range(HEADS):
                tl.store(K + page * K0 + offset * K1 + head * K2 + d, tl.zeros([DIM], K.dtype.element_ty))
                tl.store(V + page * V0 + offset * V1 + head * V2 + d, tl.zeros([DIM], V.dtype.element_ty))
