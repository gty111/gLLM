"""Sparse GQA inference against an independent FP32 attention reference."""

import pytest
import torch
from torch.nn import functional as F

from gllm.layers.attention.paged_sparse import (
    paged_sparse_attention,
    select_paged_query,
    update_compressed_index,
)
from gllm.layers.layernorm import GemmaRMSNorm
from gllm.layers.ops.qsa import prepare_qsa
from gllm.layers.rotary_embedding import MRotaryEmbedding, RotaryEmbedding


def indexer_rotary_cache(positions, rotary):
    """Resolve text or T/H/W positions to the shared rotary frequency pairs."""
    cache = rotary.cos_sin_cache[positions]
    if positions.ndim == 1:
        return cache
    if positions.ndim != 2 or positions.shape[0] != 3:
        raise ValueError("Expected text positions or three MRoPE axes")
    if rotary.mrope_interleaved:
        axis = rotary.interleaved_axis.view(1, -1, 1).expand(positions.shape[-1], -1, 1)
        return cache.permute(1, 2, 0).gather(2, axis).squeeze(2)
    cos, sin = cache.chunk(2, -1)
    sections = rotary.mrope_section
    return torch.cat(
        [
            torch.cat([part[i] for i, part in enumerate(value.split(sections, -1))], -1)
            for value in (cos, sin)
        ],
        -1,
    )


def apply_indexer_rope(tensor, positions, rotary, *, cos_sin=None):
    """Use the main attention's rotary frequencies with an indexer's head size.

    QSA index heads use the SAME rotary dimension as main Q/K, rather than
    applying partial_rotary_factor to the smaller indexer head dimension.
    The initial serving path accepts logical one-dimensional text positions.
    """
    if tensor.shape[0] != positions.shape[-1]:
        raise ValueError("Indexer RoPE expects one position per row")
    dim = rotary.rotary_dim
    if dim > tensor.shape[-1]:
        raise ValueError("Indexer head is smaller than the shared rotary dimension")
    cache = indexer_rotary_cache(positions, rotary) if cos_sin is None else cos_sin
    cos, sin = cache.chunk(2, dim=-1)
    cos, sin = cos.to(tensor.dtype).unsqueeze(1), sin.to(tensor.dtype).unsqueeze(1)
    left, right = tensor[..., :dim].chunk(2, -1)
    return torch.cat(
        (left * cos - right * sin, right * cos + left * sin, tensor[..., dim:]), -1
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("context", [64, 4096])
@torch.inference_mode()
def test_allocated_page_bound_preserves_visible_candidates(context):
    from gllm.layers.attention.paged_sparse import select_paged_query

    torch.manual_seed(101)
    rows, ratio, page, dim = 32, 4, 16, 128
    q = torch.randn(rows, 4, dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(256, page, dim * 2, device="cuda", dtype=q.dtype)
    table = torch.randperm(256, device="cuda").int()[None].expand(rows, -1).contiguous()
    positions = torch.arange(rows, device="cuda") * (context - 1) // (rows - 1)
    requests = torch.arange(rows, device="cuda", dtype=torch.int32)

    def select(bound):
        return select_paged_query(
            q,
            cache,
            table,
            positions,
            requests,
            max_context=4096,
            page_size=page,
            ratio=ratio,
            budget=256,
            search_context=bound,
        )

    full, bounded = select(None), select(context)
    for row in range(rows):
        a, b = full[row], bounded[row]
        torch.testing.assert_close(a[a >= 0].sort().values, b[b >= 0].sort().values)
    # Full-range graph signatures must tolerate later growth and batch reorder.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = select(None)
    positions.fill_(4095)
    q.normal_()
    graph.replay()
    torch.testing.assert_close(captured, select(None), atol=0, rtol=0)


def reference(q, k, v, table, selected, requests):
    outputs = []
    group = q.shape[1] // k.shape[2]
    for row in range(q.shape[0]):
        ids = selected[row][selected[row] >= 0].long()
        if not ids.numel():
            outputs.append(torch.zeros_like(q[row]))
            continue
        pages = table[requests[row], ids // k.shape[1]].long()
        keys = k[pages, ids % k.shape[1]].float().repeat_interleave(group, 1)
        values = v[pages, ids % k.shape[1]].float().repeat_interleave(group, 1)
        score = torch.einsum("hd,shd->hs", q[row].float(), keys) / q.shape[2] ** 0.5
        outputs.append(
            torch.einsum("hs,shd->hd", score.softmax(-1), values).to(q.dtype)
        )
    return torch.stack(outputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "rows,heads,kv_heads,dim,width",
    [
        (32, 6, 1, 256, 2051),
        (257, 8, 2, 64, 131),
    ],
)
@torch.inference_mode()
def test_sparse_gqa_tensor_core_and_splitk(rows, heads, kv_heads, dim, width):
    torch.manual_seed(17)
    k = torch.randn((160, 16, kv_heads, dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn((rows, heads, dim), device="cuda", dtype=k.dtype)
    table = torch.randperm(160, device="cuda").reshape(2, 80).int()
    requests = torch.arange(rows, device="cuda") % 2
    selected = torch.randint(0, 1280, (rows, width), device="cuda", dtype=torch.int64)
    selected[:, width // 2 :] = -1
    selected[0].fill_(-1)
    expected = reference(q, k, v, table, selected, requests)
    actual = paged_sparse_attention(
        q, k, v, table, selected, requests, page_size=16, scale=dim**-0.5
    )
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)
    if rows == 32:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = paged_sparse_attention(
                q, k, v, table, selected, requests, page_size=16, scale=dim**-0.5
            )
        selected.copy_(selected.roll(1, 0))
        requests.copy_(requests.roll(1, 0))
        q.mul_(0.5)
        graph.replay()
        torch.testing.assert_close(
            captured,
            reference(q, k, v, table, selected, requests),
            atol=2e-3,
            rtol=1e-2,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("lens,pages,budget,base", [
    ([700], 64, 256, 200),
    ([3, 129, 1, 400], 256, 2048, 2500),
    ([300, 1, 900], 64, 256, 200),
])
@torch.inference_mode()
def test_request_tiled_prefill_scoring_selects_the_same_blocks(lens, pages, budget, base):
    """Ragged prefill scoring shares key tiles across a request's rows (and,
    at 512+ selected blocks, uses the windowed top-k); it must select exactly
    the blocks of per-row scoring, padding rows none."""
    from gllm.layers.attention.paged_sparse import select_paged_query

    torch.manual_seed(52)
    heads, dim, page, ratio = 4, 128, 16, 4
    contexts = [37 * i + base for i in range(len(lens))]
    if max(c + n for c, n in zip(contexts, lens)) > pages * page:
        pytest.skip("positions exceed the page table")
    pad = 5
    rows = sum(lens) + pad
    q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(pages, page, 1, dim * 2, device="cuda", dtype=q.dtype)
    table = torch.stack(
        [torch.randperm(pages, device="cuda").int() for _ in lens]
    ).contiguous()
    requests = torch.cat(
        [torch.full((n,), r) for r, n in enumerate(lens)] + [torch.zeros(pad)]
    ).to(device="cuda", dtype=torch.int64)
    positions = torch.cat(
        [torch.arange(c, c + n) for c, n in zip(contexts, lens)] + [torch.zeros(pad)]
    ).to(device="cuda", dtype=torch.int32)
    starts = torch.tensor([0] + lens, device="cuda").cumsum(0).int()
    kwargs = dict(max_context=pages * page, page_size=page, ratio=ratio, budget=budget,
                  search_context=pages * page, block_ids=True)
    expected = select_paged_query(q, cache, table, positions, requests, **kwargs)
    actual = select_paged_query(
        q, cache, table, positions, requests, prefill_layout=(starts, max(lens)), **kwargs
    )
    live = sum(lens)
    torch.testing.assert_close(
        actual[:live].sort(-1).values, expected[:live].sort(-1).values, atol=0, rtol=0
    )
    assert (actual[live:] == -1).all()
    if budget // ratio >= 512 and live >= 1024 and torch.cuda.get_device_capability()[0] == 10:
        from gllm.layers.attention import paged_sparse

        assert any(run is not None for run in paged_sparse._WINDOWED_TOPK.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("rows", [1, 32])
@torch.inference_mode()
def test_tensorcore_index_scores_and_fused_expansion(rows):
    import triton

    from gllm.layers.attention.paged_sparse import _index_scores, select_paged_query

    torch.manual_seed(51)
    heads, dim, page, ratio, blocks = 4, 128, 16, 4, 128
    q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(32, page, 1, dim * 2, device="cuda", dtype=q.dtype)
    table = torch.randperm(32, device="cuda").int()[None].expand(rows, -1).contiguous()
    positions = torch.arange(rows, device="cuda", dtype=torch.int32) * 13
    requests = torch.arange(rows, device="cuda", dtype=torch.int64)
    outputs = []
    for use_dot in (False, True):
        tile = 64 if use_dot else 16
        score = torch.empty(rows, blocks, device="cuda")
        lengths = torch.empty(rows, device="cuda", dtype=torch.int32)
        offsets = torch.empty_like(lengths)
        _index_scores[(rows, triton.cdiv(blocks, tile))](
            q,
            cache,
            table,
            positions,
            requests,
            score,
            lengths,
            offsets,
            q.stride(0),
            q.stride(1),
            cache.stride(0),
            cache.stride(1),
            table.stride(0),
            blocks,
            page,
            ratio,
            heads,
            dim,
            dim,
            tile,
            use_dot,
        )
        torch.testing.assert_close(lengths, (positions + 1) // ratio)
        torch.testing.assert_close(offsets, torch.zeros_like(offsets))
        outputs.append(score)
    torch.testing.assert_close(outputs[1], outputs[0], atol=2e-5, rtol=2e-5)
    values, chosen = torch.topk(outputs[1], 16, -1)
    selected = (
        chosen[:, :, None] * ratio + torch.arange(ratio, device="cuda")
    ).flatten(1)
    selected = torch.where(values.isfinite().repeat_interleave(ratio, 1), selected, -1)
    first = ((positions + 1) // ratio) * ratio
    tail = first[:, None] + torch.arange(ratio - 1, device="cuda")
    tail = torch.where(tail <= positions[:, None], tail, -1)
    expected = torch.cat((selected, tail), -1)
    actual = select_paged_query(
        q,
        cache,
        table,
        positions,
        requests,
        max_context=512,
        page_size=page,
        ratio=ratio,
        budget=64,
    )
    # Selection order is backend-specific; sparse attention consumes the set.
    torch.testing.assert_close(
        actual.sort(-1).values, expected.sort(-1).values, atol=0, rtol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("rows", [1, 32])
@torch.inference_mode()
def test_ragged_topk_graph_growing_context_and_ties(rows, monkeypatch):
    from gllm.layers.attention.paged_sparse import select_paged_query

    torch.manual_seed(117)
    page, ratio, context, budget, dim = 16, 4, 8192, 2048, 128
    q = torch.zeros(rows, 4, dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(context // page, page, 2 * dim, device="cuda", dtype=q.dtype)
    table = torch.randperm(context // page, device="cuda").int()[None]
    positions = torch.full((rows,), -1, device="cuda", dtype=torch.int64)
    requests = torch.zeros(rows, device="cuda", dtype=torch.int32)

    def select():
        return select_paged_query(
            q,
            cache,
            table,
            positions,
            requests,
            max_context=context,
            page_size=page,
            ratio=ratio,
            budget=budget,
        )

    select()  # Compile before capture, including FlashInfer's graph-safe path.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = select()

    def reject_torch_topk(*args, **kwargs):
        raise AssertionError("QSA must use FlashInfer selection")

    monkeypatch.setattr(torch, "topk", reject_torch_topk)
    cases = torch.tensor([-1, 0, 1, 2, 3, 4, 2047, 2048, 4095, 8191], device="cuda")
    for shift in range(cases.numel()):
        positions.copy_(
            cases[(torch.arange(rows, device="cuda") + shift) % cases.numel()]
        )
        graph.replay()
        torch.testing.assert_close(captured, select(), atol=0, rtol=0)
        for row in range(rows):
            position = int(positions[row])
            complete = min((position + 1) // ratio, budget // ratio) * ratio
            # Equal scores choose the smallest block IDs deterministically.
            first_tail = (position + 1) // ratio * ratio
            expected = torch.cat(
                (
                    torch.arange(complete, device="cuda"),
                    torch.arange(first_tail, position + 1, device="cuda"),
                )
            )
            actual = captured[row]
            torch.testing.assert_close(actual[actual >= 0].sort().values, expected)
    q.normal_()
    graph.replay()
    torch.testing.assert_close(captured, select(), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@torch.inference_mode()
def test_preprocess_widens_large_cache_page_offsets():
    pages, stride = 32770, 65536
    elements = (pages - 1) * stride + 16 * 768
    if torch.cuda.mem_get_info()[0] < elements * 2 + (1 << 30):
        pytest.skip("Requires approximately 4 GB of free GPU memory")
    storage = torch.empty(elements, device="cuda", dtype=torch.bfloat16)
    keys = storage.as_strided((pages, 16, 1, 64), (stride, 768, 64, 1))
    values = storage.as_strided((pages, 16, 1, 64), (stride, 768, 64, 1), 128)
    cache = storage.as_strided((pages, 16, 384), (stride, 768, 1), 256)
    rope = RotaryEmbedding(64, 32, 128, 10000, True)
    qkv = torch.randn(1, 384, device="cuda", dtype=torch.bfloat16)
    index = torch.randn(1, 256, device="cuda", dtype=qkv.dtype)
    norm = torch.zeros(64, device="cuda", dtype=qkv.dtype)
    inorm = torch.zeros(128, device="cuda", dtype=qkv.dtype)
    slot = torch.tensor([(pages - 1) * 16], device="cuda", dtype=torch.int32)
    position = torch.tensor([37], device="cuda", dtype=torch.int64)
    bounds = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    prepare_qsa(
        qkv,
        index,
        norm,
        norm,
        inorm,
        position,
        norm,
        slot,
        bounds,
        keys,
        values,
        cache,
        rope.cos_sin_cache,
        heads=2,
        kv_heads=1,
        index_heads=1,
        head_dim=64,
        index_dim=128,
        rotary_dim=32,
        eps=1e-6,
        page_size=16,
    )
    torch.testing.assert_close(values[-1, 0, 0], qkv[0, -64:], atol=0, rtol=0)
    torch.testing.assert_close(cache[-1, 0, :128], index[0, 128:], atol=0, rtol=0)
    expected = torch.nn.functional.pad(rope.cos_sin_cache[37].to(qkv.dtype), (0, 96))
    torch.testing.assert_close(cache[-1, 0, 256:], expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    "rows,mode", [(1, "text"), (128, "interleaved")]
)
@torch.inference_mode()
def test_fused_qsa_norm_rope_paged_publication_and_replay(rows, mode):
    torch.manual_seed(71)
    heads, kv_heads, dim, index_heads, idim, rot = 6, 1, 256, 4, 128, 64
    dtype = torch.bfloat16
    rope = (
        RotaryEmbedding(dim, rot, 2048, 10000, True)
        if mode == "text"
        else MRotaryEmbedding(
            dim, rot, 512, 10000, True, [16, 8, 8], mode == "interleaved"
        )
    )
    if mode == "interleaved":
        axes = rope.interleaved_axis[: rot // 2]
    else:
        axes = torch.tensor(
            [0] * 16 + [1] * 8 + [2] * 8, device="cuda", dtype=torch.int32
        )
    norms = [GemmaRMSNorm(d, 1e-6).to(dtype) for d in (dim, dim, idim)]
    for norm in norms:
        norm.weight.normal_(std=0.2)
    qkv = torch.randn(
        rows, (heads * 2 + kv_heads * 2) * dim, device="cuda", dtype=dtype
    )
    index = torch.randn(rows, (index_heads + 1) * idim, device="cuda", dtype=dtype)
    positions = torch.arange(rows, device="cuda", dtype=torch.int64) + 37
    if mode != "text":
        positions = torch.stack((positions, positions + 19, positions + 43))
    slots = torch.randperm(256, device="cuda")[:rows]
    bounds = torch.tensor(
        [0, rows] if rows == 1 else [0, 3, rows], device="cuda", dtype=torch.int32
    )
    keys = torch.zeros(16, 16, kv_heads, dim, device="cuda", dtype=dtype)
    values = torch.zeros_like(keys)
    cache = torch.zeros(16, 16, 384, device="cuda", dtype=dtype)

    def fused():
        return prepare_qsa(
            qkv,
            index,
            *(n.weight for n in norms),
            positions,
            axes,
            slots,
            bounds,
            keys,
            values,
            cache,
            rope.cos_sin_cache,
            heads=heads,
            kv_heads=kv_heads,
            index_heads=index_heads,
            head_dim=dim,
            index_dim=idim,
            rotary_dim=rot,
            eps=1e-6,
            page_size=16,
        )

    def check(actual):
        qg, k, v = qkv.split([heads * 2 * dim, kv_heads * dim, kv_heads * dim], -1)
        q = qg.reshape(rows, heads, dim * 2)[..., :dim]
        q = norms[0](q).reshape(rows, -1)
        k = norms[1](k.reshape(rows, kv_heads, dim)).reshape(rows, -1)
        q, k = rope(positions, q, k)
        iq, raw = index.split([index_heads * idim, idim], -1)
        iq = apply_indexer_rope(
            norms[2](iq.reshape(rows, index_heads, idim)), positions, rope
        )
        entry = F.pad(
            torch.cat(
                (
                    raw,
                    torch.zeros_like(raw),
                    indexer_rotary_cache(positions, rope).to(dtype),
                ),
                -1,
            ),
            (0, 64),
        )
        pages, offsets = slots // 16, slots % 16
        torch.testing.assert_close(
            actual[0], q.reshape(rows, heads, dim), atol=0.016, rtol=0.01
        )
        torch.testing.assert_close(actual[1], iq, atol=0.016, rtol=0.01)
        torch.testing.assert_close(
            keys[pages, offsets], k.reshape(rows, kv_heads, dim), atol=0.016, rtol=0.01
        )
        torch.testing.assert_close(
            values[pages, offsets], v.reshape(rows, kv_heads, dim), atol=0, rtol=0
        )
        torch.testing.assert_close(cache[pages, offsets], entry, atol=0, rtol=0)
        torch.testing.assert_close(
            actual[2].long(),
            torch.bucketize(torch.arange(rows, device="cuda"), bounds[1:], right=True),
        )
        untouched = torch.ones(256, device="cuda", dtype=torch.bool)
        untouched[slots] = False
        assert not keys.flatten(0, 1)[untouched].count_nonzero()
        assert not cache.flatten(0, 1)[untouched].count_nonzero()

    for _ in range(3):
        actual = fused()
    check(actual)
    if rows == 32:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = fused()
        qkv.normal_()
        index.normal_()
        positions.add_(11)
        slots.copy_(slots.roll(1))
        bounds[1] = 9
        graph.replay()
        check(actual)


@torch.inference_mode()
def test_paged_qsa_addresses_beyond_signed_int32_elements():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # One sparse-strided allocation exercises all kernels without initializing
    # the arena. The page ID and stride individually fit int32; their product
    # does not, matching the actual serving arena's layout.
    stride = 65536
    pages = 32770
    elements = (pages - 1) * stride + 16 * 512
    if torch.cuda.mem_get_info()[0] < elements * 2 + (1 << 30):
        pytest.skip("Requires approximately 4 GB of free GPU memory")
    storage = torch.empty(elements, device="cuda", dtype=torch.bfloat16)
    index = storage.as_strided((pages, 16, 384), (stride, 384, 1))
    page = pages - 1
    table = torch.tensor([[page]], device="cuda", dtype=torch.int32)
    index[page, :2].zero_()
    index[page, :2, :128] = 1
    index[page, :2, 256:272] = 1  # Identity rotary cosine, zero sine.
    positions = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    requests = torch.zeros(2, device="cuda", dtype=torch.int64)
    norm = torch.zeros(128, device="cuda", dtype=torch.bfloat16)
    update_compressed_index(
        index,
        table,
        positions,
        requests,
        norm,
        page_size=16,
        ratio=2,
        rotary_dim=32,
        eps=1e-6,
    )
    torch.testing.assert_close(index[page, 0, 128:256], torch.ones_like(norm))
    selected = select_paged_query(
        torch.ones((1, 1, 128), device="cuda", dtype=torch.bfloat16),
        index,
        table,
        positions[1:],
        requests[:1],
        max_context=4,
        page_size=16,
        ratio=2,
        budget=2,
    )
    assert sorted(selected[0][selected[0] >= 0].tolist()) == [0, 1]

    keys = storage.as_strided((pages, 16, 1, 64), (stride, 512, 64, 1))
    values = storage.as_strided(
        (pages, 16, 1, 64), (stride, 512, 64, 1), storage_offset=256
    )
    keys[page, :2].zero_()
    values[page, 0].fill_(1)
    values[page, 1].fill_(3)
    query = torch.zeros((1, 2, 64), device="cuda", dtype=torch.bfloat16)
    output = paged_sparse_attention(
        query, keys, values, table, selected, requests[:1], page_size=16, scale=0.125
    )
    torch.testing.assert_close(output, torch.full_like(query, 2))

    # Snapshot metadata also carries int32 slots into the same large arena.
    from gllm.layers.ops.state_snapshot import copy_slot_snapshots

    states = storage.as_strided((pages, 16), (stride, 1))
    expected = torch.arange(16, device="cuda", dtype=torch.bfloat16)
    states[0].copy_(expected)
    sources = torch.tensor([0], device="cuda", dtype=torch.int32)
    targets = torch.tensor([page], device="cuda", dtype=torch.int32)
    copy_slot_snapshots(states, sources, targets)
    torch.testing.assert_close(states[page], expected)
    targets.fill_(1)
    sources.fill_(page)
    copy_slot_snapshots(states, sources, targets)
    torch.testing.assert_close(states[1], expected)


def _block_sparse_case(
    reqs, *, heads=16, kv_heads=2, dim=256, page=16, ratio=4, budget=2048, layers=2, aligned=True,
    count=None,
):
    """Arena-like paged K/V with NaN in every unwritten slot, plus indexer
    block choices. Each cache entry holds every layer's K then V bank; an
    ``aligned`` entry is padded to whole layer pages, otherwise it carries a
    few trailing elements as other banks would."""
    import triton

    torch.manual_seed(7)
    pages = [triton.cdiv(c + q, page) for c, q in reqs]
    num_pages = sum(pages) + 4
    order = torch.randperm(num_pages - 1, device="cuda")[: sum(pages)] + 1
    table = torch.zeros(len(reqs), max(pages), dtype=torch.int32, device="cuda")
    start = 0
    for r, n in enumerate(pages):
        table[r, :n] = order[start : start + n].int()
        start += n
    row = page * kv_heads * dim
    entry = (2 * layers + 1) * row if aligned else 2 * layers * row + 3 * dim
    arena = torch.full((num_pages * entry,), float("nan"), device="cuda", dtype=torch.bfloat16)
    shape = (num_pages, layers, page, kv_heads, dim)
    stride = (entry, row, kv_heads * dim, dim, 1)
    keys = arena.as_strided(shape, stride, 0)
    values = arena.as_strided(shape, stride, layers * row)
    for r, (c, q) in enumerate(reqs):
        slots = torch.arange(c + q, device="cuda")
        pg, off = table[r, slots // page].long(), slots % page
        keys[pg, :, off] = torch.randn(c + q, layers, kv_heads, dim, device="cuda", dtype=keys.dtype)
        values[pg, :, off] = torch.randn(c + q, layers, kv_heads, dim, device="cuda", dtype=keys.dtype)
    rows = sum(q for _, q in reqs)
    requests = torch.cat(
        [torch.full((q,), r, dtype=torch.int32) for r, (_, q) in enumerate(reqs)]
    ).cuda()
    positions = torch.cat([torch.arange(c, c + q) for c, q in reqs]).cuda()
    starts = torch.tensor([0] + [q for _, q in reqs]).cumsum(0).int()
    lengths = torch.tensor([c + q for c, q in reqs], dtype=torch.int32, device="cuda")
    count = budget // ratio if count is None else count
    visible = (positions + 1) // ratio
    scores = torch.rand(rows, int(visible.max()) + 1, device="cuda")
    scores[torch.arange(scores.shape[1], device="cuda")[None] >= visible[:, None]] = -1
    k = min(count, scores.shape[1])
    block_ids = torch.full((rows, count), -1, dtype=torch.int32, device="cuda")
    block_ids[:, :k] = scores.topk(k, dim=1).indices.int()
    block_ids[torch.arange(count, device="cuda")[None] >= visible.clamp(max=count)[:, None]] = -1
    query = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    return dict(
        keys=keys, values=values, table=table, requests=requests, positions=positions,
        starts=starts, lengths=lengths, block_ids=block_ids, query=query,
        page=page, ratio=ratio, count=count,
    )


def _expanded_selection(case):
    import triton

    from gllm.layers.attention.paged_sparse import _expand_selected_blocks

    rows, count, ratio = case["query"].shape[0], case["count"], case["ratio"]
    width = count * ratio + ratio - 1
    selected = torch.empty(rows, width, dtype=torch.int64, device="cuda")
    _expand_selected_blocks[(rows, triton.cdiv(width, 256))](
        case["block_ids"], case["positions"], selected, count, ratio, width, 256
    )
    return selected


def _plan_args(case, page):
    query = case["query"]
    return dict(
        heads=query.shape[1], kv_heads=case["keys"].shape[3], dim=query.shape[2],
        ratio=case["ratio"], page_size=page, count=case["count"], max_context=32768,
        table_cols=case["table"].shape[1], device=query.device,
    )


_SM100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="SM100 required",
)


@_SM100
@pytest.mark.parametrize(
    "reqs,aligned",
    [
        # fresh prefill, chunk after a prefix, chunk past the budget, a decode
        # row, a tiny chunk and one ending one token short of a full block
        ([(0, 3000), (1000, 1500), (5000, 600), (700, 1), (3, 6), (2047, 3)], True),
        ([(0, 4096)], False),
    ],
)
@torch.inference_mode()
def test_block_sparse_ragged_plan_matches_per_row_kernel(reqs, aligned):
    from gllm.layers.attention.sparse.qsa import (
        BlockSparsePlan,
        block_sparse_attention,
        block_sparse_supported,
    )

    case = _block_sparse_case(reqs, aligned=aligned)
    query, ratio, count, page = case["query"], case["ratio"], case["count"], case["page"]
    assert block_sparse_supported(
        query.dtype, query.device, heads=query.shape[1], kv_heads=case["keys"].shape[3],
        dim=query.shape[2], page_size=page, ratio=ratio, count=count,
    )
    rows = query.shape[0]
    selected = _expanded_selection(case)
    plan = BlockSparsePlan().prepare(case["starts"], case["lengths"], **_plan_args(case, page))
    # Graph padding appends rows past the plan; they must come back as zeros.
    padded = torch.cat((query, torch.randn_like(query[:5])))
    pad_ids = torch.cat((case["block_ids"], case["block_ids"][:5]))
    pad_req = torch.cat((case["requests"], case["requests"][:5]))
    pad_pos = torch.cat((case["positions"], case["positions"][:5]))
    scale = query.shape[2] ** -0.5
    for layer in range(case["keys"].shape[1]):  # one plan serves every layer
        keys, values = case["keys"][:, layer], case["values"][:, layer]
        actual = block_sparse_attention(
            padded, keys, values, case["table"], pad_ids, pad_req, pad_pos, plan,
            page_size=page, ratio=ratio, scale=scale, layer=layer,
        )
        # Aligned entries let every layer bind one all-layer K/V view, so the
        # first layer's run state is reused instead of rebuilt per layer.
        if layer == 0:
            prepared = plan.wrapper._prepared_plan
        assert (plan.wrapper._prepared_plan is prepared) == (aligned or layer == 0)
        # The open block's unwritten slots were zeroed; the reference never reads them.
        expected = paged_sparse_attention(
            query, keys, values, case["table"], selected, case["requests"],
            page_size=page, scale=scale,
        )
        assert not actual.isnan().any()
        torch.testing.assert_close(actual[:rows], expected, atol=2e-2, rtol=2e-2)
        assert actual[rows:].abs().max().item() == 0


@_SM100
@torch.inference_mode()
def test_qsa_backend_plans_the_selection_width_of_short_batches():
    """Short batches scan a bucketed context, so selection returns fewer
    than ``budget / ratio`` blocks; the forward's plan must match that width."""
    from types import SimpleNamespace

    from gllm.layers.attention.paged_sparse import selection_extent
    from gllm.layers.attention.sparse.qsa import QsaSparseAttentionBackend

    reqs, page, ratio, budget = [(0, 40), (3, 6), (20, 1)], 16, 4, 2048
    probe = _block_sparse_case(reqs)
    cols = probe["table"].shape[1]
    _, count = selection_extent(32768, cols * page, page_size=page, ratio=ratio, budget=budget)
    assert count < budget // ratio
    case = _block_sparse_case(reqs, count=count)
    query, table = case["query"], case["table"]
    backend = QsaSparseAttentionBackend(
        heads=query.shape[1], kv_heads=case["keys"].shape[3], dim=query.shape[2],
        ratio=ratio, budget=budget, max_context=32768, dtype=query.dtype,
    )
    input_data = SimpleNamespace(
        memory_manager=SimpleNamespace(segment=SimpleNamespace(page_size=page)),
        block_table_cols=cols, block_table=table, seq_lens=case["lengths"],
    )
    metadata = backend.prepare_metadata(
        input_data, SimpleNamespace(query_lens=[q for _, q in reqs])
    )
    assert metadata.plan is not None
    assert backend.search_context(metadata, input_data, page) == cols * page
    scale = query.shape[2] ** -0.5
    keys, values = case["keys"][:, 0], case["values"][:, 0]
    actual = backend.attend(
        metadata, query, keys, values, table, case["block_ids"], case["requests"],
        case["positions"], page_size=page, scale=scale, layer=0,
    )
    expected = paged_sparse_attention(
        query, keys, values, table, _expanded_selection(case), case["requests"],
        page_size=page, scale=scale,
    )
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@_SM100
@torch.inference_mode()
def test_qsa_backend_profiles_full_width_selection():
    """The startup profile scores the whole context window, as the longest
    history does; the forward's plan then takes the full selection width."""
    from types import SimpleNamespace

    from gllm.layers.attention.sparse.qsa import QsaSparseAttentionBackend

    reqs, page, ratio, budget = [(0, 40), (3, 6), (20, 1)], 16, 4, 2048
    case = _block_sparse_case(reqs)
    query, table = case["query"], case["table"]
    backend = QsaSparseAttentionBackend(
        heads=query.shape[1], kv_heads=case["keys"].shape[3], dim=query.shape[2],
        ratio=ratio, budget=budget, max_context=32768, dtype=query.dtype,
    )
    input_data = SimpleNamespace(
        memory_manager=SimpleNamespace(segment=SimpleNamespace(page_size=page)),
        block_table_cols=table.shape[1], block_table=table, seq_lens=case["lengths"],
        full_width_selection=True,
    )
    metadata = backend.prepare_metadata(
        input_data, SimpleNamespace(query_lens=[q for _, q in reqs])
    )
    assert metadata.search_context is None
    assert backend.search_context(None, input_data, page) is None
    # The plan key holds its selection width (count).
    assert metadata.plan is not None and metadata.plan.key[5] == budget // ratio
    scale = query.shape[2] ** -0.5
    keys, values = case["keys"][:, 0], case["values"][:, 0]
    actual = backend.attend(
        metadata, query, keys, values, table, case["block_ids"], case["requests"],
        case["positions"], page_size=page, scale=scale, layer=0,
    )
    expected = paged_sparse_attention(
        query, keys, values, table, _expanded_selection(case), case["requests"],
        page_size=page, scale=scale,
    )
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@_SM100
@pytest.mark.parametrize("rows_each", [1, 4])
@torch.inference_mode()
def test_block_sparse_uniform_plan_replays_in_cuda_graph(rows_each):
    """Decode / verify batches plan once per shape; an eager run binds the
    plan, a graph captures every layer, and replays follow new inputs."""
    from gllm.layers.attention.sparse.qsa import BlockSparsePlan, block_sparse_attention

    reqs = [(c, rows_each) for c in (5, 700, 2046, 3000, 9000, 15)]
    case = _block_sparse_case(reqs)
    query, ratio, page = case["query"], case["ratio"], case["page"]
    layers = case["keys"].shape[1]
    scale = query.shape[2] ** -0.5
    plan = BlockSparsePlan().prepare(
        None, case["lengths"], uniform=(len(reqs), rows_each), **_plan_args(case, page)
    )
    outputs = [None] * layers

    def forward():
        for layer in range(layers):
            outputs[layer] = block_sparse_attention(
                query, case["keys"][:, layer], case["values"][:, layer], case["table"],
                case["block_ids"], case["requests"], case["positions"], plan,
                page_size=page, ratio=ratio, scale=scale, layer=layer,
            )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        forward()
        assert plan.ready_for_capture
        plan.captured = True
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            forward()
    with pytest.raises(RuntimeError, match="captured"):
        plan.prepare(None, case["lengths"], uniform=(len(reqs), 8), **_plan_args(case, page))
    query.copy_(torch.randn_like(query))
    graph.replay()
    torch.cuda.synchronize()
    selected = _expanded_selection(case)
    for layer in range(layers):
        expected = paged_sparse_attention(
            query, case["keys"][:, layer], case["values"][:, layer], case["table"],
            selected, case["requests"], page_size=page, scale=scale,
        )
        torch.testing.assert_close(outputs[layer], expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("search", [64, 512])
@torch.inference_mode()
def test_block_id_selection_expands_to_token_selection(search):
    import triton

    from gllm.layers.attention.paged_sparse import _expand_selected_blocks

    torch.manual_seed(52)
    rows, heads, dim, page, ratio, budget = 48, 4, 128, 16, 4, 64
    q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(40, page, 1, dim * 2, device="cuda", dtype=q.dtype)
    table = torch.randperm(40, device="cuda").int()[None].expand(rows, -1).contiguous()
    positions = torch.randint(0, search, (rows,), device="cuda", dtype=torch.int32)
    requests = torch.arange(rows, device="cuda", dtype=torch.int32)
    kwargs = dict(max_context=search, page_size=page, ratio=ratio, budget=budget, search_context=search)
    tokens = select_paged_query(q, cache, table, positions, requests, **kwargs)
    blocks = select_paged_query(q, cache, table, positions, requests, block_ids=True, **kwargs)
    assert blocks.dtype == torch.int32 and blocks.is_contiguous()
    # Valid IDs come first: at most the visible complete blocks, then -1.
    visible = ((positions + 1) // ratio).clamp(max=blocks.shape[1])
    ordinal = torch.arange(blocks.shape[1], device="cuda")[None]
    assert ((blocks >= 0) == (ordinal < visible[:, None])).all()
    count = blocks.shape[1]
    width = count * ratio + ratio - 1
    expanded = torch.empty(rows, width, dtype=torch.int64, device="cuda")
    _expand_selected_blocks[(rows, triton.cdiv(width, 256))](
        blocks, positions, expanded, count, ratio, width, 256
    )
    torch.testing.assert_close(
        expanded.sort(-1).values, tokens.sort(-1).values, atol=0, rtol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("block_ids", [False, True])
@pytest.mark.parametrize("lens,contexts,pages,budget", [
    ([3, 300, 1, 250], [100, 2000, 3500, 600], 256, 256),
    # Rows enough for the windowed top-k, which slices must keep using.
    ([1100], [12000], 1024, 2048),
])
@torch.inference_mode()
def test_row_sliced_scoring_selects_the_same_blocks(lens, contexts, pages, budget, ragged, block_ids, monkeypatch):
    """A long context scores in row slices (bounded fp32 scores); every row,
    padding included, must select what one pass selects."""
    from gllm.layers.attention import paged_sparse

    torch.manual_seed(53)
    heads, dim, page, ratio, pad = 4, 128, 16, 4, 7
    rows = sum(lens) + pad
    q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(pages, page, 1, dim * 2, device="cuda", dtype=q.dtype)
    table = torch.stack([torch.randperm(pages, device="cuda").int() for _ in lens]).contiguous()
    requests = torch.cat(
        [torch.full((n,), r) for r, n in enumerate(lens)] + [torch.zeros(pad)]
    ).to(device="cuda", dtype=torch.int64)
    positions = torch.cat(
        [torch.arange(c, c + n) for c, n in zip(contexts, lens)] + [torch.zeros(pad)]
    ).to(device="cuda", dtype=torch.int32)
    starts = torch.tensor([0] + lens, device="cuda").cumsum(0).int()
    kwargs = dict(max_context=pages * page, page_size=page, ratio=ratio, budget=budget,
                  search_context=pages * page, block_ids=block_ids,
                  prefill_layout=(starts, max(lens)) if ragged else None)
    expected = select_paged_query(q, cache, table, positions, requests, **kwargs)
    blocks = pages * page // ratio
    # 64-row slices: several per request, and a request split across slices.
    monkeypatch.setattr(paged_sparse, "_SCORES_BYTES", 64 * blocks * 4)
    actual = select_paged_query(q, cache, table, positions, requests, **kwargs)
    torch.testing.assert_close(actual.sort(-1).values, expected.sort(-1).values, atol=0, rtol=0)
    if ragged and block_ids:
        assert (actual[sum(lens):] == -1).all()
