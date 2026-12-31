"""Staged steps for tests that drive the runner without a worker.

In serving only Rust encodes a step. :func:`encode_rows` lays out, in the same
words, steps the engine core would plan for the requests a test makes up; its
layout is checked against Rust's in ``test_forward_metadata_plan.py``."""
from typing import NamedTuple, Optional

import numpy as np
import torch

from gllm.runtime.cache_arena import CacheArena, page_grid
from gllm.runtime.cache_segments import SSMSegment
from gllm.runtime.core_plan import HEADER, VERSION, DeviceStep, Plan, shared_host_plan_staging
from gllm.runtime.input_data import InputData, sample_flags
from gllm.speculative.drafter import SpecStep


def commit(seq, token):
    """Append an output token to a test's record, which stands for the
    engine core's history too (a worker's records keep only the prompt)."""
    prompt_len = seq.prompt_len
    seq.token_ids = seq.token_ids + [token]
    seq.prompt_len = prompt_len


def pack_sampling(seqs, vocab_size):
    """``int32 [5, n]``: the rows' settings as the engine core resolves and
    packs them. Greedy is top-k 1 at temperature 1, no top-k the whole
    vocabulary; no row holds a row of the penalty pool."""
    out = np.zeros((5, len(seqs)), dtype=np.int32)
    floats = out.view(np.float32)
    for i, s in enumerate(seqs):
        floats[0, i] = s.temperature if s.temperature > 1e-5 else 1.0
        floats[1, i] = s.top_p
        out[2, i] = 1 if s.temperature == 0 else vocab_size if s.top_k == -1 else s.top_k
        floats[3, i] = getattr(s, "repetition_penalty", 1.0)
    return out


class RowLayout(NamedTuple):
    """Where a step's rows live: each row's device page-table row and page
    count, and its recurrent-state slots (``[n, w]``, or ``None``)."""

    table: np.ndarray
    pages: np.ndarray
    state: Optional[np.ndarray] = None


def _halves(x):
    """``int32`` values, two to a word, the last word padded."""
    x = np.asarray(x, dtype=np.int32).reshape(-1)
    return np.concatenate([x, np.zeros(x.size % 2, dtype=np.int32)]).view(np.int64)


def encode_rows(ctx, ids, layout, sampling, *, num_decode=0, decode_width=1, snapshots=None,
                req=None, seq=None, accepted=None):
    """The words of a staged step (``BatchPlan::encode`` in
    ``rust/engine_core/src/plan.rs``) of rows that sample nothing: ``ids[i]``
    after ``ctx[i]`` cached tokens, the leading ``num_decode`` rows verify
    rows if ``decode_width`` is above 1. ``snapshots`` is ``(blocks, ends)``:
    per row the snapshot block (-1 for none) and the position it is taken at;
    ``accepted`` the tokens each row keeps of its window (0 by default)."""
    n = len(ctx)
    ctx = np.asarray(ctx, dtype=np.int64)
    qlen = np.asarray([len(row) for row in ids], dtype=np.int64)
    pages = np.asarray(layout.pages, dtype=np.int64)
    state = np.zeros((n, 0), dtype=np.int64) if layout.state is None else np.asarray(layout.state, dtype=np.int64)
    req = np.zeros(n, dtype=np.int64) if req is None else np.asarray(req, dtype=np.int64)
    seq = np.zeros(n, dtype=np.int64) if seq is None else np.asarray(seq, dtype=np.int64)
    verify = np.arange(n) < (num_decode if decode_width > 1 else 0)
    flat = np.asarray([t for row in ids for t in row], dtype=np.int64)
    tokens = np.asarray([t for row, v in zip(ids, verify) if not v for t in row], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(qlen)])
    blocks, ends = ([], []) if snapshots is None else snapshots
    zero, none = np.zeros(n, dtype=np.int64), np.full(n, -1, dtype=np.int64)
    accepted = zero if accepted is None else np.asarray(accepted, dtype=np.int64)

    header = np.zeros(HEADER, dtype=np.int64)
    header[[0, 2, 3, 5, 6, 7, 8, 12, 14, 15]] = [
        VERSION, num_decode, decode_width, n, len(tokens), 1, len(flat), len(blocks), n, state.shape[1]]
    meta = np.stack([ctx, qlen, starts[:-1], np.asarray(layout.table, dtype=np.int64), pages,
                     np.where(verify, flat[starts[:-1]], 0), zero, accepted], axis=1)
    lens = np.concatenate([ctx, qlen, pages, ctx + qlen, starts,
                           [(ctx + qlen).max(), qlen.max(), max(pages.max(), 1)]])
    device = [req + 1, meta, flat, starts, _halves(sampling), state]
    host = [req, layout.table, ctx, qlen, zero, zero, none, none, none, none, seq, tokens,
            blocks, ends, _halves(lens)]
    if state.shape[1]:
        targets = none.copy()
        checkpoints = np.full((n, 2), -1, dtype=np.int32)
        copies = np.zeros((3, n), dtype=np.int64)  # rows, committed blocks, snapshot blocks
        at = 0
        for i, (block, end) in enumerate(zip(blocks, ends)):
            if block >= 0 and end == ctx[i] + qlen[i]:
                targets[i] = block
                copies[:, at] = i, state[i, 0], block
                at += 1
            elif block >= 0:
                checkpoints[i] = end - ctx[i], block
        device += [ctx > 0, targets]
        host += [[(checkpoints[:, 1] >= 0).sum(), at], _halves(checkpoints), copies]
    return np.concatenate([np.asarray(x, dtype=np.int64).reshape(-1) for x in (header, *device, *host)])


def sample_rows(seqs, vocab_size=1 << 16, reqs=None):
    """The host fields of a ``SampleRows`` of ``seqs``, all of which sample:
    their packed flags, input ends and request slots (``reqs``, ``0..n-1`` by
    default)."""
    n = len(seqs)
    sampling = pack_sampling(seqs, vocab_size).reshape(-1)
    return dict(
        seqs=seqs, flags=sample_flags(sampling, 0, n),
        reqs=np.asarray(range(n) if reqs is None else reqs, dtype=np.int64),
        ends=np.array([getattr(s, "computed_token_num", 0) + getattr(s, "to_compute_token_num", 0)
                       for s in seqs], dtype=np.int64),
        samples=np.ones(n, dtype=bool), penalty_mask=None,
    )


def recorded_state(seqs, dummy_state):
    """``[n, width]`` recurrent-state slots that tests record on their
    sequences (``state_slots``, from :func:`take_state`), as the engine
    core's plan would name them; the padding ones where none are recorded.
    ``None`` without recurrent state."""
    if not dummy_state:
        return None
    return np.asarray([getattr(s, "state_slots", None) or dummy_state for s in seqs], dtype=np.int64)


def recorded_layout(data, seqs) -> RowLayout:
    """The rows of ``seqs`` as an engine core would lay them out, from the
    pages (``page_table``) and state slots tests record on their sequences:
    row ``i`` of the device page table holds row ``i``'s pages."""
    tables = data.memory_manager._device_page_tables
    pages = np.asarray([len(s.page_table) for s in seqs], dtype=np.int64)
    for i, seq in enumerate(seqs):
        if seq.page_table:
            tables.table[i, :len(seq.page_table)] = torch.tensor(
                seq.page_table, dtype=torch.int32)
    return RowLayout(np.arange(len(seqs), dtype=np.int64), pages,
                     recorded_state(seqs, data.memory_manager.dummy_state))


def recorded_rows(seqs):
    """``(ctx, ids)`` of the span each test record describes: its
    ``to_compute_token_num`` tokens after ``computed_token_num`` cached
    ones (``to_compute_tokens`` when set, else its own)."""
    ctx, ids = [], []
    for seq in seqs:
        c = getattr(seq, "computed_token_num", 0)
        n = getattr(seq, "to_compute_token_num", 0)
        own = getattr(seq, "to_compute_tokens", None)
        ctx.append(c)
        ids.append(list(own) if own is not None else list(seq.token_ids[c:c + n]))
    return ctx, ids


def stage_rows(data, seqs, rows, layout, *, num_decodes=0, num_mtp_verify_rows=0, snapshots=None,
               accepted=None):
    """Stage ``rows`` (``(ctx, ids)``) of ``seqs`` in ``data``, as if the
    engine core had planned them at ``layout``."""
    mm = data.memory_manager
    staging = shared_host_plan_staging(mm, data.page_tables.table.device)
    width = len(rows[1][0]) if num_mtp_verify_rows else 1
    plan = staging.load(encode_rows(
        *rows, layout, pack_sampling(seqs, mm.vocab_size), num_decode=num_mtp_verify_rows or num_decodes,
        decode_width=width, snapshots=snapshots, accepted=accepted).tobytes())
    data.stage_plan(seqs, plan, staging.upload(plan, torch.cuda.current_stream()),
                    num_decodes=num_decodes, num_mtp_verify_rows=num_mtp_verify_rows)


class RecordedInputData(InputData):
    """Stages the spans, pages and state slots the test recorded on each
    sequence, for tests that drive the runner without an engine core."""

    def stage_sequences(self, seqs, rows=None, *, layout=None, **kwargs):
        stage_rows(self, seqs, recorded_rows(seqs) if rows is None else rows,
                   recorded_layout(self, seqs) if layout is None else layout, **kwargs)

    def stage_and_set_input(self, seqs, rows=None, **kwargs):
        self.stage_sequences(seqs, rows, **kwargs)
        self.copy_to_input_buffer()


def staged_verify_step(seqs, vocab_size, width, *, ctx=None, device="cuda"):
    """The ``SpecStep`` of a decode-only verify step over ``seqs``, as
    the worker hands it to the runner: ``width`` ids per row, the context
    before each row's uncached last token (``ctx``, default the records')
    and the rows' sampling parameters, and the records' recurrent-state
    blocks when they hold any; the host section names the records' ids and
    request slots. Page-table rows are 0."""
    n = len(seqs)
    ctx = [len(s.token_ids) - 1 for s in seqs] if ctx is None else list(ctx)
    blocks = [getattr(s, "state_slots", None) for s in seqs]
    state = (np.asarray(blocks, dtype=np.int64)
             if blocks and all(b is not None for b in blocks) else np.zeros((n, 0), dtype=np.int64))
    plan = Plan(None, encode_rows(
        ctx, [[0] * width] * n, RowLayout(np.zeros(n), np.ones(n), state), pack_sampling(seqs, vocab_size),
        num_decode=n, decode_width=width, req=[getattr(s, "slot", None) or 0 for s in seqs],
        seq=[getattr(s, "seq_id", 0) for s in seqs]))
    return SpecStep(plan, DeviceStep(plan, torch.from_numpy(plan.words.copy()).to(device)))


# ---- cache ownership the engine core holds in serving -------------------

def _held_pages(arena) -> set:
    """Physical pages of ``arena`` that tests hold; those of the padding
    state block are never handed out."""
    if not hasattr(arena, "test_held_pages"):
        arena.test_held_pages = set(range(arena.grid.dummy_page * arena.grid.span("kv_cache")))
    return arena.test_held_pages


def _slot_pages(cache, slot: int) -> range:
    span = cache.arena.grid.span(cache.name)
    return range(slot * span, (slot + 1) * span)


def _take(cache, n: int) -> list:
    """The first ``n`` free slots: KV pages from the bottom of the arena,
    everything else from the top, as in serving."""
    held = _held_pages(cache.arena)
    order = range(cache.num_slots)
    slots = [s for s in (order if cache.name == "kv_cache" else reversed(order))
             if held.isdisjoint(_slot_pages(cache, s))][:n]
    assert len(slots) == n, f"no {n} free {cache.name} slots"
    for s in slots:
        held.update(_slot_pages(cache, s))
    return slots


def _give_back(cache, slots) -> None:
    held = _held_pages(cache.arena)
    for s in slots:
        pages = set(_slot_pages(cache, int(s)))
        assert pages <= held, f"{cache.name} slot {s} is not held"
        held -= pages


def take_pages(manager, n: int) -> list:
    """Claim ``n`` KV pages of ``manager`` or a segment (the engine core's
    job in serving)."""
    return _take(getattr(manager, "segment", manager).cache, n)


def return_pages(manager, pages) -> None:
    _give_back(getattr(manager, "segment", manager).cache, pages)


def take_blocks(segment, n: int, *, snapshot: bool = False) -> list:
    """Claim and reset ``n`` recurrent-state blocks (or snapshot blocks)."""
    blocks = _take(segment.snapshot_cache if snapshot else segment.cache, n)
    segment.reset_blocks(blocks)
    return blocks


def return_blocks(segment, blocks, *, snapshot: bool = False) -> None:
    # Slot 0 is the padding sentinel and never handed back.
    blocks = [b for b in blocks if b is not None and b != 0]
    if blocks:
        segment.reset_blocks(blocks)
        _give_back(segment.snapshot_cache if snapshot else segment.cache, blocks)


def install_ssm(manager, arena, caches) -> None:
    """Give ``manager`` the recurrent state of ``arena``'s caches, as its
    ``init`` does."""
    manager.cache_arena = arena
    manager.dummy_state = tuple(arena.grid.dummy_state)
    manager.ssm_segment = SSMSegment(
        manager.ssm_cache_config, state_cache=caches["ssm_state"],
        snapshot_cache=caches["ssm_snapshot"], window_cache=caches.get("ssm_window"))


def take_state(segment) -> list:
    """Claim a request's recurrent-state slots: a block, reset, and a window
    when the runner speculates."""
    slots = take_blocks(segment, 1)
    return slots if segment.window_cache is None else slots + _take(segment.window_cache, 1)


def return_state(segment, slots) -> None:
    return_blocks(segment, slots[:1])
    if slots[1:]:
        segment.reset_windows(slots[1:])
        _give_back(segment.window_cache, slots[1:])


def arena_for(layouts, size: int, *, device="cpu", fill=torch.zeros):
    """``(arena, caches by name)`` of at least ``size`` bytes, rounded up to
    whole KV slots."""
    grid = page_grid(layouts)
    slot = grid.slot_bytes(layouts[0].name)
    arena = CacheArena(
        fill(-(-size // slot) * slot, dtype=torch.uint8, device=device), grid)
    return arena, {layout.name: arena.register_cache(layout) for layout in layouts}
