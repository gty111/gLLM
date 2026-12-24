"""Staged MTP verify steps for tests that drive the runner without a worker."""
import numpy as np
import torch

from gllm.runtime.cache_arena import CacheArena, page_grid
from gllm.runtime.core_plan import DeviceStep, Plan
from gllm._worker import encode_host_rows, pack_sampling as _pack
from gllm.runtime.input_data import InputData, RowLayout, sample_flags


def commit(seq, token):
    """Append an output token to a test's record, which stands for the
    engine core's history too (a worker's records keep only the prompt)."""
    prompt_len = seq.prompt_len
    seq.token_ids = seq.token_ids + [token]
    seq.prompt_len = prompt_len


def pack_sampling(seqs, vocab_size):
    """``int32 [5, n]``: the rows' settings as the engine core packs a
    host-built step's."""
    return np.frombuffer(_pack(seqs, vocab_size), dtype=np.int32).reshape(5, len(seqs))


def sample_rows(seqs, vocab_size=1 << 16, reqs=None):
    """The host fields the sampler reads for ``seqs``, as one staged step
    of sampling rows names them: their packed flags, request slots
    (``reqs``, ``0..n-1`` by default) and that each row samples."""
    n = len(seqs)
    sampling = pack_sampling(seqs, vocab_size).reshape(-1)
    return dict(
        sample_flags=sample_flags(sampling, 0, n), sample_first_row=0,
        row_req_cpu=np.asarray(range(n) if reqs is None else reqs, dtype=np.int64),
        row_samples_cpu=np.ones(n, dtype=np.int64), needs_repetition_penalty=False,
    )


def recorded_state(seqs, width):
    """``[n, width]`` recurrent-state blocks that tests record on their
    sequences (``state_blocks``, or the single ``state_slot``), as the
    engine core's plan would name them; padding block 0 where none is
    recorded. ``None`` when ``width`` is 0."""
    if not width:
        return None
    state = np.zeros((len(seqs), width), dtype=np.int64)
    for i, seq in enumerate(seqs):
        blocks = getattr(seq, "state_blocks", None)
        if blocks is not None and len(blocks) == width:
            state[i] = blocks
        else:
            state[i, 0] = getattr(seq, "state_slot", None) or 0
    return state


def recorded_layout(data, seqs) -> RowLayout:
    """The rows of ``seqs`` as an engine core would lay them out, from the
    pages (``page_table``) and state blocks tests record on their sequences:
    row ``i`` of the device page table holds row ``i``'s pages."""
    tables = data.memory_manager._device_page_tables
    pages = np.asarray([len(s.page_table) for s in seqs], dtype=np.int64)
    for i, seq in enumerate(seqs):
        if seq.page_table:
            tables.table[i, :len(seq.page_table)] = torch.tensor(
                seq.page_table, dtype=torch.int32)
    return RowLayout(np.arange(len(seqs), dtype=np.int64), pages,
                     recorded_state(seqs, data.state_width()))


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


class RecordedInputData(InputData):
    """Host staging of the spans, pages and state blocks the test recorded
    on each sequence, for tests that drive the runner without an engine
    core."""

    def stage_sequences(self, seqs, rows=None, *, layout=None, **kwargs):
        if rows is None:
            rows = recorded_rows(seqs)
        if layout is None:
            layout = recorded_layout(self, seqs)
        return super().stage_sequences(seqs, rows, layout=layout, **kwargs)

    def stage_and_set_input(self, seqs, rows=None, **kwargs):
        self.stage_sequences(seqs, rows, **kwargs)
        self.copy_to_input_buffer()


def staged_verify_step(seqs, vocab_size, width, *, ctx=None, device="cuda"):
    """``(plan, DeviceStep)`` of a decode-only verify step over ``seqs``, as
    the worker hands it to the runner: ``width`` ids per row, the context
    before each row's uncached last token (``ctx``, default the records')
    and the rows' sampling parameters, and the records' recurrent-state
    blocks when they hold any; the host section names the records' ids and
    request slots. Page-table rows are 0."""
    n = len(seqs)
    ctx = [len(s.token_ids) - 1 for s in seqs] if ctx is None else list(ctx)
    blocks = [getattr(s, "state_blocks", None) for s in seqs]
    state = (np.asarray(blocks, dtype=np.int64)
             if blocks and all(b is not None for b in blocks) else np.zeros((n, 0), dtype=np.int64))
    words = np.frombuffer(encode_host_rows(
        seqs, ctx, [[0] * width] * n, vocab_size=vocab_size,
        layout=(np.zeros(n, dtype=np.int64).tobytes(), np.ones(n, dtype=np.int64).tobytes(),
                state.tobytes()),
        state_width=state.shape[1], num_decode=n, decode_width=width,
    ), dtype=np.int64).copy()
    plan = Plan(None, words)
    # The rows' requests, as the engine core names them.
    plan.view("seq")[:] = [getattr(s, "seq_id", 0) for s in seqs]
    plan.view("req")[:] = [getattr(s, "slot", None) or 0 for s in seqs]
    return plan, DeviceStep(plan, torch.from_numpy(plan.words.copy()).to(device))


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


def arena_for(layouts, size: int, *, device="cpu", fill=torch.zeros):
    """``(arena, caches by name)`` of at least ``size`` bytes, rounded up to
    whole KV slots."""
    grid = page_grid(layouts)
    slot = grid.slot_bytes(layouts[0].name)
    arena = CacheArena(
        fill(-(-size // slot) * slot, dtype=torch.uint8, device=device), grid)
    return arena, {layout.name: arena.register_cache(layout) for layout in layouts}
