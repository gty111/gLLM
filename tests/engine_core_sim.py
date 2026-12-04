"""CPU stand-ins for the GPU and the overlap worker.

The same request stream drives the Python ``OverlapScheduler`` and the Rust
``EngineCore``. A fake model writes every input token into its KV page and
samples from the context it reads back through the page table, so a wrong
page table, a page released while a launched step still reads it, or a
stale prefix hit changes the generated text. Each request's output must
match ``oracle`` -- greedy generation from the prompt alone.

With speculation, a verify row starts from the device's own accepted length
and last token, drafts ``k`` tokens (some deliberately wrong), and commits
the accepted drafts plus a bonus token. Draft tokens are written into the
KV cache like any input, so the scheduler must have reserved their pages.

A hybrid model also folds every input token into a recurrent state held in
the request's working block, and a row may copy its final state into a
prefix snapshot. A verify row leaves a checkpoint per input in its blocks
and keeps the accepted one. State blocks and KV pages share one arena, so
writing either clobbers whatever else occupied those arena pages; every row
checks that its state matches the context it reads back. Attention reads
whole pages and masks the unwritten slots arithmetically, so a KV page
whose arena pages held a state that was never zeroed (a NaN bit pattern,
once reinterpreted) poisons every row that reads it.

A multimodal prompt carries placeholder tokens; the model sees each image
through its content (``hash_prompt``), which is also what the prefix cache
keys on. With encoder disaggregation an image's embedding arrives late, and
a prefill that runs past ``Spec.gates``' current limit reads a missing
embedding.
"""
import dataclasses
import gzip
import hashlib
import json
import random
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

EOS = 2
# Image placeholder token and the embedding a row reads before it arrived.
PAD = 1
MISSING = 0
VOCAB = 50_000
PAGE_SIZE = 16

def collect_lag(pp):
    """Launches a step stays uncollected: the runner's ``overlap_depth``."""
    return 1 if pp == 1 else pp + 2

# Arena pages per KV page and per recurrent-state block.
KV_SPAN = 1
STATE_SPAN = 3
S0 = 1
# An unwritten KV slot over arena pages that last held a nonzero state.
POISON = -7


def fold(state, tok) -> int:
    return hash((state, tok)) & 0xFFFF_FFFF


def fold_all(tokens) -> int:
    s = S0
    for tok in tokens:
        s = fold(s, tok)
    return s


def model(context) -> int:
    """Next token as a deterministic function of the context."""
    h = hash(tuple(context)) & 0xFFFF_FFFF
    if h % 23 == 0:
        return EOS
    return 3 + h % (VOCAB - 3)


def draft(context) -> int:
    """The drafter: right two times in three."""
    tok = model(context)
    if hash((7, tuple(context))) % 3:
        return tok
    return 3 + (tok - 2) % (VOCAB - 3)


def oracle(prompt, output_len) -> List[int]:
    out: List[int] = []
    while len(out) < output_len:
        tok = model(list(prompt) + out)
        out.append(tok)
        if tok == EOS:
            break
    return out


@dataclass
class Spec:
    seq_id: int
    prompt: List[int]
    output_len: int
    arrive: int
    abort: Optional[int] = None
    # Multimodal: the prompt with each placeholder replaced by its image id.
    hash_prompt: Optional[List[int]] = None
    prompt_logprobs: bool = False
    # Encoder disaggregation: ``(tick, limit)`` prefill bounds; None lifts it.
    gates: List[tuple] = field(default_factory=list)

    @property
    def model_prompt(self) -> List[int]:
        return self.hash_prompt or self.prompt


def workload(seed, *, num_requests=24, shared_prefixes=3, max_prompt=150,
             max_output=40, span=30, abort_rate=0.0) -> List[Spec]:
    rng = random.Random(seed)
    prefixes = [[rng.randrange(3, VOCAB) for _ in range(rng.choice([16, 32, 48]))]
                for _ in range(shared_prefixes)]
    specs = []
    for sid in range(1, num_requests + 1):
        head = list(rng.choice(prefixes)) if rng.random() < 0.6 else []
        tail = [rng.randrange(3, VOCAB) for _ in range(rng.randrange(1, max_prompt))]
        arrive = rng.randrange(span)
        abort = arrive + rng.randrange(1, 20) if rng.random() < abort_rate else None
        specs.append(Spec(sid, head + tail, rng.randrange(1, max_output), arrive, abort))
    return specs


def followup_workload(seed, num_requests=16) -> List[Spec]:
    """Requests plus a later turn of each: earlier prompt, its full output,
    then new tokens. The later turn hits every page the first one closed,
    including a page closed by its final token."""
    base = workload(seed, num_requests=num_requests, max_output=40)
    rng = random.Random(seed + 1000)
    specs = list(base)
    for i, s in enumerate(base):
        turn = s.prompt + oracle(s.prompt, s.output_len)
        turn += [rng.randrange(3, VOCAB) for _ in range(rng.randrange(1, 20))]
        specs.append(Spec(num_requests + 1 + i, turn, rng.randrange(1, 20),
                          s.arrive + 60 + rng.randrange(30)))
    return specs


def mm_workload(seed, num_requests=24, disagg_rate=0.0) -> List[Spec]:
    """Prompts with image runs. Few distinct images and shared text heads,
    so the same placeholders often stand for different images; some prompts
    want prompt logprobs. A disaggregated request may prefill only up to its
    first image until the image's embedding arrives."""
    rng = random.Random(seed)
    heads = [[rng.randrange(3, VOCAB) for _ in range(rng.choice([8, 16, 24]))]
             for _ in range(2)]
    specs = []
    for sid in range(1, num_requests + 1):
        head = list(rng.choice(heads)) if rng.random() < 0.7 else []
        prompt, ids, spans = list(head), list(head), []
        for _ in range(rng.randrange(1, 3)):
            image = rng.randrange(3)
            n = rng.choice([8, 16, 20])
            spans.append(len(prompt))
            prompt += [PAD] * n
            ids += [VOCAB + 100 * image + j for j in range(n)]
            tail = [rng.randrange(3, VOCAB) for _ in range(rng.randrange(0, 20))]
            prompt += tail
            ids += tail
        arrive = rng.randrange(30)
        gates = []
        if rng.random() < disagg_rate:
            gates.append((arrive, spans[0]))
            if len(spans) > 1 and rng.random() < 0.5:
                gates.append((arrive + rng.randrange(1, 10), spans[1]))
            gates.append((gates[-1][0] + rng.randrange(1, 15), None))
        specs.append(Spec(sid, prompt, rng.randrange(1, 30), arrive, hash_prompt=ids,
                          prompt_logprobs=rng.random() < 0.15, gates=gates))
    return specs


def repeat_workload(seed, num_requests=16) -> List[Spec]:
    """Whole-page prompts that arrive again later: the repeat hits every
    prompt page, and the scheduler must still leave work to sample from."""
    base = workload(seed, num_requests=num_requests)
    rng = random.Random(seed + 2000)
    specs = []
    for s in base:
        n = max(PAGE_SIZE, len(s.prompt) // PAGE_SIZE * PAGE_SIZE)
        prompt = (s.prompt * 2)[:n]
        specs.append(Spec(s.seq_id, prompt, s.output_len, s.arrive))
        specs.append(Spec(num_requests + s.seq_id, list(prompt), rng.randrange(1, 20),
                          s.arrive + 40 + rng.randrange(30)))
    return specs


class Gpu:
    """Executes rows in launch order: apply state ops, write inputs to KV and
    state, then sample.

    ``rows`` are ``(key, ctx, qlen, inputs, page_table, samples, verify,
    blocks, snapshot)``. ``inputs`` is None when the first input is the
    device's last token. ``blocks`` are the request's working state blocks
    (empty without recurrent state); ``snapshot`` receives the row's final
    state unless it is -1. ``ops`` are ``(src, dst)`` restores, or resets
    when ``src`` is -1. Returns the committed tokens of each row.
    """

    def __init__(self):
        self.kv: Dict[int, List[Optional[int]]] = {}
        self.state: Dict[int, int] = {}
        self.pos: Dict[object, int] = {}
        self.last: Dict[object, int] = {}
        self.cohort: tuple = ()

    def _read(self, table, n):
        return [self.kv[table[p // PAGE_SIZE]][p % PAGE_SIZE] for p in range(n)]

    def _attend(self, table, n):
        """The context attention sees: every slot of the pages it covers."""
        for page in table[:(n + PAGE_SIZE - 1) // PAGE_SIZE]:
            assert POISON not in self.kv.get(page, ()), f"page {page} holds unzeroed state"
        return self._read(table, n)

    def _write(self, table, pos, tok):
        page = table[pos // PAGE_SIZE]
        if page not in self.kv:
            # The page's arena pages may have held a state block.
            lo, hi = page * KV_SPAN, (page + 1) * KV_SPAN
            dirty = False
            for blk in range(lo // STATE_SPAN, (hi - 1) // STATE_SPAN + 1):
                dirty |= self.state.pop(blk, 0) != 0
            self.kv[page] = [POISON if dirty else None] * PAGE_SIZE
        self.kv[page][pos % PAGE_SIZE] = tok

    def _set_state(self, blk, value):
        lo, hi = blk * STATE_SPAN, (blk + 1) * STATE_SPAN
        for page in range(lo // KV_SPAN, (hi - 1) // KV_SPAN + 1):
            self.kv.pop(page, None)
        self.state[blk] = value

    def _check_state(self, key, blk, table, n):
        got = self.state.get(blk)
        assert got == fold_all(self._read(table, n)), f"request {key}: stale state in block {blk}"
        return got

    def run(self, rows, ops=()) -> List[List[int]]:
        for src, dst in ops:
            if src < 0:
                self._set_state(dst, 0)
            else:
                assert src in self.state, f"restore from unwritten snapshot {src}"
                self._set_state(dst, self.state[src])
        staged = []
        for key, ctx, qlen, inputs, table, samples, verify, blocks, snapshot in rows:
            if verify:
                # The plan's context is an upper bound; the device knows
                # how much the previous step accepted.
                start = self.pos[key]
                assert start <= ctx, (key, start, ctx)
                assert start + qlen <= len(table) * PAGE_SIZE, "verify window has no page"
                context = self._read(table, start) + [self.last[key]]
                inputs = [self.last[key]]
                for _ in range(qlen - 1):
                    inputs.append(draft(context + inputs[1:]))
                ctx = start
            elif inputs is None:
                assert self.pos[key] == ctx, (key, self.pos[key], ctx)
                inputs = [self.last[key]]
            assert len(inputs) == qlen
            for i, tok in enumerate(inputs):
                self._write(table, ctx + i, tok)
            posts = []
            if blocks:
                # Several blocks hold one checkpoint per verify input; a
                # single block keeps only the accepted state.
                checkpoints = len(blocks) > 1
                assert not (verify and checkpoints) or qlen <= len(blocks), \
                    "verify window has no state block"
                s = S0 if ctx == 0 else self._check_state(key, blocks[0], table, ctx)
                for i, tok in enumerate(inputs):
                    s = fold(s, tok)
                    posts.append(s)
                    if verify and checkpoints:
                        self._set_state(blocks[i], s)
                if not verify:
                    self._set_state(blocks[0], s)
                if snapshot >= 0:
                    self._set_state(snapshot, s)
            staged.append((key, ctx, inputs, table, samples, verify, blocks, posts))
        out = []
        for key, ctx, inputs, table, samples, verify, blocks, posts in staged:
            if not samples:
                out.append([])
                continue
            n = ctx + 1 if verify else ctx + len(inputs)
            committed = [model(self._attend(table, n))]
            if verify:
                for i in range(1, len(inputs)):
                    if inputs[i] != committed[-1]:
                        break
                    committed.append(model(self._attend(table, n + i)))
            self.pos[key] = n - 1 + len(committed)
            self.last[key] = committed[-1]
            if verify and blocks:
                # Keep the state after the last accepted input.
                na = len(committed) - 1
                if len(blocks) > 1:
                    assert self.state[blocks[na]] == posts[na]
                self._set_state(blocks[0], posts[na])
            out.append(committed)
        verified = tuple(r[0] for r in rows if r[6])
        if verified:
            self.cohort = verified
        return out


class Embedder:
    """The runner's input embedding: an image placeholder becomes its image
    id once that image's embedding has arrived."""

    def __init__(self):
        self.specs: Dict[int, Spec] = {}
        self.limits: Dict[int, int] = {}

    def admit(self, admits, gates):
        for s in admits:
            self.specs[s.seq_id] = s
        for sid, limit in gates:
            if limit is None:
                self.limits.pop(sid, None)
            else:
                self.limits[sid] = limit

    def __call__(self, seq_id, start, tokens):
        spec = self.specs[seq_id]
        if spec.hash_prompt is None:
            return list(tokens)
        limit = self.limits.get(seq_id)
        out = []
        for pos, tok in enumerate(tokens, start):
            if pos < len(spec.prompt) and spec.prompt[pos] == PAD:
                tok = MISSING if limit is not None and pos >= limit else spec.hash_prompt[pos]
            out.append(tok)
        return out


class Policy:
    """The runner's speculation choices, identical for both drivers as long
    as they ask the same questions in the same order."""

    def __init__(self):
        self.asked = 0

    def speculate(self, seq_ids) -> bool:
        self.asked += 1
        return hash((1, tuple(seq_ids), self.asked)) % 4 != 0

    def can_chain(self, seq_ids, cohort) -> bool:
        self.asked += 1
        if len(set(seq_ids)) != len(seq_ids) or not set(seq_ids) <= set(cohort):
            return False
        return hash((2, tuple(seq_ids), self.asked)) % 5 != 0


@dataclass
class Trace:
    plans: List[list] = field(default_factory=list)
    events: List[tuple] = field(default_factory=list)
    outputs: Dict[int, List[int]] = field(default_factory=dict)
    finished: set = field(default_factory=set)
    errors: set = field(default_factory=set)

    def record(self, seq_ids, tokens, free_ids, errors):
        tokens = [tuple(t) if isinstance(t, list) else (t,) for t in tokens]
        self.events.append((tuple(seq_ids), tuple(tokens), tuple(free_ids),
                            tuple(sorted(errors))))
        for sid, toks in zip(seq_ids, tokens):
            self.outputs.setdefault(sid, []).extend(toks)
        self.finished.update(free_ids)
        self.errors.update(errors)


# ---- recorded reference traces ------------------------------------------
#
# The steps the core must take for each replay configuration, recorded from
# a reference driver. ``tests/record_engine_core_golden.py`` rewrites them.

GOLDEN = Path(__file__).with_name("engine_core_golden.json.gz")
# While recording: the driver class whose traces become the reference.
RECORD = None
_golden: Optional[dict] = None


def _golden_key(kw, specs) -> str:
    raw = json.dumps([sorted(kw.items()), [dataclasses.astuple(s) for s in specs]])
    return hashlib.sha1(raw.encode()).hexdigest()


def normal(trace) -> dict:
    """A trace as stored: plans, events and errors with JSON's types."""
    return json.loads(json.dumps(
        {"plans": trace.plans, "events": trace.events, "errors": sorted(trace.errors)}))


def reference(kw, specs) -> dict:
    """The recorded trace of driver arguments ``kw`` on ``specs``."""
    global _golden
    key = _golden_key(kw, specs)
    if RECORD is not None:
        if _golden is None:
            _golden = {}
        _golden[key] = normal(run(RECORD(**kw), specs))
        return _golden[key]
    if _golden is None:
        with gzip.open(GOLDEN, "rt") as f:
            _golden = json.load(f)
    if key not in _golden:
        raise KeyError(f"no recorded trace for {sorted(kw.items())}; "
                       "run tests/record_engine_core_golden.py")
    return _golden[key]


def save_reference() -> int:
    """Write every trace recorded in this process; returns how many."""
    with gzip.GzipFile(GOLDEN, "wb", compresslevel=9, mtime=0) as f:
        f.write(json.dumps(_golden, sort_keys=True, separators=(",", ":")).encode())
    return len(_golden)


def run(driver, specs, max_ticks=5000) -> Trace:
    by_tick: Dict[int, list] = {}
    for spec in specs:
        by_tick.setdefault(spec.arrive, []).append(("admit", spec))
        if spec.abort is not None:
            by_tick.setdefault(spec.abort, []).append(("abort", spec))
        for at, limit in spec.gates:
            by_tick.setdefault(at, []).append(("gate", (spec.seq_id, limit)))
    pending = len(specs)
    for tick in range(max_ticks):
        actions = by_tick.get(tick, [])
        driver.tick([s for a, s in actions if a == "admit"],
                    [s.seq_id for a, s in actions if a == "abort"],
                    [g for a, g in actions if a == "gate"])
        done = driver.trace.finished
        if tick > max(by_tick, default=0) and len(done) == pending and driver.idle():
            return driver.trace
    raise AssertionError("workload did not finish")


# ---- Python scheduler ---------------------------------------------------

def _ssm_segment(arena, ops):
    """``SSMSegment`` allocation over the arena; tensor work is recorded."""
    from gllm.runtime.memory_manager import SSMSegment

    class SimSSMSegment(SSMSegment):
        def __init__(self):
            self.cache_arena = arena
            self.arena_type = "ssm_state"
            self.snapshot_arena_type = "ssm_snapshot"
            self._reserve_dummy_slot()

        def _reset_block(self, block):
            pass

        def allocate_block_table(self, n):
            blocks = super().allocate_block_table(n)
            ops.extend((-1, b) for b in blocks or ())
            return blocks

        def allocate_block(self):
            block = super().allocate_block()
            if block is not None:
                ops.append((-1, block))
            return block

        # Freed state is zeroed too, before its arena pages can be reused.
        def free_block(self, block):
            if block is not None and block != self.dummy_working_slot:
                ops.append((-1, block))
            super().free_block(block)

        def free_block_table(self, blocks):
            ops.extend((-1, int(b)) for b in blocks or ()
                       if b is not None and int(b) != self.dummy_working_slot)
            super().free_block_table(blocks)

        def free_snapshot(self, slot):
            if slot is not None and slot != self.dummy_working_slot:
                ops.append((-1, slot))
            super().free_snapshot(slot)

        def copy_state(self, src_kind, src_slot, dst_kind, dst_slot):
            ops.append((src_slot, dst_slot))

    return SimSSMSegment()


def _compressor_segment(arena, ops):
    """``RecurrentStateSegment`` allocation for compressor state."""
    from gllm.runtime.memory_manager import RecurrentStateSegment

    class SimCompressorSegment(RecurrentStateSegment):
        def __init__(self):
            self.cache_arena = arena
            self.arena_type = "dsv4_state"
            self._reserve_dummy_slot()

        def _reset_block(self, block):
            pass

        def allocate_block(self):
            block = super().allocate_block()
            if block is not None:
                ops.append((-1, block))
            return block

        def free_block(self, block):
            if block is not None and block != self.dummy_working_slot:
                ops.append((-1, block))
            super().free_block(block)

    return SimCompressorSegment()


def _manager(pages, prefix, *, state=None, state_kind="ssm", spec_k=0, ops=None):
    import torch

    from gllm.runtime.cache_arena import CacheArena
    from gllm.runtime.memory_manager import (
        MemoryManager, PrefixMemoryManager, PrefixSegment, Segment,
    )

    base = MemoryManager(0.85, num_layers=1, dtype=torch.bfloat16, page_size=PAGE_SIZE,
                         kv_head_num=1, kv_head_dim=8, vocab_size=1024)
    layout = base._kv_cache_layout()
    arena = CacheArena(torch.empty(pages * layout.entry_bytes, dtype=torch.uint8),
                       physical_page_bytes=layout.entry_bytes)
    cache = arena.register_cache(layout)
    if state is not None:
        names = ("ssm_state", "ssm_snapshot") if state_kind == "ssm" else ("dsv4_state",)
        for name in names:
            arena.register_cache_type(name, STATE_SPAN * layout.entry_bytes, prefer_high=True)
    if prefix:
        segment = PrefixSegment(1, PAGE_SIZE, 1, 8, False, cache)
        arena.allocator.set_evictor(cache.name, segment.evict_arena_slot)
        manager = PrefixMemoryManager.__new__(PrefixMemoryManager)
    else:
        segment = Segment(1, PAGE_SIZE, 1, 8, False, cache)
        manager = MemoryManager.__new__(MemoryManager)
    manager.segment = segment
    manager.page_size = PAGE_SIZE
    manager.num_pages = pages
    manager.ssm_segment = manager.dsv4_state_segment = None
    manager.ssm_cache_config = manager.dsv4_state_cache_config = None
    manager.speculative_num_draft_tokens = spec_k
    manager.num_allocated_pages = manager.num_hit_pages = 0
    manager._rep_pool = None
    manager._rep_free_slots = None
    manager._pending_ssm_restores = {}
    manager._ssm_restore_pins = {}
    if state is not None and state_kind == "compressor":
        manager.dsv4_state_cache_config = object()
        manager.dsv4_state_segment = _compressor_segment(arena, ops)
    elif state is not None:
        manager.ssm_cache_config = object()
        manager.ssm_segment = _ssm_segment(arena, ops)
        if prefix:
            segment.ssm_segment = manager.ssm_segment
            segment.ssm_snapshot_stride = state
            arena.allocator.set_reclaimer(
                "ssm_snapshot", segment.reclaim_one_ssm_snapshot,
                segment.num_reclaimable_ssm_snapshots)
    return manager


def _plan_record(rows, ops):
    """What both drivers must agree on for one launched step."""
    return ([(r[0], r[1], r[2], tuple(r[4]), r[6], tuple(r[7]), r[8]) for r in rows], ops)


LIMITS = dict(maxd=8, maxp=64, max_num_batched_tokens=64, minp=1, iterp=1,
              init_new_token_ratio=0.1, min_new_token_ratio=0.1)


class PyDriver:
    """``OverlapWorker.run_pp0`` around the Python ``OverlapScheduler``."""

    def __init__(self, *, pages, prefix, method, spec_k=0, spec_max_batch=0, state=None,
                 state_kind="ssm", pp=1):
        from gllm.scheduling.scheduler import OverlapScheduler

        self.lag = collect_lag(pp)
        self.ops = []
        self.state = state
        self.mm = _manager(pages, prefix, state=state, state_kind=state_kind, spec_k=spec_k,
                           ops=self.ops)
        self.embed = Embedder()

        def precompute_hash(seq):
            spec = self.embed.specs[seq.seq_id]
            if spec.hash_prompt is not None and seq.hash_token_ids is None:
                seq.hash_token_ids = list(spec.hash_prompt)
        self.pages = pages
        self.spec_k = spec_k
        self.spec_max_batch = spec_max_batch
        runner = SimpleNamespace(
            memory_manager=self.mm, page_size=PAGE_SIZE, mtp_enabled=spec_k > 0,
            speculative_num_draft_tokens=spec_k, mtp_max_batch=spec_max_batch,
            model=SimpleNamespace(mtp=object() if spec_k else None),
            free=self.mm.free, _mm_precompute_hash=precompute_hash,
            disagg_prefill_limit=lambda seq: self.embed.limits.get(seq.seq_id),
            register_decode_page_hash=self.mm.register_decode_boundary, **LIMITS,
        )
        # The core speculates only on rows whose verify window the scheduler
        # reserved; the stand-in runner notes when the scheduler did.
        reserve = self.mm.pre_allocate_page_for_lengths

        def pre_allocate_page_for_lengths(seqs, lengths):
            self._window_reserved |= bool(seqs)
            reserve(seqs, lengths)

        self.mm.pre_allocate_page_for_lengths = pre_allocate_page_for_lengths
        self._window_reserved = False
        self.sched = OverlapScheduler(pp, runner, method)
        self.sched.log = False
        self.sched.preemption_barrier = self.barrier
        self.gpu = Gpu()
        self.policy = Policy()
        self.trace = Trace()
        self.prefetched = None
        self.reserved = False
        self.in_flight = deque()
        self.mtp_pending = deque()
        self.pending_frees = []

    def _emit(self, ipc):
        if ipc is not None:
            self.trace.record(ipc.act_schedule_ids, ipc.next_tokens, ipc.free_ids,
                              ipc.request_errors)

    def _launch(self, seqs, verify_ids=()):
        """Launch ``seqs``. Like the runner's input staging, a prefill row
        that ends on a page boundary reserves that page's state snapshot
        here, and the snapshot is published once the step is enqueued."""
        width = 1 + self.spec_k
        segment = self.mm.segment
        reserve = getattr(segment, "reserve_ssm_snapshot", None) if self.state else None
        rows, captures = [], []
        for seq in seqs:
            verify = seq.seq_id in verify_ids
            ctx = seq.computed_token_num
            qlen = width if verify else seq.to_compute_token_num
            device = verify or seq.computed_prompt
            inputs = None if device else self.embed(seq.seq_id, ctx, seq.token_ids[ctx:ctx + qlen])
            table = list(seq.page_table)
            blocks = ()
            if self.state is not None:
                blocks = tuple(seq.ssm_block_table or [seq.recurrent_state_slot])
                assert None not in blocks
            snapshot = -1
            end = ctx + qlen
            if reserve is not None and not device and end % PAGE_SIZE == 0 \
                    and end // PAGE_SIZE <= len(table):
                page = table[end // PAGE_SIZE - 1]
                slot = reserve(page, end)
                if slot is not None:
                    snapshot = slot
                    captures.append((page, slot))
            rows.append((seq.seq_id, ctx, qlen, inputs, table,
                         verify or ctx + qlen >= seq.prompt_len, verify, blocks, snapshot))
        ops = tuple(self.ops)
        self.ops.clear()
        self.trace.plans.append(_plan_record(rows, ops))
        out = self.gpu.run(rows, ops)
        for page, slot in captures:
            segment.publish_ssm_snapshot(page, slot)
        return out

    # ---- ordinary overlap ----

    def _collect(self, entry):
        for seq in entry["release_after"]:
            self.mm.free(seq)
        self._emit(self.sched.process_output_finalize(
            entry["deferred"], entry["tokens"], defer_frees=self.pending_frees))

    def _scheduled_prefill_ids(self):
        return {s.seq_id for s in self.prefetched or () if not s.computed_prompt}

    def drain(self):
        while self.in_flight:
            self._collect(self.in_flight.popleft())
        scheduled = self._scheduled_prefill_ids()
        kept = []
        for seq in self.pending_frees:
            if seq.seq_id in scheduled:
                kept.append(seq)
            else:
                self.mm.free(seq)
        self.pending_frees[:] = kept

    # ---- speculation ----

    def _collect_mtp(self, entry, defer=None):
        for seq in entry["release_after"]:
            self.mm.free(seq)
        entry["release_after"].clear()
        self._emit(self.sched.process_mtp_output_finalize(
            entry["deferred"], entry["tokens"], defer_frees=defer))

    def drain_mtp(self):
        while self.mtp_pending:
            self._collect_mtp(self.mtp_pending.popleft())

    def _plan_mtp(self):
        if not self.spec_k or not self.prefetched:
            return None
        decode = []
        for seq in self.prefetched:
            if not seq.computed_prompt:
                break
            decode.append(seq.seq_id)
        n = len(decode)
        fits = (n > 0 and self.reserved
                and n * (1 + self.spec_k) <= LIMITS["max_num_batched_tokens"]
                and (self.spec_max_batch == 0 or n <= self.spec_max_batch))
        return tuple(decode) if fits and self.policy.speculate(decode) else None

    def _run_mtp(self, decode_ids):
        self.drain()
        if self.prefetched is None:
            self.build()
            return
        seqs = self._filter(self.prefetched)
        self.prefetched = None
        if not seqs:
            self.drain_mtp()
            self.build()
            return
        decode = [s for s in seqs if s.seq_id in decode_ids]
        if not decode:
            self.drain_mtp()
            self.prefetched = [s for s in seqs if s.seq_id not in decode_ids]
            return
        self._launch_mtp(seqs, decode)

    def _launch_mtp(self, seqs, decode):
        decode_ids = {s.seq_id for s in decode}
        prev = self.mtp_pending[0] if self.mtp_pending else None
        chain = prev is not None and self.policy.can_chain(
            [s.seq_id for s in decode], self.gpu.cohort)
        if prev is not None and not chain:
            self.drain_mtp()
            seqs = self._filter(seqs)
            if not seqs:
                self.build()
                return
            decode = [s for s in seqs if s.seq_id in decode_ids]
            if not decode:
                self.prefetched = [s for s in seqs if s.seq_id not in decode_ids]
                return
        tokens = self._launch(seqs, {s.seq_id for s in decode})
        self.sched.note_launched(seqs)
        current = dict(seqs=seqs, tokens=tokens, release_after=list(self.pending_frees))
        self.pending_frees.clear()
        if chain:
            assert self.mtp_pending.popleft() is prev
            self._collect_mtp(prev, defer=current["release_after"])
        current["deferred"] = self.sched.process_mtp_output_deferred(
            decode_rows=len(decode), width=1 + self.spec_k)
        self.mtp_pending.append(current)
        self.build()

    # ---- worker ----

    def barrier(self):
        launched = bool(self.in_flight or self.mtp_pending)
        held = len(self.pending_frees)
        self.drain()
        self.drain_mtp()
        return launched or len(self.pending_frees) < held

    def build(self):
        self._window_reserved = False
        seqs = self.sched.schedule_once()
        self.sched.consume_pending_follower_frees()
        self.prefetched = seqs or None
        self.reserved = self._window_reserved

    def _filter(self, seqs):
        """``OverlapWorker._filter_prefetched_freed``."""
        def dropped(s):
            return getattr(s, "_overlap_freed", False) and s.computed_prompt

        if not any(dropped(s) for s in seqs):
            return seqs
        kept = [s for s in seqs if not dropped(s)]
        running = self.sched.batch_running
        if running and running[-1] is seqs:
            if kept:
                running[-1] = kept
            else:
                running.pop()
        return kept

    def _refresh(self):
        if self.prefetched is not None:
            self.prefetched = self._filter(self.prefetched) or None

    def check_aborts(self):
        """``OverlapWorker.check_abort_seqs`` around the scheduler helpers."""
        aborts = self.sched.abort_ids
        if not aborts:
            self._emit(self.sched.check_abort_seqs())
            return
        groups = [self.pending_frees]
        groups.extend(entry["seqs"] for entry in self.in_flight)
        for entry in self.mtp_pending:
            groups.extend((entry["release_after"], entry["seqs"]))
        if self.prefetched is not None:
            groups.append(self.prefetched)
        newest, objects = self.sched.abort_owners(groups)
        settle = bool(aborts.intersection(newest))
        if settle:
            self.drain()
            self.drain_mtp()
            self.sched.requeue_abort_owners(newest)
        pending = set(aborts)
        self._emit(self.sched.check_abort_seqs(
            defer_ids=self._scheduled_prefill_ids(), defer_frees=self.pending_frees))
        if settle:
            self.sched.mark_retired_copies(objects, pending - aborts)
            self._refresh()

    def tick(self, admits, aborts, gates=()):
        from gllm.runtime.sequence import GenerationSequence

        self.embed.admit(admits, gates)
        self.sched.add_new_requests([
            GenerationSequence(s.seq_id, list(s.prompt), [EOS], output_len=s.output_len,
                               prompt_logprobs_enabled=s.prompt_logprobs)
            for s in admits
        ])
        if aborts:
            self.sched.add_abort_ids(aborts)
        self.check_aborts()
        if self.prefetched is None:
            self.build()
        decode_ids = self._plan_mtp()
        if self.mtp_pending and decode_ids is None:
            self.drain_mtp()
            self._refresh()
            if self.prefetched is None:
                self.build()
                return
            decode_ids = self._plan_mtp()
        if decode_ids is not None:
            self._run_mtp(decode_ids)
            return
        seqs = self.prefetched
        if seqs is not None:
            self.prefetched = None
            tokens = [row[0] if row else 0 for row in self._launch(seqs)]
            deferred = self.sched.process_output_deferred(list(range(1, len(seqs) + 1)))
            entry = dict(seqs=list(seqs), tokens=tokens, deferred=deferred,
                         release_after=list(self.pending_frees))
            self.pending_frees.clear()
            self.in_flight.append(entry)
            while len(self.in_flight) > self.lag:
                self._collect(self.in_flight.popleft())
        else:
            self.drain()
        self.build()

    def idle(self):
        return (self.prefetched is None and not self.in_flight and not self.mtp_pending
                and not self.sched.seqs_to_prefill and not self.sched.seqs_to_decode)

    def num_free_pages(self):
        return self.mm.get_num_free_pages()


# ---- Rust engine core ---------------------------------------------------

class RustDriver:
    """``EngineCore.tick`` with this object as its runner."""

    def __init__(self, *, pages, prefix, method, spec_k=0, spec_max_batch=0, state=None,
                 state_kind="ssm", pp=1):
        from gllm._engine_core import EngineCore

        hybrid = {}
        if state is not None:
            hybrid = dict(kv_span=KV_SPAN, state_span=STATE_SPAN, snapshot_stride=state,
                          state_kind=state_kind)
        self.embed = Embedder()
        self.core = EngineCore(page_size=PAGE_SIZE, num_pages=pages, prefix_cache=prefix,
                               schedule_method=method, spec_k=spec_k,
                               spec_max_batch=spec_max_batch, collect_lag=collect_lag(pp),
                               pp_size=pp,
                               **hybrid, **LIMITS)
        self.gpu = Gpu()
        self.policy = Policy()
        self.trace = Trace()
        self.results: Dict[int, List[List[int]]] = {}
        # Runner-side views rebuilt only from plan deltas.
        self.seq_of: Dict[int, int] = {}
        self.tables: Dict[int, List[int]] = {}
        self.blocks: Dict[int, tuple] = {}

    def _apply(self, plan):
        for r in plan["released"]:
            self.seq_of.pop(r)
            self.tables.pop(r, None)
            self.blocks.pop(r, None)
        for r, sid in plan["admitted"]:
            assert r not in self.seq_of, "slot reused before release"
            self.seq_of[r] = sid
            self.tables[r] = []
        for r in plan["page_reset"]:
            self.tables[r] = []
        at = 0
        for r, off, n in zip(plan["page_req"], plan["page_offset"], plan["page_count"]):
            table = self.tables[r]
            assert len(table) == off, "page delta out of order"
            table.extend(plan["pages"][at:at + n])
            at += n
        reqs, blocks = plan["state_req"], plan["state_blocks"]
        if reqs:
            w = len(blocks) // len(reqs)
            for i, r in enumerate(reqs):
                self.blocks[r] = tuple(blocks[i * w:(i + 1) * w])

    # ---- runner ----

    def launch(self, plan):
        self._apply(plan)
        verify_width = plan["decode_width"] > 1
        rows, at = [], 0
        for i, r in enumerate(plan["req"]):
            ctx, qlen = plan["ctx"][i], plan["qlen"][i]
            device = plan["device_input"][i]
            if device:
                inputs = None
            else:
                inputs = self.embed(self.seq_of[r], ctx, plan["tokens"][at:at + qlen])
                at += qlen
            snapshot = plan["snapshot"][i] if plan["snapshot"] else -1
            rows.append((self.seq_of[r], ctx, qlen, inputs, list(self.tables[r]),
                         plan["samples"][i], device and verify_width,
                         self.blocks.get(r, ()), snapshot))
        ops = tuple(tuple(op) for op in plan["state_ops"])
        self.trace.plans.append(_plan_record(rows, ops))
        assert plan["step"] not in self.results
        self.results[plan["step"]] = self.gpu.run(rows, ops)

    def collect(self, step):
        assert step == min(self.results), "collected out of order"
        return self.results.pop(step)

    def speculate(self, seq_ids):
        return self.policy.speculate(seq_ids)

    def can_chain(self, seq_ids):
        return self.policy.can_chain(seq_ids, self.gpu.cohort)

    # ---- driver ----

    def tick(self, admits, aborts, gates=()):
        self.embed.admit(admits, gates)
        for s in admits:
            self.core.add_request(s.seq_id, list(s.prompt), [EOS], s.output_len, False,
                                  hash_prompt=s.hash_prompt, prompt_logprobs=s.prompt_logprobs)
        for sid, limit in gates:
            self.core.set_prefill_limit(sid, limit)
        if aborts:
            self.core.add_aborts(aborts)
        self.core.tick(self)
        for seq_ids, tokens, free_ids, errors in self.core.take_outputs():
            self.trace.record(seq_ids, tokens, free_ids, dict(errors))

    def idle(self):
        return self.core.idle() and self.core.num_live_requests() == 0

    def num_free_pages(self):
        return self.core.num_free_pages()
