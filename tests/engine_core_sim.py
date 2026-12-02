"""CPU stand-ins for the GPU and the overlap worker.

The same request stream drives the Python ``OverlapScheduler`` and the Rust
``EngineCore``. A fake model writes every input token into its KV page and
samples from the context it reads back through the page table, so a wrong
page table, a page released while a launched step still reads it, or a
stale prefix hit changes the generated text. Each request's output must
match ``oracle`` -- greedy generation from the prompt alone.
"""
import random
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Dict, List, Optional

EOS = 2
VOCAB = 50_000
PAGE_SIZE = 16
# The overlap worker retires a launched step one launch later (PP = 1).
COLLECT_LAG = 1


def model(context) -> int:
    """Next token as a deterministic function of the context."""
    h = hash(tuple(context)) & 0xFFFF_FFFF
    if h % 23 == 0:
        return EOS
    return 3 + h % (VOCAB - 3)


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


class Gpu:
    """Executes rows in launch order: write inputs to KV, then sample."""

    def __init__(self):
        self.kv: Dict[int, List[Optional[int]]] = {}
        self.last: Dict[object, int] = {}

    def run(self, rows) -> List[int]:
        for key, ctx, qlen, inputs, table, _ in rows:
            if inputs is None:
                inputs = [self.last[key]]
            assert len(inputs) == qlen
            for i, tok in enumerate(inputs):
                pos = ctx + i
                page = self.kv.setdefault(table[pos // PAGE_SIZE], [None] * PAGE_SIZE)
                page[pos % PAGE_SIZE] = tok
        out = []
        for key, ctx, qlen, _, table, samples in rows:
            if not samples:
                out.append(0)
                continue
            context = [self.kv[table[p // PAGE_SIZE]][p % PAGE_SIZE] for p in range(ctx + qlen)]
            tok = model(context)
            self.last[key] = tok
            out.append(tok)
        return out


@dataclass
class Trace:
    plans: List[list] = field(default_factory=list)
    events: List[tuple] = field(default_factory=list)
    outputs: Dict[int, List[int]] = field(default_factory=dict)
    finished: set = field(default_factory=set)
    errors: set = field(default_factory=set)

    def record(self, seq_ids, tokens, free_ids, errors):
        self.events.append((tuple(seq_ids), tuple(tokens), tuple(free_ids),
                            tuple(sorted(errors))))
        for sid, tok in zip(seq_ids, tokens):
            self.outputs.setdefault(sid, []).append(tok)
        self.finished.update(free_ids)
        self.errors.update(errors)


def run(driver, specs, max_ticks=5000) -> Trace:
    by_tick: Dict[int, list] = {}
    for spec in specs:
        by_tick.setdefault(spec.arrive, []).append(("admit", spec))
        if spec.abort is not None:
            by_tick.setdefault(spec.abort, []).append(("abort", spec))
    pending = len(specs)
    for tick in range(max_ticks):
        actions = by_tick.get(tick, [])
        driver.tick([s for a, s in actions if a == "admit"],
                    [s.seq_id for a, s in actions if a == "abort"])
        done = driver.trace.finished
        if tick > max(by_tick, default=0) and len(done) == pending and driver.idle():
            return driver.trace
    raise AssertionError("workload did not finish")


# ---- Python scheduler ---------------------------------------------------

def _manager(pages, prefix):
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
    manager.num_allocated_pages = manager.num_hit_pages = 0
    manager._rep_pool = None
    manager._rep_free_slots = None
    manager._pending_ssm_restores = {}
    return manager


LIMITS = dict(maxd=8, maxp=64, max_num_batched_tokens=64, minp=1, iterp=1,
              init_new_token_ratio=0.1, min_new_token_ratio=0.1)


class PyDriver:
    """The overlap worker's tick around the Python ``OverlapScheduler``."""

    def __init__(self, *, pages, prefix, method):
        from gllm.scheduling.scheduler import OverlapScheduler

        self.mm = _manager(pages, prefix)
        self.pages = pages
        runner = SimpleNamespace(
            memory_manager=self.mm, page_size=PAGE_SIZE, mtp_enabled=False,
            free=self.mm.free, _mm_precompute_hash=lambda seq: None,
            disagg_prefill_limit=lambda seq: None,
            register_decode_page_hash=self.mm.register_decode_boundary, **LIMITS,
        )
        self.sched = OverlapScheduler(1, runner, method)
        self.sched.log = False
        self.sched.preemption_barrier = self.barrier
        self.gpu = Gpu()
        self.trace = Trace()
        self.prefetched = None
        self.in_flight = deque()
        self.pending_frees = []

    def _emit(self, ipc):
        if ipc is not None:
            self.trace.record(ipc.act_schedule_ids, ipc.next_tokens, ipc.free_ids,
                              ipc.request_errors)

    def _collect(self, entry):
        for seq in entry["release_after"]:
            self.mm.free(seq)
        self._emit(self.sched.process_output_finalize(
            entry["deferred"], entry["tokens"], defer_frees=self.pending_frees))

    def drain(self):
        while self.in_flight:
            self._collect(self.in_flight.popleft())
        for seq in self.pending_frees:
            self.mm.free(seq)
        self.pending_frees.clear()

    def barrier(self):
        changed = bool(self.in_flight or self.pending_frees)
        self.drain()
        return changed

    def build(self):
        seqs = self.sched.schedule_once()
        self.sched.consume_pending_follower_frees()
        self.prefetched = seqs or None

    def check_aborts(self):
        """``OverlapWorker.check_abort_seqs`` around the scheduler helpers."""
        aborts = self.sched.abort_ids
        if not aborts:
            self._emit(self.sched.check_abort_seqs())
            return
        groups = [self.pending_frees]
        groups.extend(entry["seqs"] for entry in self.in_flight)
        if self.prefetched is not None:
            groups.append(self.prefetched)
        newest, objects = self.sched.abort_owners(groups)
        settle = bool(aborts.intersection(newest))
        if settle:
            self.drain()
            self.sched.requeue_abort_owners(newest)
        pending = set(aborts)
        self._emit(self.sched.check_abort_seqs())
        if settle:
            self.sched.mark_retired_copies(objects, pending - aborts)
            if self.prefetched is not None:
                kept = [s for s in self.prefetched if not getattr(s, "_overlap_freed", False)]
                running = self.sched.batch_running
                if len(kept) != len(self.prefetched) and running and running[-1] is self.prefetched:
                    if kept:
                        running[-1] = kept
                    else:
                        running.pop()
                self.prefetched = kept or None

    def tick(self, admits, aborts):
        from gllm.runtime.sequence import GenerationSequence

        self.sched.add_new_requests([
            GenerationSequence(s.seq_id, list(s.prompt), [EOS], output_len=s.output_len)
            for s in admits
        ])
        if aborts:
            self.sched.add_abort_ids(aborts)
        self.check_aborts()
        if self.prefetched is None:
            self.build()
        seqs = self.prefetched
        if seqs is not None:
            self.prefetched = None
            rows = []
            for seq in seqs:
                decode = seq.computed_prompt
                ctx, qlen = seq.computed_token_num, seq.to_compute_token_num
                inputs = None if decode else list(seq.token_ids[ctx:ctx + qlen])
                rows.append((seq.seq_id, ctx, qlen, inputs, list(seq.page_table),
                             ctx + qlen >= seq.prompt_len))
            self.trace.plans.append([(r[0], r[1], r[2], tuple(r[4])) for r in rows])
            tokens = self.gpu.run(rows)
            deferred = self.sched.process_output_deferred(list(range(1, len(seqs) + 1)))
            entry = dict(seqs=list(seqs), tokens=tokens, deferred=deferred,
                         release_after=list(self.pending_frees))
            self.pending_frees.clear()
            self.in_flight.append(entry)
            while len(self.in_flight) > COLLECT_LAG:
                self._collect(self.in_flight.popleft())
        else:
            self.trace.plans.append([])
            self.drain()
        self.build()

    def idle(self):
        return (self.prefetched is None and not self.in_flight
                and not self.sched.seqs_to_prefill and not self.sched.seqs_to_decode)

    def num_free_pages(self):
        return self.mm.get_num_free_pages()


# ---- Rust engine core ---------------------------------------------------

class RustDriver:
    """The same tick around ``gllm._engine_core.EngineCore``."""

    def __init__(self, *, pages, prefix, method):
        from gllm._engine_core import EngineCore

        self.core = EngineCore(page_size=PAGE_SIZE, num_pages=pages, prefix_cache=prefix,
                               schedule_method=method, **LIMITS)
        self.gpu = Gpu()
        self.trace = Trace()
        self.tokens: Dict[int, List[int]] = {}
        # Runner-side views rebuilt only from plan deltas.
        self.seq_of: Dict[int, int] = {}
        self.tables: Dict[int, List[int]] = {}

    def _drain(self, steps):
        return [self.tokens.pop(s) for s in steps]

    def _emit(self):
        for seq_ids, tokens, free_ids, errors in self.core.take_outputs():
            self.trace.record(seq_ids, tokens, free_ids, dict(errors))

    def _apply(self, plan):
        for r in plan["released"]:
            self.seq_of.pop(r)
            self.tables.pop(r, None)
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

    def tick(self, admits, aborts):
        for s in admits:
            self.core.add_request(s.seq_id, list(s.prompt), [EOS], s.output_len, False)
        if aborts:
            self.core.add_aborts(aborts)
        self.core.check_aborts(self._drain)
        self._emit()
        if not self.core.has_prefetched():
            self.core.build(self._drain)
            self._emit()
        plan = self.core.launch()
        if plan is not None:
            self._apply(plan)
            rows, at = [], 0
            for i, r in enumerate(plan["req"]):
                ctx, qlen = plan["ctx"][i], plan["qlen"][i]
                if plan["device_input"][i]:
                    inputs = None
                else:
                    inputs = plan["tokens"][at:at + qlen]
                    at += qlen
                rows.append((r, ctx, qlen, inputs, list(self.tables[r]), plan["samples"][i]))
            self.trace.plans.append(
                [(self.seq_of[r[0]], r[1], r[2], tuple(r[4])) for r in rows])
            self.tokens[plan["step"]] = self.gpu.run(rows)
            steps = self.core.in_flight_steps()
            while len(steps) > COLLECT_LAG:
                step = steps.pop(0)
                self.core.complete(step, self.tokens.pop(step))
        else:
            self.trace.plans.append([])
            self.core.drain(self._drain)
        self._emit()
        self.core.build(self._drain)
        self._emit()

    def idle(self):
        return (not self.core.has_prefetched() and not self.core.in_flight_steps()
                and self.core.num_live_requests() == 0)

    def num_free_pages(self):
        return self.core.num_free_pages()
