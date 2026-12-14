"""A CPU stand-in for the GPU, driving the Rust ``EngineCore``.

A fake model writes every input token into its KV page and samples from
the context it reads back through the page table, so a wrong page table, a
page released while a launched step still reads it, or a stale prefix hit
changes the generated text. Each request's output must match ``oracle`` --
greedy generation from the prompt alone -- and, without aborts, every step
must match the recorded reference trace (see ``reference``).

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
from dataclasses import dataclass, field
from pathlib import Path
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
    blocks, snapshot, snapshot_end)``. ``inputs`` is None when the first
    input is the device's last token. ``blocks`` are the request's working
    state blocks (empty without recurrent state); ``snapshot`` receives the
    state at length ``snapshot_end`` unless it is -1. ``ops`` are ``(src, dst)`` restores, or resets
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
        for key, ctx, qlen, inputs, table, samples, verify, blocks, snapshot, snapshot_end in rows:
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
                    self._set_state(snapshot, posts[snapshot_end - ctx - 1])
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

    def speculate(self, seq_ids, ctx=None) -> bool:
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


# ---- the core ------------------------------------------------------------

def _plan_record(rows, ops):
    """What both drivers must agree on for one launched step."""
    return ([(r[0], r[1], r[2], tuple(r[4]), r[6], tuple(r[7]), r[8]) for r in rows], ops)


# Device page-table rows are twice the batch row limit, as the runner sizes them.
LIMITS = dict(maxd=8, maxp=64, max_num_batched_tokens=64, minp=1, iterp=1,
              init_new_token_ratio=0.1, min_new_token_ratio=0.1)


def penalty_of(seq_id: int) -> float:
    """Every third request carries a repetition penalty."""
    return 1.25 if seq_id % 3 == 0 else 1.0


class RustDriver:
    """``EngineCore.tick`` with this object as its runner."""

    def __init__(self, *, pages, prefix, method, spec_k=0, spec_max_batch=0, state=None,
                 state_kind="ssm", pp=1, snapshot_alignment=0, maxp=64, maxd=8,
                 logprobs=()):
        from gllm._engine_core import EngineCore

        hybrid = {}
        if state is not None:
            hybrid = dict(kv_span=KV_SPAN, state_span=STATE_SPAN, snapshot_stride=state,
                          state_kind=state_kind)
        self.embed = Embedder()
        self.core = EngineCore(page_size=PAGE_SIZE, num_pages=pages, prefix_cache=prefix,
                               schedule_method=method, spec_k=spec_k,
                               spec_max_batch=spec_max_batch, collect_lag=collect_lag(pp),
                               pp_size=pp, table_rows=2 * maxd,
                               snapshot_alignment=snapshot_alignment,
                               **hybrid, **dict(LIMITS, maxp=maxp, max_num_batched_tokens=maxp,
                                                maxd=maxd))
        self.table_rows = 2 * maxd
        self.gpu = Gpu()
        self.policy = Policy()
        self.trace = Trace()
        self.results: Dict[int, List[List[int]]] = {}
        # Runner-side views rebuilt only from plans.
        self.seq_of: Dict[int, int] = {}
        # Each launched row's page table, read from the device table.
        self.tables: Dict[int, List[int]] = {}
        # The repetition-penalty pool row each live request slot holds, and
        # the most rows ever held at once (rows never go past it).
        self.penalty_rows: Dict[int, int] = {}
        self.penalty_peak = 0
        # Requests added, ever admitted to a slot, and dropped unadmitted.
        self.added: set = set()
        self.admitted_ever: set = set()
        self.dropped: set = set()
        # Requests that report sampled-token logprobs; requests that want
        # prompt logprobs, and those whose prompt logprobs the core received.
        self.logprobs = set(logprobs)
        self.wants_prompt: set = set()
        self.prompt_sent: set = set()
        # Per launched step, the rows that return their prompt's logprobs.
        self.prompt_rows: Dict[int, list] = {}
        # The runner's device page table, written only by the plans' writes.
        self.device_table: Dict[int, Dict[int, int]] = {}

    def _apply(self, plan):
        for r in plan["released"]:
            self.seq_of.pop(r)
            self.tables.pop(r, None)
            self.penalty_rows.pop(r, None)
        for r, sid in plan["admitted"]:
            assert r not in self.seq_of, "slot reused before release"
            assert sid not in self.dropped, "a dropped request admitted"
            self.seq_of[r] = sid
            self.admitted_ever.add(sid)

    def _check_staging(self, plan):
        """Each row's device page-table row holds every page the row names,
        and the packed step input agrees with the plan."""
        import numpy as np

        writes = plan.get("table_writes")
        if writes is not None:
            rows, cols, pages = np.frombuffer(writes, dtype=np.int64).reshape(3, -1).tolist()
            for row, col, page in zip(rows, cols, pages):
                assert 0 <= row < self.table_rows
                self.device_table.setdefault(row, {})[col] = page
        rows = plan["row"]
        assert len(rows) == len(plan["req"]) and len(set(rows)) == len(rows), "rows shared in a step"
        staged = plan.get("staged")
        width = plan["decode_width"]
        verify = plan["num_decode"] if width > 1 else 0
        assert staged is not None, "a step with device rows is staged"
        n = len(rows)
        meta = np.frombuffer(staged[0], dtype=np.int64).reshape(n, 8).tolist()
        for i, (row, r) in enumerate(zip(rows, plan["req"])):
            held = self.device_table.get(row, {})
            table = [held.get(c) for c in range(meta[i][4])]
            assert None not in table, "device page-table row misses a page"
            self.tables[r] = table
        ids = np.frombuffer(staged[1], dtype=np.int64).tolist()
        start = at = 0
        expect = []
        for i, r in enumerate(plan["req"]):
            qlen = plan["qlen"][i]
            assert meta[i][:5] == [plan["ctx"][i], qlen, start, rows[i], len(self.tables[r])]
            # Anchor token and accepted count only on verify rows (a chained
            # row's anchor is 0: only the device holds it); no mrope delta.
            assert meta[i][6] == 0 and meta[i][7] == int(i < verify)
            assert meta[i][5] >= 0 and (i < verify or meta[i][5] == 0)
            start += qlen
            if i < verify:
                expect.extend([-(r + 1)] + [0] * (width - 1))
            elif plan["device_input"][i]:
                expect.append(-(r + 1))
            else:
                expect.extend(plan["tokens"][at:at + qlen])
                at += qlen
        assert ids == expect, "staged input ids"
        # A request with a repetition penalty holds one pool row from its first
        # row until it is released; no two live requests share one, and rows
        # are reused rather than grown.
        for i, r in enumerate(plan["req"]):
            want = penalty_of(self.seq_of[r])
            assert plan.penalty[i] == np.float32(want), "row penalty"
            row = int(plan.penalty_row[i])
            if want == 1.0:
                assert row == 0, "a pool row without a penalty"
            elif r in self.penalty_rows:
                assert self.penalty_rows[r] == row, "pool row changed while held"
            else:
                assert row > 0 and row not in self.penalty_rows.values(), "pool row shared"
                self.penalty_rows[r] = row
                self.penalty_peak = max(self.penalty_peak, len(self.penalty_rows))
                assert row <= self.penalty_peak, "pool rows not compact"
        # Logprobs: as the request asked; prompt logprobs only until the core
        # received them; a speculative step reports none.
        # A chained speculative step names each verify row's row in the
        # device state of its predecessor; no other row names one.
        prev = plan["prev_row"]
        cohort = list(self.gpu.cohort)
        for i, r in enumerate(plan["req"]):
            if plan["chain"] and i < verify:
                assert prev[i] == cohort.index(self.seq_of[r]), "prev row"
            else:
                assert prev[i] == -1, "prev row outside a chained verify"
        tops, prompt_tops = plan["logprobs"], plan["prompt_logprobs"]
        for i, r in enumerate(plan["req"]):
            sid = self.seq_of[r]
            assert tops[i] == (2 if sid in self.logprobs else -1), "row logprobs"
            owed = sid in self.wants_prompt and sid not in self.prompt_sent
            assert prompt_tops[i] == (0 if owed else -1), "row prompt logprobs"
            if width > 1:
                assert tops[i] < 0 and prompt_tops[i] < 0, "logprobs in a speculative step"
        if plan.state_width:
            # The SSM rows: cached context, and the row-end snapshot block.
            ctx, qlen = plan["ctx"], plan["qlen"]
            snaps, ends = plan["snapshot"], plan["snapshot_end"]
            has_init, targets = plan.ssm.tolist()
            assert has_init == [int(c > 0) for c in ctx]
            assert targets == [s if s >= 0 and e == c + q else -1
                               for s, e, c, q in zip(snaps, ends, ctx, qlen)], "row-end snapshots"

    # ---- runner ----

    def launch(self, data):
        from gllm.runtime.core_plan import Plan

        plan = Plan(data)
        self._apply(plan)
        self._check_staging(plan)
        verify_width = plan["decode_width"] > 1
        # Each row's working state blocks, as the plan names them.
        state = None if plan.state is None else plan.state.tolist()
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
            snapshot_end = plan["snapshot_end"][i] if plan["snapshot"] else 0
            rows.append((self.seq_of[r], ctx, qlen, inputs, list(self.tables[r]),
                         plan["samples"][i], device and verify_width,
                         () if state is None else tuple(state[i]), snapshot, snapshot_end))
        ops = tuple(tuple(op) for op in plan["state_ops"])
        self.trace.plans.append(_plan_record(rows, ops))
        assert plan["step"] not in self.results
        self.results[plan["step"]] = self.gpu.run(rows, ops)
        self.prompt_rows[plan["step"]] = [
            (i, self.seq_of[r]) for i, r in enumerate(plan["req"])
            if plan["prompt_logprobs"][i] >= 0 and plan["samples"][i]]

    def collect(self, step):
        assert step == min(self.results), "collected out of order"
        rows = self.results.pop(step)
        prompt = self.prompt_rows.pop(step)
        if not prompt:
            return rows
        # A row that finished its prompt returns the prompt's logprobs.
        for _, sid in prompt:
            self.prompt_sent.add(sid)
        return rows, [], [(i, [None]) for i, _ in prompt]

    def speculate(self, seq_ids, ctx):
        return self.policy.speculate(seq_ids)

    def can_chain(self, seq_ids):
        return self.policy.can_chain(seq_ids, self.gpu.cohort)

    # ---- driver ----

    def tick(self, admits, aborts, gates=()):
        self.embed.admit(admits, gates)
        for s in admits:
            self.core.add_request(s.seq_id, list(s.prompt), [EOS], s.output_len, False,
                                  hash_prompt=s.hash_prompt,
                                  logprobs=2 if s.seq_id in self.logprobs else -1,
                                  prompt_logprobs=0 if s.prompt_logprobs else -1,
                                  repetition_penalty=penalty_of(s.seq_id))
            if s.prompt_logprobs:
                self.wants_prompt.add(s.seq_id)
            self.added.add(s.seq_id)
        for sid, limit in gates:
            self.core.set_prefill_limit(sid, limit)
        if aborts:
            self.core.add_aborts(aborts)
        self.core.tick(self)
        self.core.check()
        for seq_ids, tokens, free_ids, errors in self.core.take_outputs():
            self.trace.record(seq_ids, tokens, free_ids, dict(errors))
        # A request is dropped once, and only if no plan ever admitted it.
        for sid in self.core.take_dropped():
            assert sid not in self.admitted_ever and sid not in self.dropped, "dropped request"
            self.dropped.add(sid)

    def idle(self):
        idle = self.core.idle() and self.core.num_live_requests() == 0
        if idle:
            # Every request ended admitted or was reported dropped.
            assert self.added == self.admitted_ever | self.dropped, "request neither admitted nor dropped"
        return idle

    def num_free_pages(self):
        return self.core.num_free_pages()
