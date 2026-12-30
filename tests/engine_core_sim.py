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
the request's state block, and a row may copy its final state into a
prefix snapshot. A verify row leaves its inputs in the request's window; the
next one, or a commit, adds those that were accepted to the state, so the
plan must name how many unless the device knows. State blocks, windows and KV
pages share one arena, so
writing either clobbers whatever else occupied those arena pages; every row
checks that its state matches the context it reads back. Attention reads
whole pages and masks the unwritten slots arithmetically, so a KV page
whose arena pages held a state that was never zeroed (a NaN bit pattern,
once reinterpreted) poisons every row that reads it.

A multimodal prompt carries placeholder tokens; the model sees each image
through its content (``hash_prompt``), which is also what the prefix cache
keys on. With encoder disaggregation an image's embedding arrives late, and
a prefill that runs past ``Spec.gates``' current limit reads a missing
embedding. With media slots the core claims arena slots for a prompt's image
rows; the device writes the rows there when a plan names the slots, and a
prefill reads its image positions back from them, so a slot released or
overwritten too early changes the text. Media slots share the arena too: a
KV page over arena pages that held rows the core never had zeroed poisons
its readers.
"""
import dataclasses
import gzip
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import frontend_wire

EOS = 2
# Image placeholder token and the embedding a row reads before it arrived.
PAD = 1
MISSING = 0
VOCAB = 50_000
PAGE_SIZE = 16

def collect_lag(pp):
    """Launches a step stays uncollected: the runner's ``overlap_depth``."""
    return 1 if pp == 1 else pp + 2

# Arena pages per KV page, per recurrent-state block, per speculative window
# and per media slot.
KV_SPAN = 1
STATE_SPAN = 3
WINDOW_SPAN = 2
# Inputs a window holds beside the last step's before the state takes them.
RING = 5
MM_SPAN = 1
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
    blocks, snapshot, snapshot_end, accepted)``. ``inputs`` is None when the
    first input is the device's last token. ``blocks`` are the request's state
    block and window (empty without recurrent state); ``snapshot`` receives the
    state at length ``snapshot_end`` unless it is -1; ``accepted`` is how much
    of its window a verify row keeps, None when only the device knows. ``ops``
    are a plan's state ops. Returns the committed tokens of each row.
    """

    def __init__(self):
        self.kv: Dict[int, List[Optional[int]]] = {}
        self.state: Dict[int, int] = {}
        # Window slot -> (inputs the state lags by, the last step's inputs).
        self.windows: Dict[int, tuple] = {}
        # Inputs each request's last step kept of its window.
        self.kept: Dict[object, int] = {}
        self.pos: Dict[object, int] = {}
        self.last: Dict[object, int] = {}
        self.cohort: tuple = ()
        # The drafts each request's last step returned, if any.
        self.next_drafts: Dict[object, List[int]] = {}
        # Media slot -> rows written there and not zeroed since.
        self.mm: Dict[int, List[int]] = {}

    def _clobber_mm(self, lo, hi) -> bool:
        """Arena pages ``[lo, hi)`` take other contents: media slots over
        them lose their rows. True when one held unzeroed rows."""
        dirty = False
        for slot in range(lo // MM_SPAN, (hi - 1) // MM_SPAN + 1):
            dirty |= self.mm.pop(slot, None) is not None
        return dirty

    def _clobber_windows(self, lo, hi) -> bool:
        """As :meth:`_clobber_mm`, for windows."""
        dirty = False
        for slot in range(lo // WINDOW_SPAN, (hi - 1) // WINDOW_SPAN + 1):
            dirty |= self.windows.pop(slot, None) is not None
        return dirty

    def zero_mm(self, slots):
        """Zero media slots. Their pages held only media rows since the
        encoder wrote them, so nothing written since may lie under them:
        a page or state block the last forward wrote there would be lost."""
        for slot in slots:
            self.mm.pop(slot, None)
            lo, hi = slot * MM_SPAN, (slot + 1) * MM_SPAN
            for page in range(lo // KV_SPAN, (hi - 1) // KV_SPAN + 1):
                assert page not in self.kv, f"zeroing media slot {slot} wipes kv page {page}"
            for blk in range(lo // STATE_SPAN, (hi - 1) // STATE_SPAN + 1):
                assert blk not in self.state, f"zeroing media slot {slot} wipes state block {blk}"
            for w in range(lo // WINDOW_SPAN, (hi - 1) // WINDOW_SPAN + 1):
                assert w not in self.windows, f"zeroing media slot {slot} wipes window {w}"

    def write_mm(self, slots, rows, per_slot):
        for k, slot in enumerate(slots):
            lo, hi = slot * MM_SPAN, (slot + 1) * MM_SPAN
            for page in range(lo // KV_SPAN, (hi - 1) // KV_SPAN + 1):
                self.kv.pop(page, None)
            for blk in range(lo // STATE_SPAN, (hi - 1) // STATE_SPAN + 1):
                self.state.pop(blk, None)
            self._clobber_windows(lo, hi)
            self.mm[slot] = rows[k * per_slot:(k + 1) * per_slot]

    def read_mm(self, slots, j, per_slot):
        return self.mm.get(slots[j // per_slot], [])[j % per_slot:][:1] or [MISSING]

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
            dirty = self._clobber_mm(lo, hi) | self._clobber_windows(lo, hi)
            for blk in range(lo // STATE_SPAN, (hi - 1) // STATE_SPAN + 1):
                dirty |= self.state.pop(blk, 0) != 0
            self.kv[page] = [POISON if dirty else None] * PAGE_SIZE
        self.kv[page][pos % PAGE_SIZE] = tok

    def _set_state(self, blk, value):
        lo, hi = blk * STATE_SPAN, (blk + 1) * STATE_SPAN
        for page in range(lo // KV_SPAN, (hi - 1) // KV_SPAN + 1):
            self.kv.pop(page, None)
        self._clobber_mm(lo, hi)
        self._clobber_windows(lo, hi)
        self.state[blk] = value

    def _set_window(self, slot, value):
        """``value`` None zeroes the slot."""
        lo, hi = slot * WINDOW_SPAN, (slot + 1) * WINDOW_SPAN
        for page in range(lo // KV_SPAN, (hi - 1) // KV_SPAN + 1):
            self.kv.pop(page, None)
        for blk in range(lo // STATE_SPAN, (hi - 1) // STATE_SPAN + 1):
            self.state.pop(blk, None)
        self._clobber_mm(lo, hi)
        self.windows.pop(slot, None)
        if value is not None:
            self.windows[slot] = value

    def _live(self, window, accepted) -> tuple:
        """The inputs a window holds that count."""
        if not accepted:
            return ()
        ring, last = self.windows[window]
        assert accepted <= len(last), "more inputs kept than the window has"
        return ring + last[:accepted]

    def _check_state(self, key, blk, table, n):
        got = self.state.get(blk)
        assert got == fold_all(self._read(table, n)), f"request {key}: stale state in block {blk}"
        return got

    def draft(self, key, table, k) -> List[int]:
        """Drafts of the ``k`` tokens after the request's last one."""
        context = self._read(table, self.pos[key]) + [self.last[key]]
        for _ in range(k):
            context.append(draft(context))
        return context[len(context) - k:]

    def run(self, rows, ops=()) -> List[List[int]]:
        self.apply_ops(ops)
        return self._run(rows)

    def apply_ops(self, ops):
        for src, dst in ops:
            if src == -1:
                self._set_state(dst, 0)
            elif src == -2:
                self._set_window(dst, None)
            elif src < 0:
                block, window = dst & 0xFFFFFFFF, dst >> 32
                s = self.state[block]
                for tok in self._live(window, -2 - src):
                    s = fold(s, tok)
                self._set_state(block, s)
            else:
                assert src in self.state, f"restore from unwritten snapshot {src}"
                self._set_state(dst, self.state[src])

    def _run(self, rows) -> List[List[int]]:
        staged = []
        for (key, ctx, qlen, inputs, table, samples, verify, blocks, snapshot, snapshot_end,
             accepted) in rows:
            if verify:
                # The plan's context is an upper bound; the device knows
                # how much the previous step accepted.
                # Inputs the plan brings are the last token and its drafts.
                start = self.pos[key]
                assert start <= ctx, (key, start, ctx)
                assert inputs is None or start == ctx and inputs[0] == self.last[key]
                assert start + qlen <= len(table) * PAGE_SIZE, "verify window has no page"
                if inputs is None:
                    inputs = [self.last[key]] + self.draft(key, table, qlen - 1)
                ctx = start
            elif inputs is None:
                assert self.pos[key] == ctx, (key, self.pos[key], ctx)
                inputs = [self.last[key]]
            assert len(inputs) == qlen
            for i, tok in enumerate(inputs):
                self._write(table, ctx + i, tok)
            posts = []
            if blocks:
                if verify and len(blocks) > 1:
                    if accepted is None:
                        accepted = self.kept[key]
                    ring, s = self._live(blocks[1], accepted), self.state[blocks[0]]
                    base = s
                    for tok in ring:
                        s = fold(s, tok)
                    assert s == fold_all(self._read(table, ctx)), \
                        f"request {key}: stale state in block {blocks[0]} and window {blocks[1]}"
                    if len(ring) > RING:
                        base, ring = s, ()
                        self._set_state(blocks[0], s)
                    self._set_window(blocks[1], (ring, tuple(inputs)))
                    assert self.state[blocks[0]] == base
                else:
                    s = S0 if ctx == 0 else self._check_state(key, blocks[0], table, ctx)
                for tok in inputs:
                    s = fold(s, tok)
                    posts.append(s)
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
            self.kept[key] = len(committed) if verify else 0
            if verify and len(blocks) == 1:
                # A runner without windows keeps the accepted state.
                self._set_state(blocks[0], posts[len(committed) - 1])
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

    def __call__(self, seq_id, start, tokens, read=None):
        """``read(j)``, when given, returns the prompt's image row ``j``."""
        spec = self.specs[seq_id]
        if spec.hash_prompt is None:
            return list(tokens)
        limit = self.limits.get(seq_id)
        out = []
        for pos, tok in enumerate(tokens, start):
            if pos < len(spec.prompt) and spec.prompt[pos] == PAD:
                if limit is not None and pos >= limit:
                    tok = MISSING
                elif read is not None:
                    tok = read(spec.prompt[:pos].count(PAD))
                else:
                    tok = spec.hash_prompt[pos]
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
    # The front end's encoded packages, when the driver reads them.
    packages: List[bytes] = field(default_factory=list)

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


def _one_token(rows):
    """A one-token step's tokens, one per row (0 for a row that samples
    nothing), or ``None`` for a step that commits several."""
    if any(not isinstance(r, int) and len(r) > 1 for r in rows):
        return None
    return [r if isinstance(r, int) else (r[0] if r else 0) for r in rows]


def _ahead_rows(rows, drafts, k):
    """A step's token rows from a runner that drafts ahead: ``(grid, width,
    extra, k)``, whose last ``k`` columns are the drafts (-1 for none)."""
    width = 2 + max((len(r) for r in rows), default=1) + k
    grid = np.full((len(rows), width), -1, dtype=np.int64)
    for i, (r, d) in enumerate(zip(rows, drafts)):
        grid[i, 0] = len(r)
        grid[i, 2:2 + len(r)] = r
        if d:
            grid[i, width - k:] = d
    return grid.tobytes(), width, b"", k


def _host_rows(rows):
    """A step's token rows as the runner's host buffers: int64 bytes, one
    token per row, or a speculative step's ``(grid, width, extra)``."""
    flat = _one_token(rows)
    if flat is not None:
        return np.asarray(flat, dtype=np.int64).tobytes()
    width = 2 + max((len(r) for r in rows), default=1)
    grid = np.zeros((len(rows), width), dtype=np.int64)
    for i, r in enumerate(rows):
        grid[i, 0] = len(r)
        grid[i, 2:2 + len(r)] = r
    return grid.tobytes(), width, b""


def _logprobs_of(rows, samples, tops, host):
    """Made-up sampled-token logprobs of a one-token step, for the rows that
    asked: as lists, or as the runner's host buffers (exact in float32)."""
    flat = _one_token(rows)
    if flat is None or not any(n >= 0 and s for n, s in zip(tops, samples)):
        return []
    rows = flat
    k = max(tops)
    sampled = np.asarray([-(t % 7) / 8 for t in rows], dtype=np.float32)
    ids = np.asarray([[t + j for j in range(k)] for t in rows], dtype=np.int64).reshape(len(rows), k)
    vals = np.asarray([[-(t % 5) / 4 - j for j in range(k)] for t in rows], dtype=np.float32).reshape(len(rows), k)
    if host:
        return (sampled.tobytes(), ids.tobytes(), vals.tobytes(), k, list(samples), list(tops))
    return [(float(sampled[i]), ids[i, :n].tolist(), vals[i, :n].tolist()) if n >= 0 and s else None
            for i, (s, n) in enumerate(zip(samples, tops))]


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


def media_items(spec) -> List[tuple]:
    """A prompt's media items in prompt order: ``(key, rows, start, end)``,
    one per image. The key names the image and its size, so the same image
    shown alike in two prompts is one item."""
    items, pos = [], 0
    prompt, ids = spec.prompt, spec.hash_prompt
    while pos < len(prompt):
        if prompt[pos] != PAD:
            pos += 1
            continue
        # Adjacent images: a run of one image counts its rows up.
        end = pos + 1
        while end < len(prompt) and prompt[end] == PAD and ids[end] == ids[end - 1] + 1:
            end += 1
        rows = spec.hash_prompt[pos:end]
        items.append((rows[0] * 64 + len(rows), rows, pos, end))
        pos = end
    return items


class RustDriver:
    """``EngineCore.tick`` with this object as its runner."""

    def __init__(self, *, pages, prefix, method, spec_k=0, spec_max_batch=0, state=None,
                 state_kind="ssm", pp=1, snapshot_alignment=0, maxp=64, maxd=8,
                 logprobs=(), mm_rows_per_slot=None, remote_media=False, host_buffers=None):
        from gllm._worker import EngineCore

        hybrid = {}
        if state is not None:
            hybrid = dict(kv_span=KV_SPAN, state_span=STATE_SPAN, snapshot_stride=state,
                          state_kind=state_kind,
                          window_span=WINDOW_SPAN if spec_k and state_kind == "ssm" else 0)
        self.embed = Embedder()
        self.core = EngineCore(page_size=PAGE_SIZE, num_pages=pages, prefix_cache=prefix,
                               schedule_method=method, spec_k=spec_k,
                               spec_max_batch=spec_max_batch, collect_lag=collect_lag(pp),
                               pp_size=pp, table_rows=2 * maxd,
                               snapshot_alignment=snapshot_alignment,
                               **hybrid, **dict(LIMITS, maxp=maxp, max_num_batched_tokens=maxp,
                                                maxd=maxd))
        self.table_rows = 2 * maxd
        # Drafts per row that a step returns for the next one: a pipeline
        # drafts ahead, a single stage inside the verify step.
        self.ahead = spec_k if pp > 1 else 0
        self.drafts: Dict[int, List[List[int]]] = {}
        self.spec_steps = 0
        # Media items in arena slots, rows per slot; ``remote_media`` when an
        # outside encoder fills them (claimed before admission, and again
        # when the core wants an item it evicted).
        self.mm_per_slot = mm_rows_per_slot
        self.remote = bool(mm_rows_per_slot and remote_media)
        if mm_rows_per_slot:
            self.core.register_mm(MM_SPAN, mm_rows_per_slot, remote=self.remote)
            self.core.set_mm_rows([PAD], False)
        # What each prefill row of the current step embeds.
        self.mm_rows = None
        self.mm_claims = 0
        self.mm_hits = 0
        # Requests waiting for their claims, the item indices claimed so far,
        # gates and aborts held meanwhile, and when each claimed item is
        # unpinned (None until the request's last gate lifted).
        self.now = 0
        self.claim_q: List[Spec] = []
        self.claimed: Dict[int, set] = {}
        self.held_gates: Dict[int, list] = {}
        self.held_aborts: set = set()
        self.unpin_at: Dict[tuple, Optional[int]] = {}
        self.refetch_q: List[tuple] = []
        # Slots an empty arena holds; a request needing more keeps its
        # images off the slots (the coordinator would refuse it).
        self.mm_capacity = self.core.num_free_pages() // MM_SPAN
        self.on_slots: set = set()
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
        # Requests whose prompt the core sends back with the first token.
        self.report_prompts = set()
        self.wants_prompt: set = set()
        self.prompt_sent: set = set()
        # Per launched step, the rows that return their prompt's logprobs.
        self.prompt_rows: Dict[int, list] = {}
        # ``None``: collect returns lists and the outputs are read as tuples.
        # Else collect also returns sampled-token logprobs, as lists (False)
        # or as the runner's host buffers (True), and the outputs are read as
        # the front end's encoded packages (``trace.packages``).
        self.host_buffers = host_buffers
        self.row_flags: Dict[int, tuple] = {}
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
            assert meta[i][6] == 0 and (meta[i][7] == 0 or i < verify and not plan["chain"])
            assert meta[i][5] >= 0 and (i < verify or meta[i][5] == 0)
            start += qlen
            if i < verify and self.ahead:
                assert not plan["device_input"][i] and not plan["chain"]
                expect.extend([self.gpu.last[self.seq_of[r]]] + self.gpu.next_drafts[self.seq_of[r]])
            elif i < verify:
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

    def launch(self, data, *_):
        from gllm.runtime.core_plan import Plan

        plan = Plan(data)
        self._apply(plan)
        self._check_staging(plan)
        # Before the forward, in order: zero released media slots, apply the
        # state ops (a reset may cover arena pages a claim reuses), encode the
        # claimed media slots.
        self.gpu.zero_mm(plan["mm_zero"])
        ops = tuple(tuple(op) for op in plan["state_ops"])
        self.gpu.apply_ops(ops)
        self._media(plan)
        verify = plan["num_decode"] if plan["decode_width"] > 1 else 0
        self.spec_steps += verify > 0
        ids = np.frombuffer(plan["staged"][1], dtype=np.int64).tolist()
        # Each row's state block and window, as the plan names them, and what
        # it keeps of the window.
        state = None if plan.state is None else plan.state.tolist()
        accepted = plan.meta[:, 7].tolist()
        rows, at = [], 0
        for i, r in enumerate(plan["req"]):
            ctx, qlen = plan["ctx"][i], plan["qlen"][i]
            device = plan["device_input"][i]
            if i < verify and self.ahead:
                inputs = ids[i * qlen:(i + 1) * qlen]
            elif device:
                inputs = None
            else:
                inputs = self.embed(self.seq_of[r], ctx, plan["tokens"][at:at + qlen],
                                    self._media_reader(plan, i, r, ctx, qlen))
                at += qlen
            snapshot = plan["snapshot"][i] if plan["snapshot"] else -1
            snapshot_end = plan["snapshot_end"][i] if plan["snapshot"] else 0
            rows.append((self.seq_of[r], ctx, qlen, inputs, list(self.tables[r]),
                         plan["samples"][i], i < verify,
                         () if state is None else tuple(state[i]), snapshot, snapshot_end,
                         None if plan["chain"] else accepted[i]))
        self.trace.plans.append(_plan_record(rows, ops))
        assert plan["step"] not in self.results
        self.results[plan["step"]] = out = self.gpu._run(rows)
        if self.ahead:
            self.drafts[plan["step"]] = [self._draft_ahead(r, toks) for r, toks in zip(rows, out)]
        self.prompt_rows[plan["step"]] = [
            (i, self.seq_of[r]) for i, r in enumerate(plan["req"])
            if plan["prompt_logprobs"][i] >= 0 and plan["samples"][i]]
        self.row_flags[plan["step"]] = (list(plan["samples"]), list(plan["logprobs"]))

    def _draft_ahead(self, row, committed):
        """Drafts for a row's next step: none unless it sampled and its
        pages hold them, and now and then none at all."""
        key, table = row[0], row[4]
        self.gpu.next_drafts.pop(key, None)
        if (not committed or self.gpu.pos[key] + self.ahead > len(table) * PAGE_SIZE
                or hash((3, key, self.gpu.pos[key])) % 9 == 0):
            return []
        got = self.gpu.next_drafts[key] = self.gpu.draft(key, table, self.ahead)
        return got

    def _media(self, plan):
        """Encode the items the plan names into their slots, and note what
        each prefill row reads."""
        for r, idx, slots in plan.mm_alloc():
            assert self.mm_per_slot and not self.remote, "local encode without local media"
            _, rows, _, _ = media_items(self.embed.specs[self.seq_of[r]])[idx]
            assert len(slots) == -(-len(rows) // self.mm_per_slot), "media slot count"
            self.gpu.write_mm(slots, rows, self.mm_per_slot)
            self.mm_claims += 1
        self.mm_rows = mm = plan.mm_rows()
        n = plan.num_rows - plan.num_decode
        if not self.mm_per_slot:
            assert mm is None, "media rows without media slots"
            return
        assert (mm is None) == (n == 0), "media rows of every step with prefill rows"
        if mm is not None:
            self.mm_at = np.concatenate(([0], np.cumsum(mm.visual)))
            self.mm_tok = np.concatenate(([0], np.cumsum(plan.view("qlen")[plan.num_decode:])))
            # The prefill rows' tokens follow the decode rows'.
            self.mm_ids = plan.view("tokens")[-int(self.mm_tok[-1]):]

    def _media_reader(self, plan, i, r, ctx, qlen):
        """How prefill row ``i`` (of request ``r``) reads image row ``j``:
        from the slot the plan names for each of its placeholders."""
        mm = self.mm_rows
        if mm is None or i < plan.num_decode:
            return None
        sid = self.seq_of[r]
        prompt = self.embed.specs[sid].prompt
        j = i - plan.num_decode
        mask = mm.mask[self.mm_tok[j]:self.mm_tok[j + 1]].tolist()
        if sid not in self.on_slots:
            # Without a layout, a placeholder is any placeholder id.
            tokens = self.mm_ids[self.mm_tok[j]:self.mm_tok[j + 1]].tolist()
            assert mask == [2 * (t == PAD) for t in tokens], "placeholder mask"
            assert mm.visual[j] == 0, "media rows of a prompt without media slots"
            return None
        want = [int(p < len(prompt) and prompt[p] == PAD) for p in range(ctx, ctx + qlen)]
        assert mask == want, "placeholder mask"
        a, count = int(self.mm_at[j]), int(mm.visual[j])
        assert count == sum(want), "a row's media rows"
        first = prompt[:ctx].count(PAD)

        def read(k):
            q = k - first
            assert 0 <= q < count, "media row outside the row"
            slot = int(mm.slot[a + q])
            if slot < 0:
                return MISSING
            return self.gpu.read_mm([slot], int(mm.off[a + q]), self.mm_per_slot)[0]
        return read

    def collect(self, step):
        assert step == min(self.results), "collected out of order"
        rows = self.results.pop(step)
        prompt = self.prompt_rows.pop(step)
        samples, tops = self.row_flags.pop(step)
        logprobs = []
        drafts = self.drafts.pop(step, None)
        if self.host_buffers is not None:
            logprobs = _logprobs_of(rows, samples, tops, self.host_buffers)
            if self.host_buffers and not self.ahead:
                rows = _host_rows(rows)
        if self.ahead:
            rows = _ahead_rows(rows, drafts, self.ahead)
        if not prompt and not logprobs:
            return rows
        # A row that finished its prompt returns the prompt's logprobs.
        for _, sid in prompt:
            self.prompt_sent.add(sid)
        return rows, logprobs, [(i, [None]) for i, _ in prompt]

    def _media_of(self, s):
        """The core's view of the prompt's media, when it keeps them in
        slots (a prompt too large for the arena keeps them off)."""
        if not self.mm_per_slot or s.hash_prompt is None:
            return {}
        items = media_items(s)
        need = sum(-(-len(rows) // self.mm_per_slot) for _, rows, _, _ in items)
        if not items or need > self.mm_capacity:
            return {}
        self.on_slots.add(s.seq_id)
        pos, item, row = [], [], []
        for idx, (_, rows, start, end) in enumerate(items):
            pos += range(start, end)
            item += [idx] * len(rows)
            row += range(len(rows))
        return dict(media=[(key, len(rows), start, end) for key, rows, start, end in items],
                    placeholders=(pos, item, row))

    def speculate(self, seq_ids, reqs, ctx):
        return self.policy.speculate(seq_ids)

    def can_chain(self, seq_ids, top_ks):
        return self.policy.can_chain(seq_ids, self.gpu.cohort)

    # ---- driver ----

    def _claim(self, sid, idx, key, rows) -> bool:
        """Claim one item for the outside encoder; it writes at once unless
        the item was cached."""
        got = self.core.claim_media(sid, idx, key, -(-len(rows) // self.mm_per_slot))
        if got is None:
            return False
        hit, slots, zero, ops = got
        if hit:
            self.mm_hits += 1
        else:
            # What the next plan would run before its forward, then the write.
            self.gpu.zero_mm(zero)
            self.gpu.apply_ops(tuple(tuple(op) for op in ops))
            self.gpu.write_mm(slots, rows, self.mm_per_slot)
            self.mm_claims += 1
        return True

    def _encode_remote(self, admits, aborts, gates):
        """Encoder disaggregation: a request with media is admitted once the
        core claimed every item, which the encoder fills at once; its gates
        and aborts wait for that. Its items are unpinned a few ticks after
        its last gate lifted."""
        def remote(s):
            return self.remote and s.hash_prompt is not None and bool(self._media_of(s))

        queue = self.claim_q + [s for s in admits if remote(s)]
        admits = [s for s in admits if not remote(s)]
        held = {s.seq_id for s in queue}
        out = []
        for sid, limit in gates:
            if sid in held:
                self.held_gates.setdefault(sid, []).append(limit)
            else:
                out.append((sid, limit))
                if limit is None:
                    for k in self.unpin_at:
                        if k[0] == sid:
                            self.unpin_at[k] = self.now + 1 + sid % 3
        self.held_aborts |= {sid for sid in aborts if sid in held}
        aborts = [sid for sid in aborts if sid not in held]
        self.claim_q = []
        for s in queue:
            done = self.claimed.setdefault(s.seq_id, set())
            for idx, (key, rows, _, _) in enumerate(media_items(s)):
                if self.claim_q or idx in done:
                    continue
                if not self._claim(s.seq_id, idx, key, rows):
                    break
                done.add(idx)
            if len(done) < len(media_items(s)):
                self.claim_q.append(s)
                continue
            del self.claimed[s.seq_id]
            admits.append(s)
            limits = self.held_gates.pop(s.seq_id, [])
            out += [(s.seq_id, limit) for limit in limits]
            lifted = not s.gates or None in limits
            for idx in done:
                self.unpin_at[(s.seq_id, idx)] = self.now + 1 + s.seq_id % 3 if lifted else None
            if s.seq_id in self.held_aborts:
                self.held_aborts.discard(s.seq_id)
                aborts.append(s.seq_id)
        return admits, aborts, out

    def _refetch(self):
        """Items a recompute wants back: claim them again for the encoder."""
        self.refetch_q += self.core.take_media_wants()
        still = []
        for sid, idx in self.refetch_q:
            if sid not in self.added or sid in self.trace.finished:
                continue
            key, rows, _, _ = media_items(self.embed.specs[sid])[idx]
            if still or not self._claim(sid, idx, key, rows):
                still.append((sid, idx))
                continue
            self.unpin_at[(sid, idx)] = self.now + 1
        self.refetch_q = still

    def _unpin(self):
        for (sid, idx), at in list(self.unpin_at.items()):
            if at is not None and at <= self.now:
                del self.unpin_at[(sid, idx)]
                self.core.unpin(sid, idx, True)

    def tick(self, admits, aborts, gates=()):
        self.now += 1
        if self.remote:
            admits, aborts, gates = self._encode_remote(admits, aborts, gates)
        self.embed.admit(admits, gates)
        for s in admits:
            self.core.add_request(frontend_wire.received(frontend_wire.Request(
                s.seq_id, list(s.prompt), [EOS], s.output_len, None, 0, False,
                temperature=0.6, top_p=0.9, top_k=10,
                repetition_penalty=penalty_of(s.seq_id),
                logprobs=2 if s.seq_id in self.logprobs else None,
                prompt_logprobs=0 if s.prompt_logprobs else None,
                # The prompt of a disaggregated request is reported back.
                disagg_items=[] if s.seq_id in self.report_prompts else None,
                hash_token_ids=s.hash_prompt)), **self._media_of(s))
            if s.prompt_logprobs:
                self.wants_prompt.add(s.seq_id)
            self.added.add(s.seq_id)
        for sid, limit in gates:
            self.core.set_prefill_limit(sid, limit)
        if aborts:
            self.core.add_aborts(aborts)
        self._unpin()
        self.core.tick(self)
        if self.remote:
            self._refetch()
        self.core.check()
        if self.host_buffers is None:
            outputs = self.core.take_outputs()
        else:
            outputs = []
            for data in self.core.take_output_packages():
                self.trace.packages.append(bytes(data))
                pkg = frontend_wire.decode_output(data)
                outputs.append((pkg.seq_ids, pkg.tokens, pkg.finished, list(pkg.errors.items())))
        for seq_ids, tokens, free_ids, errors in outputs:
            self.trace.record(seq_ids, tokens, free_ids, dict(errors))
        # A request is dropped once, and only if no plan ever admitted it.
        for sid in self.core.take_dropped():
            assert sid not in self.admitted_ever and sid not in self.dropped, "dropped request"
            self.dropped.add(sid)

    def idle(self):
        idle = (self.core.idle() and self.core.num_live_requests() == 0
                and not self.claim_q and not self.unpin_at and not self.refetch_q)
        if idle:
            # Every request ended admitted or was reported dropped.
            assert self.added == self.admitted_ever | self.dropped, "request neither admitted nor dropped"
        return idle

    def num_free_pages(self):
        return self.core.num_free_pages()
