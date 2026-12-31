"""The worker loop with ``Worker`` as its runner, on a CPU stand-in for
the model and over real sockets.

The fake runner executes each launched step at once: it writes the row's
inputs into its KV pages through the device page-table rows the plans'
writes fill, resolves a ``-(req + 1)`` input from the last token it sampled for
that request slot, and samples the replay model from the context it reads
back. A wrong table write, a stale slot mapping or a lost device input changes
the text, so every request must produce ``oracle``'s output.

With speculation the fake verifies like the simulator's GPU: from the
device's own context length and last token when it chains on its
predecessor, else from the host relay, which needs the record's placeholders
to be exactly where the runner expects them.
"""
import contextlib
import json
import time
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("gllm._worker")

from engine_core_sim import (  # noqa: E402
    EOS, PAGE_SIZE, S0, draft, fold, fold_all, model, oracle, repeat_workload, workload,
)

from frontend_wire import decode_output, encode_input  # noqa: E402
from gllm._worker import ArenaGrid, Pull, Push, Request  # noqa: E402
from gllm._worker import Links  # noqa: E402
from gllm.runtime.input_kernels import RowField  # noqa: E402
from gllm.runtime.dp_step import ReplicaStep  # noqa: E402
from gllm.workers import worker as worker_module  # noqa: E402
from gllm.workers.worker import Worker  # noqa: E402
from gllm.layers.sampler import Sampler  # noqa: E402
from gllm.runtime.async_runtime import StepOutput  # noqa: E402
from gllm.structured_output import StructuredOutput  # noqa: E402


# Whether each request's latest staged row samples, by seq_id (follower
# records take no new attributes).
_SAMPLES = {}
# ``id(record) -> (ctx, qlen, inputs)``: each stage record's latest staged row.
_ROWS = {}


def _stage_rows(seqs, plan, first=0):
    """Give the fake model each row's input as the plan stages it (the
    records themselves are left alone between steps)."""
    meta, ids = plan.meta, plan.ids.tolist()
    samples = plan.view("samples").tolist()
    for i, seq in enumerate(seqs, first):
        ctx, qlen, start = meta[i, :3].tolist()
        _ROWS[id(seq)] = (ctx, qlen, ids[start:start + qlen])
        _SAMPLES[seq.seq_id] = bool(samples[i])


def worker_config(**options):
    """The engine options a worker hands its core."""
    return SimpleNamespace(**dict(
        dict(schedule_method="chunked_prefill", enable_prefix_caching=True, maxd=8, maxp=64,
             minp=1, iterp=1, init_new_token_ratio=0.1, min_new_token_ratio=0.1), **options))


class _InputData:
    """The runner's one input: a step is staged into it, then written to
    the device buffers."""

    def __init__(self, memory_manager):
        self.seqs = None
        self.memory_manager = memory_manager
        self.page_tables = memory_manager._device_page_tables
        self.staged = False

    def stage_plan(self, seqs, plan, step, *, num_decodes, num_mtp_verify_rows=0):
        # The rows run as the step's packed input says, not as the records
        # (left alone between steps when the runner reads them on demand).
        assert plan.staged and plan.num_rows == len(seqs)
        self.memory_manager._device_page_tables.bind(seqs, plan)
        _stage_rows(seqs, plan)
        for name in ("req", "samples", "logprobs", "prompt_logprobs"):
            setattr(self, f"row_{name}_cpu", plan.view(name))
        if num_decodes is None:
            # A later pipeline stage: the plan says which rows decode.
            num_decodes = plan.num_decode
        state = None if plan.state is None else plan.state[:, 0].tolist()
        self.staged = True
        self._stage(seqs, num_decodes, plan.view("snapshot").tolist(), state)

    def _stage(self, seqs, num_decodes, snapshots, state_blocks):
        self.seqs = list(seqs)
        # Each row's committed state block, as the plan names it.
        self.state_blocks = state_blocks
        # The plan names each prefill row's snapshot block, if any.
        self.ssm_snapshot_write_slot_per_seq_cpu = torch.full((len(seqs),), -1, dtype=torch.int32)
        for i, block in enumerate(snapshots):
            if block >= 0:
                assert i >= num_decodes, "a decode row takes a snapshot"
                self.ssm_snapshot_write_slot_per_seq_cpu[i] = block


class _Tables:
    """The device page table on the host, written only by the plans'
    writes, as the runner's is."""

    capacity = 256
    dummy_row = capacity

    def __init__(self):
        self.rows = {}
        # Each request's pages as its last step's device row held them.
        self.pages = {}

    def apply_device_writes(self, writes):
        for row, col, page in zip(*writes.tolist()):
            assert 0 <= row < self.capacity
            self.rows.setdefault(row, {})[col] = page

    def bind(self, seqs, plan):
        """Record the pages each row's device row holds, which the fake
        runner reads and writes KV through."""
        meta = plan.meta
        for seq, row, pages in zip(seqs, meta[:, RowField.TABLE].tolist(),
                                   meta[:, RowField.PAGES].tolist()):
            held = self.rows.get(row, {})
            table = [held.get(c) for c in range(pages)]
            assert None not in table, f"device row {row} misses a page"
            self.pages[seq.seq_id] = table



class _CpuStaging:
    """``PlanStaging`` on the host: the device section stays in memory."""

    def __init__(self, device):
        pass

    def load(self, data):
        from gllm.runtime.core_plan import Plan

        return Plan(bytes(data))

    def upload(self, plan, stream):
        from gllm.runtime.core_plan import DeviceStep

        return DeviceStep(plan, torch.from_numpy(plan.words.copy()))


@pytest.fixture(autouse=True)
def _host_staging(monkeypatch):
    monkeypatch.setattr(worker_module, "PlanStaging", _CpuStaging)
    # The fake runner's streams are host-side stand-ins.
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())


class _StateSegment:
    """Recurrent state per block: a fold over every token the block has seen."""

    def __init__(self):
        self.state = {0: S0}
        self.restores = 0

    def _reset_block(self, block):
        self.state[block] = S0

    def reset_blocks(self, blocks):
        for block in blocks:
            self._reset_block(block)

    def copy_state(self, src_kind, src, dst_kind, dst):
        assert (src_kind, dst_kind) == ("snapshot", "working")
        assert src in self.state, f"restore from unwritten snapshot {src}"
        self.state[dst] = self.state[src]
        self.restores += 1


class _Event:
    def synchronize(self):
        pass


class _LastTokens:
    def __init__(self):
        self.last = {}
        self.rows = None

    def set_rows(self, reqs, slots, stream):
        assert slots.tolist() == [r + 1 for r in reqs]
        self.rows = list(reqs)



class _Completion:
    def __init__(self, seq_ids, output_seq_ids, rows):
        self.seq_ids = seq_ids
        self.output_seq_ids = output_seq_ids
        self.rows = rows


class _Runner:
    """The parts of ``OverlapModelRunner`` the worker drives."""

    def __init__(self, pages, hybrid=False, spec_k=0):
        self.model = SimpleNamespace()
        self.last_tokens = _LastTokens()
        self.kv = {}
        self.dummy = 0 if not hybrid else pages - 1
        # A state block spans three arena pages, as in the replay tests.
        caches = [("kv_cache", 1024)] + ([("ssm_state", 3072)] if hybrid else [])
        grid = ArenaGrid([caches], 0, 16)
        grid.pages = pages
        arena = SimpleNamespace(grid=grid)
        self.ssm = _StateSegment() if hybrid else None
        self.memory_manager = SimpleNamespace(
            cache_arena=arena, num_pages=pages, page_size=PAGE_SIZE, dummy_page=self.dummy,
            vocab_size=1000,
            ssm_segment=self.ssm, dsv4_state_segment=None,
            segment=SimpleNamespace(), ssm_snapshot_stride=1,
        )
        # The worker takes the device page table from here at start.
        self.memory_manager._device_page_tables = _Tables()
        self.input_data = _InputData(self.memory_manager)
        self.speculator = SimpleNamespace(
            enabled=spec_k > 0, num_drafts=spec_k, max_batch=0, draft_page_limit=0,
            can_speculate=self.can_speculate, can_chain=self.can_chain, collect=self.collect,
            host_tokens=lambda buf, n: self.next_tokens_bufs[buf][:n].numpy().tobytes())
        self.dp = SimpleNamespace(plan=lambda dp: dp, run_filler=self.run_filler)
        self.prompt_logprobs = SimpleNamespace(take=self.take_prompt_logprobs)
        # Device state per request slot: tokens in the KV cache, and the
        # uncached last token a verify leaves for its successor (the sampler's
        # ``LastTokens`` sees only plain steps).
        self.dev_ctx = {}
        self.dev_last = {}
        # Host draft seeds: the position of the token each one predicts.
        self.relay = {}
        self.sampler = Sampler()
        # Requests whose acceptance stays on the device for a successor.
        self.live = None
        self.spec_steps = self.chained = self.begin_calls = 0
        self.max_num_batched_tokens = 64
        self.overlap_depth = 1
        self.max_running_seqs = 8
        self.model_max_length = 4096
        self.use_mm = False
        self.forward_stream = SimpleNamespace(device=torch.device("cpu"))
        self.next_tokens_bufs = [torch.zeros(64, dtype=torch.long) for _ in range(4)]
        self._buf = 0
        self.freed = []
        # What the DP replicas run, per forward, and filler steps run.
        self.forwards = []
        self.dummies = 0


    def admit(self, req, seq):
        self.sampler.bind(req, seq)

    def release(self, req):
        self.freed.append(req)
        self.sampler.release(req)

    def take_prompt_logprobs(self, req):
        return None

    def launch(self, seqs, step):
        plan = step.plan
        if plan.decode_width > 1:
            if plan.chain:
                self._remap(plan)
            completion = self._verify(step, list(seqs[:step.num_verify]), list(seqs[step.num_verify:]))
            # A plain step that follows reads each row's last committed token.
            for req in self.live_reqs:
                self.last_tokens.last[req] = self.dev_last[req]
            return StepOutput(completion=completion)
        self.input_data.stage_plan(seqs, plan, step.device, num_decodes=plan.num_decode)
        self.last_tokens.set_rows(plan.view("req").tolist(), step.device.slots, self.forward_stream)
        self.prepare_input()
        return StepOutput(*self.run_plain(step.dp))

    def prepare_input(self):
        assert self.input_data.staged, "no step was staged since the last one"
        self.input_data.staged = False

    # ---- speculation --------------------------------------------------

    def can_speculate(self, seq_ids, reqs, ctx):
        # Now and then a plain step, as past the batch-size crossover.
        self.begin_calls += 1
        if self.begin_calls % 7 == 0:
            return False
        live = self.live or ()
        return all(seq_id in live or self.relay.get(seq_id) == c
                   for seq_id, c in zip(seq_ids, ctx))

    def can_chain(self, top_ks):
        # Now and then a bucket miss: the predecessor drains first. The core
        # itself chains only rows of the cohort in flight.
        self.spec_steps += 1
        return self.live is not None and self.spec_steps % 5 != 0

    def _remap(self, plan):
        seq_ids = plan.view("seq")[:plan.num_decode].tolist()
        assert self.live is not None and set(seq_ids) <= self.live
        self.chained += 1

    def run_filler(self, dp, own):
        assert tuple(own) == tuple(dp[0])
        self.forwards.append(dp)
        self.dummies += 1
        return _Event()

    def _verify(self, step, decode, prefill):
        plan = step.plan
        if step.dp is not None:
            self.forwards.append(step.dp)
        k = self.speculator.num_drafts
        self.memory_manager._device_page_tables.bind(decode + prefill, plan)
        rows = []
        staged_ctx = plan.view("ctx").tolist()
        for i, seq in enumerate(decode):
            req = seq.slot
            if self.live is not None and seq.seq_id in self.live:
                x1 = self.dev_last[req]
            else:
                # Host relay: the core names the last committed token,
                # the uncached one.
                assert self.relay.get(seq.seq_id) == staged_ctx[i], seq.seq_id
                x1 = int(plan.meta[i][5])
                assert x1 == self.dev_last[req], (seq.seq_id, x1)
            ctx = self.dev_ctx[req]
            # The staged context bounds the device's from above.
            assert ctx <= staged_ctx[i]
            context = self._read(seq, ctx) + [x1]
            drafts = []
            for _ in range(k):
                drafts.append(draft(context + drafts))
            accepted = []
            for d in drafts:
                if d != model(context + accepted):
                    break
                accepted.append(d)
            bonus = model(context + accepted)
            # Every draft is a verify input, written whether accepted or not.
            for j, tok in enumerate([x1] + drafts):
                self._write(seq, ctx + j, tok)
            self.dev_ctx[req] = ctx + 1 + len(accepted)
            self.dev_last[req] = bonus
            rows.append(accepted + [bonus])
        _stage_rows(prefill, plan, first=len(decode))
        for seq in prefill:
            rows.append([self._run_row(seq, seq.slot, scatter=False)])
        live = decode + [s for s in prefill if _SAMPLES[s.seq_id]]
        self.live = {s.seq_id for s in live}
        self.live_reqs = [s.slot for s in live]
        # The plan names each row's request.
        assert plan.view("seq").tolist() == [s.seq_id for s in decode + prefill]
        ids = tuple(s.seq_id for s in decode)
        return _Completion(ids, ids + tuple(s.seq_id for s in prefill), rows)

    def collect(self, completion, seqs, seq_ids, *, materialize_state=True, materialize_seqs=None):
        # The plan's ids name the records the step ran.
        assert tuple(s.seq_id for s in seqs) == tuple(seq_ids) == completion.seq_ids
        if materialize_state:
            for seq in materialize_seqs:
                if seq.seq_id in self.live and seq.slot is not None:
                    self.relay[seq.seq_id] = self.dev_ctx[seq.slot]
            self.live = None
        return completion.rows

    # ---- one row --------------------------------------------------------

    def _pages(self, seq):
        return self.memory_manager._device_page_tables.pages[seq.seq_id]

    def _write(self, seq, pos, tok):
        pages = self._pages(seq)
        assert pos < len(pages) * PAGE_SIZE, f"request {seq.seq_id}: no page at {pos}"
        self.kv[(pages[pos // PAGE_SIZE], pos % PAGE_SIZE)] = tok

    def _read(self, seq, end):
        pages = self._pages(seq)
        return [self.kv[(pages[p // PAGE_SIZE], p % PAGE_SIZE)] for p in range(end)]

    def _resolve(self, seq, req):
        inputs = list(_ROWS[id(seq)][2])
        if inputs and inputs[0] < 0:
            assert inputs[0] == -(req + 1)
            inputs[0] = self.last_tokens.last[req]
        return inputs

    def _run_row(self, seq, req, i=None, snapshots=None, scatter=True, inputs=None,
                 sample=True):
        """Run one row; only the plain sampler scatters into ``LastTokens``.

        A pipeline stage before the last one only writes its inputs and
        state; the last stage takes its inputs as activations.
        """
        assert self._pages(seq)[0] != self.dummy
        if inputs is None:
            inputs = self._resolve(seq, req)
        ctx, qlen, _ = _ROWS[id(seq)]
        assert len(inputs) == qlen
        for j, tok in enumerate(inputs):
            self._write(seq, ctx + j, tok)
        end = ctx + len(inputs)
        context = self._read(seq, end)
        if self.ssm is not None:
            slot = self.input_data.state_blocks[i]
            assert slot, f"request {seq.seq_id} has no state block"
            state = self.ssm.state.get(slot)
            assert state == fold_all(context[:ctx]), f"request {seq.seq_id}: stale state"
            for t in inputs:
                state = fold(state, t)
            self.ssm.state[slot] = state
            snap = int(snapshots[i])
            if snap >= 0:
                self.ssm.state[snap] = state
        if not sample:
            return None
        tok = model(context)
        self.dev_ctx[req] = end
        if _SAMPLES[seq.seq_id]:
            self.relay[seq.seq_id] = end
            self.dev_last[req] = tok
            if scatter:
                self.last_tokens.last[req] = tok
        return tok

    def run_plain(self, dp=None):
        seqs = self.input_data.seqs
        rows = self.last_tokens.rows
        assert rows is not None and len(rows) == len(seqs)
        self.last_tokens.rows = None
        self.forwards.append(dp)
        buf = self._buf
        self._buf = (buf + 1) % len(self.next_tokens_bufs)
        # Ordinary input prep reads the host relay; speculative device state
        # must have been materialized first.
        assert self.live is None
        snapshots = self.input_data.ssm_snapshot_write_slot_per_seq_cpu
        for i, (req, seq) in enumerate(zip(rows, seqs)):
            self.next_tokens_bufs[buf][i] = self._run_row(seq, req, i, snapshots)
        return _Event(), buf, None


class _Pipe:
    """Two pipeline stages in one process.

    Stage 0 resolves each row's input (a device row from the tokens fed back
    to it), writes it into its own KV pages and sends it on as the step's
    activations. The last stage runs the step from those activations
    through the page tables it mirrored from the plans, checks that its own
    ``last_token`` resolution agrees, samples and feeds the tokens back in
    row order; stage 0 scatters them by request.
    """

    def __init__(self):
        self.stage = 0
        self.acts = deque()
        self.feedback = deque()
        self.leader = self.follower = None

    def is_stage(self, stage):
        return lambda: self.stage == stage

    def pump(self):
        """Run the last stage over every step stage 0 sent activations for."""
        outer, self.stage = self.stage, 1
        try:
            _step_until(self.follower, lambda: not self.acts)
        finally:
            self.stage = outer
        lead = self.leader.model_runner
        while self.feedback:
            rows, tokens = self.feedback.popleft()
            for req, tok in zip(rows, tokens):
                lead.last_tokens.last[req] = tok
            buf = lead.pending_bufs.popleft()
            lead.next_tokens_bufs[buf][: len(tokens)] = torch.tensor(tokens)

    def settle(self, condition):
        """Run the last stage until it has caught up."""
        self.stage = 1
        _step_until(self.follower, condition)
        self.stage = 0


class _PipeEvent:
    def __init__(self, pipe):
        self.pipe = pipe

    def synchronize(self):
        self.pipe.pump()


class _FirstStage(_Runner):
    def __init__(self, pipe, *args, **kw):
        super().__init__(*args, **kw)
        self.pipe = pipe
        self.overlap_depth = 4
        # ``depth`` uncollected, the one just launched and the one being written.
        self.next_tokens_bufs = [torch.zeros(64, dtype=torch.long) for _ in range(6)]
        self.pending_mm_ctx = None
        self.uses_mrope = False
        self.pending_bufs = deque()

    def run_plain(self, dp=None):
        seqs = self.input_data.seqs
        rows, self.last_tokens.rows = self.last_tokens.rows, None
        assert rows is not None and len(rows) == len(seqs)
        # ``wait_for_inputs``: a device row's producer has fed back.
        self.pipe.pump()
        snapshots = self.input_data.ssm_snapshot_write_slot_per_seq_cpu
        acts = []
        for i, (req, seq) in enumerate(zip(rows, seqs)):
            inputs = self._resolve(seq, req)
            self._run_row(seq, req, i, snapshots, inputs=inputs, sample=False)
            acts.append(inputs)
        self.pipe.acts.append(acts)
        buf = self._buf
        self._buf = (buf + 1) % len(self.next_tokens_bufs)
        self.pending_bufs.append(buf)
        return _PipeEvent(self.pipe), buf, None


class _LastStage(_Runner):
    def __init__(self, pipe, *args, **kw):
        super().__init__(*args, **kw)
        self.pipe = pipe
        self.overlap_depth = 4
        self.steps = 0
        self.logprobs = False

    def run_plain(self, dp=None):
        seqs = self.input_data.seqs
        rows, self.last_tokens.rows = self.last_tokens.rows, None
        assert rows is not None and len(rows) == len(seqs)
        acts = self.pipe.acts.popleft()
        assert len(acts) == len(seqs)
        snapshots = self.input_data.ssm_snapshot_write_slot_per_seq_cpu
        tokens = []
        for i, (req, seq) in enumerate(zip(rows, seqs)):
            assert self._resolve(seq, req) == acts[i], f"request {seq.seq_id}: stale input"
            tok = self._run_row(seq, req, i, snapshots, inputs=acts[i])
            tokens.append(tok if tok is not None else 0)
        self.pipe.feedback.append((list(rows), tokens))
        self.steps += 1
        if not self.logprobs:
            return _Event(), 0, None
        sampled = torch.tensor(tokens, dtype=torch.float32)
        self.lp_sampled_bufs = [-sampled]
        self.lp_topid_bufs = [torch.stack([sampled, sampled + 1], 1).long()]
        self.lp_topval_bufs = [torch.stack([-sampled, -sampled - 1], 1)]
        return _Event(), 0, 2

    def take_prompt_logprobs(self, req):
        return [None, (req, -0.5, [], [])]


def _step_until(w, condition):
    """Run ``w``'s loop until ``condition()``."""
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        w.loop.step(w)


def _core_worker(runner, links, rank=0):
    """A worker as ``init`` leaves it, its links' other ends the test's."""
    w = Worker.__new__(Worker)
    w.model_runner = runner
    w.config = worker_config(nnodes=1)
    w.rank = rank
    w.links = links
    w.profiles, w.memories = [], []
    w.profile_output_dir = "/traces/"
    w.profile = w.profiles.append

    def memory(name, tags):
        # The core is free for the runner here.
        dropped = w.core.drop_cached_contents() if w.core is not None else 0
        w.memories.append((name, tags))
        return json.dumps({"cmd": name, "ok": True, "dropped": dropped})

    w.memory = memory
    w._init_role_state()
    w.loop = w._build_loop()
    return w


class _Client:
    """The front end's ends of a driver's links."""

    def __init__(self, tmp_path):
        self.sent = []
        requests, output = (f"ipc://{tmp_path}/{name}" for name in ("requests", "output"))
        self._output = Pull(output)
        self.ends = dict(requests=Pull(requests), output=Push(output))
        self._requests = Push(requests)

    def send(self, seqs=(), aborts=(), control=None):
        self._requests.send(encode_input(seqs, aborts, control, log=None))
        # The loop polls: let it find the message in this iteration.
        time.sleep(0.002)

    def receive(self):
        while (data := self._output.recv()) is not None:
            self.sent.append(decode_output(data))
        return self.sent

    def finished(self):
        return {seq_id for out in self.receive() for seq_id in out.finished}


def _pipeline(monkeypatch, tmp_path, pages, hybrid):
    pipe = _Pipe()
    first, last = pipe.is_stage(0), pipe.is_stage(1)
    monkeypatch.setattr(worker_module, "is_first_pp_rank", first)
    monkeypatch.setattr(worker_module, "is_last_pp_rank", last)
    monkeypatch.setattr(worker_module, "is_output_rank", last)
    monkeypatch.setattr(worker_module, "get_pp_size", lambda: 2)
    plans, logprobs = (f"ipc://{tmp_path}/{name}" for name in ("plans", "logprobs"))
    client = _Client(tmp_path)
    links = [
        Links(stages=[Push(plans)], logprobs=Pull(logprobs), **client.ends),
        Links(plans=Pull(plans), logprobs=Push(logprobs)),
    ]
    stages = []
    for stage, cls in ((1, _LastStage), (0, _FirstStage)):
        pipe.stage = stage
        stages.append(_core_worker(cls(pipe, pages, hybrid), links[stage], stage))
    pipe.follower, pipe.leader = stages
    pipe.leader.client = client
    return pipe


def _worker(tmp_path, pages, hybrid=False, spec_k=0):
    client = _Client(tmp_path)
    w = _core_worker(_Runner(pages, hybrid, spec_k), Links(**client.ends))
    w.client = client
    return w


def _request(spec):
    return Request(spec.seq_id, list(spec.prompt), [EOS], spec.output_len, temperature=0)


def _run(w, specs):
    arrivals = deque(sorted(specs, key=lambda s: s.arrive))
    aborts = {s.seq_id: s.abort for s in specs if s.abort is not None}
    everyone = {s.seq_id for s in specs}
    tick, deadline = 0, time.monotonic() + 30
    while arrivals or w._launched or not w.core.idle() or w.client.finished() != everyone:
        new = []
        while arrivals and arrivals[0].arrive <= tick:
            new.append(_request(arrivals.popleft()))
        due = [sid for sid, t in aborts.items() if t == tick]
        if new or due:
            w.client.send(new, due)
        w.loop.step(w)
        tick += 1
        assert time.monotonic() < deadline, "timed out"
    return aborts


@pytest.mark.parametrize("pages,seed", [(40, 2)])
def test_core_worker_outputs_match_oracle(monkeypatch, tmp_path, pages, seed):
    w = _worker(tmp_path, pages)
    specs = workload(seed, num_requests=24, abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    assert w.core.num_free_pages() + 1 == pages


@pytest.mark.parametrize("pages,seed", [(600, -60)])
def test_core_worker_hybrid_state(monkeypatch, tmp_path, pages, seed):
    # State commands are enqueued on the forward stream; there is none here.
    w = _worker(tmp_path, pages, hybrid=True)
    specs = repeat_workload(-seed) if seed < 0 else workload(seed, num_requests=24,
                                                             abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    if seed < 0:
        assert w.model_runner.ssm.restores > 0


@pytest.mark.parametrize("pages,seed", [(60, 2)])
def test_core_worker_speculative(monkeypatch, tmp_path, caplog, pages, seed):
    caplog.set_level("INFO")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    w = _worker(tmp_path, pages, spec_k=2)
    w.model_runner.forward_stream.wait_stream = lambda stream: None
    specs = workload(seed, num_requests=24, abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    mr = w.model_runner
    assert mr.spec_steps > 0 and mr.chained > 0
    assert w.core.num_free_pages() + 1 == pages
    # The status log reports the draft acceptance the core counted.
    w._log_spec_accept()
    logged = [r.getMessage() for r in caplog.records if "MTP metrics" in r.getMessage()]
    assert logged
    assert w.core.take_spec_accept() == (0, 0, [])


@pytest.mark.parametrize("pages,seed,hybrid", [
    # Long prompts in a tiny cache: preemption, recovery and rejections.
    (24, 26, False),
    # Repeated prompts: snapshot restores on the later stage too.
    (600, -60, True),
], ids=["attn", "hybrid"])
def test_core_worker_pipeline(monkeypatch, tmp_path, pages, seed, hybrid):
    """Plans reach the last stage intact, and its sampled tokens come back
    to stage 0 by request."""
    pipe = _pipeline(monkeypatch, tmp_path, pages, hybrid)
    w = pipe.leader
    if seed < 0:
        specs = repeat_workload(-seed)
    elif pages < 40:
        specs = workload(seed, num_requests=16, max_prompt=140, max_output=60)
    else:
        specs = workload(seed, num_requests=24, abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    follower = pipe.follower
    # Every release reaches the later stage, and so does the sleep command.
    pipe.settle(lambda: follower.loop.num_records() == 0 and follower.memories)
    assert follower.model_runner.steps > 0
    assert follower.memories == [("sleep", ["kv_cache"])]
    if hybrid and seed < 0:
        assert follower.model_runner.ssm.restores > 0


def _check(w, specs, aborts):
    outputs, freed, errors = {}, set(), {}
    for pkg in w.client.sent:
        # One entry per request and package, like the frontend expects.
        assert len(set(pkg.seq_ids)) == len(pkg.seq_ids)
        for sid, tok in zip(pkg.seq_ids, pkg.tokens):
            if sid in freed:
                continue  # the frontend dropped it at retirement
            outputs.setdefault(sid, []).extend(tok if isinstance(tok, list) else [tok])
        freed.update(pkg.finished)
        errors.update(pkg.errors)
    for s in specs:
        assert s.seq_id in freed
        if s.seq_id in errors:
            continue
        want = oracle(s.prompt, s.output_len)
        got = outputs.get(s.seq_id, [])
        if s.seq_id in aborts:
            assert got == want[:len(got)], s.seq_id
        else:
            assert got == want, s.seq_id
    # Every request record is dropped once its slot is released.
    assert w.core.num_records() == 0
    # Sleep mode discards the arena: a later identical prompt must not hit.
    w.client.send(control=("sleep", ["kv_cache"]))
    acks = []
    _step_until(w, lambda: acks.extend(
        o.control_ack for o in w.client.receive() if o.control_ack) or acks)
    assert acks[0]["ok"] and acks[0]["dropped"] > 0
    _, hits = w.core.cache_stats
    w.client.send([Request(999, list(specs[0].prompt), [EOS], 4, temperature=0)])
    _step_until(w, lambda: 999 in w.client.finished() and w.core.idle() and not w._launched)
    assert w.core.cache_stats[1] == hits


def _tokens(client, seq_id):
    return [tok for out in client.receive() for sid, tok in zip(out.seq_ids, out.tokens)
            if sid == seq_id]


def test_pipeline_logprobs_come_from_the_last_stage(monkeypatch, tmp_path):
    """The last stage reports them by row and slot; each request gets as
    many as it asked for, and one that did not ask gets none. Its records
    keep the prompt only for the repetition penalty's mask."""
    pipe = _pipeline(monkeypatch, tmp_path, 40, False)
    pipe.follower.model_runner.logprobs = True
    w, last, records = pipe.leader, pipe.follower, {}
    follow = last.follow

    def follow_and_record(data, released, admitted, seqs, dp):
        records.update((seq.seq_id, (seq.token_ids, seq.prompt_len)) for _, seq in admitted)
        return follow(data, released, admitted, seqs, dp)

    last.follow = follow_and_record
    w.client.send([
        Request(1, [5, 6], [], 6, temperature=0, repetition_penalty=1.2),
        Request(2, [7, 8, 9], [], 6, temperature=0, logprobs=1, prompt_logprobs=0),
    ])
    _step_until(w, lambda: w.client.finished() == {1, 2})
    assert records == {1: ([5, 6], 2), 2: (None, 3)}
    seen = []
    for out in w.client.sent:
        rows = out.logprobs or [None] * len(out.seq_ids)
        for seq_id, tok, row in zip(out.seq_ids, out.tokens, rows):
            if seq_id == 1:
                assert row is None
            else:
                assert row == (-tok, [tok], [-tok])
                seen.append(tok)
    assert seen == _tokens(w.client, 2) and len(seen) == 6
    (got,) = [out.prompt_logprobs for out in w.client.sent if out.prompt_logprobs]
    assert list(got) == [2] and got[2][0] is None and got[2][1][1:] == (-0.5, [], [])


def test_tp_peer_runs_the_drivers_steps(monkeypatch, tmp_path):
    """A peer's core sees what the driver's does, in the same iterations, so
    both launch the same plans; the driver alone answers the front end."""
    path = f"ipc://{tmp_path}/peer"
    client = _Client(tmp_path)
    inbox = Pull(path)
    driver = _core_worker(_Runner(40), Links(peers=[Push(path)], **client.ends))
    peer = _core_worker(_Runner(40), Links(driver=inbox), 1)
    monkeypatch.setattr(peer, "_is_driver", lambda: False, raising=False)
    grammars = {}

    def grammar(req):
        done = grammars.setdefault(req.seq_id, Future())
        return done

    plans = {0: [], 1: []}
    for w in (driver, peer):
        w.model_runner.grammars = SimpleNamespace(request=grammar)
        launch = w.launch

        def record(data, *args, launch=launch, log=plans[w.rank]):
            log.append(bytes(data))
            launch(data, *args)

        w.launch = record

    class Both:
        def step(self, _):
            driver.loop.step(driver)
            peer.loop.step(peer)
            assert plans[0] == plans[1]

    both = SimpleNamespace(loop=Both())
    specs = workload(3, num_requests=12, abort_rate=0.2)
    constrained = [
        Request(seq_id, [3, 4, 5], [EOS], 4, temperature=0,
                structured_output=StructuredOutput(schema))
        for seq_id, schema in ((100, "{}"), (101, '{"title":"broken"}'))
    ]
    client.send(constrained, control="start_profile")
    client.send([_request(s) for s in specs])
    ids = {s.seq_id for s in specs}
    # Other requests run while the grammars compile.
    _step_until(both, lambda: ids <= client.finished())
    assert client.finished() == ids
    grammars[100].set_result(None)
    grammars[101].set_exception(ValueError("cannot compile"))
    _step_until(both, lambda: {100, 101} <= client.finished())
    for s in specs:
        assert _tokens(client, s.seq_id) == oracle(s.prompt, s.output_len)
    assert _tokens(client, 100) == oracle([3, 4, 5], 4)
    refused = {k: v for out in client.sent for k, v in out.error_codes.items()}
    assert refused == {101: "invalid_request"} and _tokens(client, 101) == []
    # One session directory, named by the driver.
    ((path,), again) = driver.profiles, peer.profiles
    assert path.startswith("/traces/trace_session_") and again == [path]


@pytest.mark.parametrize("spec_k", [0, 2])
def test_dp_replica_joins_every_step_of_the_others(monkeypatch, tmp_path, spec_k):
    """While another replica has work, each iteration joins the barrier once
    and runs a step: a filler one without requests of its own. All of them
    know what the others draft and verify."""
    monkeypatch.setattr(worker_module, "is_dp_lockstep", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    w = _worker(tmp_path, 60, spec_k=spec_k)
    mr = w.model_runner
    mr.forward_stream.wait_stream = lambda stream: None
    mr.verify_width = 1 + spec_k
    joined, others = [], [True]
    # The other replica decodes, or verifies.
    busy = (4 + 4 * spec_k, 0, 4, 0, 4, 1) if spec_k else (4, 4, 0, 0, 0, 0)

    def gather(step, idle):
        joined.append((step[0], idle))
        return [tuple(step), busy if others[0] else (0,) * 6], idle and not others[0]

    monkeypatch.setattr(worker_module, "dp_all_gather_rows", gather)
    for _ in range(5):
        w.loop.step(w)
    filler = (1 + spec_k, 0, 1, 0, 0, 0) if spec_k else (1, 1, 0, 0, 0, 0)
    steps = [[tuple(row) for row in step] for step in mr.forwards]
    assert mr.dummies == 5 and joined == [(0, True)] * 5 and steps == [[filler, busy]] * 5
    specs = workload(4, num_requests=8)
    aborts = _run(w, specs)
    # One forward per barrier, told what every replica runs.
    assert len(joined) == len(mr.forwards)
    own = [ReplicaStep(*step[0]) for step in mr.forwards]
    assert any(step.prefills for step in own)
    for step in own:
        assert step.tokens >= step.decodes + step.verifies * (1 + spec_k) + step.prefills > 0
        # A verify step drafts for its rows first, and holds no plain ones.
        assert step.drafts in (0, step.verifies) and not (step.decodes and step.verifies)
        assert step.mode == 0
    assert any(step.drafts and step.prefills for step in own) == bool(spec_k)
    fillers = mr.dummies
    others[0] = False
    for _ in range(3):
        w.loop.step(w)
    assert mr.dummies == fillers
    _check(w, specs, aborts)


@pytest.mark.parametrize("k", [1, 3, 7])
def test_single_verify_tail_drains(monkeypatch, tmp_path, k):
    from engine_core_sim import Spec

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(f"{__name__}.draft", model)
    w = _worker(tmp_path, 60, spec_k=k)
    w.model_runner.forward_stream.wait_stream = lambda stream: None
    specs = [Spec(1, [7] * 32, k + 2, 0)]
    aborts = _run(w, specs)
    assert w.model_runner.spec_steps > 0
    assert w.model_runner.chained == 0
    _check(w, specs, aborts)
