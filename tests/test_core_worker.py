"""``CoreWorker`` as the engine core's runner, on a CPU stand-in for the model.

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
from collections import deque
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("gllm._engine_core")

from engine_core_sim import (  # noqa: E402
    EOS, PAGE_SIZE, S0, draft, fold, fold_all, model, oracle, repeat_workload, workload,
)

from gllm.distributed import wire  # noqa: E402
from gllm.distributed.comm import IPCPackage  # noqa: E402
from gllm.distributed.wire import decode_input, decode_output, encode_input  # noqa: E402
from gllm.runtime.sequence import GenerationSequence  # noqa: E402
from gllm.runtime.input_kernels import RowField  # noqa: E402
from gllm.workers import core_worker  # noqa: E402
from gllm.workers.core_worker import CoreWorker  # noqa: E402
from gllm.speculative.relay import DraftSeeds  # noqa: E402
from gllm.layers.sampler import Sampler  # noqa: E402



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


class _InputData:
    use_ssm_cache = False

    def __init__(self, memory_manager=None, **_):
        self.seqs = None
        self.memory_manager = memory_manager
        self.segment = getattr(memory_manager, "segment", None)

    def cal_input_staged(self, seqs, plan, step, *, num_decodes, num_mtp_verify_rows=0):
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

    def copy_to_input_buffer(self, segment):
        pass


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
    monkeypatch.setattr(core_worker, "PlanStaging", _CpuStaging)
    # The fake runner's streams are host-side stand-ins.
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())


class _HybridInputData(_InputData):
    use_ssm_cache = True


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

    def set_rows(self, reqs, stream):
        self.rows = list(reqs)

    def set_rows_device(self, reqs, slots, stream):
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
        self.kv = {}
        self.dummy = 0 if not hybrid else pages - 1
        arena = SimpleNamespace(
            physical_page_bytes=64,
            allocator=SimpleNamespace(num_physical_pages=pages),
            # A state block spans three arena pages, as in the replay tests.
            cache=lambda name: SimpleNamespace(slot_bytes=64 if name == "kv_cache" else 192),
        )
        self.ssm = _StateSegment() if hybrid else None
        self.memory_manager = SimpleNamespace(
            cache_arena=arena, num_pages=pages, page_size=PAGE_SIZE, dummy_page=self.dummy,
            vocab_size=1000,
            ssm_segment=self.ssm, dsv4_state_segment=None,
            segment=SimpleNamespace(), ssm_snapshot_stride=1,
        )
        # The worker takes the device page table from here at start.
        self.input_data = SimpleNamespace(page_tables=_Tables())
        self.memory_manager._device_page_tables = self.input_data.page_tables
        self.mtp_enabled = spec_k > 0
        self.speculative_num_draft_tokens = spec_k
        self._mtp_max_batch = 0
        self.tie_overflow_logs = 0
        self.log_mtp_tie_overflow = self._count_tie_overflow_log
        # Device state per request slot: tokens in the KV cache, and the
        # uncached last token a verify leaves for its successor (the sampler's
        # ``LastTokens`` sees only plain steps).
        self.dev_ctx = {}
        self.dev_last = {}
        # Host draft seeds: the position of the token each one predicts.
        self.relay = {}
        self._mtp_seeds = DraftSeeds(64, "cpu")
        self.sampler = Sampler()
        # Requests whose acceptance stays on the device for a successor.
        self.live = None
        self.mtp_decode = None
        self.spec_steps = self.chained = self.begin_calls = 0
        self.enable_prefix_caching = True
        self.maxd, self.maxp, self.max_num_batched_tokens = 8, 64, 64
        self.minp, self.iterp = 1, 1
        self.init_new_token_ratio = self.min_new_token_ratio = 0.1
        self.overlap_depth = 1
        self.max_running_seqs = 8
        self.model_max_length = 4096
        self.use_mm = False
        self.forward_stream = SimpleNamespace(device=torch.device("cpu"))
        self.next_tokens_bufs = [torch.zeros(64, dtype=torch.long) for _ in range(4)]
        self._buf = 0
        self.freed = []
        # Graph bucket per forward (DP attention), and filler steps run.
        self.forwards = []
        self.dummies = 0


    def _count_tie_overflow_log(self):
        self.tie_overflow_logs += 1
    def _mm_precompute_hash(self, seq):
        pass

    def free_follower_state(self, seq_id, req=None):
        self.freed.append(seq_id)
        if req is not None:
            self.sampler.release(req)

    def prepare_input_cpu(self, input_data):
        self.input_data = input_data

    def prepare_input_gpu(self):
        self.input_data.copy_to_input_buffer(self.memory_manager.segment)

    # ---- speculation --------------------------------------------------

    def mtp_begin_iter(self, n, *, seq_ids=None, reqs=None, ctx=None):
        if not n:
            return False
        # Now and then a plain step, as past the batch-size crossover.
        self.begin_calls += 1
        if self.begin_calls % 7 == 0:
            return False
        live = self.live or ()
        return all(seq_id in live or self.relay.get(seq_id) == c
                   for seq_id, c in zip(seq_ids, ctx))

    def mtp_async_can_chain(self, top_ks):
        # Now and then a bucket miss: the predecessor drains first. The core
        # itself chains only rows of the cohort in flight.
        self.spec_steps += 1
        return self.live is not None and self.spec_steps % 5 != 0

    def mtp_publish_last_tokens(self):
        for req in self.live_reqs:
            self.future_map.last[req] = self.dev_last[req]

    def mtp_async_remap(self, nd):
        seq_ids = self._mtp_staged_step[0].view("seq")[:nd].tolist()
        assert self.live is not None and set(seq_ids) <= self.live
        self.chained += 1

    def prepare_input_mtp(self, seqs):
        self.mtp_decode = list(seqs)

    def step_once_mtp_async(self):
        return self._verify(self.mtp_decode, [])

    def step_once_mtp_mixed(self, decode, prefill, *, async_publish=False):
        assert async_publish
        return self._verify(list(decode), list(prefill))

    def _verify(self, decode, prefill):
        k = self.speculative_num_draft_tokens
        self.memory_manager._device_page_tables.bind(decode + prefill, self._mtp_staged_step[0])
        rows = []
        plan = self._mtp_staged_step[0]
        staged_ctx = plan.view("ctx").tolist()
        for i, seq in enumerate(decode):
            req = seq._core_req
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
        self.input_data = SimpleNamespace(seqs=prefill, ssm_snapshot_write_slot_per_seq_cpu=None)
        _stage_rows(prefill, plan, first=len(decode))
        for seq in prefill:
            rows.append([self._run_row(seq, seq._core_req, scatter=False)])
        live = decode + [s for s in prefill if _SAMPLES[s.seq_id]]
        self.live = {s.seq_id for s in live}
        self.live_reqs = [s._core_req for s in live]
        # The plan names each row's request.
        assert plan.view("seq").tolist() == [s.seq_id for s in decode + prefill]
        ids = tuple(s.seq_id for s in decode)
        return _Completion(ids, ids + tuple(s.seq_id for s in prefill), rows)

    def finalize_mtp_async(self, completion, seqs, seq_ids, *, materialize_state=True,
                           materialize_seqs=None):
        # The plan's ids name the records the step ran.
        assert tuple(s.seq_id for s in seqs) == tuple(seq_ids) == completion.seq_ids
        if materialize_state:
            for seq in materialize_seqs:
                if seq.seq_id in self.live and seq._core_req is not None:
                    self.relay[seq.seq_id] = self.dev_ctx[seq._core_req]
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
            inputs[0] = self.future_map.last[req]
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
                self.future_map.last[req] = tok
        return tok

    def create_dummy_seqs(self, size):
        seqs = [GenerationSequence(i, [1, 2], [], output_len=1) for i in range(size)]
        return seqs, ([1] * size, [[2]] * size)

    def run_batch_async(self, dp_padded_size=None):
        seqs = self.input_data.seqs
        rows = self.future_map.rows
        assert rows is not None and len(rows) == len(seqs)
        self.future_map.rows = None
        self.forwards.append(dp_padded_size)
        buf = self._buf
        if rows == [-1]:
            # A DP filler step: the dummy page, and a sample nobody reads.
            assert [self._pages(s) for s in seqs] == [[self.dummy]]
            self._buf = (buf + 1) % len(self.next_tokens_bufs)
            self.dummies += 1
            return _Event(), 1, [], buf, None
        self._buf = (buf + 1) % len(self.next_tokens_bufs)
        # Ordinary input prep reads the host relay; speculative device state
        # must have been materialized first.
        assert self.live is None
        snapshots = self.input_data.ssm_snapshot_write_slot_per_seq_cpu
        for i, (req, seq) in enumerate(zip(rows, seqs)):
            self.next_tokens_bufs[buf][i] = self._run_row(seq, req, i, snapshots)
        return _Event(), len(seqs), [], buf, None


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
        self.payloads = deque()
        self.acts = deque()
        self.feedback = deque()
        self.leader = self.follower = None

    def is_stage(self, stage):
        return lambda: self.stage == stage

    def send(self, payload):
        # Through the wire format, as across processes.
        self.payloads.append(wire.decode_stage_payload(wire.encode_raw(payload)))

    def recv(self):
        return self.payloads.popleft() if self.payloads else None

    def pump(self):
        """Run the last stage over every step stage 0 sent activations for."""
        outer, self.stage = self.stage, 1
        try:
            while self.acts:
                self.follower.run_other()
        finally:
            self.stage = outer
        lead = self.leader.model_runner
        while self.feedback:
            rows, tokens = self.feedback.popleft()
            for req, tok in zip(rows, tokens):
                lead.future_map.last[req] = tok
            buf = lead.pending_bufs.popleft()
            lead.next_tokens_bufs[buf][: len(tokens)] = torch.tensor(tokens)

    def drain_frees(self):
        outer, self.stage = self.stage, 1
        try:
            while self.payloads:
                self.follower.run_other()
        finally:
            self.stage = outer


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

    def run_batch_async(self):
        seqs = self.input_data.seqs
        rows, self.future_map.rows = self.future_map.rows, None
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
        return _PipeEvent(self.pipe), len(seqs), [], buf, None


class _LastStage(_Runner):
    def __init__(self, pipe, *args, **kw):
        super().__init__(*args, **kw)
        self.pipe = pipe
        self.overlap_depth = 4
        self.steps = 0

    def run_batch_async(self):
        seqs = self.input_data.seqs
        rows, self.future_map.rows = self.future_map.rows, None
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
        return _Event(), len(seqs), [], 0, None


def _pipeline(monkeypatch, pages, hybrid):
    from gllm.workers import worker as worker_mod

    pipe = _Pipe()
    first, last = pipe.is_stage(0), pipe.is_stage(1)
    for mod in (core_worker, worker_mod):
        monkeypatch.setattr(mod, "is_first_pp_rank", first)
    monkeypatch.setattr(core_worker, "is_last_pp_rank", last)
    monkeypatch.setattr(core_worker, "is_output_rank", last)
    monkeypatch.setattr(core_worker, "get_pp_size", lambda: 2)
    stages = []
    for stage, cls in ((1, _LastStage), (0, _FirstStage)):
        pipe.stage = stage
        w = CoreWorker.__new__(CoreWorker)
        w.model_runner = cls(pipe, pages, hybrid)
        w.schedule_method = "chunked_prefill"
        w.disagg_config = None
        w.rank = 0 if stage == 0 else 1
        w.sent = []
        w.comm = SimpleNamespace(send_output=w.sent.append,
                             send_output_bytes=lambda d, s=w.sent: s.append(decode_output(d)), send_schedule_payload=pipe.send,
                                 recv_schedule_payload=pipe.recv,
                                 wait_for_schedule_payload=lambda timeout_ms: None)
        w._init_role_state()
        w.model_runner.future_map = _LastTokens()
        stages.append(w)
    pipe.stage = 0
    pipe.follower, pipe.leader = stages
    return pipe


def _worker(pages, hybrid=False, spec_k=0):
    w = CoreWorker.__new__(CoreWorker)
    w.model_runner = _Runner(pages, hybrid, spec_k)
    w.schedule_method = "chunked_prefill"
    w.disagg_config = None
    w.rank = 0
    w.sent = []
    w.comm = SimpleNamespace(send_output=w.sent.append,
                             send_output_bytes=lambda d, s=w.sent: s.append(decode_output(d)),
                             wait_for_input=lambda timeout_ms: False)
    w._init_role_state()
    w.model_runner.future_map = _LastTokens()
    return w


def _wire(seqs):
    """The requests as the driver receives them from the front end."""
    return decode_input(encode_input(IPCPackage(seqs))).schedule_lists


def _run(w, specs):
    arrivals = deque(sorted(specs, key=lambda s: s.arrive))
    aborts = {s.seq_id: s.abort for s in specs if s.abort is not None}
    tick = 0
    while arrivals or not w.core.idle() or w._launched:
        new = []
        while arrivals and arrivals[0].arrive <= tick:
            s = arrivals.popleft()
            new.append(GenerationSequence(s.seq_id, list(s.prompt), [EOS], s.output_len,
                                          temperature=0))
        if new:
            w.scheduler.add_new_requests(_wire(new))
        due = [sid for sid, t in aborts.items() if t == tick]
        if due:
            w.scheduler.add_abort_ids(due)
        w.core.tick(w)
        w._publish()
        tick += 1
        assert tick < 5000
    return aborts


@pytest.mark.parametrize("pages,seed", [(40, 2)])
def test_core_worker_outputs_match_oracle(monkeypatch, pages, seed):
    monkeypatch.setattr(core_worker, "InputData", _InputData)
    w = _worker(pages)
    specs = workload(seed, num_requests=24, abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    assert w.core.num_free_pages() + 1 == pages


@pytest.mark.parametrize("pages,seed", [(600, -60)])
def test_core_worker_hybrid_state(monkeypatch, pages, seed):
    monkeypatch.setattr(core_worker, "InputData", _HybridInputData)
    # State commands are enqueued on the forward stream; there is none here.
    w = _worker(pages, hybrid=True)
    specs = repeat_workload(-seed) if seed < 0 else workload(seed, num_requests=24,
                                                             abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    if seed < 0:
        assert w.model_runner.ssm.restores > 0


@pytest.mark.parametrize("pages,seed", [(60, 2)])
def test_core_worker_speculative(monkeypatch, caplog, pages, seed):
    monkeypatch.setattr(core_worker, "InputData", _InputData)
    caplog.set_level("INFO")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    w = _worker(pages, spec_k=2)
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
    assert logged and mr.tie_overflow_logs > 0
    assert w.core.take_spec_accept() == (0, 0, [])


@pytest.mark.parametrize("pages,seed,hybrid", [
    # Long prompts in a tiny cache: preemption, recovery and rejections.
    (24, 26, False),
    # Repeated prompts: snapshot restores on the later stage too.
    (600, -60, True),
], ids=["attn", "hybrid"])
def test_core_worker_pipeline(monkeypatch, pages, seed, hybrid):
    """Plans reach the last stage intact, and its sampled tokens come back
    to stage 0 by request."""
    monkeypatch.setattr(core_worker, "InputData",
                        _HybridInputData if hybrid else _InputData)
    pipe = _pipeline(monkeypatch, pages, hybrid)
    w = pipe.leader
    if seed < 0:
        specs = repeat_workload(-seed)
    elif pages < 40:
        specs = workload(seed, num_requests=16, max_prompt=140, max_output=60)
    else:
        specs = workload(seed, num_requests=24, abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    pipe.drain_frees()
    follower = pipe.follower
    assert follower.model_runner.steps > 0 and not pipe.payloads
    # Every release reached the later stage.
    assert follower.followers.active_count() == 0
    if hybrid and seed < 0:
        assert follower.model_runner.ssm.restores > 0


def _check(w, specs, aborts):
    outputs, freed, errors = {}, set(), {}
    for pkg in w.sent:
        # One entry per request and package, like the frontend expects.
        assert len(set(pkg.act_schedule_ids)) == len(pkg.act_schedule_ids)
        for sid, tok in zip(pkg.act_schedule_ids, pkg.next_tokens):
            if sid in freed:
                continue  # the frontend dropped it at retirement
            outputs.setdefault(sid, []).extend(tok if isinstance(tok, list) else [tok])
        freed.update(pkg.free_ids)
        errors.update(pkg.request_errors)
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
    assert not w._waiting and not w._by_req
    # Sleep mode discards the arena: a later identical prompt must not hit.
    assert w._ready_for_memory_cmd()
    assert w.core.drop_cached_contents() > 0
    _, hits = w.core.cache_stats
    w.scheduler.add_new_requests(_wire([GenerationSequence(999, list(specs[0].prompt), [EOS], 4,
                                                           temperature=0)]))
    while not w.core.idle() or w._launched or w.core.num_live_requests():
        w.core.tick(w)
        w._publish()
    assert w.core.cache_stats[1] == hits


def test_pipelined_step_takes_prompt_logprobs_from_the_sidecar():
    """A pipelined first stage reports the prompt logprobs the last stage
    shipped with the step, keyed by request slot, on the row that finished
    the prompt; the plan's rows say which ask for logprobs."""
    worker = CoreWorker.__new__(CoreWorker)
    worker._pipelined = True
    data = [None, (5, -0.5, [], [])]
    sidecar = wire.encode_raw(wire.StageLogprobs([(-0.1, [3, 4], [-0.1, -2.0]), None], {3: data}))
    worker.comm = SimpleNamespace(recv_logprobs=lambda: wire.decode_stage_logprobs(sidecar))
    entry = SimpleNamespace(seqs=[None, None], samples=[1, 0], reqs=[3, 5],
                            logprobs=[1, -1], prompt_logprobs=[0, -1])
    rows, shipped = worker._collect_sidecar(entry)
    assert rows == [(-0.1, [3], [-0.1]), None]
    assert worker._prompt_logprobs(entry, shipped) == [(0, data)]
