from gllm.distributed.wire import decode_output
"""``CoreWorker`` as the engine core's runner, on a CPU stand-in for the model.

The fake runner executes each launched step at once: it writes the row's
inputs into its KV pages through the page table the worker rebuilt from plan
deltas, resolves a ``-(req + 1)`` input from the last token it sampled for
that request slot, and samples the replay model from the context it reads
back. A wrong page delta, a stale slot mapping or a lost device input changes
the text, so every request must produce ``oracle``'s output.

With speculation the fake verifies like the simulator's GPU: from the
device's own context length and last token when it chains on its
predecessor, else from the host relay, which needs the record's placeholders
to be exactly where the runner expects them.
"""
import contextlib
import pickle
import threading
from collections import deque
from types import SimpleNamespace

import pytest
import numpy as np
import torch

pytest.importorskip("gllm._engine_core")

from engine_core_sim import (  # noqa: E402
    EOS, PAGE_SIZE, S0, draft, fold, fold_all, model, oracle, repeat_workload, workload,
)

from gllm.runtime.sequence import GenerationSequence  # noqa: E402
from gllm.runtime import core_plan  # noqa: E402
from gllm.workers import core_worker  # noqa: E402
from gllm.workers.core_worker import CoreWorker  # noqa: E402



def encode_plan(*, step=0, num_decode=0, decode_width=1, chain=False, req=(), row=(),
                ctx=None, qlen=None, device_input=None, samples=None, tokens=(),
                admitted=(), page_reset=(), page_req=(), page_offset=(), page_count=(),
                pages=(), state_req=(), state_blocks=(), state_ops=(), snapshot=(),
                released=(), **_) -> bytes:
    """An unstaged plan with the given fields (host section only)."""
    n = len(req)
    ctx = [0] * n if ctx is None else ctx
    qlen = [1] * n if qlen is None else qlen
    device_input = [False] * n if device_input is None else device_input
    samples = [False] * n if samples is None else samples
    header = [core_plan.VERSION, step, num_decode, decode_width, int(chain), n, len(tokens), 0, 0, 0,
              len(admitted), len(page_reset), len(page_req), len(pages), len(state_req),
              len(state_blocks), len(state_ops), len(snapshot), len(released), len(row)]
    words = header + [r + 1 for r in req]
    for field in (req, row, ctx, qlen, [int(x) for x in device_input],
                  [int(x) for x in samples], tokens):
        words += list(field)
    for pair in admitted:
        words += list(pair)
    for field in (page_reset, page_req, page_offset, page_count, pages, state_req,
                  state_blocks):
        words += list(field)
    for pair in state_ops:
        words += list(pair)
    words += list(snapshot) + list(released)
    return np.asarray(words, dtype=np.int64).tobytes()

class _InputData:
    use_ssm_cache = False

    def __init__(self, memory_manager=None, **_):
        self.seqs = None
        self.segment = getattr(memory_manager, "segment", None)

    def cal_input_staged(self, seqs, plan, step, *, num_decodes, num_mtp_verify_rows=0):
        # The rows run as the step's packed input says, not as the records
        # (left alone between steps when the runner reads them on demand).
        assert plan.staged and plan.num_rows == len(seqs)
        meta, ids = plan.meta, plan.ids.tolist()
        for seq, (ctx, qlen, start) in zip(seqs, meta[:, :3].tolist()):
            seq.computed_token_num, seq.to_compute_token_num = ctx, qlen
            seq.to_compute_tokens = ids[start:start + qlen]
        self._stage(seqs, num_decodes)

    def stage_sequences(self, seqs, *, num_decodes=None, stream=None):
        self._stage(seqs, num_decodes)

    def _stage(self, seqs, num_decodes):
        if num_decodes is None:
            # A later pipeline stage: the records' progress says which rows decode.
            num_decodes = sum(1 for s in seqs if s.computed_prompt)
        assert all(s.computed_prompt for s in seqs[:num_decodes])
        assert not any(s.computed_prompt for s in seqs[num_decodes:])
        self.seqs = list(seqs)
        self.ssm_snapshot_write_slot_per_seq_cpu = torch.full((len(seqs),), -1, dtype=torch.int32)
        # Prefill rows ending on a page boundary may snapshot their state.
        self.candidates = []
        for i, seq in enumerate(seqs[num_decodes:], num_decodes):
            end = seq.computed_token_num + seq.to_compute_token_num
            if end % PAGE_SIZE == 0:
                self.candidates.append((i, seq.page_table[end // PAGE_SIZE - 1], end))
        if core_worker.get_pp_size() > 1:
            # With pipeline stages the real builder reserves right here.
            self._reserve(self.segment)

    def copy_to_input_buffer(self, segment):
        self._reserve(segment)

    def _reserve(self, segment):
        reserve = getattr(segment, "reserve_ssm_snapshot", None)
        for i, page, end in self.candidates if reserve is not None else ():
            slot = reserve(page, end)
            if slot is not None:
                self.ssm_snapshot_write_slot_per_seq_cpu[i] = slot
        self.candidates = []


class _Tables:
    """The engine core's side of the device page table, without a device:
    the fake runner reads each record's host page table instead."""

    capacity = 256

    def bind_core(self):
        pass

    def apply_device_writes(self, writes):
        assert writes.shape[0] == 3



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

    def write(self, reqs, tokens, stream):
        for req, tok in zip(reqs, tokens):
            self.last[req] = tok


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
            free_rep_slot=lambda seq: None, ssm_segment=self.ssm, dsv4_state_segment=None,
            segment=SimpleNamespace(), ssm_snapshot_stride=1,
        )
        self.mtp_enabled = spec_k > 0
        self.speculative_num_draft_tokens = spec_k
        self._mtp_max_batch = 0
        # Device state per request slot: tokens in the KV cache, and the
        # uncached last token a verify leaves for its successor (the sampler's
        # ``LastTokens`` sees only plain steps).
        self.dev_ctx = {}
        self.dev_last = {}
        # Host draft seeds: the position of the token each one predicts.
        self.relay = {}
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
        # The worker takes the device page table from here at start.
        self.input_data = SimpleNamespace(page_tables=_Tables())
        self.freed = []
        # Graph bucket per forward (DP attention), and filler steps run.
        self.forwards = []
        self.dummies = 0

    def _mm_precompute_hash(self, seq):
        pass

    def free_follower_state(self, seq_id):
        self.freed.append(seq_id)

    def prepare_input_cpu(self, input_data):
        self.input_data = input_data

    def prepare_input_gpu(self):
        self.input_data.copy_to_input_buffer(self.memory_manager.segment)

    # ---- speculation --------------------------------------------------

    def mtp_begin_iter(self, n, *, seqs=None):
        if not n:
            return False
        # Now and then a plain step, as past the batch-size crossover.
        self.begin_calls += 1
        if self.begin_calls % 7 == 0:
            return False
        live = self.live or ()
        return all(s.seq_id in live or self.relay.get(s.seq_id) == len(s.token_ids) - 1
                   for s in seqs)

    @staticmethod
    def mtp_sampling_compatible(seqs):
        return True

    def mtp_async_can_chain(self, seqs):
        # Now and then a bucket miss: the predecessor drains first.
        self.spec_steps += 1
        return (self.live is not None and self.spec_steps % 5 != 0
                and {s.seq_id for s in seqs} <= self.live)

    def mtp_async_remap(self, seqs):
        assert self.live is not None and {s.seq_id for s in seqs} <= self.live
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
        rows = []
        for seq in decode:
            req = seq._core_req
            if self.live is not None and seq.seq_id in self.live:
                x1 = self.dev_last[req]
            else:
                # Host relay: the record's last token is the uncached one.
                assert self.relay.get(seq.seq_id) == len(seq.token_ids) - 1, seq.seq_id
                x1 = seq.token_ids[-1]
                assert x1 == self.dev_last[req], (seq.seq_id, x1)
            ctx = self.dev_ctx[req]
            # The record's context bounds the device's from above.
            assert ctx <= seq.computed_token_num == len(seq.token_ids) - 1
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
        for seq in prefill:
            rows.append([self._run_row(seq, seq._core_req, scatter=False)])
        self.live = {s.seq_id for s in decode} | {
            s.seq_id for s in prefill
            if s.computed_token_num + s.to_compute_token_num >= s.prompt_len
        }
        ids = tuple(s.seq_id for s in decode)
        return _Completion(ids, ids + tuple(s.seq_id for s in prefill), rows)

    def finalize_mtp_async(self, completion, seqs, *, materialize_state=True,
                           materialize_seqs=None):
        assert tuple(s.seq_id for s in seqs) == completion.seq_ids
        if materialize_state:
            for seq in materialize_seqs:
                if seq.seq_id in self.live and not getattr(seq, "_overlap_freed", False):
                    self.relay[seq.seq_id] = self.dev_ctx[seq._core_req]
            self.live = None
        return completion.rows

    # ---- one row --------------------------------------------------------

    def _write(self, seq, pos, tok):
        assert pos < len(seq.page_table) * PAGE_SIZE, f"request {seq.seq_id}: no page at {pos}"
        self.kv[(seq.page_table[pos // PAGE_SIZE], pos % PAGE_SIZE)] = tok

    def _read(self, seq, end):
        return [self.kv[(seq.page_table[p // PAGE_SIZE], p % PAGE_SIZE)] for p in range(end)]

    def _resolve(self, seq, req):
        inputs = list(seq.to_compute_tokens)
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
        assert seq.page_table[0] != self.dummy
        if inputs is None:
            inputs = self._resolve(seq, req)
        assert len(inputs) == seq.to_compute_token_num
        ctx = seq.computed_token_num
        for j, tok in enumerate(inputs):
            self._write(seq, ctx + j, tok)
        end = ctx + len(inputs)
        context = self._read(seq, end)
        if self.ssm is not None:
            slot = seq.recurrent_state_slot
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
        if end >= seq.prompt_len:
            self.relay[seq.seq_id] = end
            self.dev_last[req] = tok
            if scatter:
                self.future_map.last[req] = tok
        return tok

    def create_dummy_seqs(self, size):
        seqs = [GenerationSequence(i, [1, 2], [], output_len=1) for i in range(size)]
        for seq in seqs:
            seq.page_table = [self.dummy]
            seq.prompt_len = seq.computed_token_num = seq.to_compute_token_num = 1
        return seqs

    def run_batch_async(self, dp_padded_size=None):
        seqs = self.input_data.seqs
        rows = self.future_map.rows
        assert rows is not None and len(rows) == len(seqs)
        self.future_map.rows = None
        self.forwards.append(dp_padded_size)
        buf = self._buf
        if rows == [-1]:
            # A DP filler step: the dummy page, and a sample nobody reads.
            assert [s.page_table for s in seqs] == [[self.dummy]]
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
        self.payloads.append(pickle.loads(pickle.dumps(payload)))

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
            w.scheduler.add_new_requests(new)
        due = [sid for sid, t in aborts.items() if t == tick]
        if due:
            w.scheduler.add_abort_ids(due)
        w.core.tick(w)
        w._publish()
        tick += 1
        assert tick < 5000
    return aborts


@pytest.mark.parametrize("pages,seed", [(400, 0), (400, 1), (40, 2), (40, 3)])
def test_core_worker_outputs_match_oracle(monkeypatch, pages, seed):
    monkeypatch.setattr(core_worker, "InputData", _InputData)
    w = _worker(pages)
    specs = workload(seed, num_requests=24, abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    assert w.core.num_free_pages() + 1 == pages


@pytest.mark.parametrize("pages,seed", [(600, 0), (600, -60), (120, 2)])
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


@pytest.mark.parametrize("pages,seed", [(400, 0), (400, 1), (60, 2), (60, 3)])
def test_core_worker_speculative(monkeypatch, pages, seed):
    monkeypatch.setattr(core_worker, "InputData", _InputData)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    w = _worker(pages, spec_k=2)
    w.model_runner.forward_stream.wait_stream = lambda stream: None
    specs = workload(seed, num_requests=24, abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    mr = w.model_runner
    assert mr.spec_steps > 0 and mr.chained > 0
    assert w.core.num_free_pages() + 1 == pages


@pytest.mark.parametrize("hybrid", [False, True], ids=["attn", "hybrid"])
@pytest.mark.parametrize("pages,seed", [
    (400, 0), (400, 1), (60, 2), (600, -60),
    # Long prompts in a tiny cache: preemption, recovery and rejections.
    (12, 20), (24, 26), (30, 27),
])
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
    assert follower.follower_store.active_count() == 0
    if hybrid and seed < 0:
        assert follower.model_runner.ssm.restores > 0


def test_pipeline_page_reset_rebuilds_follower_table(monkeypatch):
    """A preempted request may come back with at least as many pages as it
    had (a prefix hit); the later stage must still start a new table."""
    monkeypatch.setattr(core_worker, "InputData", _InputData)
    pipe = _pipeline(monkeypatch, 64, False)
    w, follower = pipe.leader, pipe.follower
    w.admit([GenerationSequence(7, list(range(3, 40)), [EOS], 4, temperature=0)])

    def plan(**kw):
        from gllm.runtime.core_plan import Plan

        base = dict(page_req=[0], page_offset=[0], req=[0])
        base.update(kw)
        return Plan(encode_plan(**base))

    seq = w._waiting[7]
    for p in (plan(admitted=[(0, 7)], page_count=[2], pages=[5, 6]),
              plan(page_reset=[0], page_count=[3], pages=[9, 10, 11])):
        w._apply(p)
        seq.computed_token_num, seq.to_compute_token_num = 0, 16
        seq.to_compute_tokens = seq.token_ids[:16]
        w._send_plan(p, [seq])
        pipe.stage = 1
        follower._recv_plan()
        pipe.stage = 0
        mirror = follower.follower_store.get(7)
        assert mirror.page_table == seq.page_table


def test_core_worker_encoder_disagg(monkeypatch):
    """A request admitted before its embeddings landed prefills only up to
    the first missing one; embedding pages come out of the core's arena."""
    monkeypatch.setattr(core_worker, "InputData", _InputData)
    w = _worker(64)
    mr = w.model_runner
    limits = {}
    mr.disagg_register = lambda seq_id, state: limits.__setitem__(seq_id, state)
    mr.disagg_mark_ready = lambda seq_id, idx, hi, final: limits.__setitem__(
        seq_id, None if final else hi)
    mr.disagg_prefill_limit = lambda seq: limits.get(seq.seq_id)

    def events(**kw):
        base = dict(frees=[], allocs=[], admits=[], emb_ready=[], aborts=[])
        base.update(kw)
        return SimpleNamespace(**base)

    group = w.core.register_pages(1)
    owner = core_worker._CorePages(w.core, group)
    free = w.core.num_free_pages()
    pages = owner.allocate("mm_embed", 5)
    assert len(pages) == 5 and w.core.num_free_pages() == free - 5
    assert owner.allocate("mm_embed", free) is None
    prompt = list(range(3, 60))
    seq = GenerationSequence(5, list(prompt), [EOS], 6, temperature=0)
    w._apply_disagg_events(events(admits=[(seq, 20)]))
    for _ in range(20):
        w.core.tick(w)
        w._publish()
    assert w.core.request_state(5)[2] == 20 and not w.sent
    w._apply_disagg_events(events(emb_ready=[(5, 0, 0, 33, False)]))
    for _ in range(20):
        w.core.tick(w)
        w._publish()
    assert w.core.request_state(5)[2] == 33 and not w.sent
    w._apply_disagg_events(events(emb_ready=[(5, 0, 0, 57, True)]))
    while not w.core.idle() or w._launched:
        w.core.tick(w)
        w._publish()
    # The same request without a bound.
    ref = _worker(64)
    ref.scheduler.add_new_requests([GenerationSequence(5, list(prompt), [EOS], 6,
                                                      temperature=0)])
    while not ref.core.idle() or ref._launched:
        ref.core.tick(ref)
        ref._publish()

    def out(worker):
        return [t for pkg in worker.sent for t in pkg.next_tokens]

    assert out(w) == out(ref) == oracle(prompt, 6)
    owner.free("mm_embed", pages)
    assert w.core.num_free_pages() == free


class _DpWorld:
    """DP replicas as threads; ``dp_all_gather_meta`` gathers across them."""

    def __init__(self, n):
        self.barrier = threading.Barrier(n, timeout=60)
        self.slots = [None] * n
        self.local = threading.local()

    def gather(self, value):
        self.slots[self.local.rank] = value
        self.barrier.wait()
        out = list(self.slots)
        self.barrier.wait()
        return out

    def all_gather_meta(self, ntok, is_decode, idle=False):
        out = self.gather((ntok, is_decode, idle))
        return [n for n, _, _ in out], [d for _, d, _ in out], all(i for _, _, i in out)


@pytest.mark.parametrize("pages,seeds", [((400, 400), (0, 1)), ((40, 400), (2, 3)),
                                         ((400, 60), (4, 5))])
def test_core_worker_dp_attention(monkeypatch, pages, seeds):
    """Each replica joins one barrier per tick. One without a step runs a
    filler on the dummy page while another has work, and every replica
    replays the same graph bucket."""
    from gllm.workers import worker as worker_mod

    monkeypatch.setattr(core_worker, "InputData", _InputData)
    monkeypatch.setattr(worker_mod, "InputData", _InputData)
    monkeypatch.setattr(core_worker, "is_dp_attn", lambda: True)
    world = _DpWorld(2)
    monkeypatch.setattr(worker_mod, "dp_all_gather_meta", world.all_gather_meta)
    replicas = [None, None]
    errors = []

    def run(rank):
        world.local.rank = rank
        # The core stays on the thread that made it.
        w = replicas[rank] = _worker(pages[rank])
        w.dp_size = 2
        w.model_runner.dp_select_bucket = lambda n: n if n <= 4 else None
        w.recv_ipc_package = lambda: None
        # Replica 1 gets work late and less of it, so each idles in turn.
        specs = workload(seeds[rank], num_requests=12 if rank else 24, abort_rate=0.2)
        arrivals = deque(sorted(specs, key=lambda s: s.arrive + 40 * rank))
        aborts = {s.seq_id: s.abort for s in specs if s.abort is not None}
        tick = 0
        try:
            while True:
                new = []
                while arrivals and arrivals[0].arrive + 40 * rank <= tick:
                    s = arrivals.popleft()
                    new.append(GenerationSequence(s.seq_id, list(s.prompt), [EOS],
                                                  s.output_len, temperature=0))
                if new:
                    w.scheduler.add_new_requests(new)
                due = [sid for sid, t in aborts.items() if t + 40 * rank == tick]
                if due:
                    w.scheduler.add_abort_ids(due)
                w.run_pp0()
                tick += 1
                done = not arrivals and w.core.idle() and not w._launched
                if all(world.gather(done)):
                    break
                assert tick < 5000
            # The sleep-mode probe in ``_check`` runs alone.
            w._dp = False
            w.model_runner.lockstep = list(w.model_runner.forwards)
            _check(w, specs, aborts)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            world.barrier.abort()
        finally:
            replicas[rank] = w.model_runner
            # The core is dropped on the thread that made it.
            del w.core

    threads = [threading.Thread(target=run, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    a, b = replicas
    # Lockstep: the same forwards, at the same graph bucket.
    assert a.lockstep == b.lockstep
    # Replica 1's requests come late: it idles while replica 0 works.
    assert b.dummies > 0
    assert any(p is not None for p in a.lockstep) and None in a.lockstep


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
    w.scheduler.add_new_requests([GenerationSequence(999, list(specs[0].prompt), [EOS], 4,
                                                     temperature=0)])
    while not w.core.idle() or w._launched or w.core.num_live_requests():
        w.core.tick(w)
        w._publish()
    assert w.core.cache_stats[1] == hits
