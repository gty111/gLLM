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
from collections import deque
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("gllm._engine_core")

from engine_core_sim import (  # noqa: E402
    EOS, PAGE_SIZE, S0, draft, fold, fold_all, model, oracle, repeat_workload, workload,
)

from gllm.runtime.sequence import GenerationSequence  # noqa: E402
from gllm.workers import core_worker  # noqa: E402
from gllm.workers.core_worker import CoreWorker  # noqa: E402


class _InputData:
    use_ssm_cache = False

    def __init__(self, **_):
        self.seqs = None

    def cal_input(self, seqs, *, num_decodes):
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

    def copy_to_input_buffer(self, segment):
        reserve = getattr(segment, "reserve_ssm_snapshot", None)
        for i, page, end in self.candidates if reserve is not None else ():
            slot = reserve(page, end)
            if slot is not None:
                self.ssm_snapshot_write_slot_per_seq_cpu[i] = slot


class _HybridInputData(_InputData):
    use_ssm_cache = True


class _StateSegment:
    """Recurrent state per block: a fold over every token the block has seen."""

    def __init__(self):
        self.state = {0: S0}
        self.restores = 0

    def _reset_block(self, block):
        self.state[block] = S0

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
            free_rep_slot=lambda seq: None, ssm_segment=self.ssm, dsv4_state_segment=None,
            segment=SimpleNamespace(ssm_snapshot_stride=1),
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
        self.input_data = None
        self.freed = []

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

    def _run_row(self, seq, req, i=None, snapshots=None, scatter=True):
        """Run one row; only the plain sampler scatters into ``LastTokens``."""
        assert seq.page_table[0] != self.dummy
        inputs = list(seq.to_compute_tokens)
        if inputs and inputs[0] < 0:
            assert inputs[0] == -(req + 1)
            inputs[0] = self.future_map.last[req]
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
        tok = model(context)
        self.dev_ctx[req] = end
        if end >= seq.prompt_len:
            self.relay[seq.seq_id] = end
            self.dev_last[req] = tok
            if scatter:
                self.future_map.last[req] = tok
        return tok

    def run_batch_async(self):
        seqs = self.input_data.seqs
        rows = self.future_map.rows
        assert rows is not None and len(rows) == len(seqs)
        self.future_map.rows = None
        buf = self._buf
        self._buf = (buf + 1) % len(self.next_tokens_bufs)
        # Ordinary input prep reads the host relay; speculative device state
        # must have been materialized first.
        assert self.live is None
        snapshots = self.input_data.ssm_snapshot_write_slot_per_seq_cpu
        for i, (req, seq) in enumerate(zip(rows, seqs)):
            self.next_tokens_bufs[buf][i] = self._run_row(seq, req, i, snapshots)
        return _Event(), len(seqs), [], buf, None


def _worker(pages, hybrid=False, spec_k=0):
    w = CoreWorker.__new__(CoreWorker)
    w.model_runner = _Runner(pages, hybrid, spec_k)
    w.schedule_method = "chunked_prefill"
    w.disagg_config = None
    w.rank = 0
    w.sent = []
    w.comm = SimpleNamespace(send_output=w.sent.append)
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
    monkeypatch.setattr(core_worker, "OverlapModelRunner", _Runner)
    w = _worker(pages)
    specs = workload(seed, num_requests=24, abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    assert w.core.num_free_pages() + 1 == pages


@pytest.mark.parametrize("pages,seed", [(600, 0), (600, -60), (120, 2)])
def test_core_worker_hybrid_state(monkeypatch, pages, seed):
    monkeypatch.setattr(core_worker, "InputData", _HybridInputData)
    # State commands are enqueued on the forward stream; there is none here.
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(core_worker, "OverlapModelRunner", _Runner)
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
    monkeypatch.setattr(core_worker, "OverlapModelRunner", _Runner)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    w = _worker(pages, spec_k=2)
    w.model_runner.forward_stream.wait_stream = lambda stream: None
    specs = workload(seed, num_requests=24, abort_rate=0.2)
    aborts = _run(w, specs)
    _check(w, specs, aborts)
    mr = w.model_runner
    assert mr.spec_steps > 0 and mr.chained > 0
    assert w.core.num_free_pages() + 1 == pages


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
