from types import SimpleNamespace

import torch
import pytest

import gllm.distributed.parallel_state as parallel_state
import gllm.workers.overlap as overlap_worker
from gllm.scheduling.distributed import FollowerSeq, SeqRegister
from gllm.scheduling.scheduler import OverlapScheduler
from gllm.runtime.async_runtime import FutureMap


@pytest.mark.parametrize("sending", [False, True])
def test_pp_feedback_rejects_mismatched_wire_dtype(monkeypatch, sending):
    _set_pp_rank(monkeypatch, rank=5 if sending else 3, pp_rank=2 if sending else 1)
    monkeypatch.setattr(parallel_state.dist, "broadcast", lambda *a, **k: pytest.fail("invalid collective launched"))
    fn = (parallel_state.send_pp_tokens_to_previous_stages if sending
          else parallel_state.recv_pp_tokens_from_last_stage)
    with pytest.raises(TypeError, match="int64"):
        fn(torch.tensor([3, 7], dtype=torch.int32))


def test_random_sampler_matches_greedy_and_future_map_wire_dtype(monkeypatch):
    import gllm.layers.sampler as sampling

    monkeypatch.setattr(sampling, "top_k_top_p_sampling_from_probs",
                        lambda *a, **k: torch.tensor([3, 7], dtype=torch.int32))
    tokens = sampling._fused_top_k_top_p_sample(torch.ones(2, 8), torch.ones(2), torch.ones(2))
    assert tokens.dtype == torch.int64
    assert tokens.tolist() == [3, 7]


class _Work:
    def __init__(self):
        self.waited = False

    def wait(self):
        self.waited = True


def _set_pp_rank(monkeypatch, *, rank, pp_rank, pp_size=3, tp_size=2):
    monkeypatch.setattr(parallel_state, "_RANK", rank)
    monkeypatch.setattr(parallel_state, "_PP_RANK", pp_rank)
    monkeypatch.setattr(parallel_state, "_PP_SIZE", pp_size)
    monkeypatch.setattr(parallel_state, "_TP_SIZE", tp_size)
    monkeypatch.setattr(parallel_state, "_DP_SIZE", 1)


def test_pp_token_feedback_uses_same_column_and_waits(monkeypatch):
    _set_pp_rank(monkeypatch, rank=5, pp_rank=2)
    broadcasts = []

    def fake_broadcast(tensor, src, group, async_op):
        work = _Work()
        broadcasts.append((tensor, src, group, async_op, work))
        return work

    monkeypatch.setattr(parallel_state.dist, "broadcast", fake_broadcast)
    monkeypatch.setattr(parallel_state, "_PP_GROUP", "pp-column")
    tokens = torch.tensor([3, 7])
    parallel_state.send_pp_tokens_to_previous_stages(tokens)

    assert len(broadcasts) == 1
    tensor, src, group, async_op, work = broadcasts[0]
    assert tensor is tokens
    assert src == 5
    assert group == "pp-column"
    assert async_op
    assert work.waited


def test_pp_token_feedback_recv_comes_from_last_stage(monkeypatch):
    _set_pp_rank(monkeypatch, rank=3, pp_rank=1)
    received = []

    def fake_broadcast(tensor, src, group, async_op):
        work = _Work()
        received.append((tensor, src, group, async_op, work))
        return work

    monkeypatch.setattr(parallel_state.dist, "broadcast", fake_broadcast)
    monkeypatch.setattr(parallel_state, "_PP_GROUP", "pp-column")
    target = torch.empty(2, dtype=torch.long)
    parallel_state.recv_pp_tokens_from_last_stage(target)

    assert received[0][0] is target
    assert received[0][1] == 5
    assert received[0][2] == "pp-column"
    assert received[0][3]
    assert received[0][4].waited


def test_pp_follower_has_local_repetition_penalty_state():
    seq = FollowerSeq(
        SeqRegister(
            seq_id=1,
            prompt_token_ids=[1, 2],
            prompt_len=2,
            finish_tokens=[0],
            ignore_eos=False,
            output_len=8,
            temperature=1.0,
            top_p=1.0,
            top_k=1,
            repetition_penalty=1.1,
        )
    )
    assert seq.rep_slot is None
    assert seq.rep_filled == 0


def test_overlap_mtp_is_not_selected_across_pp(monkeypatch):
    monkeypatch.setattr(overlap_worker, "get_pp_size", lambda: 2)
    worker = overlap_worker.OverlapWorker.__new__(overlap_worker.OverlapWorker)
    worker._dp = False
    worker.model_runner = SimpleNamespace(mtp_enabled=True)
    input_data = SimpleNamespace(seqs=[SimpleNamespace(computed_prompt=True)])
    assert worker._mtp_decode_prefix(input_data) == []


class _DeferredSeq:
    def __init__(self, seq_id):
        self.seq_id = seq_id
        self.computed_token_num = 4
        self.to_compute_token_num = 1
        self.prompt_len = 4
        self.raw_prompt_len = 4
        self.output_len = 64
        self.token_ids = [1, 2, 3, 4, 5]
        self._overlap_freed = False
        self._launches = 0
        self._pending_boundary = None

    @property
    def computed_prompt(self):
        return self.computed_token_num >= self.prompt_len

    def append(self, token):
        self.token_ids.append(token)

    def __len__(self):
        return len(self.token_ids)


def test_pp_overlap_rotates_completed_microbatch_to_decode_tail():
    first = _DeferredSeq(1)
    waiting = _DeferredSeq(2)
    scheduler = OverlapScheduler.__new__(OverlapScheduler)
    scheduler.pp_size = 2
    scheduler.batch_running = overlap_worker.deque([[first]])
    scheduler.seqs_to_decode = overlap_worker.deque([waiting])

    deferred = scheduler.process_output_deferred([7])

    assert deferred == [(0, first, 5, 1)]
    assert [seq.seq_id for seq in scheduler.seqs_to_decode] == [2, 1]
    assert first.token_ids[-1] == -7


def test_future_map_fast_path_detects_only_negative_placeholders():
    assert not FutureMap.has_futures(torch.tensor([0, 1, 7], dtype=torch.long))
    assert FutureMap.has_futures(torch.tensor([0, -3, 7], dtype=torch.long))


def test_retire_helper_returns_batches_in_launch_order(monkeypatch):
    """The driver pops ``_ready_q`` assuming FIFO; assert the helper keeps it.

    Also guards the wiring itself: ``init`` starts ``_retire_loop`` in a
    thread, so a missing or renamed method only surfaces at serving time --
    a cleanup pass once deleted both this method and ``_settle`` with every
    unit test still green.
    """
    import queue as _queue
    import threading

    from gllm.workers import overlap as overlap_worker

    worker = overlap_worker.OverlapWorker.__new__(overlap_worker.OverlapWorker)
    worker._wait_q = _queue.Queue()
    worker._ready_q = _queue.Queue()
    # ``tokens`` already set makes ``_settle`` a no-op, so no GPU is needed.
    # The helper still arms its CUDA context on the first batch, which this
    # CPU-only test stubs out.
    import torch

    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    worker.model_runner = SimpleNamespace(
        forward_stream=SimpleNamespace(device="cpu")
    )
    sent = [
        overlap_worker._PendingBatch(
            copy_done=None,
            batch_size=1,
            buf_idx=i,
            future_slot_ids=[i],
            deferred=None,
            input_data=None,
            is_dummy=True,
            lp_k=None,
            tokens=[i],
        )
        for i in range(5)
    ]
    t = threading.Thread(target=worker._retire_loop, daemon=True)
    t.start()
    for b in sent:
        worker._wait_q.put(b)
    got = [worker._ready_q.get(timeout=10) for _ in sent]
    worker._wait_q.put(None)
    t.join(timeout=5)
    assert [b.buf_idx for b in got] == [b.buf_idx for b in sent]

@pytest.mark.parametrize("keep_peer", [False, True])
def test_cancel_refresh_preserves_unsent_pp_deltas(monkeypatch, keep_peer):
    from collections import deque
    from gllm.runtime.sequence import GenerationSequence
    from gllm.scheduling.distributed import DriverPayloadBuilder, FollowerSeqStore

    monkeypatch.setattr(overlap_worker, "get_pp_size", lambda: 2)
    victim = GenerationSequence(1, [1] * 32, [99], output_len=8)
    peer = GenerationSequence(2, [2] * 31 + [-7], [99], output_len=8)
    for seq in (victim, peer):
        seq.raw_prompt_len = seq.prompt_len = seq.computed_token_num = 31
        seq.to_compute_token_num = 1
        seq.page_table = [seq.seq_id * 2, seq.seq_id * 2 + 1]
    seqs = [victim, peer] if keep_peer else [victim]
    scheduler = OverlapScheduler.__new__(OverlapScheduler)
    scheduler.batch_running = deque([seqs])
    scheduler._pending_follower_frees = [victim.seq_id]
    worker = overlap_worker.OverlapWorker.__new__(overlap_worker.OverlapWorker)
    worker.scheduler = scheduler
    worker.payload_builder = DriverPayloadBuilder()
    worker._prefetched_input = SimpleNamespace(seqs=seqs)
    worker._prefetched_payload = worker.payload_builder.build(seqs, frees=[77])
    original_updates = worker._prefetched_payload.updates
    sent = []
    worker.comm = SimpleNamespace(send_schedule_payload=sent.append)
    worker._make_scheduled_input = lambda rows: SimpleNamespace(seqs=rows)
    victim._overlap_freed = True
    peer.token_ids[-1] = 40

    worker._refresh_prefetched_input()

    payload = worker._prefetched_payload if keep_peer else sent[0]
    store = FollowerSeqStore()
    mirrors = store.apply_payload(payload)
    assert payload.frees == [77, victim.seq_id]
    assert store.get(victim.seq_id) is None
    assert victim.seq_id not in worker.payload_builder._known
    assert not scheduler._pending_follower_frees
    if keep_peer:
        assert [seq.seq_id for seq in mirrors] == [peer.seq_id]
        assert mirrors[0].page_table == peer.page_table
        assert mirrors[0].to_compute_tokens == [40]
        assert payload.updates[0].new_page_ids == original_updates[1].new_page_ids
        assert [reg.seq_id for reg in payload.registers] == [peer.seq_id]
        assert list(scheduler.batch_running) == [[peer]]
        assert not sent
    else:
        assert not mirrors and not payload.updates and not payload.registers
        assert not scheduler.batch_running
        assert worker._prefetched_input is None
        assert worker._prefetched_payload is None
