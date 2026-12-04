from collections import deque
from types import SimpleNamespace

import pytest
import torch

from gllm.runtime.forward_metadata import ForwardMetadataPlan
from gllm.workers.overlap import OverlapWorker
from gllm.scheduling.scheduler import OverlapScheduler
from gllm.runtime.sequence import GenerationSequence
from gllm.speculative.mtp import MtpMixin
from gllm.speculative.output import append_output_row, output_prefix_length


class _Runner:
    def __init__(self):
        self.freed = []
        self.hash_positions = []

    def register_decode_page_hash(self, seq, position):
        self.hash_positions.append((seq.seq_id, position))

    def free(self, seq):
        self.freed.append(seq.seq_id)


def _scheduler():
    scheduler = OverlapScheduler.__new__(OverlapScheduler)
    scheduler.batch_running = deque()
    scheduler.seqs_to_decode = deque()
    scheduler._pending_follower_frees = []
    scheduler.model_runner = _Runner()
    return scheduler


def _decode_seq(seq_id=1, output_len=32):
    seq = GenerationSequence(
        seq_id,
        [10, 11, 12],
        [99],
        output_len=output_len,
        temperature=0,
        top_k=1,
    )
    seq.raw_prompt_len = seq.prompt_len = 2
    seq.computed_token_num = 2
    seq.to_compute_token_num = 1
    return seq


@pytest.mark.parametrize("tokens,remaining,finish_tokens,ignore_eos,expected", [
    ([20, 99, 98, 21], 4, [99, 98], False, 2),
    ([20, 99, 98, 21], 3, [99, 98], True, 3),
    ([20, 21, 99], 2, [99], False, 2),
    ([99, 20], 2, [99], False, 1),
    ([20, 99], 1, [99], False, 1),
    ([20, 21], 8, [], False, 2),
    ([], 5, [99], False, 0),
    ([99], 0, [99], False, 0),
    ([20, 99], -1, [99], False, 0),
], ids=[
    "first-of-multiple-eos", "ignore-eos", "eos-after-budget", "first-token-eos",
    "one-token-budget", "short-row", "empty-row", "zero-budget", "negative-budget",
])
def test_output_prefix_length_limits_visible_tokens(
    tokens, remaining, finish_tokens, ignore_eos, expected
):
    before = list(tokens), list(finish_tokens)
    assert output_prefix_length(
        tokens, remaining_tokens=remaining,
        finish_tokens=finish_tokens, ignore_eos=ignore_eos,
    ) == expected
    assert (tokens, finish_tokens) == before


@pytest.mark.parametrize("payload,output_len,ignore_eos,expected", [
    (20, 2, False, [20]),
    (99, 32, False, [99]),
    ([20, 99, 21], 32, False, [20, 99]),
    ([20, 21, 22], 2, False, [20]),
    ([20, 99, 21], 4, True, [20, 99, 21]),
    ([20, 21], 32, False, [20, 21]),
    ([20, 21], 1, False, [20]),
], ids=[
    "ordinary", "scalar-eos", "mtp-eos", "mtp-budget", "ignore-eos",
    "full-prefix", "already-completed-budget",
])
def test_sync_output_keeps_prefix_and_cache_progress(
    payload, output_len, ignore_eos, expected
):
    scheduler = _scheduler()
    allocations = []
    scheduler.model_runner.memory_manager = SimpleNamespace(
        pre_allocate_page=lambda seqs: allocations.append([s.seq_id for s in seqs])
    )
    scheduler.next_tokens_queue = deque()
    seq = _decode_seq(output_len=output_len)
    seq.ignore_eos = ignore_eos
    scheduler.batch_running.append([seq])
    scheduler.add_next_tokens([payload])

    package = scheduler.process_output()

    assert seq.token_ids == [10, 11, 12] + expected
    assert seq.computed_token_num == 3 + max(len(expected) - 1, 0)
    assert package.act_schedule_ids == [seq.seq_id]
    assert package.next_tokens == [expected if isinstance(payload, list) else payload]
    assert package.logprobs == [None]
    assert scheduler.model_runner.hash_positions == [
        (seq.seq_id, pos) for pos in range(3, 3 + len(expected))
    ]
    assert allocations == ([[seq.seq_id]] if len(expected) > 1 else [])
    retired = [seq.seq_id] if seq.is_finish else []
    assert package.free_ids == scheduler.model_runner.freed == retired
    assert list(scheduler.seqs_to_decode) == ([] if retired else [seq])


def test_mtp_finalize_keeps_one_already_completed_token_after_budget():
    scheduler = _scheduler()
    seq = _decode_seq(output_len=1)
    scheduler.batch_running.append([seq])
    deferred = scheduler.process_mtp_output_deferred(decode_rows=1, width=4)

    package = scheduler.process_mtp_output_finalize(deferred, [[20, 99, 21]])

    assert seq.token_ids == [10, 11, 12, 20]
    assert seq.computed_token_num == 3
    assert package.next_tokens == [[20]] and package.free_ids == [seq.seq_id]
    assert scheduler.model_runner.freed == [seq.seq_id]
    assert not seq._mtp_async_pending and not scheduler.seqs_to_decode


@pytest.mark.parametrize("tokens", [20, [20, 21]])
def test_output_row_preserves_shape_and_sends_local_prompt_once(tokens):
    from gllm.distributed.comm import IPCPackage

    seq = _decode_seq()
    seq.prompt_logprobs_enabled = True
    seq.prompt_logprobs_data = [None, (11, -0.1, [], [])]
    before = list(seq.token_ids), seq.computed_token_num, seq._cache_epoch
    package = IPCPackage([])
    append_output_row(package, seq, tokens, logprobs=(-0.2, [], []))
    assert package.act_schedule_ids == [seq.seq_id]
    assert package.next_tokens == [tokens]
    assert package.logprobs == [(-0.2, [], [])]
    assert package.prompt_logprobs == {seq.seq_id: seq.prompt_logprobs_data}
    assert seq._prompt_logprobs_sent

    second = IPCPackage([])
    append_output_row(second, seq, tokens)
    assert not second.prompt_logprobs and second.logprobs == [None]
    assert before == (seq.token_ids, seq.computed_token_num, seq._cache_epoch)


@pytest.mark.parametrize("value", [None, [(11, -0.5, [], [])]])
def test_output_row_preserves_explicit_follower_prompt_entry(value):
    from gllm.distributed.comm import IPCPackage

    seq = _decode_seq()
    seq.prompt_logprobs_enabled = True
    seq.prompt_logprobs_data = [(11, -0.1, [], [])]
    package = IPCPackage([])
    append_output_row(package, seq, [20], prompt_logprobs={seq.seq_id: value})
    assert package.prompt_logprobs == {seq.seq_id: value}
    assert not seq._prompt_logprobs_sent


def test_sync_output_rows_keep_batch_logprobs_and_prompt_sources_aligned():
    scheduler = _scheduler()
    scheduler.model_runner.memory_manager = SimpleNamespace(pre_allocate_page=lambda seqs: None)
    scheduler.next_tokens_queue = deque()
    first, second = _decode_seq(1), _decode_seq(2)
    for seq in (first, second):
        seq.prompt_logprobs_enabled = True
        seq.prompt_logprobs_data = [None, (11, -0.1, [], [])]
    first.logprobs_enabled = True
    scheduler.batch_running.append([first, second])
    row = (-0.2, [20], [-0.2])
    scheduler.add_next_tokens([[20, 21], 30], [row, row], {second.seq_id: None})

    package = scheduler.process_output()

    assert package.act_schedule_ids == [1, 2]
    assert package.next_tokens == [[20, 21], 30]
    assert package.logprobs == [row, None]
    assert package.prompt_logprobs == {1: first.prompt_logprobs_data, 2: None}
    assert first._prompt_logprobs_sent and not second._prompt_logprobs_sent
    assert first.token_ids[-2:] == [20, 21] and second.token_ids[-1] == 30


def test_overlap_output_row_keeps_logprobs_and_delays_physical_free():
    scheduler = _scheduler()
    seq = _decode_seq(output_len=2)
    seq.logprobs_enabled = seq.prompt_logprobs_enabled = True
    seq.num_top_logprobs = 1
    seq.prompt_logprobs_data = [None, (11, -0.1, [], [])]
    scheduler.batch_running.append([seq])
    deferred = scheduler.process_output_deferred([7])
    protected = []
    package = scheduler.process_output_finalize(
        deferred, [20], [(-0.1, [20, 21], [-0.1, -0.2])], defer_frees=protected
    )
    assert package.next_tokens == [20]
    assert package.logprobs == [(-0.1, [20], [-0.1])]
    assert package.prompt_logprobs == {seq.seq_id: seq.prompt_logprobs_data}
    assert package.free_ids == [seq.seq_id] and protected == [seq]
    assert not scheduler.model_runner.freed
    assert seq.token_ids == [10, 11, 12, 20] and seq.computed_token_num == 3


def test_mtp_deferred_compacts_rejected_tail():
    scheduler = _scheduler()
    seq = _decode_seq()
    scheduler.batch_running.append([seq])

    deferred = scheduler.process_mtp_output_deferred(decode_rows=1, width=4)
    assert seq.token_ids == [10, 11, 12, -1, -1, -1, -1]
    assert seq.computed_token_num == 6
    assert seq._mtp_async_pending

    package = scheduler.process_mtp_output_finalize(deferred, [[20, 21]])
    assert seq.token_ids == [10, 11, 12, 20, 21]
    assert seq.computed_token_num == 4
    assert not seq._mtp_async_pending
    assert package.next_tokens == [[20, 21]]
    assert scheduler.model_runner.hash_positions == [(1, 3), (1, 4)]


def test_mtp_deferred_truncates_at_max_tokens_and_frees():
    scheduler = _scheduler()
    seq = _decode_seq(seq_id=7, output_len=2)
    scheduler.batch_running.append([seq])

    deferred = scheduler.process_mtp_output_deferred(decode_rows=1, width=4)
    package = scheduler.process_mtp_output_finalize(
        deferred, [[20, 21, 22, 23]]
    )

    assert seq.token_ids == [10, 11, 12, 20]
    assert package.next_tokens == [[20]]
    assert package.free_ids == [7]
    assert scheduler.model_runner.freed == [7]


def test_mtp_deferred_keeps_batch_row_mapping_after_stale_row_finishes():
    scheduler = _scheduler()
    finished = _decode_seq(seq_id=3, output_len=1)
    live = _decode_seq(seq_id=4)
    scheduler.batch_running.append([finished, live])

    deferred = scheduler.process_mtp_output_deferred(decode_rows=2, width=4)
    protected = []
    package = scheduler.process_mtp_output_finalize(
        deferred,
        [[30, 31], [40, 41]],
        defer_frees=protected,
    )

    # Row 0 retires logically but is protected from physical release because a
    # successor may already be touching it. Row 1 must still consume completion
    # row 1 rather than being shifted onto row 0.
    assert package.next_tokens == [[30], [40, 41]]
    assert protected == [finished]
    assert scheduler.model_runner.freed == []
    assert live.token_ids[-2:] == [40, 41]


@pytest.mark.parametrize("output_len,requeued", [(2, False), (3, True), (32, True)])
def test_mtp_deferred_requeues_a_verify_row_only_if_it_can_continue(output_len, requeued):
    # One token generated so far; every verify commits at least one more.
    scheduler = _scheduler()
    seq = _decode_seq(seq_id=8, output_len=output_len)
    scheduler.batch_running.append([seq])
    scheduler.process_mtp_output_deferred(decode_rows=1, width=4)
    assert (list(scheduler.seqs_to_decode) == [seq]) is requeued


def test_near_budget_verify_row_commits_only_its_budget_and_retires():
    scheduler = _scheduler()
    near, live = _decode_seq(seq_id=5, output_len=3), _decode_seq(seq_id=6)
    scheduler.batch_running.append([near, live])
    deferred = scheduler.process_mtp_output_deferred(decode_rows=2, width=4)
    assert list(scheduler.seqs_to_decode) == [near, live]
    protected = []
    package = scheduler.process_mtp_output_finalize(
        deferred, [[20, 21, 22, 23], [30, 31, 32, 33]], defer_frees=protected,
    )
    # ``near`` had one output token and a budget of three: two more are kept.
    assert near.token_ids == [10, 11, 12, 20, 21]
    assert package.next_tokens == [[20, 21], [30, 31, 32, 33]]
    assert package.free_ids == [5] and protected == [near]


def test_mtp_finalize_then_reserve_next_keeps_placeholder_positions_stable():
    scheduler = _scheduler()
    seq = _decode_seq()

    scheduler.batch_running.append([seq])
    first = scheduler.process_mtp_output_deferred(decode_rows=1, width=4)
    scheduler.process_mtp_output_finalize(first, [[20, 21]])

    # gLLM's async cadence reserves the successor only after compacting the
    # predecessor, so its absolute placeholder position remains valid.
    seq.to_compute_token_num = 1
    scheduler.batch_running.append([seq])
    second = scheduler.process_mtp_output_deferred(decode_rows=1, width=4)
    scheduler.process_mtp_output_finalize(second, [[22]])
    assert seq.token_ids == [10, 11, 12, 20, 21, 22]


def test_mtp_mixed_deferred_emits_completed_prefill_sample():
    scheduler = _scheduler()
    decode = _decode_seq(seq_id=11)
    prefill = GenerationSequence(
        12,
        [50, 51, 52],
        [],
        output_len=8,
        temperature=0,
        top_k=1,
    )
    prefill.computed_token_num = 0
    prefill.to_compute_token_num = 3
    scheduler.batch_running.append([decode, prefill])

    deferred = scheduler.process_mtp_output_deferred(decode_rows=1, width=4)
    assert decode.token_ids[-4:] == [-1, -1, -1, -1]
    assert prefill.token_ids == [50, 51, 52, -1]
    assert decode.computed_token_num == len(decode.token_ids) - 1
    assert prefill.computed_token_num == 3

    package = scheduler.process_mtp_output_finalize(
        deferred, [[60, 61], [70]]
    )
    assert decode.token_ids[-2:] == [60, 61]
    # The prefill sample is emitted like any plain sample; it stays the one
    # uncached token that the successor verify consumes as x1.
    assert prefill.token_ids == [50, 51, 52, 70]
    assert prefill.computed_token_num == 3
    assert decode.computed_token_num == len(decode.token_ids) - 1
    assert package.act_schedule_ids == [11, 12]
    assert package.next_tokens == [[60, 61], [70]]
    assert [seq.seq_id for seq in scheduler.seqs_to_decode] == [11, 12]

    # The successor verify emits its accepted drafts plus bonus, never x1.
    scheduler.seqs_to_decode.clear()
    prefill.to_compute_token_num = 1
    scheduler.batch_running.append([prefill])
    successor = scheduler.process_mtp_output_deferred(decode_rows=1, width=4)
    assert len(prefill.token_ids) == 8
    assert prefill.computed_token_num == 7
    successor_package = scheduler.process_mtp_output_finalize(
        successor, [[71]]
    )
    assert prefill.token_ids == [50, 51, 52, 70, 71]
    assert prefill.computed_token_num == 4
    assert successor_package.next_tokens == [[71]]


def test_mtp_mixed_deferred_does_not_requeue_prefill_that_spent_its_budget():
    scheduler = _scheduler()
    prefill = GenerationSequence(23, [50, 51, 52], [], output_len=1)
    prefill.computed_token_num = 0
    prefill.to_compute_token_num = 3
    scheduler.batch_running.append([prefill])

    deferred = scheduler.process_mtp_output_deferred(decode_rows=0, width=4)
    assert not scheduler.seqs_to_decode
    package = scheduler.process_mtp_output_finalize(deferred, [[70]])
    assert prefill.token_ids == [50, 51, 52, 70]
    assert package.next_tokens == [[70]]
    assert prefill.is_finish


def test_mtp_mixed_deferred_does_not_emit_partial_prefill_sample():
    scheduler = _scheduler()
    decode = _decode_seq(seq_id=21)
    prefill = GenerationSequence(
        22,
        [80, 81, 82, 83],
        [],
        output_len=8,
        temperature=0,
        top_k=1,
    )
    prefill.computed_token_num = 0
    prefill.to_compute_token_num = 2
    scheduler.batch_running.append([decode, prefill])

    deferred = scheduler.process_mtp_output_deferred(decode_rows=1, width=4)
    assert all(item.batch_idx != 1 for item in deferred)
    package = scheduler.process_mtp_output_finalize(
        deferred, [[90], [91]]
    )
    assert prefill.token_ids == [80, 81, 82, 83]
    assert prefill.computed_token_num == 2
    assert package.act_schedule_ids == [21]


def test_mtp_verify_rows_form_a_contiguous_mixed_batch_prefix():
    seqs = [
        SimpleNamespace(
            _mtp_verify=True, to_compute_token_num=4, computed_prompt=True
        ),
        SimpleNamespace(
            _mtp_verify=True, to_compute_token_num=4, computed_prompt=True
        ),
        SimpleNamespace(
            _mtp_verify=False, to_compute_token_num=11, computed_prompt=False
        ),
    ]
    plan = ForwardMetadataPlan.from_sequences(seqs)
    assert plan.num_mtp_verify_rows == 2
    assert plan.num_decodes == 0

    pure = ForwardMetadataPlan.from_sequences(seqs[:2])
    assert pure.num_mtp_verify_rows == 2
    assert pure.num_mtp_verify_rows == pure.batch_size


def test_mtp_verify_rows_reject_noncontiguous_mixed_layout():
    seqs = [
        SimpleNamespace(
            _mtp_verify=True, to_compute_token_num=4, computed_prompt=True
        ),
        SimpleNamespace(
            _mtp_verify=False, to_compute_token_num=11, computed_prompt=False
        ),
        SimpleNamespace(
            _mtp_verify=True, to_compute_token_num=4, computed_prompt=True
        ),
    ]
    try:
        ForwardMetadataPlan.from_sequences(seqs)
    except ValueError as exc:
        assert "contiguous batch prefix" in str(exc)
    else:
        raise AssertionError("noncontiguous MTP rows were accepted")


@pytest.mark.parametrize("top_k", [1, 20, -1])
def test_overlap_worker_builds_one_mtp_plan_for_pure_and_mixed_batches(top_k):
    worker = OverlapWorker.__new__(OverlapWorker)
    worker._dp = False
    decisions = []
    worker.model_runner = SimpleNamespace(
        mtp_enabled=True,
        mtp_begin_iter=lambda n, **kwargs: decisions.append(n) or bool(n),
    )

    pure_seqs = [_decode_seq(31), _decode_seq(32)]
    for seq in pure_seqs:
        seq.top_k = top_k
    worker._prefetched_input = SimpleNamespace(
        seqs=pure_seqs, num_decodes=2, num_prefills=0
    )
    pure = worker._plan_mtp_batch()
    assert pure.speculate and pure.use_async
    assert pure.decode_ids == (31, 32)

    prefill = GenerationSequence(33, [1, 2], [], output_len=8, temperature=0, top_k=1)
    prefill.computed_token_num = 0
    prefill.to_compute_token_num = 2
    worker._prefetched_input = SimpleNamespace(
        seqs=[pure_seqs[0], prefill], num_decodes=1, num_prefills=1
    )
    mixed = worker._plan_mtp_batch()
    assert mixed.speculate and mixed.use_async and mixed.decode_ids == (31,)
    assert decisions == [2, 1]


def test_filter_prefetched_freed_releases_empty_inflight_batch_slot():
    worker = OverlapWorker.__new__(OverlapWorker)
    freed = SimpleNamespace(seq_id=41, _overlap_freed=True)
    scheduled = [freed]
    worker.scheduler = SimpleNamespace(batch_running=deque([scheduled]))

    kept = worker._filter_prefetched_freed(scheduled)

    assert kept == []
    assert list(worker.scheduler.batch_running) == []


def test_filter_prefetched_freed_keeps_surviving_inflight_rows():
    worker = OverlapWorker.__new__(OverlapWorker)
    freed = SimpleNamespace(seq_id=42, _overlap_freed=True)
    live = SimpleNamespace(seq_id=43, _overlap_freed=False)
    scheduled = [freed, live]
    worker.scheduler = SimpleNamespace(batch_running=deque([scheduled]))

    kept = worker._filter_prefetched_freed(scheduled)

    assert kept == [live]
    assert list(worker.scheduler.batch_running) == [[live]]


def test_plain_decode_transition_drains_mtp_before_input_refresh():
    worker = OverlapWorker.__new__(OverlapWorker)
    worker._dp = False
    worker._mtp_pending = deque([object()])
    worker._prefetched_input = SimpleNamespace(seqs=[object()])
    calls = []

    worker.check_abort_seqs = lambda: None
    worker.recv_ipc_package = lambda: None
    worker._plan_mtp_batch = lambda: SimpleNamespace(speculate=False)
    worker._drain_mtp_pending = lambda: (
        calls.append("drain"), worker._mtp_pending.clear()
    )

    def refresh():
        calls.append("refresh")
        worker._prefetched_input = None

    worker._refresh_prefetched_input = refresh
    worker._build_prefetched_input = lambda: calls.append("build")

    worker.run_pp0()

    assert calls == ["drain", "refresh", "build"]


def _boundary_runner(limit=32):
    runner = MtpMixin()
    runner.mtp_enabled = True
    runner.speculative_num_draft_tokens = 3
    runner._mtp_max_batch = 0
    runner._mtp_spec_decision = None
    runner.max_num_batched_tokens = 8192
    runner.model_max_length = limit
    runner._mtp_relay = {}
    runner._mtp_async_state = None
    return runner


@pytest.mark.parametrize("limit,length,output_len,expected", [
    (32, 28, 64, True),
    (32, 29, 64, False),
    (33, 29, 64, True),
    (33, 30, 64, False),
    (240000, 239996, 240000, True),
    (240000, 239997, 240000, False),
    # Two prompt tokens plus thirty output tokens: a row near its output
    # budget still verifies (finalize cuts the commit), only context declines.
    (64, 28, 30, True),
    (64, 29, 30, True),
    (64, 31, 30, True),
])
def test_mtp_window_respects_context_but_not_output_budget(limit, length, output_len, expected):
    runner = _boundary_runner(limit)
    seq = _decode_seq(output_len=output_len)
    seq.token_ids = [10] * length
    runner._mtp_relay[seq.seq_id] = (length - 1, None)
    assert runner.mtp_begin_iter(1, seqs=[seq]) is expected
    # Input prep and execution must agree with the iteration decision.
    assert runner.mtp_speculate_batch(1) is expected
    assert runner.mtp_prep_eligible([seq]) is expected


@pytest.mark.parametrize("mixed", [False, True])
def test_overlap_plan_declines_entire_cohort_when_one_window_does_not_fit(mixed):
    worker = OverlapWorker.__new__(OverlapWorker)
    worker._dp = False
    worker.model_runner = _boundary_runner()
    safe, tail = _decode_seq(51, 64), _decode_seq(52, 64)
    safe.token_ids = [10] * 20
    tail.token_ids = [10] * 29
    seqs = [safe, tail]
    if mixed:
        seqs.append(GenerationSequence(53, [10] * 8, [], output_len=8))
    worker._prefetched_input = SimpleNamespace(
        seqs=seqs, num_decodes=2, num_prefills=int(mixed),
    )
    assert not worker._plan_mtp_batch().speculate
    assert not worker.model_runner.mtp_prep_eligible([safe, tail])


@pytest.mark.parametrize("accepted", [1, 4])
def test_context_boundary_drains_optimistic_mtp_before_replanning(accepted):
    scheduler = _scheduler()
    seq = _decode_seq(61, output_len=64)
    seq.token_ids = [10] * 25
    seq.computed_token_num = 24
    scheduler.batch_running.append([seq])
    deferred = scheduler.process_mtp_output_deferred(decode_rows=1, width=4)
    assert len(seq) == 29  # The pending result may accept fewer than four.
    worker = OverlapWorker.__new__(OverlapWorker)
    worker._dp = False
    worker.model_runner = _boundary_runner()
    worker._mtp_pending = deque([deferred])
    worker._prefetched_input = SimpleNamespace(
        seqs=[seq], num_decodes=1, num_prefills=0,
    )
    calls = []
    worker.check_abort_seqs = lambda: None
    worker.recv_ipc_package = lambda: None
    worker._polls_frontend = lambda: False
    worker._refresh_prefetched_input = lambda: calls.append("refresh")

    def drain():
        calls.append("drain")
        scheduler.process_mtp_output_finalize(
            worker._mtp_pending.popleft(), [[20] * accepted],
        )
        # Materializing the drained cohort leaves the bonus's draft seed.
        worker.model_runner._mtp_relay[seq.seq_id] = (len(seq) - 1, None)

    class PlainDecodeReached(Exception):
        pass

    def launch_plain(*args, **kwargs):
        assert calls == ["drain", "refresh"]
        assert not seq._mtp_async_pending and -1 not in seq.token_ids
        assert len(seq) == 25 + accepted
        raise PlainDecodeReached

    worker._drain_mtp_pending = drain
    worker._run_mtp = lambda plan: calls.append("mtp")
    worker._launch_batch = launch_plain
    if accepted == 1:
        worker.run_pp0()
        assert calls == ["drain", "refresh", "mtp"]
        assert worker.model_runner.mtp_context_compatible([seq])
    else:
        with pytest.raises(PlainDecodeReached):
            worker.run_pp0()


@pytest.mark.parametrize("pp_size", [1, 2])
def test_last_plain_overlap_token_is_finalized_without_scheduling_successor(pp_size):
    scheduler = _scheduler()
    scheduler.pp_size = pp_size
    seq = _decode_seq(81, output_len=2)
    scheduler.batch_running.append([seq])
    deferred = scheduler.process_output_deferred([5])
    assert len(seq) - seq.raw_prompt_len == seq.output_len
    assert list(scheduler.seqs_to_decode) == []
    package = scheduler.process_output_finalize(deferred, [20])
    assert package.next_tokens == [20]
    assert package.free_ids == [81]
    assert seq.token_ids == [10, 11, 12, 20]


def test_verify_leaves_its_bonus_as_the_single_uncached_token():
    """A plain step after a verify must consume the bonus, not a verified token.

    The verify consumed x1 and the accepted drafts; feeding any of them again
    would advance hybrid GDN state twice.
    """
    scheduler = _scheduler()
    scheduler.model_runner.memory_manager = SimpleNamespace(
        pre_allocate_page=lambda seqs: None
    )
    scheduler.next_tokens_queue = deque()
    seq = _decode_seq(91, output_len=32)
    x1 = seq.token_ids[-1]
    assert seq.computed_token_num == len(seq.token_ids) - 1
    scheduler.batch_running.append([seq])
    scheduler.next_tokens_queue.append(([[20, 21, 30]], None, None))
    package = scheduler.process_output()
    assert package.next_tokens == [[20, 21, 30]]
    assert seq.token_ids == [10, 11, 12, 20, 21, 30]
    assert x1 == 12
    # x1, 20 and 21 were verify inputs; only the bonus 30 is uncached.
    assert seq.computed_token_num == len(seq.token_ids) - 1
    assert seq.token_ids[seq.computed_token_num] == 30


def _relay_runner():
    runner = _boundary_runner(limit=4096)
    runner.mtp_enabled = True
    return runner


def test_plain_step_records_draft_seed_only_for_sampling_rows(monkeypatch):
    import gllm.speculative.mtp as mtp_module

    monkeypatch.setattr(mtp_module, "is_last_pp_rank", lambda: True)
    monkeypatch.setattr(
        mtp_module, "async_tensor_h2d",
        lambda data, dtype, device, pin: torch.tensor(data, dtype=dtype),
    )
    runner = _relay_runner()
    decode = _decode_seq(1)
    chunk = GenerationSequence(2, [50] * 8, [], output_len=8)
    chunk.computed_token_num, chunk.to_compute_token_num = 0, 4
    final = GenerationSequence(3, [60] * 6, [], output_len=8)
    final.computed_token_num, final.to_compute_token_num = 2, 4
    hidden = torch.arange(9, dtype=torch.float32).unsqueeze(1)
    input_data = SimpleNamespace(
        seqs=[decode, chunk, final],
        query_start_loc_cpu=torch.tensor([0, 1, 5, 9]),
    )
    runner._mtp_record_relay(input_data, hidden)
    assert set(runner._mtp_relay) == {1, 3}
    assert runner._mtp_relay[1][0] == 3 and runner._mtp_relay[1][1].item() == 0
    assert runner._mtp_relay[3][0] == 6 and runner._mtp_relay[3][1].item() == 8


def test_stale_draft_seed_is_never_a_relay_hit():
    runner = _relay_runner()
    seq = _decode_seq(1)
    assert not runner.mtp_relay_ready([seq])
    runner._mtp_relay[1] = (len(seq.token_ids) - 1, torch.zeros(1))
    assert runner.mtp_relay_ready([seq])
    # A later step (plain or speculative) appended tokens without refreshing
    # this entry: it now describes an already-consumed position.
    seq.token_ids.append(20)
    assert not runner.mtp_relay_ready([seq])
    assert not runner.mtp_begin_iter(1, seqs=[seq])
    with pytest.raises(RuntimeError, match="draft seeds"):
        runner._mtp_relay_inputs([seq])


def _confidence_commit_worker(*, output_len=32, eos=False, mixed=False):
    """Actual collect/finalize/Scheduler methods over detached CPU completions."""
    from gllm.speculative.async_state import MtpAsyncBatchState, MtpAsyncCompletion
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
    from gllm.workers.overlap import _PendingMtpBatch

    trace, sent = [], []
    observer = DSparkConfidenceObserver("worker-test")
    seqs = [_decode_seq(7, output_len=output_len), _decode_seq(9)]
    rows = observer.begin_async(
        seqs, 3, sampled=False, sparse=False,
        execution_signature=("draft_graph", 4, "verify_graph", 4),
    )
    owner = MtpAsyncBatchState.__new__(MtpAsyncBatchState)
    owner._busy, owner._slot_generations = [True, False], [1, 0]
    owner._host = [torch.tensor(
        [[2, 12, 13, 99 if eos else 20, -1, -1], [2, 12, 23, 30, -1, -1]],
        device="cpu",
    )]
    owner._confidence_host = [(
        torch.tensor([[0.25, -1., 2.], [1., 2., 3.]], device="cpu"),
        torch.tensor([[2, 13, 14, 15], [2, 23, 24, 25]], device="cpu"),
    )]
    event = SimpleNamespace(synchronize=lambda: trace.append("event"))
    completion = MtpAsyncCompletion(
        owner, 0, (7, 9), 2, event, output_seq_ids=(7, 9),
        generation=1, confidence_rows=rows,
    )
    scheduler = _scheduler()
    scheduler.abort_ids = set()
    original_runner = scheduler.model_runner
    runner = MtpMixin()
    runner.speculative_num_draft_tokens = 3
    runner.sampler = SimpleNamespace(_structured=SimpleNamespace(
        finish_speculative=lambda *args: trace.append("grammar"),
    ))
    runner.memory_manager = SimpleNamespace(page_size=16)
    runner.register_decode_page_hash = original_runner.register_decode_page_hash
    def free(seq):
        trace.append(("free", seq.seq_id))
        observer.forget(seq)
        original_runner.free(seq)
    runner.free = free
    def metrics(*args):
        assert not observer.records  # runner finalize must never publish history
        trace.append("metrics")
    runner._record_mtp_metrics = metrics
    scheduler.model_runner = runner
    scheduled = list(seqs)
    if mixed:
        prefill = GenerationSequence(12, [50, 51], [99], output_len=16,
                                     temperature=0, top_k=1)
        prefill.computed_token_num, prefill.to_compute_token_num = 0, 2
        scheduled.append(prefill)
        owner._extra_host = [torch.tensor([77], device="cpu")]
        completion.extra_batch_size = 1
        completion.output_seq_ids = (7, 9, 12)
    scheduler.batch_running.append(scheduled)
    deferred = scheduler.process_mtp_output_deferred(decode_rows=2, width=4)
    pending = _PendingMtpBatch(
        completion=completion, seqs=scheduled, decode_seqs=list(seqs), deferred=deferred,
    )
    worker = OverlapWorker.__new__(OverlapWorker)
    worker.model_runner, worker.scheduler = runner, scheduler
    worker._polls_frontend = lambda: True
    def send(package):
        assert not observer.records  # Scheduler and IPC must both finish first
        trace.append("send")
        sent.append(package)
    worker.comm = SimpleNamespace(send_output=send)
    actual_publish = observer.publish_async
    def publish(batch, *, committed_seqs):
        trace.append("publish")
        return actual_publish(batch, committed_seqs=committed_seqs)
    observer.publish_async = publish
    return worker, pending, observer, seqs, trace, sent


def test_confidence_overlap_publishes_after_normal_commit_and_ipc():
    worker, pending, observer, seqs, trace, sent = _confidence_commit_worker()
    completion = pending.completion
    completion.read_confidence()  # early grammar read is not a normal commit
    assert observer.drain() == []
    worker._collect_mtp_batch(pending, materialize_state=False)
    records = observer.drain()
    assert [seq.token_ids[-2:] for seq in seqs] == [[13, 20], [23, 30]]
    assert [record.request_identity[1] for record in records] == [7, 9]
    assert [record.accepted_drafts for record in records] == [1, 1]
    assert records[0].candidates == (13, 14, 15)
    assert all(record.published_ns >= record.completed_ns for record in records)
    assert trace.count("event") == 1
    assert trace.index("grammar") < trace.index("metrics") < trace.index("send") < trace.index("publish")
    assert len(sent) == 1 and completion.owner._busy == [False, False]


def test_confidence_overlap_repeat_finalize_rejects_before_grammar_or_commit():
    worker, pending, observer, seqs, trace, sent = _confidence_commit_worker()
    worker._collect_mtp_batch(pending, materialize_state=False)
    tokens = [list(seq.token_ids) for seq in seqs]
    before = list(trace)
    owner = pending.completion.owner
    owner._slot_generations[0], owner._busy[0] = 2, True
    with pytest.raises(RuntimeError, match="finalized twice"):
        worker._collect_mtp_batch(pending, materialize_state=False)
    assert trace == before and [seq.token_ids for seq in seqs] == tokens
    assert owner._busy[0] and owner._slot_generations[0] == 2
    assert len(observer.drain()) == 2 and len(sent) == 1


@pytest.mark.parametrize("phase", ["grammar", "metrics", "release", "scheduler", "send", "identity"])
def test_confidence_overlap_failed_commit_never_publishes(phase):
    worker, pending, observer, seqs, trace, sent = _confidence_commit_worker()
    completion = pending.completion
    completion.read_confidence()
    def fail(*args, **kwargs):
        raise RuntimeError("injected " + phase + " failure")
    if phase == "grammar":
        worker.model_runner.sampler._structured.finish_speculative = fail
    elif phase == "metrics":
        worker.model_runner._record_mtp_metrics = fail
    elif phase == "release":
        pending.release_after.append(_decode_seq(33))
        worker.model_runner.free = fail
    elif phase == "scheduler":
        actual = worker.scheduler.process_mtp_output_finalize
        def commit_then_fail(*args, **kwargs):
            actual(*args, **kwargs)
            fail()
        worker.scheduler.process_mtp_output_finalize = commit_then_fail
    elif phase == "send":
        worker.comm.send_output = fail
    else:
        completion.output_seq_ids = (99, 9)
    message = "no longer matches mixed batch" if phase == "identity" else "injected"
    with pytest.raises(RuntimeError, match=message):
        worker._collect_mtp_batch(pending, materialize_state=False)
    assert observer.drain() == [] and observer.stale_records == 2
    assert all(row.state.latest is None for row in completion.confidence_rows)
    before = list(trace), [list(seq.token_ids) for seq in seqs]
    completion.discard_confidence()  # cleanup cannot count/publish twice
    with pytest.raises(RuntimeError, match="finalized twice"):
        worker._collect_mtp_batch(pending, materialize_state=False)
    assert (trace, [seq.token_ids for seq in seqs]) == before
    assert observer.stale_records == 2


@pytest.mark.parametrize("change", [
    "pending_abort", "epoch", "forgotten", "logical_retired", "budget", "eos", "not_deferred",
])
def test_confidence_overlap_invalid_row_does_not_publish_or_block_peer(change):
    worker, pending, observer, seqs, trace, sent = _confidence_commit_worker(
        output_len=2 if change == "budget" else 32, eos=change == "eos",
    )
    victim, peer = seqs
    if change == "pending_abort":
        worker.scheduler.abort_ids.add(victim.seq_id)
    elif change == "epoch":
        victim._cache_epoch += 1
    elif change == "forgotten":
        observer.forget(victim)
    elif change == "logical_retired":
        victim._overlap_freed = True
    elif change == "not_deferred":
        pending.deferred = pending.deferred[1:]
    worker._collect_mtp_batch(pending, materialize_state=False)
    records = observer.drain()
    assert [record.request_identity[1] for record in records] == [peer.seq_id]
    assert peer.token_ids[-2:] == [23, 30] and observer.stale_records == 1
    assert pending.completion.confidence_batch.records[0].accepted_drafts == 1
    if change == "budget":
        assert victim.token_ids == [10, 11, 12, 13]
    if change in ("budget", "eos"):
        assert victim._overlap_freed


def test_confidence_overlap_empty_deferred_rows_produce_no_history():
    worker, pending, observer, seqs, trace, sent = _confidence_commit_worker()
    pending.deferred = None
    worker._collect_mtp_batch(pending, materialize_state=False)
    assert observer.drain() == [] and observer.stale_records == 2
    assert sent == []


def test_confidence_overlap_wrong_request_instance_rejects_before_mutation():
    worker, pending, observer, seqs, trace, sent = _confidence_commit_worker()
    pending.decode_seqs[0] = _decode_seq(seq_id=seqs[0].seq_id)
    tokens = [list(seq.token_ids) for seq in seqs]
    with pytest.raises(RuntimeError, match="request instances"):
        worker._collect_mtp_batch(pending, materialize_state=False)
    assert trace == [] and [seq.token_ids for seq in seqs] == tokens
    assert observer.drain() == [] and observer.stale_records == 2
    assert pending.completion.owner._busy[0]  # no unsafe release on early failure


def test_confidence_overlap_disabled_collection_never_reads_observation_payload():
    worker, pending, observer, seqs, trace, sent = _confidence_commit_worker()
    completion = pending.completion
    completion.confidence_rows = ()
    completion.owner._confidence_host = None
    def unexpected(*args, **kwargs):
        raise AssertionError("disabled collection touched confidence")
    observer.publish_async = unexpected
    worker._collect_mtp_batch(pending, materialize_state=False)
    assert [seq.token_ids[-2:] for seq in seqs] == [[13, 20], [23, 30]]
    assert completion.confidence_batch is None and not completion._confidence_finalize_started
    assert observer.drain() == []


def test_confidence_overlap_commit_uses_cpu_snapshot_after_slot_reuse():
    worker, pending, observer, seqs, trace, sent = _confidence_commit_worker()
    owner = pending.completion.owner
    actual = worker.scheduler.process_mtp_output_finalize
    def reuse_then_commit(*args, **kwargs):
        owner._slot_generations[0], owner._busy[0] = 2, True
        owner._host[0].fill_(999)
        for tensor in owner._confidence_host[0]:
            tensor.fill_(999)
        return actual(*args, **kwargs)
    worker.scheduler.process_mtp_output_finalize = reuse_then_commit
    worker._collect_mtp_batch(pending, materialize_state=False)
    records = observer.drain()
    assert seqs[0].token_ids[-2:] == [13, 20]
    assert records[0].candidates == (13, 14, 15)
    assert records[0].confidence_logits == (0.25, -1., 2.)
    assert owner._busy[0] and owner._slot_generations[0] == 2


def test_confidence_overlap_mixed_prefill_suffix_gets_no_draft_record():
    worker, pending, observer, seqs, trace, sent = _confidence_commit_worker(mixed=True)
    worker._collect_mtp_batch(pending, materialize_state=False)
    records = observer.drain()
    assert [record.request_identity[1] for record in records] == [7, 9]
    assert pending.seqs[-1].token_ids == [50, 51, 77]
    assert sent[0].act_schedule_ids == [7, 9, 12]
    assert observer.active_requests == 2


def test_dspark_verify_overlap_placeholder_real_scheduler_compacts_changing_widths():
    """Existing Scheduler contract with real sequence state; no GPU launch."""
    scheduler = _scheduler()
    seq = _decode_seq()
    expected = list(seq.token_ids)
    for width, tokens in ((2, [20, 21]), (4, [22]), (2, [23])):
        seq.to_compute_token_num = 1
        scheduler.batch_running.append([seq])
        start = len(seq.token_ids)
        deferred = scheduler.process_mtp_output_deferred(decode_rows=1, width=width)
        assert deferred[0].start == start and deferred[0].placeholder_width == width
        assert seq.token_ids[start:] == [-1] * width and seq._mtp_async_pending
        package = scheduler.process_mtp_output_finalize(deferred, [tokens])
        expected.extend(tokens)
        assert seq.token_ids == expected and seq.computed_token_num == len(expected) - 1
        assert package.next_tokens == [tokens] and not seq._mtp_async_pending


def test_dspark_verify_overlap_placeholder_real_scheduler_reorder_keeps_request_rows():
    scheduler = _scheduler()
    a, b = _decode_seq(7), _decode_seq(9)
    expected = {7: list(a.token_ids), 9: list(b.token_ids)}
    for rows, width, tokens in (
        ([a, b], 2, [[20, 21], [30]]),
        ([b, a], 4, [[31, 32, 33, 34], [22]]),
        ([a, b], 2, [[23], [35, 36]]),
    ):
        for seq in rows:
            seq.to_compute_token_num = 1
        scheduler.batch_running.append(rows)
        deferred = scheduler.process_mtp_output_deferred(decode_rows=2, width=width)
        assert [item.seq.seq_id for item in deferred] == [seq.seq_id for seq in rows]
        assert [item.placeholder_width for item in deferred] == [width, width]
        package = scheduler.process_mtp_output_finalize(deferred, tokens)
        assert package.act_schedule_ids == [seq.seq_id for seq in rows]
        for seq, emitted in zip(rows, tokens):
            expected[seq.seq_id].extend(emitted)
            assert seq.token_ids == expected[seq.seq_id]
            assert seq.computed_token_num == len(seq.token_ids) - 1
            assert not seq._mtp_async_pending
