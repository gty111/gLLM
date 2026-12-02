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
    # Every page is one token here. Accepted drafts were inputs of this step
    # and are indexed now; the last committed sample is indexed only once a
    # later launched step writes it.
    committed = payload if isinstance(payload, list) else [payload]
    written = [3 + i for i in range(len(expected)) if i < len(committed) - 1]
    assert scheduler.model_runner.hash_positions == [
        (seq.seq_id, pos) for pos in written
    ]
    last = 3 + len(expected) - 1
    assert seq._pending_boundary == (None if last in written else last)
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
    # 20 was a verify input; the bonus 21 is indexed once a step writes it.
    assert scheduler.model_runner.hash_positions == [(1, 3)]
    assert seq._pending_boundary == 4
    scheduler.note_launched([seq])
    assert scheduler.model_runner.hash_positions == [(1, 3), (1, 4)]
    assert seq._pending_boundary is None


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
    freed = SimpleNamespace(seq_id=41, _overlap_freed=True, computed_prompt=True)
    scheduled = [freed]
    worker.scheduler = SimpleNamespace(batch_running=deque([scheduled]))

    kept = worker._filter_prefetched_freed(scheduled)

    assert kept == []
    assert list(worker.scheduler.batch_running) == []


def test_filter_prefetched_freed_keeps_surviving_inflight_rows():
    worker = OverlapWorker.__new__(OverlapWorker)
    freed = SimpleNamespace(seq_id=42, _overlap_freed=True, computed_prompt=True)
    live = SimpleNamespace(seq_id=43, _overlap_freed=False, computed_prompt=True)
    scheduled = [freed, live]
    worker.scheduler = SimpleNamespace(batch_running=deque([scheduled]))

    kept = worker._filter_prefetched_freed(scheduled)

    assert kept == [live]
    assert list(worker.scheduler.batch_running) == [[live]]


def test_filter_prefetched_freed_keeps_retired_prefill_rows():
    # The prompt pages of a scheduled prefill row are already in the prefix
    # index, so the row launches even though its request was cancelled.
    worker = OverlapWorker.__new__(OverlapWorker)
    decode = SimpleNamespace(seq_id=44, _overlap_freed=True, computed_prompt=True)
    prefill = SimpleNamespace(seq_id=45, _overlap_freed=True, computed_prompt=False)
    scheduled = [decode, prefill]
    worker.scheduler = SimpleNamespace(batch_running=deque([scheduled]))

    kept = worker._filter_prefetched_freed(scheduled)

    assert kept == [prefill]
    assert list(worker.scheduler.batch_running) == [[prefill]]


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
