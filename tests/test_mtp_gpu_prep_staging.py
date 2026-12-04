"""Pinned staging must survive launch-current/collect-previous overlap."""

from types import SimpleNamespace

import pytest
import torch

from gllm.layers.ops.state_snapshot import copy_slot_snapshots
from gllm.speculative.async_state import MtpAsyncBatchState
from gllm.runtime.device_page_table import DevicePageTables
from gllm.runtime.input_kernels import RowField
from gllm.speculative.gpu_prep import MtpGpuPrep
from gllm.speculative.staging import MtpStagingBuffers
from gllm.speculative.mtp import MtpMixin
from gllm.runtime.sequence import GenerationSequence


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_production_context_boundary_stages_only_fitting_mtp_window():
    runner = MtpMixin()
    runner.speculative_num_draft_tokens = 3
    runner.model_max_length = 240000
    seq = GenerationSequence(1, [10] * 239996, [], output_len=64)
    seq.raw_prompt_len = 239990
    prep = MtpGpuPrep(
        max_bs=1, page_tables=DevicePageTables(4, 15000, torch.device("cuda")),
        bt_width=0, page_size=16, uses_mrope=False, device=torch.device("cuda"),
    )
    assert runner.mtp_context_compatible([seq])
    reserved_length = len(seq) + 1 + runner.speculative_num_draft_tokens
    seq.page_table = list(range((reserved_length + 15) // 16))
    prep.push_meta(
        [seq], 1, epoch=1, ctx_lens=[len(seq)], x1=[10], dummy_page=0,
    )
    torch.cuda.synchronize()
    assert prep.pt_cols == 15000
    row = prep._d_rows[0, RowField.TABLE].item()
    assert prep.page_tables.table[row, -1].item() == 14999
    seq.append(10)
    # This would reserve 15001 pages and crash the fixed-width copy. The
    # planner must now leave MTP before touching page or GPU metadata buffers.
    assert (len(seq) + 4 + 15) // 16 == 15001
    assert not runner.mtp_context_compatible([seq])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("second_epoch", [2, 3])
def test_overlapping_staging_keeps_first_host_payload(second_epoch):
    prep = MtpGpuPrep(
        max_bs=2,
        page_tables=DevicePageTables(4, 8, torch.device("cuda")),
        bt_width=4,
        page_size=16,
        uses_mrope=False,
        device=torch.device("cuda"),
    )
    seq = SimpleNamespace(
        seq_id=7,
        page_table=[2, 3],
        ssm_block_table=[1, 2, 3, 4],
        ssm_num_accepted=1,
    )
    first_meta = torch.empty_like(prep._d_rows)
    first_pages = torch.empty_like(prep.page_tables.table[0])
    first_states = torch.empty_like(prep._d_bt)
    second_meta = torch.empty_like(prep._d_rows)
    stream = torch.cuda.Stream()
    # Warm copy machinery before delaying the stream; lazy initialization
    # would otherwise synchronize and hide premature host-buffer reuse.
    prep.push_meta([seq], 2, epoch=0, ctx_lens=[10], x1=[1], dummy_page=0)
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        prep.push_meta([seq], 2, epoch=1, ctx_lens=[20], x1=[123], dummy_page=0)
        first_meta.copy_(prep._d_rows)
        first_pages.copy_(prep.page_tables.table[prep._d_rows[0, RowField.TABLE]])
        first_states.copy_(prep._d_bt)
        seq.page_table = [5, 6]
        seq.ssm_block_table = [5, 6, 7, 8]
        # Consecutive epochs alternate slots; epoch 3 exercises guarded reuse.
        prep.push_meta(
            [seq],
            2,
            epoch=second_epoch,
            ctx_lens=[30],
            x1=[456],
            dummy_page=0,
        )
        second_meta.copy_(prep._d_rows)
    stream.synchronize()
    assert first_meta[:, RowField.CTX].tolist() == [20, 1]
    assert first_meta[:, RowField.X1].tolist() == [123, 1]
    assert first_pages[:2].tolist() == [2, 3]
    assert first_states[0].tolist() == [1, 2, 3, 4]
    assert second_meta[:, RowField.CTX].tolist() == [30, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_overlapping_remaps_preserve_request_row_indices():
    state = MtpAsyncBatchState(
        max_batch_size=3,
        k=3,
        hidden_size=2,
        hidden_dtype=torch.float32,
        device=torch.device("cuda"),
    )
    state.seq_ids = (1, 2, 3)
    state.batch_size = 3
    state.remap((3, 1, 2))
    torch.cuda.synchronize()
    state.seq_ids = (1, 2, 3)
    state.batch_size = 3
    state.context_lens.copy_(torch.tensor([20, 30, 40], device="cuda"))
    state.relay_tokens.copy_(torch.tensor([120, 130, 140], device="cuda"))
    state.resume_num_accepted.copy_(torch.tensor([1, 2, 3], device="cuda"))
    state.relay_hidden.copy_(
        torch.tensor([[20, 21], [30, 31], [40, 41]], device="cuda")
    )
    snapshots = [torch.empty((n, 5), device="cuda") for n in (3, 2, 1)]
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        for ids, out in zip(((3, 1, 2), (2, 3), (3,)), snapshots):
            state.remap(ids)
            n = len(ids)
            out[:, 0].copy_(state.context_lens[:n])
            out[:, 1].copy_(state.relay_tokens[:n])
            out[:, 2].copy_(state.resume_num_accepted[:n])
            out[:, 3:].copy_(state.relay_hidden[:n])
    stream.synchronize()
    rows = {1: [20, 120, 1, 20, 21], 2: [30, 130, 2, 30, 31], 3: [40, 140, 3, 40, 41]}
    for ids, out in zip(((3, 1, 2), (2, 3), (3,)), snapshots):
        assert out.tolist() == [rows[i] for i in ids]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_completed_prefill_staging_preserves_each_launch():
    staging = MtpStagingBuffers(2, 8, 2, torch.float32, torch.device("cuda"))
    snapshots = [
        torch.empty((2, 1), device="cuda", dtype=torch.int64) for _ in range(3)
    ]
    stream = torch.cuda.Stream()
    staging.stage_completed_prefills([0], [10])
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        for (idx, ctx), out in zip(((1, 40), (0, 100), (1, 200)), snapshots):
            indices, contexts = staging.stage_completed_prefills([idx], [ctx])
            out[0].copy_(indices)
            out[1].copy_(contexts)
    stream.synchronize()
    assert [out.tolist() for out in snapshots] == [
        [[1], [40]],
        [[0], [100]],
        [[1], [200]],
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_overlapping_token_boundary_patches_preserve_sources():
    staging = MtpStagingBuffers(2, 8, 2, torch.float32, torch.device("cuda"))
    shifted = torch.zeros(3, device="cuda", dtype=torch.int64)
    gpu_src = torch.tensor([101, 202], device="cuda")
    snapshots = [torch.empty_like(shifted) for _ in range(3)]
    stream = torch.cuda.Stream()
    staging.patch_shifted_tokens(shifted, [(0, 1)], gpu_src, [(1, 0)])
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(200_000_000)
        for (host, gpu), out in zip(
            (([(0, 13)], [(1, 0)]), ([(1, 23)], [(2, 1)]), ([(2, 33)], [(0, 0)])),
            snapshots,
        ):
            shifted.zero_()
            staging.patch_shifted_tokens(shifted, host, gpu_src, gpu)
            out.copy_(shifted)
    stream.synchronize()
    assert [out.tolist() for out in snapshots] == [
        [13, 101, 0],
        [0, 23, 202],
        [101, 0, 33],
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int64])
def test_snapshot_replay_uses_current_slots(dtype):
    backing = torch.zeros(12, 3, 8, dtype=dtype, device="cuda")
    state = backing[:, 1]
    state[2].fill_(17)
    state[5].fill_(29)
    sources = torch.tensor([2, 5], dtype=torch.int32, device="cuda")
    targets = torch.tensor([-1, -1], dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        copy_slot_snapshots(state, sources, targets)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        copy_slot_snapshots(state, sources, targets)
    targets.copy_(torch.tensor([7, -1], dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.testing.assert_close(state[7], state[2], rtol=0, atol=0)
    assert state[0].count_nonzero() == 0
    state[2].fill_(41)
    targets.copy_(torch.tensor([8, 9], dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.testing.assert_close(state[8], state[2], rtol=0, atol=0)
    torch.testing.assert_close(state[9], state[5], rtol=0, atol=0)
    assert backing[:, 0].count_nonzero() == 0
    assert backing[:, 2].count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "dtype,width", [(torch.float32, 196608), (torch.bfloat16, 6144), (torch.int64, 8)]
)
@torch.inference_mode()
def test_prefill_snapshot_matches_gather_scatter(dtype, width):
    from types import SimpleNamespace

    from gllm.models.qwen3_5 import Qwen3_5GatedDeltaNet

    backing = torch.randint(0, 100, (9, 2, width), device="cuda").to(dtype)
    conv = backing[:, 0]
    temporal = backing[:, 1]
    sources = torch.tensor([3, 1, 2], device="cuda", dtype=torch.int64)
    targets = torch.tensor([6, 8, 7], device="cuda", dtype=torch.int64)
    expected = backing.clone()
    for view in [expected[:, 0], expected[:, 1]]:
        view.index_copy_(0, targets, view.index_select(0, sources))
    publications = []
    data = SimpleNamespace(
        max_query_len=129,
        memory_manager=SimpleNamespace(ssm_segment=object()),
        get_ssm_snapshot_copy_indices=lambda row_start: (sources, targets),
        mark_ssm_snapshot_writes_enqueued=lambda: publications.append(True),
    )
    Qwen3_5GatedDeltaNet._maybe_snapshot_state(None, data, conv, temporal, row_start=2)
    torch.testing.assert_close(backing, expected, atol=0, rtol=0)
    assert publications == [True]


def _confidence_completion():
    from gllm.speculative.async_state import MtpAsyncCompletion

    calls = []
    owner = MtpAsyncBatchState.__new__(MtpAsyncBatchState)
    owner._busy, owner._slot_generations = [True, False], [1, 0]
    owner._host = [torch.tensor([[2, 10, 11, 90, -1, -1]])]
    owner._confidence_host = [(
        torch.tensor([[0.25, -1., 2.]]),
        torch.tensor([[19, 11, 12, 13]]),
    )]
    row = SimpleNamespace(request_identity=("worker-test", 7, 1))
    event = SimpleNamespace(synchronize=lambda: calls.append("wait"))
    completion = MtpAsyncCompletion(
        owner, 0, (7,), 1, event, generation=1, confidence_rows=(row,),
    )
    return owner, completion, calls


def test_confidence_completion_materializes_once_and_preserves_detached_cache():
    owner, completion, calls = _confidence_completion()
    assert completion.read() == ([2], [[11, 90]])
    expected = ((19,), ((0.25, -1., 2.),), ((11, 12, 13),))
    assert completion.read_confidence() == expected
    ready = completion.confidence_ready_ns
    assert ready is not None and completion.consumed_inputs() == [10]
    assert calls == ["wait"] and owner._busy[0]
    completion.collect()
    # Reuse the same slot for a different generation and overwrite its host data.
    owner._slot_generations[0], owner._busy[0] = 2, True
    owner._confidence_host[0][0].fill_(100)
    owner._confidence_host[0][1].fill_(999)
    assert completion.read_confidence() == expected
    assert completion.confidence_ready_ns == ready and calls == ["wait"]
    with pytest.raises(RuntimeError, match="generation"):
        completion.collect()
    assert owner._busy[0] and owner._slot_generations[0] == 2


def test_confidence_completion_stale_unread_handle_rejects_before_wait():
    owner, completion, calls = _confidence_completion()
    owner._slot_generations[0] = 2
    with pytest.raises(RuntimeError, match="generation"):
        completion.read()
    with pytest.raises(RuntimeError, match="generation"):
        completion.check_pending()
    assert not calls and completion._result is None and owner._busy[0]


def test_confidence_completion_failed_read_does_not_cache_partial_payload():
    owner, completion, calls = _confidence_completion()
    original = owner._confidence_host[0]
    class FailingScores:
        def __getitem__(self, index):
            return self

        def tolist(self):
            raise ValueError("incomplete confidence copy")

    owner._confidence_host[0] = (FailingScores(), original[1])
    with pytest.raises(ValueError, match="incomplete"):
        completion.read()
    assert completion._result is None and completion._inputs is None
    assert completion.confidence_ready_ns is None and owner._busy[0]
    owner._confidence_host[0] = original
    assert completion.collect() == ([2], [[11, 90]])
    assert calls == ["wait", "wait"] and not owner._busy[0]


def test_confidence_completion_disabled_read_keeps_legacy_contract():
    from gllm.speculative.async_state import MtpAsyncCompletion

    calls = []
    owner = SimpleNamespace(
        _host=[torch.tensor([[1, 10, 90, -1, -1, -1]])],
        _release=lambda slot: calls.append(("release", slot)),
    )
    ready = SimpleNamespace(synchronize=lambda: calls.append("wait"))
    completion = MtpAsyncCompletion(owner, 0, (7,), 1, ready)
    assert completion.read_confidence() is None and calls == []
    assert completion.collect() == ([1], [[90]])
    assert calls == ["wait", ("release", 0)]


def _confidence_transport_state(enabled=True):
    state = MtpAsyncBatchState(
        max_batch_size=2, k=3, hidden_size=2,
        hidden_dtype=torch.float32, device=torch.device("cuda"),
        confidence_dtype=torch.bfloat16 if enabled else None,
    )
    state.install(
        (7, 9), torch.tensor([20, 30], device="cuda"),
        torch.tensor([10, 20], device="cuda"), torch.zeros(2, 2, device="cuda"),
    )
    return state


def _publish_confidence_transport(state, *, enabled=True, rows=None, **changes):
    rows = rows if rows is not None else tuple(
        SimpleNamespace(request_identity=("worker-test", seq_id, seq_id))
        for seq_id in state.seq_ids
    )
    args = dict(
        current_x1=state.relay_tokens,
        drafts=torch.tensor([[11, 12, 13], [21, 22, 23]], device="cuda"),
        num_accepted_drafts=torch.tensor([1, 3], device="cuda"),
        next_bonus=torch.tensor([90, 91], device="cuda"),
        next_hidden=torch.zeros(2, 2, device="cuda"),
        producer_stream=torch.cuda.current_stream(),
    )
    if enabled:
        args.update(
            confidence_logits=torch.tensor(
                [[0.25, -1., 2.], [3., 4., 5.]], dtype=torch.bfloat16, device="cuda",
            ),
            # This deliberately aliases live state to test snapshot-before-add.
            # Production wiring must supply actual anchor positions, not ctx.
            confidence_positions=state.context_lens,
            confidence_rows=rows,
        )
    args.update(changes)
    return state.publish(**args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_confidence_transport_copy_event_covers_snapshot_and_full_proposals(monkeypatch):
    state = _confidence_transport_state()
    producer = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(state.copy_stream):
        torch.cuda._sleep(10_000_000)
    original = {name: getattr(torch.Tensor, name) for name in ("cpu", "tolist", "item")}
    def reject_device_read(name):
        def wrapped(tensor, *args, **kwargs):
            if tensor.is_cuda:
                raise AssertionError("confidence transport read a CUDA tensor on host")
            return original[name](tensor, *args, **kwargs)
        return wrapped
    with torch.cuda.stream(producer):
        with monkeypatch.context() as guard:
            for name in original:
                guard.setattr(torch.Tensor, name, reject_device_read(name))
            completion = _publish_confidence_transport(state)
    assert completion.collect() == ([2, 4], [[11, 90], [21, 22, 23, 91]])
    assert completion.read_confidence() == (
        (20, 30), ((0.25, -1., 2.), (3., 4., 5.)),
        ((11, 12, 13), (21, 22, 23)),
    )
    assert completion.event.query()
    assert state.context_lens.tolist() == [22, 34]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_confidence_transport_ring_reuse_does_not_release_new_generation():
    state = _confidence_transport_state()
    first = _publish_confidence_transport(state)
    second = _publish_confidence_transport(state)
    before = state.context_lens.clone()
    generations = tuple(state._slot_generations)
    with pytest.raises(RuntimeError, match="overflow"):
        _publish_confidence_transport(state)
    assert tuple(state._slot_generations) == generations
    torch.testing.assert_close(state.context_lens, before)
    first.collect()
    saved = first.read_confidence()
    third = _publish_confidence_transport(state)
    assert third.slot == first.slot and third.generation == first.generation + 1
    assert first.read_confidence() == saved
    with pytest.raises(RuntimeError, match="generation"):
        first.collect()
    assert state._busy[third.slot]
    second.collect()
    third.collect()
    assert state._busy == [False, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("bad", ["partial", "shape", "identity", "dtype"])
def test_confidence_transport_rejects_invalid_payload_before_slot_mutation(bad):
    state = _confidence_transport_state()
    changes = {}
    if bad == "partial":
        changes["confidence_positions"] = None
    elif bad == "shape":
        changes["confidence_logits"] = torch.zeros(1, 3, dtype=torch.bfloat16, device="cuda")
    elif bad == "identity":
        changes["rows"] = (SimpleNamespace(request_identity=("worker-test", 99, 1)),) * 2
    else:
        changes["confidence_logits"] = torch.zeros(2, 3, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="cohort"):
        _publish_confidence_transport(state, **changes)
    assert state._busy == [False, False] and state._slot_generations == [0, 0]
    assert state._next_slot == 0 and state.context_lens.tolist() == [20, 30]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_confidence_transport_disabled_allocates_no_optional_buffers():
    state = _confidence_transport_state(enabled=False)
    assert state._confidence_device is state._confidence_host is None
    assert state._slot_generations is None
    completion = _publish_confidence_transport(state, enabled=False)
    assert completion.generation is None and completion.confidence_rows == ()
    assert completion.read_confidence() is None
    assert completion.collect() == ([2, 4], [[11, 90], [21, 22, 23, 91]])


def test_confidence_completion_pairs_detached_transport_with_actual_observer():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    class Sequence:
        pass

    seq = Sequence()
    seq.__dict__.update(
        seq_id=7, _cache_epoch=0, raw_prompt_len=18, output_len=16,
        token_ids=[-1] * 80, finish_tokens=[2], ignore_eos=False,
        temperature=0.8, top_k=20, top_p=0.9, repetition_penalty=1.0,
    )
    observer = DSparkConfidenceObserver("worker-test")
    rows = observer.begin_async(
        [seq], 3, sampled=True, sparse=True,
        execution_signature=("draft_eager", None, "verify_eager", None),
    )
    owner, completion, _ = _confidence_completion()
    completion.confidence_rows = rows
    positions, scores, proposals = completion.read_confidence()
    valid, emitted = completion.collect()
    # Both transport buffers can now change independently of this CPU record.
    owner._confidence_host[0][0].fill_(99)
    owner._confidence_host[0][1].fill_(999)
    batch = observer.materialize_async(
        rows, positions, completion.consumed_inputs(), scores,
        [value - 1 for value in valid], proposals, [row[-1] for row in emitted],
        host_materialized_ns=completion.confidence_ready_ns,
    )
    assert observer.drain() == []
    record, = observer.publish_async(batch, committed_seqs=[seq])
    assert record.anchor_pos == 19 and record.anchor_token == 10
    assert record.candidates == (11, 12, 13) and record.accepted_drafts == 1
    assert record.bonus_token == 90 and record.remaining_tokens == 14
    assert record.confidence_logits == (0.25, -1., 2.)


def _finalizable_confidence_completion():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    class Sequence:
        pass

    seq = Sequence()
    seq.__dict__.update(
        seq_id=7, _cache_epoch=0, raw_prompt_len=18, output_len=16,
        token_ids=[-1] * 80, finish_tokens=[2], ignore_eos=False,
        temperature=0.8, top_k=20, top_p=0.9, repetition_penalty=1.0,
    )
    observer = DSparkConfidenceObserver("worker-test")
    owner, completion, calls = _confidence_completion()
    completion.confidence_rows = observer.begin_async(
        [seq], 3, sampled=True, sparse=True,
        execution_signature=("draft_graph", 4, "verify_graph", 4),
    )
    return owner, completion, calls, observer, seq


def test_confidence_completion_finalize_requires_collect_and_does_not_publish():
    owner, completion, calls, observer, seq = _finalizable_confidence_completion()
    completion._start_confidence_finalize()
    completion.read_confidence()  # grammar may read early without retiring a slot
    with pytest.raises(RuntimeError, match="unique successful finalize"):
        completion._finish_confidence_finalize()
    assert owner._busy[0] and observer.drain() == []
    completion.collect()
    completion._finish_confidence_finalize()
    assert not owner._busy[0] and calls == ["wait"]
    assert completion.confidence_batch.records[0].published_ns is None
    assert observer.drain() == []
    published = completion.publish_confidence(committed_seqs=[seq])
    assert len(published) == 1 and published[0].candidates == (11, 12, 13)


def test_confidence_completion_finalize_reentry_keeps_new_slot_generation_owned():
    owner, completion, calls, observer, seq = _finalizable_confidence_completion()
    completion._start_confidence_finalize()
    with pytest.raises(RuntimeError, match="finalized twice"):
        completion._start_confidence_finalize()
    assert calls == []
    completion.collect()
    completion._finish_confidence_finalize()
    owner._slot_generations[0], owner._busy[0] = 2, True
    with pytest.raises(RuntimeError, match="finalized twice"):
        completion._start_confidence_finalize()
    assert owner._busy[0] and owner._slot_generations[0] == 2
    assert calls == ["wait"] and observer.drain() == []


def test_confidence_completion_discard_is_once_before_materialization():
    owner, completion, calls, observer, seq = _finalizable_confidence_completion()
    completion.discard_confidence()
    completion.discard_confidence()
    assert observer.stale_records == 1 and observer.drain() == []
    assert owner._busy[0] and calls == []  # no unsafe GPU slot release/wait
    with pytest.raises(RuntimeError, match="discarded"):
        completion._start_confidence_finalize()
    completion.collect()  # ordinary transport cleanup remains a separate action
    assert not owner._busy[0]


def test_confidence_completion_publication_requires_finished_finalize():
    _, completion, _, observer, seq = _finalizable_confidence_completion()
    completion._start_confidence_finalize()
    completion.collect()
    with pytest.raises(RuntimeError, match="successful finalize"):
        completion.publish_confidence(committed_seqs=[seq])
    assert observer.drain() == []
    completion._finish_confidence_finalize()
    completion.publish_confidence(committed_seqs=[seq])
    with pytest.raises(RuntimeError, match="settled twice"):
        completion.publish_confidence(committed_seqs=[seq])
    assert len(observer.drain()) == 1


def test_confidence_completion_discard_staged_batch_prevents_late_publication():
    _, completion, _, observer, seq = _finalizable_confidence_completion()
    completion._start_confidence_finalize()
    completion.collect()
    completion._finish_confidence_finalize()
    completion.discard_confidence()
    completion.discard_confidence()
    assert completion.confidence_batch.finalized
    assert observer.stale_records == 1 and observer.drain() == []
    with pytest.raises(RuntimeError, match="settled twice"):
        completion.publish_confidence(committed_seqs=[seq])


def test_confidence_completion_failed_materialization_keeps_history_empty():
    owner, completion, _, observer, seq = _finalizable_confidence_completion()
    owner._confidence_host[0] = (
        owner._confidence_host[0][0], torch.tensor([[19, 11, 12]]),
    )
    completion._start_confidence_finalize()
    completion.collect()
    with pytest.raises(ValueError, match="position/acceptance"):
        completion._finish_confidence_finalize()
    completion.discard_confidence()
    assert completion.confidence_batch is None
    assert observer.stale_records == 1 and observer.drain() == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("startup_configured", [False, True])
@pytest.mark.parametrize("k", [3, 7])
@pytest.mark.parametrize("uses_mrope", [False, True])
def test_dspark_verify_graph_variable_length_real_replay_metadata(monkeypatch, k, uses_mrope, startup_configured, tmp_path):
    """Real CUDA capture/prep/InputData; target and KV bodies are synthetic.

    GDN tables/resume columns are checked, but this does not execute the GDN
    recurrence or acceptance/commit kernels. Explicit Target calls keep the
    public variable-width execution gate closed.
    """
    from gllm.runtime.input_data import InputData
    from gllm.runtime.forward_metadata import ForwardMetadataPlan
    import gllm.speculative.mtp as module

    monkeypatch.setattr(module, "get_local_rank", lambda: 1)
    runner = MtpMixin()
    manager = SimpleNamespace(
        page_size=16, use_mla=False, use_recurrent_state=True, use_ssm_cache=True,
        speculative_num_draft_tokens=k, ssm_segment=object(),
        recurrent_segment=object(), dummy_page=0)
    data = InputData(True, manager, 64, max_running_seqs=4)
    prep = MtpGpuPrep(max_bs=4, page_tables=data.page_tables, bt_width=k + 1, page_size=16,
                      uses_mrope=uses_mrope, device=torch.device("cuda"))
    runner.input_data, runner.memory_manager = data, manager
    runner.speculative_num_draft_tokens = k
    runner.dspark_enabled = runner._mtp_verify_graph = True
    runner._dspark_drafter = object()
    runner.capture_sizes, runner.max_num_batched_tokens = [4, 2, 1], 32
    runner._verify_size_to_graph = {}
    runner.page_size, runner.use_mm, runner.uses_mrope = 16, False, uses_mrope
    runner.embedding_cache = {}
    runner.output_hidden_states = torch.zeros((64, 2), device="cuda")
    kv_probe = torch.full((64,), -1, dtype=torch.int64, device="cuda")
    runner.model = SimpleNamespace(logits_from_hidden=lambda hidden: hidden.clone())
    epoch = [0]

    def stage(rows, contexts, anchors, bucket):
        epoch[0] += 1
        prep.push_meta(rows, bucket, epoch=epoch[0], ctx_lens=contexts,
                       x1=anchors, dummy_page=0,
                       mrope_deltas=[3 * s.seq_id for s in rows] if uses_mrope else None)
        return prep

    def prepare_capture(seqs):
        width = seqs[0].to_compute_token_num
        drafts = torch.ones((len(seqs), width - 1), dtype=torch.int64, device="cuda")
        stage(seqs, [s.computed_token_num for s in seqs], [1] * len(seqs), len(seqs))
        ForwardMetadataPlan.uniform_gpu(
            num_rows=len(seqs), qlen=width, is_mtp_verify=True).materialize(
                data, prep.verify_materializer(seqs=seqs, drafts_gpu=drafts))
    # Use production GPU materialization for capture as well; this fixture
    # does not validate the separate ordinary CPU metadata builder.
    data.cal_and_set_input = prepare_capture

    def forward():
        plan = data.forward_metadata_plan
        count, width = plan.num_tokens, plan.max_query_len
        runner.output_hidden_states[:count, 0].copy_(
            data.tokens[:count] + data.positions[:count] + data.slot_mapping[:count])
        runner.output_hidden_states[:count, 1].copy_(
            (data.recurrent_state_slot_per_seq[:plan.batch_size] +
             100 * data.ssm_num_accepted[:plan.batch_size]).repeat_interleave(width))
    runner.forward = forward
    runner._capture_verify_head_kv = lambda bucket, qlen: kv_probe[:bucket * qlen].copy_(
        data.tokens[:bucket * qlen])
    runner._mtp_gpu_prep_batch = stage

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    if startup_configured:
        from gllm.runtime import cuda_graph as graph_module
        runner.mtp_enabled = True
        runner.config = SimpleNamespace(disable_cuda_graph=False, overlap_scheduling=False,
            piecewise_cuda_graph=False, tp_size=1, pp_size=1, dp_size=1)
        manager.segment = None  # synthetic startup; no cache arena allocated
        monkeypatch.setattr(type(runner), "_dspark_verify_graph_lengths_factory",
            staticmethod(lambda owner: tuple(sorted({1, min(3, k), k}))))
        runner._init_dspark_verify_graph_lengths()
        runner._full_cuda_graph_on = runner._mtp_draft_graph = False
        runner._piecewise_runner = None
        runner._mtp_gpu_prep = None  # Draft capture is outside this metadata probe.
        runner.profile_run = lambda stream: None  # model profiling is not evaluated
        monkeypatch.setattr(graph_module, "get_local_rank", lambda: 1)
        monkeypatch.setattr(graph_module, "is_dp_attn", lambda: False)
        graph_module.CudaGraphMixin.capture_graph(runner, stream=stream)
    else:
        runner._capture_verify_graphs(
            torch.cuda.graph_pool_handle(), stream,
            verify_lengths=tuple(sorted({1, min(3, k), k})))
    torch.cuda.current_stream().wait_stream(stream)
    addresses = {name: getattr(data, name).data_ptr() for name in
                 ("tokens", "positions", "slot_mapping", "ssm_block_table_2d")}
    graph_ids = {key: id(graph) for key, graph in runner._dspark_verify_graphs.items()}
    if startup_configured:
        records = runner._dspark_verify_capture_memory
        assert {(b, length) for b, length, _, _ in records} == set(graph_ids)
        assert all(len(before) == len(after) == 4
                   and all(type(value) is int and value >= 0 for value in (*before, *after))
                   for _, _, before, after in records)
        import json
        (tmp_path / "verify-graph-memory.json").write_text(json.dumps({
            "k": k, "uses_mrope": uses_mrope,
            "scope": "synthetic graph pool observations; no model arena capacity guarantee",
            "shapes": [{"bucket": b, "verify_length": length,
                        "before": before, "after": after}
                       for b, length, before, after in records],
        }) + "\n")
    seqs = []
    for sid in (1, 2, 3):
        seq = GenerationSequence(sid, [5] * 48, [], output_len=32)
        seq.page_table = [sid * 4 + j for j in range(4)]
        seq.ssm_block_table = [sid * 10 + j for j in range(k + 1)]
        seq.ssm_num_accepted = sid
        seqs.append(seq)

    for turn, (length, order, contexts) in enumerate((
        (1, (0, 1, 2), (14, 30, 46)),
        (k, (2,), (31,)),
        (min(3, k), (2, 0, 1), (47, 15, 32)),
        (1, (1, 0), (16, 30)),
    )):
        rows = [seqs[index] for index in order]
        nd = len(rows)
        anchors = [20 + turn + s.seq_id for s in rows]
        drafts = [[40 + turn + j for j in range(length)] for _ in rows]
        runner._drafts_gpu = torch.tensor(drafts, device="cuda", dtype=torch.int64)
        observed = [SimpleNamespace(execution_signature=()) for _ in rows]
        result = runner._mtp_verify_target(
            rows, list(contexts), anchors, anchors, drafts, nd, length, [], False,
            confidence_rows=observed)
        torch.cuda.synchronize()
        bucket = min(b for b, width in graph_ids if width == length and b >= nd)
        expected_tokens = [value for anchor, tail in zip(anchors, drafts)
                           for value in [anchor, *tail]]
        positions = [ctx + j for ctx in contexts for j in range(length + 1)]
        slots = [seq.page_table[pos // 16] * 16 + pos % 16
                 for seq, ctx in zip(rows, contexts) for pos in range(ctx, ctx + length + 1)]
        expected = torch.tensor([
            [token + pos + slot, seq.ssm_block_table[0] + 100 * seq.ssm_num_accepted]
            for seq, tokens, ctx in zip(rows, [[a, *d] for a, d in zip(anchors, drafts)], contexts)
            for token, pos, slot in zip(tokens, range(ctx, ctx + length + 1),
                [seq.page_table[p // 16] * 16 + p % 16 for p in range(ctx, ctx + length + 1)])
        ], dtype=torch.float32)
        assert torch.equal(result.hidden.cpu(), expected)
        assert torch.equal(result.logits.cpu(), expected)
        assert data.tokens[:nd * (length + 1)].tolist() == expected_tokens
        assert data.positions[:nd * (length + 1)].tolist() == positions
        assert data.slot_mapping[:nd * (length + 1)].tolist() == slots
        assert data.query_start_loc[:bucket + 1].tolist() == [j * (length + 1) for j in range(bucket + 1)]
        assert data.ssm_block_table_2d[:nd].tolist() == [s.ssm_block_table for s in rows]
        assert data.ssm_num_accepted[:nd].tolist() == [s.ssm_num_accepted for s in rows]
        assert kv_probe[:nd * (length + 1)].tolist() == expected_tokens
        if bucket > nd:
            assert torch.all(data.tokens[nd * (length + 1):bucket * (length + 1)] == 1)
            assert torch.all(data.block_table[nd:bucket] == 0)
            assert torch.all(data.ssm_block_table_2d[nd:bucket] == 0)
        if uses_mrope:
            expected_mrope = [pos + 3 * seq.seq_id for seq, ctx in zip(rows, contexts)
                              for pos in range(ctx, ctx + length + 1)]
            assert data.mrope_positions[:, :len(expected_mrope)].tolist() == [expected_mrope] * 3
        assert all(row.execution_signature == ("verify_graph", bucket, nd * (length + 1), 0)
                   for row in observed)
        assert {name: getattr(data, name).data_ptr() for name in addresses} == addresses
        assert {key: id(graph) for key, graph in runner._dspark_verify_graphs.items()} == graph_ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_staged_rows_feed_the_per_row_block_table():
    """DSpark reads ``x1`` / context / block table from the staged rows."""
    prep = MtpGpuPrep(
        max_bs=4,
        page_tables=DevicePageTables(8, 6, torch.device("cuda")),
        bt_width=0,
        page_size=16,
        uses_mrope=False,
        device=torch.device("cuda"),
    )
    block_table = prep.enable_block_table()
    seqs = [
        SimpleNamespace(seq_id=1, page_table=[5, 6, 7], ssm_num_accepted=1,
                        ssm_block_table=None, recurrent_state_slot=None),
        SimpleNamespace(seq_id=2, page_table=[9], ssm_num_accepted=1,
                        ssm_block_table=None, recurrent_state_slot=None),
    ]
    prep.push_meta(seqs, 4, epoch=1, ctx_lens=[40, 3], x1=[11, 12], dummy_page=99)
    torch.cuda.synchronize()
    assert prep.x1_gpu(4).tolist() == [11, 12, 1, 1]
    assert prep.ctx_gpu(4).tolist() == [40, 3, 1, 1]
    assert block_table[:4].tolist() == [
        [5, 6, 7, 0, 0, 0],
        [9, 0, 0, 0, 0, 0],
        [99, 0, 0, 0, 0, 0],
        [99, 0, 0, 0, 0, 0],
    ]
    # Growth reaches the table on the next step.
    seqs[1].page_table.append(4)
    prep.push_meta(seqs, 2, epoch=2, ctx_lens=[41, 17], x1=[13, 14], dummy_page=99)
    torch.cuda.synchronize()
    assert block_table[1].tolist() == [9, 4, 0, 0, 0, 0]
