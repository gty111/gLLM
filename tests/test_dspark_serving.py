"""DSpark serving behavior: backends, request defaults, and which batches
speculate versus decode without speculation."""

from types import SimpleNamespace

import pytest
import torch

from gllm.engine.llm import LLM
from gllm.runtime.config import EngineConfig
from gllm.runtime.id_allocator import IDAllocator


def _dspark_config(**overrides):
    values = dict(
        model_path="/tmp/target", speculative_backend="dspark",
        dspark_model_path="/tmp/draft", maxd=1, maxp=16,
        overlap_scheduling=False, enable_prefix_caching=False,
        disable_cuda_graph=True, piecewise_cuda_graph=False,
        attention_backend="flashinfer",
    )
    values.update(overrides)
    return EngineConfig(**values)


@pytest.mark.parametrize("backend", ["fa3", "flashinfer", "fa4"])
def test_dspark_accepts_explicit_validated_backends(backend):
    assert _dspark_config(attention_backend=backend).attention_backend == backend


def _llm(speculative_backend, temperature=1.0, top_k=20, repetition_penalty=None):
    llm = LLM.__new__(LLM)
    llm.config = SimpleNamespace(speculative_backend=speculative_backend)
    llm.generation_config = SimpleNamespace(
        temperature=temperature, top_p=0.95, top_k=top_k, repetition_penalty=repetition_penalty
    )
    llm.model_max_length = 1024
    llm.finish_tokens = [2]
    llm.id_allocator = IDAllocator(0, 99)
    return llm


def test_dspark_keeps_checkpoint_sampling_defaults():
    seq = _llm("dspark", repetition_penalty=1.05).allocate_seq([1, 2, 3], output_len=8)
    assert (seq.temperature, seq.top_k, seq.repetition_penalty) == (1.0, 20, 1.05)


@pytest.mark.parametrize("seqs,expected", [
    ([dict(temperature=0, top_k=20)], True),
    ([dict(temperature=0, top_k=20), dict(temperature=0.7, top_k=20)], True),
    ([dict(temperature=1.0, top_k=-1)], True),
    ([dict(temperature=0, top_k=20, logprobs_enabled=True)], False),
])
def test_dspark_speculates_sampled_batches(seqs, expected):
    """Sampled rows use rejection sampling; only logprobs skip speculation."""
    from gllm.speculative.mtp import MtpMixin

    batch = [SimpleNamespace(**{"logprobs_enabled": False, **seq}) for seq in seqs]
    assert MtpMixin.mtp_sampling_compatible(batch) is expected


def _confidence_seq(seq_id, position=1):
    class Sequence:
        pass

    seq = Sequence()
    seq.__dict__.update(
        seq_id=seq_id, token_ids=[4] * position + [5],
        raw_prompt_len=position, output_len=2, finish_tokens=[2],
        ignore_eos=False, _cache_epoch=0, temperature=0.8,
        top_k=20, top_p=0.9, repetition_penalty=1.0,
    )
    return seq


def _complete_confidence(observer, seqs, accepted=None):
    counts = accepted if accepted is not None else [0] * len(seqs)
    rows = observer.begin(
        seqs, [len(s.token_ids) - 1 for s in seqs],
        [s.token_ids[-1] for s in seqs], 3, sampled=True, sparse=True,
    )
    scores = [[0.2, 0.4, -0.1] for _ in seqs]
    observer.complete(rows, scores, counts, [[5, 6, 7] for _ in seqs], [9] * len(seqs))
    return rows, scores


def test_dspark_confidence_records_align_identity_positions_and_raw_acceptance():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seqs = [_confidence_seq(5, 1), _confidence_seq(2, 8), _confidence_seq(9, 3)]
    _, scores = _complete_confidence(observer, seqs, [0, 1, 3])
    records = observer.drain()
    scores[0][0] = 100
    assert [r.request_identity[1] for r in records] == [5, 2, 9]
    assert [r.anchor_pos for r in records] == [1, 8, 3]
    assert [r.accepted_drafts for r in records] == [0, 1, 3]
    assert [r.conditional_labels for r in records] == [(0, None, None), (1, 0, None), (1, 1, 1)]
    assert records[1].prefix_labels == (1, 0, 0)
    assert records[2].remaining_tokens == 1  # raw A is not the publication budget
    assert records[0].confidence_logits == (0.2, 0.4, -0.1)
    assert all(r.candidate_indices == (0, 1, 2) and r.round_id == 1 for r in records)
    assert all(r.completed_ns >= r.started_ns for r in records)


@pytest.mark.parametrize("change", ["epoch", "sampling", "gap", "release"])
def test_dspark_confidence_history_requires_same_epoch_sampling_and_continuity(change):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(3)
    _complete_confidence(observer, [seq], [1])
    first = observer.drain()[0]
    seq.token_ids.extend([5, 9])  # expected next anchor position: 1+1+1
    if change == "epoch":
        seq._cache_epoch += 1
    elif change == "sampling":
        seq.top_p = 0.8
    elif change == "gap":
        seq.token_ids.append(9)  # an intervening ordinary decode
    else:
        observer.forget(seq)
    _complete_confidence(observer, [seq])
    second = observer.drain()[0]
    assert second.previous_round_id is None
    assert second.request_identity == first.request_identity
    assert second.round_id == 2


def test_dspark_confidence_history_links_only_completed_rounds():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(3)
    first = observer.begin([seq], [1], [5], 3, sampled=True, sparse=True)
    # A later begin must not use the still-incomplete first row as history.
    second = observer.begin([seq], [2], [9], 3, sampled=True, sparse=True)
    assert second[0].previous_round_id is None
    observer.complete(first, [[0., 0., 0.]], [0], [[5, 6, 7]], [9])
    seq.token_ids.append(9)
    third = observer.begin([seq], [2], [9], 3, sampled=True, sparse=True)
    assert third[0].previous_round_id == 1


def test_dspark_confidence_reused_id_and_old_release_keep_new_request_independent():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    old = _confidence_seq(4)
    _complete_confidence(observer, [old])
    previous = observer.drain()[0]
    observer.forget(old)
    new = _confidence_seq(4)
    _complete_confidence(observer, [new])
    current = observer.drain()[0]
    observer.forget(old)
    new.token_ids.append(9)
    _complete_confidence(observer, [new])
    following = observer.drain()[0]
    assert previous.request_identity != current.request_identity
    assert current.previous_round_id is None
    assert following.previous_round_id == current.round_id
    assert observer.active_requests == 1


@pytest.mark.parametrize("change", ["release", "epoch"])
def test_dspark_confidence_stale_completion_is_not_published(change):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(1)
    rows = observer.begin([seq], [1], [5], 3, sampled=True, sparse=True)
    if change == "release":
        observer.forget(seq)
    else:
        seq._cache_epoch += 1
    observer.complete(rows, [[0., 0., 0.]], [3], [[5, 6, 7]], [9])
    assert observer.drain() == []
    assert observer.stale_records == 1


def test_dspark_confidence_capacity_and_weak_ownership_are_bounded():
    import gc
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test", capacity=2)
    seq = _confidence_seq(1)
    for _ in range(3):
        _complete_confidence(observer, [seq])
        seq.token_ids.append(9)
    assert [row.round_id for row in observer.drain()] == [2, 3]
    assert observer.dropped_records == 1
    del seq
    gc.collect()
    assert observer.active_requests == 0


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_dspark_confidence_rejects_invalid_capacity(capacity):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    with pytest.raises(ValueError, match="capacity"):
        DSparkConfidenceObserver("worker-test", capacity=capacity)


@pytest.mark.parametrize("unsupported", ["overlap", "graph", "piecewise", "async", "mixed", "gpu_anchor", "mtp"])
def test_dspark_confidence_requires_explicit_strict_eager(unsupported):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    config = SimpleNamespace(overlap_scheduling=False, disable_cuda_graph=True, piecewise_cuda_graph=False)
    runner = SimpleNamespace(config=config, dspark_enabled=True, _dspark_drafter=object())
    DSparkConfidenceObserver.check_runner(runner)
    if unsupported == "overlap":
        config.overlap_scheduling = True
    elif unsupported == "graph":
        config.disable_cuda_graph = False
    elif unsupported == "piecewise":
        config.piecewise_cuda_graph = True
    elif unsupported == "async":
        runner._mtp_async_publish = True
    elif unsupported == "mtp":
        runner.dspark_enabled = False
    with pytest.raises(ValueError, match="strict synchronous Eager"):
        DSparkConfidenceObserver.check_runner(
            runner, mixed=unsupported == "mixed", gpu_anchor=unsupported == "gpu_anchor"
        )


def test_dspark_confidence_completion_is_once_and_nonfinite_is_not_history():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(1)
    rows = observer.begin([seq], [1], [5], 3, sampled=True, sparse=True)
    observer.complete(rows, [[float("nan"), 0., 0.]], [1], [[5, 6, 7]], [9])
    with pytest.raises(RuntimeError, match="twice"):
        observer.complete(rows, [[0., 0., 0.]], [0], [[5, 6, 7]], [9])
    assert not observer.drain()[0].finite
    assert observer.invalid_records == 1
    seq.token_ids.extend([5, 9])
    assert observer.begin([seq], [3], [9], 3, sampled=True, sparse=True)[0].previous_round_id is None


def test_dspark_confidence_runner_free_invalidates_history_without_changing_release():
    from gllm.runtime.model_runner import ModelRunner
    from gllm.runtime.sequence import GenerationSequence
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = GenerationSequence(1, [4, 5], [2], output_len=16,
                             temperature=0.8, top_k=20, top_p=0.9)
    _complete_confidence(observer, [seq])
    first = observer.drain()[0]
    freed = []
    runner = SimpleNamespace(
        _dspark_confidence_observer=observer, _mtp_relay={1: object()}, use_mm=False,
        memory_manager=SimpleNamespace(free=lambda item: freed.append(item)),
    )
    ModelRunner.free(runner, seq)
    assert freed == [seq] and not runner._mtp_relay
    assert observer.active_requests == 0
    seq.preempt()
    _complete_confidence(observer, [seq])
    second = observer.drain()[0]
    assert second.request_identity == first.request_identity
    assert second.cache_epoch == first.cache_epoch + 1
    assert second.previous_round_id is None and second.round_id == 2


@pytest.mark.parametrize("temperature,top_k,sampled,peer,expected", [
    (.6, 1, False, None, False),
    (0., 20, False, None, False),
    (1e-6, -1, True, None, False),
    (1e-5, 20, True, None, False),
    (1.+5e-6, 20, True, None, False),
    (.6, 20, True, None, True),
    (.6, 1, True, (1., 20), True),
    (1.+5e-6, 20, True, (.6, 20), True),
])
def test_dspark_confidence_signature_matches_effective_temperature_gate(
    temperature, top_k, sampled, peer, expected,
):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    seq = _confidence_seq(1)
    seq.temperature, seq.top_k = temperature, top_k
    seqs = [seq]
    if peer is not None:
        other = _confidence_seq(2)
        other.temperature, other.top_k = peer
        seqs.append(other)
    observer = DSparkConfidenceObserver("worker-test")
    rows = observer.begin(
        seqs, [1] * len(seqs), [5] * len(seqs), 3,
        sampled=sampled, sparse=all(s.top_k > 0 for s in seqs),
    )
    # This is the effective Target scaling gate, not the requested temperature.
    # An entirely greedy batch bypasses scaling even at temperature 0.6.
    assert all(row.sampling_signature[6] is expected for row in rows)
def _async_confidence_rows(observer, seqs):
    return observer.begin_async(
        seqs, 3, sampled=True, sparse=True,
        execution_signature=("draft_sparse", 4, "verify", 4),
    )


def _async_confidence_batch(observer, rows, *, positions=None, counts=None, scores=None):
    import time

    n = len(rows)
    return observer.materialize_async(
        rows, positions if positions is not None else [1] * n, [5] * n,
        scores if scores is not None else [[0.25, -1.0, 2.0] for _ in rows],
        counts if counts is not None else [1] * n,
        [[11, 12, 13] for _ in rows], [90] * n,
        host_materialized_ns=time.perf_counter_ns(),
    )


def test_dspark_confidence_async_materialization_is_not_history_publication():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seqs = [_confidence_seq(i, position) for i, position in enumerate([1, 5, 10])]
    rows = _async_confidence_rows(observer, seqs)
    # CPU placeholders must not supply the recorded GPU anchor or budget.
    for seq in seqs:
        seq.token_ids.extend([-1] * 24)
    scores = [[0.25, -1., 2.] for _ in rows]
    batch = _async_confidence_batch(
        observer, rows, positions=[1, 5, 10], counts=[0, 1, 3], scores=scores,
    )
    scores[0][0] = 100
    assert observer.drain() == []
    assert all(row.state.latest is None for row in rows)
    assert [record.remaining_tokens for record in batch.records] == [1, 1, 1]
    assert [record.conditional_labels for record in batch.records] == [
        (0, None, None), (1, 0, None), (1, 1, 1),
    ]
    assert batch.records[0].confidence_logits == (0.25, -1., 2.)
    published = observer.publish_async(batch, committed_seqs=seqs)
    assert len(published) == 3
    assert all(record.published_ns >= record.completed_ns >= record.started_ns for record in published)
    assert observer.drain() == list(published)
    with pytest.raises(RuntimeError, match="twice"):
        observer.publish_async(batch, committed_seqs=seqs)


def test_dspark_confidence_async_freezes_history_before_later_publication():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(1)
    first_rows = _async_confidence_rows(observer, [seq])
    first = _async_confidence_batch(observer, first_rows)
    second_rows = _async_confidence_rows(observer, [seq])
    assert second_rows[0].previous_round_id is None
    observer.publish_async(first, committed_seqs=[seq])
    # Publishing round1 after launch2 cannot retroactively change launch2.
    assert second_rows[0].previous_round_id is None
    third_rows = _async_confidence_rows(observer, [seq])
    third = _async_confidence_batch(observer, third_rows, positions=[4])
    record = third.records[0]
    assert record.history_round_id_at_launch == 1
    assert record.history_age_rounds == 2
    assert record.previous_round_id is None  # multi-round continuity not assumed
    assert len(observer.drain()) == 1
    observer.discard_async(third)
    assert first_rows[0].state.latest.round_id == 1
    with pytest.raises(RuntimeError, match="twice"):
        observer.publish_async(third, committed_seqs=[seq])


@pytest.mark.parametrize("change", ["epoch", "release", "retire", "skip", "failure"])
def test_dspark_confidence_async_invalid_rows_do_not_publish(change):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(1)
    rows = _async_confidence_rows(observer, [seq])
    batch = _async_confidence_batch(observer, rows)
    if change == "epoch":
        seq._cache_epoch += 1
    elif change == "release":
        observer.forget(seq)
    elif change == "retire":
        seq._overlap_freed = True
    if change == "failure":
        observer.discard_async(batch)
    else:
        assert observer.publish_async(
            batch, committed_seqs=[] if change == "skip" else [seq],
        ) == ()
    assert observer.drain() == []
    assert rows[0].state.latest is None
    assert observer.stale_records == 1


def test_dspark_confidence_async_reused_id_and_partial_commit_keep_peers_independent():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    old, peer = _confidence_seq(1), _confidence_seq(2)
    rows = _async_confidence_rows(observer, [old, peer])
    batch = _async_confidence_batch(observer, rows)
    new = _confidence_seq(1)
    new_rows = _async_confidence_rows(observer, [new])
    with pytest.raises(ValueError, match="match"):
        observer.publish_async(batch, committed_seqs=[new, peer])
    assert not batch.finalized and observer.drain() == []
    observer.forget(old)
    published = observer.publish_async(batch, committed_seqs=[peer])
    assert [record.request_identity[1] for record in published] == [2]
    assert new_rows[0].request_identity != rows[0].request_identity
    assert new_rows[0].state.latest is None
    assert rows[0].state.latest is None


@pytest.mark.parametrize("bad", ["shape", "count", "position", "clock", "foreign"])
def test_dspark_confidence_async_rejects_payload_before_consuming_rows(bad):
    import time
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    rows = _async_confidence_rows(observer, [_confidence_seq(1)])
    args = dict(
        positions=[1], anchors=[5], scores=[[0., 0., 0.]], accepted=[1],
        candidates=[[11, 12, 13]], bonus=[90],
        host_materialized_ns=time.perf_counter_ns(),
    )
    if bad == "shape":
        args["scores"] = [[0., 0.]]
    elif bad == "count":
        args["accepted"] = [4]
    elif bad == "position":
        args["positions"] = [-1]
    elif bad == "clock":
        args["host_materialized_ns"] = rows[0].started_ns - 1
    selected = DSparkConfidenceObserver("other-worker") if bad == "foreign" else observer
    with pytest.raises(ValueError):
        selected.materialize_async(rows, **args)
    assert not rows[0].consumed
    batch = _async_confidence_batch(observer, rows)
    with pytest.raises(RuntimeError, match="twice"):
        _async_confidence_batch(observer, rows)
    observer.discard_async(batch)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_dspark_confidence_async_nonfinite_is_raw_record_without_history(value):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(1)
    rows = _async_confidence_rows(observer, [seq])
    batch = _async_confidence_batch(observer, rows, scores=[[value, 0., 1.]])
    assert observer.publish_async(batch, committed_seqs=[seq]) == ()
    assert not observer.drain()[0].finite
    assert observer.invalid_records == 1 and rows[0].state.latest is None


def test_dspark_confidence_async_does_not_promote_uncommitted_eager_history():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(1)
    _complete_confidence(observer, [seq])
    assert observer.drain()[0].published_ns is None
    assert _async_confidence_rows(observer, [seq])[0].previous_round_id is None


def test_dspark_confidence_async_tickets_do_not_retain_request_owners():
    import gc
    import weakref
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(1)
    ref = weakref.ref(seq)
    rows = _async_confidence_rows(observer, [seq])
    batch = _async_confidence_batch(observer, rows)
    del seq
    gc.collect()
    assert ref() is None and observer.active_requests == 0
    assert observer.publish_async(batch, committed_seqs=[]) == ()
    assert observer.drain() == []


def test_dspark_confidence_async_adjacent_round_pairing_uses_actual_positions():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(1)
    first = _async_confidence_batch(observer, _async_confidence_rows(observer, [seq]))
    observer.publish_async(first, committed_seqs=[seq])
    second = _async_confidence_batch(
        observer, _async_confidence_rows(observer, [seq]), positions=[3],
    )
    assert second.records[0].history_age_rounds == 1
    assert second.records[0].previous_round_id == 1


def test_dspark_confidence_async_cannot_bypass_deferred_publication_with_eager_complete():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("worker-test")
    seq = _confidence_seq(1)
    rows = _async_confidence_rows(observer, [seq])
    with pytest.raises(ValueError, match="deferred"):
        observer.complete(rows, [[0., 0., 0.]], [1], [[11, 12, 13]], [90])
    assert not rows[0].consumed and observer.drain() == []
    batch = _async_confidence_batch(observer, rows)
    assert len(observer.publish_async(batch, committed_seqs=[seq])) == 1


def _confidence_startup_runner():
    import torch
    from gllm.speculative.mtp import MtpMixin

    class Runner(MtpMixin):
        pass

    runner = Runner()
    draft = SimpleNamespace(confidence_head=SimpleNamespace(
        proj=SimpleNamespace(weight=torch.ones((1, 6), dtype=torch.float32))))
    runner._dspark_drafter = SimpleNamespace(draft=draft, num_draft_tokens=3)
    runner.dspark_enabled = runner.mtp_enabled = True
    runner.speculative_num_draft_tokens = 3
    runner.max_running_seqs = 4
    runner.memory_manager = SimpleNamespace(segment=None)
    runner._mtp_async_state = None
    runner._dspark_confidence_observer = None
    runner._verify_size_to_graph = {}
    runner.output_hidden_states = torch.empty((16, 8))
    return runner


def test_dspark_confidence_startup_disabled_never_allocates(monkeypatch):
    import torch
    from gllm.speculative import mtp

    runner = _confidence_startup_runner()
    def unexpected(*args, **kwargs):
        raise AssertionError("disabled observation allocated optional storage")
    monkeypatch.setattr(mtp, "MtpAsyncBatchState", unexpected)
    monkeypatch.setattr(torch, "empty", unexpected)
    runner._init_dspark_confidence_observation()
    assert runner._dspark_confidence_startup_frozen
    assert runner._dspark_confidence_observer is None
    assert runner._mtp_async_state is None
    assert not hasattr(runner, "_dspark_confidence_scratch")
    assert not hasattr(runner, "_dspark_confidence_positions")


@pytest.mark.parametrize("invalid", [
    "not_dspark", "not_speculative", "missing_drafter", "width", "arena",
    "transport", "verify_graph", "draft_graph", "sampled_graph", "observer",
])
def test_dspark_confidence_startup_rejects_late_or_invalid_state(monkeypatch, invalid):
    import torch

    runner = _confidence_startup_runner()
    calls = []
    type(runner)._dspark_confidence_observer_factory = staticmethod(lambda owner: calls.append(owner))
    if invalid == "not_dspark":
        runner.dspark_enabled = False
    elif invalid == "not_speculative":
        runner.mtp_enabled = False
    elif invalid == "missing_drafter":
        runner._dspark_drafter = None
    elif invalid == "width":
        runner.speculative_num_draft_tokens = 2
    elif invalid == "arena":
        runner.memory_manager.segment = object()
    elif invalid == "transport":
        runner._mtp_async_state = object()
    elif invalid == "verify_graph":
        runner._verify_size_to_graph = {1: object()}
    elif invalid == "draft_graph":
        runner._dspark_draft_graphs = {1: object()}
    elif invalid == "sampled_graph":
        runner._dspark_sampled_graphs = {1: object()}
    else:
        runner._dspark_confidence_observer = object()
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid startup allocated buffers")
    monkeypatch.setattr(torch, "empty", unexpected)
    with pytest.raises(ValueError, match="before arena and capture"):
        runner._init_dspark_confidence_observation()
    assert not calls and runner._dspark_confidence_startup_frozen


@pytest.mark.parametrize("factory", [17, lambda owner: object()])
def test_dspark_confidence_startup_rejects_invalid_factory_before_storage(monkeypatch, factory):
    import torch

    runner = _confidence_startup_runner()
    type(runner)._dspark_confidence_observer_factory = staticmethod(factory)
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid factory allocated buffers")
    monkeypatch.setattr(torch, "empty", unexpected)
    with pytest.raises(ValueError, match="factory"):
        runner._init_dspark_confidence_observation()
    assert runner._dspark_confidence_observer is None
    assert runner._mtp_async_state is None


def test_dspark_confidence_startup_freezes_one_sink_and_existing_ring(monkeypatch):
    from gllm.speculative import mtp
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    runner = _confidence_startup_runner()
    observer = DSparkConfidenceObserver("startup-test")
    calls = []
    def factory(owner):
        assert owner._dspark_confidence_startup_frozen
        assert owner.memory_manager.segment is None
        calls.append(("factory", owner))
        return observer
    def state(**kwargs):
        calls.append(("state", kwargs))
        return SimpleNamespace(**kwargs)
    type(runner)._dspark_confidence_observer_factory = staticmethod(factory)
    monkeypatch.setattr(mtp, "MtpAsyncBatchState", state)
    runner._init_dspark_confidence_observation()
    assert [kind for kind, _ in calls] == ["factory", "state"]
    assert runner._dspark_confidence_observer is observer
    assert runner._dspark_confidence_scratch.shape == (4, 3)
    assert runner._dspark_confidence_positions.shape == (4,)
    assert runner._mtp_async_state.confidence_dtype == runner._dspark_confidence_scratch.dtype
    assert runner._mtp_async_state.hidden_size == 8
    assert observer.active_requests == 0 and observer.drain() == []
    with pytest.raises(RuntimeError, match="already frozen"):
        runner._init_dspark_confidence_observation()
    assert len(calls) == 2


def test_dspark_confidence_startup_cannot_enable_after_disabled_freeze():
    runner = _confidence_startup_runner()
    runner._init_dspark_confidence_observation()
    calls = []
    type(runner)._dspark_confidence_observer_factory = staticmethod(lambda owner: calls.append(owner))
    with pytest.raises(RuntimeError, match="already frozen"):
        runner._init_dspark_confidence_observation()
    assert not calls and not hasattr(runner, "_dspark_confidence_scratch")


def test_dspark_confidence_startup_profile_default_is_noop(monkeypatch):
    import torch

    runner = _confidence_startup_runner()
    def unexpected(*args, **kwargs):
        raise AssertionError("disabled observation profiled confidence")
    monkeypatch.setattr(torch, "zeros", unexpected)
    runner._profile_dspark_confidence()


def test_dspark_confidence_startup_profile_precedes_target_forward(monkeypatch):
    import torch
    from gllm.speculative import mtp

    runner = _confidence_startup_runner()
    runner._mtp_max_batch = 0
    runner.max_num_batched_tokens = 16
    runner._mtp_can_sample = False
    runner.memory_manager.gpu_memory_util = 0.9
    runner.memory_manager.max_recurrent_requests = lambda budget: None
    runner.memory_manager.vocab_size = 8
    runner.model_loader = SimpleNamespace(dtype=torch.float32)
    events = []
    runner._profile_dspark_confidence = lambda: events.append("confidence")
    monkeypatch.setattr(mtp, "is_last_pp_rank", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1 << 30, 2 << 30))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    zeros = torch.zeros
    def cpu_zeros(*args, **kwargs):
        kwargs["device"] = "cpu"  # control-flow test; no CUDA allocations
        return zeros(*args, **kwargs)
    monkeypatch.setattr(torch, "zeros", cpu_zeros)
    with runner.mtp_profile_step():
        events.append("target")
    assert events == ["confidence", "target", "sync"]


def _confidence_async_guard_runner(monkeypatch):
    import torch
    from gllm.speculative import mtp
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    runner = _confidence_startup_runner()
    observer = DSparkConfidenceObserver("async-guard")
    type(runner)._dspark_confidence_observer_factory = staticmethod(lambda owner: observer)
    def state(**kwargs):
        return SimpleNamespace(
            **kwargs, context_lens=torch.zeros(4, dtype=torch.int64),
            _confidence_dtype=kwargs["confidence_dtype"], _confidence_device=[object(), object()],
            matches=lambda ids: ids == [1, 2],
        )
    monkeypatch.setattr(mtp, "MtpAsyncBatchState", state)
    runner._init_dspark_confidence_observation()
    runner._mtp_async_publish = True
    runner._mtp_gpu_prep = object()
    runner._mtp_gpu_prep_on = True
    return runner, observer, [_confidence_seq(1), _confidence_seq(2)]


def test_dspark_confidence_producer_guard_is_readonly(monkeypatch):
    import torch

    runner, observer, seqs = _confidence_async_guard_runner(monkeypatch)
    def unexpected(*args, **kwargs):
        raise AssertionError("guard read tensor values or allocated storage")
    monkeypatch.setattr(torch, "empty", unexpected)
    for name in ("item", "cpu", "tolist"):
        monkeypatch.setattr(torch.Tensor, name, unexpected)
    observer.check_async_runner(runner, seqs)
    observer.check_async_runner(runner, seqs, gpu_anchor=True)
    assert not observer._states and observer.drain() == []


@pytest.mark.parametrize("invalid", [
    "off", "replacement_sink", "transport", "score_dtype", "position_dtype",
    "capacity", "duplicate_owner", "duplicate_id", "retired",
    "gpu_cohort", "gpu_prep",
])
def test_dspark_confidence_producer_guard_rejects_before_launch(monkeypatch, invalid):
    import torch

    runner, observer, seqs = _confidence_async_guard_runner(monkeypatch)
    gpu_anchor = False
    if invalid == "off":
        runner._mtp_async_publish = False
    elif invalid == "replacement_sink":
        runner._dspark_confidence_startup_observer = object()
    elif invalid == "transport":
        runner._mtp_async_state._confidence_device = None
    elif invalid == "score_dtype":
        runner._dspark_confidence_scratch = runner._dspark_confidence_scratch.double()
    elif invalid == "position_dtype":
        runner._dspark_confidence_positions = runner._dspark_confidence_positions.float()
    elif invalid == "capacity":
        seqs = [_confidence_seq(i) for i in range(5)]
    elif invalid == "duplicate_owner":
        seqs = [seqs[0], seqs[0]]
    elif invalid == "duplicate_id":
        seqs[1].seq_id = seqs[0].seq_id
    elif invalid == "retired":
        seqs[0]._overlap_freed = True
    elif invalid == "gpu_cohort":
        seqs.reverse()
        gpu_anchor = True
    else:
        runner._mtp_gpu_prep_on = False
        gpu_anchor = True
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid producer guard allocated")
    monkeypatch.setattr(torch, "empty", unexpected)
    with pytest.raises(ValueError, match="async confidence"):
        observer.check_async_runner(runner, seqs, gpu_anchor=gpu_anchor)
    assert not observer._states and observer.drain() == []


def _confidence_sync_worker(*, verify_length=None):
    from collections import deque
    from gllm.workers.worker import Worker
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    seqs = [_confidence_seq(1), _confidence_seq(2)]
    for seq in seqs:
        seq.is_finish = False
    observer = DSparkConfidenceObserver("sync-commit")
    rows = (observer.begin_async(
        seqs, 3, sampled=True, sparse=True, execution_signature=("synthetic",),
        verify_length=verify_length,
    ) if verify_length is not None else _async_confidence_rows(observer, seqs))
    batch = _async_confidence_batch(observer, rows)
    trace = []
    completion = SimpleNamespace(
        confidence_rows=rows, _confidence_finalize_finished=True, _confidence_settled=False,
        publish_confidence=lambda **kw: (trace.append("publish"), observer.publish_async(batch, **kw)),
        discard_confidence=lambda: (trace.append("discard"), observer.discard_async(batch)),
    )
    tokens = [[5, 6], [7]]
    package = SimpleNamespace(act_schedule_ids=[1, 2])
    scheduler = SimpleNamespace(
        batch_running=deque([seqs]), next_tokens_queue=deque([(tokens, None, None)]),
        abort_ids=set(),
    )
    def commit():
        trace.append("scheduler")
        scheduler.batch_running.popleft()
        scheduler.next_tokens_queue.popleft()
        return package
    scheduler.process_output = commit
    worker = Worker.__new__(Worker)
    worker.scheduler = scheduler
    worker.model_runner = SimpleNamespace(_dspark_confidence_sync_pending=(completion, tuple(seqs), tokens))
    worker._polls_frontend = lambda: True
    worker.comm = SimpleNamespace(send_output=lambda pkg: trace.append("ipc"))
    return worker, observer, seqs, trace, package


def test_dspark_confidence_sync_commit_publishes_once_after_scheduler_and_ipc():
    worker, observer, seqs, trace, _ = _confidence_sync_worker()
    worker.process_output()
    assert trace == ["scheduler", "ipc", "publish"]
    assert len(observer.records) == 2
    assert worker.model_runner._dspark_confidence_sync_pending is None
    worker.scheduler.process_output = lambda: None
    worker.process_output()
    assert trace == ["scheduler", "ipc", "publish"]


@pytest.mark.parametrize("failure", ["tokens", "request", "scheduler", "ipc", "unfinalized", "settled"])
def test_dspark_confidence_sync_commit_failure_discards_without_publication(failure):
    worker, observer, seqs, trace, _ = _confidence_sync_worker()
    def fail(*args, **kwargs):
        raise RuntimeError("injected sync failure")
    if failure == "tokens":
        worker.scheduler.next_tokens_queue[0] = ([[5, 6], [7]], None, None)
    elif failure == "request":
        worker.scheduler.batch_running[0] = [seqs[1], seqs[0]]
    elif failure == "scheduler":
        worker.scheduler.process_output = fail
    elif failure == "unfinalized":
        worker.model_runner._dspark_confidence_sync_pending[0]._confidence_finalize_finished = False
    elif failure == "settled":
        worker.model_runner._dspark_confidence_sync_pending[0]._confidence_settled = True
    else:
        worker.comm.send_output = fail
    with pytest.raises(RuntimeError):
        worker.process_output()
    assert not observer.records and trace[-1] == "discard"
    assert worker.model_runner._dspark_confidence_sync_pending is None
    assert all(state.latest is None for state in observer._states.values())


@pytest.mark.parametrize("invalid", ["abort", "epoch", "retired", "finished", "missing"])
def test_dspark_confidence_sync_commit_invalid_row_keeps_peer_independent(invalid):
    worker, observer, seqs, trace, package = _confidence_sync_worker()
    if invalid == "abort":
        worker.scheduler.abort_ids.add(seqs[0].seq_id)
    elif invalid == "epoch":
        seqs[0]._cache_epoch += 1
    elif invalid == "retired":
        seqs[0]._overlap_freed = True
    elif invalid == "finished":
        seqs[0].is_finish = True
    else:
        package.act_schedule_ids = [seqs[1].seq_id]
    worker.process_output()
    assert trace == ["scheduler", "ipc", "publish"]
    assert [r.request_identity[1] for r in observer.records] == [2]


def test_dspark_confidence_sync_commit_disabled_preserves_original_output_path():
    from gllm.workers.worker import Worker
    trace = []
    package = object()
    worker = Worker.__new__(Worker)
    worker.model_runner = SimpleNamespace()
    worker.scheduler = SimpleNamespace(process_output=lambda: package)
    worker._polls_frontend = lambda: True
    worker.comm = SimpleNamespace(send_output=lambda pkg: trace.append(pkg))
    worker.process_output()
    assert trace == [package]
    assert not hasattr(worker.model_runner, "_dspark_confidence_sync_pending")

def test_dspark_confidence_sync_commit_prefill_suffix_is_not_observation_history():
    worker, observer, seqs, trace, package = _confidence_sync_worker()
    prefill = _confidence_seq(3)
    prefill.is_finish = False
    seqs.append(prefill)
    completion, _, tokens = worker.model_runner._dspark_confidence_sync_pending
    tokens.append(9)
    worker.model_runner._dspark_confidence_sync_pending = (completion, tuple(seqs), tokens)
    package.act_schedule_ids.append(3)
    worker.process_output()
    assert [r.request_identity[1] for r in observer.records] == [1, 2]


def _confidence_sync_producer_runner(monkeypatch):
    from gllm.speculative.mtp import MtpMixin
    from gllm.speculative import mtp
    trace = []
    class Completion:
        def discard_confidence(self):
            trace.append("discard")
    monkeypatch.setattr(mtp, "MtpAsyncCompletion", Completion)
    runner = MtpMixin()
    observer = object()
    runner.config = SimpleNamespace(overlap_scheduling=False, tp_size=1, pp_size=1, dp_size=1)
    runner._mtp_async_publish = False
    runner._dspark_confidence_observer = observer
    runner._dspark_confidence_startup_observer = observer
    completion = Completion()
    def decode(hidden, x1):
        assert runner._mtp_async_publish
        trace.append("decode")
        return completion
    tokens = [[5]]
    def finalize(value, seqs, *, materialize_state):
        assert value is completion and materialize_state
        trace.append("finalize")
        return tokens
    runner._mtp_decode = decode
    runner.finalize_mtp_async = finalize
    return runner, completion, tokens, trace


def test_dspark_confidence_sync_producer_keeps_output_identity_until_commit(monkeypatch):
    runner, completion, tokens, trace = _confidence_sync_producer_runner(monkeypatch)
    seq = object()
    assert runner._dspark_decode_observed_sync(None, [1], [seq]) is tokens
    assert runner._dspark_confidence_sync_pending == (completion, (seq,), tokens)
    assert trace == ["decode", "finalize"] and not runner._mtp_async_publish


@pytest.mark.parametrize("invalid", ["pending", "overlap", "async", "tp", "pp", "dp", "observer"])
def test_dspark_confidence_sync_producer_rejects_before_decode(monkeypatch, invalid):
    runner, _, _, trace = _confidence_sync_producer_runner(monkeypatch)
    if invalid == "pending":
        runner._dspark_confidence_sync_pending = object()
    elif invalid == "overlap":
        runner.config.overlap_scheduling = True
    elif invalid == "async":
        runner._mtp_async_publish = True
    elif invalid == "observer":
        runner._dspark_confidence_startup_observer = object()
    else:
        setattr(runner.config, invalid + "_size", 2)
    with pytest.raises(RuntimeError, match="output ownership"):
        runner._dspark_decode_observed_sync(None, [1], [object()])
    assert trace == []


@pytest.mark.parametrize("failure", ["decode", "finalize", "wrong_result"])
def test_dspark_confidence_sync_producer_failure_restores_flag_and_does_not_bind(monkeypatch, failure):
    runner, _, _, trace = _confidence_sync_producer_runner(monkeypatch)
    def fail(*args, **kwargs):
        raise RuntimeError("sync producer failure")
    if failure == "decode":
        runner._mtp_decode = fail
    elif failure == "finalize":
        runner.finalize_mtp_async = fail
    else:
        runner._mtp_decode = lambda *args: []
    with pytest.raises(RuntimeError):
        runner._dspark_decode_observed_sync(None, [1], [object()])
    assert not runner._mtp_async_publish
    assert not hasattr(runner, "_dspark_confidence_sync_pending")
    assert ("discard" in trace) is (failure == "finalize")


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_dspark_confidence_continuity_certifies_only_frozen_committed_chain(lag):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
    observer = DSparkConfidenceObserver("continuity")
    seq = _confidence_seq(1)
    first = _async_confidence_batch(observer, _async_confidence_rows(observer, [seq]))
    observer.publish_async(first, committed_seqs=[seq])
    middle = []
    for index in range(2, lag + 1):
        rows = _async_confidence_rows(observer, [seq])
        middle.append((rows, 2 * index - 1))
    current = _async_confidence_rows(observer, [seq])
    for rows, pos in middle:
        batch = _async_confidence_batch(observer, rows, positions=[pos])
        observer.publish_async(batch, committed_seqs=[seq])
    batch = _async_confidence_batch(observer, current, positions=[2 * (lag + 1) - 1])
    record, = observer.publish_async(batch, committed_seqs=[seq])
    assert record.history_round_id_at_launch == record.previous_round_id == 1
    assert record.history_age_rounds == lag
    assert record.continuity_start_round_id == 1
    assert record.history_pairing_status == "continuous"


@pytest.mark.parametrize("gap", ["missing", "position", "sampling", "nonfinite", "discard"])
def test_dspark_confidence_continuity_rejects_broken_intermediate_round(gap):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
    observer = DSparkConfidenceObserver("continuity")
    seq = _confidence_seq(1)
    first = _async_confidence_batch(observer, _async_confidence_rows(observer, [seq]))
    observer.publish_async(first, committed_seqs=[seq])
    if gap == "sampling":
        seq.top_p = 0.7
    middle_rows = _async_confidence_rows(observer, [seq])
    seq.top_p = 0.9
    current = _async_confidence_rows(observer, [seq])
    middle = _async_confidence_batch(
        observer, middle_rows, positions=[9 if gap == "position" else 3],
        scores=[[float("nan"), 0., 0.]] if gap == "nonfinite" else None,
    )
    if gap not in ("missing", "discard"):
        observer.publish_async(middle, committed_seqs=[seq])
    else:
        observer.discard_async(middle)
    batch = _async_confidence_batch(observer, current, positions=[5])
    record, = observer.publish_async(batch, committed_seqs=[seq])
    assert record.history_round_id_at_launch == 1 and record.history_age_rounds == 2
    assert record.previous_round_id is None and record.history_pairing_status == "gap"


def test_dspark_confidence_continuity_bucket_changes_preserve_request_chain():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
    observer = DSparkConfidenceObserver("continuity")
    seq = _confidence_seq(1)
    first = _async_confidence_batch(observer, _async_confidence_rows(observer, [seq]))
    observer.publish_async(first, committed_seqs=[seq])
    rows = observer.begin_async([seq], 3, sampled=True, sparse=True,
                               execution_signature=("draft_sparse", 1, "verify", 1))
    batch = _async_confidence_batch(observer, rows, positions=[3])
    record, = observer.publish_async(batch, committed_seqs=[seq])
    assert record.previous_round_id == 1 and record.history_pairing_status == "continuous"


def test_dspark_confidence_continuity_rechecks_frontier_at_publication():
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
    observer = DSparkConfidenceObserver("continuity")
    seq = _confidence_seq(1)
    first = _async_confidence_batch(observer, _async_confidence_rows(observer, [seq]))
    observer.publish_async(first, committed_seqs=[seq])
    second_rows = _async_confidence_rows(observer, [seq])
    third_rows = _async_confidence_rows(observer, [seq])
    third = _async_confidence_batch(observer, third_rows, positions=[5])
    assert third.records[0].previous_round_id is None
    second = _async_confidence_batch(observer, second_rows, positions=[3])
    observer.publish_async(second, committed_seqs=[seq])
    record, = observer.publish_async(third, committed_seqs=[seq])
    assert record.previous_round_id == 1 and record.history_age_rounds == 2


@pytest.mark.parametrize("temperature,top_k,sampled,peer,expected", [
    (.6, 1, False, None, False),
    (0., 20, False, None, False),
    (1e-6, -1, True, None, False),
    (1e-5, 20, True, None, False),
    (1.+5e-6, 20, True, None, False),
    (.6, 20, True, None, True),
    (.6, 1, True, (1., 20), True),
    (1.+5e-6, 20, True, (.6, 20), True),
])
def test_dspark_confidence_async_signature_matches_effective_temperature_gate(
    temperature, top_k, sampled, peer, expected,
):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    seq = _confidence_seq(1)
    seq.temperature, seq.top_k = temperature, top_k
    seqs = [seq]
    if peer is not None:
        other = _confidence_seq(2)
        other.temperature, other.top_k = peer
        seqs.append(other)
    observer = DSparkConfidenceObserver("worker-test")
    rows = observer.begin_async(
        seqs, 3, sampled=sampled, sparse=all(s.top_k > 0 for s in seqs),
        execution_signature=("synthetic",),
    )
    # This is the effective Target scaling gate, not the requested temperature.
    # An entirely greedy batch bypasses scaling even at temperature 0.6.
    assert all(row.sampling_signature[6] is expected for row in rows)
def _async_confidence_rows(observer, seqs):
    return observer.begin_async(
        seqs, 3, sampled=True, sparse=True,
        execution_signature=("draft_sparse", 4, "verify", 4),
    )



# The following policy tests use synthetic conditional probabilities and costs.
# They do not calibrate confidence or exercise the engine execution path.
def _verify_policy_fixture(**changes):
    from gllm.speculative.dspark_verify import (
        DSparkVerifyHistory, DSparkVerifyRequest, DSparkVerifyCost,
    )
    identity = ("worker", 1, 1)
    key = ("synthetic-profile", "eager", 1, "short", 1)
    request = DSparkVerifyRequest(identity, 0, (.6, 20, .9), 2, 32)
    history = DSparkVerifyHistory(identity, 0, request.sampling_signature, 1, 10,
                                  (.5, .5, .5), "synthetic-predictor", 1)
    args = dict(requests=(request,), histories={identity: history},
                costs={(key, n): DSparkVerifyCost(c, 0.)
                       for n, c in ((0, 1.), (1, 1.), (3, 2.))},
                k=3, current_length=3, allowed_lengths=(0, 1, 3),
                cost_key=key, prediction_version="synthetic-predictor", launch_ns=20,
                max_history_age=4, supported_ages=(1, 2, 3, 4),
                expected_hold_steps=1, held_steps=0, min_hold_steps=0,
                switch_gain=0.)
    args.update(changes)
    return args


def _select_verify(**changes):
    from gllm.speculative.dspark_verify import choose_dspark_verify_length
    return choose_dspark_verify_length(**_verify_policy_fixture(**changes))


def test_dspark_verify_policy_scores_have_independent_hand_calculated_reference():
    result = _select_verify()
    assert result.verify_length == 1
    # E(0)=1, E(1)=1+.5, E(3)=1+.5+.25+.125.
    assert result.scores == ((0, 1., 1., 1.), (1, 1.5, 1., 1.5),
                             (3, 1.875, 2., .9375))


def test_dspark_verify_policy_aggregates_requests_before_batch_selection():
    from dataclasses import replace
    from gllm.speculative.dspark_verify import DSparkVerifyCost, choose_dspark_verify_length
    args = _verify_policy_fixture()
    first = args["requests"][0]
    second = replace(first, request_identity=("worker", 2, 1))
    h = args["histories"][first.request_identity]
    args.update(requests=(first, second),
                histories={first.request_identity: replace(h, conditional_probs=(1., 1., 1.)),
                           second.request_identity: replace(h, request_identity=second.request_identity,
                                                            conditional_probs=(0., 0., 0.))})
    key = ("synthetic-profile", "eager", 2, "short", 2)
    args.update(cost_key=key, costs={(key, n): DSparkVerifyCost(1., 0.) for n in (0, 1, 3)})
    result = choose_dspark_verify_length(**args)
    # One row accepts all, one none: 2+1+1+1=5, not 2*(1+.5+.25+.125).
    assert result.scores[-1][1] == 5.
    args["requests"] = tuple(reversed(args["requests"]))
    reordered = choose_dspark_verify_length(**args)
    assert reordered.scores == result.scores
    assert reordered.history_sources == tuple(reversed(result.history_sources))


@pytest.mark.parametrize("k,expected", [(1, (0, 1)), (3, (0, 1, 3)), (7, (0, 1, 3, 7))])
def test_dspark_verify_policy_supported_lengths_are_deduplicated(k, expected):
    from dataclasses import replace
    from gllm.speculative.dspark_verify import DSparkVerifyCost
    args = _verify_policy_fixture()
    histories = {sid: replace(h, conditional_probs=(1.,) * k) for sid, h in args["histories"].items()}
    costs = {(args["cost_key"], n): DSparkVerifyCost(1., 0.) for n in expected}
    result = _select_verify(k=k, current_length=k, allowed_lengths=(0, 1, min(3, k), k),
                            histories=histories, costs=costs)
    assert tuple(row[0] for row in result.scores) == expected


@pytest.mark.parametrize("field,value", [
    ("k", True), ("k", 0), ("current_length", 4), ("allowed_lengths", (0, 1)),
    ("allowed_lengths", (False, 3)), ("expected_hold_steps", 0),
    ("held_steps", -1), ("min_hold_steps", True), ("switch_gain", float("nan")),
    ("switch_gain", -1), ("supported_ages", (0,)), ("max_history_age", 0),
    ("prediction_version", ""), ("launch_ns", -1),
])
def test_dspark_verify_policy_rejects_invalid_configuration(field, value):
    with pytest.raises(ValueError):
        _select_verify(**{field: value})


@pytest.mark.parametrize("change,reason", [
    (dict(cache_epoch=1), "history_identity_changed"),
    (dict(request_identity=("worker", 1, 2)), "history_identity_changed"),
    (dict(sampling_signature=(1., -1, 1.)), "history_identity_changed"),
    (dict(source_step=2), "history_not_available"),
    (dict(source_step=3), "history_not_available"),
    (dict(source_step=True), "history_not_available"),
    (dict(published_ns=None), "history_not_available"),
    (dict(published_ns=21), "history_not_available"),
    (dict(prediction_version="other"), "prediction_version_changed"),
    (dict(prediction_age=2), "prediction_age_changed"),
    (dict(prediction_age=True), "prediction_age_changed"),
    (dict(conditional_probs=(.5,)), "invalid_prediction"),
    (dict(conditional_probs=(float("nan"), .5, .5)), "invalid_prediction"),
    (dict(conditional_probs=(float("inf"), .5, .5)), "invalid_prediction"),
    (dict(conditional_probs=(-.1, .5, .5)), "invalid_prediction"),
    (dict(conditional_probs=(1.1, .5, .5)), "invalid_prediction"),
    (dict(conditional_probs=(True, .5, .5)), "invalid_prediction"),
])
def test_dspark_verify_policy_invalid_history_returns_fixed(change, reason):
    from dataclasses import replace
    args = _verify_policy_fixture()
    sid, history = next(iter(args["histories"].items()))
    result = _select_verify(histories={sid: replace(history, **change)}, current_length=0)
    assert (result.verify_length, result.reason, result.scores) == (3, reason, ())


def test_dspark_verify_policy_one_missing_row_or_new_instance_returns_fixed():
    from dataclasses import replace
    args = _verify_policy_fixture()
    first = args["requests"][0]
    second = replace(first, request_identity=("worker", 1, 2))
    result = _select_verify(requests=(first, second), min_hold_steps=100)
    assert (result.verify_length, result.reason) == (3, "missing_history")
    with pytest.raises(ValueError):
        _select_verify(requests=(first, first))


@pytest.mark.parametrize("key", [
    ("other-profile", "eager", 1, "short", 1),
    ("synthetic-profile", "graph", 1, "short", 1),
    ("synthetic-profile", "eager", 4, "short", 1),
    ("synthetic-profile", "eager", 1, "long", 1),
])
def test_dspark_verify_policy_never_reuses_another_cost_context(key):
    assert _select_verify(cost_key=key).reason == "missing_cost"


@pytest.mark.parametrize("service,switch", [(0., 0.), (-1., 0.), (float("nan"), 0.),
                                          (1., -1.), (1., float("inf"))])
def test_dspark_verify_policy_invalid_cost_returns_fixed(service, switch):
    from gllm.speculative.dspark_verify import DSparkVerifyCost
    args = _verify_policy_fixture()
    args["costs"][(args["cost_key"], 1)] = DSparkVerifyCost(service, switch)
    result = _select_verify(costs=args["costs"])
    assert (result.verify_length, result.reason) == (3, "invalid_cost")


def test_dspark_verify_policy_zero_length_ages_without_refreshing_history():
    from dataclasses import replace
    from gllm.speculative.dspark_verify import DSparkVerifyCost, choose_dspark_verify_length
    args = _verify_policy_fixture(current_length=0, max_history_age=2, supported_ages=(1, 2))
    request = args["requests"][0]
    sid = request.request_identity
    history = replace(args["histories"][sid], conditional_probs=(0., 0., 0.))
    args["histories"] = {sid: history}
    args["costs"] = {(args["cost_key"], n): DSparkVerifyCost(c, 0.)
                     for n, c in ((0, 1.), (1, 10.), (3, 10.))}
    # The caller advances real decode steps; the selector never refreshes history.
    for step in (2, 3):
        args["requests"] = (replace(request, decision_step=step),)
        args["histories"] = {sid: replace(history, prediction_age=step - 1)}
        assert choose_dspark_verify_length(**args).verify_length == 0
    args["requests"] = (replace(request, decision_step=4),)
    result = choose_dspark_verify_length(**args)
    assert (result.verify_length, result.reason) == (3, "history_expired")
    assert choose_dspark_verify_length(**args) == result
    # Only an explicitly published, newer source can restore dynamic decisions.
    args["histories"] = {sid: replace(history, source_step=3, published_ns=None)}
    assert choose_dspark_verify_length(**args).reason == "history_not_available"
    args["histories"] = {sid: replace(history, source_step=3, published_ns=19)}
    assert choose_dspark_verify_length(**args).verify_length == 0
    assert history.source_step == 1 and history.published_ns == 10


def test_dspark_verify_policy_switch_amortization_and_staying_cost():
    from gllm.speculative.dspark_verify import DSparkVerifyCost
    args = _verify_policy_fixture()
    costs = dict(args["costs"])
    costs[(args["cost_key"], 0)] = DSparkVerifyCost(2., 0.)
    costs[(args["cost_key"], 1)] = DSparkVerifyCost(1., 2.)
    costs[(args["cost_key"], 3)] = DSparkVerifyCost(2., 100.)
    assert _select_verify(costs=costs).verify_length == 3
    result = _select_verify(costs=costs, expected_hold_steps=4)
    assert result.verify_length == 1 and result.scores[1][2] == 1.5
    # Staying at L=1 never charges its earlier transition again.
    result = _select_verify(costs=costs, current_length=1)
    assert result.scores[1][2] == 1.
    limited = _select_verify(costs=costs, expected_hold_steps=100, max_history_age=1,
                              supported_ages=(1,))
    assert limited.scores[1][2] == 3.


def test_dspark_verify_policy_ties_hold_and_hysteresis():
    from gllm.speculative.dspark_verify import DSparkVerifyCost
    args = _verify_policy_fixture()
    key = args["cost_key"]
    tied = {(key, n): DSparkVerifyCost(c, 0.) for n, c in ((0, 1.), (1, 1.5), (3, 1.875))}
    assert _select_verify(costs=tied).verify_length == 3
    assert _select_verify(costs=tied, current_length=1).verify_length == 1
    tied[(key, 3)] = DSparkVerifyCost(10., 0.)
    assert _select_verify(costs=tied).verify_length == 0
    assert _select_verify(min_hold_steps=2, held_steps=1).reason == "minimum_hold"
    assert _select_verify(switch_gain=1.).reason == "switch_gain"
    assert _select_verify(min_hold_steps=2, held_steps=2).verify_length == 1


def test_dspark_verify_policy_fallbacks_and_input_immutability():
    from copy import deepcopy
    from gllm.speculative.dspark_verify import choose_dspark_verify_length
    args = _verify_policy_fixture()
    before = deepcopy(args)
    choose_dspark_verify_length(**args)
    assert args == before
    assert _select_verify(mixed=True).reason == "mixed_prefill_decode"
    assert _select_verify(current_length=0, allowed_lengths=(1, 3)).reason == "current_shape_unavailable"
    assert _select_verify(supported_ages=(2,)).reason == "history_age_unsupported"
    assert _select_verify(cost_key=("bad",)).reason == "cost_context_mismatch"
    assert _select_verify(cost_key=("synthetic-profile", "eager", 1, "short", 2)).reason == "cost_context_mismatch"
    with pytest.raises(ValueError):
        _select_verify(requests=())


def test_dspark_verify_policy_excluded_graph_lengths_are_not_scored():
    args = _verify_policy_fixture()
    costs = {key: cost for key, cost in args["costs"].items() if key[1] != 1}
    result = _select_verify(allowed_lengths=(0, 3), costs=costs)
    assert tuple(row[0] for row in result.scores) == (0, 3)
    assert _select_verify(costs=costs).reason == "missing_cost"


def test_dspark_verify_policy_nonfinite_score_returns_fixed():
    from gllm.speculative.dspark_verify import DSparkVerifyCost
    args = _verify_policy_fixture()
    costs = dict(args["costs"])
    costs[(args["cost_key"], 1)] = DSparkVerifyCost(5e-324, 0.)
    assert _select_verify(costs=costs).reason == "invalid_cost"


def test_dspark_verify_policy_hold_horizon_is_bounded_by_remaining_budget():
    from dataclasses import replace
    from gllm.speculative.dspark_verify import DSparkVerifyCost
    args = _verify_policy_fixture()
    request = replace(args["requests"][0], remaining_tokens=1)
    costs = dict(args["costs"])
    costs[(args["cost_key"], 1)] = DSparkVerifyCost(1., 2.)
    result = _select_verify(requests=(request,), costs=costs, expected_hold_steps=4)
    assert result.scores[1][2] == 3.
    with pytest.raises(ValueError):
        _select_verify(requests=(replace(request, remaining_tokens=0),))


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("length,accepted", [(n, a) for n in (1, 2, 3) for a in range(n + 1)])
def test_dspark_confidence_verify_width_censors_unverified_positions(asynchronous, length, accepted):
    import time
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("width-worker")
    seq = _confidence_seq(1)
    kwargs = dict(sampled=True, sparse=True, verify_length=length)
    if asynchronous:
        rows = observer.begin_async([seq], 3, execution_signature=("synthetic",), **kwargs)
        batch = observer.materialize_async(
            rows, [1], [5], [[.1, .2, .3]], [accepted], [[11, 12, 13]], [90],
            host_materialized_ns=time.perf_counter_ns(),
        )
        record = batch.records[0]
        assert observer.drain() == [] and rows[0].state.latest is None
        published = observer.publish_async(batch, committed_seqs=[seq])
        assert len(published) == 1 and published[0].verify_length == length
        record = published[0]
    else:
        rows = observer.begin([seq], [1], [5], 3, **kwargs)
        observer.complete(rows, [[.1, .2, .3]], [accepted], [[11, 12, 13]], [90])
        record = observer.drain()[0]
    assert record.verify_length == length
    assert record.candidates == (11, 12, 13)
    assert record.confidence_logits == (.1, .2, .3)
    assert record.sampling_signature[-1] == 3  # K is not overwritten by L.
    assert record.prefix_labels == tuple(int(j < accepted) if j < length else None for j in range(3))
    assert record.conditional_labels == tuple(
        int(j < accepted) if j < length and j <= accepted else None for j in range(3)
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("length", [0, -1, 4, True, 1.5])
def test_dspark_confidence_verify_width_rejects_invalid_before_ticket(asynchronous, length):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("width-worker")
    seq = _confidence_seq(1)
    with pytest.raises(ValueError, match="verify length"):
        if asynchronous:
            observer.begin_async([seq], 3, sampled=True, sparse=True,
                                 execution_signature=("synthetic",), verify_length=length)
        else:
            observer.begin([seq], [1], [5], 3, sampled=True, sparse=True, verify_length=length)
    assert observer.active_requests == 0 and observer.drain() == []


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("accepted", [-1, 2, True, 1.5])
def test_dspark_confidence_verify_width_rejects_acceptance_beyond_prefix(asynchronous, accepted):
    import time
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("width-worker")
    seq = _confidence_seq(1)
    if asynchronous:
        rows = observer.begin_async([seq], 3, sampled=True, sparse=True,
                                    execution_signature=("synthetic",), verify_length=1)
    else:
        rows = observer.begin([seq], [1], [5], 3, sampled=True, sparse=True, verify_length=1)
    with pytest.raises(ValueError, match="acceptance mismatch"):
        if asynchronous:
            observer.materialize_async(
                rows, [1], [5], [[.1, .2, .3]], [accepted], [[11, 12, 13]], [90],
                host_materialized_ns=time.perf_counter_ns(),
            )
        else:
            observer.complete(rows, [[.1, .2, .3]], [accepted], [[11, 12, 13]], [90])
    assert not rows[0].consumed and rows[0].state.latest is None and observer.drain() == []


@pytest.mark.parametrize("asynchronous", [False, True])
def test_dspark_confidence_verify_width_default_preserves_full_labels(asynchronous):
    import time
    from dataclasses import replace
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("width-worker")
    seq = _confidence_seq(1)
    if asynchronous:
        rows = observer.begin_async([seq], 3, sampled=True, sparse=True,
                                    execution_signature=("synthetic",))
        record = observer.materialize_async(
            rows, [1], [5], [[0., 0., 0.]], [1], [[11, 12, 13]], [90],
            host_materialized_ns=time.perf_counter_ns(),
        ).records[0]
    else:
        rows = observer.begin([seq], [1], [5], 3, sampled=True, sparse=True)
        observer.complete(rows, [[0., 0., 0.]], [1], [[11, 12, 13]], [90])
        record = observer.drain()[0]
    assert record.verify_length == 3
    assert record.prefix_labels == (1, 0, 0)
    assert record.conditional_labels == (1, 0, None)
    # Old directly constructed records without this optional field retain K.
    legacy = replace(record, verify_length=None)
    assert legacy.prefix_labels == record.prefix_labels
    assert legacy.conditional_labels == record.conditional_labels


def test_dspark_confidence_verify_width_changes_preserve_actual_commit_continuity():
    import time
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("width-worker")
    seq = _confidence_seq(1)
    def commit(position, length, accepted):
        rows = observer.begin_async(
            [seq], 3, sampled=True, sparse=True, verify_length=length,
            execution_signature=("synthetic",),
        )
        batch = observer.materialize_async(
            rows, [position], [5], [[.1, .2, .3]], [accepted], [[11, 12, 13]], [90],
            host_materialized_ns=time.perf_counter_ns(),
        )
        return observer.publish_async(batch, committed_seqs=[seq])[0]
    first = commit(1, 1, 1)
    second = commit(3, 3, 2)
    assert first.prefix_labels == (1, None, None)
    assert second.previous_round_id == first.round_id
    assert second.history_pairing_status == "continuous"
    assert second.verify_length == 3 and first.verify_length == 1


def test_dspark_confidence_verify_width_pending_tickets_keep_their_own_length():
    import time
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    observer = DSparkConfidenceObserver("width-worker")
    seq = _confidence_seq(1)
    narrow = observer.begin_async([seq], 3, sampled=True, sparse=True, verify_length=1,
                                  execution_signature=("synthetic",))
    wide = observer.begin_async([seq], 3, sampled=True, sparse=True, verify_length=3,
                                execution_signature=("synthetic",))
    batch = observer.materialize_async(
        narrow, [1], [5], [[.1, .2, .3]], [1], [[11, 12, 13]], [90],
        host_materialized_ns=time.perf_counter_ns(),
    )
    assert narrow[0].verify_length == 1 and wide[0].verify_length == 3
    assert batch.records[0].verify_length == 1
    assert batch.records[0].prefix_labels == (1, None, None)
    observer.discard_async(batch)
    observer.discard_async_rows(wide)
    assert observer.drain() == []


@pytest.mark.parametrize("length", [1, 2, 3])
def test_dspark_confidence_sync_prefix_forwards_length_and_restores_scope(monkeypatch, length):
    runner, completion, tokens, trace = _confidence_sync_producer_runner(monkeypatch)
    def decode(hidden, x1, *, verify_length):
        assert runner._mtp_async_publish and runner._dspark_confidence_sync_prefix
        assert verify_length == length
        trace.append("decode")
        return completion
    runner._mtp_decode = decode
    assert runner._dspark_decode_observed_sync(None, [1], [object()], verify_length=length) is tokens
    assert trace == ["decode", "finalize"]
    assert not runner._mtp_async_publish and not hasattr(runner, "_dspark_confidence_sync_prefix")


@pytest.mark.parametrize("failure", ["decode", "finalize", "wrong_result"])
def test_dspark_confidence_sync_prefix_failure_restores_scope(monkeypatch, failure):
    runner, completion, _, trace = _confidence_sync_producer_runner(monkeypatch)
    def fail(*args, **kwargs):
        raise RuntimeError("injected prefix failure")
    runner._mtp_decode = (fail if failure == "decode" else
                         lambda *a, **kw: [] if failure == "wrong_result" else completion)
    if failure == "finalize":
        runner.finalize_mtp_async = fail
    with pytest.raises(RuntimeError):
        runner._dspark_decode_observed_sync(None, [1], [object()], verify_length=1)
    assert not runner._mtp_async_publish and not hasattr(runner, "_dspark_confidence_sync_prefix")
    assert not hasattr(runner, "_dspark_confidence_sync_pending")
    assert ("discard" in trace) is (failure == "finalize")


def test_dspark_confidence_sync_prefix_rejects_busy_ring_before_decode(monkeypatch):
    runner, _, _, trace = _confidence_sync_producer_runner(monkeypatch)
    runner._mtp_async_state = SimpleNamespace(_busy=[False, True])
    with pytest.raises(RuntimeError, match="pending completion"):
        runner._dspark_decode_observed_sync(None, [1], [object()], verify_length=1)
    assert trace == [] and not runner._mtp_async_publish
    assert not hasattr(runner, "_dspark_confidence_sync_prefix")


@pytest.mark.parametrize("invalid", ["abort", "epoch", "retire"])
def test_dspark_confidence_sync_prefix_worker_commit_keeps_valid_peer(invalid):
    worker, observer, seqs, trace, _ = _confidence_sync_worker(verify_length=1)
    if invalid == "abort":
        worker.scheduler.abort_ids.add(seqs[0].seq_id)
    elif invalid == "epoch":
        seqs[0]._cache_epoch += 1
    else:
        seqs[0].is_finish = True
    worker.process_output()
    assert trace == ["scheduler", "ipc", "publish"]
    assert [r.request_identity[1] for r in observer.records] == [seqs[1].seq_id]
    record = observer.records[0]
    assert record.verify_length == 1 and record.prefix_labels == (1, None, None)


def test_dspark_confidence_sync_prefix_ipc_failure_never_publishes():
    worker, observer, _, trace, _ = _confidence_sync_worker(verify_length=1)
    def fail(package):
        raise RuntimeError("injected prefix IPC failure")
    worker.comm.send_output = fail
    with pytest.raises(RuntimeError, match="IPC failure"):
        worker.process_output()
    assert trace == ["scheduler", "discard"]
    assert observer.drain() == []
    assert worker.model_runner._dspark_confidence_sync_pending is None


def _dspark_zero_runner():
    from gllm.speculative.mtp import MtpMixin
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    runner = MtpMixin()
    seqs = [_confidence_seq(1), _confidence_seq(2)]
    for seq in seqs:
        seq.computed_prompt = True
    runner.config = SimpleNamespace(overlap_scheduling=False, disable_cuda_graph=True,
                                    piecewise_cuda_graph=False, tp_size=1, pp_size=1, dp_size=1)
    runner.mtp_enabled = runner.dspark_enabled = True
    runner._dspark_drafter = object()
    runner.speculative_num_draft_tokens = 3
    runner._mtp_async_publish = False
    runner._mtp_async_state = None
    runner._mtp_spec_decision = (2, True)
    observer = DSparkConfidenceObserver("zero-worker")
    runner._dspark_confidence_observer = observer
    runner._dspark_confidence_startup_observer = observer
    runner._dspark_confidence_startup_frozen = True
    trace = []
    def prepare(rows):
        assert runner._mtp_spec_decision == (2, False)
        trace.append(("prepare_full", tuple(rows)))
    def step():
        assert runner._mtp_spec_decision == (2, False)
        trace.append(("ordinary",))
        return [7, 8]
    runner.prepare_input = prepare
    runner.step_once = step
    return runner, seqs, observer, trace


def test_dspark_zero_rebuilds_full_input_and_does_not_refresh_confidence():
    runner, seqs, observer, trace = _dspark_zero_runner()
    previous = runner._mtp_spec_decision
    rows = _async_confidence_rows(observer, seqs)
    batch = _async_confidence_batch(observer, rows)
    published = observer.publish_async(batch, committed_seqs=seqs)
    observer.drain()
    assert runner._dspark_step_eager(seqs, verify_length=0) == [7, 8]
    assert [row[0] for row in trace] == ["prepare_full", "ordinary"]
    assert runner._mtp_spec_decision is previous
    for seq, record in zip(seqs, published):
        state = observer._states[id(seq)]
        assert state.decision_step == 2 and state.round_id == 1
        assert state.latest is record
        assert record.decision_step == 1 and record.published_ns is not None
    assert observer.drain() == []


@pytest.mark.parametrize("failure", ["prepare", "forward"])
def test_dspark_zero_failure_restores_gate_without_advancing_age(failure):
    runner, seqs, observer, trace = _dspark_zero_runner()
    previous = runner._mtp_spec_decision
    def fail(*args):
        raise RuntimeError("injected ordinary failure")
    if failure == "prepare":
        runner.prepare_input = fail
    else:
        runner.step_once = fail
    with pytest.raises(RuntimeError, match="ordinary failure"):
        runner._dspark_step_eager(seqs, verify_length=0)
    assert runner._mtp_spec_decision is previous
    assert not observer._states and observer.drain() == []


@pytest.mark.parametrize("invalid", [
    "mtp", "disabled", "async", "overlap", "graph", "piecewise", "tp",
    "pending", "busy", "gpu_live", "prefill", "duplicate", "retired", "structured", "observer",
])
def test_dspark_zero_rejects_unsupported_before_preparing_or_aging(invalid):
    runner, seqs, observer, trace = _dspark_zero_runner()
    if invalid == "mtp":
        runner._dspark_drafter = None
    elif invalid == "disabled":
        runner.dspark_enabled = False
    elif invalid == "async":
        runner._mtp_async_publish = True
    elif invalid == "overlap":
        runner.config.overlap_scheduling = True
    elif invalid == "graph":
        runner.config.disable_cuda_graph = False
    elif invalid == "piecewise":
        runner.config.piecewise_cuda_graph = True
    elif invalid == "tp":
        runner.config.tp_size = 2
    elif invalid == "pending":
        runner._dspark_confidence_sync_pending = object()
    elif invalid in ("busy", "gpu_live"):
        runner._mtp_async_state = SimpleNamespace(
            _busy=[invalid == "busy", False], seq_ids=(1,) if invalid == "gpu_live" else ())
    elif invalid == "observer":
        runner._dspark_confidence_startup_observer = object()
    elif invalid == "prefill":
        seqs[0].computed_prompt = False
    elif invalid == "duplicate":
        seqs = [seqs[0], seqs[0]]
    elif invalid == "retired":
        seqs[0]._overlap_freed = True
    else:
        seqs[0].structured_output = object()
    with pytest.raises(ValueError, match="Eager ownership"):
        runner._dspark_step_eager(seqs, verify_length=0)
    assert trace == [] and not observer._states


@pytest.mark.parametrize("length", [True, -1, 4, 1.5])
def test_dspark_zero_rejects_invalid_length_without_preparation(length):
    runner, seqs, observer, trace = _dspark_zero_runner()
    with pytest.raises(ValueError, match="verify length"):
        runner._dspark_step_eager(seqs, verify_length=length)
    assert trace == [] and not observer._states


@pytest.mark.parametrize("observed", [False, True])
def test_dspark_zero_positive_dispatch_reuses_existing_eager_prefix(observed):
    runner, seqs, _, trace = _dspark_zero_runner()
    runner._dspark_confidence_observer = object() if observed else None
    runner._dspark_confidence_startup_observer = runner._dspark_confidence_observer
    runner.mtp_sampling_compatible = lambda seqs: True
    runner.mtp_context_compatible = lambda seqs: True
    runner.mtp_relay_ready = lambda seqs: True
    runner._mtp_relay_inputs = lambda seqs: ([5, 5], "seed")
    runner.prepare_input_mtp = lambda seqs: trace.append(("prepare_mtp",))
    def decode(hidden, x1, *args, verify_length):
        assert hidden == "seed" and x1 == [5, 5] and verify_length == 1
        trace.append(("observed" if args else "plain_prefix",))
        return [[7], [8]]
    runner._mtp_decode = runner._dspark_decode_observed_sync = decode
    assert runner._dspark_step_eager(seqs, verify_length=1) == [[7], [8]]
    assert [row[0] for row in trace] == ["prepare_mtp", "observed" if observed else "plain_prefix"]


def test_dspark_zero_age_steps_include_plain_decodes_and_refresh_requires_commit():
    import time
    from dataclasses import replace
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
    from gllm.speculative.dspark_verify import (
        choose_dspark_verify_length, DSparkVerifyHistory, DSparkVerifyRequest,
    )
    observer = DSparkConfidenceObserver("age-worker")
    seq = _confidence_seq(1)
    first = _async_confidence_batch(observer, _async_confidence_rows(observer, [seq]))
    old = observer.publish_async(first, committed_seqs=[seq])[0]
    observer.drain()
    observer.advance_plain_decode([seq])
    observer.advance_plain_decode([seq])
    state = observer._states[id(seq)]
    assert state.round_id == 1 and state.decision_step == 3 and state.latest is old
    args = _verify_policy_fixture()
    identity = old.request_identity
    request = DSparkVerifyRequest(identity, old.cache_epoch, old.sampling_signature, 4, 32)
    history = DSparkVerifyHistory(identity, old.cache_epoch, old.sampling_signature,
        old.decision_step, old.published_ns, (.5, .5, .5), "synthetic-predictor", 3)
    args.update(requests=(request,), histories={identity: history},
                max_history_age=2, supported_ages=(1, 2), launch_ns=time.perf_counter_ns())
    assert choose_dspark_verify_length(**args).reason == "history_expired"
    rows = _async_confidence_rows(observer, [seq])
    refreshed = _async_confidence_batch(observer, rows, positions=[5])
    record = refreshed.records[0]
    assert record.decision_step == 4 and record.history_source_step == 1
    assert record.history_age_steps == 3 and record.history_age_rounds == 1
    assert record.history_pairing_status == "gap"  # ordinary steps are not fake Draft continuity
    assert state.latest is old  # neither launch nor materialization refreshes history
    fresh = observer.publish_async(refreshed, committed_seqs=[seq])[0]
    args["requests"] = (replace(request, decision_step=5),)
    args["histories"] = {identity: replace(history, source_step=fresh.decision_step,
                         published_ns=fresh.published_ns, prediction_age=1)}
    args["launch_ns"] = time.perf_counter_ns()
    resumed = choose_dspark_verify_length(**args)
    assert (resumed.verify_length, resumed.reason) == (1, "best_score")


def test_dspark_zero_age_counter_keeps_instances_epochs_and_weak_cleanup_separate():
    import gc
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
    observer = DSparkConfidenceObserver("age-worker")
    old = _confidence_seq(1)
    observer.advance_plain_decode([old])
    before = observer._states[id(old)]
    observer.forget(old)
    old._cache_epoch += 1
    observer.advance_plain_decode([old])
    assert before.decision_step == 2 and before.round_id == 0 and before.latest is None
    new = _confidence_seq(1)
    observer.advance_plain_decode([new])
    assert observer._states[id(new)].instance != before.instance
    assert observer._states[id(new)].decision_step == 1
    key = id(old)
    del old
    gc.collect()
    assert key not in observer._states


@pytest.mark.parametrize("invalid", ["duplicate", "retired", "empty"])
def test_dspark_zero_age_invalid_batch_has_no_partial_counter_changes(invalid):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
    observer = DSparkConfidenceObserver("age-worker")
    seq = _confidence_seq(1)
    rows = [seq, seq] if invalid == "duplicate" else [] if invalid == "empty" else [seq]
    if invalid == "retired":
        seq._overlap_freed = True
    with pytest.raises(ValueError):
        observer.advance_plain_decode(rows)
    assert not observer._states


def _runtime_verify_policy_fixture(n=1):
    import time
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
    from gllm.speculative.dspark_verify import DSparkVerifyCost, DSparkVerifyPolicy

    observer = DSparkConfidenceObserver("policy-worker")
    seqs = [_confidence_seq(i + 1) for i in range(n)]
    for seq in seqs:
        seq.computed_prompt = True
        seq.output_len = 32
    rows = _async_confidence_rows(observer, seqs)
    batch = _async_confidence_batch(observer, rows)
    observer.publish_async(batch, committed_seqs=seqs)
    observer.drain()
    calls = []
    def predict(record, age):
        calls.append((record, age))
        return (.5, .5, .5)  # explicit synthetic calibration, never a default
    key = ("synthetic-profile", "eager", n, "short", n)
    costs = {(key, length): DSparkVerifyCost(cost, 0.)
             for length, cost in ((0, 1.), (1, 1.), (3, 2.))}
    policy = DSparkVerifyPolicy(predict, "synthetic-predictor", costs, key[0],
                               2, (1, 2), 1, 0, 0.)
    return dict(observer=observer, seqs=seqs, policy=policy, k=3, sampled=True,
                sparse=True, cost_key=key, current_length=3, held_steps=0,
                launch_ns=time.perf_counter_ns()), calls


def test_dspark_verify_runtime_reads_history_without_mutating_or_creating_owners():
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _runtime_verify_policy_fixture()
    observer, seq = args["observer"], args["seqs"][0]
    state = observer._states[id(seq)]
    before = (state.round_id, state.decision_step, state.latest, observer._next_instance)
    first = choose_dspark_verify_from_history(**args)
    assert first.verify_length == 1 and first.reason == "best_score"
    assert first.history_sources == ((state.latest.request_identity, 1, 1),)
    assert choose_dspark_verify_from_history(**args) == first
    assert (state.round_id, state.decision_step, state.latest, observer._next_instance) == before
    assert observer.drain() == [] and len(calls) == 2
    new = _confidence_seq(2)
    assert observer.verify_snapshot([new]) is None
    assert observer._next_instance == before[-1] and id(new) not in observer._states


@pytest.mark.parametrize("change,reason", [
    (dict(request_identity=("other", 1, 1)), "history_identity_changed"),
    (dict(cache_epoch=1), "history_identity_changed"),
    (dict(sampling_signature=(0., 1)), "history_identity_changed"),
    (dict(published_ns=None), "history_not_available"),
    (dict(published_ns=10**30), "history_not_available"),
    (dict(decision_step=None), "history_not_available"),
    (dict(decision_step=2), "history_not_available"),
    (dict(decision_step=True), "history_not_available"),
    (dict(finite=False), "history_not_available"),
    (dict(confidence_logits=(float("nan"), 0., 0.)), "history_not_available"),
    (dict(confidence_logits=(0.,)), "history_not_available"),
    (dict(verify_length=0), "history_not_available"),
    (dict(verify_length=4), "history_not_available"),
    (dict(verify_length=True), "history_not_available"),
    (dict(verify_length=1, accepted_drafts=2), "history_not_available"),
])
def test_dspark_verify_runtime_rejects_invalid_history_before_prediction(change, reason):
    from dataclasses import replace
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _runtime_verify_policy_fixture()
    state = args["observer"]._states[id(args["seqs"][0])]
    state.latest = replace(state.latest, **change)
    result = choose_dspark_verify_from_history(**args)
    assert (result.verify_length, result.reason) == (3, reason) and calls == []


def test_dspark_verify_runtime_legacy_materialization_is_not_a_committed_history():
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _runtime_verify_policy_fixture()
    _complete_confidence(args["observer"], args["seqs"])
    assert choose_dspark_verify_from_history(**args).reason == "history_not_available"
    assert calls == []


@pytest.mark.parametrize("change", ["new_instance", "epoch", "released", "signature", "sampling_mode", "q_mode"])
def test_dspark_verify_runtime_identity_and_batch_signature_do_not_reuse_history(change):
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _runtime_verify_policy_fixture()
    seq = args["seqs"][0]
    if change == "new_instance":
        args["seqs"] = [_confidence_seq(seq.seq_id)]
    elif change == "epoch":
        seq._cache_epoch += 1
    elif change == "released":
        args["observer"].forget(seq)
    elif change == "signature":
        seq.top_p = .8
    elif change == "sampling_mode":
        args["sampled"] = False
    else:
        args["sparse"] = False
    assert choose_dspark_verify_from_history(**args).verify_length == 3
    assert calls == []


def test_dspark_verify_runtime_batch_reorder_and_late_invalid_row():
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _runtime_verify_policy_fixture(2)
    result = choose_dspark_verify_from_history(**args)
    assert len(calls) == 2 and result.verify_length == 1
    args["seqs"] = list(reversed(args["seqs"]))
    reordered = choose_dspark_verify_from_history(**args)
    assert reordered.scores == result.scores
    assert reordered.history_sources == tuple(reversed(result.history_sources))
    calls.clear()
    args["seqs"][-1]._cache_epoch += 1
    assert choose_dspark_verify_from_history(**args).verify_length == 3
    assert calls == []  # validate every row before invoking even the first map


@pytest.mark.parametrize("key,reason", [
    (("other-profile", "eager", 1, "short", 1), "cost_context_mismatch"),
    (("synthetic-profile", "graph", 1, "short", 1), "cost_context_mismatch"),
    (("synthetic-profile", "eager", 4, "short", 1), "cost_context_mismatch"),
    (("synthetic-profile", "eager", 1, "short", 2), "cost_context_mismatch"),
    (("synthetic-profile", "eager", 1, "long", 1), "missing_cost"),
])
def test_dspark_verify_runtime_cost_coverage_precedes_prediction(key, reason):
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _runtime_verify_policy_fixture()
    args["cost_key"] = key
    result = choose_dspark_verify_from_history(**args)
    assert (result.verify_length, result.reason) == (3, reason) and calls == []


@pytest.mark.parametrize("change,reason", [
    ("disabled", "policy_disabled"), ("predictor", "prediction_unavailable"),
    ("costs", "cost_unavailable"), ("missing_cost", "missing_cost"), ("bad_cost", "invalid_cost"),
])
def test_dspark_verify_runtime_missing_configuration_never_invents_evidence(change, reason):
    from dataclasses import replace
    from gllm.speculative.dspark_verify import DSparkVerifyCost, choose_dspark_verify_from_history
    args, calls = _runtime_verify_policy_fixture()
    policy = args["policy"]
    if change == "disabled":
        args["policy"] = None
    elif change == "predictor":
        args["policy"] = replace(policy, predictor=None)
    elif change == "costs":
        args["policy"] = replace(policy, costs=None)
    elif change == "missing_cost":
        args["policy"] = replace(policy, costs={})
    else:
        args["policy"] = replace(policy, costs={(args["cost_key"], n): DSparkVerifyCost(0., 0.)
                                                for n in (0, 1, 3)})
    assert choose_dspark_verify_from_history(**args).reason == reason
    assert calls == []


@pytest.mark.parametrize("probabilities", [(1.,), (float("nan"), .5, .5), (-.1, .5, .5), (1.1, .5, .5), 1])
def test_dspark_verify_runtime_invalid_mapping_returns_fixed(probabilities):
    from dataclasses import replace
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, _ = _runtime_verify_policy_fixture()
    args["policy"] = replace(args["policy"], predictor=lambda r, age: probabilities)
    assert choose_dspark_verify_from_history(**args).reason == "invalid_prediction"


def test_dspark_verify_runtime_mapping_missing_or_unexpected_failure():
    from dataclasses import replace
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, _ = _runtime_verify_policy_fixture()
    for predictor in (lambda r, age: None, lambda r, age: {}["missing"]):
        args["policy"] = replace(args["policy"], predictor=predictor)
        assert choose_dspark_verify_from_history(**args).reason == "prediction_unavailable"
    before = args["observer"].verify_snapshot(args["seqs"])
    def fail(record, age):
        raise RuntimeError("injected predictor error")
    args["policy"] = replace(args["policy"], predictor=fail)
    with pytest.raises(RuntimeError, match="predictor error"):
        choose_dspark_verify_from_history(**args)
    assert args["observer"].verify_snapshot(args["seqs"]) == before


def test_dspark_verify_runtime_mapping_sees_censored_labels_and_actual_decode_age():
    import time
    from dataclasses import replace
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _runtime_verify_policy_fixture()
    observer, seq = args["observer"], args["seqs"][0]
    state = observer._states[id(seq)]
    state.latest = replace(state.latest, verify_length=1)
    choose_dspark_verify_from_history(**args)
    assert calls[-1][0].prefix_labels == (1, None, None)
    observer.advance_plain_decode([seq])
    args["launch_ns"] = time.perf_counter_ns()
    choose_dspark_verify_from_history(**args)
    assert calls[-1][1] == 2 and state.round_id == 1
    observer.advance_plain_decode([seq])
    assert choose_dspark_verify_from_history(**args).reason == "history_expired"
    rows = _async_confidence_rows(observer, [seq])
    pending = _async_confidence_batch(observer, rows, positions=[5])
    assert choose_dspark_verify_from_history(**args).reason == "history_expired"
    observer.publish_async(pending, committed_seqs=[seq])
    args["launch_ns"] = time.perf_counter_ns()
    assert choose_dspark_verify_from_history(**args).verify_length == 1
    assert calls[-1][1] == 1


@pytest.mark.parametrize("changes", [
    dict(predictor=1), dict(costs=1), dict(max_history_age=0), dict(supported_ages=(3,)),
    dict(expected_hold_steps=True), dict(min_hold_steps=-1), dict(switch_gain=float("nan")),
    dict(prediction_version=""), dict(cost_profile_version=""),
])
def test_dspark_verify_runtime_rejects_invalid_policy_configuration(changes):
    from dataclasses import replace
    args, _ = _runtime_verify_policy_fixture()
    with pytest.raises(ValueError):
        replace(args["policy"], **changes)


def _dynamic_eager_runner():
    from gllm.speculative.mtp import MtpMixin
    args, calls = _runtime_verify_policy_fixture()
    runner, _, _, _ = _dspark_zero_runner()
    runner._dspark_confidence_observer = args["observer"]
    runner._dspark_confidence_startup_observer = args["observer"]
    runner._mtp_spec_decision = (1, True)
    runner._mtp_can_sample = True
    runner._mtp_sparse_eligible = lambda seqs: True
    runner.mtp_sampling_compatible = lambda seqs: True
    runner.mtp_context_compatible = lambda seqs: True
    runner.mtp_relay_ready = lambda seqs: True
    executed = []
    runner._dspark_step_eager = lambda seqs, verify_length: executed.append(verify_length) or [[9]]
    return runner, args, calls, executed


def test_dspark_verify_runtime_eager_dispatch_uses_selected_length():
    runner, args, calls, executed = _dynamic_eager_runner()
    tokens, decision = runner._dspark_step_dynamic_eager(
        args["seqs"], policy=args["policy"], cost_key=args["cost_key"], current_length=3, held_steps=0)
    assert tokens == [[9]] and decision.verify_length == 1 and executed == [1]
    assert len(calls) == 1


@pytest.mark.parametrize("gate", ["batch", "sampling", "context", "relay"])
def test_dspark_verify_runtime_ineligible_batch_uses_ordinary_not_fixed_k(gate):
    runner, args, calls, executed = _dynamic_eager_runner()
    name = {"batch": "mtp_speculate_batch", "sampling": "mtp_sampling_compatible",
            "context": "mtp_context_compatible", "relay": "mtp_relay_ready"}[gate]
    setattr(runner, name, lambda *a: False)
    _, decision = runner._dspark_step_dynamic_eager(
        args["seqs"], policy=args["policy"], cost_key=args["cost_key"], current_length=3, held_steps=0)
    assert (decision.verify_length, decision.reason, executed) == (0, "ineligible_speculation", [0])
    assert calls == []


@pytest.mark.parametrize("failure", ["predict", "execute"])
def test_dspark_verify_runtime_failure_does_not_commit_a_control_switch(failure):
    from dataclasses import replace
    runner, args, calls, executed = _dynamic_eager_runner()
    before = args["observer"].verify_snapshot(args["seqs"])
    control = (3, 0)
    def fail(*args, **kwargs):
        raise RuntimeError("injected dynamic step failure")
    if failure == "predict":
        args["policy"] = replace(args["policy"], predictor=fail)
    else:
        runner._dspark_step_eager = fail
    with pytest.raises(RuntimeError, match="dynamic step failure"):
        runner._dspark_step_dynamic_eager(
            args["seqs"], policy=args["policy"], cost_key=args["cost_key"],
            current_length=control[0], held_steps=control[1])
    assert control == (3, 0) and args["observer"].verify_snapshot(args["seqs"]) == before
    assert executed == []


@pytest.mark.parametrize("control", [(True, 0), (4, 0), (3, -1), (3, True)])
def test_dspark_verify_runtime_bad_control_rejects_before_execution(control):
    runner, args, calls, executed = _dynamic_eager_runner()
    with pytest.raises(ValueError, match="control state"):
        runner._dspark_step_dynamic_eager(
            args["seqs"], policy=args["policy"], cost_key=args["cost_key"],
            current_length=control[0], held_steps=control[1])
    assert calls == [] and executed == []


@pytest.mark.parametrize("enabled,probability,expected", [(False, .5, 3), (True, 0., 0)])
def test_dspark_verify_runtime_eager_disabled_and_zero_decisions(enabled, probability, expected):
    from dataclasses import replace
    runner, args, calls, executed = _dynamic_eager_runner()
    policy = replace(args["policy"], predictor=lambda record, age: (probability,) * 3) if enabled else None
    _, decision = runner._dspark_step_dynamic_eager(
        args["seqs"], policy=policy, cost_key=args["cost_key"], current_length=3, held_steps=0)
    assert decision.verify_length == expected and executed == [expected]
    assert calls == []


def _eager_routing_runner(*, initialize=True, context_class=None, policy_change=None):
    from dataclasses import replace
    from gllm.speculative.mtp import MtpMixin
    from gllm.speculative.dspark_verify import DSparkVerifyEagerConfig

    previous, args, calls, executed = _dynamic_eager_runner()
    class Runner(MtpMixin):
        pass
    runner = Runner()
    runner.__dict__.update(previous.__dict__)
    runner.memory_manager = SimpleNamespace(segment=None)
    policy = args["policy"] if policy_change is None else replace(args["policy"], **policy_change)
    config = DSparkVerifyEagerConfig(policy, context_class or (lambda seqs: "short"))
    Runner._dspark_verify_config_factory = staticmethod(lambda owner: config)
    if initialize:
        runner._init_dspark_verify_eager()
    return runner, args, calls, executed, config


@pytest.mark.parametrize("policy", [None, object()])
@pytest.mark.parametrize("classifier", [None, "short", 1])
def test_dspark_verify_routing_config_rejects_implicit_policy_or_context(policy, classifier):
    from gllm.speculative.dspark_verify import DSparkVerifyEagerConfig
    with pytest.raises(ValueError, match="explicit Eager"):
        DSparkVerifyEagerConfig(policy, classifier)


def test_dspark_verify_routing_startup_disabled_has_no_observer_or_factory_work():
    from gllm.speculative.mtp import MtpMixin
    runner = MtpMixin()
    runner._init_dspark_verify_eager()
    assert runner._dspark_verify_eager_config is None
    assert runner._dspark_verify_eager_state is None
    assert not hasattr(runner, "_dspark_confidence_observer")
    with pytest.raises(RuntimeError, match="already frozen"):
        runner._init_dspark_verify_eager()


def test_dspark_verify_routing_startup_freezes_explicit_config_and_observer():
    runner, args, calls, executed, config = _eager_routing_runner()
    assert runner._dspark_verify_eager_config is runner._dspark_verify_startup_config is config
    assert runner._dspark_confidence_observer is args["observer"]
    assert calls == executed == []
    with pytest.raises(RuntimeError, match="already frozen"):
        runner._init_dspark_verify_eager()


@pytest.mark.parametrize("change", [
    "backend", "disabled", "drafter", "overlap", "graph", "piecewise",
    "tp", "pp", "dp", "async", "observer", "replacement_observer", "arena",
    "verify_graph", "draft_graph", "sampled_graph",
])
def test_dspark_verify_routing_startup_rejects_unsupported_before_factory(change):
    runner, args, calls, executed, _ = _eager_routing_runner(initialize=False)
    entered = []
    type(runner)._dspark_verify_config_factory = staticmethod(lambda owner: entered.append(True))
    if change in ("backend", "disabled", "drafter", "async", "observer", "replacement_observer",
                  "arena", "verify_graph", "draft_graph", "sampled_graph"):
        if change == "backend":
            runner.dspark_enabled = False
        elif change == "disabled":
            runner.mtp_enabled = False
        elif change == "drafter":
            runner._dspark_drafter = None
        elif change == "async":
            runner._mtp_async_publish = True
        elif change == "observer":
            runner._dspark_confidence_observer = None
        elif change == "replacement_observer":
            runner._dspark_confidence_startup_observer = object()
        elif change == "arena":
            runner.memory_manager.segment = object()
        elif change == "verify_graph":
            runner._mtp_verify_graph = True
        elif change == "draft_graph":
            runner._dspark_draft_graphs = {1: object()}
        else:
            runner._dspark_sampled_graphs = {1: object()}
    else:
        name, value = {
            "overlap": ("overlap_scheduling", True), "graph": ("disable_cuda_graph", False),
            "piecewise": ("piecewise_cuda_graph", True),
            "tp": ("tp_size", 2), "pp": ("pp_size", 2), "dp": ("dp_size", 2),
        }[change]
        setattr(runner.config, name, value)
    with pytest.raises(ValueError, match="strict Eager"):
        runner._init_dspark_verify_eager()
    assert entered == calls == executed == []
    assert runner._dspark_verify_eager_config is None


@pytest.mark.parametrize("factory", [1, staticmethod(lambda owner: None), staticmethod(lambda owner: object())])
def test_dspark_verify_routing_bad_factory_never_enables_policy(factory):
    runner, _, _, _, _ = _eager_routing_runner(initialize=False)
    type(runner)._dspark_verify_config_factory = factory
    with pytest.raises(ValueError):
        runner._init_dspark_verify_eager()
    assert runner._dspark_verify_eager_config is None


def test_dspark_verify_routing_executes_and_counts_only_successful_same_cohort_steps():
    runner, args, calls, executed, _ = _eager_routing_runner()
    snapshot = args["observer"].verify_snapshot(args["seqs"])
    assert runner._dspark_run_dynamic_eager(args["seqs"]) == [[9]]
    assert runner._dspark_verify_eager_state[3:] == (1, 1)
    assert runner._dspark_run_dynamic_eager(args["seqs"]) == [[9]]
    assert runner._dspark_verify_eager_state[3:] == (1, 2)
    assert executed == [1, 1] and len(calls) == 2
    assert args["observer"].verify_snapshot(args["seqs"]) == snapshot
    assert args["observer"].drain() == []  # routing never publishes history


def test_dspark_verify_routing_minimum_hold_is_owned_by_executed_cohort():
    runner, args, _, executed, _ = _eager_routing_runner(policy_change=dict(min_hold_steps=2))
    for _ in range(3):
        runner._dspark_run_dynamic_eager(args["seqs"])
    assert executed == [3, 3, 1]
    assert runner._dspark_verify_eager_state[3:] == (1, 1)


@pytest.mark.parametrize("change", ["owner", "epoch", "temperature", "top_k", "top_p", "penalty"])
def test_dspark_verify_routing_cohort_changes_do_not_inherit_hold_counter(change):
    runner, args, _, _, _ = _eager_routing_runner()
    runner._dspark_run_dynamic_eager(args["seqs"])
    runner._dspark_run_dynamic_eager(args["seqs"])
    seq = args["seqs"][0]
    if change == "owner":
        replacement = _confidence_seq(seq.seq_id)
        replacement.computed_prompt, replacement.output_len = True, 32
        args["seqs"][0] = replacement
    else:
        name, value = {
            "epoch": ("_cache_epoch", 1), "temperature": ("temperature", .7),
            "top_k": ("top_k", -1), "top_p": ("top_p", .8),
            "penalty": ("repetition_penalty", 1.1),
        }[change]
        setattr(seq, name, value)
    runner._dspark_run_dynamic_eager(args["seqs"])
    assert runner._dspark_verify_eager_state[3:] == (3, 1)


def test_dspark_verify_routing_reorder_and_cost_class_start_new_cohort():
    from gllm.speculative.dspark_verify import DSparkVerifyDecision
    context = ["short"]
    runner, args, _, _, _ = _eager_routing_runner(context_class=lambda seqs: context[0])
    seq = _confidence_seq(2)
    seq.computed_prompt = True
    seqs = [*args["seqs"], seq]
    controls = []
    def execute(rows, **kw):
        controls.append((kw["current_length"], kw["held_steps"], kw["cost_key"]))
        return [[9]] * len(rows), DSparkVerifyDecision(1, "synthetic")
    runner._dspark_step_dynamic_eager = execute
    for rows in (seqs, seqs, seqs[::-1]):
        runner._dspark_run_dynamic_eager(rows)
    context[0] = "long"
    runner._dspark_run_dynamic_eager(seqs[::-1])
    assert [row[:2] for row in controls] == [(3, 0), (1, 1), (3, 0), (3, 0)]
    assert controls[-1][2] == ("synthetic-profile", "eager", 2, "long", 2)


@pytest.mark.parametrize("failure", ["context", "execute"])
def test_dspark_verify_routing_failure_preserves_previous_execution_control(failure):
    failing = [False]
    def context(seqs):
        if failing[0]:
            raise RuntimeError("injected routing failure")
        return "short"
    runner, args, _, _, _ = _eager_routing_runner(context_class=context)
    runner._dspark_run_dynamic_eager(args["seqs"])
    previous, decision = runner._dspark_verify_eager_state, runner._dspark_verify_last_decision
    if failure == "context":
        failing[0] = True
    else:
        def fail(*a, **kw):
            raise RuntimeError("injected routing failure")
        runner._dspark_step_dynamic_eager = fail
    with pytest.raises(RuntimeError, match="routing failure"):
        runner._dspark_run_dynamic_eager(args["seqs"])
    assert runner._dspark_verify_eager_state is previous
    assert runner._dspark_verify_last_decision is decision


@pytest.mark.parametrize("context", ["", 7, object()])
def test_dspark_verify_routing_invalid_context_rejects_before_execution(context):
    runner, args, calls, executed, _ = _eager_routing_runner(context_class=lambda seqs: context)
    with pytest.raises(ValueError, match="context classifier"):
        runner._dspark_run_dynamic_eager(args["seqs"])
    assert calls == executed == [] and runner._dspark_verify_eager_state is None


def test_dspark_verify_routing_unprofiled_context_falls_back_without_prediction():
    runner, args, calls, executed, _ = _eager_routing_runner(context_class=lambda seqs: None)
    assert runner._dspark_run_dynamic_eager(args["seqs"]) == [[9]]
    assert executed == [3] and calls == []
    assert runner._dspark_verify_last_decision.reason == "cost_context_mismatch"


def test_dspark_verify_routing_control_never_retains_request_owner():
    import gc
    import weakref
    runner, args, _, _, _ = _eager_routing_runner()
    runner._dspark_run_dynamic_eager(args["seqs"])
    owner = weakref.ref(args["seqs"][0])
    args["seqs"].clear()
    gc.collect()
    assert owner() is None


@pytest.mark.parametrize("change", ["late", "replaced", "pending", "observer", "changed_observer"])
def test_dspark_verify_routing_invalid_runtime_rejects_before_context(change):
    entered = []
    runner, args, _, _, config = _eager_routing_runner(context_class=lambda seqs: entered.append(True))
    if change == "late":
        runner._dspark_verify_startup_frozen = False
    elif change == "replaced":
        from dataclasses import replace
        runner._dspark_verify_eager_config = replace(config)
    elif change == "pending":
        runner._dspark_confidence_sync_pending = object()
    else:
        runner._dspark_confidence_observer = None if change == "observer" else object()
    with pytest.raises((ValueError, RuntimeError)):
        runner._dspark_run_dynamic_eager(args["seqs"])
    assert entered == []


def _eager_routing_worker(monkeypatch, *, enabled=True):
    import gllm.workers.worker as module
    runner, args, calls, executed, _ = _eager_routing_runner()
    if not enabled:
        runner._dspark_verify_eager_config = None
    seqs, trace = args["seqs"], []
    runner.input_data = SimpleNamespace(num_prefills=0, num_decodes=len(seqs))
    runner.mtp_begin_iter = lambda *a, **kw: trace.append("begin")
    runner.mtp_prep_eligible = lambda rows: True
    runner.prepare_input_mtp = lambda rows: trace.append("prepare_mtp")
    runner.prepare_input = lambda rows: trace.append("prepare_full")
    runner.step_once = lambda: trace.append("fixed") or [[8]]
    runner.last_logprobs = None
    worker = module.Worker.__new__(module.Worker)
    worker.model_runner = runner
    queued = []
    worker.scheduler = SimpleNamespace(
        schedule_once=lambda: seqs,
        add_next_tokens=lambda tokens, logprobs: queued.append(tokens),
    )
    worker._build_schedule_payload = lambda rows: None
    for name, value in (
        ("is_dp_attn", False), ("is_last_pp_rank", True), ("is_output_rank", True),
        ("get_pp_size", 1), ("get_tp_size", 1),
    ):
        monkeypatch.setattr(module, name, lambda value=value: value)
    return worker, runner, args, calls, executed, trace, queued


def test_dspark_verify_routing_actual_worker_dispatches_and_queues_dynamic_tokens(monkeypatch):
    worker, runner, args, calls, executed, trace, queued = _eager_routing_worker(monkeypatch)
    worker.schedule_forward()
    assert trace == ["begin", "prepare_mtp"]
    assert executed == [1] and len(calls) == 1 and queued == [[[9]]]
    assert runner._dspark_verify_eager_state[3:] == (1, 1)
    assert args["observer"].drain() == []


def test_dspark_verify_routing_actual_worker_disabled_keeps_original_step(monkeypatch):
    worker, runner, _, calls, executed, trace, queued = _eager_routing_worker(monkeypatch, enabled=False)
    runner._dspark_run_dynamic_eager = lambda rows: pytest.fail("disabled dynamic route")
    worker.schedule_forward()
    assert trace == ["begin", "prepare_mtp", "fixed"] and queued == [[[8]]]
    assert calls == executed == []


@pytest.mark.parametrize("boundary", ["prefill", "mixed", "idle"])
def test_dspark_verify_routing_worker_boundaries_reset_control_not_history(monkeypatch, boundary):
    worker, runner, args, _, _, trace, queued = _eager_routing_worker(monkeypatch)
    runner._dspark_run_dynamic_eager(args["seqs"])
    history = args["observer"].verify_snapshot(args["seqs"])
    if boundary == "idle":
        worker.scheduler.schedule_once = lambda: []
    elif boundary == "prefill":
        args["seqs"][-1].computed_prompt = False
        runner.input_data.num_prefills, runner.input_data.num_decodes = 1, 0
    else:
        prefill = _confidence_seq(2)
        prefill.computed_prompt = False
        args["seqs"].append(prefill)
        runner.input_data.num_prefills = 1
    worker.schedule_forward()
    assert runner._dspark_verify_eager_state is None
    after = args["observer"].verify_snapshot(args["seqs"][:len(history)])
    if boundary == "mixed":
        assert after[0][0] == history[0][0] and after[0][1] == history[0][1] + 1
        assert after[0][2] is history[0][2]
    else:
        assert after == history
    assert trace == ([] if boundary == "idle" else ["begin", "prepare_mtp", "fixed"])
    assert queued == ([] if boundary == "idle" else [[[8]]])


def test_dspark_verify_routing_mixed_forward_failure_does_not_age_history(monkeypatch):
    worker, runner, args, _, _, _, _ = _eager_routing_worker(monkeypatch)
    runner.input_data.num_prefills = 1
    history = args["observer"].verify_snapshot(args["seqs"])
    prefill = _confidence_seq(2)
    prefill.computed_prompt = False
    args["seqs"].append(prefill)
    def fail():
        raise RuntimeError("injected mixed failure")
    runner.step_once = fail
    with pytest.raises(RuntimeError, match="mixed failure"):
        worker.schedule_forward()
    assert args["observer"].verify_snapshot(args["seqs"][:len(history)]) == history
    assert runner._dspark_verify_eager_state is None


def test_dspark_verify_routing_worker_mixed_cannot_bypass_frozen_observer(monkeypatch):
    worker, runner, _, _, _, trace, queued = _eager_routing_worker(monkeypatch)
    runner.input_data.num_prefills = 1
    runner._dspark_confidence_observer = None
    with pytest.raises(RuntimeError, match="observer must be frozen"):
        worker.schedule_forward()
    assert "fixed" not in trace and queued == []


def _verify_graph_capture_runner(monkeypatch, k=3):
    import contextlib
    import gllm.speculative.mtp as module
    runner = module.MtpMixin()
    runner.dspark_enabled = True
    runner._dspark_drafter = object()
    runner.speculative_num_draft_tokens = k
    runner.capture_sizes = [4, 2, 1]
    runner.max_num_batched_tokens = 8
    runner._verify_size_to_graph = {}
    trace = []
    runner._create_dummy_verify_seqs = lambda bucket, qlen: (bucket, qlen)
    runner.input_data = SimpleNamespace(cal_and_set_input=lambda seqs: trace.append(("prepare", seqs)))
    runner.forward = lambda: trace.append(("forward",))
    runner._capture_verify_head_kv = lambda bucket, qlen: trace.append(("kv", bucket, qlen))
    runner._drop_dummy_verify_cache = lambda: trace.append(("drop",))
    monkeypatch.setattr(module, "get_local_rank", lambda: 1)
    monkeypatch.setattr(module.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(module.torch.cuda, "CUDAGraph", lambda: object())
    monkeypatch.setattr(module.torch.cuda, "graph", lambda **kw: contextlib.nullcontext())
    return runner, trace


@pytest.mark.parametrize("k", [1, 3, 7])
def test_dspark_verify_graph_shapes_capture_only_registered_positive_lengths(monkeypatch, k):
    runner, trace = _verify_graph_capture_runner(monkeypatch, k)
    lengths = tuple(sorted({1, min(3, k), k}))
    runner._capture_verify_graphs("pool", "stream", verify_lengths=lengths)
    expected = {(bucket, length) for length in lengths for bucket in (1, 2, 4)
                if bucket * (length + 1) <= 8}
    assert set(runner._dspark_verify_graphs) == expected
    assert set(runner._verify_size_to_graph) == {b for b, length in expected if length == k}
    assert all(runner._verify_size_to_graph[b] is runner._dspark_verify_graphs[b, k]
               for b in runner._verify_size_to_graph)
    assert {(row[1], row[2] - 1) for row in trace if row[0] == "kv"} == expected
    assert sum(row[0] == "drop" for row in trace) == len(expected)


def test_dspark_verify_graph_shapes_default_keeps_legacy_dictionary(monkeypatch):
    runner, trace = _verify_graph_capture_runner(monkeypatch)
    runner.dspark_enabled = False
    runner._capture_verify_graphs("pool", "stream")
    assert set(runner._verify_size_to_graph) == {1, 2}
    assert not hasattr(runner, "_dspark_verify_graphs")
    assert [row for row in trace if row[0] == "kv"] == [("kv", 2, 4), ("kv", 1, 4)]


@pytest.mark.parametrize("lengths", [(), (0, 3), (1,), (1, 1, 3), (2, 3), (True, 3), (4, 3)])
def test_dspark_verify_graph_shapes_invalid_lengths_fail_before_capture(monkeypatch, lengths):
    runner, trace = _verify_graph_capture_runner(monkeypatch)
    with pytest.raises(ValueError):
        runner._capture_verify_graphs("pool", "stream", verify_lengths=lengths)
    assert trace == [] and runner._verify_size_to_graph == {}
    assert not hasattr(runner, "_dspark_verify_graphs")


@pytest.mark.parametrize("change", ["mtp", "drafter", "legacy_graph", "width_graph"])
def test_dspark_verify_graph_shapes_reject_unsupported_or_recapture(monkeypatch, change):
    runner, trace = _verify_graph_capture_runner(monkeypatch)
    if change == "mtp":
        runner.dspark_enabled = False
    elif change == "drafter":
        runner._dspark_drafter = None
    elif change == "legacy_graph":
        runner._verify_size_to_graph = {1: object()}
    else:
        runner._dspark_verify_graphs = {(1, 3): object()}
    with pytest.raises(ValueError):
        runner._capture_verify_graphs("pool", "stream", verify_lengths=(1, 3))
    assert trace == []


@pytest.mark.parametrize("length,nd,expected_bucket", [(1, 1, 2), (1, 3, 4), (3, 1, 1)])
def test_dspark_verify_graph_shapes_actual_target_uses_matching_length(monkeypatch, length, nd, expected_bucket):
    import torch
    from gllm.speculative.mtp import MtpMixin
    runner = MtpMixin()
    runner.speculative_num_draft_tokens = 3
    runner.dspark_enabled = runner._mtp_verify_graph = True
    replayed = []
    runner.output_hidden_states = torch.empty((32, 2))
    def graph(bucket, width):
        def replay():
            replayed.append((bucket, width))
            runner.output_hidden_states.fill_(10 * bucket + width)
        return SimpleNamespace(replay=replay)
    runner._verify_size_to_graph = {1: graph(1, 3)}
    runner._dspark_verify_graphs = {(2, 1): graph(2, 1), (4, 1): graph(4, 1)}
    runner._mtp_gpu_prep_batch = lambda *args: None
    runner._drafts_host = lambda drafts, count, width: drafts
    runner._create_dummy_verify_seqs = lambda count, qlen: [SimpleNamespace() for _ in range(count)]
    prepared = []
    runner.prepare_input = lambda rows: prepared.append(rows)
    runner._drop_dummy_verify_cache = lambda: None
    runner.model = SimpleNamespace(logits_from_hidden=lambda hidden: hidden.clone())
    seqs = [SimpleNamespace() for _ in range(nd)]
    observations = [SimpleNamespace(execution_signature=()) for _ in seqs]
    result = runner._mtp_verify_target(
        seqs, [5] * nd, [7] * nd, [7] * nd, [[1] * length for _ in seqs],
        nd, length, [], False, confidence_rows=observations)
    assert replayed == [(expected_bucket, length)]
    assert len(prepared[0]) == expected_bucket
    assert result.hidden.shape == (nd * (length + 1), 2)
    assert torch.all(result.hidden == 10 * expected_bucket + length)
    assert all(row.execution_signature == ("verify_graph", expected_bucket, nd * (length + 1), 0)
               for row in observations)


def test_dspark_verify_graph_shapes_missing_length_never_replays_another_width():
    from gllm.speculative.mtp import MtpMixin
    runner = MtpMixin()
    runner.speculative_num_draft_tokens, runner.dspark_enabled = 7, True
    runner._verify_size_to_graph = {4: object()}
    runner._dspark_verify_graphs = {(4, 3): object()}
    assert runner._verify_forward_graph([], [], [], [], 1, 1) is None
    assert runner._verify_graphs_for_length(7) is runner._verify_size_to_graph
    runner.dspark_enabled = False
    assert runner._verify_graphs_for_length(3) == {}


def _verify_graph_startup_runner(monkeypatch, lengths=(1, 3)):
    from gllm.speculative.mtp import MtpMixin
    original, trace = _verify_graph_capture_runner(monkeypatch)
    class Runner(MtpMixin):
        pass
    runner = Runner()
    runner.__dict__.update(original.__dict__)
    runner.mtp_enabled = runner._mtp_verify_graph = True
    runner.config = SimpleNamespace(disable_cuda_graph=False, overlap_scheduling=False,
        piecewise_cuda_graph=False, tp_size=1, pp_size=1, dp_size=1)
    runner.memory_manager = SimpleNamespace(segment=None)
    Runner._dspark_verify_graph_lengths_factory = staticmethod(lambda owner: lengths)
    return runner, trace


def test_dspark_verify_graph_startup_disabled_does_not_query_cuda():
    from gllm.speculative.mtp import MtpMixin
    runner = MtpMixin()
    runner._dspark_verify_graph_memory = lambda: pytest.fail("disabled memory query")
    runner._init_dspark_verify_graph_lengths()
    assert runner._dspark_verify_startup_lengths is None
    assert not hasattr(runner, "_dspark_verify_capture_memory")


@pytest.mark.parametrize("lengths", [None, [1, 3], (), (0, 3), (1, 1, 3), (2, 3), (True, 3), (1,)])
def test_dspark_verify_graph_startup_rejects_invalid_registered_lengths(monkeypatch, lengths):
    runner, trace = _verify_graph_startup_runner(monkeypatch, lengths)
    with pytest.raises(ValueError, match="positive lengths"):
        runner._init_dspark_verify_graph_lengths()
    assert trace == [] and runner._dspark_verify_startup_lengths is None


@pytest.mark.parametrize("invalid", [
    "backend", "disabled", "drafter", "eager", "overlap", "piecewise", "tp", "pp", "dp",
    "graph_off", "arena", "busy", "captured",
])
def test_dspark_verify_graph_startup_rejects_unsupported_before_factory(monkeypatch, invalid):
    runner, trace = _verify_graph_startup_runner(monkeypatch)
    called = []
    type(runner)._dspark_verify_graph_lengths_factory = staticmethod(lambda owner: called.append(True))
    if invalid == "backend":
        runner.dspark_enabled = False
    elif invalid == "disabled":
        runner.mtp_enabled = False
    elif invalid == "drafter":
        runner._dspark_drafter = None
    elif invalid == "graph_off":
        runner._mtp_verify_graph = False
    elif invalid == "arena":
        runner.memory_manager.segment = object()
    elif invalid == "busy":
        runner._mtp_async_state = SimpleNamespace(_busy=[True], seq_ids=())
    elif invalid == "captured":
        runner._verify_size_to_graph = {1: object()}
    else:
        name, value = {
            "eager": ("disable_cuda_graph", True), "overlap": ("overlap_scheduling", True),
            "piecewise": ("piecewise_cuda_graph", True), "tp": ("tp_size", 2),
            "pp": ("pp_size", 2), "dp": ("dp_size", 2),
        }[invalid]
        setattr(runner.config, name, value)
    with pytest.raises(ValueError, match="fresh single-rank"):
        runner._init_dspark_verify_graph_lengths()
    assert called == trace == []


def test_dspark_verify_graph_startup_freezes_once_and_rejects_capture_override(monkeypatch):
    runner, trace = _verify_graph_startup_runner(monkeypatch, (3, 1))
    runner._init_dspark_verify_graph_lengths()
    assert runner._dspark_verify_startup_lengths == (1, 3)
    assert runner._dspark_verify_capture_memory == []
    with pytest.raises(RuntimeError, match="already frozen"):
        runner._init_dspark_verify_graph_lengths()
    with pytest.raises(ValueError, match="replace frozen"):
        runner._capture_verify_graphs("pool", "stream", verify_lengths=(3,))
    assert trace == []


def test_dspark_verify_graph_startup_normal_capture_uses_frozen_shapes_and_records_memory(monkeypatch):
    import gllm.runtime.cuda_graph as module
    import gllm.distributed as distributed
    import torch
    runner, trace = _verify_graph_startup_runner(monkeypatch)
    runner._init_dspark_verify_graph_lengths()
    type(runner)._dspark_verify_graph_lengths_factory = staticmethod(lambda owner: pytest.fail("late factory"))
    runner._full_cuda_graph_on = runner._mtp_draft_graph = False
    runner._piecewise_runner = None
    runner.profile_run = lambda stream: trace.append(("profile", stream))
    runner._capture_dspark_draft_graphs = lambda *args: trace.append(("draft", tuple(sorted(runner._verify_size_to_graph))))
    samples = []
    def memory():
        sample = (len(samples), 100, 200, 300)
        samples.append(sample)
        return sample
    runner._dspark_verify_graph_memory = memory
    monkeypatch.setattr(module, "get_local_rank", lambda: 1)
    monkeypatch.setattr(module, "is_dp_attn", lambda: False)
    monkeypatch.setattr(distributed, "get_custom_allreduce", lambda: None, raising=False)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: "pool")
    module.CudaGraphMixin.capture_graph(runner, stream="stream")
    assert trace[0] == ("profile", "stream")
    assert trace[-1] == ("draft", (1, 2))  # Draft remains bounded by fixed K.
    recorded = runner._dspark_verify_capture_memory
    assert {(b, length) for b, length, _, _ in recorded} == set(runner._dspark_verify_graphs)
    assert len(samples) == 2 * len(recorded)
    assert all(before[0] + 1 == after[0] for _, _, before, after in recorded)


def test_dspark_verify_graph_startup_manual_capture_has_no_memory_recording(monkeypatch):
    runner, _ = _verify_graph_capture_runner(monkeypatch)
    runner._dspark_verify_graph_memory = lambda: pytest.fail("unconfigured memory query")
    runner._capture_verify_graphs("pool", "stream", verify_lengths=(1, 3))
    assert not hasattr(runner, "_dspark_verify_capture_memory")


def test_dspark_verify_graph_startup_disabled_freeze_cannot_be_enabled_late(monkeypatch):
    runner, trace = _verify_graph_capture_runner(monkeypatch)
    runner._init_dspark_verify_graph_lengths()
    with pytest.raises(ValueError, match="after fixed startup"):
        runner._capture_verify_graphs("pool", "stream", verify_lengths=(1, 3))
    assert trace == [] and runner._verify_size_to_graph == {}


def _graph_history_policy_fixture():
    from dataclasses import replace
    args, calls = _runtime_verify_policy_fixture()
    old_key = args["cost_key"]
    key = (old_key[0], "graph", 2, old_key[3], 1)
    args.update(cost_key=key, execution_mode="graph", allowed_lengths=(1, 3))
    args["policy"] = replace(args["policy"], costs={
        (key, length): args["policy"].costs[(old_key, length)] for length in (1, 3)})
    return args, calls


def test_dspark_verify_graph_policy_adapter_uses_graph_bucket_without_zero_cost():
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _graph_history_policy_fixture()
    observer, seq = args["observer"], args["seqs"][0]
    before = observer.verify_snapshot([seq])
    result = choose_dspark_verify_from_history(**args)
    assert result.verify_length == 1 and result.reason == "best_score"
    assert [row[0] for row in result.scores] == [1, 3]
    assert len(calls) == 1 and observer.verify_snapshot([seq]) == before


@pytest.mark.parametrize("change", ["eager", "small_bucket", "logical_batch", "profile", "context"])
def test_dspark_verify_graph_policy_adapter_never_reuses_wrong_cost_context(change):
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _graph_history_policy_fixture()
    key = list(args["cost_key"])
    if change == "eager":
        key[1] = "eager"
    elif change == "small_bucket":
        key[2] = 0
    elif change == "logical_batch":
        key[4] = 2
    elif change == "profile":
        key[0] = "other"
    else:
        key[3] = "other"
    args["cost_key"] = tuple(key)
    result = choose_dspark_verify_from_history(**args)
    assert result.verify_length == 3 and not calls
    assert result.reason == ("missing_cost" if change == "context" else "cost_context_mismatch")


@pytest.mark.parametrize("allowed", [(), (1,), (1, 1, 3), (False, 3), (2, 3), (0, 4, 3)])
def test_dspark_verify_graph_policy_adapter_rejects_invalid_shapes_before_history(allowed):
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _graph_history_policy_fixture()
    args["allowed_lengths"] = allowed
    with pytest.raises(ValueError, match="executable"):
        choose_dspark_verify_from_history(**args)
    assert calls == []


def _dynamic_graph_policy_runner():
    from types import SimpleNamespace
    runner, _, _, _ = _dspark_zero_runner()
    args, calls = _graph_history_policy_fixture()
    seqs, observer = args["seqs"], args["observer"]
    runner.config.disable_cuda_graph = False
    runner._mtp_verify_graph = True
    runner._dspark_verify_graph_lengths_frozen = True
    runner._dspark_verify_startup_lengths = (1, 3)
    runner._dspark_verify_graphs = {(2, 1): object(), (2, 3): object()}
    runner._verify_size_to_graph = {2: runner._dspark_verify_graphs[(2, 3)]}
    runner._dspark_confidence_observer = observer
    runner._dspark_confidence_startup_observer = observer
    runner._dspark_confidence_startup_frozen = True
    runner.input_data = SimpleNamespace(seqs=seqs, num_decodes=1, num_prefills=0)
    runner._mtp_can_sample = True
    runner._mtp_sparse_eligible = lambda rows: True
    for name in ("mtp_speculate_batch", "mtp_sampling_compatible",
                 "mtp_context_compatible", "mtp_relay_ready"):
        setattr(runner, name, lambda *a: True)
    trace = []
    runner._mtp_relay_inputs = lambda rows: ([1], None)
    runner.prepare_input_mtp = lambda rows: trace.append("prepare")
    runner._dspark_decode_observed_sync = lambda hidden, anchors, rows, verify_length: (
        trace.append(verify_length) or [[9]])
    return runner, args, calls, trace


def _launch_graph_policy(runner, args):
    return runner._dspark_step_dynamic_graph(args["seqs"], policy=args["policy"],
        cost_key=args["cost_key"], current_length=args["current_length"], held_steps=args["held_steps"])


def test_dspark_verify_graph_policy_executes_only_selected_existing_graph():
    runner, args, calls, trace = _dynamic_graph_policy_runner()
    tokens, decision = _launch_graph_policy(runner, args)
    assert tokens == [[9]] and decision.verify_length == 1
    assert trace == ["prepare", 1] and len(calls) == 1


@pytest.mark.parametrize("change", ["missing", "different_bucket", "unregistered"])
def test_dspark_verify_graph_policy_excludes_nonmatching_shapes(change):
    from dataclasses import replace
    runner, args, calls, trace = _dynamic_graph_policy_runner()
    if change == "missing":
        runner._dspark_verify_graphs.pop((2, 1))
    elif change == "different_bucket":
        runner._dspark_verify_graphs.pop((2, 1))
        runner._dspark_verify_graphs[(4, 1)] = object()
    else:
        runner._dspark_verify_startup_lengths = (3,)
    # Cost evidence for excluded shapes is neither required nor consulted.
    key = args["cost_key"]
    args["policy"] = replace(args["policy"], costs={(key, 3): args["policy"].costs[(key, 3)]})
    _, result = _launch_graph_policy(runner, args)
    assert result.verify_length == 3 and [row[0] for row in result.scores] == [3]
    assert trace == ["prepare", 3] and len(calls) == 1


@pytest.mark.parametrize("key", [
    ("synthetic-profile", "eager", 2, "short", 1),
    ("synthetic-profile", "graph", 4, "short", 1),
    ("synthetic-profile", "graph", True, "short", 1),
    ("synthetic-profile", "graph", 2, "short", 2),
    None,
])
def test_dspark_verify_graph_policy_bad_physical_context_falls_back_before_predict(key):
    runner, args, calls, trace = _dynamic_graph_policy_runner()
    args["cost_key"] = key
    _, result = _launch_graph_policy(runner, args)
    assert (result.verify_length, result.reason) == (3, "cost_context_mismatch")
    assert trace == ["prepare", 3] and not calls


@pytest.mark.parametrize("gate", ["mtp_speculate_batch", "mtp_sampling_compatible",
                                  "mtp_context_compatible", "mtp_relay_ready"])
def test_dspark_verify_graph_policy_ineligible_reuses_ordinary_decode(gate):
    runner, args, calls, trace = _dynamic_graph_policy_runner()
    setattr(runner, gate, lambda *a: False)
    runner._dspark_step_plain_decode = lambda seqs, observer: trace.append("ordinary") or [[8]]
    tokens, result = _launch_graph_policy(runner, args)
    assert tokens == [[8]] and result.verify_length == 0
    assert result.reason == "ineligible_speculation" and trace == ["ordinary"] and not calls


@pytest.mark.parametrize("failure", ["predict", "execute"])
def test_dspark_verify_graph_policy_failure_does_not_mutate_control_or_history(failure):
    from dataclasses import replace
    runner, args, calls, trace = _dynamic_graph_policy_runner()
    old = args["observer"].verify_snapshot(args["seqs"])
    def fail(*a, **kw):
        raise RuntimeError("injected graph policy failure")
    if failure == "predict":
        args["policy"] = replace(args["policy"], predictor=fail)
    else:
        runner._dspark_decode_observed_sync = fail
    with pytest.raises(RuntimeError, match="graph policy"):
        _launch_graph_policy(runner, args)
    assert (args["current_length"], args["held_steps"]) == (3, 0)
    assert args["observer"].verify_snapshot(args["seqs"]) == old
    assert all(type(item) is not int for item in trace)


@pytest.mark.parametrize("control", [(True, 0), (4, 0), (3, -1), (3, True)])
def test_dspark_verify_graph_policy_bad_control_rejects_before_prediction(control):
    runner, args, calls, trace = _dynamic_graph_policy_runner()
    args["current_length"], args["held_steps"] = control
    with pytest.raises(ValueError, match="control state"):
        _launch_graph_policy(runner, args)
    assert not calls and not trace


def _graph_routing_runner(*, initialize=True, context_class=None, policy_change=None,
                          draft_graph=False):
    from dataclasses import replace
    from gllm.speculative.mtp import MtpMixin
    from gllm.speculative.dspark_verify import DSparkVerifyGraphConfig
    old, args, calls, trace = _dynamic_graph_policy_runner()
    class Runner(MtpMixin):
        pass
    runner = Runner()
    runner.__dict__.update(old.__dict__)
    runner.memory_manager = SimpleNamespace(segment=None)
    runner._mtp_draft_graph = False
    graphs, fixed = runner._dspark_verify_graphs, runner._verify_size_to_graph
    runner._dspark_verify_graphs, runner._verify_size_to_graph = {}, {}
    policy = args["policy"] if policy_change is None else replace(args["policy"], **policy_change)
    config = DSparkVerifyGraphConfig(policy, context_class or (lambda rows: "short"),
                                    draft_graph=draft_graph)
    if draft_graph:
        runner._mtp_gpu_prep, runner._mtp_gpu_prep_on = SimpleNamespace(), True
    Runner._dspark_verify_graph_config_factory = staticmethod(lambda owner: config)
    if initialize:
        runner._init_dspark_verify_graph_policy()
        runner._dspark_verify_graphs, runner._verify_size_to_graph = graphs, fixed
    return runner, args, calls, trace, config


@pytest.mark.parametrize("policy", [None, object()])
@pytest.mark.parametrize("classifier", [None, "short", 1])
def test_dspark_verify_graph_routing_config_requires_explicit_policy(policy, classifier):
    from gllm.speculative.dspark_verify import DSparkVerifyGraphConfig
    with pytest.raises(ValueError, match="explicit Graph"):
        DSparkVerifyGraphConfig(policy, classifier)


def test_dspark_verify_graph_routing_disabled_startup_needs_no_observer_or_cuda():
    from gllm.speculative.mtp import MtpMixin
    runner = MtpMixin()
    runner._init_dspark_verify_graph_policy()
    assert runner._dspark_verify_graph_config is None
    assert runner._dspark_verify_graph_state is None
    assert not hasattr(runner, "_dspark_confidence_observer")
    with pytest.raises(RuntimeError, match="already frozen"):
        runner._init_dspark_verify_graph_policy()


def test_dspark_verify_graph_routing_freezes_config_and_shape_identity():
    runner, args, calls, trace, config = _graph_routing_runner()
    assert runner._dspark_verify_graph_configuration() is config
    assert runner._dspark_verify_graph_policy_lengths is runner._dspark_verify_startup_lengths
    assert not calls and not trace
    with pytest.raises(RuntimeError, match="already frozen"):
        runner._init_dspark_verify_graph_policy()


@pytest.mark.parametrize("change", [
    "backend", "disabled", "drafter", "eager", "overlap", "piecewise", "tp", "pp", "dp",
    "verify_off", "draft_on", "observer", "observer_unfrozen", "observer_replaced",
    "lengths_unfrozen", "lengths_missing", "lengths_without_k", "arena", "captured",
    "busy", "pending", "async", "other_policy",
])
def test_dspark_verify_graph_routing_startup_rejects_before_factory(change):
    runner, _, calls, trace, _ = _graph_routing_runner(initialize=False)
    entered = []
    type(runner)._dspark_verify_graph_config_factory = staticmethod(lambda owner: entered.append(True))
    if change in ("eager", "overlap", "piecewise", "tp", "pp", "dp"):
        name, value = {
            "eager": ("disable_cuda_graph", True), "overlap": ("overlap_scheduling", True),
            "piecewise": ("piecewise_cuda_graph", True), "tp": ("tp_size", 2),
            "pp": ("pp_size", 2), "dp": ("dp_size", 2),
        }[change]
        setattr(runner.config, name, value)
    elif change == "arena":
        runner.memory_manager.segment = object()
    elif change == "busy":
        runner._mtp_async_state = SimpleNamespace(_busy=[True, False], seq_ids=())
    else:
        name, value = {
            "backend": ("dspark_enabled", False), "disabled": ("mtp_enabled", False),
            "drafter": ("_dspark_drafter", None), "verify_off": ("_mtp_verify_graph", False),
            "draft_on": ("_mtp_draft_graph", True), "observer": ("_dspark_confidence_observer", None),
            "observer_unfrozen": ("_dspark_confidence_startup_frozen", False),
            "observer_replaced": ("_dspark_confidence_startup_observer", object()),
            "lengths_unfrozen": ("_dspark_verify_graph_lengths_frozen", False),
            "lengths_missing": ("_dspark_verify_startup_lengths", None),
            "lengths_without_k": ("_dspark_verify_startup_lengths", (1,)),
            "captured": ("_verify_size_to_graph", {2: object()}),
            "pending": ("_dspark_confidence_sync_pending", object()),
            "async": ("_mtp_async_publish", True),
            "other_policy": ("_dspark_verify_eager_config", object()),
        }[change]
        setattr(runner, name, value)
    with pytest.raises(ValueError, match="startup"):
        runner._init_dspark_verify_graph_policy()
    assert entered == calls == trace == []
    assert runner._dspark_verify_graph_config is None


@pytest.mark.parametrize("factory", [1, staticmethod(lambda owner: None), staticmethod(lambda owner: object())])
def test_dspark_verify_graph_routing_bad_factory_never_enables(factory):
    runner, _, _, _, _ = _graph_routing_runner(initialize=False)
    type(runner)._dspark_verify_graph_config_factory = factory
    with pytest.raises(ValueError):
        runner._init_dspark_verify_graph_policy()
    assert runner._dspark_verify_graph_config is None


def test_dspark_verify_graph_routing_counts_only_successful_cohort_steps():
    runner, args, calls, trace, _ = _graph_routing_runner()
    before = args["observer"].verify_snapshot(args["seqs"])
    for _ in range(2):
        assert runner._dspark_run_dynamic_graph(args["seqs"]) == [[9]]
    assert trace == ["prepare", 1, "prepare", 1] and len(calls) == 2
    assert runner._dspark_verify_graph_state[3:] == (1, 2)
    assert args["observer"].verify_snapshot(args["seqs"]) == before


def test_dspark_verify_graph_routing_minimum_hold_uses_executed_rounds():
    runner, args, _, trace, _ = _graph_routing_runner(policy_change=dict(min_hold_steps=2))
    for _ in range(3):
        runner._dspark_run_dynamic_graph(args["seqs"])
    assert trace == ["prepare", 3, "prepare", 3, "prepare", 1]
    assert runner._dspark_verify_graph_state[3:] == (1, 1)


@pytest.mark.parametrize("change", ["owner", "epoch", "temperature", "top_k", "top_p", "penalty"])
def test_dspark_verify_graph_routing_cohort_changes_reset_hold(change):
    runner, args, _, _, _ = _graph_routing_runner()
    for _ in range(2):
        runner._dspark_run_dynamic_graph(args["seqs"])
    if change == "owner":
        seq = _confidence_seq(1)
        seq.computed_prompt, seq.output_len = True, 32
        args["seqs"][0] = seq
    else:
        name, value = {
            "epoch": ("_cache_epoch", 1), "temperature": ("temperature", .7),
            "top_k": ("top_k", -1), "top_p": ("top_p", .8), "penalty": ("repetition_penalty", 1.1),
        }[change]
        setattr(args["seqs"][0], name, value)
    runner._dspark_run_dynamic_graph(args["seqs"])
    assert runner._dspark_verify_graph_state[3:] == (3, 1)


@pytest.mark.parametrize("change", ["reorder", "context", "bucket"])
def test_dspark_verify_graph_routing_shape_context_and_order_reset_hold(change):
    from gllm.speculative.dspark_verify import DSparkVerifyDecision
    context = ["short"]
    runner, args, _, _, _ = _graph_routing_runner(context_class=lambda rows: context[0])
    seq = _confidence_seq(2)
    seq.computed_prompt, seq.output_len = True, 32
    rows = [*args["seqs"], seq]
    runner.input_data.seqs, runner.input_data.num_decodes = rows, 2
    controls = []
    def execute(rows, **kw):
        controls.append((kw["current_length"], kw["held_steps"], kw["cost_key"]))
        return [[9]] * len(rows), DSparkVerifyDecision(1, "synthetic")
    runner._dspark_step_dynamic_graph = execute
    runner._dspark_run_dynamic_graph(rows)
    runner._dspark_run_dynamic_graph(rows)
    if change == "reorder":
        rows = rows[::-1]
        runner.input_data.seqs = rows
    elif change == "context":
        context[0] = "long"
    else:
        runner._dspark_verify_graphs = {(4, 1): object(), (4, 3): object()}
        runner._verify_size_to_graph = {4: runner._dspark_verify_graphs[(4, 3)]}
    runner._dspark_run_dynamic_graph(rows)
    assert [c[:2] for c in controls] == [(3, 0), (1, 1), (3, 0)]
    assert controls[-1][2][1] == "graph"


@pytest.mark.parametrize("failure", ["context", "execute"])
def test_dspark_verify_graph_routing_failure_preserves_previous_control(failure):
    failing = [False]
    def context(rows):
        if failing[0]:
            raise RuntimeError("injected Graph routing")
        return "short"
    runner, args, _, _, _ = _graph_routing_runner(context_class=context)
    runner._dspark_run_dynamic_graph(args["seqs"])
    state, decision = runner._dspark_verify_graph_state, runner._dspark_verify_last_decision
    if failure == "context":
        failing[0] = True
    else:
        def fail(*a, **kw):
            raise RuntimeError("injected Graph routing")
        runner._dspark_step_dynamic_graph = fail
    with pytest.raises(RuntimeError, match="Graph routing"):
        runner._dspark_run_dynamic_graph(args["seqs"])
    assert runner._dspark_verify_graph_state is state
    assert runner._dspark_verify_last_decision is decision


@pytest.mark.parametrize("change", ["late", "config", "sink", "lengths", "pending"])
def test_dspark_verify_graph_routing_runtime_freeze_precedes_context(change):
    entered = []
    runner, args, _, _, config = _graph_routing_runner(context_class=lambda rows: entered.append(True))
    if change == "late":
        runner._dspark_verify_graph_policy_frozen = False
    elif change == "config":
        from dataclasses import replace
        runner._dspark_verify_graph_config = replace(config)
    elif change == "sink":
        runner._dspark_confidence_observer = object()
    elif change == "lengths":
        runner._dspark_verify_startup_lengths = tuple(list(runner._dspark_verify_startup_lengths))
    else:
        runner._dspark_confidence_sync_pending = object()
    with pytest.raises((ValueError, RuntimeError)):
        runner._dspark_run_dynamic_graph(args["seqs"])
    assert entered == []


@pytest.mark.parametrize("context", ["", 7, object()])
def test_dspark_verify_graph_routing_bad_context_rejects_before_execution(context):
    runner, args, calls, trace, _ = _graph_routing_runner(context_class=lambda rows: context)
    with pytest.raises(ValueError, match="context classifier"):
        runner._dspark_run_dynamic_graph(args["seqs"])
    assert not calls and not trace and runner._dspark_verify_graph_state is None


def test_dspark_verify_graph_routing_unprofiled_context_keeps_fixed_graph():
    runner, args, calls, trace, _ = _graph_routing_runner(context_class=lambda rows: None)
    runner._dspark_run_dynamic_graph(args["seqs"])
    assert trace == ["prepare", 3] and not calls


def test_dspark_verify_graph_routing_holds_weak_owners_only():
    import gc
    import weakref
    runner, args, _, _, _ = _graph_routing_runner()
    runner._dspark_run_dynamic_graph(args["seqs"])
    owner = weakref.ref(args["seqs"][0])
    args["seqs"].clear()
    runner.input_data.seqs = []
    gc.collect()
    assert owner() is None


def _graph_routing_worker(monkeypatch, *, enabled=True):
    import gllm.workers.worker as module
    runner, args, calls, trace, _ = _graph_routing_runner()
    if not enabled:
        runner._dspark_verify_graph_config = None
    runner.mtp_begin_iter = lambda *a, **kw: trace.append("begin")
    runner.mtp_prep_eligible = lambda rows: True
    runner.prepare_input_mtp = lambda rows: trace.append("prepare_worker")
    runner.step_once = lambda: trace.append("fixed") or [[8]]
    runner.last_logprobs = None
    queued = []
    worker = module.Worker.__new__(module.Worker)
    worker.model_runner = runner
    worker.scheduler = SimpleNamespace(
        schedule_once=lambda: args["seqs"],
        add_next_tokens=lambda tokens, logprobs: queued.append(tokens))
    worker._build_schedule_payload = lambda rows: None
    for name, value in (
        ("is_dp_attn", False), ("is_last_pp_rank", True), ("is_output_rank", True),
        ("get_pp_size", 1), ("get_tp_size", 1),
    ):
        monkeypatch.setattr(module, name, lambda value=value: value)
    return worker, runner, args, calls, trace, queued


@pytest.mark.parametrize("enabled", [False, True])
def test_dspark_verify_graph_routing_worker_selects_opt_in_only(monkeypatch, enabled):
    worker, runner, _, calls, trace, queued = _graph_routing_worker(monkeypatch, enabled=enabled)
    worker.schedule_forward()
    if enabled:
        assert queued == [[[9]]] and trace == ["begin", "prepare_worker", "prepare_worker", 1]
        assert len(calls) == 1 and runner._dspark_verify_graph_state[3:] == (1, 1)
    else:
        assert queued == [[[8]]] and trace == ["begin", "prepare_worker", "fixed"] and not calls


@pytest.mark.parametrize("boundary", ["prefill", "mixed", "idle"])
def test_dspark_verify_graph_routing_worker_boundary_resets_control_not_history(monkeypatch, boundary):
    worker, runner, args, _, _, _ = _graph_routing_worker(monkeypatch)
    runner._dspark_run_dynamic_graph(args["seqs"])
    old = args["observer"]._states[id(args["seqs"][0])].latest
    if boundary == "idle":
        worker.scheduler.schedule_once = lambda: []
    elif boundary == "prefill":
        args["seqs"][0].computed_prompt = False
        runner.input_data.num_decodes, runner.input_data.num_prefills = 0, 1
    else:
        seq = _confidence_seq(2)
        seq.computed_prompt = False
        args["seqs"].append(seq)
        runner.input_data.num_prefills = 1
    worker.schedule_forward()
    assert runner._dspark_verify_graph_state is None
    assert args["observer"]._states[id(args["seqs"][0])].latest is old


def test_dspark_verify_graph_routing_worker_rejects_two_policies_before_begin(monkeypatch):
    worker, runner, _, _, trace, _ = _graph_routing_worker(monkeypatch)
    runner._dspark_verify_eager_config = object()
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        worker.schedule_forward()
    assert trace == []


def test_dspark_verify_graph_routing_capture_keeps_draft_eager_only_when_enabled():
    from gllm.speculative.mtp import MtpMixin
    runner, _, _, _, _ = _graph_routing_runner()
    runner._mtp_gpu_prep = object()  # must not be read by unsupported Draft capture
    original = getattr(runner, "_dspark_draft_graphs", None)
    runner._capture_dspark_draft_graphs(object(), object())
    assert getattr(runner, "_dspark_draft_graphs", None) is original
    fixed = MtpMixin()
    fixed._mtp_gpu_prep, fixed._dspark_drafter, fixed._verify_size_to_graph = None, None, {}
    fixed._capture_dspark_draft_graphs(object(), object())
    assert not hasattr(fixed, "_dspark_verify_graph_policy_frozen")


def test_dspark_verify_graph_routing_capture_rechecks_frozen_config():
    from dataclasses import replace
    runner, _, _, _, config = _graph_routing_runner()
    runner._dspark_verify_graph_config = replace(config)
    with pytest.raises(RuntimeError, match="startup-frozen"):
        runner._capture_dspark_draft_graphs(object(), object())


@pytest.mark.parametrize("sizes,available,n,expected", [
    ([4, 2], (2,), 1, 2), ([2, 4], (2,), 1, None),
    ([2, 4], (4,), 1, 4), ([4, 2], (4,), 3, 4),
    ([], (), 1, None), ([2], (), 1, None),
])
def test_dspark_verify_graph_zero_bucket_matches_ordinary_search(sizes, available, n, expected):
    from gllm.speculative.mtp import MtpMixin
    runner = MtpMixin()
    runner.capture_sizes = sizes
    runner.size_to_graph = {bucket: object() for bucket in available}
    assert runner._dspark_plain_graph_bucket(n) == expected


def _graph_zero_policy_runner(*, include_zero_cost=True):
    from dataclasses import replace
    from gllm.speculative.dspark_verify import DSparkVerifyCost
    runner, args, calls, trace, config = _graph_routing_runner(initialize=False)
    key = args["cost_key"]
    policy = replace(config.policy, costs={
        (key, length): DSparkVerifyCost(cost, 0.)
        for length, cost in ((0, .1), (1, 1.), (3, 2.))
        if length or include_zero_cost})
    config = replace(config, policy=policy)
    type(runner)._dspark_verify_graph_config_factory = staticmethod(lambda owner: config)
    runner._init_dspark_verify_graph_policy()
    runner._dspark_verify_graphs = {(2, 1): object(), (2, 3): object()}
    runner._verify_size_to_graph = {2: runner._dspark_verify_graphs[(2, 3)]}
    runner.capture_sizes, runner.size_to_graph = [2], {2: object()}
    def prepare(rows):
        assert runner._mtp_spec_decision == (len(rows), False)
        trace.append("plain_prepare")
    def step():
        assert runner._mtp_spec_decision == (1, False)
        trace.append("ordinary")
        return [9]
    runner.prepare_input, runner.step_once = prepare, step
    return runner, args, calls, trace, config


def test_dspark_verify_graph_zero_executes_ordinary_without_refreshing_history():
    runner, args, calls, trace, _ = _graph_zero_policy_runner()
    observer, seq = args["observer"], args["seqs"][0]
    state = observer._states[id(seq)]
    latest, previous = state.latest, runner._mtp_spec_decision
    assert runner._dspark_run_dynamic_graph(args["seqs"]) == [9]
    assert runner._dspark_verify_last_decision.verify_length == 0
    assert [s[0] for s in runner._dspark_verify_last_decision.scores] == [0, 1, 3]
    assert trace == ["plain_prepare", "ordinary"] and len(calls) == 1
    assert state.decision_step == 2 and state.round_id == 1 and state.latest is latest
    assert observer.drain() == [] and runner._mtp_spec_decision is previous
    assert runner._dspark_verify_graph_state[3:] == (0, 1)


@pytest.mark.parametrize("change", ["missing", "different_bucket", "wrong_order"])
def test_dspark_verify_graph_zero_excludes_missing_or_different_ordinary_shape(change):
    runner, args, calls, trace, _ = _graph_zero_policy_runner(include_zero_cost=False)
    if change == "missing":
        runner.size_to_graph = {}
    elif change == "different_bucket":
        runner.capture_sizes, runner.size_to_graph = [4], {4: object()}
    else:
        # Real ordinary search retains the last fitting size, not min(keys).
        runner.capture_sizes, runner.size_to_graph = [2, 4], {2: object(), 4: object()}
    runner._dspark_run_dynamic_graph(args["seqs"])
    assert runner._dspark_verify_last_decision.verify_length == 1
    assert [row[0] for row in runner._dspark_verify_last_decision.scores] == [1, 3]
    assert trace == ["prepare", 1] and len(calls) == 1


@pytest.mark.parametrize("failure", ["prepare", "step"])
def test_dspark_verify_graph_zero_failure_restores_gate_without_age_or_control(failure):
    runner, args, _, trace, _ = _graph_zero_policy_runner()
    observer, seq = args["observer"], args["seqs"][0]
    before = observer.verify_snapshot([seq])
    previous = runner._mtp_spec_decision
    def fail(*a, **kw):
        raise RuntimeError("injected ordinary Graph failure")
    if failure == "prepare":
        runner.prepare_input = fail
    else:
        runner.step_once = fail
    with pytest.raises(RuntimeError, match="ordinary Graph"):
        runner._dspark_run_dynamic_graph([seq])
    assert runner._mtp_spec_decision is previous
    assert runner._dspark_verify_graph_state is None
    assert observer.verify_snapshot([seq]) == before and observer.drain() == []


def test_dspark_verify_graph_zero_expiry_requests_fixed_draft_before_refresh():
    runner, args, calls, trace, _ = _graph_zero_policy_runner()
    observer, seq = args["observer"], args["seqs"][0]
    state, latest = observer._states[id(seq)], observer._states[id(seq)].latest
    for _ in range(2):
        runner._dspark_run_dynamic_graph([seq])
        assert runner._dspark_verify_last_decision.verify_length == 0
    assert state.decision_step == 3 and state.round_id == 1 and state.latest is latest
    runner._dspark_run_dynamic_graph([seq])
    assert (runner._dspark_verify_last_decision.verify_length,
            runner._dspark_verify_last_decision.reason) == (3, "history_expired")
    assert calls[-1][1] == 2 and len(calls) == 2
    # This CPU fixture injects positive execution, so no new Draft/commit is
    # invented. The original history stays expired until a real fixed commit.
    assert state.latest is latest and observer.drain() == []
    assert trace == ["plain_prepare", "ordinary", "plain_prepare", "ordinary", "prepare", 3]


def test_dspark_verify_graph_zero_matching_shape_requires_its_own_cost():
    runner, args, calls, trace, _ = _graph_zero_policy_runner(include_zero_cost=False)
    runner._dspark_run_dynamic_graph(args["seqs"])
    assert (runner._dspark_verify_last_decision.verify_length,
            runner._dspark_verify_last_decision.reason) == (3, "missing_cost")
    assert trace == ["prepare", 3] and calls == []

@pytest.mark.parametrize("enabled", [1, None, "yes", ()])
def test_dspark_verify_draft_graph_config_requires_boolean(enabled):
    from gllm.speculative.dspark_verify import DSparkVerifyGraphConfig
    _, _, _, _, config = _graph_routing_runner()
    with pytest.raises(ValueError, match="explicit Graph"):
        DSparkVerifyGraphConfig(config.policy, config.context_class, draft_graph=enabled)


@pytest.mark.parametrize("missing", ["object", "enabled"])
def test_dspark_verify_draft_graph_startup_requires_gpu_prep(missing):
    runner, _, _, _, _ = _graph_routing_runner(initialize=False, draft_graph=True)
    if missing == "object":
        runner._mtp_gpu_prep = None
    else:
        runner._mtp_gpu_prep_on = False
    with pytest.raises(ValueError, match="GPU preparation"):
        runner._init_dspark_verify_graph_policy()
    assert runner._dspark_verify_graph_config is None


def _draft_graph_mode_runner():
    import torch
    from gllm.speculative.dspark_verify import DSparkVerifyCost
    key = ("synthetic-profile", "graph_draft", 2, "short", 1)
    costs = {(key, length): DSparkVerifyCost(cost, 0.) for length, cost in ((1, 1.), (3, 2.))}
    runner, args, calls, trace, config = _graph_routing_runner(
        draft_graph=True, policy_change=dict(costs=costs))
    runner._dspark_draft_graphs = {2: object()}
    runner._dspark_sampled_graphs = {2: object()}
    runner._dspark_confidence_scratch = torch.zeros(2, 3)
    runner._dspark_draft_confidence_out = runner._dspark_confidence_scratch
    runner._dspark_sampled_confidence_out = runner._dspark_confidence_scratch
    return runner, args, calls, trace, config


@pytest.mark.parametrize("mode,expected", [("greedy", "graph_draft"),
                                         ("sparse", "graph_draft"), ("dense", "graph")])
def test_dspark_verify_draft_graph_mode_records_dense_eager_fallback(mode, expected):
    runner, args, _, _, _ = _draft_graph_mode_runner()
    if mode == "greedy":
        args["seqs"][0].top_k = 1
    runner._mtp_sparse_eligible = lambda rows: mode != "dense"
    assert runner._dspark_verify_graph_mode(args["seqs"]) == expected


@pytest.mark.parametrize("invalid", ["missing", "bucket", "scores", "width", "alias", "dtype", "prep"])
def test_dspark_verify_draft_graph_guard_rejects_bad_storage_before_prediction(invalid):
    import torch
    runner, args, calls, trace, _ = _draft_graph_mode_runner()
    if invalid == "missing":
        runner._dspark_sampled_graphs = {}
    elif invalid == "bucket":
        runner._dspark_sampled_graphs = {4: object()}
    elif invalid == "scores":
        runner._dspark_sampled_confidence_out = None
    elif invalid == "width":
        runner._dspark_sampled_confidence_out = torch.zeros(2, 1)
    elif invalid == "alias":
        runner._dspark_sampled_confidence_out = runner._dspark_confidence_scratch.clone()
    elif invalid == "dtype":
        runner._dspark_sampled_confidence_out = torch.zeros(2, 3, dtype=torch.float64)
    else:
        runner._mtp_gpu_prep_on = False
    with pytest.raises(ValueError, match="Draft Graph"):
        runner._dspark_run_dynamic_graph(args["seqs"])
    assert calls == trace == []


def test_dspark_verify_draft_graph_uses_its_own_cost_mode_and_held_key():
    runner, args, calls, trace, _ = _draft_graph_mode_runner()
    assert runner._dspark_run_dynamic_graph(args["seqs"]) == [[9]]
    assert runner._dspark_verify_last_decision.verify_length == 1
    assert runner._dspark_verify_graph_state[2][1] == "graph_draft"
    assert trace == ["prepare", 1] and len(calls) == 1


def test_dspark_verify_draft_graph_cannot_reuse_eager_draft_cost_profile():
    from dataclasses import replace
    from gllm.speculative.dspark_verify import DSparkVerifyCost
    old = ("synthetic-profile", "graph", 2, "short", 1)
    costs = {(old, length): DSparkVerifyCost(1., 0.) for length in (1, 3)}
    # Construct the mismatching profile before startup, never replace live state.
    runner, args, calls, trace, _ = _graph_routing_runner(
        draft_graph=True, policy_change=dict(costs=costs))
    import torch
    runner._dspark_sampled_graphs = {2: object()}
    runner._dspark_confidence_scratch = torch.zeros(2, 3)
    runner._dspark_sampled_confidence_out = runner._dspark_confidence_scratch
    runner._dspark_run_dynamic_graph(args["seqs"])
    assert (runner._dspark_verify_last_decision.verify_length,
            runner._dspark_verify_last_decision.reason) == (3, "missing_cost")
    assert runner._dspark_verify_graph_state[2][1] == "graph_draft"
    assert trace == ["prepare", 3] and not calls


def _overlap_policy_runner(*, initialize=True, policy_change=None, context_class=None, allow_zero=False):
    from dataclasses import replace
    from gllm.speculative.dspark_verify import DSparkVerifyOverlapConfig, DSparkVerifyCost
    runner, args, calls, trace, _ = _graph_routing_runner(initialize=False, draft_graph=True)
    runner.config.overlap_scheduling = True
    runner._mtp_async_state = SimpleNamespace(_busy=[False, False], seq_ids=(),
        _confidence_device=object())
    runner._dspark_draft_graphs, runner._dspark_sampled_graphs = {}, {}
    costs = {}
    for mode in ("overlap_graph_start", "overlap_graph_drain",
                 "overlap_graph_draft_start", "overlap_graph_draft_chain", "overlap_graph_draft_drain"):
        key = ("synthetic-profile", mode, 2, "short", 1)
        costs.update({(key, length): DSparkVerifyCost(cost, 0.)
                      for length, cost in ((1, 1.), (3, 2.))})
    policy = replace(args["policy"], costs=costs, **(policy_change or {}))
    config = DSparkVerifyOverlapConfig(policy, context_class or (lambda rows: "short"),
                                       allow_zero=allow_zero)
    type(runner)._dspark_verify_overlap_config_factory = staticmethod(lambda owner: config)
    if initialize:
        runner._init_dspark_verify_overlap_policy()
        runner._dspark_verify_graphs = {(2, 1): object(), (2, 3): object()}
        runner._verify_size_to_graph = {2: runner._dspark_verify_graphs[(2, 3)]}
    runner.mtp_prep_eligible = lambda rows: True
    runner._dspark_check_draft_graph_buffers = lambda rows: "graph_draft"
    runner._dspark_async_prefix_can_chain = lambda rows, verify_length: True
    return runner, args, calls, trace, config


def test_dspark_verify_overlap_policy_disabled_startup_is_inert():
    from gllm.speculative.mtp import MtpMixin
    runner = MtpMixin()
    runner._init_dspark_verify_overlap_policy()
    assert runner._dspark_verify_overlap_config is None
    assert runner._dspark_verify_overlap_state is None
    assert not hasattr(runner, "_dspark_confidence_observer")
    with pytest.raises(RuntimeError, match="already frozen"):
        runner._init_dspark_verify_overlap_policy()


@pytest.mark.parametrize("change", [
    "sync", "eager", "tp", "piecewise", "observer", "replaced_sink", "busy",
    "live_cohort", "arena", "captured", "gpu_prep", "confidence", "lengths", "other_policy",
])
def test_dspark_verify_overlap_policy_startup_rejects_before_factory(change):
    runner, _, _, _, _ = _overlap_policy_runner(initialize=False)
    entered = []
    type(runner)._dspark_verify_overlap_config_factory = staticmethod(lambda owner: entered.append(True))
    if change == "sync":
        runner.config.overlap_scheduling = False
    elif change == "eager":
        runner.config.disable_cuda_graph = True
    elif change == "tp":
        runner.config.tp_size = 2
    elif change == "piecewise":
        runner.config.piecewise_cuda_graph = True
    elif change == "observer":
        runner._dspark_confidence_observer = None
    elif change == "replaced_sink":
        runner._dspark_confidence_startup_observer = object()
    elif change == "busy":
        runner._mtp_async_state._busy[0] = True
    elif change == "live_cohort":
        runner._mtp_async_state.seq_ids = (1,)
    elif change == "arena":
        runner.memory_manager.segment = object()
    elif change == "captured":
        runner._verify_size_to_graph = {2: object()}
    elif change == "gpu_prep":
        runner._mtp_gpu_prep_on = False
    elif change == "confidence":
        runner._mtp_async_state._confidence_device = None
    elif change == "lengths":
        runner._dspark_verify_startup_lengths = None
    else:
        runner._dspark_verify_graph_config = object()
    with pytest.raises(ValueError, match="prepared single-rank startup"):
        runner._init_dspark_verify_overlap_policy()
    assert entered == [] and runner._dspark_verify_overlap_config is None


@pytest.mark.parametrize("change", ["config", "observer", "lengths", "sync"])
def test_dspark_verify_overlap_policy_runtime_rejects_replacement_before_prediction(change):
    from dataclasses import replace
    runner, args, calls, _, config = _overlap_policy_runner()
    if change == "config":
        runner._dspark_verify_overlap_config = replace(config)
    elif change == "observer":
        runner._dspark_confidence_observer = object()
    elif change == "lengths":
        runner._dspark_verify_startup_lengths = tuple([1, 3])
    else:
        runner.config.overlap_scheduling = False
    with pytest.raises(RuntimeError, match="startup-frozen"):
        runner._select_dspark_verify_overlap(args["seqs"], pending=True)
    assert calls == [] and runner._dspark_verify_overlap_state is None


@pytest.mark.parametrize("draft,pending,chain,mode", [
    ("graph_draft", False, True, "overlap_graph_draft_start"),
    ("graph_draft", True, True, "overlap_graph_draft_chain"),
    ("graph_draft", True, False, "overlap_graph_draft_drain"),
    ("graph", False, False, "overlap_graph_start"),
    ("graph", True, False, "overlap_graph_drain"),
])
def test_dspark_verify_overlap_policy_selection_is_readonly_and_uses_actual_cost_mode(draft, pending, chain, mode):
    runner, args, calls, _, _ = _overlap_policy_runner()
    runner._dspark_check_draft_graph_buffers = lambda rows: draft
    runner._dspark_async_prefix_can_chain = lambda rows, verify_length: chain
    observer = args["observer"]
    before = observer.verify_snapshot(args["seqs"])
    decision, selection = runner._select_dspark_verify_overlap(args["seqs"], pending=pending)
    assert decision.verify_length == 1 and selection[2][1] == mode
    assert decision.history_sources[0][2] == 1
    assert runner._dspark_verify_overlap_state is None and observer.drain() == []
    assert observer.verify_snapshot(args["seqs"]) == before and len(calls) == 1
    # Every scored candidate is positive, even if zero had a favorable cost.
    assert {row[0] for row in decision.scores} == {1, 3}


@pytest.mark.parametrize("missing", ["cost", "history", "age", "shape", "context"])
def test_dspark_verify_overlap_policy_missing_evidence_keeps_fixed_k(missing):
    from dataclasses import replace
    runner, args, calls, _, config = _overlap_policy_runner()
    if missing == "cost":
        config.policy.costs.clear()
    elif missing == "history":
        args["observer"]._states[id(args["seqs"][0])].latest = None
    elif missing == "age":
        args["observer"].advance_plain_decode(args["seqs"])
        args["observer"].advance_plain_decode(args["seqs"])
    elif missing == "shape":
        runner._dspark_verify_graphs.pop((2, 1))
    else:
        changed = replace(config, context_class=lambda rows: None)
        runner._dspark_verify_overlap_config = runner._dspark_verify_overlap_startup_config = changed
    decision, _ = runner._select_dspark_verify_overlap(args["seqs"], pending=True)
    assert decision.verify_length == 3
    assert len(calls) == (1 if missing == "shape" else 0)


def test_dspark_verify_overlap_policy_uses_committed_history_at_real_lag():
    runner, args, calls, _, _ = _overlap_policy_runner()
    observer, seqs = args["observer"], args["seqs"]
    committed = observer.verify_snapshot(seqs)[0][2]
    pending = _async_confidence_rows(observer, seqs)
    decision, _ = runner._select_dspark_verify_overlap(seqs, pending=True)
    assert decision.verify_length == 1
    assert calls == [(committed, 2)] and decision.history_sources[0][1:] == (1, 2)
    # An additional uncommitted round ages the same committed record past the
    # registered horizon; it must not become a fresh historical prediction.
    _async_confidence_rows(observer, seqs)
    expired, _ = runner._select_dspark_verify_overlap(seqs, pending=True)
    assert expired.reason == "history_expired" and expired.verify_length == 3
    assert calls == [(committed, 2)]


def test_dspark_verify_overlap_policy_control_advances_only_after_normal_commit():
    runner, args, _, _, _ = _overlap_policy_runner(policy_change={"min_hold_steps": 2})
    first, selection = runner._select_dspark_verify_overlap(args["seqs"], pending=True)
    assert first.verify_length == 3
    assert runner._dspark_verify_overlap_state is None
    assert runner._select_dspark_verify_overlap(args["seqs"], pending=True)[0] == first
    runner._commit_dspark_verify_overlap(first, selection, args["seqs"])
    second, selection = runner._select_dspark_verify_overlap(args["seqs"], pending=True)
    assert second.verify_length == 3
    runner._commit_dspark_verify_overlap(second, selection, args["seqs"])
    third, selection = runner._select_dspark_verify_overlap(args["seqs"], pending=True)
    assert third.verify_length == 1 and selection[4] == 1
    assert runner._dspark_verify_overlap_state[3:] == (3, 2)


@pytest.mark.parametrize("change", ["epoch", "sampling", "retired", "owner"])
def test_dspark_verify_overlap_policy_invalidated_launch_cannot_commit_control(change):
    runner, args, _, _, _ = _overlap_policy_runner()
    seqs = args["seqs"]
    decision, selection = runner._select_dspark_verify_overlap(seqs, pending=True)
    if change == "epoch":
        seqs[0]._cache_epoch += 1
    elif change == "sampling":
        seqs[0].top_p = .8
    elif change == "retired":
        seqs[0]._overlap_freed = True
    else:
        seqs = [_confidence_seq(seqs[0].seq_id)]
    runner._commit_dspark_verify_overlap(decision, selection, seqs)
    assert runner._dspark_verify_overlap_state is None
    assert runner._dspark_verify_overlap_last_decision is None


def _overlap_zero_policy_runner(*, allow_zero=True):
    from gllm.speculative.dspark_verify import DSparkVerifyCost
    runner, args, calls, trace, config = _overlap_policy_runner(allow_zero=allow_zero)
    runner.capture_sizes, runner.size_to_graph = [2], {2: object()}
    for key, length in list(config.policy.costs):
        config.policy.costs[(key, 0)] = DSparkVerifyCost(.1, 0.)
    return runner, args, calls, trace, config


@pytest.mark.parametrize("mode", ["disabled", "absent", "other_bucket", "compatible"])
def test_dspark_verify_overlap_zero_scores_only_explicit_compatible_ordinary_graph(mode):
    runner, args, _, _, _ = _overlap_zero_policy_runner(allow_zero=mode != "disabled")
    if mode == "absent":
        runner.size_to_graph.clear()
    elif mode == "other_bucket":
        runner.capture_sizes, runner.size_to_graph = [4], {4: object()}
    decision, _ = runner._select_dspark_verify_overlap(args["seqs"], pending=True)
    assert decision.verify_length == (0 if mode == "compatible" else 1)
    assert (0 in {row[0] for row in decision.scores}) == (mode == "compatible")


@pytest.mark.parametrize("invalid", ["disabled", "absent", "other_bucket", "duplicate", "structured", "async"])
def test_dspark_verify_overlap_zero_guard_rejects_before_ordinary(invalid):
    runner, args, _, _, _ = _overlap_zero_policy_runner(allow_zero=invalid != "disabled")
    seqs = args["seqs"]
    if invalid == "absent":
        runner.size_to_graph.clear()
    elif invalid == "other_bucket":
        runner.capture_sizes, runner.size_to_graph = [4], {4: object()}
    elif invalid == "duplicate":
        seqs = [seqs[0], seqs[0]]
    elif invalid == "structured":
        seqs[0].structured_output = object()
    elif invalid == "async":
        runner._mtp_async_publish = True
    runner._dspark_step_plain_decode = lambda *a: pytest.fail("invalid zero entered ordinary")
    with pytest.raises(ValueError, match="compatible ordinary Graph"):
        runner._dspark_step_overlap_zero(seqs)


@pytest.mark.parametrize("busy", [False, True])
def test_dspark_verify_overlap_zero_refuses_unsettled_gpu_state(busy):
    runner, args, _, _, _ = _overlap_zero_policy_runner()
    runner._mtp_async_state._busy = [busy, False]
    runner._mtp_async_state.seq_ids = () if busy else (1,)
    runner._dspark_step_plain_decode = lambda *a: pytest.fail("unsettled zero sampled")
    with pytest.raises(ValueError, match="settle GPU ownership"):
        runner._dspark_step_overlap_zero(args["seqs"])


@pytest.mark.parametrize("failure", [None, "prepare", "step"])
def test_dspark_verify_overlap_zero_reuses_ordinary_and_ages_only_success(failure):
    runner, args, _, _, _ = _overlap_zero_policy_runner()
    observer, seqs = args["observer"], args["seqs"]
    state = observer._states[id(seqs[0])]
    before = (state.round_id, state.decision_step, state.latest)
    gate = runner._mtp_spec_decision = (1, True)
    calls = []
    def prepare(rows):
        assert tuple(rows) == tuple(seqs) and runner._mtp_spec_decision == (1, False)
        calls.append("prepare")
        if failure == "prepare":
            raise RuntimeError("injected zero prepare")
    def step():
        assert runner._mtp_spec_decision == (1, False)
        calls.append("ordinary")
        if failure == "step":
            raise RuntimeError("injected zero step")
        return [7]
    runner.prepare_input, runner.step_once = prepare, step
    if failure:
        with pytest.raises(RuntimeError, match="injected zero"):
            runner._dspark_step_overlap_zero(seqs)
    else:
        assert runner._dspark_step_overlap_zero(seqs) == [7]
    assert runner._mtp_spec_decision is gate
    assert state.round_id == before[0] and state.latest is before[2]
    assert state.decision_step == before[1] + (failure is None)
    assert observer.drain() == []


def test_dspark_verify_overlap_zero_expiry_requires_committed_fixed_k_refresh():
    runner, args, calls, _, _ = _overlap_zero_policy_runner()
    observer, seqs = args["observer"], args["seqs"]
    first, _ = runner._select_dspark_verify_overlap(seqs, pending=False)
    assert first.verify_length == 0
    observer.advance_plain_decode(seqs)
    second, _ = runner._select_dspark_verify_overlap(seqs, pending=False)
    assert second.verify_length == 0
    observer.advance_plain_decode(seqs)
    expired, _ = runner._select_dspark_verify_overlap(seqs, pending=False)
    assert (expired.verify_length, expired.reason) == (3, "history_expired")
    rows = _async_confidence_rows(observer, seqs)
    still_pending, _ = runner._select_dspark_verify_overlap(seqs, pending=True)
    assert still_pending.reason == "history_expired"
    batch = _async_confidence_batch(observer, rows)
    observer.publish_async(batch, committed_seqs=seqs)
    refreshed, _ = runner._select_dspark_verify_overlap(seqs, pending=False)
    assert refreshed.verify_length == 0


@pytest.mark.parametrize("mode", ["eager", "graph", "graph_draft", "overlap_graph_draft_chain"])
def test_dspark_verify_runtime_heterogeneous_sampling_keeps_each_history_signature(mode):
    """Two valid request histories must not inherit the last row's signature."""
    from dataclasses import replace
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    args, calls = _runtime_verify_policy_fixture(n=2)
    seqs, observer = args["seqs"], args["observer"]
    key = (args["policy"].cost_profile_version, mode, 2, "short", 2)
    costs = {(key, length): cost for (_, length), cost in args["policy"].costs.items()}
    args.update(policy=replace(args["policy"], costs=costs), cost_key=key, execution_mode=mode)
    # Construct valid independently staged histories for a heterogeneous
    # sampled batch. This fixture adjusts request metadata and the matching
    # historical record together; it does not invoke a production sampler.
    saved = []
    for seq, temperature, top_k, top_p in zip(seqs, (.6, .9), (20, 8), (.95, .8)):
        seq.temperature, seq.top_k, seq.top_p = temperature, top_k, top_p
        state = observer._states[id(seq)]
        state.latest = replace(state.latest, sampling_signature=(
            temperature, top_k, top_p, seq.repetition_penalty, True, True, True, 3))
        saved.append(state.latest)
    # Hand calculation for p=(.5,.5,.5) at n=2:
    # E(0)/T(0)=2/1, E(1)/T(1)=3/1, E(3)/T(3)=3.75/2.
    result = choose_dspark_verify_from_history(**args)
    assert (result.verify_length, result.reason) == (1, "best_score")
    assert [source[0] for source in result.history_sources] == [r.request_identity for r in saved]
    args["seqs"] = seqs[::-1]
    reversed_result = choose_dspark_verify_from_history(**args)
    assert reversed_result.verify_length == 1
    assert reversed_result.scores == result.scores
    assert reversed_result.history_sources == result.history_sources[::-1]
    assert all(observer._states[id(seq)].latest is record for seq, record in zip(seqs, saved))
    assert len(calls) == 4 and observer.drain() == []


# Profile parsing is pure CPU. This document contains synthetic calibration
# and costs for contracts only, not measured performance or quality evidence.
def _verify_profile_document(k=7, mode="eager", bucket=2):
    return dict(
        schema_version=1,
        execution_signature={"target": "target-fixture", "draft": "draft-fixture",
                             "device": "cpu-fixture", "dtype": "float32"},
        speculative_num_draft_tokens=k,
        sampling_signature=[.6, 20, .9, 1.],
        contexts=[dict(name="short", min_prompt_tokens=1, max_prompt_tokens=16, max_context_tokens=64),
                  dict(name="long", min_prompt_tokens=17, max_prompt_tokens=64, max_context_tokens=128)],
        prediction=dict(version="calibration-fixture-v1", max_history_age=2, supported_ages=[1, 2],
            calibration=[dict(age=age, scales=[1.] * k, biases=[0.] * k) for age in (1, 2)]),
        cost_profile=dict(version="cost-fixture-v1", records=[
            dict(mode=mode, bucket=bucket, context_class="short", batch_size=2,
                 verify_length=length, service_ms=.1 if length == 1 else 100., switch_ms=0.)
            for length in sorted({0, 1, min(3, k), k})]),
        control=dict(expected_hold_steps=1, min_hold_steps=0, switch_gain=0.),
    )


def _read_verify_profile(tmp_path, document, **overrides):
    import json
    from gllm.speculative.dspark_verify import load_dspark_verify_profile
    path = tmp_path / "verify-profile.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    options = dict(speculative_num_draft_tokens=document["speculative_num_draft_tokens"],
                   expected_signature=document["execution_signature"])
    options.update(overrides)
    return load_dspark_verify_profile(path, **options)


def test_dspark_verify_profile_disabled_does_not_read_or_validate_configuration(monkeypatch):
    from pathlib import Path
    from gllm.speculative.dspark_verify import load_dspark_verify_profile
    def unexpected(*args, **kwargs):
        raise AssertionError("disabled profile read a file")
    monkeypatch.setattr(Path, "read_text", unexpected)
    assert load_dspark_verify_profile(None, speculative_num_draft_tokens=0, expected_signature=None) is None


@pytest.mark.parametrize("k,expected", [(1, (1,)), (3, (1, 3)), (7, (1, 3, 7))])
def test_dspark_verify_profile_builds_explicit_policy_and_unique_shapes(tmp_path, k, expected):
    from dataclasses import FrozenInstanceError
    profile = _read_verify_profile(tmp_path, _verify_profile_document(k))
    assert profile.speculative_num_draft_tokens == k and profile.graph_lengths == expected
    assert profile.policy.supported_ages == (1, 2)
    assert len(profile.policy.costs) == len({0, 1, min(3, k), k})
    with pytest.raises(TypeError):
        profile.policy.costs[("unexpected", 1)] = None
    with pytest.raises(FrozenInstanceError):
        profile.speculative_num_draft_tokens = 9


def test_dspark_verify_profile_predictor_uses_registered_age_and_position(tmp_path):
    import math
    document = _verify_profile_document()
    document["prediction"]["calibration"][0].update(scales=[2.] * 7, biases=[-1.] * 7)
    document["prediction"]["calibration"][1].update(scales=[0.] * 7, biases=[2.] * 7)
    profile = _read_verify_profile(tmp_path, document)
    record = SimpleNamespace(confidence_logits=(0.,) * 7)
    assert profile.policy.predictor(record, 1) == pytest.approx((1. / (1. + math.exp(1.)),) * 7)
    assert profile.policy.predictor(record, 2) == pytest.approx((1. / (1. + math.exp(-2.)),) * 7)
    with pytest.raises(LookupError):
        profile.policy.predictor(record, 3)
    assert profile.policy.predictor(SimpleNamespace(confidence_logits=(0.,)), 1) is None
    assert profile.policy.predictor(SimpleNamespace(confidence_logits=(float("nan"),) * 7), 1) is None


def test_dspark_verify_profile_predictor_saturates_without_changing_source_logits(tmp_path):
    document = _verify_profile_document()
    document["prediction"]["calibration"][0]["scales"] = [1e308] * 7
    profile = _read_verify_profile(tmp_path, document)
    values = (1e308, -1e308, 0., 1e308, -1e308, 0., 0.)
    record = SimpleNamespace(confidence_logits=values)
    assert profile.policy.predictor(record, 1) == (1., 0., .5, 1., 0., .5, .5)
    assert record.confidence_logits is values


def test_dspark_verify_profile_copies_configuration_and_does_not_reread(tmp_path):
    document = _verify_profile_document()
    profile = _read_verify_profile(tmp_path, document)
    document["prediction"]["calibration"][0]["scales"][0] = 99.
    document["cost_profile"]["records"][1]["service_ms"] = 999.
    (tmp_path / "verify-profile.json").write_text("not valid JSON")
    assert profile.policy.predictor(SimpleNamespace(confidence_logits=(1.,) * 7), 1)[0] < .8
    assert next(c.service_ms for (key, length), c in profile.policy.costs.items() if length == 1) == .1


def _verify_profile_seq(seq_id=1, prompt=8, context=8, **sampling):
    return SimpleNamespace(seq_id=seq_id, raw_prompt_len=prompt, token_ids=[1] * (context + 1),
        output_len=96, _cache_epoch=0, **dict(dict(temperature=.6, top_k=20, top_p=.9,
                                                 repetition_penalty=1.), **sampling))


@pytest.mark.parametrize("prompt,context,expected", [(1, 0, "short"), (16, 64, "short"),
    (17, 64, "long"), (64, 128, "long"), (8, 65, None), (64, 129, None),
    (65, 65, None), (0, 0, None), (8, 2, None)])
def test_dspark_verify_profile_classifies_stable_prompt_and_context_upper_bound(tmp_path, prompt, context, expected):
    profile = _read_verify_profile(tmp_path, _verify_profile_document())
    seq = _verify_profile_seq(prompt=prompt, context=context)
    tokens = list(seq.token_ids)
    assert profile.context_class([seq]) == expected
    assert seq.token_ids == tokens


@pytest.mark.parametrize("field,value", [("temperature", 0.), ("top_k", -1),
    ("top_p", .95), ("repetition_penalty", 1.1)])
def test_dspark_verify_profile_unregistered_or_heterogeneous_sampling_has_no_cost_class(tmp_path, field, value):
    profile = _read_verify_profile(tmp_path, _verify_profile_document())
    assert profile.context_class([_verify_profile_seq(), _verify_profile_seq(2, **{field: value})]) is None
    assert profile.context_class([_verify_profile_seq(), _verify_profile_seq(2, prompt=17, context=17)]) is None
    assert profile.context_class([]) is None


@pytest.mark.parametrize("mode", ["eager", "graph", "graph_draft", "overlap_graph_start",
    "overlap_graph_drain", "overlap_graph_draft_start", "overlap_graph_draft_chain", "overlap_graph_draft_drain"])
def test_dspark_verify_profile_drives_real_selector_and_keeps_absent_cost_key_fallback(tmp_path, mode):
    from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
    profile = _read_verify_profile(tmp_path, _verify_profile_document(mode=mode))
    seqs = [_verify_profile_seq(1), _verify_profile_seq(2)]
    snapshots = []
    for seq in seqs:
        identity = ("fixture", seq.seq_id, 1)
        record = SimpleNamespace(request_identity=identity, cache_epoch=0,
            sampling_signature=(.6, 20, .9, 1., True, True, True, 7),
            confidence_logits=(0.,) * 7, candidates=tuple(range(7)), finite=True,
            verify_length=7, accepted_drafts=0, published_ns=1, decision_step=1)
        snapshots.append((identity, 3, record))
    observer = SimpleNamespace(verify_snapshot=lambda requests: snapshots)
    context = profile.context_class(seqs)
    key = (profile.policy.cost_profile_version, mode, 2, context, 2)
    options = dict(policy=profile.policy, k=7, sampled=True, sparse=True,
        cost_key=key, current_length=7, held_steps=0, launch_ns=10,
        execution_mode=mode, allowed_lengths=(0, 1, 3, 7))
    result = choose_dspark_verify_from_history(observer, seqs, **options)
    assert result.verify_length == 1 and result.reason == "best_score"
    assert all(age == 2 for _, _, age in result.history_sources)
    assert next(row[1] for row in result.scores if row[0] == 1) == 3.
    absent = (*key[:3], "long", 2)
    result = choose_dspark_verify_from_history(observer, seqs, **dict(options, cost_key=absent))
    assert result.verify_length == 7 and result.reason == "missing_cost"
    assert [step for _, step, _ in snapshots] == [3, 3]


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(schema_version=True),
    lambda d: d.update(schema_version=2),
    lambda d: d.update(unrecognized=True),
    lambda d: d.update(speculative_num_draft_tokens=True),
    lambda d: d.update(sampling_signature=[.6, 20]),
    lambda d: d["sampling_signature"].__setitem__(0, True),
    lambda d: d["sampling_signature"].__setitem__(1, True),
    lambda d: d["sampling_signature"].__setitem__(1, 0),
    lambda d: d["sampling_signature"].__setitem__(2, float("nan")),
    lambda d: d["sampling_signature"].__setitem__(2, 1.1),
    lambda d: d["sampling_signature"].__setitem__(3, 0.),
    lambda d: d.update(contexts=[]),
    lambda d: d["contexts"][0].update(min_prompt_tokens=True),
    lambda d: d["contexts"][0].update(max_prompt_tokens=0),
    lambda d: d["contexts"][0].update(max_context_tokens=8),
    lambda d: d["contexts"][1].update(name="short"),
    lambda d: d["contexts"][1].update(min_prompt_tokens=16),
    lambda d: d["prediction"].update(supported_ages=[]),
    lambda d: d["prediction"].update(supported_ages=[1, 1]),
    lambda d: d["prediction"].update(max_history_age=1),
    lambda d: d["prediction"].update(version=""),
    lambda d: d["prediction"]["calibration"][0].update(scales=[1.]),
    lambda d: d["prediction"]["calibration"][0]["biases"].__setitem__(0, float("inf")),
    lambda d: d["prediction"]["calibration"][1].update(age=1),
    lambda d: d["cost_profile"].update(version=[]),
    lambda d: d["cost_profile"].update(records=[]),
    lambda d: d["cost_profile"]["records"].pop(),
    lambda d: d["cost_profile"]["records"].append(dict(d["cost_profile"]["records"][0])),
    lambda d: d["cost_profile"]["records"][0].update(mode="unsupported"),
    lambda d: d["cost_profile"]["records"][0].update(mode=[]),
    lambda d: d["cost_profile"]["records"][0].update(bucket=1),
    lambda d: d["cost_profile"]["records"][0].update(bucket=3),
    lambda d: d["cost_profile"]["records"][0].update(context_class=[]),
    lambda d: d["cost_profile"]["records"][0].update(verify_length=True),
    lambda d: d["cost_profile"]["records"][0].update(verify_length=2),
    lambda d: d["cost_profile"]["records"][0].update(service_ms=0.),
    lambda d: d["cost_profile"]["records"][0].update(service_ms=float("nan")),
    lambda d: d["cost_profile"]["records"][0].update(switch_ms=-1.),
    lambda d: d["control"].update(expected_hold_steps=True),
    lambda d: d["control"].update(min_hold_steps=-1),
    lambda d: d["control"].update(switch_gain=float("nan")),
])
def test_dspark_verify_profile_rejects_malformed_or_partial_configuration(tmp_path, mutate):
    document = _verify_profile_document()
    mutate(document)
    with pytest.raises(ValueError):
        _read_verify_profile(tmp_path, document, speculative_num_draft_tokens=7)


@pytest.mark.parametrize("signature", [{}, {"target": "other"}, {"target": True}, None])
def test_dspark_verify_profile_requires_exact_explicit_execution_signature(tmp_path, signature):
    with pytest.raises(ValueError):
        _read_verify_profile(tmp_path, _verify_profile_document(), expected_signature=signature)


def test_dspark_verify_profile_rejects_candidate_count_mismatch_and_duplicate_json_fields(tmp_path):
    import json
    from gllm.speculative.dspark_verify import load_dspark_verify_profile
    document = _verify_profile_document()
    with pytest.raises(ValueError, match="speculative_num_draft_tokens"):
        _read_verify_profile(tmp_path, document, speculative_num_draft_tokens=3)
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(document).replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'))
    with pytest.raises(ValueError, match="duplicate JSON field"):
        load_dspark_verify_profile(path, speculative_num_draft_tokens=7,
                                   expected_signature=document["execution_signature"])


@pytest.mark.parametrize("count", [0, True, 8, -1])
def test_dspark_verify_profile_rejects_invalid_maximum_candidate_count(tmp_path, count):
    with pytest.raises(ValueError, match="speculative_num_draft_tokens"):
        _read_verify_profile(tmp_path, _verify_profile_document(), speculative_num_draft_tokens=count)


def test_dspark_verify_profile_calibration_preserves_candidate_position_order(tmp_path):
    import math
    document = _verify_profile_document()
    scales, biases = [1., 2., 3., 4., 5., 6., 7.], [-2., -1., 0., 1., 2., 3., 4.]
    document["prediction"]["calibration"][0].update(scales=scales, biases=biases)
    values = (2., 1., 0., -1., -2., -3., -4.)
    profile = _read_verify_profile(tmp_path, document)
    expected = tuple(1. / (1. + math.exp(-(a*x+b))) for a, x, b in zip(scales, values, biases))
    assert profile.policy.predictor(SimpleNamespace(confidence_logits=values), 1) == pytest.approx(expected)



def _verify_public_runner(tmp_path, mode="eager", sampled=True, top_k=20):
    import json
    import torch
    from gllm.speculative.mtp import MtpMixin
    class Runner(MtpMixin):
        pass
    cost_mode = {"eager": "eager", "graph": "graph_draft", "overlap": "overlap_graph_draft_start"}[mode]
    if sampled and top_k == -1:
        cost_mode = {"eager": "eager", "graph": "graph", "overlap": "overlap_graph_start"}[mode]
    document = _verify_profile_document(mode=cost_mode)
    document["sampling_signature"] = [.6 if sampled else 0., top_k, .9, 1.]
    path = tmp_path / "public-profile.json"
    path.write_text(json.dumps(document))
    runner = Runner()
    runner.config = _dspark_config(dspark_verify_policy_path=str(path),
        disable_cuda_graph=mode == "eager", overlap_scheduling=mode == "overlap")
    runner.dspark_enabled = runner.mtp_enabled = True
    runner.speculative_num_draft_tokens = 7
    runner.max_running_seqs = 4
    weight = torch.empty(8, 1)
    runner._dspark_drafter = SimpleNamespace(num_draft_tokens=7,
        draft=SimpleNamespace(confidence_head=SimpleNamespace(proj=SimpleNamespace(weight=weight))))
    runner.output_hidden_states = torch.empty(4, 8)
    runner.memory_manager = SimpleNamespace(segment=None)
    runner._mtp_async_state = None
    runner._dspark_confidence_observer = None
    runner._mtp_gpu_prep = object()
    runner._mtp_gpu_prep_on = True
    runner._mtp_async_publish = False
    runner._mtp_verify_graph = mode != "eager"
    runner._mtp_draft_graph = False
    runner._piecewise_runner = None
    runner._verify_size_to_graph = {}
    runner._dspark_verify_graphs = {}
    runner._dspark_draft_graphs = {}
    runner._dspark_sampled_graphs = {}
    runner._dspark_verify_execution_signature = lambda: dict(document["execution_signature"])
    return runner, document


def test_dspark_verify_public_disabled_does_not_query_signature_or_change_class_hooks(monkeypatch):
    from gllm.speculative.mtp import MtpMixin
    runner = MtpMixin()
    runner.config = SimpleNamespace(dspark_verify_policy_path=None)
    def unexpected():
        raise AssertionError("disabled startup queried model/device/profile")
    runner._dspark_verify_execution_signature = unexpected
    marker = lambda runner: None
    monkeypatch.setattr(MtpMixin, "_dspark_verify_config_factory", staticmethod(marker))
    runner._init_dspark_verify_profile()
    assert runner._dspark_verify_profile is None and runner._dspark_verify_public_factories is None
    assert runner._dspark_verify_factory("_dspark_verify_config_factory") is marker
    with pytest.raises(RuntimeError, match="already frozen"):
        runner._init_dspark_verify_profile()


@pytest.mark.parametrize("mode", ["eager", "graph", "overlap"])
@pytest.mark.parametrize("sampled,top_k", [(False, 1), (True, 20), (True, -1)])
def test_dspark_verify_public_profile_uses_original_startup_guards_and_mode_config(tmp_path, monkeypatch, mode, sampled, top_k):
    import gllm.speculative.mtp as module
    class Transport:
        def __init__(self, **kwargs):
            self._confidence_device = object()
            self._busy = [False, False]
            self.seq_ids = ()
    monkeypatch.setattr(module, "MtpAsyncBatchState", Transport)
    runner, _ = _verify_public_runner(tmp_path, mode, sampled, top_k)
    runner._init_dspark_verify_profile()
    runner._init_dspark_confidence_observation()
    runner._init_dspark_verify_graph_lengths()
    runner._init_dspark_verify_eager()
    runner._init_dspark_verify_graph_policy()
    runner._init_dspark_verify_overlap_policy()
    assert runner._dspark_confidence_scratch.shape == (4, 7)
    assert runner._dspark_confidence_observer.run_id.startswith("dspark-verify-")
    assert getattr(type(runner), "_dspark_confidence_observer_factory") is None
    names = {"eager": "_dspark_verify_eager_config", "graph": "_dspark_verify_graph_config",
             "overlap": "_dspark_verify_overlap_config"}
    active = getattr(runner, names[mode])
    assert active.policy is runner._dspark_verify_profile.policy
    assert all(getattr(runner, name) is None for key, name in names.items() if key != mode)
    if mode != "eager":
        assert runner._dspark_verify_startup_lengths == (1, 3, 7)
    if mode == "graph":
        assert active.draft_graph
    if mode == "overlap":
        assert active.allow_zero
    with pytest.raises(RuntimeError, match="already frozen"):
        runner._init_dspark_verify_profile()


@pytest.mark.parametrize("mode", ["eager", "graph", "overlap"])
def test_dspark_verify_public_profile_signature_mismatch_fails_before_observation(tmp_path, mode):
    runner, _ = _verify_public_runner(tmp_path, mode)
    runner._dspark_verify_execution_signature = lambda: {"target": "different"}
    with pytest.raises(ValueError, match="signature mismatch"):
        runner._init_dspark_verify_profile()
    assert runner._mtp_async_state is None and runner._dspark_confidence_observer is None
    assert runner._dspark_verify_public_factories is None


def test_dspark_verify_public_profile_rejects_unrelated_mode_costs(tmp_path):
    import json
    runner, document = _verify_public_runner(tmp_path, "graph")
    for row in document["cost_profile"]["records"]:
        row["mode"] = "eager"
    from pathlib import Path
    Path(runner.config.dspark_verify_policy_path).write_text(json.dumps(document))
    with pytest.raises(ValueError, match="selected execution mode"):
        runner._init_dspark_verify_profile()
    assert runner._dspark_confidence_observer is None


def test_dspark_verify_public_profile_conflicts_with_private_hooks_and_is_worker_local(tmp_path, monkeypatch):
    runner, _ = _verify_public_runner(tmp_path)
    other, _ = _verify_public_runner(tmp_path)
    assert type(runner) is not type(other)
    monkeypatch.setattr(type(runner), "_dspark_verify_config_factory", staticmethod(lambda r: None))
    with pytest.raises(ValueError, match="conflicts"):
        runner._init_dspark_verify_profile()
    other._init_dspark_verify_profile()
    assert other._dspark_verify_profile is not None
    assert runner._dspark_verify_public_factories is None
    # Enabling one instance never installs a factory on its type or MtpMixin.
    assert getattr(type(other), "_dspark_verify_config_factory") is None


def test_dspark_verify_public_signature_uses_actual_metadata_and_selected_device(tmp_path, monkeypatch):
    import hashlib
    from importlib import metadata
    import torch
    from gllm.speculative.mtp import MtpMixin
    target, draft = tmp_path / "target", tmp_path / "draft"
    target.mkdir(); draft.mkdir()
    (target / "config.json").write_text('{"target":1}')
    (draft / "config.json").write_text('{"draft":1}')
    (target / "model.safetensors.index.json").write_text('{"weight_map":{}}')
    runner = MtpMixin()
    runner.model_path = str(target)
    runner.config = SimpleNamespace(dspark_model_path=str(draft), gpu_memory_util=.65, enable_prefix_caching=False)
    runner.memory_manager = SimpleNamespace(dtype=torch.bfloat16, page_size=16,
        ssm_cache_config=SimpleNamespace(dtype=torch.float32, conv_state_dtype=torch.bfloat16))
    runner.output_hidden_states = torch.empty(1, 8, dtype=torch.bfloat16)
    runner.attention_backend = "flashinfer"
    runner.max_running_seqs = 4
    runner.max_num_batched_tokens = 256
    runner._mtp_gpu_prep_on = True
    monkeypatch.setattr(metadata, "version", lambda name: {"flashinfer-python": "fixture-fi", "triton": "fixture-triton"}[name])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "GPU fixture")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))
    signature = runner._dspark_verify_execution_signature()
    assert signature["target_config_sha256"] == hashlib.sha256((target / "config.json").read_bytes()).hexdigest()
    assert signature["target_index_sha256"] != "unindexed" and signature["draft_index_sha256"] == "unindexed"
    assert signature["device"] == "GPU fixture" and signature["compute_capability"] == "8.0"
    assert signature["activation_dtype"] == "torch.bfloat16" and signature["ssm_state_dtype"] == "torch.float32"
    assert signature["flashinfer"] == "fixture-fi" and signature["token_budget"] == "256"
    (target / "config.json").write_text('{"target":2}')
    assert runner._dspark_verify_execution_signature()["target_config_sha256"] != signature["target_config_sha256"]



def test_dspark_verify_public_instances_of_same_type_do_not_share_enablement(tmp_path):
    from dataclasses import replace
    import json
    runner, document = _verify_public_runner(tmp_path)
    disabled = type(runner)()
    disabled.config = SimpleNamespace(dspark_verify_policy_path=None)
    other = type(runner)()
    other.__dict__.update(runner.__dict__)
    path = tmp_path / "other-profile.json"
    document["cost_profile"]["version"] = "other-cost-fixture"
    path.write_text(json.dumps(document))
    other.config = replace(runner.config, dspark_verify_policy_path=str(path))
    runner._init_dspark_verify_profile()
    disabled._init_dspark_verify_profile()
    other._init_dspark_verify_profile()
    assert disabled._dspark_verify_public_factories is None
    assert disabled._dspark_verify_factory("_dspark_confidence_observer_factory") is None
    assert runner._dspark_verify_profile is not other._dspark_verify_profile
    assert runner._dspark_verify_profile.policy.cost_profile_version == "cost-fixture-v1"
    assert other._dspark_verify_profile.policy.cost_profile_version == "other-cost-fixture"
    assert getattr(type(runner), "_dspark_confidence_observer_factory") is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["eager", "graph", "overlap"])
def test_dspark_verify_public_startup_allocates_original_cuda_observation_slots(tmp_path, mode):
    import torch
    runner, _ = _verify_public_runner(tmp_path, mode)
    runner.output_hidden_states = runner.output_hidden_states.cuda()
    runner._dspark_drafter.draft.confidence_head.proj.weight = (
        runner._dspark_drafter.draft.confidence_head.proj.weight.cuda())
    runner._init_dspark_verify_profile()
    runner._init_dspark_confidence_observation()
    runner._init_dspark_verify_graph_lengths()
    runner._init_dspark_verify_eager()
    runner._init_dspark_verify_graph_policy()
    runner._init_dspark_verify_overlap_policy()
    state = runner._mtp_async_state
    assert len(state._confidence_device) == 2 and len(state._confidence_host) == 2
    assert all(tensor.is_cuda for slot in state._confidence_device for tensor in slot)
    assert all(tensor.is_pinned() for slot in state._confidence_host for tensor in slot)
    assert not any(state._busy) and not state.seq_ids
    assert runner._dspark_confidence_scratch.is_cuda and runner._dspark_confidence_positions.is_cuda
    assert runner._dspark_confidence_observer.active_requests == 0
    assert len(runner._dspark_confidence_observer.records) == 0
    torch.cuda.synchronize()
