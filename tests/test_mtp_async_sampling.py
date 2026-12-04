"""Sampled acceptance shares the GPU completion used by greedy overlap."""
from types import SimpleNamespace

import pytest
import torch

from gllm.runtime.device_page_table import DevicePageTables

from gllm.speculative import mtp as mtp_module
from gllm.speculative.async_state import MtpAsyncCompletion
from gllm.speculative.mtp import MtpMixin, MtpQDist, MtpVerifyResult

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _runner(monkeypatch, *, asynchronous, sparse, tp_override=False, device="cuda"):
    runner = MtpMixin()
    n, k, vocab, hidden = 3, 3, 8, 2
    seqs = [SimpleNamespace(
        seq_id=i, token_ids=[4, 5], computed_token_num=1,
        to_compute_token_num=1, to_compute_tokens=[5], temperature=1.0,
        top_k=2 if sparse else -1, repetition_penalty=1.05,
        ssm_block_table=[10*i+j for j in range(4)], recurrent_state_slot=10*i,
    ) for i in range(n)]
    runner.input_data = SimpleNamespace(num_decodes=n, seqs=seqs)
    runner.model = SimpleNamespace(mtp=object())
    runner.memory_manager = SimpleNamespace(
        vocab_size=vocab, dtype=torch.float32, ssm_segment=object(),
        pre_allocate_page_for_lengths=lambda *args: None,
    )
    host = torch.empty(n, dtype=torch.int64, pin_memory=device == "cuda")
    runner._mtp_staging = SimpleNamespace(
        seed_hidden=torch.empty(n, hidden, device=device),
        x1_host=host, x1_host_np=host.numpy(),
        x1_gpu=torch.empty(n, device=device, dtype=torch.int64),
        row_idx=torch.arange(n, device=device),
        install_ctx_host=host.clone().pin_memory() if device == "cuda" else host.clone(),
    )
    runner._mtp_staging.install_ctx_host_np = runner._mtp_staging.install_ctx_host.numpy()
    runner.speculative_num_draft_tokens = k
    runner.max_running_seqs = n
    runner._mtp_can_sample = True
    runner._mtp_sampling_seen = False
    runner._mtp_async_publish = asynchronous
    runner._mtp_async_state = None
    runner._mtp_prep_epoch = 0
    runner._mtp_relay = {}
    runner._mtp_rng = None
    runner._mtp_step = 0
    runner._mtp_draft_graph = True
    runner._draft_size_to_graph_sampled_sparse = {n: object()}
    runner._draft_size_to_graph_sampled = {n: object()}
    runner._record_mtp_metrics = lambda *args: None
    runner.sampler = SimpleNamespace(_structured=None)
    drafts = torch.ones(n, k, device=device, dtype=torch.int64)
    q = torch.zeros(n, k, vocab, device=device)
    q[:, :, 1] = 1
    # Accept zero, one and all drafts respectively; residual/bonus always 2.
    pred = torch.tensor([[2, 2, 2, 2], [1, 2, 2, 2], [1, 1, 1, 2]], device=device)
    logits = torch.full((n*4, vocab), -float("inf"), device=device)
    logits.scatter_(1, pred.reshape(-1, 1), 0)
    vhidden = torch.arange(n*4*hidden, device=device, dtype=torch.float32).reshape(n*4, hidden)

    def draft(*args, **kwargs):
        runner._drafts_gpu = drafts
        if sparse:
            vals, idx = q.topk(2, dim=-1)
            return None, MtpQDist(vals=vals, idx=idx, drawn=q[:, :, 1])
        return None, MtpQDist(dense=q)

    runner._draft_chain_graph = draft
    runner._mtp_verify_target = lambda **kwargs: MtpVerifyResult(logits.clone(), vhidden, None, [])
    runner._mtp_sample_params = lambda *args, **kwargs: (
        torch.ones(n, 1, device=device), torch.full((n,), 2, device=device),
        torch.ones(n, device=device),
    )
    runner.penalty_commits = []
    penalty = SimpleNamespace(
        verify=lambda *args: None,
        commit=lambda candidates, count: runner.penalty_commits.append((candidates.clone(), count.clone())),
    )
    monkeypatch.setattr(mtp_module.SpeculativeRepetitionPenalty, "prepare", lambda *args: penalty)
    monkeypatch.setattr(mtp_module, "get_tp_size", lambda: 2 if tp_override else 1)
    if tp_override:
        # Emulate rank zero overriding this rank's independently drawn result.
        decisions = torch.tensor([[2, 0, 1], [3, 3, 3]], device=device)
        runner._mtp_bcast_tp = lambda value: value.copy_(decisions)
    return runner, seqs, vhidden


@cuda
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("tp_override", [False, True])
def test_sampled_acceptance_matches_sync_without_reading_gpu_on_host(monkeypatch, sparse, tp_override):
    sync, _, _ = _runner(monkeypatch, asynchronous=False, sparse=sparse, tp_override=tp_override)
    x1 = [5, 5, 5]
    hidden = torch.zeros(3, 2, device="cuda")
    expected = sync._mtp_decode(hidden, x1)
    runner, seqs, vhidden = _runner(monkeypatch, asynchronous=True, sparse=sparse, tp_override=tp_override)
    original_cpu, original_list, original_item = torch.Tensor.cpu, torch.Tensor.tolist, torch.Tensor.item

    def reject_device_read(original):
        def wrapped(tensor, *args, **kwargs):
            if tensor.is_cuda:
                raise AssertionError("sampled acceptance read GPU state on the host")
            return original(tensor, *args, **kwargs)
        return wrapped

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "cpu", reject_device_read(original_cpu))
        guard.setattr(torch.Tensor, "tolist", reject_device_read(original_list))
        guard.setattr(torch.Tensor, "item", reject_device_read(original_item))
        completion = runner._mtp_decode(hidden, x1)
    assert isinstance(completion, MtpAsyncCompletion)
    valid, committed = completion.collect()
    assert committed == expected
    state = runner._mtp_async_state
    counts = torch.tensor(valid, device="cuda")
    # One of the two tokens is the uncached x1; each row then caches x1 plus
    # its accepted drafts, i.e. ``valid`` tokens.
    torch.testing.assert_close(state.context_lens, counts+1)
    torch.testing.assert_close(state.resume_num_accepted, counts)
    assert completion.consumed_inputs() == x1
    # Each emitted row ends with the bonus, which is also the successor's x1.
    expected_bonus = torch.tensor([row[-1] for row in expected], device="cuda")
    assert [sync._mtp_relay[s.seq_id][0] for s in seqs] == (counts + 1).tolist()
    torch.testing.assert_close(state.relay_tokens, expected_bonus)
    torch.testing.assert_close(state.relay_hidden, vhidden[torch.arange(3, device="cuda")*4+counts-1])
    torch.testing.assert_close(runner.penalty_commits[0][1], counts-1)
    # CPU GDN tables stay unchanged until drain; GPU resume columns carry the decision.
    assert seqs[1].ssm_block_table == [10, 11, 12, 13]


@pytest.mark.parametrize("dspark", [False, True])
@pytest.mark.parametrize("sampled_peer", [False, True])
@pytest.mark.parametrize("temperature,top_k", [
    (.6, 1), (0., 20), (1e-6, -1), (1e-5, 20),
])
def test_chain_graph_selection_matches_ordinary_greedy_predicate(
    dspark, sampled_peer, temperature, top_k,
):
    from gllm.layers.sampler import Sampler

    runner = MtpMixin()
    seqs = [SimpleNamespace(seq_id=1, temperature=temperature, top_k=top_k)]
    if sampled_peer:
        seqs.append(SimpleNamespace(seq_id=2, temperature=.6, top_k=2))
    runner._mtp_can_sample = True
    runner._mtp_async_state = SimpleNamespace(can_remap=lambda ids: True)
    runner._mtp_gpu_prep_on = runner._mtp_draft_graph = runner._mtp_verify_graph = True
    # Only greedy graphs are available. Sampled rows must not chain through them.
    runner._draft_size_to_graph = {4: object()}
    runner._draft_size_to_graph_sampled_sparse = {}
    runner._draft_size_to_graph_sampled = {}
    runner._verify_size_to_graph = {4: object()}
    if dspark:
        runner._dspark_drafter = object()
        runner._dspark_draft_graphs = {4: object()}
        runner._dspark_sampled_graphs = {}
    flags = Sampler._get_sampling_flags(SimpleNamespace(seqs=seqs))
    assert runner.mtp_async_can_chain(seqs) == flags["is_all_greedy"]


@cuda
@pytest.mark.parametrize("backend", ["mtp_graph", "mtp_eager", "dspark"])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("temperature,top_k", [(.6, 1), (1., 1), (0., 20), (0., -1)])
def test_decode_all_greedy_matches_ordinary_without_temperature_scaling(
    monkeypatch, backend, asynchronous, temperature, top_k,
):
    from gllm.layers.sampler import Sampler
    from gllm.runtime.input_data import InputData

    runner, seqs, hidden = _runner(monkeypatch, asynchronous=asynchronous, sparse=False)
    runner.memory_manager.dtype = torch.bfloat16
    runner.memory_manager.build_repetition_penalty_mask = lambda seqs: None
    runner.capture_sizes = [3]
    runner._mtp_draft_graph = backend != "mtp_eager"
    for seq in seqs:
        seq.temperature, seq.top_k, seq.top_p = temperature, top_k, .9
        seq.repetition_penalty = 1.
    data = InputData.__new__(InputData)
    data.seqs, data.memory_manager = seqs, runner.memory_manager
    data.prepare_sample()
    logits = torch.full((3, 8), -float("inf"), dtype=torch.bfloat16, device="cuda")
    logits[:, :2] = torch.tensor([1.21875, 1.2265625], device="cuda")
    expected = Sampler().forward_gpu(logits.clone(), data)
    assert expected.tolist() == [1, 1, 1]
    runner._mtp_verify_target = lambda **kwargs: MtpVerifyResult(
        logits.repeat_interleave(4, dim=0), hidden, None, [])
    drafts = expected[:, None].expand(3, 3).clone()

    def propose(*args, **kwargs):
        assert not kwargs.get("sampled", False)
        runner._drafts_gpu = drafts
        return drafts if backend == "dspark" else None

    runner._draft_chain_graph = runner._draft_chain_eager = propose
    if backend == "dspark":
        runner._dspark_drafter = object()
        runner._dspark_propose = propose

    def sampled_path(*args, **kwargs):
        pytest.fail("An ordinary all-greedy batch entered rejection sampling")

    runner._mtp_sample_params = runner._mtp_rng_step = sampled_path
    result = runner._mtp_decode(torch.zeros(3, 2, device="cuda"), [5, 5, 5])
    if asynchronous:
        valid, result = result.collect()
        assert valid == [4, 4, 4]
    assert result == [[1, 1, 1, 1]] * 3
    assert not runner._mtp_sampling_seen
    torch.testing.assert_close(runner.penalty_commits[0][1],
                               torch.full((3,), 3, device="cuda", dtype=torch.int64))


@cuda
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("temperature", [1e-6, 1e-5])
@pytest.mark.parametrize("top_k", [-1, 20, 65])
def test_decode_small_positive_temperature_preserves_staged_target_support(
    monkeypatch, asynchronous, temperature, top_k,
):
    from gllm.layers import sampler as sampler_module
    from gllm.runtime.input_data import InputData

    runner, seqs, hidden = _runner(
        monkeypatch, asynchronous=asynchronous, sparse=top_k == 20)
    vocab = 129  # Larger than the erroneous 65-slot route.
    runner.memory_manager.vocab_size = vocab
    runner.memory_manager.dtype = torch.bfloat16
    runner.memory_manager.build_repetition_penalty_mask = lambda seqs: None
    for seq in seqs:
        seq.temperature, seq.top_k, seq.top_p = temperature, top_k, 1.
        seq.repetition_penalty = 1.
    data = InputData.__new__(InputData)
    data.seqs, data.memory_manager = seqs, runner.memory_manager
    data.prepare_sample()
    runner._sp_host_f = runner._sp_host_k = None
    runner._sp_dev_f = runner._sp_dev_k = None
    runner._mtp_sample_params = MtpMixin._mtp_sample_params.__get__(runner)
    logits = torch.linspace(0., -2., vocab, device="cuda",
                            dtype=torch.bfloat16).repeat(3, 1)
    ordinary_probs = []

    def sample(probs, ks, ps):
        weights = sampler_module._joint_top_k_top_p_probs(probs, ks, ps)
        ordinary_probs.append(weights.clone())
        return weights.argmax(-1)

    monkeypatch.setattr(sampler_module, "_fused_top_k_top_p_sample", sample)
    sampler_module.Sampler().forward_gpu(logits.clone(), data)
    expected = ordinary_probs[0]
    assert torch.equal(data.temperature, torch.ones_like(data.temperature))
    if top_k == -1:
        assert bool((expected[:, 65:] > 0).all())
    runner._mtp_verify_target = lambda **kwargs: MtpVerifyResult(
        logits.repeat_interleave(4, dim=0), hidden, None, [])
    drafts = torch.ones((3, 3), device="cuda", dtype=torch.int64)
    dense_q = torch.zeros((3, 3, vocab), device="cuda")
    dense_q[:, :, 1] = 1.
    if top_k == 20:
        vals, idx = dense_q.topk(2, dim=-1)
        q = MtpQDist(vals=vals, idx=idx, drawn=dense_q[:, :, 1])
    else:
        q = MtpQDist(dense=dense_q)
    saved_q = {name: getattr(q, name).clone()
               for name in ("dense", "vals", "idx", "drawn")
               if getattr(q, name) is not None}

    def propose(*args, **kwargs):
        runner._drafts_gpu = drafts
        return None, q

    runner._draft_chain_graph = propose
    accept, seen = runner._mtp_target_accept, []

    def inspect(values, temps, ks, ps, *args, capacity, **kwargs):
        expected_capacity = top_k + 64 if top_k == 20 else None
        assert capacity == expected_capacity
        torch.testing.assert_close(temps, data.temperature[:, None].repeat_interleave(4, 0),
                                   atol=0, rtol=0)
        torch.testing.assert_close(ks, data.top_k.repeat_interleave(4), atol=0, rtol=0)
        torch.testing.assert_close(ps, data.top_p.repeat_interleave(4), atol=0, rtol=0)
        result = accept(values, temps, ks, ps, *args, capacity=capacity, **kwargs)
        torch.testing.assert_close(result[1], expected, atol=0, rtol=0)
        seen.append(capacity)
        return result

    runner._mtp_target_accept = inspect
    result = runner._mtp_decode(torch.zeros(3, 2, device="cuda"), [5, 5, 5])
    if asynchronous:
        valid, result = result.collect()
        assert all(1 <= n <= 4 for n in valid)
    assert seen and len(result) == 3
    for name, value in saved_q.items():
        assert torch.equal(getattr(q, name), value)


@cuda
@pytest.mark.parametrize("chunk_seqs", [1, 2])
def test_dense_acceptance_is_unchanged_when_p_is_chunked(monkeypatch, chunk_seqs):
    x1, hidden = [5, 5, 5], torch.zeros(3, 2, device="cuda")
    whole, _, _ = _runner(monkeypatch, asynchronous=False, sparse=False)
    expected = whole._mtp_decode(hidden, x1)
    runner, _, _ = _runner(monkeypatch, asynchronous=False, sparse=False)
    runner._DENSE_P_CHUNK_BYTES = runner._TARGET_P_WORK_BYTES_PER_ELEMENT * 8 * 4 * chunk_seqs
    transform, rows = runner._mtp_target_probs_static, []
    runner._mtp_target_probs_static = lambda logits, *args, **kwargs: rows.append(len(logits)) or transform(logits, *args, **kwargs)
    assert runner._mtp_decode(hidden, x1) == expected
    # All 12 verify rows are transformed once, a whole sequence at a time.
    assert sum(rows) == 12 and max(rows) <= 4 * chunk_seqs and all(n % 4 == 0 for n in rows)


@cuda
def test_sampled_successor_uses_gpu_relay_before_predecessor_collection(monkeypatch):
    runner, seqs, _ = _runner(monkeypatch, asynchronous=True, sparse=True)
    first = runner._mtp_decode(torch.zeros(3, 2, device="cuda"), [5, 5, 5])
    state = runner._mtp_async_state
    # Simulate optimistic scheduler placeholders while the first output is pending.
    for seq in seqs:
        seq.token_ids.extend([-1]*4)
    second = runner._mtp_decode(state.relay_hidden, state.relay_tokens)
    assert all(state._busy)
    first_valid, first_tokens = first.collect()
    second_valid, second_tokens = second.collect()
    assert first_valid == second_valid == [1, 2, 4]
    assert first.consumed_inputs() == [5, 5, 5]
    # The first step's bonus is emitted there and consumed by the successor.
    assert [row[-1] for row in first_tokens] == [2, 2, 2]
    assert second.consumed_inputs() == [2, 2, 2]
    assert state.context_lens.tolist() == [3, 5, 9]


def test_sampled_chain_requires_the_matching_graph_family():
    runner = MtpMixin()
    runner._mtp_can_sample = True
    runner._mtp_async_state = SimpleNamespace(can_remap=lambda ids: True)
    runner._mtp_gpu_prep_on = runner._mtp_draft_graph = runner._mtp_verify_graph = True
    runner._draft_size_to_graph = {4: object()}
    runner._draft_size_to_graph_sampled_sparse = {}
    runner._draft_size_to_graph_sampled = {}
    runner._verify_size_to_graph = {4: object()}
    seqs = [SimpleNamespace(seq_id=1, temperature=1.0, top_k=20)]
    assert not runner.mtp_async_can_chain(seqs)
    runner._draft_size_to_graph_sampled_sparse[4] = object()
    assert runner.mtp_async_can_chain(seqs)
    seqs[0].top_k = -1
    assert not runner.mtp_async_can_chain(seqs)
    runner._draft_size_to_graph_sampled[4] = object()
    assert runner.mtp_async_can_chain(seqs)
    runner._mtp_verify_graph = False
    assert not runner.mtp_async_can_chain(seqs)


@cuda
def test_parameter_uploads_do_not_overwrite_the_inflight_predecessor():
    runner = MtpMixin()
    runner.memory_manager = SimpleNamespace(vocab_size=128)
    runner.max_running_seqs = 2
    runner._sp_host_f = None
    runner._mtp_prep_epoch = 0
    seq = SimpleNamespace(temperature=0.8, top_k=20, top_p=0.95)
    # Allocate before the delay: allocation itself may synchronize.
    runner._mtp_sample_params([seq], torch.device("cuda"))
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(20_000_000)
        first = tuple(x.clone() for x in runner._mtp_sample_params([seq], torch.device("cuda")))
        runner._mtp_prep_epoch += 1
        seq.temperature, seq.top_k, seq.top_p = 1.2, 40, 0.7
        second = tuple(x.clone() for x in runner._mtp_sample_params([seq], torch.device("cuda")))
    stream.synchronize()
    assert first[0].item() == pytest.approx(0.8)
    assert first[1].item() == 20
    assert first[2].item() == pytest.approx(0.95)
    assert second[0].item() == pytest.approx(1.2)
    assert second[1].item() == 40
    assert second[2].item() == pytest.approx(0.7)


@cuda
@pytest.mark.parametrize("sparse_q", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_target_acceptance_helpers_replay_changed_inputs(sparse_q, dtype):
    """Synthetic acceptance/probability graph; no target backbone or weights."""
    runner = MtpMixin()
    n, k, vocab = 4, 2, 129
    runner._DENSE_P_CHUNK_BYTES = runner._TARGET_P_WORK_BYTES_PER_ELEMENT * vocab * (k + 1) * 2
    probabilities = torch.zeros(n, k + 1, vocab, device="cuda")
    probabilities[..., 0] = .2
    probabilities[..., 1] = .3
    probabilities[..., -1] = .5
    logits = probabilities.log().to(dtype).reshape(-1, vocab)
    temps = torch.ones(n * (k + 1), 1, device="cuda")
    ks = torch.full((n * (k + 1),), vocab, device="cuda")
    ps = torch.ones(n * (k + 1), device="cuda")
    drafts = torch.zeros(n, k, dtype=torch.int64, device="cuda")
    u = torch.tensor([[.9, .1], [.1, .9], [.1, .1], [.1, .9]], device="cuda")
    dense = torch.zeros(n, k, vocab, device="cuda")
    dense[..., 0], dense[..., 1] = .8, .2
    vals = torch.tensor([.8, .2], device="cuda").expand(n, k, 2).clone()
    idx = torch.tensor([0, 1], device="cuda").expand(n, k, 2).clone()
    drawn = torch.full((n, k), .8, device="cuda")
    q = MtpQDist(vals=vals, idx=idx, drawn=drawn) if sparse_q else MtpQDist(dense=dense)

    def run():
        q_d = runner._mtp_q_drawn(q, drafts)
        na, p_row = runner._mtp_dense_accept(logits, temps, ks, ps, drafts, q_d, u)
        q_row = runner._mtp_q_row(q, na.long().clamp(max=k - 1), vocab)
        residual = torch.where((na < k).unsqueeze(1),
                               (p_row - q_row).clamp_min(0), p_row)
        return na, p_row, residual

    for _ in range(2):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    first = None
    last = None
    for stage in range(3):
        if stage == 1:
            probabilities[..., 0], probabilities[..., 1], probabilities[..., -1] = .6, .1, .3
            logits.copy_(probabilities.log().to(dtype).reshape(-1, vocab))
        if stage == 2:
            dense[..., 0], dense[..., 1] = .5, .5
            vals.fill_(.5)
            drawn.fill_(.5)
        expected = run()
        graph.replay()
        torch.cuda.synchronize()
        for observed, reference in zip(actual, expected):
            torch.testing.assert_close(observed, reference, atol=0., rtol=0.)
        assert actual[2][:, -1].gt(0).all()  # Target mass outside q survives.
        if first is None:
            first = tuple(x.clone() for x in actual)
        if stage == 1:
            assert not torch.equal(actual[1], first[1])
            last = actual[0].clone()
        if stage == 2:
            assert not torch.equal(actual[0], last)


@cuda
@pytest.mark.parametrize("sparse_q", [False, True])
def test_one_proposal_first_output_matches_full_target_distribution(sparse_q):
    """Synthetic one-proposal output distribution through actual GPU helpers."""
    import math

    runner = MtpMixin()
    n, vocab = 65536, 3
    torch.manual_seed(20261126 + int(sparse_q))
    p = torch.tensor([.2, .3, .5], device="cuda")
    q_row = torch.tensor([.8, .2, 0.], device="cuda").expand(n, vocab).contiguous()
    drafts = torch.multinomial(q_row, 1)
    q_d = q_row.gather(1, drafts)
    if sparse_q:
        q = MtpQDist(
            vals=q_row[:, :2].unsqueeze(1),
            idx=torch.tensor([0, 1], device="cuda").expand(n, 1, 2),
            drawn=q_d)
    else:
        q = MtpQDist(dense=q_row.unsqueeze(1))
    logits = p.log().expand(n * 2, vocab).contiguous()
    na, target = runner._mtp_dense_accept(
        logits, torch.ones(n * 2, 1, device="cuda"),
        torch.full((n * 2,), vocab, device="cuda"),
        torch.ones(n * 2, device="cuda"), drafts,
        runner._mtp_q_drawn(q, drafts), torch.rand(n, 1, device="cuda"))
    selected_q = runner._mtp_q_row(q, torch.zeros(n, dtype=torch.long, device="cuda"), vocab)
    residual = torch.where((na == 0).unsqueeze(1),
                           (target - selected_q).clamp_min(0), target)
    bonus = torch.multinomial(residual, 1).squeeze(1)
    first = torch.where(na > 0, drafts[:, 0], bonus)
    counts = torch.bincount(first, minlength=vocab).cpu()
    expected = p.cpu().double()
    error = (counts.double() / n - expected).abs()
    # Register both q representations, all three bins: family alpha 0.001.
    log_factor = math.log(2 * 6 / .001)
    bound = (2 * expected * (1 - expected) * log_factor / n).sqrt() + 2 * log_factor / (3 * n)
    assert bool((error <= bound).all()), (counts.tolist(), error.tolist(), bound.tolist())
    assert counts[2] > 0  # This token cannot be proposed by q.


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("temperature", [1.-5e-6, 1.+5e-6])
@pytest.mark.parametrize("context", ["solo", "sampled_peer", "greedy_peer"])
def test_target_temperature_gate_matches_real_ordinary_entry(
    monkeypatch, dtype, temperature, context,
):
    from gllm.layers import sampler as sampler_module

    seqs = [SimpleNamespace(temperature=temperature, top_k=4)]
    rows = [[0., -1., -2., -3.]]
    if context != "solo":
        seqs.append(SimpleNamespace(temperature=.6,
                                   top_k=1 if context == "greedy_peer" else 4))
        rows.append([-.5, .2, 1., -1.])
    logits = torch.tensor(rows, dtype=dtype, device="cuda")
    temps = torch.tensor([s.temperature for s in seqs], device="cuda")
    ks = torch.tensor([s.top_k for s in seqs], dtype=torch.int32, device="cuda")
    ps = torch.ones(len(seqs), device="cuda")
    ps[0] = logits[0].softmax(-1)[0].float()
    data = SimpleNamespace(seqs=seqs, temperature=temps, top_k=ks, top_p=ps,
                           needs_repetition_penalty=False)
    captured = []
    def sample(weights, count):
        assert count == 1
        captured.append(weights.clone())
        return weights.argmax(-1, keepdim=True)
    monkeypatch.setattr(torch, "multinomial", sample)
    monkeypatch.setattr(sampler_module, "top_k_top_p_sampling_from_probs", None)
    ordinary = sampler_module.Sampler()
    tokens = ordinary.forward_gpu(logits.clone(), data)
    expected = captured[0].clone()
    greedy = ks == 1
    expected[greedy] = 0
    expected[greedy, tokens[greedy]] = 1
    need_temperature = ordinary._get_sampling_flags(data)["need_temperature"]
    original = logits.clone()
    actual = MtpMixin._mtp_target_probs_static(
        logits, temps[:, None], ks, ps, need_temperature=need_temperature)
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    assert torch.equal(actual > 0, expected > 0)
    torch.testing.assert_close(logits, original, atol=0., rtol=0.)


@cuda
@pytest.mark.parametrize("peer_temperature", [1., .6])
def test_decode_passes_batch_temperature_gate_to_all_target_chunks(monkeypatch, peer_temperature):
    from gllm.layers.sampler import Sampler

    runner, seqs, _ = _runner(monkeypatch, asynchronous=False, sparse=True)
    seqs[0].temperature = 1.+5e-6
    seqs[1].temperature = peer_temperature
    runner._DENSE_P_CHUNK_BYTES = runner._COMPACT_P_WORK_BYTES_PER_ELEMENT * 8 * 4
    expected = Sampler()._get_sampling_flags(SimpleNamespace(
        seqs=seqs, needs_repetition_penalty=False))["need_temperature"]
    transform, seen = runner._mtp_compact_target_stats, []
    def observe(logits, *args, **kwargs):
        seen.append(kwargs["need_temperature"])
        return transform(logits, *args, **kwargs)
    monkeypatch.setattr(runner, "_mtp_compact_target_stats", observe)
    runner._mtp_decode(torch.zeros(3, 2, device="cuda"), [5, 5, 5])
    assert seen == [expected] * 3


@cuda
@pytest.mark.parametrize("sparse_q", [False, True])
@pytest.mark.parametrize("boundary", ["top_p", "mixed_greedy", "temperature_zero"])
def test_target_decode_matches_real_parameter_uploads(monkeypatch, sparse_q, boundary):
    from gllm.layers import sampler as sampler_module
    from gllm.runtime.input_data import InputData

    runner, seqs, hidden = _runner(monkeypatch, asynchronous=False, sparse=sparse_q)
    runner.memory_manager.dtype = torch.bfloat16
    runner.memory_manager.build_repetition_penalty_mask = lambda seqs: None
    for i, seq in enumerate(seqs):
        seq.temperature = .6 if boundary != "top_p" else 1.
        seq.top_k = 1 if boundary == "mixed_greedy" and i == 0 else 2
        if boundary == "temperature_zero" and i == 0:
            seq.temperature, seq.top_k = 0., 20
        seq.top_p = .9
        seq.repetition_penalty = 1.
    # Use the real ordinary uploader and real speculative pinned-buffer uploader.
    data = InputData.__new__(InputData)
    data.seqs, data.memory_manager = seqs, runner.memory_manager
    data.prepare_sample()
    runner._sp_host_f = runner._sp_host_k = None
    runner._sp_dev_f = runner._sp_dev_k = None
    runner._mtp_sample_params = MtpMixin._mtp_sample_params.__get__(runner)
    values = [0., -2.1875] if boundary == "top_p" else [1.21875, 1.2265625]
    base = torch.full((3, 8), -float("inf"), dtype=torch.bfloat16, device="cuda")
    base[:, :2] = torch.tensor(values, dtype=torch.bfloat16, device="cuda")
    ordinary_probs = []
    def ordinary_sample(probs, ks, ps):
        filtered = sampler_module._joint_top_k_top_p_probs(probs, ks, ps)
        ordinary_probs.append(filtered.clone())
        return filtered.argmax(-1)
    monkeypatch.setattr(sampler_module, "_fused_top_k_top_p_sample", ordinary_sample)
    ordinary = sampler_module.Sampler()
    tokens = ordinary.forward_gpu(base.clone(), data)
    expected = ordinary_probs[0]
    greedy = data.top_k == 1
    expected[greedy] = 0.
    expected[greedy, tokens[greedy]] = 1.
    if boundary == "top_p":
        assert expected[:, 1].eq(0).all()
    else:
        assert tokens[0].item() == (1 if boundary == "temperature_zero" else 0)
    # Verify uses identical fixed logits in every candidate position. Force
    # request-aligned chunks so the upload/cast is checked for every chunk.
    runner._mtp_verify_target = lambda **kwargs: MtpVerifyResult(
        base.repeat_interleave(4, dim=0), hidden, None, [])
    runner._DENSE_P_CHUNK_BYTES = runner._COMPACT_P_WORK_BYTES_PER_ELEMENT * 8 * 4
    transform, accept, seen, selected = runner._mtp_compact_target_stats, runner._mtp_target_accept, [], []
    def inspect(logits, temps, ks, ps, capacity, **kwargs):
        assert temps.dtype == ps.dtype == data.temperature.dtype == torch.bfloat16
        seen.append((temps.clone(), ks.clone(), ps.clone()))
        return transform(logits, temps, ks, ps, capacity, **kwargs)
    def inspect_accept(*args, **kwargs):
        result = accept(*args, **kwargs)
        selected.append(result[1])
        return result
    runner._mtp_compact_target_stats = inspect
    runner._mtp_target_accept = inspect_accept
    draft_original = runner._draft_chain_graph
    proposals = []
    def draft(*args, **kwargs):
        result = draft_original(*args, **kwargs)
        q = result[1]
        saved = {name: getattr(q, name).clone() for name in ("dense", "vals", "idx", "drawn")
                 if getattr(q, name) is not None}
        proposals.append((q, saved))
        return result
    runner._draft_chain_graph = draft
    runner._mtp_decode(torch.zeros(3, 2, device="cuda"), [5, 5, 5])
    assert len(seen) == 3
    torch.testing.assert_close(torch.cat([x[0] for x in seen]), data.temperature[:, None].repeat_interleave(4, 0),
                               atol=0, rtol=0)
    torch.testing.assert_close(torch.cat([x[1] for x in seen]), data.top_k.repeat_interleave(4),
                               atol=0, rtol=0)
    torch.testing.assert_close(torch.cat([x[2] for x in seen]), data.top_p.repeat_interleave(4),
                               atol=0, rtol=0)
    assert len(selected) == 1
    torch.testing.assert_close(selected[0], expected, atol=0, rtol=0)
    assert proposals
    for q, saved in proposals:
        for name, value in saved.items():
            assert torch.equal(getattr(q, name), value)
    # Target casts must not rewrite the shared FP32 staging used by Draft.
    assert runner._sp_dev_f.dtype == torch.float32
    torch.testing.assert_close(runner._sp_dev_f[0, :3],
                               torch.tensor([s.temperature if s.temperature > 1e-5 else 1.
                                             for s in seqs], device="cuda"))
    torch.testing.assert_close(runner._sp_dev_f[1, :3],
                               torch.tensor([s.top_p for s in seqs], device="cuda"))


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sparse_q", [False, True])
def test_compact_target_shared_accept_replays_without_scalar_reads(dtype, sparse_q):
    runner = MtpMixin()
    n, k, vocab, cap = 3, 3, 129, 84
    dev = "cuda"
    runner._DENSE_P_CHUNK_BYTES = runner._COMPACT_P_WORK_BYTES_PER_ELEMENT*vocab*(k+1)
    logits = torch.linspace(2, -10, vocab, dtype=dtype, device=dev).repeat(n*(k+1), 1)
    temps = torch.full((n*(k+1), 1), .6, dtype=dtype, device=dev)
    ks = torch.full((n*(k+1),), 20, device=dev)
    ps = torch.full((n*(k+1),), .9, dtype=dtype, device=dev)
    drafts = torch.tensor([[0, 1, 2], [2, 1, 0], [1, 0, 3]], device=dev)
    q = torch.zeros(n, k, vocab, device=dev)
    q[:, :, :4] = .25
    if sparse_q:
        vals, idx = q.topk(4, dim=-1)
        dist = MtpQDist(vals=vals, idx=idx, drawn=q.gather(2, drafts[:, :, None]).squeeze(-1))
    else:
        dist = MtpQDist(dense=q)
    q_d = runner._mtp_q_drawn(dist, drafts)
    u = torch.tensor([[.99, .1, .1], [.1, .99, .1], [.01, .01, .01]], device=dev)
    def execute():
        na, p = runner._mtp_target_accept(
            logits, temps, ks, ps, drafts, q_d, u, capacity=cap)
        q_row = runner._mtp_q_row(dist, na.clamp(max=k-1), vocab)
        weights = runner._mtp_target_residual(p, q_row, na == k)
        tokens = torch.multinomial(weights, 1).squeeze(1)
        return na, weights, tokens
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            execute()
    stream.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as eager_prof:
        execute()
        torch.cuda.synchronize()
    assert not [e.name for e in eager_prof.events() if e.name in
                ("aten::item", "aten::_local_scalar_dense", "aten::is_nonzero", "aten::sort")]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = execute()
    for kind in ("safe", "spill", "mixed", "safe_again"):
        logits.copy_(torch.linspace(2, -10, vocab, dtype=dtype, device=dev).repeat(n*(k+1), 1))
        ks.fill_(20)
        if kind == "spill":
            logits.zero_()
        elif kind == "mixed":
            logits[:k+1].zero_()
            ks[-(k+1):].fill_(1)
            logits[-(k+1):].fill_(-1000.)
            logits[-(k+1):, 0] = 1.21875
            logits[-(k+1):, 1] = 1.2265625
        expected_na, expected_p = runner._mtp_dense_accept(logits, temps, ks, ps, drafts, q_d, u)
        q_row = runner._mtp_q_row(dist, expected_na.clamp(max=k-1), vocab)
        expected = runner._mtp_target_residual(expected_p, q_row, expected_na == k)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            graph.replay()
            torch.cuda.synchronize()
        scalar = [e.name for e in prof.events() if e.name in
                  ("aten::item", "aten::_local_scalar_dense", "aten::is_nonzero", "aten::sort")]
        assert not scalar, scalar
        na, actual, tokens = captured
        assert torch.equal(na, expected_na)
        assert torch.equal(actual > 0, expected > 0)
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
        assert actual.gather(1, tokens[:, None]).gt(0).all()
    graph.reset()


@cuda
def test_target_profile_exercises_dense_and_compact_transforms(monkeypatch):
    runner = MtpMixin()
    runner.mtp_enabled = runner._mtp_can_sample = True
    runner.speculative_num_draft_tokens = 3
    runner.max_running_seqs, runner.max_num_batched_tokens = 3, 12
    runner._mtp_max_batch = 0
    runner.memory_manager = SimpleNamespace(vocab_size=129, dtype=torch.bfloat16,
        gpu_memory_util=.9, max_recurrent_requests=lambda budget: None)
    runner.model_loader = SimpleNamespace(dtype=torch.bfloat16)
    monkeypatch.setattr(mtp_module, "is_last_pp_rank", lambda: True)
    original = runner._mtp_target_accept
    seen = []
    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        seen.append((kwargs["capacity"], tuple(result[1].shape)))
        return result
    runner._mtp_target_accept = observe
    with runner.mtp_profile_step():
        assert seen == []
    assert seen == [(None, (3, 129)), (128, (3, 129))]


def _confidence_runner(monkeypatch, mode):
    from gllm.models.qwen38_dspark import Qwen38DSpark
    from gllm.speculative.dspark_drafter import DSparkDrafter

    runner, originals, vhidden = _runner(
        monkeypatch, asynchronous=False, sparse=mode != "dense"
    )
    seqs = []
    for old, position in zip(originals, [1, 4, 8]):
        class Sequence:
            def __len__(self):
                return len(self.token_ids)
            def __getitem__(self, index):
                return self.token_ids[index]
            @property
            def seq_len(self):
                return self.computed_token_num + self.to_compute_token_num
        seq = Sequence()
        seq.__dict__.update(vars(old))
        seq.__dict__.update(
            token_ids=[4] * position + [5], computed_token_num=position,
            raw_prompt_len=position, output_len=2, _cache_epoch=0,
            finish_tokens=[2], ignore_eos=False, top_p=1.0, page_table=[0],
        )
        if mode == "greedy":
            seq.temperature, seq.top_k = 1.0, 1
        seqs.append(seq)
    runner.input_data.seqs = seqs
    runner.input_data.page_tables = DevicePageTables(6, 4, torch.device("cuda"))
    runner._sp_host_f = None
    runner._mtp_sample_params = MtpMixin._mtp_sample_params.__get__(runner)
    runner.config = SimpleNamespace(
        overlap_scheduling=False, disable_cuda_graph=True, piecewise_cuda_graph=False,
    )
    runner.dspark_enabled = True
    runner._mtp_verify_graph = False
    runner._piecewise_runner = None
    runner._dspark_draft_graphs = {}
    runner._dspark_sampled_graphs = {}
    runner._mtp_tie_overflow = torch.zeros((), dtype=torch.int64, device="cuda")
    w1 = torch.nn.Embedding(8, 1, device="cuda")
    w2 = torch.nn.Linear(1, 8, bias=False, device="cuda")
    confidence = torch.nn.Linear(3, 1, device="cuda")
    with torch.no_grad():
        w1.weight[:, 0].copy_(torch.arange(8, device="cuda"))
        w2.weight.zero_()
        confidence.weight.copy_(torch.tensor([[1., 0., 1.]], device="cuda"))
        confidence.bias.fill_(3)
    logits = torch.full((3, 3, 8), -float("inf"), device="cuda")
    logits[:, :, 1] = 0
    model = SimpleNamespace(
        block_size=3, markov_head=SimpleNamespace(markov_w1=w1, markov_w2=w2),
        confidence_head=SimpleNamespace(proj=confidence), _lm_head=[lambda hidden: logits.clone()],
    )

    def noise(anchors, context_lens, *args):
        hidden = torch.zeros(3, 3, 2, device="cuda")
        hidden[:, :, 0].copy_(context_lens[:, None].expand(3, 3))
        return hidden
    model.noise_hidden = noise
    for name in ("_validate_confidence_out", "_confidence_from_proposals",
                 "chain_proposals", "markov_bias", "greedy_proposals", "propose"):
        setattr(model, name, getattr(Qwen38DSpark, name).__get__(model))
    runner._dspark_drafter = DSparkDrafter(model, kv_base_layer=0, taps=None)
    q_seen = []
    original = runner._mtp_q_drawn

    def q_drawn(dist, tokens):
        q_seen.append(
            (dist.dense.clone(),) if dist.dense is not None
            else tuple(value.clone() for value in (dist.vals, dist.idx, dist.drawn))
        )
        return original(dist, tokens)
    runner._mtp_q_drawn = q_drawn
    return runner, seqs, q_seen


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
def test_dspark_confidence_eager_observation_preserves_outputs_q_rng_and_state(monkeypatch, mode):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    plain, _, plain_q = _confidence_runner(monkeypatch, mode)
    observed, seqs, observed_q = _confidence_runner(monkeypatch, mode)
    observer = DSparkConfidenceObserver("synthetic-worker")
    observed._dspark_confidence_observer = observer
    initial_rng = torch.cuda.get_rng_state()
    hidden = torch.zeros(3, 2, device="cuda")
    expected = plain._mtp_decode(hidden, [5, 5, 5])
    plain_rng = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(initial_rng)
    actual = observed._mtp_decode(hidden, [5, 5, 5])
    assert actual == expected == [[2], [1, 2], [1, 1, 1, 2]]
    assert torch.equal(plain_rng, torch.cuda.get_rng_state())
    if mode != "greedy":
        assert torch.equal(plain._mtp_rng.get_state(), observed._mtp_rng.get_state())
    assert len(plain_q) == len(observed_q)
    for plain_parts, observed_parts in zip(plain_q, observed_q):
        assert all(torch.equal(a, b) for a, b in zip(plain_parts, observed_parts))
    assert [s.ssm_block_table for s in seqs] == [
        s.ssm_block_table for s in plain.input_data.seqs
    ]
    rows = observer.drain()
    assert [r.anchor_pos for r in rows] == [1, 4, 8]
    assert [r.accepted_drafts for r in rows] == [0, 1, 3]
    assert [r.confidence_logits for r in rows] == [(9., 5., 5.), (12., 8., 8.), (16., 12., 12.)]
    assert rows[2].remaining_tokens == 1 and rows[2].accepted_drafts == 3
    assert rows[0].conditional_labels == (0, None, None)


@cuda
@pytest.mark.parametrize("unsupported", ["async", "graph", "mixed", "gpu_anchor"])
def test_dspark_confidence_unsupported_decode_fails_before_rng_or_forward(monkeypatch, unsupported):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    runner, _, _ = _confidence_runner(monkeypatch, "sparse")
    runner._dspark_confidence_observer = DSparkConfidenceObserver("synthetic-worker")
    if unsupported == "async":
        runner._mtp_async_publish = True
    if unsupported == "graph":
        runner.config.disable_cuda_graph = False
    initial = torch.cuda.get_rng_state()
    tokens = torch.tensor([5, 5, 5], device="cuda") if unsupported == "gpu_anchor" else [5, 5, 5]
    with pytest.raises(ValueError, match="strict synchronous Eager"):
        runner._mtp_decode(
            torch.zeros(3, 2, device="cuda"), tokens,
            extra_prefill_seqs=[object()] if unsupported == "mixed" else None,
        )
    assert runner._mtp_step == 0
    assert torch.equal(initial, torch.cuda.get_rng_state())


@cuda
@pytest.mark.parametrize("boundary", ["all_greedy", "mixed_greedy", "tiny_unrestricted", "top_p"])
def test_dspark_confidence_observation_preserves_bf16_dispatch_and_parameter_staging(
    monkeypatch, boundary,
):
    from gllm.runtime.input_data import InputData
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    mode = "dense" if boundary == "tiny_unrestricted" else "sparse"
    plain, _, plain_q = _confidence_runner(monkeypatch, mode)
    observed, _, observed_q = _confidence_runner(monkeypatch, mode)
    staged = []
    for runner in (plain, observed):
        runner.memory_manager.dtype = torch.bfloat16
        runner.memory_manager.build_repetition_penalty_mask = lambda seqs: None
        for seq in runner.input_data.seqs:
            seq.temperature, seq.top_k = 1., 2
            seq.repetition_penalty = 1.
            if boundary == "all_greedy":
                seq.temperature, seq.top_k = .6, 1
            elif boundary == "tiny_unrestricted":
                seq.temperature, seq.top_k = 1e-6, -1
            elif boundary == "top_p":
                seq.top_p = .9
        if boundary == "mixed_greedy":
            runner.input_data.seqs[0].temperature = .6
            runner.input_data.seqs[0].top_k = 1
        data = InputData.__new__(InputData)
        data.seqs, data.memory_manager = runner.input_data.seqs, runner.memory_manager
        data.prepare_sample()
        staged.append(data)
        logits = torch.full((12, 8), -float("inf"), dtype=torch.bfloat16, device="cuda")
        values = [0., -2.1875] if boundary == "top_p" else [1.21875, 1.2265625]
        logits[:, :2] = torch.tensor(values, device="cuda")
        runner._mtp_verify_target = lambda logits=logits, **kwargs: MtpVerifyResult(
            logits.clone(), torch.zeros(12, 2, device="cuda"), None, [])

    observer = DSparkConfidenceObserver("synthetic-worker")
    observed._dspark_confidence_observer = observer
    # Inspect the actual Target upload; keep the production accept implementation.
    accept, target_calls = observed._mtp_target_accept, []
    def inspect(logits, temps, ks, ps, *args, **kwargs):
        data = staged[1]
        torch.testing.assert_close(temps, data.temperature[:, None].repeat_interleave(4, 0),
                                   atol=0, rtol=0)
        torch.testing.assert_close(ks, data.top_k.repeat_interleave(4), atol=0, rtol=0)
        torch.testing.assert_close(ps, data.top_p.repeat_interleave(4), atol=0, rtol=0)
        assert temps.dtype == ps.dtype == torch.bfloat16
        target_calls.append(kwargs)
        return accept(logits, temps, ks, ps, *args, **kwargs)
    observed._mtp_target_accept = inspect

    initial_rng = torch.cuda.get_rng_state()
    hidden = torch.zeros(3, 2, device="cuda")
    expected = plain._mtp_decode(hidden, [5, 5, 5])
    plain_rng = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(initial_rng)
    actual = observed._mtp_decode(hidden, [5, 5, 5])
    assert actual == expected
    assert torch.equal(plain_rng, torch.cuda.get_rng_state())
    if plain._mtp_rng is not None:
        assert torch.equal(plain._mtp_rng.get_state(), observed._mtp_rng.get_state())
    assert len(plain_q) == len(observed_q)
    for first, second in zip(plain_q, observed_q):
        assert all(torch.equal(a, b) for a, b in zip(first, second))
    rows = observer.drain()
    assert len(rows) == 3
    assert [r.candidates for r in rows] == [(1, 1, 1)] * 3
    assert all(r.finite for r in rows)
    assert all(len(output) == r.accepted_drafts + 1 for output, r in zip(actual, rows))
    if boundary == "all_greedy":
        assert actual == [[1, 1, 1, 1]] * 3
        assert not target_calls and not observed_q
        assert all(r.sampling_signature[4:7] == (False, False, False) for r in rows)
    elif boundary == "mixed_greedy":
        # Scaling the BF16 pair creates a tie on the greedy row.
        assert actual[0] == [0]
        assert len(target_calls) == 1
        assert all(r.sampling_signature[4:7] == (True, True, True) for r in rows)
    elif boundary == "tiny_unrestricted":
        assert len(target_calls) == 1 and target_calls[0]["capacity"] is None
        assert all(r.sampling_signature[4:7] == (True, False, False) for r in rows)
    else:
        assert actual == [[0]] * 3
        assert len(target_calls) == 1
        assert all(r.sampling_signature[4:7] == (True, True, False) for r in rows)
def _confidence_async_runner(monkeypatch, mode):
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
    from gllm.speculative.gpu_prep import MtpGpuPrep

    runner, seqs, q_seen = _confidence_runner(monkeypatch, mode)
    runner.mtp_enabled = True
    runner._mtp_async_publish = True
    runner.memory_manager.segment = None
    runner.output_hidden_states = torch.zeros((12, 2), device="cuda")
    runner._mtp_gpu_prep = MtpGpuPrep(
        max_bs=3, page_tables=DevicePageTables(6, 1, torch.device("cuda")), bt_width=4, page_size=16,
        uses_mrope=False, device=torch.device("cuda"),
    )
    runner._mtp_gpu_prep_on = True
    runner.uses_mrope = False
    for seq in seqs:
        seq.output_len = 128
        seq.finish_tokens = [7]  # keep synthetic rows live after bonus token 2
    observer = DSparkConfidenceObserver("async-producer")
    monkeypatch.setattr(type(runner), "_dspark_confidence_observer_factory",
                        staticmethod(lambda owner: observer))
    runner._init_dspark_confidence_observation()
    original_verify = runner._mtp_verify_target
    def synthetic_verify(**kwargs):
        # Target logits/hidden are injected by this fixture. Actual routing
        # metadata branches are covered separately below with the real method.
        for row in kwargs.get("confidence_rows", ()):
            row.execution_signature += ("verify_eager", None, 12, 0)
        return original_verify(**kwargs)
    runner._mtp_verify_target = synthetic_verify
    return runner, seqs, q_seen, observer


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
def test_dspark_confidence_async_producer_preserves_completion_q_and_rng(monkeypatch, mode):
    plain, _, plain_q = _confidence_runner(monkeypatch, mode)
    plain._mtp_async_publish = True
    observed, seqs, actual_q, observer = _confidence_async_runner(monkeypatch, mode)
    hidden = torch.zeros((3, 2), device="cuda")
    torch.cuda.synchronize()  # fixture/RNG setup only, never the launch path
    initial_rng = torch.cuda.get_rng_state().clone()
    expected = plain._mtp_decode(hidden, [5, 5, 5])
    expected_valid, expected_rows = expected.collect()
    assert expected_valid == [1, 2, 4]
    expected_rng = torch.cuda.get_rng_state().clone()
    torch.cuda.set_rng_state(initial_rng)
    completion = observed._mtp_decode(hidden, [5, 5, 5])
    assert not observer.records and all(row.state.latest is None for row in completion.confidence_rows)
    positions, scores, proposals = completion.read_confidence()
    assert positions == (1, 4, 8)
    assert scores == ((9., 5., 5.), (12., 8., 8.), (16., 12., 12.))
    assert proposals == ((1, 1, 1),) * 3  # includes the rejected suffix
    assert not observer.records  # transport read is not publication
    rows = observed.finalize_mtp_async(completion, seqs, materialize_state=False)
    assert rows == expected_rows == [[2], [1, 2], [1, 1, 1, 2]]
    assert torch.equal(torch.cuda.get_rng_state(), expected_rng)
    if mode != "greedy":
        assert torch.equal(plain._mtp_rng.get_state(), observed._mtp_rng.get_state())
    assert len(plain_q) == len(actual_q)
    for before, after in zip(plain_q, actual_q):
        assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert all(row.execution_signature == ("draft_eager", mode, None, 3, 3,
                                           "verify_eager", None, 12, 0)
               for row in completion.confidence_rows)
    assert not expected.confidence_rows and plain._mtp_async_state._confidence_device is None
    assert not observer.records
    completion.publish_confidence(committed_seqs=seqs)
    assert [r.accepted_drafts for r in observer.records] == [0, 1, 3]
    assert [r.round_id for r in observer.records] == [1, 1, 1]


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
def test_dspark_confidence_async_producer_chains_before_collect_without_device_reads(monkeypatch, mode):
    runner, seqs, _, observer = _confidence_async_runner(monkeypatch, mode)
    hidden = torch.zeros((3, 2), device="cuda")
    originals = {name: getattr(torch.Tensor, name) for name in ("cpu", "item", "tolist")}
    def reject_read(original):
        def wrapped(tensor, *args, **kwargs):
            if tensor.is_cuda:
                raise AssertionError("observation launch read GPU data on host")
            return original(tensor, *args, **kwargs)
        return wrapped
    with monkeypatch.context() as launch:
        for name, original in originals.items():
            launch.setattr(torch.Tensor, name, reject_read(original))
        launch.setattr(torch.cuda, "synchronize", lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("observation launch drained CUDA")))
        first = runner._mtp_decode(hidden, [5, 5, 5])
        # Scheduler placeholders deliberately disagree with actual device state.
        for seq in seqs:
            seq.token_ids.extend([0] * 4)
        state = runner._mtp_async_state
        second = runner._mtp_decode(state.relay_hidden[:3], state.relay_tokens[:3])
    assert first.slot != second.slot and state._busy == [True, True]
    assert [row.round_id for row in second.confidence_rows] == [2, 2, 2]
    assert all(row.history is None for row in second.confidence_rows)
    assert first.read_confidence()[0] == (1, 4, 8)
    assert second.read_confidence()[0] == (2, 6, 12)
    assert second.read_confidence()[0] != tuple(len(seq.token_ids) - 1 for seq in seqs)
    assert not observer.records
    runner.finalize_mtp_async(first, seqs, materialize_state=False)
    first.publish_confidence(committed_seqs=seqs)
    runner.finalize_mtp_async(second, seqs, materialize_state=False)
    second.publish_confidence(committed_seqs=seqs)
    records = list(observer.records)
    assert len(records) == 6
    assert all(r.history_round_id_at_launch is None for r in records[3:])
    assert all(r.history_age_rounds is None for r in records[3:])
    assert state._busy == [False, False]


@cuda
@pytest.mark.parametrize("failure", ["proposal", "verify", "publication", "missing_path"])
def test_dspark_confidence_async_producer_failure_never_publishes(monkeypatch, failure):
    runner, seqs, _, observer = _confidence_async_runner(monkeypatch, "greedy")
    before = [(list(s.token_ids), s.computed_token_num, s.to_compute_token_num,
               list(s.to_compute_tokens)) for s in seqs]
    def fail(*args, **kwargs):
        raise RuntimeError("injected producer failure")
    if failure == "proposal":
        runner._dspark_propose = fail
    elif failure == "verify":
        runner._mtp_verify_target = fail
    elif failure == "publication":
        runner._mtp_async_state.publish = fail
    else:
        runner._mtp_verify_target = lambda **kwargs: MtpVerifyResult(None, None, None, [])
    with pytest.raises(RuntimeError, match="producer failure|actual execution path"):
        runner._mtp_decode(torch.zeros((3, 2), device="cuda"), [5, 5, 5])
    assert not observer.records and all(state.latest is None for state in observer._states.values())
    assert observer.stale_records == 3
    assert before == [(list(s.token_ids), s.computed_token_num, s.to_compute_token_num,
                       list(s.to_compute_tokens)) for s in seqs]


@pytest.mark.parametrize("path", ["graph", "eager", "piecewise", "piecewise_fallback"])
def test_dspark_confidence_async_producer_records_executed_verify_path(path):
    """Real routing method with CPU tensors and injected forward/replay only."""
    runner = MtpMixin()
    seqs = [SimpleNamespace(computed_prompt=True, mm_contents=None,
                            computed_token_num=0, to_compute_token_num=1)
            for _ in range(3)]
    runner.speculative_num_draft_tokens = 3
    runner._mtp_verify_graph = path == "graph"
    runner._verify_size_to_graph = {4: object()} if path == "graph" else {}
    hidden = torch.zeros((12, 2))
    logits = torch.zeros((12, 8))
    runner._verify_forward_graph = lambda *args: (logits, None, hidden)
    runner.memory_manager = SimpleNamespace(pre_allocate_page=lambda *args, **kwargs: None)
    runner.prepare_input = lambda seqs: None
    runner.input_data = SimpleNamespace(seqs=seqs, tokens_cpu=torch.zeros(12, dtype=torch.int64),
                                        embedding_size=12)
    runner.input_hidden_states = hidden
    runner.output_hidden_states = hidden
    runner._prepare_attention_metadata = lambda *args: None
    runner._fixup_vl_decode_embeddings = lambda *args: None
    runner.forward = lambda: None
    runner._mtp_sync_kv = lambda *args, **kwargs: None
    runner.model = SimpleNamespace(logits_from_hidden=lambda hidden: logits)
    runner._piecewise_runner = (SimpleNamespace(
        can_run=lambda n: True, bucket_for=lambda n: 16,
        run=lambda *args: hidden if path == "piecewise" else None,
    ) if path.startswith("piecewise") else None)
    rows = [SimpleNamespace(execution_signature=("draft_eager", "greedy", None, 3, 3)) for _ in seqs]
    result = runner._mtp_verify_target(
        seqs, [1, 4, 8], [5, 5, 5], [5, 5, 5],
        [[1, 1, 1]] * 3, 3, 3, [], True, confidence_rows=rows,
    )
    expected = {"graph": ("verify_graph", 4, 12, 0),
                "eager": ("verify_eager", None, 12, 0),
                "piecewise": ("verify_piecewise", 16, 12, 0),
                "piecewise_fallback": ("verify_eager", None, 12, 0)}[path]
    assert all(row.execution_signature[5:] == expected for row in rows)
    assert result.hidden.shape == (12, 2) and result.logits.shape == (12, 8)


@cuda
def test_dspark_confidence_async_producer_reorder_keeps_older_completion_independent(monkeypatch):
    runner, seqs, _, observer = _confidence_async_runner(monkeypatch, "greedy")
    first = runner._mtp_decode(torch.zeros((3, 2), device="cuda"), [5, 5, 5])
    state = runner._mtp_async_state
    reordered = [seqs[2], seqs[0], seqs[1]]
    state.remap([seq.seq_id for seq in reordered])
    runner.input_data.seqs = reordered
    for seq in seqs:
        seq.token_ids.extend([0] * 4)
    second = runner._mtp_decode(state.relay_hidden[:3], state.relay_tokens[:3])
    assert first.seq_ids == (0, 1, 2) and second.seq_ids == (2, 0, 1)
    assert first.read_confidence()[0] == (1, 4, 8)
    assert second.read_confidence()[0] == (12, 2, 6)
    assert [row.request_identity[1] for row in first.confidence_rows] == [0, 1, 2]
    assert [row.request_identity[1] for row in second.confidence_rows] == [2, 0, 1]
    runner.finalize_mtp_async(first, seqs, materialize_state=False)
    first.publish_confidence(committed_seqs=seqs)
    runner.finalize_mtp_async(second, reordered, materialize_state=False)
    second.publish_confidence(committed_seqs=reordered)
    records = list(observer.records)
    assert [r.request_identity[1] for r in records] == [0, 1, 2, 2, 0, 1]
    assert [r.anchor_pos for r in records] == [1, 4, 8, 12, 2, 6]
    assert state._busy == [False, False]

def test_dspark_confidence_async_producer_host_payload_contract():
    """Use real read/collect methods over CPU buffers; no CUDA execution."""
    from gllm.speculative.async_state import MtpAsyncBatchState

    # Constructor allocation/copy is covered on CUDA. This fixture isolates
    # the public host payload so consumer assertions run in the CPU review.
    owner = MtpAsyncBatchState.__new__(MtpAsyncBatchState)
    owner._host = [torch.tensor([
        [1, 5, 2, -1, -1, -1],
        [2, 5, 1, 2, -1, -1],
        [4, 5, 1, 1, 1, 2],
    ])]
    owner._confidence_host = [(
        torch.tensor([[9., 5., 5.], [12., 8., 8.], [16., 12., 12.]]),
        torch.tensor([[1, 1, 1, 1], [4, 1, 1, 1], [8, 1, 1, 1]]),
    )]
    owner._busy, owner._slot_generations = [True, False], [1, 0]
    completion = MtpAsyncCompletion(
        owner, 0, (0, 1, 2), 3, SimpleNamespace(synchronize=lambda: None),
        generation=1, confidence_rows=(object(),) * 3,
    )
    positions, scores, proposals = completion.read_confidence()
    assert positions == (1, 4, 8)
    assert scores == ((9., 5., 5.), (12., 8., 8.), (16., 12., 12.))
    assert proposals == ((1, 1, 1),) * 3
    valid, emitted = completion.collect()
    assert valid == [1, 2, 4]
    assert emitted == [[2], [1, 2], [1, 1, 1, 2]]
    assert owner._busy == [False, False]
    # Detached immutable observations remain readable after slot retirement.
    owner._confidence_host[0][1].fill_(999)
    assert completion.read_confidence()[0] == (1, 4, 8)


def _capture_confidence_graphs_for_test(runner, pool, stream):
    """Prevent cyclic fixture Graph destructors from running during capture.

    Runner callbacks/bound methods retain previous fixtures in cycles. Collect
    them before capture; automatic GC must not reset an older CUDA graph while
    a new graph is recording. Restore the caller's original GC state on error.
    """
    import gc
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        runner._capture_dspark_draft_graphs(pool, stream)
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_dspark_confidence_sync_producer_capture_gc_scope_restores_state(monkeypatch, enabled, fails):
    import gc
    trace = []
    with monkeypatch.context() as patch:
        patch.setattr(gc, "isenabled", lambda: enabled)
        patch.setattr(gc, "collect", lambda: trace.append("collect"))
        patch.setattr(gc, "disable", lambda: trace.append("disable"))
        patch.setattr(gc, "enable", lambda: trace.append("enable"))
        def capture(pool, stream):
            trace.append("capture")
            assert pool == "pool" and stream == "stream"
            if fails:
                raise RuntimeError("capture failed")
        runner = SimpleNamespace(_capture_dspark_draft_graphs=capture)
        if fails:
            with pytest.raises(RuntimeError, match="capture failed"):
                _capture_confidence_graphs_for_test(runner, "pool", "stream")
        else:
            _capture_confidence_graphs_for_test(runner, "pool", "stream")
    assert trace == ["collect", "disable", "capture"] + (["enable"] if enabled else [])


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
@pytest.mark.parametrize("draft_graph", [False, True])
def test_dspark_confidence_sync_producer_binds_real_completion_without_publishing(monkeypatch, mode, draft_graph):
    runner, seqs, _, observer = _confidence_async_runner(monkeypatch, mode)
    runner._mtp_async_publish = False
    if draft_graph:
        # Actual synthetic drafter/prep/capture, with the fixture's injected
        # Target verify. This is not full-engine/real Target Graph validation.
        runner.memory_manager.dummy_page = 0
        # Logical capture capacity includes the tie margin. The actual
        # captured q window is independently clamped to the tiny vocabulary.
        runner._sparse_kpad_capture = MtpMixin._sparse_kpad_capture
        runner._verify_size_to_graph = {3: None}
        for seq in seqs:
            seq.ssm_num_accepted = 1
        _capture_confidence_graphs_for_test(
            runner, torch.cuda.graph_pool_handle(), torch.cuda.Stream(),
        )
        runner.config.disable_cuda_graph = False
    tokens = runner._dspark_decode_observed_sync(
        torch.zeros((3, 2), device="cuda"), [5, 5, 5], seqs,
    )
    completion, bound_seqs, bound_tokens = runner._dspark_confidence_sync_pending
    assert bound_tokens is tokens and all(a is b for a, b in zip(bound_seqs, seqs))
    assert tokens == [[2], [1, 2], [1, 1, 1, 2]]
    assert not runner._mtp_async_publish and not observer.records
    assert completion._confidence_finalize_finished and not completion._confidence_settled
    assert runner._mtp_async_state.seq_ids == () and not any(runner._mtp_async_state._busy)
    assert [runner._mtp_relay[s.seq_id][0] for s in seqs] == [2, 6, 12]
    with pytest.raises(RuntimeError, match="output ownership"):
        runner._dspark_decode_observed_sync(torch.zeros((3, 2), device="cuda"), [5, 5, 5], seqs)
    assert not observer.records
    completion.publish_confidence(committed_seqs=seqs)
    assert [r.anchor_pos for r in observer.records] == [1, 4, 8]


def _dspark_verify_prefix_runner(monkeypatch, mode, device="cpu"):
    """Real decode/verify orchestration with a tiny CPU target body and draft."""
    runner, seqs, full_hidden = _runner(
        monkeypatch, asynchronous=False, sparse=mode == "sparse", device=device
    )
    runner.config = SimpleNamespace(overlap_scheduling=False, disable_cuda_graph=True,
                                    piecewise_cuda_graph=False)
    runner._mtp_verify_graph = False
    runner._piecewise_runner = None
    runner._dspark_draft_graphs = {}
    runner._dspark_sampled_graphs = {}
    runner._dspark_drafter = object()
    runner._mtp_sparse_eligible = lambda seqs: mode == "sparse"
    for seq in seqs:
        seq.top_k = 1 if mode == "greedy" else 2
    trace = dict(draft_calls=0, allocations=[], verify_inputs=[], kv_sync=[], q=[])
    original_draft = runner._draft_chain_graph

    def propose(*args, **kwargs):
        trace["draft_calls"] += 1
        _, dist = original_draft()
        # Position-dependent q and nontrivial token IDs catch wrong-position
        # slices and accidental renormalization, even with deterministic p.
        masses = torch.tensor([.25, .5, .75], device=device).expand(3, 3)
        if dist.dense is not None:
            dist.dense.zero_()
            dist.dense[:, :, 1] = masses
            dist.dense[:, :, 3] = 1. - masses
        else:
            dist.vals[:, :, 0] = masses
            dist.vals[:, :, 1] = 1. - masses
            dist.idx[:, :, 0] = 1
            dist.idx[:, :, 1] = 3
            dist.drawn.copy_(masses)
        trace["full_drafts"] = runner._drafts_gpu.clone()
        trace["full_q"] = dist
        trace["q_snapshot"] = {
            name: value.clone() for name in ("dense", "vals", "idx", "drawn")
            if (value := getattr(dist, name)) is not None
        }
        return (runner._drafts_gpu, dist) if kwargs["sampled"] else runner._drafts_gpu
    runner._dspark_propose = propose
    runner.memory_manager.pre_allocate_page_for_lengths = (
        lambda seqs, lengths: trace["allocations"].append(list(lengths))
    )
    runner.memory_manager.pre_allocate_page = lambda *args, **kwargs: None
    full_predictions = torch.tensor([[2, 2, 2, 2], [1, 2, 2, 2], [1, 1, 1, 2]], device=device)
    full_logits = torch.full((12, 8), -float("inf"), device=device)
    full_logits.scatter_(1, full_predictions.reshape(-1, 1), 0.)

    def prepare_input(rows):
        trace["verify_inputs"].append([list(s.to_compute_tokens) for s in rows])
        runner.input_data = SimpleNamespace(
            seqs=list(rows), tokens_cpu=torch.tensor(
                [token for s in rows for token in s.to_compute_tokens]),
        )
    runner.prepare_input = prepare_input

    def forward():
        # Keep each token's request/column identity visible in its hidden row.
        selected = torch.tensor([
            s.seq_id * 4 + j for s in runner.input_data.seqs
            for j in range(s.to_compute_token_num)
        ], device=device)
        runner.output_hidden_states = full_hidden.index_select(0, selected)
    runner.forward = forward
    runner.model.logits_from_hidden = lambda hidden: full_logits.index_select(
        0, (hidden[:, 0] / 2).long()
    )
    runner._mtp_sync_kv = lambda data, hidden, **kw: trace["kv_sync"].append(
        (hidden.clone(), kw["num_verify_rows"])
    )
    runner._mtp_verify_target = MtpMixin._mtp_verify_target.__get__(runner)
    runner._record_mtp_metrics = lambda n, k, a: trace.update(metrics=(n, k, list(a)))
    original_q = runner._mtp_q_drawn

    def q_drawn(dist, tokens):
        trace["q"].append(dist)
        return original_q(dist, tokens)
    runner._mtp_q_drawn = q_drawn
    return runner, seqs, trace, full_hidden


@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
@pytest.mark.parametrize("length", [1, 2, 3])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_dspark_verify_prefix_eager_uses_actual_width_and_acceptance(monkeypatch, mode, length, device):
    runner, seqs, trace, full_hidden = _dspark_verify_prefix_runner(monkeypatch, mode, device=device)
    original = [(s.token_ids, s.computed_token_num, s.to_compute_token_num, s.to_compute_tokens)
                for s in seqs]
    result = runner._mtp_decode(torch.zeros(3, 2, device=device), [5, 5, 5], verify_length=length)
    expected = [[2], [1, 2], [1] * (length + 1) if length < 3 else [1, 1, 1, 2]]
    assert result == expected
    assert trace["draft_calls"] == 1 and trace["allocations"] == [[5, 5, 5]]
    assert trace["full_drafts"].shape == (3, 3)
    assert trace["verify_inputs"] == [[[5] + [1] * length] * 3]
    assert trace["kv_sync"][0][0].shape == (3 * (length + 1), 2)
    assert trace["kv_sync"][0][1] == 3
    assert trace["metrics"] == (3, length, [0, 1, length])
    assert runner.speculative_num_draft_tokens == 3
    # Column A, not L or K, is promoted; bonus hidden is the same Target row.
    for i, (seq, accepted) in enumerate(zip(seqs, (0, 1, length))):
        assert seq.recurrent_state_slot == 10 * i + accepted
        assert seq.ssm_block_table[0] == 10 * i + accepted
        assert seq.ssm_num_accepted == 1
        assert runner._mtp_relay[seq.seq_id][0] == 2 + accepted
        assert torch.equal(runner._mtp_relay[seq.seq_id][1], full_hidden[i * 4 + accepted])
        assert seq.token_ids is original[i][0] and seq.to_compute_tokens is original[i][3]
        assert (seq.computed_token_num, seq.to_compute_token_num, seq._mtp_verify) == (1, 1, False)
    candidates, accepted = runner.penalty_commits[0]
    assert candidates.tolist() == [[5] + [1] * length] * 3
    assert accepted.tolist() == [0, 1, length]
    if mode != "greedy":
        assert len(trace["q"]) == 1
        for name, before in trace["q_snapshot"].items():
            full = getattr(trace["full_q"], name)
            prefix = getattr(trace["q"][0], name)
            assert torch.equal(full, before)
            assert torch.equal(prefix, before[:, :length])
            assert prefix.shape[1] == length
    else:
        assert trace["q"] == []


@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
def test_dspark_verify_prefix_full_width_keeps_legacy_results_and_rng(monkeypatch, mode):
    legacy, _, old_trace, _ = _dspark_verify_prefix_runner(monkeypatch, mode)
    prefix, _, new_trace, _ = _dspark_verify_prefix_runner(monkeypatch, mode)
    before = torch.get_rng_state()
    expected = legacy._mtp_decode(torch.zeros(3, 2), [5, 5, 5])
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    actual = prefix._mtp_decode(torch.zeros(3, 2), [5, 5, 5], verify_length=3)
    assert actual == expected and torch.equal(torch.get_rng_state(), after)
    if mode != "greedy":
        assert torch.equal(legacy._mtp_rng.get_state(), prefix._mtp_rng.get_state())
    assert old_trace["metrics"] == new_trace["metrics"]


@pytest.mark.parametrize("length", [False, 0, -1, 4, 1.5])
def test_dspark_verify_prefix_invalid_length_rejects_before_side_effects(monkeypatch, length):
    runner, _, trace, _ = _dspark_verify_prefix_runner(monkeypatch, "sparse")
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="prefix"):
        runner._mtp_decode(torch.zeros(3, 2), [5, 5, 5], verify_length=length)
    assert trace["draft_calls"] == 0 and not trace["allocations"]
    assert runner._mtp_step == 0 and torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("unsupported", [
    "mtp", "async", "gpu_anchor", "mixed", "overlap", "graph_config", "piecewise_config",
    "verify_graph", "piecewise", "draft_graph", "sampled_graph", "observer", "structured",
])
def test_dspark_verify_prefix_unsupported_layout_rejects_before_side_effects(monkeypatch, unsupported):
    runner, seqs, trace, _ = _dspark_verify_prefix_runner(monkeypatch, "sparse")
    x1, kwargs = [5, 5, 5], {}
    if unsupported == "mtp":
        runner._dspark_drafter = None
    elif unsupported == "async":
        runner._mtp_async_publish = True
    elif unsupported == "gpu_anchor":
        x1 = torch.tensor(x1)
    elif unsupported == "mixed":
        kwargs["extra_prefill_seqs"] = [object()]
    elif unsupported == "overlap":
        runner.config.overlap_scheduling = True
    elif unsupported == "graph_config":
        runner.config.disable_cuda_graph = False
    elif unsupported == "piecewise_config":
        runner.config.piecewise_cuda_graph = True
    elif unsupported == "verify_graph":
        runner._mtp_verify_graph = True
    elif unsupported == "piecewise":
        runner._piecewise_runner = object()
    elif unsupported == "draft_graph":
        runner._dspark_draft_graphs = {4: object()}
    elif unsupported == "sampled_graph":
        runner._dspark_sampled_graphs = {4: object()}
    elif unsupported == "observer":
        runner._dspark_confidence_observer = object()
    else:
        seqs[0].structured_output = object()
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="Eager"):
        runner._mtp_decode(torch.zeros(3, 2), x1, verify_length=1, **kwargs)
    assert trace["draft_calls"] == 0 and not trace["allocations"]
    assert runner._mtp_step == 0 and torch.equal(rng, torch.get_rng_state())


def test_dspark_verify_prefix_target_failure_restores_sequence_view(monkeypatch):
    runner, seqs, trace, _ = _dspark_verify_prefix_runner(monkeypatch, "sparse")
    original = [(s.token_ids, s.to_compute_tokens) for s in seqs]
    def fail():
        raise RuntimeError("injected target failure")
    runner.forward = fail
    with pytest.raises(RuntimeError, match="injected"):
        runner._mtp_decode(torch.zeros(3, 2), [5, 5, 5], verify_length=1)
    for seq, (tokens, compute) in zip(seqs, original):
        assert seq.token_ids is tokens and seq.to_compute_tokens is compute
        assert (seq.computed_token_num, seq.to_compute_token_num, seq._mtp_verify) == (1, 1, False)


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
@pytest.mark.parametrize("length", [1, 2, 3])
def test_dspark_confidence_sync_prefix_real_ring_waits_for_worker_commit(monkeypatch, mode, length):
    """Actual drafter/ring/finalize/Worker with injected Target/Scheduler/IPC."""
    from collections import deque
    from gllm.workers.worker import Worker

    plain, _, plain_q = _confidence_runner(monkeypatch, mode)
    runner, seqs, actual_q, observer = _confidence_async_runner(monkeypatch, mode)
    runner._mtp_async_publish = False
    metrics = []
    runner._record_mtp_metrics = lambda n, k, a: metrics.append((n, k, a))
    def narrow(owner):
        original = owner._mtp_verify_target
        def verify(**kwargs):
            result = original(**kwargs)
            for row in kwargs.get("confidence_rows", ()):
                row.execution_signature = row.execution_signature[:5] + (
                    "verify_eager", None, 3 * (length + 1), 0,
                )
            index = (torch.arange(3, device="cuda")[:, None] * 4 +
                     torch.arange(length + 1, device="cuda")).flatten()
            return MtpVerifyResult(result.logits[index], result.hidden[index], None, [])
        owner._mtp_verify_target = verify
    narrow(plain)
    narrow(runner)
    hidden = torch.zeros((3, 2), device="cuda")
    initial = torch.cuda.get_rng_state()
    expected = plain._mtp_decode(hidden, [5, 5, 5], verify_length=length)
    expected_rng = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(initial)
    tokens = runner._dspark_decode_observed_sync(hidden, [5, 5, 5], seqs, verify_length=length)
    assert tokens == expected and torch.equal(torch.cuda.get_rng_state(), expected_rng)
    if mode != "greedy":
        assert torch.equal(plain._mtp_rng.get_state(), runner._mtp_rng.get_state())
    assert len(plain_q) == len(actual_q)
    assert all(torch.equal(a, b) for pp, aa in zip(plain_q, actual_q) for a, b in zip(pp, aa))
    completion, owners, bound = runner._dspark_confidence_sync_pending
    assert bound is tokens and all(a is b for a, b in zip(owners, seqs))
    assert completion._confidence_finalize_finished and not completion._confidence_settled
    assert not observer.records and all(r.state.latest is None for r in completion.confidence_rows)
    assert all(r.verify_length == length for r in completion.confidence_rows)
    assert completion.verify_length == length
    assert runner._mtp_async_state.k == 3 and not any(runner._mtp_async_state._busy)
    assert not hasattr(runner, "_dspark_confidence_sync_prefix")
    positions, scores, proposals = completion.read_confidence()
    assert positions == (1, 4, 8) and proposals == ((1, 1, 1),) * 3
    assert all(len(s) == 3 for s in scores)
    assert metrics == [(3, length, [0, 1, length])]
    for seq in seqs:
        seq.is_finish = False
    scheduler = SimpleNamespace(batch_running=deque([seqs]),
        next_tokens_queue=deque([(tokens, None, None)]), abort_ids=set())
    package = SimpleNamespace(act_schedule_ids=[s.seq_id for s in seqs])
    trace = []
    def commit():
        assert not observer.records
        trace.append("scheduler")
        scheduler.batch_running.popleft()
        scheduler.next_tokens_queue.popleft()
        return package
    scheduler.process_output = commit
    worker = Worker.__new__(Worker)
    worker.model_runner, worker.scheduler = runner, scheduler
    worker._polls_frontend = lambda: True
    def send(package):
        assert not observer.records
        trace.append("ipc")
    worker.comm = SimpleNamespace(send_output=send)
    worker.process_output()
    assert trace == ["scheduler", "ipc"] and completion._confidence_settled
    assert runner._dspark_confidence_sync_pending is None
    assert len(observer.records) == 3
    for record, accepted in zip(observer.records, [0, 1, length]):
        assert record.verify_length == length and len(record.confidence_logits) == 3
        assert record.prefix_labels == tuple(int(j < accepted) if j < length else None for j in range(3))
    scheduler.process_output = lambda: None
    worker.process_output()
    assert len(observer.records) == 3


def _dspark_zero_requests(seqs):
    # Observer owns weak identities, as it does for GenerationSequence.
    # SimpleNamespace is sufficient for the unobserved fixture, not this one.
    class Request:
        pass
    owners = []
    for original in seqs:
        owner = Request()
        owner.__dict__.update(vars(original))
        owners.append(owner)
    return owners


@pytest.mark.parametrize("source", ["fixture", "generation"])
def test_dspark_zero_request_fixture_supports_observer_weak_ownership(source):
    import weakref
    from gllm.runtime.sequence import GenerationSequence
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    if source == "fixture":
        seqs = _dspark_zero_requests([SimpleNamespace(seq_id=1)])
    else:
        seqs = [GenerationSequence(1, [4, 5], [2], output_len=32)]
    assert weakref.ref(seqs[0])() is seqs[0]
    observer = DSparkConfidenceObserver("zero-request-contract")
    observer.advance_plain_decode(seqs)
    state = observer._states[id(seqs[0])]
    assert state.owner() is seqs[0]
    assert state.decision_step == 1 and state.round_id == 0 and state.latest is None
    assert observer.drain() == []


@cuda
@pytest.mark.parametrize("observed", [False, True])
def test_dspark_zero_uses_actual_ordinary_step_and_keeps_relay_without_draft(monkeypatch, observed):
    """Real ModelRunner ordinary control flow; model/sampler/KV writes injected."""
    from gllm.runtime import model_runner as model_module
    from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

    for name, value in (("is_dp_attn", False), ("is_last_pp_rank", True),
                        ("is_output_rank", True), ("get_tp_size", 1)):
        monkeypatch.setattr(model_module, name, lambda value=value: value)
    monkeypatch.setattr(mtp_module, "is_last_pp_rank", lambda: True)
    def make():
        runner, seqs, trace, _ = _dspark_verify_prefix_runner(monkeypatch, "greedy", device="cuda")
        seqs = _dspark_zero_requests(seqs)
        runner.input_data.seqs = seqs
        runner.mtp_enabled = runner.dspark_enabled = True
        runner._mtp_spec_decision = (3, True)
        runner.capture_sizes = []
        runner.size_to_graph = {}
        runner.check_decode_batch = lambda: True
        runner._run_generic_piecewise_forward = lambda n: False
        runner._compute_prompt_logprobs = lambda *args: None
        runner.step_once = model_module.ModelRunner.step_once.__get__(runner)
        runner.model.compute_logits = lambda data, hidden: runner.model.logits_from_hidden(hidden)
        for seq in seqs:
            seq.computed_prompt = True
            seq.prompt_len = 1
            seq.logprobs_enabled = False
        events = []
        prepare = runner.prepare_input
        def full_prepare(rows):
            events.append("prepare")
            prepare(rows)
            data = runner.input_data
            data.num_decodes, data.num_prefills = 3, 0
            data.query_start_loc_cpu = torch.arange(4, dtype=torch.int32)
            data.prepare_sample = lambda: events.append("sample_params")
        runner.prepare_input = full_prepare
        def sample(logits, data):
            events.append("sample")
            return logits.argmax(-1).cpu().tolist()
        runner.sampler.forward = sample
        runner._mtp_sync_kv = lambda data, hidden, **kwargs: events.append(
            ("kv_sync", hidden.shape[0], tuple(kwargs["tail_next_tokens"])))
        runner.input_data.tokens_cpu = torch.empty(0, dtype=torch.int64)  # deferred prep is incomplete
        return runner, seqs, trace, events
    ordinary, baseline_seqs, baseline_trace, expected_events = make()
    ordinary._mtp_spec_decision = (3, False)
    ordinary.prepare_input(baseline_seqs)
    expected = ordinary.step_once()
    runner, seqs, trace, events = make()
    observer = DSparkConfidenceObserver("zero-engine") if observed else None
    runner._dspark_confidence_observer = observer
    runner._dspark_confidence_startup_observer = observer
    runner._dspark_confidence_startup_frozen = True
    previous = runner._mtp_spec_decision
    actual = runner._dspark_step_eager(seqs, verify_length=0)
    assert actual == expected == [2, 1, 1]
    assert events == expected_events == ["prepare", "sample_params", "sample", ("kv_sync", 3, (2, 1, 1))]
    assert runner._mtp_spec_decision is previous
    assert trace["draft_calls"] == baseline_trace["draft_calls"] == 0
    assert trace["allocations"] == []  # no K-window speculative reservation
    assert all(len(row) == 1 for row in trace["verify_inputs"][0])
    for seq, other in zip(seqs, baseline_seqs):
        position, hidden = runner._mtp_relay[seq.seq_id]
        base_position, base_hidden = ordinary._mtp_relay[other.seq_id]
        assert position == base_position == 2
        assert torch.equal(hidden, base_hidden)
    if observed:
        assert observer.drain() == []
        assert all(observer._states[id(s)].decision_step == 1 for s in seqs)
        assert all(observer._states[id(s)].round_id == 0 for s in seqs)
        assert all(observer._states[id(s)].latest is None for s in seqs)


@cuda
@pytest.mark.parametrize("worker_route", [False, True])
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
def test_dspark_verify_runtime_cuda_cold_start_then_committed_history_selects_prefix(monkeypatch, mode, worker_route):
    """History->selector->real ring/Worker; Target/Scheduler metadata are injected."""
    from collections import deque
    from gllm.speculative.dspark_verify import DSparkVerifyPolicy, DSparkVerifyCost
    from gllm.workers.worker import Worker

    runner, seqs, q_seen, observer = _confidence_async_runner(monkeypatch, mode)
    runner._mtp_async_publish = False
    runner._mtp_spec_decision = (3, True)
    runner.mtp_context_compatible = lambda seqs: True  # fixture owners have no __len__
    for seq in seqs:
        seq.computed_prompt = True
        seq.is_finish = False
        runner._mtp_relay[seq.seq_id] = (len(seq.token_ids) - 1, torch.zeros(2, device="cuda"))
    def prepare(rows):
        runner.input_data.seqs = list(rows)
        runner.input_data.num_decodes = len(rows)
        runner.input_data.num_prefills = 0
    runner.prepare_input_mtp = prepare
    original_verify = runner._mtp_verify_target
    def verify(**kwargs):
        result = original_verify(**kwargs)
        length = kwargs["kk"]
        for row in kwargs.get("confidence_rows", ()):
            row.execution_signature = row.execution_signature[:5] + (
                "verify_eager", None, 3 * (length + 1), 0,
            )
        index = (torch.arange(3, device="cuda")[:, None] * 4 +
                 torch.arange(length + 1, device="cuda")).flatten()
        return MtpVerifyResult(result.logits[index], result.hidden[index], None, [])
    runner._mtp_verify_target = verify
    calls = []
    def predict(record, age):
        calls.append((record.round_id, age))
        return (.9, .9, .9)  # synthetic registered map for this contract test
    key = ("synthetic-profile", "eager", 3, "synthetic-context", 3)
    policy = DSparkVerifyPolicy(predict, "synthetic-predictor",
        {(key, length): DSparkVerifyCost(cost, 0.) for length, cost in ((0, 1.), (1, 1.2), (3, 3.))},
        key[0], 2, (1, 2), 1, 0, 0.)
    def commit(tokens):
        completion = runner._dspark_confidence_sync_pending[0]
        scheduler = SimpleNamespace(batch_running=deque([seqs]),
            next_tokens_queue=deque([(tokens, None, None)]), abort_ids=set())
        def publish():
            for seq, emitted in zip(seqs, tokens):
                seq.token_ids.extend(emitted)
                seq.computed_token_num += len(emitted)
                seq.to_compute_token_num = 1
                seq.to_compute_tokens = [seq.token_ids[-1]]
            scheduler.batch_running.popleft()
            scheduler.next_tokens_queue.popleft()
            return SimpleNamespace(act_schedule_ids=[s.seq_id for s in seqs])
        scheduler.process_output = publish
        worker = Worker.__new__(Worker)
        worker.model_runner, worker.scheduler = runner, scheduler
        worker._polls_frontend = lambda: True
        worker.comm = SimpleNamespace(send_output=lambda package: None)
        worker.process_output()
        assert completion._confidence_settled and runner._dspark_confidence_sync_pending is None
        return completion
    if worker_route:
        import gllm.workers.worker as worker_module
        from gllm.speculative.dspark_verify import DSparkVerifyEagerConfig

        config = DSparkVerifyEagerConfig(policy, lambda rows: key[3])
        monkeypatch.setattr(type(runner), "_dspark_verify_config_factory",
                            staticmethod(lambda owner: config))
        runner._init_dspark_verify_eager()
        runner.mtp_begin_iter = lambda *args, **kwargs: None
        runner.mtp_prep_eligible = lambda rows: True
        runner.last_logprobs = None
        for name, value in (
            ("is_dp_attn", False), ("is_last_pp_rank", True), ("is_output_rank", True),
            ("get_pp_size", 1), ("get_tp_size", 1),
        ):
            monkeypatch.setattr(worker_module, name, lambda value=value: value)

    def launch(current_length, held_steps):
        if not worker_route:
            return runner._dspark_step_dynamic_eager(
                seqs, policy=policy, cost_key=key,
                current_length=current_length, held_steps=held_steps)
        queued = []
        worker = Worker.__new__(Worker)
        worker.model_runner = runner
        worker.scheduler = SimpleNamespace(
            schedule_once=lambda: seqs,
            add_next_tokens=lambda tokens, logprobs: queued.append(tokens))
        worker._build_schedule_payload = lambda rows: None
        worker.schedule_forward()
        assert len(queued) == 1
        return queued[0], runner._dspark_verify_last_decision

    first, cold = launch(3, 0)
    assert (cold.verify_length, cold.reason) == (3, "missing_history")
    assert calls == [] and not observer.records
    commit(first)
    assert len(observer.records) == 3
    assert all(r.decision_step == 1 and r.verify_length == 3 for r in observer.records)
    second, selected = launch(3, 1)
    assert selected.verify_length == 1 and calls == [(1, 1)] * 3
    assert second == [[2], [1, 2], [1, 1]]
    assert len(observer.records) == 3  # the new result has not committed yet
    assert all(observer._states[id(s)].latest.round_id == 1 for s in seqs)
    completion = commit(second)
    assert runner._mtp_async_state.k == 3 and not any(runner._mtp_async_state._busy)
    assert completion.read_confidence()[2] == ((1, 1, 1),) * 3
    assert len(observer.records) == 6
    for record in list(observer.records)[-3:]:
        assert record.verify_length == 1 and record.decision_step == 2
        assert record.history_source_step == 1 and record.history_age_steps == 1
        assert record.prefix_labels[1:] == (None, None)
    if mode != "greedy":
        assert q_seen[-1][0].shape[1] == 1


def _graph_accept_runner(monkeypatch, mode, device):
    """Production acceptance/SSM-slot promotion with synthetic scalar state.

    CUDA mode captures the real Target Graph orchestration. The synthetic
    forward accumulates token sums in checkpoint slots, not the GDN recurrence.
    This checks ownership/column commit and continuation without claiming a
    real model or GDN-kernel numerical result.
    """
    runner, seqs, trace, full_hidden = _dspark_verify_prefix_runner(
        monkeypatch, mode, device=device)
    runner.dspark_enabled = runner.mtp_enabled = True
    runner.config.disable_cuda_graph = False
    runner._mtp_verify_graph = True
    runner._verify_size_to_graph = {}
    runner.capture_sizes, runner.max_num_batched_tokens = [3], 12
    for seq in seqs:
        seq.computed_prompt = True
    data = SimpleNamespace(seqs=seqs, num_decodes=3, num_prefills=0)
    runner.input_data = data
    indices = torch.empty(12, dtype=torch.int64, device=device)
    slots = torch.empty_like(indices)
    inputs = torch.empty_like(indices)
    states = torch.arange(32, dtype=torch.float32, device=device) + 1000
    runner.output_hidden_states = torch.empty((12, 2), device=device)
    def prepare(rows):
        data.seqs = list(rows)
        data.tokens_cpu = torch.tensor([t for s in rows for t in s.to_compute_tokens])
        index = [s.seq_id * 4 + j for s in rows for j in range(s.to_compute_token_num)]
        block_slots = [s.ssm_block_table[j] for s in rows for j in range(s.to_compute_token_num)]
        count = len(index)
        indices[:count].copy_(torch.tensor(index, dtype=torch.int64, device=device))
        slots[:count].copy_(torch.tensor(block_slots, dtype=torch.int64, device=device))
        inputs[:count].copy_(data.tokens_cpu.to(device))
        trace["verify_inputs"].append([list(s.to_compute_tokens) for s in rows])
    runner.prepare_input = prepare
    data.cal_and_set_input = lambda seqs: prepare(seqs)

    def forward():
        count = data.tokens_cpu.shape[0]
        width = count // 3
        runner.output_hidden_states[:count].copy_(full_hidden.index_select(0, indices[:count]))
        table = slots[:count].view(3, width)
        initial = states.index_select(0, table[:, 0])
        checkpoints = initial[:, None] + inputs[:count].view(3, width).cumsum(1)
        states.index_copy_(0, slots[:count], checkpoints.flatten().to(states.dtype))
    runner.forward = forward
    runner._capture_verify_head_kv = lambda *args: None  # no real draft-KV kernel
    runner._mtp_gpu_prep_batch = lambda *args: None  # CPU preparation branch
    def dummy(bucket, qlen):
        assert bucket == 3
        return [SimpleNamespace(seq_id=i, to_compute_token_num=qlen,
                 to_compute_tokens=[1] * qlen, ssm_block_table=[10 * i + j for j in range(4)])
                for i in range(3)]
    runner._create_dummy_verify_seqs = dummy
    runner._drop_dummy_verify_cache = lambda: None
    if device == "cuda":
        import gllm.speculative.mtp as module
        monkeypatch.setattr(module, "get_local_rank", lambda: 1)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        runner._capture_verify_graphs(torch.cuda.graph_pool_handle(), stream, verify_lengths=(1, 3))
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
    else:
        graph = SimpleNamespace(replay=forward)
        runner._verify_size_to_graph = {3: graph}
        runner._dspark_verify_graphs = {(3, 1): graph, (3, 3): graph}
    states.copy_(torch.arange(32, device=device, dtype=torch.float32) + 1000)
    data.seqs, data.num_decodes, data.num_prefills = seqs, 3, 0
    return runner, seqs, trace, full_hidden, states


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
@pytest.mark.parametrize("first_length", [1, 3])
def test_dspark_graph_accept_commits_actual_column_and_continues(
        monkeypatch, device, mode, first_length):
    runner, seqs, trace, full_hidden, states = _graph_accept_runner(monkeypatch, mode, device)
    expected_states = [1000. + 10 * i for i in range(3)]
    anchors = [5] * 3
    for length in (first_length, 4 - first_length):
        runner.input_data.seqs = seqs
        runner.input_data.num_decodes, runner.input_data.num_prefills = 3, 0
        old_contexts = [len(seq.token_ids) - 1 for seq in seqs]
        old_tables = [list(seq.ssm_block_table) for seq in seqs]
        result = runner._dspark_decode_graph_prefix(
            torch.zeros((3, 2), device=device), anchors, verify_length=length)
        accepted = [0, 1, length]
        assert trace["metrics"] == (3, length, accepted)
        assert result == [[2], [1, 2], [1, 1] if length == 1 else [1, 1, 1, 2]]
        assert runner._dspark_verify_graph_prefix is False
        for i, (seq, count) in enumerate(zip(seqs, accepted)):
            expected_states[i] += anchors[i] + count
            assert seq.ssm_block_table[0] == old_tables[i][count]
            assert seq.recurrent_state_slot == old_tables[i][count]
            assert seq.ssm_num_accepted == 1
            assert states[seq.recurrent_state_slot].item() == expected_states[i]
            assert torch.equal(runner._mtp_relay[seq.seq_id][1], full_hidden[i * 4 + count])
            assert runner._mtp_relay[seq.seq_id][0] == old_contexts[i] + 1 + count
            seq.token_ids.extend(result[i])
            seq.computed_token_num += len(result[i])
            seq.to_compute_token_num, seq.to_compute_tokens = 1, [seq.token_ids[-1]]
        if mode != "greedy":
            dist = trace["q"][-1]
            for name, original in trace["q_snapshot"].items():
                assert torch.equal(getattr(dist, name), original[:, :length])
                assert torch.equal(getattr(trace["full_q"], name), original)
        assert runner.speculative_num_draft_tokens == 3
        anchors = [tokens[-1] for tokens in result]


@pytest.mark.parametrize("invalid", [
    "overlap", "eager", "observer", "pending", "async", "gpu_anchor",
    "missing", "piecewise", "draft_graph", "busy", "reentrant", "length", "mtp",
    "prefill", "duplicate", "topology", "disabled", "graph_off",
])
def test_dspark_graph_accept_guard_rejects_before_proposals(monkeypatch, invalid):
    runner, seqs, trace, _, _ = _graph_accept_runner(monkeypatch, "greedy", "cpu")
    length, anchors = 1, [5] * 3
    if invalid == "overlap":
        runner.config.overlap_scheduling = True
    elif invalid == "eager":
        runner.config.disable_cuda_graph = True
    elif invalid == "observer":
        runner._dspark_confidence_observer = object()
    elif invalid == "pending":
        runner._dspark_confidence_sync_pending = object()
    elif invalid == "async":
        runner._mtp_async_publish = True
    elif invalid == "gpu_anchor":
        anchors = torch.tensor(anchors)
    elif invalid == "missing":
        runner._dspark_verify_graphs = {}
    elif invalid == "piecewise":
        runner._piecewise_runner = object()
    elif invalid == "draft_graph":
        runner._dspark_draft_graphs = {3: object()}
    elif invalid == "busy":
        runner._mtp_async_state = SimpleNamespace(_busy=[True], seq_ids=())
    elif invalid == "reentrant":
        runner._dspark_verify_graph_prefix = True
    elif invalid == "length":
        length = 2
    elif invalid == "prefill":
        seqs[0].computed_prompt = False
    elif invalid == "duplicate":
        seqs[1] = seqs[0]
    elif invalid == "topology":
        runner.config.tp_size = 2
    elif invalid == "disabled":
        runner.mtp_enabled = False
    elif invalid == "graph_off":
        runner._mtp_verify_graph = False
    else:
        runner.dspark_enabled = False
    before = [(list(s.token_ids), list(s.ssm_block_table)) for s in seqs]
    with pytest.raises(ValueError):
        runner._dspark_decode_graph_prefix(torch.zeros(3, 2), anchors, verify_length=length)
    assert trace["draft_calls"] == 0 and trace["allocations"] == []
    assert before == [(list(s.token_ids), list(s.ssm_block_table)) for s in seqs]


def test_dspark_graph_accept_exception_restores_internal_scope(monkeypatch):
    runner, seqs, trace, _, _ = _graph_accept_runner(monkeypatch, "greedy", "cpu")
    def fail(*args, **kwargs):
        raise RuntimeError("injected graph failure")
    runner._mtp_verify_target = fail
    before = [(list(s.token_ids), s.computed_token_num, s.to_compute_tokens) for s in seqs]
    with pytest.raises(RuntimeError, match="graph failure"):
        runner._dspark_decode_graph_prefix(torch.zeros(3, 2), [5] * 3, verify_length=1)
    assert runner._dspark_verify_graph_prefix is False
    assert before == [(list(s.token_ids), s.computed_token_num, s.to_compute_tokens) for s in seqs]


def test_dspark_graph_accept_fixture_exercises_capture_setup_protocol(monkeypatch):
    import contextlib
    runner, _, _, _, _ = _graph_accept_runner(monkeypatch, "greedy", "cpu")
    runner._verify_size_to_graph.clear()
    runner._dspark_verify_graphs.clear()
    monkeypatch.setattr(mtp_module, "get_local_rank", lambda: 1)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=runner.forward))
    monkeypatch.setattr(torch.cuda, "graph", lambda **kwargs: contextlib.nullcontext())
    runner._capture_verify_graphs("pool", "stream", verify_lengths=(1, 3))
    assert set(runner._dspark_verify_graphs) == {(3, 1), (3, 3)}
    assert set(runner._verify_size_to_graph) == {3}


def _observed_graph_guard_runner(monkeypatch):
    runner, seqs, trace, _, _ = _graph_accept_runner(monkeypatch, "greedy", "cpu")
    observer = object()
    runner._dspark_confidence_observer = observer
    runner._dspark_confidence_startup_observer = observer
    runner._dspark_confidence_startup_frozen = True
    runner._dspark_verify_graph_lengths_frozen = True
    runner._dspark_verify_startup_lengths = (1, 3)
    return runner, seqs, trace


@pytest.mark.parametrize("invalid", [
    "observer", "sink", "observer_unfrozen", "lengths_unfrozen", "unregistered",
    "missing_graph", "overlap", "busy", "installed", "pending", "rows",
    "reorder", "prefill", "draft_graph", "gpu_anchor",
])
def test_dspark_confidence_graph_prefix_guard_rejects_before_decode(monkeypatch, invalid):
    runner, seqs, trace = _observed_graph_guard_runner(monkeypatch)
    anchors = [5, 5, 5]
    if invalid == "observer":
        runner._dspark_confidence_observer = None
    elif invalid == "sink":
        runner._dspark_confidence_startup_observer = object()
    elif invalid == "observer_unfrozen":
        runner._dspark_confidence_startup_frozen = False
    elif invalid == "lengths_unfrozen":
        runner._dspark_verify_graph_lengths_frozen = False
    elif invalid == "unregistered":
        runner._dspark_verify_startup_lengths = (3,)
    elif invalid == "missing_graph":
        runner._dspark_verify_graphs.pop((3, 1))
    elif invalid == "overlap":
        runner.config.overlap_scheduling = True
    elif invalid in ("busy", "installed"):
        runner._mtp_async_state = SimpleNamespace(
            _busy=[invalid == "busy", False], seq_ids=(1,) if invalid == "installed" else ())
    elif invalid == "pending":
        runner._dspark_confidence_sync_pending = object()
    elif invalid == "rows":
        runner.input_data.num_decodes = 2
    elif invalid == "reorder":
        seqs = list(reversed(seqs))
    elif invalid == "prefill":
        runner.input_data.num_prefills = 1
    elif invalid == "draft_graph":
        runner._dspark_draft_graphs = {3: object()}
    else:
        anchors = torch.tensor(anchors)
    runner._mtp_decode = lambda *a, **kw: pytest.fail("guard entered decode")
    with pytest.raises((ValueError, RuntimeError)):
        runner._dspark_decode_observed_sync(None, anchors, seqs, verify_length=1)
    assert not runner._mtp_async_publish
    assert not getattr(runner, "_dspark_verify_graph_prefix", False)
    assert not getattr(runner, "_dspark_confidence_sync_prefix", False)
    assert not trace["draft_calls"]


@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("failure", [None, "decode", "finalize"])
def test_dspark_confidence_graph_prefix_scope_restores_and_binds_commit(monkeypatch, length, failure):
    runner, seqs, _ = _observed_graph_guard_runner(monkeypatch)
    trace = []
    class Completion:
        def discard_confidence(self):
            trace.append("discard")
    monkeypatch.setattr(mtp_module, "MtpAsyncCompletion", Completion)
    completion = Completion()
    tokens = [[2], [1, 2], [1] * (length + 1)]
    def decode(hidden, anchors, *, verify_length):
        assert runner._mtp_async_publish and runner._dspark_confidence_sync_prefix
        assert runner._dspark_verify_graph_prefix and verify_length == length
        trace.append("decode")
        if failure == "decode":
            raise RuntimeError("injected decode")
        return completion
    def finalize(value, owners, *, materialize_state):
        assert value is completion and tuple(owners) == tuple(seqs) and materialize_state
        trace.append("finalize")
        if failure == "finalize":
            raise RuntimeError("injected finalize")
        return tokens
    runner._mtp_decode, runner.finalize_mtp_async = decode, finalize
    if failure:
        with pytest.raises(RuntimeError, match="injected"):
            runner._dspark_decode_observed_sync(None, [5] * 3, seqs, verify_length=length)
        assert getattr(runner, "_dspark_confidence_sync_pending", None) is None
    else:
        assert runner._dspark_decode_observed_sync(None, [5] * 3, seqs, verify_length=length) is tokens
        assert runner._dspark_confidence_sync_pending == (completion, tuple(seqs), tokens)
    assert not runner._mtp_async_publish and runner._dspark_verify_graph_prefix is False
    assert not hasattr(runner, "_dspark_confidence_sync_prefix")
    assert ("discard" in trace) == (failure == "finalize")


def _confidence_target_graph_runner(monkeypatch, mode, *, observed, policy=None,
                                    draft_graph=False, overlap=False, gpu_target=False, overlap_policy=None):
    """Actual Target capture + real confidence drafter/ring; synthetic Target body.

    Input preparation selects fixed-address hidden rows. No real attention/GDN
    kernel or cache arena is used. The original target method records its own
    execution signature; this fixture never fabricates a Graph signature.
    """
    runner, seqs, q_seen, observer = _confidence_async_runner(monkeypatch, mode)
    runner._mtp_async_publish = False
    runner.config.disable_cuda_graph = False
    runner.config.overlap_scheduling = overlap
    runner._mtp_verify_graph = True
    runner._verify_size_to_graph = {}
    runner.capture_sizes, runner.max_num_batched_tokens = [3], 12
    for seq in seqs:
        seq.computed_prompt = True
        seq.is_finish = False
    if draft_graph:
        from gllm.speculative.gpu_prep import MtpGpuPrep
        runner.memory_manager.dummy_page = 0
        # Logical capture capacity includes the tie margin. The actual
        # captured q window is independently clamped to the tiny vocabulary.
        runner._sparse_kpad_capture = MtpMixin._sparse_kpad_capture
        runner._mtp_gpu_prep = MtpGpuPrep(
            max_bs=3, page_tables=DevicePageTables(6, 4, torch.device("cuda")), bt_width=4, page_size=16,
            uses_mrope=False, device=torch.device("cuda"))
        assert runner._mtp_sparse_eligible(seqs) == (mode != "dense"), (
            "fixture logical capacity must retain the intended Draft route")
        for seq in seqs:
            seq.page_table, seq.ssm_num_accepted = [0, 1, 2, 3], 1
    data = SimpleNamespace(seqs=seqs, num_decodes=3, num_prefills=0,
                           page_tables=runner._mtp_gpu_prep.page_tables)
    runner.input_data = data
    full_hidden = torch.arange(24, device="cuda", dtype=torch.float32).reshape(12, 2)
    indices = torch.empty(12, dtype=torch.int64, device="cuda")
    predictions = torch.tensor([[2, 2, 2, 2], [1, 2, 2, 2], [1, 1, 1, 2]], device="cuda")
    logits = torch.full((12, 8), -float("inf"), device="cuda")
    logits.scatter_(1, predictions.reshape(-1, 1), 0.)
    runner.model.logits_from_hidden = lambda hidden: logits.index_select(0, (hidden[:, 0] / 2).long())
    def prepare(rows):
        data.seqs = list(rows)
        data.tokens_cpu = torch.tensor([t for s in rows for t in s.to_compute_tokens])
        selected = [s.seq_id * 4 + j for s in rows for j in range(s.to_compute_token_num)]
        indices[:len(selected)].copy_(torch.tensor(selected, device="cuda"))
    runner.prepare_input = prepare
    data.cal_and_set_input = lambda seqs: prepare(seqs)
    def forward():
        count = data.tokens_cpu.shape[0]
        runner.output_hidden_states[:count].copy_(full_hidden.index_select(0, indices[:count]))
    runner.forward = forward
    runner._capture_verify_head_kv = lambda *a: None
    runner._mtp_gpu_prep_batch = lambda *a: None
    def dummy(bucket, qlen):
        return [SimpleNamespace(seq_id=i, to_compute_token_num=qlen, to_compute_tokens=[1] * qlen)
                for i in range(bucket)]
    runner._create_dummy_verify_seqs = dummy
    runner._drop_dummy_verify_cache = lambda: None
    if gpu_target:
        # Exercise the production Target materializer as well as the actual
        # Draft GPU prep. The Target body remains a deterministic test body.
        from gllm.runtime.input_data import InputData
        from gllm.runtime.forward_metadata import ForwardMetadataPlan
        assert overlap and draft_graph
        manager = runner.memory_manager
        manager.page_size, manager.use_mla = 16, False
        manager.use_recurrent_state = manager.use_ssm_cache = True
        manager.speculative_num_draft_tokens = 3
        manager.recurrent_segment = object()
        data = InputData(True, manager, 64, max_running_seqs=3)
        runner._mtp_gpu_prep.page_tables = data.page_tables
        runner.input_data = data
        runner._mtp_gpu_prep_batch = MtpMixin._mtp_gpu_prep_batch.__get__(runner)
        runner.embedding_cache = {}
        def prepare_gpu(rows):
            width = rows[0].to_compute_token_num
            runner._mtp_prep_epoch += 1
            gp = runner._mtp_gpu_prep_batch(
                rows, [getattr(row, "computed_token_num", 1) for row in rows],
                [1] * len(rows), len(rows))
            ForwardMetadataPlan.uniform_gpu(
                num_rows=len(rows), qlen=width, is_mtp_verify=True).materialize(
                    data, gp.verify_materializer(seqs=rows, drafts_gpu=torch.ones(
                        (len(rows), width - 1), dtype=torch.int64, device="cuda")))
        def gpu_dummy(bucket, qlen):
            return [SimpleNamespace(seq_id=i, to_compute_token_num=qlen,
                computed_token_num=1, page_table=[0, 1, 2, 3],
                ssm_block_table=[10 * i + j for j in range(4)],
                ssm_num_accepted=1, recurrent_state_slot=10 * i)
                for i in range(bucket)]
        def gpu_forward():
            plan = data.forward_metadata_plan
            width, count = plan.max_query_len, plan.num_tokens
            # Encode request identity and candidate index using staged GPU
            # tables. Reordered rows cannot inherit the old row's predictions.
            identities = data.ssm_block_table_2d[:plan.batch_size, 0] // 10
            selected = (identities[:, None] * 4 +
                        torch.arange(width, device="cuda")[None, :]).reshape(-1)
            runner.output_hidden_states[:count].copy_(full_hidden.index_select(0, selected.long()))
        data.cal_and_set_input = lambda seqs: prepare_gpu(seqs)
        runner.prepare_input, runner.forward = prepare_gpu, gpu_forward
        runner._create_dummy_verify_seqs = gpu_dummy
    if overlap:
        assert observed and policy is None
        monkeypatch.setattr(type(runner), "_dspark_verify_graph_lengths_factory",
                            staticmethod(lambda owner: (1, 3)))
        runner._init_dspark_verify_graph_lengths()
        if overlap_policy is not None:
            monkeypatch.setattr(type(runner), "_dspark_verify_overlap_config_factory",
                                staticmethod(lambda owner: overlap_policy))
        runner._init_dspark_verify_overlap_policy()
    if policy is not None:
        from gllm.speculative.dspark_verify import DSparkVerifyGraphConfig
        assert observed
        runner._mtp_draft_graph = False
        monkeypatch.setattr(type(runner), "_dspark_verify_graph_lengths_factory",
                            staticmethod(lambda owner: (1, 3)))
        config = DSparkVerifyGraphConfig(policy, lambda rows: "synthetic-context",
                                        draft_graph=draft_graph)
        monkeypatch.setattr(type(runner), "_dspark_verify_graph_config_factory",
                            staticmethod(lambda owner: config))
        runner._init_dspark_verify_graph_lengths()
        runner._init_dspark_verify_eager()
        runner._init_dspark_verify_graph_policy()
    monkeypatch.setattr(mtp_module, "get_local_rank", lambda: 1)
    # Fixture cycles must not release an older graph inside a new capture.
    import gc
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        pool = torch.cuda.graph_pool_handle()
        runner._capture_verify_graphs(pool, stream, verify_lengths=(1, 3))
        if draft_graph:
            runner._capture_dspark_draft_graphs(pool, stream)
            assert runner._dspark_qv.shape[-1] == min(
                runner._sparse_kpad_capture, runner.memory_manager.vocab_size)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
    finally:
        if enabled:
            gc.enable()
    if policy is None and not overlap:
        runner._dspark_verify_graph_lengths_frozen = True
        runner._dspark_verify_startup_lengths = (1, 3)
    data.seqs, data.num_decodes, data.num_prefills = seqs, 3, 0
    runner._mtp_verify_target = MtpMixin._mtp_verify_target.__get__(runner)
    if draft_graph and not gpu_target:
        propose = runner._dspark_propose
        gpu_prepare = MtpMixin._mtp_gpu_prep_batch.__get__(runner)
        def captured_draft(*args, **kwargs):
            # Draft uses the real staged GPU metadata. This fixture's Target
            # still uses its synthetic CPU builder, not an injected GPU plan.
            previous = runner._mtp_gpu_prep_batch
            runner._mtp_gpu_prep_batch = gpu_prepare
            try:
                return propose(*args, **kwargs)
            finally:
                runner._mtp_gpu_prep_batch = previous
        runner._dspark_propose = captured_draft
    if not observed:
        runner._dspark_confidence_observer = runner._dspark_confidence_startup_observer = None
    return runner, seqs, q_seen, observer


def _confidence_graph_commit(runner, seqs, tokens, observer, *, failure=None):
    from collections import deque
    from gllm.workers.worker import Worker
    trace = []
    old_records = len(observer.records)
    scheduler = SimpleNamespace(batch_running=deque([seqs]),
        next_tokens_queue=deque([(tokens, None, None)]), abort_ids=set())
    package = SimpleNamespace(act_schedule_ids=[s.seq_id for s in seqs])
    if failure == "abort":
        scheduler.abort_ids.add(seqs[0].seq_id)
    if failure == "epoch":
        seqs[0]._cache_epoch += 1
    def commit():
        assert len(observer.records) == old_records
        trace.append("scheduler")
        scheduler.batch_running.popleft()
        scheduler.next_tokens_queue.popleft()
        for seq, emitted in zip(seqs, tokens):
            seq.token_ids.extend(emitted)
            seq.computed_token_num += len(emitted)
            seq.to_compute_token_num, seq.to_compute_tokens = 1, [emitted[-1]]
        return package
    scheduler.process_output = commit
    worker = Worker.__new__(Worker)
    worker.model_runner, worker.scheduler = runner, scheduler
    worker._polls_frontend = lambda: True
    def send(package):
        assert len(observer.records) == old_records
        trace.append("ipc")
        if failure == "ipc":
            raise RuntimeError("injected graph IPC")
    worker.comm = SimpleNamespace(send_output=send)
    if failure == "ipc":
        with pytest.raises(RuntimeError, match="graph IPC"):
            worker.process_output()
    else:
        worker.process_output()
        scheduler.process_output = lambda: None
        worker.process_output()
    assert trace == ["scheduler", "ipc"]
    assert runner._dspark_confidence_sync_pending is None


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
@pytest.mark.parametrize("first_length", [1, 3])
def test_dspark_confidence_graph_prefix_real_ring_two_round_commit(monkeypatch, mode, first_length):
    plain, plain_seqs, plain_q, _ = _confidence_target_graph_runner(monkeypatch, mode, observed=False)
    runner, seqs, actual_q, observer = _confidence_target_graph_runner(monkeypatch, mode, observed=True)
    graph_ids = {key: id(value) for key, value in runner._dspark_verify_graphs.items()}
    for round_id, length in enumerate((first_length, 4 - first_length), 1):
        for owner, rows in ((plain, plain_seqs), (runner, seqs)):
            owner.input_data.seqs, owner.input_data.num_decodes = rows, 3
        before = len(observer.records)
        anchors = [s.token_ids[-1] for s in seqs]
        contexts = [len(s.token_ids) - 1 for s in seqs]
        start = torch.cuda.get_rng_state()
        expected = plain._dspark_decode_graph_prefix(torch.zeros(3, 2, device="cuda"), anchors, verify_length=length)
        end = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(start)
        result = runner._dspark_decode_observed_sync(
            torch.zeros(3, 2, device="cuda"), anchors, seqs, verify_length=length)
        assert result == expected and torch.equal(torch.cuda.get_rng_state(), end)
        if mode != "greedy":
            assert torch.equal(plain._mtp_rng.get_state(), runner._mtp_rng.get_state())
        assert len(plain_q) == len(actual_q)
        assert all(len(pp) == len(aa) for pp, aa in zip(plain_q, actual_q))
        assert all(torch.equal(a, b) for pp, aa in zip(plain_q, actual_q) for a, b in zip(pp, aa))
        completion, owners, bound = runner._dspark_confidence_sync_pending
        assert bound is result and all(a is b for a, b in zip(owners, seqs))
        assert completion._confidence_finalize_finished and not completion._confidence_settled
        assert len(observer.records) == before
        assert runner._mtp_async_state.seq_ids == () and not any(runner._mtp_async_state._busy)
        assert all(r.verify_length == length for r in completion.confidence_rows)
        assert all(r.execution_signature[5:] == ("verify_graph", 3, 3 * (length + 1), 0)
                   for r in completion.confidence_rows)
        _confidence_graph_commit(runner, seqs, result, observer)
        for seq, emitted in zip(plain_seqs, expected):
            seq.token_ids.extend(emitted)
            seq.computed_token_num += len(emitted)
            seq.to_compute_token_num, seq.to_compute_tokens = 1, [emitted[-1]]
        records = list(observer.records)[before:]
        assert len(records) == 3 and completion._confidence_settled
        for record, accepted, position in zip(records, [0, 1, length], contexts):
            assert record.round_id == round_id and record.verify_length == length
            assert record.anchor_pos == position and record.published_ns is not None
            assert len(record.confidence_logits) == len(record.candidates) == 3
            assert record.prefix_labels == tuple(int(j < accepted) if j < length else None for j in range(3))
            if round_id == 2:
                assert record.previous_round_id == 1 and record.history_round_id_at_launch == 1
                assert record.continuity_start_round_id == 1
        assert [s.token_ids for s in seqs] == [s.token_ids for s in plain_seqs]
        assert [s.ssm_block_table for s in seqs] == [s.ssm_block_table for s in plain_seqs]
        assert [s.recurrent_state_slot for s in seqs] == [s.recurrent_state_slot for s in plain_seqs]
        assert {key: id(value) for key, value in runner._dspark_verify_graphs.items()} == graph_ids


@cuda
@pytest.mark.parametrize("failure", ["abort", "epoch", "ipc"])
def test_dspark_confidence_graph_prefix_real_commit_rejects_invalid_history(monkeypatch, failure):
    runner, seqs, _, observer = _confidence_target_graph_runner(monkeypatch, "greedy", observed=True)
    for seq in seqs:
        seq.computed_prompt = True
    tokens = runner._dspark_decode_observed_sync(
        torch.zeros(3, 2, device="cuda"), [5] * 3, seqs, verify_length=1)
    completion = runner._dspark_confidence_sync_pending[0]
    assert not observer.records
    _confidence_graph_commit(runner, seqs, tokens, observer, failure=failure)
    assert not any(runner._mtp_async_state._busy)
    if failure == "ipc":
        assert not observer.records
    else:
        assert [r.request_identity[1] for r in observer.records] == [seqs[1].seq_id, seqs[2].seq_id]
    assert completion._confidence_settled


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
def test_dspark_verify_graph_policy_real_cold_start_then_committed_prefix(monkeypatch, mode):
    from gllm.speculative.dspark_verify import DSparkVerifyPolicy, DSparkVerifyCost
    runner, seqs, q_seen, observer = _confidence_target_graph_runner(monkeypatch, mode, observed=True)
    runner._mtp_spec_decision = (3, True)
    runner.mtp_sampling_compatible = runner.mtp_context_compatible = lambda rows: True
    for seq in seqs:
        runner._mtp_relay[seq.seq_id] = (len(seq.token_ids) - 1, torch.zeros(2, device="cuda"))
    def prepare(rows):
        runner.input_data.seqs = list(rows)
        runner.input_data.num_decodes, runner.input_data.num_prefills = 3, 0
    runner.prepare_input_mtp = prepare
    calls = []
    def predict(record, age):
        calls.append((record.round_id, age))
        return (.9, .9, .9)  # synthetic mapping, not measured calibration
    key = ("synthetic-profile", "graph", 3, "synthetic-context", 3)
    policy = DSparkVerifyPolicy(predict, "synthetic-predictor",
        {(key, length): DSparkVerifyCost(cost, 0.) for length, cost in ((1, 1.2), (3, 3.))},
        key[0], 2, (1, 2), 1, 0, 0.)
    graphs = {key: id(graph) for key, graph in runner._dspark_verify_graphs.items()}
    first, cold = runner._dspark_step_dynamic_graph(
        seqs, policy=policy, cost_key=key, current_length=3, held_steps=0)
    assert (cold.verify_length, cold.reason) == (3, "missing_history") and calls == []
    assert not observer.records
    first_completion = runner._dspark_confidence_sync_pending[0]
    # A finalized observation is still not history until normal Worker commit.
    with pytest.raises(ValueError, match="Graph prefix"):
        runner._dspark_step_dynamic_graph(
            seqs, policy=policy, cost_key=key, current_length=3, held_steps=1)
    assert calls == [] and not observer.records
    _confidence_graph_commit(runner, seqs, first, observer)
    assert first_completion._confidence_settled and len(observer.records) == 3
    second, selected = runner._dspark_step_dynamic_graph(
        seqs, policy=policy, cost_key=key, current_length=3, held_steps=1)
    assert selected.verify_length == 1 and calls == [(1, 1)] * 3
    assert [score[0] for score in selected.scores] == [1, 3]
    assert second == [[2], [1, 2], [1, 1]]
    completion = runner._dspark_confidence_sync_pending[0]
    assert all(row.verify_length == 1 for row in completion.confidence_rows)
    assert all(row.execution_signature[5:] == ("verify_graph", 3, 6, 0)
               for row in completion.confidence_rows)
    assert len(observer.records) == 3
    assert all(observer._states[id(seq)].latest.round_id == 1 for seq in seqs)
    _confidence_graph_commit(runner, seqs, second, observer)
    assert len(observer.records) == 6
    assert runner._mtp_async_state.k == 3 and not any(runner._mtp_async_state._busy)
    for record in list(observer.records)[-3:]:
        assert record.verify_length == 1 and record.decision_step == 2
        assert record.history_source_step == 1 and record.history_age_steps == 1
        assert record.prefix_labels[1:] == (None, None)
    assert {key: id(graph) for key, graph in runner._dspark_verify_graphs.items()} == graphs
    if mode != "greedy":
        assert q_seen[-1][0].shape[1] == 1


@cuda
def test_dspark_verify_graph_policy_real_missing_cost_keeps_fixed_graph(monkeypatch):
    from gllm.speculative.dspark_verify import DSparkVerifyPolicy, DSparkVerifyCost
    runner, seqs, _, observer = _confidence_target_graph_runner(monkeypatch, "greedy", observed=True)
    runner._mtp_spec_decision = (3, True)
    runner.mtp_sampling_compatible = runner.mtp_context_compatible = lambda rows: True
    for seq in seqs:
        runner._mtp_relay[seq.seq_id] = (len(seq.token_ids) - 1, torch.zeros(2, device="cuda"))
    runner.prepare_input_mtp = lambda rows: None
    key = ("synthetic-profile", "graph", 3, "synthetic-context", 3)
    calls = []
    policy = DSparkVerifyPolicy(lambda record, age: calls.append(age) or (.9,) * 3,
        "synthetic-predictor", {(key, 3): DSparkVerifyCost(3., 0.)},
        key[0], 2, (1, 2), 1, 0, 0.)
    first, _ = runner._dspark_step_dynamic_graph(
        seqs, policy=policy, cost_key=key, current_length=3, held_steps=0)
    _confidence_graph_commit(runner, seqs, first, observer)
    result, decision = runner._dspark_step_dynamic_graph(
        seqs, policy=policy, cost_key=key, current_length=3, held_steps=1)
    assert (decision.verify_length, decision.reason) == (3, "missing_cost")
    assert calls == [] and len(observer.records) == 3
    completion = runner._dspark_confidence_sync_pending[0]
    assert all(row.execution_signature[5:] == ("verify_graph", 3, 12, 0)
               for row in completion.confidence_rows)
    _confidence_graph_commit(runner, seqs, result, observer)
    assert len(observer.records) == 6

@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
def test_dspark_verify_graph_routing_real_worker_cold_start_hold_and_prefix(monkeypatch, mode):
    from collections import deque
    import gllm.workers.worker as worker_module
    from gllm.speculative.dspark_verify import DSparkVerifyPolicy, DSparkVerifyCost
    key = ("synthetic-profile", "graph", 3, "synthetic-context", 3)
    calls = []
    policy = DSparkVerifyPolicy(
        lambda record, age: calls.append((record.round_id, age)) or (.9,) * 3,
        "synthetic-predictor",
        {(key, length): DSparkVerifyCost(cost, 0.) for length, cost in ((1, 1.2), (3, 3.))},
        key[0], 2, (1, 2), 1, 2, 0.)
    runner, seqs, q_seen, observer = _confidence_target_graph_runner(
        monkeypatch, mode, observed=True, policy=policy)
    runner._mtp_spec_decision = (3, True)
    runner.mtp_sampling_compatible = runner.mtp_context_compatible = lambda rows: True
    runner.mtp_begin_iter = lambda *a, **kw: None
    runner.mtp_prep_eligible = lambda rows: True
    runner.last_logprobs = None
    for seq in seqs:
        runner._mtp_relay[seq.seq_id] = (len(seq.token_ids) - 1, torch.zeros(2, device="cuda"))
    def prepare(rows):
        runner.input_data.seqs = list(rows)
        runner.input_data.num_decodes, runner.input_data.num_prefills = len(rows), 0
    runner.prepare_input_mtp = prepare
    # Normal startup calls this after Verify capture. The explicit policy
    # keeps Draft eager; no optional Draft graph is silently enabled.
    runner._capture_dspark_draft_graphs(torch.cuda.graph_pool_handle(), torch.cuda.Stream())
    assert not runner._dspark_draft_graphs and not runner._dspark_sampled_graphs
    for name, value in (
        ("is_dp_attn", False), ("is_last_pp_rank", True), ("is_output_rank", True),
        ("get_pp_size", 1), ("get_tp_size", 1),
    ):
        monkeypatch.setattr(worker_module, name, lambda value=value: value)
    graph_ids = {key: id(value) for key, value in runner._dspark_verify_graphs.items()}
    for round_id, (length, reason) in enumerate(
            ((3, "missing_history"), (3, "minimum_hold"), (1, "best_score")), 1):
        queued = []
        worker = worker_module.Worker.__new__(worker_module.Worker)
        worker.model_runner = runner
        worker.scheduler = SimpleNamespace(schedule_once=lambda: seqs,
            add_next_tokens=lambda tokens, logprobs: queued.append(tokens))
        worker._build_schedule_payload = lambda rows: None
        before = len(observer.records)
        worker.schedule_forward()
        assert len(queued) == 1
        tokens = queued[0]
        decision = runner._dspark_verify_last_decision
        assert (decision.verify_length, decision.reason) == (length, reason)
        assert runner._dspark_verify_graph_state[3:] == (length, round_id if length == 3 else 1)
        assert runner._dspark_verify_graph_state[2] == key
        assert len(observer.records) == before
        completion = runner._dspark_confidence_sync_pending[0]
        assert all(row.execution_signature[5:] == ("verify_graph", 3, 3 * (length + 1), 0)
                   for row in completion.confidence_rows)
        # Finalized transport does not publish; the normal Worker output path does.
        worker.scheduler.batch_running = deque([seqs])
        worker.scheduler.next_tokens_queue = deque([(tokens, None, None)])
        worker.scheduler.abort_ids = set()
        def commit():
            assert len(observer.records) == before
            worker.scheduler.batch_running.popleft()
            worker.scheduler.next_tokens_queue.popleft()
            for seq, emitted in zip(seqs, tokens):
                seq.token_ids.extend(emitted)
                seq.computed_token_num += len(emitted)
                seq.to_compute_token_num, seq.to_compute_tokens = 1, [emitted[-1]]
            return SimpleNamespace(act_schedule_ids=[s.seq_id for s in seqs])
        worker.scheduler.process_output = commit
        worker._polls_frontend = lambda: True
        worker.comm = SimpleNamespace(send_output=lambda package: None)
        worker.process_output()
        assert completion._confidence_settled and len(observer.records) == before + 3
        assert runner._dspark_confidence_sync_pending is None
        assert not any(runner._mtp_async_state._busy)
    assert calls == [(1, 1)] * 3 + [(2, 1)] * 3
    assert {key: id(value) for key, value in runner._dspark_verify_graphs.items()} == graph_ids
    assert all(record.verify_length == 1 for record in list(observer.records)[-3:])
    if mode != "greedy":
        assert q_seen[-1][0].shape[1] == 1


def _ordinary_graph_for_zero_policy(monkeypatch, runner, seqs):
    """Actual ordinary ModelRunner/Sampler and CUDA replay, synthetic body/KV.

    The existing Target fixture prepares static hidden indices. The ordinary
    graph captures its one-token-per-row body; no attention/GDN kernel is run.
    """
    from gllm.runtime import model_runner as model_module
    from gllm.runtime.input_data import InputData
    from gllm.layers.sampler import Sampler
    for name, value in (("is_dp_attn", False), ("is_last_pp_rank", True),
                        ("is_output_rank", True), ("get_tp_size", 1)):
        monkeypatch.setattr(model_module, name, lambda value=value: value)
    monkeypatch.setattr(mtp_module, "is_last_pp_rank", lambda: True)
    for seq in seqs:
        seq.prompt_len = seq.raw_prompt_len
        seq.logprobs_enabled = False
        seq.repetition_penalty = 1.
    data, original_prepare = runner.input_data, runner.prepare_input
    def prepare(rows):
        original_prepare(rows)
        data.num_decodes, data.num_prefills = len(rows), 0
        data.query_start_loc_cpu = torch.arange(len(rows) + 1, dtype=torch.int32)
    runner.prepare_input = prepare
    data.memory_manager = runner.memory_manager
    data.use_ssm_cache = False
    data.pad_for_cuda_graph = lambda bucket: data.tokens_cpu.shape[0]
    data.prepare_sample = lambda: InputData.prepare_sample(data)
    runner.memory_manager.build_repetition_penalty_mask = lambda rows: None
    runner.sampler = Sampler()
    runner.model.compute_logits = lambda data, hidden: runner.model.logits_from_hidden(hidden)
    runner.check_decode_batch = model_module.ModelRunner.check_decode_batch.__get__(runner)
    runner._compute_prompt_logprobs = lambda *a: None
    runner._run_generic_piecewise_forward = lambda n: pytest.fail("ordinary Graph fell back")
    syncs = []
    runner._mtp_sync_kv = lambda data, hidden, **kw: syncs.append(tuple(kw["tail_next_tokens"]))
    runner.step_once = model_module.ModelRunner.step_once.__get__(runner)
    prepare(seqs)
    import gc
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        runner.forward()
        torch.cuda.synchronize()
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(cuda_graph=graph, stream=stream):
            runner.forward()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
    finally:
        if enabled:
            gc.enable()
    runner.capture_sizes, runner.size_to_graph = [3], {3: graph}
    return syncs


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
@pytest.mark.parametrize("draft_graph", [False, True])
def test_dspark_verify_graph_zero_real_worker_ages_expires_and_refreshes(monkeypatch, mode, draft_graph):
    from collections import deque
    import gllm.workers.worker as worker_module
    from gllm.speculative.dspark_verify import DSparkVerifyPolicy, DSparkVerifyCost
    execution_mode = "graph_draft" if draft_graph and mode != "dense" else "graph"
    key = ("synthetic-profile", execution_mode, 3, "synthetic-context", 3)
    calls = []
    policy = DSparkVerifyPolicy(
        lambda record, age: calls.append((record.round_id, age)) or (.5,) * 3,
        "synthetic-predictor",
        {(key, length): DSparkVerifyCost(cost, 0.)
         for length, cost in ((0, .1), (1, 1.), (3, 2.))},
        key[0], 2, (1, 2), 1, 0, 0.)
    runner, seqs, _, observer = _confidence_target_graph_runner(
        monkeypatch, mode, observed=True, policy=policy, draft_graph=draft_graph)
    syncs = _ordinary_graph_for_zero_policy(monkeypatch, runner, seqs)
    runner._mtp_spec_decision = (3, True)
    runner.mtp_sampling_compatible = runner.mtp_context_compatible = lambda rows: True
    runner.mtp_begin_iter = lambda *a, **kw: None
    runner.mtp_prep_eligible = lambda rows: True
    runner.last_logprobs = None
    for seq in seqs:
        runner._mtp_relay[seq.seq_id] = (len(seq.token_ids) - 1, torch.zeros(2, device="cuda"))
    def deferred(rows):
        runner.input_data.seqs = list(rows)
        runner.input_data.num_decodes, runner.input_data.num_prefills = 3, 0
    runner.prepare_input_mtp = deferred
    for name, value in (
        ("is_dp_attn", False), ("is_last_pp_rank", True), ("is_output_rank", True),
        ("get_pp_size", 1), ("get_tp_size", 1),
    ):
        monkeypatch.setattr(worker_module, name, lambda value=value: value)
    launches = []
    propose = runner._dspark_propose
    def count_proposals(*a, **kw):
        launches.append("draft")
        return propose(*a, **kw)
    runner._dspark_propose = count_proposals
    published = []
    publish = runner._mtp_async_state.publish
    def count_publish(*a, **kw):
        published.append("completion")
        return publish(*a, **kw)
    runner._mtp_async_state.publish = count_publish
    graphs = {key: id(value) for key, value in runner._dspark_verify_graphs.items()}
    plain_graph_id = id(runner.size_to_graph[3])
    expected = ((3, "missing_history"), (0, "best_score"), (0, "keep_current"),
                (3, "history_expired"), (0, "best_score"))
    for step, (length, reason) in enumerate(expected, 1):
        queued = []
        worker = worker_module.Worker.__new__(worker_module.Worker)
        worker.model_runner = runner
        worker.scheduler = SimpleNamespace(schedule_once=lambda: seqs,
            add_next_tokens=lambda tokens, logprobs: queued.append(tokens))
        worker._build_schedule_payload = lambda rows: None
        before = len(observer.records)
        rounds = [observer._states[id(seq)].round_id if id(seq) in observer._states else 0
                  for seq in seqs]
        prior_history = [observer._states[id(seq)].latest if id(seq) in observer._states else None
                         for seq in seqs]
        scratch_version = runner._dspark_confidence_scratch._version
        prior_launches, prior_publishes = len(launches), len(published)
        worker.schedule_forward()
        assert len(queued) == 1
        tokens = queued[0]
        decision = runner._dspark_verify_last_decision
        assert (decision.verify_length, decision.reason) == (length, reason)
        assert len(observer.records) == before
        if length == 0:
            assert tokens == [2, 1, 1]
            assert runner._dspark_confidence_sync_pending is None
            assert len(launches) == prior_launches and len(published) == prior_publishes
            assert runner._dspark_confidence_scratch._version == scratch_version
            assert [observer._states[id(seq)].round_id for seq in seqs] == rounds
            assert all(observer._states[id(seq)].latest is old for seq, old in zip(seqs, prior_history))
            assert all(observer._states[id(seq)].decision_step == step for seq in seqs)
            # Real ordinary step records the relay after its one-token Graph.
            assert all(runner._mtp_relay[seq.seq_id][0] == len(seq.token_ids) for seq in seqs)
        else:
            completion = runner._dspark_confidence_sync_pending[0]
            assert len(launches) == prior_launches + 1 and len(published) == prior_publishes + 1
            assert all(row.verify_length == 3 for row in completion.confidence_rows)
            assert all(row.execution_signature[5:] == ("verify_graph", 3, 12, 0)
                       for row in completion.confidence_rows)
        worker.scheduler.batch_running = deque([seqs])
        worker.scheduler.next_tokens_queue = deque([(tokens, None, None)])
        worker.scheduler.abort_ids = set()
        def commit():
            assert len(observer.records) == before
            worker.scheduler.batch_running.popleft()
            worker.scheduler.next_tokens_queue.popleft()
            for seq, emitted in zip(seqs, tokens):
                values = emitted if isinstance(emitted, list) else [emitted]
                seq.token_ids.extend(values)
                seq.computed_token_num += len(values)
                seq.to_compute_token_num, seq.to_compute_tokens = 1, [values[-1]]
            return SimpleNamespace(act_schedule_ids=[seq.seq_id for seq in seqs])
        worker.scheduler.process_output = commit
        worker._polls_frontend = lambda: True
        worker.comm = SimpleNamespace(send_output=lambda package: None)
        worker.process_output()
        assert len(observer.records) == before + (3 if length else 0)
        if length:
            assert completion._confidence_settled
            assert all(record.decision_step == step for record in list(observer.records)[-3:])
        assert runner._dspark_confidence_sync_pending is None
    assert calls == [(1, 1)] * 3 + [(1, 2)] * 3 + [(2, 1)] * 3
    assert len(launches) == len(published) == 2
    assert syncs == [(2, 1, 1)] * 3
    assert {key: id(value) for key, value in runner._dspark_verify_graphs.items()} == graphs
    assert id(runner.size_to_graph[3]) == plain_graph_id

@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
def test_dspark_verify_draft_graph_worker_switches_lengths_and_reorders(monkeypatch, mode):
    import gllm.workers.worker as worker_module
    from gllm.speculative.dspark_verify import DSparkVerifyPolicy, DSparkVerifyCost
    execution_mode = "graph" if mode == "dense" else "graph_draft"
    key = ("synthetic-profile", execution_mode, 3, "synthetic-context", 3)
    # Explicit synthetic mapping chooses L1 after history round1, then K.
    policy = DSparkVerifyPolicy(
        lambda record, age: ((.1,) * 3 if record.round_id == 1 else (1.,) * 3),
        "synthetic-predictor",
        {(key, length): DSparkVerifyCost(cost, 0.) for length, cost in ((1, 1.2), (3, 1.8))},
        key[0], 2, (1, 2), 1, 0, 0.)
    runner, original_seqs, q_seen, observer = _confidence_target_graph_runner(
        monkeypatch, mode, observed=True, policy=policy, draft_graph=True)
    runner._mtp_spec_decision = (3, True)
    runner.mtp_sampling_compatible = runner.mtp_context_compatible = lambda rows: True
    runner.mtp_begin_iter = lambda *a, **kw: None
    runner.mtp_prep_eligible = lambda rows: True
    runner.last_logprobs = None
    for seq in original_seqs:
        runner._mtp_relay[seq.seq_id] = (len(seq.token_ids) - 1, torch.zeros(2, device="cuda"))
    def prepare(rows):
        runner.input_data.seqs = list(rows)
        runner.input_data.num_decodes, runner.input_data.num_prefills = len(rows), 0
    runner.prepare_input_mtp = prepare
    for name, value in (
        ("is_dp_attn", False), ("is_last_pp_rank", True), ("is_output_rank", True),
        ("get_pp_size", 1), ("get_tp_size", 1),
    ):
        monkeypatch.setattr(worker_module, name, lambda value=value: value)
    graph_ids = tuple(id(g) for maps in (
        runner._dspark_verify_graphs, runner._dspark_draft_graphs, runner._dspark_sampled_graphs)
        for g in maps.values())
    scratch_address = runner._dspark_confidence_scratch.data_ptr()
    retained = None
    for step, (order, length) in enumerate((((0, 1, 2), 3), ((2, 0, 1), 1), ((1, 2, 0), 3)), 1):
        seqs = [original_seqs[index] for index in order]
        queued = []
        worker = worker_module.Worker.__new__(worker_module.Worker)
        worker.model_runner = runner
        worker.scheduler = SimpleNamespace(schedule_once=lambda: seqs,
            add_next_tokens=lambda tokens, logprobs: queued.append(tokens))
        worker._build_schedule_payload = lambda rows: None
        positions = [len(seq.token_ids) - 1 for seq in seqs]
        anchors = [seq.token_ids[-1] for seq in seqs]
        worker.schedule_forward()
        assert len(queued) == 1 and runner._dspark_verify_last_decision.verify_length == length
        assert runner._dspark_verify_graph_state[2] == key
        assert runner._dspark_verify_graph_mode(seqs) == execution_mode
        completion = runner._dspark_confidence_sync_pending[0]
        snapshot = completion.read_confidence()
        assert snapshot[0] == tuple(positions) and snapshot[2] == ((1, 1, 1),) * 3
        assert snapshot[1] == tuple((float(pos + anchor + 3), float(pos + 4), float(pos + 4))
                                    for pos, anchor in zip(positions, anchors))
        actual_draft = "draft_eager" if mode == "dense" else "draft_graph"
        assert all(row.execution_signature[0] == actual_draft for row in completion.confidence_rows)
        assert all(row.execution_signature[5:] == ("verify_graph", 3, 3 * (length + 1), 0)
                   for row in completion.confidence_rows)
        # Later Graph replay may overwrite scratch; detached older transport
        # and committed records must keep their request-aligned payload.
        if retained is not None:
            older, old_payload = retained
            assert older.read_confidence() == old_payload
        assert len(observer.records) == (step - 1) * 3
        _confidence_graph_commit(runner, seqs, queued[0], observer)
        records = list(observer.records)[-3:]
        assert [record.request_identity[1] for record in records] == [seq.seq_id for seq in seqs]
        for record, seq in zip(records, seqs):
            accepted = 0 if seq.seq_id == 0 else 1 if seq.seq_id == 1 else length
            assert record.accepted_drafts == accepted and record.verify_length == length
            assert record.prefix_labels == tuple(int(j < accepted) if j < length else None for j in range(3))
        retained = (completion, snapshot)
        assert runner._dspark_confidence_scratch.data_ptr() == scratch_address
        assert tuple(id(g) for maps in (
            runner._dspark_verify_graphs, runner._dspark_draft_graphs, runner._dspark_sampled_graphs)
            for g in maps.values()) == graph_ids
        if mode != "greedy":
            assert q_seen[-1][0].shape[1] == length


@pytest.mark.parametrize("top_k,expected", [(2, True), (8, True), (-1, False)])
def test_dspark_verify_draft_graph_small_vocab_keeps_logical_capture_capacity(top_k, expected):
    """Logical tie capacity must not be replaced by the physical q width."""
    runner = MtpMixin()
    runner.memory_manager = SimpleNamespace(vocab_size=8)
    seqs = [SimpleNamespace(top_k=top_k)]
    assert runner._sparse_kpad_capture > runner._SPARSE_TIE_MARGIN
    assert runner._mtp_sparse_eligible(seqs) is expected
    physical_width = min(runner._sparse_kpad_capture, runner.memory_manager.vocab_size)
    assert physical_width == runner._mtp_kpad(seqs) == 8
    # Reproduce the bad fixture directly using the unchanged production route:
    # subtracting the real tie margin makes every positive top-k ineligible.
    runner._sparse_kpad_capture = physical_width
    assert not runner._mtp_sparse_eligible(seqs)


def _overlap_length_host_state():
    from gllm.speculative.async_state import MtpAsyncBatchState
    state = MtpAsyncBatchState.__new__(MtpAsyncBatchState)
    state.k, state.batch_size, state._next_slot = 3, 2, 0
    state._busy = [False, False]
    return state


@pytest.mark.parametrize("length", [True, 0, -1, 4, 1.5])
def test_dspark_verify_overlap_length_invalid_rejects_before_slot_mutation(length):
    state = _overlap_length_host_state()
    with pytest.raises(ValueError, match="frozen Verify length"):
        state.publish(current_x1=None, drafts=None, num_accepted_drafts=None,
            next_bonus=None, next_hidden=None, producer_stream=None, verify_length=length)
    assert state._next_slot == 0 and state._busy == [False, False]


@pytest.mark.parametrize("row_lengths", [(1, 3), (True, 1), (None, 1)])
def test_dspark_verify_overlap_length_rows_must_match_launch_before_copy(row_lengths):
    state = _overlap_length_host_state()
    rows = tuple(SimpleNamespace(verify_length=length) for length in row_lengths)
    with pytest.raises(ValueError, match="frozen Verify length"):
        state.publish(current_x1=None, drafts=None, num_accepted_drafts=None,
            next_bonus=None, next_hidden=None, producer_stream=None,
            verify_length=1, confidence_rows=rows)
    assert state._next_slot == 0 and state._busy == [False, False]


def test_dspark_verify_overlap_length_requires_full_capacity_proposals():
    state = _overlap_length_host_state()
    with pytest.raises(ValueError, match="full-K"):
        state.publish(current_x1=None, drafts=torch.zeros(2, 1), num_accepted_drafts=None,
            next_bonus=None, next_hidden=None, producer_stream=None, verify_length=1)
    assert state._next_slot == 0 and state._busy == [False, False]


def _overlap_length_host_completion(*, length=1, count=2):
    host = torch.tensor([[count, 5, 11, 90, -1, -1]], dtype=torch.int64)
    waits = []
    owner = SimpleNamespace(k=3, _host=[host])
    event = SimpleNamespace(synchronize=lambda: waits.append("wait"))
    completion = MtpAsyncCompletion(owner, 0, (7,), 1, event, _verify_length=length)
    return completion, owner, waits


def test_dspark_verify_overlap_length_snapshot_is_readonly_and_independent_of_owner():
    completion, owner, waits = _overlap_length_host_completion()
    owner.k = 7  # a snapshot must not be recomputed from a reusable owner
    assert completion.verify_length == 1
    with pytest.raises(AttributeError):
        completion.verify_length = 3
    first = completion.read()
    assert first == ([2], [[11, 90]]) and waits == ["wait"]
    owner._host[0].fill_(99)
    assert completion.read() is first and completion.verify_length == 1
    assert waits == ["wait"]


@pytest.mark.parametrize("count", [0, 3, 4])
def test_dspark_verify_overlap_length_bad_count_is_not_clamped_or_cached(count):
    completion, _, waits = _overlap_length_host_completion(count=count)
    with pytest.raises(ValueError, match="frozen Verify length"):
        completion.read()
    assert completion._result is None and completion._inputs is None
    assert waits == ["wait"]


def test_dspark_verify_overlap_length_legacy_manual_record_keeps_read_contract():
    completion, _, _ = _overlap_length_host_completion(length=None, count=2)
    assert completion.verify_length is None
    assert completion.read() == ([2], [[11, 90]])


@cuda
@pytest.mark.parametrize("observed", [False, True])
def test_dspark_verify_overlap_length_two_real_slots_keep_separate_widths(monkeypatch, observed):
    from gllm.speculative.async_state import MtpAsyncBatchState
    state = MtpAsyncBatchState(max_batch_size=2, k=3, hidden_size=2,
        hidden_dtype=torch.float32, device=torch.device("cuda"),
        confidence_dtype=torch.float32 if observed else None)
    state.install((7, 9), torch.tensor([20, 30], device="cuda"),
        torch.tensor([10, 20], device="cuda"), torch.zeros(2, 2, device="cuda"))
    def publish(length, accepted):
        args = dict(current_x1=state.relay_tokens,
            drafts=torch.tensor([[11, 12, 13], [21, 22, 23]], device="cuda"),
            num_accepted_drafts=torch.tensor(accepted, device="cuda"),
            next_bonus=torch.tensor([90, 91], device="cuda"),
            next_hidden=torch.zeros(2, 2, device="cuda"),
            producer_stream=torch.cuda.current_stream(), verify_length=length)
        if observed:
            args.update(confidence_logits=torch.ones(2, 3, device="cuda"),
                confidence_positions=state.context_lens,
                confidence_rows=tuple(SimpleNamespace(
                    request_identity=("transport", seq_id, seq_id), verify_length=length)
                    for seq_id in state.seq_ids))
        # Length validation is host-only and cannot pull a device flag/value.
        originals = {name: getattr(torch.Tensor, name) for name in ("item", "cpu", "tolist")}
        def guard(original):
            def wrapped(tensor, *a, **kw):
                if tensor.is_cuda:
                    raise AssertionError("length publish read a device value")
                return original(tensor, *a, **kw)
            return wrapped
        with monkeypatch.context() as patch:
            for name, original in originals.items():
                patch.setattr(torch.Tensor, name, guard(original))
            return state.publish(**args)
    first = publish(1, [0, 1])
    second = publish(3, [1, 3])
    assert first.verify_length == 1 and second.verify_length == 3
    assert state.k == 3 and state.width == 4 and all(state._busy)
    assert first.collect() == ([1, 2], [[90], [21, 91]])
    third = publish(1, [1, 0])
    assert third.slot == first.slot
    assert first.read() == ([1, 2], [[90], [21, 91]]) and first.verify_length == 1
    assert second.collect() == ([2, 4], [[11, 90], [21, 22, 23, 91]])
    assert third.collect() == ([2, 1], [[11, 90], [91]])
    assert not any(state._busy)
    if observed:
        assert first.generation != third.generation
        assert first.read_confidence()[2] == ((11, 12, 13), (21, 22, 23))
        assert all(row.verify_length == 3 for row in second.confidence_rows)
    else:
        assert first.read_confidence() is None and state._confidence_device is None


@cuda
def test_dspark_verify_overlap_length_gpu_count_over_prefix_is_rejected_after_event():
    from gllm.speculative.async_state import MtpAsyncBatchState
    state = MtpAsyncBatchState(max_batch_size=1, k=3, hidden_size=2,
        hidden_dtype=torch.float32, device=torch.device("cuda"))
    state.install((7,), torch.tensor([20], device="cuda"),
        torch.tensor([10], device="cuda"), torch.zeros(1, 2, device="cuda"))
    # The physical K buffer can hold A=2, but this launch verified only L=1.
    completion = state.publish(current_x1=state.relay_tokens,
        drafts=torch.tensor([[11, 12, 13]], device="cuda"),
        num_accepted_drafts=torch.tensor([2], device="cuda"),
        next_bonus=torch.tensor([90], device="cuda"),
        next_hidden=torch.zeros(1, 2, device="cuda"),
        producer_stream=torch.cuda.current_stream(), verify_length=1)
    with pytest.raises(ValueError, match="frozen Verify length"):
        completion.read()
    assert completion._result is None and state._busy[completion.slot]
    state._release(completion.slot)


@pytest.mark.parametrize("length,expected", [(1, 1), (3, 3), (None, 7)])
def test_dspark_verify_overlap_length_finalize_metrics_use_launch_snapshot(length, expected):
    runner = MtpMixin()
    runner.speculative_num_draft_tokens = 7
    runner.sampler = SimpleNamespace(_structured=None)
    metrics = []
    runner._record_mtp_metrics = lambda *args: metrics.append(args)
    tokens = [[11, 90]]
    completion = SimpleNamespace(confidence_rows=(), seq_ids=(7,), verify_length=length,
        collect=lambda: ([2], tokens), owner=SimpleNamespace())
    assert runner.finalize_mtp_async(completion, [SimpleNamespace(seq_id=7)],
                                     materialize_state=False) is tokens
    assert metrics == [(1, expected, [1])]


def _overlap_placeholder_worker(monkeypatch, *, length, chaining=None, missing=False):
    from collections import deque
    from contextlib import nullcontext
    import gllm.workers.overlap as module
    trace = []
    seqs = [SimpleNamespace(seq_id=7)]
    completion = SimpleNamespace() if missing else SimpleNamespace(verify_length=length)
    completion.read = lambda: pytest.fail("Worker read GPU acceptance before reserving")
    runner = SimpleNamespace(speculative_num_draft_tokens=7,
        forward_stream=SimpleNamespace(wait_stream=lambda other: trace.append("wait")),
        mtp_async_can_chain=lambda rows: chaining,
        mtp_async_remap=lambda rows: trace.append("remap"))
    worker = module.OverlapWorker.__new__(module.OverlapWorker)
    worker.model_runner = runner
    previous = module._PendingMtpBatch(SimpleNamespace(verify_length=3), seqs, seqs,
                                       verify_length=3) if chaining is not None else None
    worker._mtp_pending = deque([] if previous is None else [previous])
    def drain():
        trace.append("drain")
        worker._mtp_pending.clear()
    worker._drain_mtp_pending = drain
    worker._filter_prefetched_freed = lambda rows: rows
    worker._build_prefetched_input = lambda: trace.append("prefetch")
    def launch(batch, *, asynchronous):
        assert asynchronous
        trace.append("launch")
        return completion, None, None
    worker._launch_mtp_step = launch
    def collect(pending, *, materialize_state, defer_frees_to):
        assert pending is previous and not materialize_state
        assert trace.index("launch") < len(trace)
        trace.append("collect")
        # The launched completion/runner are intentionally mutable test doubles.
        # A late read would reserve the wrong width after this callback.
        completion.verify_length = 99
        runner.speculative_num_draft_tokens = 99
        defer_frees_to.append("retired-owner")
    worker._collect_mtp_batch = collect
    def reserve(*, decode_rows, width):
        assert decode_rows == 1
        trace.append(("reserve", width))
        return ("deferred", width)
    worker.scheduler = SimpleNamespace(process_mtp_output_deferred=reserve)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "default")
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    batch = module._MtpBatch(seqs, seqs, [])
    return worker, batch, previous, trace


@pytest.mark.parametrize("length,expected", [(1, 2), (3, 4), (None, 8)])
@pytest.mark.parametrize("chaining", [None, True, False])
def test_dspark_verify_overlap_placeholder_worker_freezes_width_before_collect(
        monkeypatch, length, expected, chaining):
    worker, batch, previous, trace = _overlap_placeholder_worker(
        monkeypatch, length=length, chaining=chaining)
    worker._launch_mtp_async_batch(batch)
    current = worker._mtp_pending[-1]
    assert current.verify_length == expected - 1 and current.deferred == ("deferred", expected)
    if chaining is True:
        assert trace == ["wait", "remap", "launch", "collect", ("reserve", expected), "prefetch"]
        assert current.release_after == ["retired-owner"]
        assert len(worker._mtp_pending) == 1
    elif chaining is False:
        assert trace == ["drain", "wait", "launch", ("reserve", expected), "prefetch"]
    else:
        assert trace == ["wait", "launch", ("reserve", expected), "prefetch"]


@pytest.mark.parametrize("length", [True, 0, -1, 8])
def test_dspark_verify_overlap_placeholder_invalid_width_does_not_collect_previous(monkeypatch, length):
    worker, batch, previous, trace = _overlap_placeholder_worker(
        monkeypatch, length=length, chaining=True)
    with pytest.raises(ValueError, match="positive frozen Verify length"):
        worker._launch_mtp_async_batch(batch)
    assert trace == ["wait", "remap", "launch"]
    assert list(worker._mtp_pending) == [previous]


def test_dspark_verify_overlap_placeholder_legacy_completion_keeps_fixed_width(monkeypatch):
    worker, batch, _, trace = _overlap_placeholder_worker(
        monkeypatch, length=None, missing=True)
    worker._launch_mtp_async_batch(batch)
    assert worker._mtp_pending[-1].verify_length == 7
    assert ("reserve", 8) in trace

def _explicit_overlap_launch_runner(monkeypatch):
    runner, seqs, trace = _observed_graph_guard_runner(monkeypatch)
    runner.config.overlap_scheduling = True
    state = SimpleNamespace(k=3, _busy=[False, False], seq_ids=(), _next_slot=0)
    state.matches = lambda ids: tuple(ids) == state.seq_ids
    runner._mtp_async_state = state
    runner._mtp_gpu_prep, runner._mtp_gpu_prep_on = object(), True
    runner._dspark_confidence_scratch = torch.zeros(3, 3)
    runner._dspark_draft_confidence_out = runner._dspark_confidence_scratch
    runner._dspark_draft_graphs = {3: object()}
    return runner, seqs, trace


@pytest.mark.parametrize("invalid", [
    "zero", "boolean", "too_wide", "synchronous", "busy", "installed", "gpu_anchor",
    "observer", "sink", "unfrozen", "unregistered", "missing_graph", "structured",
    "duplicate", "policy", "anchor_count", "gpu_prep", "scratch_alias",
])
def test_dspark_verify_overlap_launch_rejects_unsupported_before_decode(monkeypatch, invalid):
    runner, seqs, trace = _explicit_overlap_launch_runner(monkeypatch)
    length, anchors = 1, [5] * 3
    if invalid == "zero":
        length = 0
    elif invalid == "boolean":
        length = True
    elif invalid == "too_wide":
        length = 4
    elif invalid == "synchronous":
        runner.config.overlap_scheduling = False
    elif invalid == "busy":
        runner._mtp_async_state._busy[0] = True
    elif invalid == "installed":
        runner._mtp_async_state.seq_ids = (0, 1, 2)
    elif invalid == "gpu_anchor":
        anchors = torch.tensor(anchors)
    elif invalid == "observer":
        runner._dspark_confidence_observer = None
    elif invalid == "sink":
        runner._dspark_confidence_startup_observer = object()
    elif invalid == "unfrozen":
        runner._dspark_verify_graph_lengths_frozen = False
    elif invalid == "unregistered":
        runner._dspark_verify_startup_lengths = (3,)
    elif invalid == "missing_graph":
        runner._dspark_verify_graphs.pop((3, 1))
    elif invalid == "structured":
        seqs[0].structured_output = object()
    elif invalid == "duplicate":
        runner.input_data.seqs = [seqs[0]] * 3
    elif invalid == "policy":
        runner._dspark_verify_graph_config = object()
    elif invalid == "anchor_count":
        anchors = [5]
    elif invalid == "gpu_prep":
        runner._mtp_gpu_prep_on = False
    else:
        runner._dspark_draft_confidence_out = runner._dspark_confidence_scratch.clone()
    runner._mtp_decode = lambda *a, **kw: pytest.fail("unsupported overlap entered Draft")
    with pytest.raises(ValueError):
        runner._dspark_decode_async_prefix(None, anchors, verify_length=length)
    assert runner._mtp_async_publish is False
    assert not getattr(runner, "_dspark_verify_async_prefix", False)
    assert trace["draft_calls"] == 0


@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("failure", [None, "decode", "result"])
def test_dspark_verify_overlap_launch_scope_returns_without_collect(monkeypatch, length, failure):
    runner, _, _ = _explicit_overlap_launch_runner(monkeypatch)
    class Completion:
        def collect(self):
            pytest.fail("launch must not collect")
        def publish_confidence(self, **kwargs):
            pytest.fail("launch must not publish history")
    monkeypatch.setattr(mtp_module, "MtpAsyncCompletion", Completion)
    completion = Completion()
    def decode(hidden, anchors, *, verify_length):
        assert verify_length == length
        assert runner._mtp_async_publish and runner._dspark_verify_async_prefix
        if failure == "decode":
            raise RuntimeError("injected launch failure")
        return [] if failure == "result" else completion
    runner._mtp_decode = decode
    if failure:
        with pytest.raises(RuntimeError):
            runner._dspark_decode_async_prefix(None, [5] * 3, verify_length=length)
    else:
        assert runner._dspark_decode_async_prefix(None, [5] * 3, verify_length=length) is completion
    assert runner._mtp_async_publish is False and runner._dspark_verify_async_prefix is False


def test_dspark_verify_overlap_launch_shapes_accept_prepared_startup(monkeypatch):
    runner, _, _ = _explicit_overlap_launch_runner(monkeypatch)
    runner._dspark_verify_graph_lengths_frozen = False
    runner._dspark_verify_graphs, runner._verify_size_to_graph = {}, {}
    runner._mtp_async_state._confidence_device = object()
    runner.memory_manager.segment = None
    monkeypatch.setattr(type(runner), "_dspark_verify_graph_lengths_factory",
                        staticmethod(lambda owner: (1, 3)))
    runner._init_dspark_verify_graph_lengths()
    assert runner._dspark_verify_startup_lengths == (1, 3)
    assert runner._dspark_verify_capture_memory == []


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
@pytest.mark.parametrize("first_length", [1, 3])
def test_dspark_verify_overlap_launch_real_graph_completion_and_normal_commit(
        monkeypatch, mode, first_length):
    from gllm.workers.overlap import OverlapWorker, _PendingMtpBatch
    runner, seqs, _, observer = _confidence_target_graph_runner(
        monkeypatch, mode, observed=True, draft_graph=True, overlap=True)
    graph_ids = tuple(id(g) for maps in (
        runner._dspark_verify_graphs, runner._dspark_draft_graphs, runner._dspark_sampled_graphs)
        for g in maps.values())
    for round_id, length in enumerate((first_length, 4 - first_length), 1):
        runner.input_data.seqs = seqs
        runner.input_data.num_decodes, runner.input_data.num_prefills = 3, 0
        before = len(observer.records)
        completion = runner._dspark_decode_async_prefix(
            torch.zeros(3, 2, device="cuda"), [seq.token_ids[-1] for seq in seqs],
            verify_length=length)
        assert completion.verify_length == length and not completion._confidence_finalize_started
        assert not runner._mtp_async_publish and not runner._dspark_verify_async_prefix
        assert len(observer.records) == before and any(runner._mtp_async_state._busy)
        with pytest.raises(ValueError, match="settled"):
            runner._dspark_decode_async_prefix(
                torch.zeros(3, 2, device="cuda"), [seq.token_ids[-1] for seq in seqs],
                verify_length=length)
        assert all(row.verify_length == length for row in completion.confidence_rows)
        assert all(row.execution_signature[5:] == ("verify_graph", 3, 3 * (length + 1), 0)
                   for row in completion.confidence_rows)
        # Use the existing normal Overlap collection boundary. Scheduler/IPC
        # are injected; no launch-current/GPU successor chaining is exercised.
        deferred = [SimpleNamespace(batch_idx=i, seq=seq, placeholder_width=length + 1)
                    for i, seq in enumerate(seqs)]
        pending = _PendingMtpBatch(completion, seqs, seqs, deferred=deferred,
                                   verify_length=length)
        worker = OverlapWorker.__new__(OverlapWorker)
        worker.model_runner = runner
        commits = []
        def commit(rows, tokens, *, defer_frees):
            assert rows is deferred and len(observer.records) == before
            commits.append(tokens)
            for seq, emitted in zip(seqs, tokens):
                seq.token_ids.extend(emitted)
                seq.computed_token_num += len(emitted)
                seq.to_compute_token_num, seq.to_compute_tokens = 1, [emitted[-1]]
            return SimpleNamespace(act_schedule_ids=[seq.seq_id for seq in seqs])
        worker.scheduler = SimpleNamespace(process_mtp_output_finalize=commit, abort_ids=set())
        worker._polls_frontend = lambda: True
        worker.comm = SimpleNamespace(send_output=lambda package: None)
        worker._collect_mtp_batch(pending, materialize_state=True)
        assert len(commits) == 1 and completion._confidence_settled
        assert completion._confidence_finalize_finished
        assert len(observer.records) == before + 3
        assert runner._mtp_async_state.k == 3 and runner._mtp_async_state.seq_ids == ()
        assert not any(runner._mtp_async_state._busy)
        for record, accepted in zip(list(observer.records)[-3:], [0, 1, length]):
            assert record.round_id == round_id and record.verify_length == length
            assert record.accepted_drafts == accepted
            assert record.prefix_labels == tuple(int(j < accepted) if j < length else None for j in range(3))
        assert tuple(id(g) for maps in (
            runner._dspark_verify_graphs, runner._dspark_draft_graphs, runner._dspark_sampled_graphs)
            for g in maps.values()) == graph_ids


def _explicit_overlap_chain_runner(monkeypatch):
    runner, seqs, trace = _explicit_overlap_launch_runner(monkeypatch)
    state = runner._mtp_async_state
    state.seq_ids = tuple(seq.seq_id for seq in seqs)
    state._busy, state._next_slot = [True, False], 1
    state.can_remap = lambda ids: bool(ids) and len(set(ids)) == len(ids) and set(ids) <= set(state.seq_ids)
    state.relay_tokens = torch.ones(3, dtype=torch.int64)
    state.relay_hidden = torch.zeros(3, 2)
    runner._mtp_can_sample = False
    return runner, seqs, state, trace


@pytest.mark.parametrize("invalid", [
    "unremapped", "two_busy", "next_busy", "token_copy", "hidden_copy",
    "token_shape", "token_dtype", "hidden_shape", "hidden_dtype",
    "missing_target", "other_bucket", "missing_draft", "gpu_prep", "dense",
])
def test_dspark_verify_overlap_chain_rejects_before_launch(monkeypatch, invalid):
    runner, seqs, state, trace = _explicit_overlap_chain_runner(monkeypatch)
    anchors, hidden = state.relay_tokens, state.relay_hidden
    if invalid == "unremapped":
        state.seq_ids = tuple(reversed(state.seq_ids))
    elif invalid == "two_busy":
        state._busy = [True, True]
    elif invalid == "next_busy":
        state._next_slot = 0
    elif invalid == "token_copy":
        anchors = anchors.clone()
    elif invalid == "hidden_copy":
        hidden = hidden.clone()
    elif invalid == "token_shape":
        anchors = anchors[:, None]
    elif invalid == "token_dtype":
        anchors = anchors.float()
    elif invalid == "hidden_shape":
        hidden = hidden[:, :1]
    elif invalid == "hidden_dtype":
        hidden = hidden.double()
    elif invalid == "missing_target":
        runner._dspark_verify_graphs.pop((3, 1))
    elif invalid == "other_bucket":
        runner._dspark_verify_graphs[(4, 1)] = runner._dspark_verify_graphs.pop((3, 1))
    elif invalid == "missing_draft":
        runner._dspark_draft_graphs = {}
    elif invalid == "gpu_prep":
        runner._mtp_gpu_prep_on = False
    else:
        runner._mtp_can_sample = True
        for seq in seqs:
            seq.temperature, seq.top_k = 1., -1
    runner._mtp_decode = lambda *a, **kw: pytest.fail("invalid successor launched")
    with pytest.raises(ValueError):
        runner._dspark_decode_async_prefix(hidden, anchors, verify_length=1)
    assert state._busy == ([True, True] if invalid == "two_busy" else [True, False])
    assert runner._mtp_async_publish is False
    assert not getattr(runner, "_dspark_verify_async_prefix", False)


@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_dspark_verify_overlap_chain_scope_keeps_predecessor_owned(monkeypatch, length, pending, failure):
    runner, seqs, state, _ = _explicit_overlap_chain_runner(monkeypatch)
    state._busy = [pending, False]
    class Completion:
        pass
    monkeypatch.setattr(mtp_module, "MtpAsyncCompletion", Completion)
    result = Completion()
    def decode(hidden, anchors, *, verify_length):
        assert hidden is state.relay_hidden and anchors is state.relay_tokens
        assert verify_length == length and state._busy == [pending, False]
        assert runner._mtp_async_publish and runner._dspark_verify_async_prefix
        if failure:
            raise RuntimeError("injected successor")
        return result
    runner._mtp_decode = decode
    if failure:
        with pytest.raises(RuntimeError, match="injected successor"):
            runner._dspark_decode_async_prefix(
                state.relay_hidden, state.relay_tokens, verify_length=length)
    else:
        assert runner._dspark_decode_async_prefix(
            state.relay_hidden, state.relay_tokens, verify_length=length) is result
    assert state._busy == [pending, False] and state.seq_ids == tuple(s.seq_id for s in seqs)
    assert not runner._mtp_async_publish and not runner._dspark_verify_async_prefix


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse"])
@pytest.mark.parametrize("first_length", [1, 3])
def test_dspark_verify_overlap_chain_real_gpu_metadata_and_two_slots(monkeypatch, mode, first_length):
    """Real GPU prep, Draft/Target Graphs and accept; synthetic Target/KV.

    Launch two different L values before collecting the first. Reorder the
    live GPU cohort while the predecessor's immutable slot remains owned.
    No real GDN recurrence, Worker automatic selection or Scheduler is used.
    """
    from gllm.runtime.input_kernels import RowField
    runner, seqs, _, observer = _confidence_target_graph_runner(
        monkeypatch, mode, observed=True, draft_graph=True, overlap=True, gpu_target=True)
    state, data = runner._mtp_async_state, runner.input_data
    graphs = tuple(id(g) for maps in (runner._dspark_verify_graphs,
        runner._dspark_draft_graphs, runner._dspark_sampled_graphs) for g in maps.values())
    runner.prepare_input_mtp(seqs)
    first = runner._dspark_decode_async_prefix(
        torch.zeros(3, 2, device="cuda"), [5] * 3, verify_length=first_length)
    # Optimistic placeholders and host resume columns deliberately disagree
    # with the predecessor's authoritative GPU fields.
    for seq in seqs:
        seq.token_ids.extend([0] * (first_length + 1))
        seq.ssm_num_accepted = 4
    rows = [seqs[2], seqs[0], seqs[1]]
    assert runner._dspark_async_prefix_can_chain(rows, verify_length=4 - first_length)
    assert runner.mtp_async_remap(rows)
    runner.prepare_input_mtp(rows)
    expected_ctx = state.context_lens[:3].clone()
    expected_anchor = state.relay_tokens[:3].clone()
    expected_resume = state.resume_num_accepted[:3].clone()
    originals = {name: getattr(torch.Tensor, name) for name in ("cpu", "item", "tolist")}
    def guarded(original):
        def call(tensor, *args, **kwargs):
            if tensor.is_cuda:
                raise AssertionError("successor read GPU state on the host")
            return original(tensor, *args, **kwargs)
        return call
    with monkeypatch.context() as launch:
        for name, original in originals.items():
            launch.setattr(torch.Tensor, name, guarded(original))
        launch.setattr(torch.cuda, "synchronize", lambda *a, **kw: pytest.fail("successor drained"))
        second = runner._dspark_decode_async_prefix(
            state.relay_hidden[:3], state.relay_tokens[:3], verify_length=4 - first_length)
    assert state._busy == [True, True] and first.slot != second.slot
    assert not observer.records
    assert first.verify_length == first_length and second.verify_length == 4 - first_length
    # Each launch starts with the Worker's batch bookkeeping. Verify leaves
    # InputData in a verify layout (zero ordinary Decode rows); failing to
    # prepare again would test the wrong guard instead of ring ownership.
    assert data.num_decodes == 0 and data.num_mtp_verify_rows == 3
    runner.prepare_input_mtp(rows)
    assert data.num_decodes == 3 and data.num_mtp_verify_rows == 0
    next_slot = state._next_slot
    with monkeypatch.context() as retry:
        retry.setattr(runner, "_mtp_decode", lambda *a, **kw: pytest.fail(
            "third launch entered Draft with both slots owned"))
        with pytest.raises(ValueError, match="successor"):
            runner._dspark_decode_async_prefix(
                state.relay_hidden[:3], state.relay_tokens[:3], verify_length=1)
    assert state._busy == [True, True] and state._next_slot == next_slot
    length = second.verify_length
    torch.testing.assert_close(runner._mtp_gpu_prep.ctx_gpu(3), expected_ctx, atol=0, rtol=0)
    torch.testing.assert_close(runner._mtp_gpu_prep.x1_gpu(3), expected_anchor, atol=0, rtol=0)
    torch.testing.assert_close(runner._mtp_gpu_prep._d_rows[:3, RowField.NUM_ACCEPTED], expected_resume, atol=0, rtol=0)
    assert data.positions[:3 * (length + 1)].tolist() == [
        ctx + j for ctx in expected_ctx.tolist() for j in range(length + 1)]
    assert data.tokens[:3 * (length + 1)].reshape(3, length + 1)[:, 0].tolist() == expected_anchor.tolist()
    assert data.ssm_num_accepted[:3].tolist() == expected_resume.tolist()
    assert data.ssm_block_table_2d[:3].tolist() == [seq.ssm_block_table for seq in rows]
    expected_slots = [seq.page_table[(ctx+j)//16]*16 + (ctx+j)%16
                      for seq, ctx in zip(rows, expected_ctx.tolist()) for j in range(length+1)]
    assert data.slot_mapping[:len(expected_slots)].tolist() == expected_slots
    assert first.read_confidence()[0] == (1, 4, 8)
    assert second.read_confidence()[0] == tuple(expected_ctx.tolist())
    assert first.confidence_rows[0].round_id == second.confidence_rows[0].round_id - 1
    for completion, owners in ((first, seqs), (second, rows)):
        tokens = runner.finalize_mtp_async(completion, owners, materialize_state=False)
        assert [len(row) for row in tokens] == [
            1 + min(seq.seq_id, completion.verify_length) if seq.seq_id < 2
            else completion.verify_length + 1 for seq in owners]
        # Completion collection alone is not normal Scheduler/IPC commit.
        assert not observer.records
        completion.discard_confidence()
    assert state._busy == [False, False]
    assert state.seq_ids == tuple(seq.seq_id for seq in rows)
    assert tuple(id(g) for maps in (runner._dspark_verify_graphs,
        runner._dspark_draft_graphs, runner._dspark_sampled_graphs) for g in maps.values()) == graphs

def test_dspark_verify_overlap_chain_prepares_decode_layout_before_full_ring_guard(monkeypatch):
    """Follow actual Worker bookkeeping after the preceding Verify layout."""
    from gllm.runtime.forward_metadata import ForwardMetadataPlan
    runner, seqs, state, _ = _explicit_overlap_chain_runner(monkeypatch)
    state._busy = [True, True]
    data = runner.input_data
    data.num_decodes, data.num_mtp_verify_rows = 0, len(seqs)
    data.forward_metadata_plan = ForwardMetadataPlan.uniform_gpu(
        num_rows=len(seqs), qlen=2, is_mtp_verify=True)
    runner._mtp_decode = lambda *a, **kw: pytest.fail("full ring entered Draft")
    with pytest.raises(ValueError, match="settled"):
        runner._dspark_decode_async_prefix(
            state.relay_hidden, state.relay_tokens, verify_length=1)
    # This CPU fixture replaces only the InputData setter; the preparation
    # method and its deferred metadata plan are the actual package methods.
    data.install_forward_metadata_plan = lambda plan: setattr(data, "forward_metadata_plan", plan)
    runner.prepare_input_mtp(seqs)
    assert data.seqs is seqs and data.num_decodes == len(seqs)
    assert data.num_mtp_verify_rows == 0 and data.num_prefills == 0
    assert data.forward_metadata_plan == ForwardMetadataPlan.deferred_mtp(len(seqs))
    with pytest.raises(ValueError, match="successor"):
        runner._dspark_decode_async_prefix(
            state.relay_hidden, state.relay_tokens, verify_length=1)
    assert state._busy == [True, True] and state._next_slot == 1
    assert not runner._mtp_async_publish and not getattr(runner, "_dspark_verify_async_prefix", False)

@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("length", [1, 3])
def test_dspark_verify_overlap_worker_runner_prepares_and_uses_original_relay(monkeypatch, gpu, length):
    runner, seqs, state, _ = _explicit_overlap_chain_runner(monkeypatch)
    if not gpu:
        state.seq_ids, state._busy = (), [False, False]
    runner._mtp_relay = {seq.seq_id: (len(seq.token_ids) - 1, torch.zeros(2)) for seq in seqs}
    runner.mtp_prep_eligible = lambda rows: rows is seqs
    data = runner.input_data
    data.num_decodes = 0  # preceding Verify layout
    data.install_forward_metadata_plan = lambda plan: setattr(data, "forward_metadata_plan", plan)
    calls, result = [], object()
    def decode(hidden, anchors, *, verify_length):
        assert data.num_decodes == len(seqs) and data.num_mtp_verify_rows == 0
        assert verify_length == length and runner._last_logprobs is None
        if gpu:
            assert hidden.data_ptr() == state.relay_hidden.data_ptr()
            assert anchors.data_ptr() == state.relay_tokens.data_ptr()
        else:
            assert anchors == [seq.token_ids[-1] for seq in seqs]
            assert hidden.shape == (3, 2)
        calls.append("decode")
        return result
    runner._dspark_decode_async_prefix = decode
    assert runner._dspark_step_async_prefix(seqs, verify_length=length) is result
    assert calls == ["decode"]


@pytest.mark.parametrize("invalid", ["zero", "boolean", "unsupported", "prefill", "ineligible", "empty"])
def test_dspark_verify_overlap_worker_runner_rejects_before_prepare(monkeypatch, invalid):
    runner, seqs, state, _ = _explicit_overlap_chain_runner(monkeypatch)
    length = 1
    if invalid == "zero":
        length = 0
    elif invalid == "boolean":
        length = True
    elif invalid == "unsupported":
        length = 2
    elif invalid == "prefill":
        seqs[0].computed_prompt = False
    elif invalid == "empty":
        seqs = []
    runner.mtp_prep_eligible = lambda rows: invalid != "ineligible"
    runner.prepare_input_mtp = lambda *a: pytest.fail("invalid explicit batch prepared")
    runner._dspark_decode_async_prefix = lambda *a, **kw: pytest.fail("invalid batch launched")
    with pytest.raises(ValueError, match="eligible positive-L"):
        runner._dspark_step_async_prefix(seqs, verify_length=length)
    assert state._busy == [True, False]


@pytest.mark.parametrize("length", [None, 1, 3])
def test_dspark_verify_overlap_worker_step_routes_without_default_policy_work(monkeypatch, length):
    from contextlib import nullcontext
    from gllm.workers.overlap import OverlapWorker, _MtpBatch
    trace = []
    runner = SimpleNamespace(speculative_num_draft_tokens=3,
        forward_stream=SimpleNamespace(wait_stream=lambda stream: trace.append("wait")))
    runner.prepare_input_mtp = lambda rows: trace.append("prepare")
    result = object()
    def fixed():
        trace.append("fixed")
        return result
    def explicit(rows, *, verify_length):
        assert verify_length == length
        trace.append("explicit")
        return result
    runner.step_once_mtp_async, runner._dspark_step_async_prefix = fixed, explicit
    worker = OverlapWorker.__new__(OverlapWorker)
    worker.model_runner = runner
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "default")
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    rows = [SimpleNamespace(seq_id=7)]
    actual, default, forward = worker._launch_mtp_step(
        _MtpBatch(rows, rows, []), asynchronous=True, verify_length=length)
    assert actual is result and default == "default" and forward is runner.forward_stream
    assert trace == (["wait", "prepare", "fixed"] if length is None else ["wait", "explicit"])


@pytest.mark.parametrize("invalid", ["zero", "boolean", "unsupported", "mixed", "empty", "synchronous"])
def test_dspark_verify_overlap_worker_step_rejects_before_stream(monkeypatch, invalid):
    from gllm.workers.overlap import OverlapWorker, _MtpBatch
    worker = OverlapWorker.__new__(OverlapWorker)
    worker.model_runner = SimpleNamespace(speculative_num_draft_tokens=3)
    rows = [SimpleNamespace(seq_id=7)]
    length = {"zero": 0, "boolean": True, "unsupported": 2}.get(invalid, 1)
    batch = _MtpBatch(rows, rows, rows if invalid == "mixed" else [])
    if invalid == "empty":
        batch = _MtpBatch([], [], [])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: pytest.fail("invalid route entered stream"))
    with pytest.raises(ValueError, match="pure asynchronous"):
        worker._launch_mtp_step(batch, asynchronous=invalid != "synchronous", verify_length=length)


@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("chaining", [None, True, False])
def test_dspark_verify_overlap_worker_batch_keeps_selected_length_and_cadence(monkeypatch, length, chaining):
    worker, batch, previous, trace = _overlap_placeholder_worker(
        monkeypatch, length=length, chaining=chaining)
    runner = worker.model_runner
    def can_chain(rows, *, verify_length):
        assert rows is batch.decode and verify_length == length
        trace.append("length_gate")
        return chaining
    runner._dspark_async_prefix_can_chain = can_chain
    completion = SimpleNamespace(verify_length=length)
    def launch(rows, *, asynchronous, verify_length):
        assert asynchronous and verify_length == length
        trace.append("launch")
        return completion, None, None
    worker._launch_mtp_step = launch
    worker._launch_mtp_async_batch(batch, verify_length=length)
    pending = worker._mtp_pending[0]
    assert pending.verify_length == length and pending.deferred == ("deferred", 1 + length)
    assert trace.index("launch") < trace.index(("reserve", 1 + length))
    if chaining is True:
        assert trace.index("remap") < trace.index("launch") < trace.index("collect")
        assert "drain" not in trace and pending.release_after == ["retired-owner"]
    elif chaining is False:
        assert trace.index("drain") < trace.index("launch") and "collect" not in trace
    else:
        assert "length_gate" not in trace and "drain" not in trace


def test_dspark_verify_overlap_worker_batch_rejects_wrong_completion_before_collect(monkeypatch):
    worker, batch, previous, trace = _overlap_placeholder_worker(
        monkeypatch, length=3, chaining=True)
    worker.model_runner._dspark_async_prefix_can_chain = lambda *a, **kw: True
    worker._launch_mtp_step = lambda *a, **kw: (SimpleNamespace(verify_length=3), None, None)
    with pytest.raises(ValueError, match="frozen Verify length"):
        worker._launch_mtp_async_batch(batch, verify_length=1)
    assert worker._mtp_pending[0] is previous and "collect" not in trace
    assert not any(isinstance(item, tuple) and item[0] == "reserve" for item in trace)


def _overlap_worker_graph_case(monkeypatch, mode, first_length, *, automatic=False, lag_supported=True):
    """Actual Worker/MtpMixin/graphs/ring; controlled Scheduler and Target body."""
    from collections import deque
    from gllm.workers.overlap import OverlapWorker, _MtpBatch
    config, predictions = None, []
    if automatic:
        from gllm.speculative.dspark_verify import (
            DSparkVerifyOverlapConfig, DSparkVerifyPolicy, DSparkVerifyCost)
        def predict(record, age):
            predictions.append((record.decision_step, age))
            return (.5, .5, .5)  # explicit synthetic predictor
        costs = {}
        for cadence in ("start", "chain", "drain"):
            key = ("synthetic-overlap", "overlap_graph_draft_" + cadence, 3, "synthetic-context", 3)
            costs.update({(key, length): DSparkVerifyCost(value, 0.)
                          for length, value in ((1, 1.), (3, 2.))})
        config = DSparkVerifyOverlapConfig(DSparkVerifyPolicy(
            predict, "synthetic-predictor", costs, "synthetic-overlap",
            2, (1, 2) if lag_supported else (1,), 1, 0, 0.),
            lambda rows: "synthetic-context")
    runner, seqs, _, observer = _confidence_target_graph_runner(
        monkeypatch, mode, observed=True, draft_graph=True, overlap=True, gpu_target=True,
        overlap_policy=config)
    monkeypatch.setattr(mtp_module, "is_dp_attn", lambda: False)
    monkeypatch.setattr(mtp_module, "is_last_pp_rank", lambda: True)
    runner._mtp_spec_decision, runner.model_max_length = (3, True), 64
    runner._mtp_relay = {seq.seq_id: (len(seq.token_ids) - 1, torch.zeros(2, device="cuda"))
                         for seq in seqs}
    runner.forward_stream = torch.cuda.Stream()
    worker = OverlapWorker.__new__(OverlapWorker)
    worker.model_runner, worker._mtp_pending = runner, deque()
    trace, current, widths = [], [], []
    initial = {seq.seq_id: len(seq.token_ids) for seq in seqs}
    emitted = {seq.seq_id: [] for seq in seqs}
    def reserve(*, decode_rows, width):
        assert decode_rows == len(current) == 3
        trace.append(("reserve", width))
        widths.append(width)
        result = []
        for i, seq in enumerate(current):
            start = len(seq.token_ids)
            seq.token_ids.extend([-1] * width)
            seq.computed_token_num += width
            result.append(SimpleNamespace(batch_idx=i, seq=seq, start=start, placeholder_width=width))
        return result
    def commit(deferred, tokens, *, defer_frees):
        trace.append("commit")
        for item, row in zip(deferred, tokens):
            seq = item.seq
            assert seq.token_ids[item.start:item.start + item.placeholder_width] == [-1] * item.placeholder_width
            seq.token_ids[item.start:item.start + item.placeholder_width] = row
            seq.computed_token_num += len(row) - item.placeholder_width
            emitted[seq.seq_id].extend(row)
        return SimpleNamespace(act_schedule_ids=[item.seq.seq_id for item in deferred])
    worker.scheduler = SimpleNamespace(
        process_mtp_output_deferred=reserve, process_mtp_output_finalize=commit, abort_ids=set())
    worker._polls_frontend = lambda: True
    worker.comm = SimpleNamespace(send_output=lambda package: trace.append("ipc"))
    worker._build_prefetched_input = lambda: trace.append("prefetch")
    original_launch = worker._launch_mtp_step
    original_collect = worker._collect_mtp_batch
    def launch(*args, **kwargs):
        trace.append("launch")
        return original_launch(*args, **kwargs)
    def collect(*args, **kwargs):
        trace.append("collect")
        return original_collect(*args, **kwargs)
    worker._launch_mtp_step, worker._collect_mtp_batch = launch, collect
    graphs = tuple(id(g) for maps in (runner._dspark_verify_graphs,
        runner._dspark_draft_graphs, runner._dspark_sampled_graphs) for g in maps.values())
    completions = []
    lengths = (3, 3, 1 if lag_supported else 3) if automatic else (
        first_length, 4 - first_length, first_length)
    decisions = []
    for turn, (length, order) in enumerate(zip(lengths, ((0, 1, 2), (2, 0, 1), (1, 2, 0)))):
        current[:] = [seqs[i] for i in order]
        offset = len(trace)
        worker._launch_mtp_async_batch(_MtpBatch(list(current), list(current), []),
            **({} if automatic else {"verify_length": length}))
        if automatic:
            decisions.append(runner._dspark_verify_overlap_last_decision)
            assert decisions[-1].verify_length == length
        pending = worker._mtp_pending[0]
        completions.append(pending.completion)
        assert pending.verify_length == pending.completion.verify_length == length
        assert len(observer.records) == 3 * turn
        assert sum(runner._mtp_async_state._busy) == 1
        recent = trace[offset:]
        if turn:
            assert recent.index("launch") < recent.index("collect") < recent.index("commit")
            assert recent.index("commit") < recent.index(("reserve", length + 1))
        else:
            assert "collect" not in recent
    assert widths == [length + 1 for length in lengths]
    assert completions[0].slot == completions[2].slot != completions[1].slot
    worker._drain_mtp_pending()  # the original final idle boundary, not per-L drain
    assert not worker._mtp_pending and not any(runner._mtp_async_state._busy)
    assert runner._mtp_async_state.seq_ids == () and len(observer.records) == 9
    assert [record.verify_length for record in observer.records] == [
        length for length in lengths for _ in range(3)]
    for seq in seqs:
        assert len(seq.token_ids) == initial[seq.seq_id] + len(emitted[seq.seq_id])
        assert -1 not in seq.token_ids and seq.token_ids[-len(emitted[seq.seq_id]):] == emitted[seq.seq_id]
        assert seq.computed_token_num == len(seq.token_ids) - 1
    assert trace.count("ipc") == 3
    assert tuple(id(g) for maps in (runner._dspark_verify_graphs,
        runner._dspark_draft_graphs, runner._dspark_sampled_graphs) for g in maps.values()) == graphs
    if automatic:
        assert [decision.reason for decision in decisions[:2]] == ["missing_history", "missing_history"]
        if lag_supported:
            assert predictions == [(1, 2)] * 3
            assert all(source[1:] == (1, 2) for source in decisions[2].history_sources)
        else:
            assert predictions == [] and decisions[2].reason == "history_age_unsupported"
    return runner, seqs, observer


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse"])
@pytest.mark.parametrize("first_length", [1, 3])
def test_dspark_verify_overlap_worker_real_graph_launch_collect_and_drain(monkeypatch, mode, first_length):
    _overlap_worker_graph_case(monkeypatch, mode, first_length)


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse"])
@pytest.mark.parametrize("lag_supported", [False, True])
def test_dspark_verify_overlap_policy_real_worker_uses_committed_two_round_lag(monkeypatch, mode, lag_supported):
    _overlap_worker_graph_case(monkeypatch, mode, 3, automatic=True, lag_supported=lag_supported)


@pytest.mark.parametrize("failure", [None, "launch", "collect", "prefetch"])
def test_dspark_verify_overlap_policy_worker_selects_before_launch_and_commits_last(monkeypatch, failure):
    worker, batch, previous, trace = _overlap_placeholder_worker(
        monkeypatch, length=1, chaining=True)
    runner = worker.model_runner
    runner._dspark_verify_overlap_config = object()
    selection = object()
    decision = SimpleNamespace(verify_length=1)
    def select(rows, *, pending):
        assert rows is batch.decode and pending and trace == []
        trace.append("select")
        return decision, selection
    runner._select_dspark_verify_overlap = select
    runner._dspark_async_prefix_can_chain = lambda *a, **kw: True
    def launch(*a, **kw):
        assert kw["verify_length"] == 1 and trace[0] == "select"
        trace.append("launch")
        if failure == "launch":
            raise RuntimeError("injected policy launch")
        return SimpleNamespace(verify_length=1), None, None
    worker._launch_mtp_step = launch
    if failure == "collect":
        worker._collect_mtp_batch = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("injected policy collect"))
    if failure == "prefetch":
        worker._build_prefetched_input = lambda: (_ for _ in ()).throw(RuntimeError("injected policy prefetch"))
    runner._commit_dspark_verify_overlap = lambda actual, control, rows: trace.append("control")
    if failure:
        with pytest.raises(RuntimeError, match="injected policy"):
            worker._launch_mtp_async_batch(batch)
        assert "control" not in trace
    else:
        worker._launch_mtp_async_batch(batch)
        assert trace.index("select") < trace.index("launch") < trace.index("collect")
        assert trace[-2:] == ["prefetch", "control"]


@pytest.mark.parametrize("empty", [False, True])
def test_dspark_verify_overlap_policy_worker_discards_changed_cohort_after_original_drain(monkeypatch, empty):
    worker, batch, previous, trace = _overlap_placeholder_worker(
        monkeypatch, length=1, chaining=False)
    runner = worker.model_runner
    runner._dspark_verify_overlap_config = object()
    runner._dspark_verify_overlap_state = runner._dspark_verify_overlap_last_decision = object()
    runner._select_dspark_verify_overlap = lambda *a, **kw: (SimpleNamespace(verify_length=1), object())
    runner._dspark_async_prefix_can_chain = lambda *a, **kw: False
    runner._dspark_verify_overlap_selection_matches = lambda *a: False
    runner._commit_dspark_verify_overlap = lambda *a: pytest.fail("invalid cohort committed control")
    worker._filter_prefetched_freed = lambda rows: [] if empty else [SimpleNamespace(seq_id=7)]
    def launch(batch, *, asynchronous, verify_length):
        assert asynchronous and verify_length == 7
        trace.append("launch")
        return SimpleNamespace(verify_length=7), None, None
    worker._launch_mtp_step = launch
    worker._launch_mtp_async_batch(batch)
    assert runner._dspark_verify_overlap_state is None
    assert runner._dspark_verify_overlap_last_decision is None
    if empty:
        assert not worker._mtp_pending and "launch" not in trace
    else:
        assert worker._mtp_pending[0].verify_length == 7
        assert ("reserve", 8) in trace and trace.index("drain") < trace.index("launch")


def test_dspark_verify_overlap_policy_explicit_override_bypasses_selection_and_resets_hold(monkeypatch):
    worker, batch, previous, trace = _overlap_placeholder_worker(
        monkeypatch, length=1, chaining=True)
    runner = worker.model_runner
    runner._dspark_verify_overlap_config = object()
    runner._dspark_verify_overlap_state = runner._dspark_verify_overlap_last_decision = object()
    runner._select_dspark_verify_overlap = lambda *a, **kw: pytest.fail("explicit override selected")
    runner._dspark_async_prefix_can_chain = lambda *a, **kw: True
    worker._launch_mtp_step = lambda *a, **kw: (SimpleNamespace(verify_length=1), None, None)
    # The existing collection fixture requires a visible launch marker.
    original = worker._launch_mtp_step
    worker._launch_mtp_step = lambda *a, **kw: (trace.append("launch") or original(*a, **kw))
    worker._launch_mtp_async_batch(batch, verify_length=1)
    assert runner._dspark_verify_overlap_state is None
    assert runner._dspark_verify_overlap_last_decision is None


@pytest.mark.parametrize("failure", [None, "ordinary", "commit", "ipc", "prefetch"])
def test_dspark_verify_overlap_zero_worker_settles_before_ordinary_and_commits_last(monkeypatch, failure):
    from collections import deque
    from contextlib import nullcontext
    from gllm.workers.overlap import OverlapWorker, _MtpBatch
    trace, rows = [], [SimpleNamespace(seq_id=7)]
    worker = OverlapWorker.__new__(OverlapWorker)
    runner = SimpleNamespace(_dspark_verify_overlap_config=object(), last_logprobs=None)
    worker.model_runner, worker._mtp_pending = runner, deque([object()])
    selection, decision = object(), SimpleNamespace(verify_length=0)
    runner._select_dspark_verify_overlap = lambda *a, **kw: (
        trace.append("select") or (decision, selection))
    runner._check_dspark_overlap_zero = lambda seqs: trace.append("validate")
    runner._dspark_verify_overlap_selection_matches = lambda *a: True
    runner._dspark_async_prefix_can_chain = lambda *a, **kw: pytest.fail("zero tried GPU chaining")
    runner.forward_stream = SimpleNamespace(wait_stream=lambda other: trace.append("forward_wait"))
    default = SimpleNamespace(wait_stream=lambda other: trace.append("default_wait"))
    def ordinary(seqs):
        assert not worker._mtp_pending
        trace.append("ordinary")
        if failure == "ordinary":
            raise RuntimeError("injected zero ordinary")
        return [8]
    runner._dspark_step_overlap_zero = ordinary
    runner._commit_dspark_verify_overlap = lambda *a: trace.append("control")
    worker._drain_pending = lambda: trace.append("drain_ordinary")
    def drain():
        trace.append("drain_mtp")
        worker._mtp_pending.clear()
    worker._drain_mtp_pending = drain
    worker._filter_prefetched_freed = lambda seqs: seqs
    worker._launch_mtp_step = lambda *a, **kw: pytest.fail("zero entered MTP launch")
    def commit():
        trace.append("commit")
        if failure == "commit":
            raise RuntimeError("injected zero commit")
        return object()
    worker.scheduler = SimpleNamespace(
        add_next_tokens=lambda tokens, lp: trace.append("queue"), process_output=commit)
    worker._polls_frontend = lambda: True
    def send(package):
        trace.append("ipc")
        if failure == "ipc":
            raise RuntimeError("injected zero ipc")
    worker.comm = SimpleNamespace(send_output=send)
    def prefetch():
        trace.append("prefetch")
        if failure == "prefetch":
            raise RuntimeError("injected zero prefetch")
    worker._build_prefetched_input = prefetch
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: default)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    if failure:
        with pytest.raises(RuntimeError, match="injected zero"):
            worker._launch_mtp_async_batch(_MtpBatch(rows, rows, []))
        assert "control" not in trace
    else:
        worker._launch_mtp_async_batch(_MtpBatch(rows, rows, []))
        assert trace.index("select") < trace.index("drain_mtp") < trace.index("ordinary")
        assert trace.index("ordinary") < trace.index("default_wait") < trace.index("commit")
        assert trace[-3:] == ["ipc", "prefetch", "control"]


def _ordinary_gpu_graph_for_overlap_zero(monkeypatch, runner, seqs):
    """Real ordinary InputData/ModelRunner/Sampler; synthetic model/KV body."""
    from gllm.runtime import model_runner as module
    from gllm.runtime.input_data import InputData
    from gllm.layers.sampler import Sampler
    for name, value in (("is_dp_attn", False), ("is_last_pp_rank", True),
                        ("is_output_rank", True), ("get_tp_size", 1)):
        monkeypatch.setattr(module, name, lambda value=value: value)
    for seq in seqs:
        seq.prompt_len, seq.logprobs_enabled = seq.raw_prompt_len, False
        seq.to_compute_tokens = None
    data = runner.input_data
    data.cal_and_set_input = InputData.cal_and_set_input.__get__(data)
    runner.prepare_input = module.ModelRunner.prepare_input.__get__(runner)
    runner.use_mm = False
    runner.memory_manager.build_repetition_penalty_mask = lambda rows: None
    runner.sampler = Sampler()
    runner.model.compute_logits = lambda data, hidden: runner.model.logits_from_hidden(hidden)
    runner.check_decode_batch = module.ModelRunner.check_decode_batch.__get__(runner)
    runner._compute_prompt_logprobs = lambda *a: None
    runner._run_generic_piecewise_forward = lambda n: pytest.fail("ordinary Graph fell back")
    runner.step_once = module.ModelRunner.step_once.__get__(runner)
    runner.last_logprobs = None
    syncs = []
    runner._mtp_sync_kv = lambda data, hidden, **kw: syncs.append(tuple(kw["tail_next_tokens"]))
    # Capture once on the actual replay stream, retaining CPU/GPU SSM metadata.
    runner.prepare_input(seqs)
    import gc
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        runner.forward()
        torch.cuda.synchronize()
        runner.forward_stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph=graph, stream=runner.forward_stream):
            runner.forward()
        torch.cuda.current_stream().wait_stream(runner.forward_stream)
        torch.cuda.synchronize()
    finally:
        if enabled:
            gc.enable()
    runner.capture_sizes, runner.size_to_graph = [3], {3: graph}
    return syncs


@cuda
@pytest.mark.parametrize("mode", ["greedy", "sparse", "dense"])
def test_dspark_verify_overlap_zero_real_worker_expires_and_refreshes(monkeypatch, mode):
    """K-K-0-0-K-K-0, actual ordinary/Target Graphs and sampler/transport.

    Target/GDN computation, KV writes and Scheduler are synthetic; metadata,
    normal Worker boundaries, confidence ageing and relay flow are real.
    """
    from collections import deque
    from gllm.workers.overlap import OverlapWorker, _MtpBatch
    from gllm.speculative.dspark_verify import (
        DSparkVerifyOverlapConfig, DSparkVerifyPolicy, DSparkVerifyCost)
    costs, predictions = {}, []
    for path in ("graph_start", "graph_drain", "graph_draft_start",
                 "graph_draft_chain", "graph_draft_drain"):
        key = ("synthetic-zero", "overlap_" + path, 3, "synthetic-context", 3)
        costs.update({(key, length): DSparkVerifyCost(value, 0.)
                      for length, value in ((0, .1), (1, 1.), (3, 2.))})
    def predict(record, age):
        predictions.append((record.decision_step, age))
        return (.5, .5, .5)
    config = DSparkVerifyOverlapConfig(DSparkVerifyPolicy(
        predict, "synthetic-predictor", costs, "synthetic-zero",
        2, (1, 2), 1, 0, 0.), lambda rows: "synthetic-context", allow_zero=True)
    runner, seqs, _, observer = _confidence_target_graph_runner(
        monkeypatch, mode, observed=True, draft_graph=True, overlap=True,
        gpu_target=True, overlap_policy=config)
    monkeypatch.setattr(mtp_module, "is_dp_attn", lambda: False)
    monkeypatch.setattr(mtp_module, "is_last_pp_rank", lambda: True)
    runner._mtp_spec_decision, runner.model_max_length = (3, True), 64
    runner._mtp_relay = {seq.seq_id: (len(seq.token_ids) - 1, torch.zeros(2, device="cuda"))
                         for seq in seqs}
    runner.forward_stream = torch.cuda.Stream()
    syncs = _ordinary_gpu_graph_for_overlap_zero(monkeypatch, runner, seqs)
    worker = OverlapWorker.__new__(OverlapWorker)
    worker.model_runner, worker._mtp_pending = runner, deque()
    worker._gpu_pending, worker._pending_frees = deque(), []
    current, queued, widths = [], [], []
    def reserve(*, decode_rows, width):
        widths.append(width)
        deferred = []
        for i, seq in enumerate(current):
            start = len(seq.token_ids)
            seq.token_ids.extend([-1] * width)
            seq.computed_token_num += width
            deferred.append(SimpleNamespace(batch_idx=i, seq=seq, start=start, placeholder_width=width))
        return deferred
    def commit_mtp(deferred, tokens, *, defer_frees):
        for item, row in zip(deferred, tokens):
            seq = item.seq
            assert seq.token_ids[item.start:item.start + item.placeholder_width] == [-1] * item.placeholder_width
            seq.token_ids[item.start:item.start + item.placeholder_width] = row
            seq.computed_token_num += len(row) - item.placeholder_width
        return SimpleNamespace(act_schedule_ids=[item.seq.seq_id for item in deferred])
    def commit_ordinary():
        tokens = queued.pop(0)
        for seq, token in zip(current, tokens):
            seq.token_ids.append(token)
            seq.computed_token_num += 1
        return SimpleNamespace(act_schedule_ids=[seq.seq_id for seq in current])
    worker.scheduler = SimpleNamespace(
        process_mtp_output_deferred=reserve, process_mtp_output_finalize=commit_mtp,
        add_next_tokens=lambda tokens, lp: queued.append(tokens), process_output=commit_ordinary,
        abort_ids=set())
    worker._polls_frontend = lambda: True
    worker.comm = SimpleNamespace(send_output=lambda package: None)
    worker._build_prefetched_input = lambda: None
    graphs = tuple(id(g) for maps in (runner._dspark_verify_graphs,
        runner._dspark_draft_graphs, runner._dspark_sampled_graphs, runner.size_to_graph)
        for g in maps.values())
    proposals, copies = [], []
    propose, publish = runner._dspark_propose, runner._mtp_async_state.publish
    runner._dspark_propose = lambda *a, **kw: (proposals.append("draft") or propose(*a, **kw))
    runner._mtp_async_state.publish = lambda *a, **kw: (copies.append("copy") or publish(*a, **kw))
    expected = (3, 3, 0, 0, 3, 3, 0)
    for step, length in enumerate(expected, 1):
        current[:] = [seqs[i] for i in ((0, 1, 2) if step % 2 else (2, 0, 1))]
        before = (len(proposals), len(copies), len(syncs), runner._dspark_confidence_scratch._version)
        worker._launch_mtp_async_batch(_MtpBatch(list(current), list(current), []))
        decision = runner._dspark_verify_overlap_last_decision
        assert decision.verify_length == length
        if step in (5, 6):
            assert decision.reason == "history_expired"
        if length == 0:
            assert not worker._mtp_pending and runner._mtp_async_state.seq_ids == ()
            assert not any(runner._mtp_async_state._busy)
            assert (len(proposals), len(copies)) == before[:2]
            assert len(syncs) == before[2] + 1
            assert runner._dspark_confidence_scratch._version == before[3]
            assert runner.input_data.num_decodes == 3 and runner.input_data.num_mtp_verify_rows == 0
            assert runner.input_data.tokens[:3].tolist() == [
                seq.token_ids[-2] for seq in current]
            assert runner.input_data.positions[:3].tolist() == [
                len(seq.token_ids) - 2 for seq in current]
            assert runner.input_data.ssm_num_accepted[:3].tolist() == [1, 1, 1]
        else:
            assert worker._mtp_pending[0].verify_length == length
            assert len(proposals) == before[0] + 1 and len(copies) == before[1] + 1
        for seq in seqs:
            state = observer._states[id(seq)]
            assert state.decision_step == step
            assert state.round_id == sum(value > 0 for value in expected[:step])
    assert widths == [4, 4, 4, 4] and len(syncs) == 3
    assert len(observer.records) == 12
    assert [record.decision_step for record in observer.records] == [
        step for step in (1, 2, 5, 6) for _ in range(3)]
    assert predictions == [(1, 2)] * 3 + [(2, 2)] * 3 + [(5, 2)] * 3
    assert tuple(id(g) for maps in (runner._dspark_verify_graphs,
        runner._dspark_draft_graphs, runner._dspark_sampled_graphs, runner.size_to_graph)
        for g in maps.values()) == graphs
    assert not queued and all(-1 not in seq.token_ids for seq in seqs)


@pytest.mark.parametrize("empty", [False, True])
def test_dspark_verify_overlap_zero_worker_discards_score_if_drain_changes_rows(monkeypatch, empty):
    worker, batch, previous, trace = _overlap_placeholder_worker(
        monkeypatch, length=1, chaining=False)
    runner = worker.model_runner
    runner._check_dspark_overlap_zero = lambda rows: trace.append("validate")
    runner._dspark_verify_overlap_selection_matches = lambda *a: False
    runner._dspark_verify_overlap_state = runner._dspark_verify_overlap_last_decision = object()
    runner._dspark_step_overlap_zero = lambda *a: pytest.fail("changed cohort ran ordinary score")
    worker._drain_pending = lambda: trace.append("drain_ordinary")
    worker._filter_prefetched_freed = lambda rows: [] if empty else [SimpleNamespace(seq_id=7)]
    worker._launch_mtp_async_batch = lambda rows, *, verify_length: trace.append(("fallback", verify_length))
    worker._commit_dspark_verify_zero(batch, decision=SimpleNamespace(verify_length=0), selection=object())
    assert runner._dspark_verify_overlap_state is None
    assert runner._dspark_verify_overlap_last_decision is None
    assert ("fallback", 7) in trace if not empty else trace[-1] == "prefetch"


@pytest.mark.parametrize("rounds", [
    [(2, 1, [1, 0]), (1, 7, [7]), (1, 3, [2])],
    [(1, 7, [2]), (2, 1, [1, 0]), (1, 3, [3])],
    [(2, 3, [0, 2]), (1, 3, [3])],
])
@pytest.mark.parametrize("rank", [0, 1])
def test_mtp_metrics_variable_verify_lengths(monkeypatch, rounds, rank):
    """Count exposure only at verified positions, including a growing window."""
    import time

    runner = MtpMixin()
    runner._mtp_sampling_seen = False
    clock = [0.]
    logs = []
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(mtp_module, "get_tp_rank", lambda: rank)
    monkeypatch.setattr(mtp_module.logger, "info", lambda *args: logs.append(args))
    for n, length, accepted in rounds:
        runner._record_mtp_metrics(n, length, accepted)
    width = max(length for _, length, _ in rounds)
    count = sum(n for n, _, _ in rounds)
    verified = sum(n * length for n, length, _ in rounds)
    accepted = sum(sum(values) for _, _, values in rounds)
    exposures = [sum(n for n, length, _ in rounds if length > i)
                 for i in range(width)]
    positions = [sum(value > i for _, _, values in rounds for value in values)
                 for i in range(width)]
    assert runner._mtp_m_drafts == count
    assert runner._mtp_m_accepted == accepted
    assert runner._mtp_m_verified == verified
    assert runner._mtp_m_pos == positions
    assert runner._mtp_m_exposure == exposures
    assert logs == []

    # A timed flush includes its current round and resets every denominator.
    clock[0] = 2.
    runner._record_mtp_metrics(1, 1, [0])
    if rank:
        assert not logs
        assert runner._mtp_m_verified == verified + 1
        return
    assert len(logs) == 1
    _, mean, total, denominator, per_pos, rate = logs[0]
    assert total == accepted
    assert denominator == verified + 1
    assert mean == pytest.approx(1 + accepted / (count + 1))
    assert rate == pytest.approx(100 * accepted / (verified + 1))
    exposures[0] += 1
    assert per_pos == ", ".join(
        f"{value / exposure:.3f}" for value, exposure in zip(positions, exposures))
    assert runner._mtp_m_drafts == runner._mtp_m_accepted == runner._mtp_m_verified == 0
    assert runner._mtp_m_pos == runner._mtp_m_exposure == [0] * width

    # After flushing a short round, a later long round remains safe.
    runner._record_mtp_metrics(1, 7, [7])
    assert runner._mtp_m_pos == runner._mtp_m_exposure == [1] * 7
    assert runner._mtp_m_verified == 7
