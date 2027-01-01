"""Sampled acceptance shares the GPU completion used by greedy overlap."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gllm.layers import sampling_kernels as kernels
from gllm.layers.sampler import Sampler
from gllm.speculative import acceptance, in_step
from gllm.runtime.input_kernels import RowField
from gllm.runtime.graph_capture import GraphBuckets
from gllm.speculative.drafter import DraftResult
from gllm.speculative.dspark_drafter import DSparkDrafter
from gllm.runtime.config import Speculation
from gllm.speculative.in_step import InStepSpeculator, MtpVerifyResult
from gllm.speculative.mtp_head import MtpHeadDrafter
from gllm.speculative.relay import DraftSeeds
from gllm.layers.sampling_kernels import (
    ProposalDist,
    _cutoff_draw,
    _cutoff_mass_torch,
    cutoff_mass,
    cutoff_mass_draw,
    draw,
    draw_seeds,
    sample,
    scaled_softmax,
)
from mtp_reference import (
    assert_drawn,
    reference_accept,
    reference_target_probs,
    target_probs,
)
from staged_steps import pack_sampling, sample_rows, staged_verify_step

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")



def _staged_sample_input(seqs, memory_manager):
    """An input whose sampling rows ``seqs`` give, as ordinary sampling
    reads them from a staged step."""
    from gllm.runtime.input_data import InputData

    data = InputData.__new__(InputData)
    data.seqs, data.memory_manager = seqs, memory_manager
    sampling = pack_sampling(seqs, memory_manager.vocab_size)
    data.row_penalty_cpu, data.row_penalty_row_cpu = sampling[3].view(np.float32), sampling[4]
    data.row_sampling_cpu = sampling.reshape(-1)
    data.row_seq_cpu = np.array([getattr(s, "seq_id", 0) for s in seqs], dtype=np.int64)
    data.staged_dev = SimpleNamespace(sampling=torch.from_numpy(sampling.reshape(-1)).cuda())
    data.row_req_cpu = np.arange(len(seqs))
    data.staged_rows = lambda: SimpleNamespace(
        ctx=np.zeros(len(seqs)), qlen=np.ones(len(seqs)), samples=np.ones(len(seqs)), next=np.full(len(seqs), -1))
    return data.sample_rows()

def _assert_target_p(actual, expected):
    """Target p matches ordinary sampling's: the same support, and values
    within two FP32 ulps (the compact kernels sum the kept mass in their
    own order)."""
    assert torch.equal(actual > 0, expected > 0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=2.5e-7)


def _proposal(q):
    """``q`` ``[n, k, vocab]``, already normalized, as the drafters record it."""
    return ProposalDist(q.transpose(0, 1), q.new_zeros(q.shape[:2]), q.new_ones(q.shape[:2]))


class _StubDrafter:
    """Drafter that returns fixed ``drafts``, and ``q`` for sampled steps."""

    def __init__(self, drafts, q=None):
        self.drafts, self.q = drafts, q

    def draft_step(self, req):
        assert req.sampled or self.q is None
        assert req.x1.tolist() == [5] * len(req.seqs)
        assert req.contexts.tolist() == req.ctx_lens
        return DraftResult(self.drafts, self.q)


def _speculator(k=3):
    """A speculator of a stub runner, which it steps over."""
    runner = SimpleNamespace(config=SimpleNamespace(mtp_max_batch=0), copy_stream=None)
    return InStepSpeculator(runner, Speculation("mtp", k))


def _runner(monkeypatch, *, top_k=-1, tp_override=False):
    n, k, vocab, hidden = 3, 3, 8, 2
    spec = _speculator(k)
    runner = spec.runner
    seqs = [SimpleNamespace(
        seq_id=i, slot=i, token_ids=[4, 5], computed_token_num=1,
        to_compute_token_num=1, to_compute_tokens=[5], temperature=1.0,
        top_k=top_k, top_p=1.0, repetition_penalty=1.05,
    ) for i in range(n)]
    runner.input_data = SimpleNamespace(num_decodes=n, seqs=seqs)
    runner.model = SimpleNamespace(mtp=object())
    runner.memory_manager = SimpleNamespace(
        vocab_size=vocab, dtype=torch.float32, ssm_segment=object(),
    )
    spec.staging = SimpleNamespace(row_idx=torch.arange(n, device="cuda"))
    runner.max_running_seqs = n
    spec._state, spec._epoch, spec._rng, spec._rng_steps = None, 0, None, 0
    spec._seeds = DraftSeeds(n, "cuda", hidden, torch.float32)
    runner.sampler = Sampler()
    drafts = torch.ones(n, k, device="cuda", dtype=torch.int64)
    q = torch.zeros(n, k, vocab, device="cuda")
    q[:, :, 1] = 1
    # Accept zero, one and all drafts respectively; residual/bonus always 2.
    pred = torch.tensor([[2, 2, 2, 2], [1, 2, 2, 2], [1, 1, 1, 2]], device="cuda")
    logits = torch.full((n*4, vocab), -float("inf"), device="cuda")
    logits.scatter_(1, pred.reshape(-1, 1), 0)
    vhidden = torch.arange(n*4*hidden, device="cuda", dtype=torch.float32).reshape(n*4, hidden)

    spec.drafter = _StubDrafter(drafts, _proposal(q))
    spec._verify_target = lambda **kwargs: MtpVerifyResult(logits.clone(), vhidden)
    runner.sampling = lambda: (
        torch.ones(n, device="cuda"), torch.full((n,), 2, device="cuda"),
        torch.ones(n, device="cuda"),
    )
    runner.penalty_commits = []
    penalty = SimpleNamespace(
        verify=lambda *args: None,
        commit=lambda candidates, count: runner.penalty_commits.append((candidates.clone(), count.clone())),
    )
    monkeypatch.setattr(in_step.SpeculativeRepetitionPenalty, "prepare", lambda *args: penalty)
    monkeypatch.setattr(in_step, "get_tp_size", lambda: 2 if tp_override else 1)
    step = spec._run_step

    def staged_step(hidden=torch.zeros(n, 2, device="cuda")):
        # The worker stages every speculative step from the live requests.
        live = runner.input_data.seqs[:runner.input_data.num_decodes]
        planned = staged_verify_step(live, runner.memory_manager.vocab_size, k + 1)
        if runner.sampling is not None:
            planned.sampling = runner.sampling
        planned.device.meta[:, RowField.X1] = 5
        spec._seeds.record(
            [seq.slot for seq in live], [len(seq.token_ids) - 1 for seq in live], hidden)
        return step(live, planned)

    runner.step, runner.speculator = staged_step, spec
    if tp_override:
        # Emulate rank zero overriding this rank's independently drawn result.
        decisions = torch.tensor([[2, 0, 1], [3, 3, 3]], device="cuda")
        monkeypatch.setattr(in_step, "broadcast_tp", lambda value: value.copy_(decisions))
    return runner, seqs, vhidden


@pytest.mark.parametrize("dspark,sampled_peer,temperature,top_k", [
    (False, False, .6, 1), (True, True, 0., 20),
    (False, True, 1e-6, -1), (True, False, 1e-5, 20),
])
def test_chain_graph_selection_matches_ordinary_greedy_predicate(
    dspark, sampled_peer, temperature, top_k,
):
    spec = _speculator()
    seqs = [SimpleNamespace(seq_id=1, temperature=temperature, top_k=top_k, top_p=1.0)]
    if sampled_peer:
        seqs.append(SimpleNamespace(seq_id=2, temperature=.6, top_k=2, top_p=1.0))
    spec._state = SimpleNamespace(batch_size=len(seqs))
    spec.verify_on_graph = True
    # Only greedy graphs are available. Sampled rows must not chain through them.
    spec.drafter = DSparkDrafter(None, kv_base_layer=0, taps=None) if dspark else MtpHeadDrafter()
    spec.drafter.graphs(sampled=False)[4] = object()
    spec.verify_graphs = GraphBuckets({4: object()})
    flags = sample_rows(seqs)["flags"]
    # The engine core passes each row's top-k as the plan stages it.
    top_ks = pack_sampling(seqs, 1024)[2].tolist()
    assert spec.can_chain(top_ks) == flags.all_greedy


@cuda
@pytest.mark.parametrize("backend,temperature,top_k", [
    ("mtp_graph", .6, 1), ("mtp_eager", 0., 20), ("dspark", 0., -1),
])
def test_decode_all_greedy_matches_ordinary_without_temperature_scaling(
    monkeypatch, backend, temperature, top_k,
):
    runner, seqs, hidden = _runner(monkeypatch)
    runner.memory_manager.dtype = torch.bfloat16
    runner.memory_manager.penalty_pool = SimpleNamespace(gather=lambda seqs, ids, rows, penalties: None)
    for seq in seqs:
        seq.temperature, seq.top_k, seq.top_p = temperature, top_k, .9
        seq.repetition_penalty = 1.
    data = _staged_sample_input(seqs, runner.memory_manager)
    logits = torch.full((3, 8), -float("inf"), dtype=torch.bfloat16, device="cuda")
    logits[:, :2] = torch.tensor([1.21875, 1.2265625], device="cuda")
    expected = Sampler().forward_gpu(logits.clone(), data)
    assert expected.tolist() == [1, 1, 1]
    runner.speculator._verify_target = lambda **kwargs: MtpVerifyResult(
        logits.repeat_interleave(4, dim=0), hidden)
    drafts = expected[:, None].expand(3, 3).clone()

    runner.speculator.drafter = _StubDrafter(drafts)

    def sampled_path(*args, **kwargs):
        pytest.fail("An ordinary all-greedy batch entered rejection sampling")

    runner.speculator._step_generator = sampled_path
    result = runner.step()
    valid, result = result.collect()
    assert valid == [4, 4, 4]
    assert result == [[1, 1, 1, 1]] * 3
    torch.testing.assert_close(runner.penalty_commits[0][1],
                               torch.full((3,), 3, device="cuda", dtype=torch.int64))


@cuda
@pytest.mark.parametrize("temperature,top_k", [(1e-6, 20), (1e-5, 65)])
def test_decode_small_positive_temperature_preserves_staged_target_support(
    monkeypatch, temperature, top_k,
):
    from gllm.layers import sampler as sampler_module

    runner, seqs, hidden = _runner(monkeypatch, top_k=top_k)
    runner.sampling = None  # Read the staged parameters, not the stub's.
    vocab = 129  # Larger than the erroneous 65-slot route.
    runner.memory_manager.vocab_size = vocab
    runner.memory_manager.dtype = torch.bfloat16
    runner.memory_manager.penalty_pool = SimpleNamespace(gather=lambda seqs, ids, rows, penalties: None)
    for seq in seqs:
        seq.temperature, seq.top_k, seq.top_p = temperature, top_k, 1.
        seq.repetition_penalty = 1.
    data = _staged_sample_input(seqs, runner.memory_manager)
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
    runner.speculator._verify_target = lambda **kwargs: MtpVerifyResult(
        logits.repeat_interleave(4, dim=0), hidden)
    drafts = torch.ones((3, 3), device="cuda", dtype=torch.int64)
    dense_q = torch.zeros((3, 3, vocab), device="cuda")
    dense_q[:, :, 1] = 1.
    q = _proposal(dense_q)
    saved_q = {name: getattr(q, name).clone() for name in ("probs", "cutoff", "mass")}

    runner.speculator.drafter = _StubDrafter(drafts, q)
    accept, seen = acceptance.target_accept, []

    def inspect(values, temps, ks, ps, *args, **kwargs):
        torch.testing.assert_close(temps, data.temperature.repeat_interleave(4),
                                   atol=0, rtol=0)
        torch.testing.assert_close(ks, data.top_k.repeat_interleave(4), atol=0, rtol=0)
        torch.testing.assert_close(ps, data.top_p.repeat_interleave(4), atol=0, rtol=0)
        result = accept(values, temps, ks, ps, *args, **kwargs)
        _assert_target_p(target_probs(values, temps, ks, ps, has_greedy=kwargs["has_greedy"]),
                         expected.repeat_interleave(4, 0))
        seen.append(result)
        return result

    monkeypatch.setattr(in_step, "target_accept", inspect)
    result = runner.step()
    valid, result = result.collect()
    assert all(1 <= n <= 4 for n in valid)
    assert seen and len(result) == 3
    for name, value in saved_q.items():
        assert torch.equal(getattr(q, name), value)


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_target_accept_replays_changed_inputs(monkeypatch, dtype):
    """Synthetic acceptance/probability graph; no target backbone or weights."""
    n, k, vocab = 4, 2, 129
    monkeypatch.setattr(acceptance, "_TARGET_P_CHUNK_BYTES",
                        acceptance._TARGET_P_BYTES_PER_ELEMENT * vocab * (k + 1) * 2)
    probabilities = torch.zeros(n, k + 1, vocab, device="cuda")
    probabilities[..., 0] = .2
    probabilities[..., 1] = .3
    probabilities[..., -1] = .5
    logits = probabilities.log().to(dtype).reshape(-1, vocab)
    temps = torch.ones(n * (k + 1), device="cuda")
    ks = torch.full((n * (k + 1),), vocab, device="cuda")
    ps = torch.ones(n * (k + 1), device="cuda")
    drafts = torch.zeros(n, k, dtype=torch.int64, device="cuda")
    u = torch.tensor([[.5, .1], [.1, .5], [.1, .1], [.1, .9]], device="cuda")
    dense = torch.zeros(n, k, vocab, device="cuda")
    dense[..., 0], dense[..., 1] = .8, .2
    q = _proposal(dense)

    seeds = torch.arange(1, n + 1, device="cuda") * 0x123456789AB

    def run():
        return acceptance.target_accept(logits, temps, ks, ps, drafts, q, u)

    monkeypatch.setattr(acceptance, "draw_seeds", lambda *args: seeds)

    for _ in range(2):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    counts = []
    for stage in range(3):
        if stage == 1:
            probabilities[..., 0], probabilities[..., 1], probabilities[..., -1] = .6, .1, .3
            logits.copy_(probabilities.log().to(dtype).reshape(-1, vocab))
        if stage == 2:
            dense[..., 0], dense[..., 1] = .5, .5
        graph.replay()
        torch.cuda.synchronize()
        accepted, weights = reference_accept(logits, temps, ks, ps, drafts, q, u)
        assert torch.equal(actual[0], accepted)
        assert weights[:, -1].gt(0).all()  # Target mass outside q survives.
        assert_drawn(actual[1], weights, seeds)
        counts.append(accepted.tolist())
    assert counts == [[0, 1, 2, 1], [2, 2, 2, 1], [2, 2, 2, 2]]


@cuda
def test_one_proposal_first_output_matches_full_target_distribution():
    """Synthetic one-proposal output distribution through actual GPU helpers."""
    import math

    n, vocab = 65536, 3
    torch.manual_seed(20261126)
    p = torch.tensor([.2, .3, .5], device="cuda")
    q_row = torch.tensor([.8, .2, 0.], device="cuda").expand(n, vocab).contiguous()
    q = ProposalDist.zeros(n, 1, vocab, torch.float32, "cuda")
    drafts = q.draw(0, q_row.log(), torch.ones(n, device="cuda"),
                    torch.full((n,), vocab, dtype=torch.int32, device="cuda"),
                    torch.ones(n, device="cuda")).unsqueeze(1)
    logits = p.log().expand(n * 2, vocab).contiguous()
    na, bonus = acceptance.target_accept(
        logits, torch.ones(n * 2, device="cuda"),
        torch.full((n * 2,), vocab, device="cuda"),
        torch.ones(n * 2, device="cuda"), drafts, q, torch.rand(n, 1, device="cuda"))
    first = torch.where(na > 0, drafts[:, 0], bonus)
    counts = torch.bincount(first, minlength=vocab).cpu()
    expected = p.cpu().double()
    error = (counts.double() / n - expected).abs()
    # Three bins: family alpha 0.001.
    log_factor = math.log(2 * 3 / .001)
    bound = (2 * expected * (1 - expected) * log_factor / n).sqrt() + 2 * log_factor / (3 * n)
    assert bool((error <= bound).all()), (counts.tolist(), error.tolist(), bound.tolist())
    assert counts[2] > 0  # This token cannot be proposed by q.


@cuda
@pytest.mark.parametrize("dtype,temperature,context", [
    (torch.float32, 1.-5e-6, "solo"),
    (torch.bfloat16, 1.+5e-6, "sampled_peer"),
    (torch.float16, 1.-5e-6, "greedy_peer"),
])
def test_target_temperature_matches_real_ordinary_entry(
    monkeypatch, dtype, temperature, context,
):
    from gllm.layers import sampler as sampler_module

    seqs = [SimpleNamespace(temperature=temperature, top_k=4, top_p=1.)]
    rows = [[0., -1., -2., -3.]]
    if context != "solo":
        seqs.append(SimpleNamespace(temperature=.6, top_p=1.,
                                   top_k=1 if context == "greedy_peer" else 4))
        rows.append([-.5, .2, 1., -1.])
    logits = torch.tensor(rows, dtype=dtype, device="cuda")
    temps = torch.tensor([s.temperature for s in seqs], device="cuda")
    ks = torch.tensor([s.top_k for s in seqs], dtype=torch.int32, device="cuda")
    ps = torch.ones(len(seqs), device="cuda")
    ps[0] = scaled_softmax(logits, temps)[0, 0].float()
    data = SimpleNamespace(temperature=temps, top_k=ks, top_p=ps,
                           **sample_rows(seqs))
    captured = []
    def sample(weights, count):
        assert count == 1
        captured.append(weights.clone())
        return weights.argmax(-1, keepdim=True)
    monkeypatch.setattr(torch, "multinomial", sample)
    monkeypatch.setattr(sampler_module, "_fused_top_k_top_p_sample",
                        sampler_module._top_k_top_p_torch)
    ordinary = sampler_module.Sampler()
    tokens = ordinary.forward_gpu(logits.clone(), data)
    expected = captured[0].clone()
    greedy = ks == 1
    expected[greedy] = 0
    expected[greedy, tokens[greedy]] = 1
    original = logits.clone()
    actual = target_probs(logits, temps, ks, ps)
    _assert_target_p(actual, expected)
    torch.testing.assert_close(logits, original, atol=0., rtol=0.)


@cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_target_accept_replays_without_scalar_reads(monkeypatch, dtype):
    n, k, vocab = 3, 3, 129
    dev = "cuda"
    monkeypatch.setattr(acceptance, "_TARGET_P_CHUNK_BYTES",
                        acceptance._TARGET_P_BYTES_PER_ELEMENT*vocab*(k+1))
    logits = torch.linspace(2, -10, vocab, dtype=dtype, device=dev).repeat(n*(k+1), 1)
    temps = torch.full((n*(k+1),), .6, device=dev)
    ks = torch.full((n*(k+1),), 20, device=dev)
    ps = torch.full((n*(k+1),), .9, device=dev)
    drafts = torch.tensor([[0, 1, 2], [2, 1, 0], [1, 0, 3]], device=dev)
    q = torch.zeros(n, k, vocab, device=dev)
    q[:, :, :4] = .25
    dist = _proposal(q)
    u = torch.tensor([[.99, .1, .1], [.1, .99, .1], [.01, .01, .01]], device=dev)
    seeds = torch.empty(n, dtype=torch.int64, device=dev)
    def execute():
        seeds.copy_(draw_seeds(n, dev))
        return acceptance.target_accept(logits, temps, ks, ps, drafts, dist, u)
    monkeypatch.setattr(acceptance, "draw_seeds", lambda *args: seeds)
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
        expected_na, weights = reference_accept(logits, temps, ks, ps, drafts, dist, u)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            graph.replay()
            torch.cuda.synchronize()
        scalar = [e.name for e in prof.events() if e.name in
                  ("aten::item", "aten::_local_scalar_dense", "aten::is_nonzero", "aten::sort")]
        assert not scalar, scalar
        na, tokens = captured
        assert torch.equal(na, expected_na)
        assert_drawn(tokens, weights, seeds)
    graph.reset()


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("limits", [
    [(-1, 1.)], [(-1, .95)], [(200, 1.)], [(200, .9)], [(-1, .3), (5000, 1.)],
    # Unlimited, wide, small and greedy requests in one batch.
    [(-1, 1.), (-1, .5), (200, .9), (20, .95), (1, 1.), (5000, 1.)],
], ids=["free", "top-p", "top-k", "both", "either", "mixed"])
def test_target_accept_matches_reference_over_a_real_vocabulary(limits, dtype):
    n, k, vocab = 12, 3, 151936
    generator = torch.Generator(device="cuda").manual_seed(377)
    logits = torch.randn(n * (k + 1), vocab, device="cuda", generator=generator) * 2.5
    logits[:, :50] += 6
    logits = logits.to(dtype)
    rows = [limits[i % len(limits)] for i in range(n)]
    ks = torch.tensor([vocab if a < 0 else a for a, _ in rows], dtype=torch.int32, device="cuda")
    ps = torch.tensor([b for _, b in rows], device="cuda")
    ks, ps = ks.repeat_interleave(k + 1), ps.repeat_interleave(k + 1)
    temps = torch.full((n * (k + 1),), .7, device="cuda")
    drafts = logits.view(n, k + 1, vocab)[:, :k].argmax(-1)
    # Proposals from under- to over-confident: some accepted, some rejected.
    weight = torch.linspace(.05, 1., n * k, device="cuda").view(n, k)
    dense = ((1 - weight) / vocab)[..., None].expand(n, k, vocab).contiguous()
    dense.scatter_add_(2, drafts[..., None], weight[..., None])
    q = _proposal(dense)
    u = torch.rand((n, k), device="cuda", generator=generator)
    expected_na, weights = reference_accept(logits, temps, ks, ps, drafts, q, u)
    na, tokens = acceptance.target_accept(
        logits, temps, ks, ps, drafts, q, u, generator=torch.Generator("cuda").manual_seed(9))
    assert torch.equal(na, expected_na)
    assert 0 < int(na.sum()) < n * k
    assert_drawn(tokens, weights, draw_seeds(n, "cuda", torch.Generator("cuda").manual_seed(9)))
    actual = target_probs(logits, temps, ks, ps)
    expected = reference_target_probs(logits, temps, ks, ps)
    assert torch.equal(actual > 0, expected > 0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=2e-6)


@cuda
def test_certain_drafts_match_a_one_hot_proposal():
    n, k, vocab = 32, 3, 151936
    generator = torch.Generator(device="cuda").manual_seed(41)
    logits = torch.randn(n * (k + 1), vocab, device="cuda", generator=generator) * 2.5
    logits[:, :4] += 12
    ks = torch.full((n * (k + 1),), 20, dtype=torch.int32, device="cuda")
    ones = torch.ones(n * (k + 1), device="cuda")
    drafts = logits.view(n, k + 1, vocab)[:, :k].argmax(-1)
    onehot = _proposal(torch.zeros((n, k, vocab), device="cuda").scatter_(2, drafts[..., None], 1.))
    u = torch.rand((n, k), device="cuda", generator=generator)
    store = ProposalDist(onehot.probs[:, :1], onehot.cutoff[:1], onehot.mass[:1],
                         torch.full((n,), -1, device="cuda"))
    got = [acceptance.target_accept(
        logits, ones, ks, ones, drafts, q, u, generator=torch.Generator("cuda").manual_seed(3))
        for q in (store, onehot)]
    assert torch.equal(got[0][0], got[1][0]) and 0 < int(got[0][0].sum()) < n * k
    assert torch.equal(got[0][1], got[1][1])


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sharpness", [.2, 1., 4., 12.])
@pytest.mark.parametrize("top_k,top_p", [(1, 1.), (20, .95), (20, 1.), (5000, 1.), (-1, .95), (-1, 1.)])
def test_counting_in_parts_changes_nothing(monkeypatch, dtype, sharpness, top_k, top_p):
    """Few rows count their first pass in parts: same cutoff, and the same
    token but where the rounding of a differently ordered sum decides."""
    rows, vocab = 128, 151937
    generator = torch.Generator("cuda").manual_seed(23)
    probs = (torch.randn(rows, vocab, device="cuda", generator=generator)
             * sharpness).to(dtype).softmax(-1)
    ks = torch.full((rows,), top_k, dtype=torch.int32, device="cuda")
    ps = torch.full((rows,), top_p, device="cuda")
    seeds = draw_seeds(rows, "cuda", generator)
    assert kernels._count(probs, 2048)[0] is not None
    parts = *cutoff_mass(probs, ks, ps), *cutoff_mass_draw(probs, ks, ps, seeds)
    monkeypatch.setattr(kernels, "_SPLIT_ROWS", 0)
    whole = *cutoff_mass(probs, ks, ps), *cutoff_mass_draw(probs, ks, ps, seeds)
    for at in (0, 2):
        assert torch.equal(parts[at], whole[at])
        torch.testing.assert_close(parts[at + 1], whole[at + 1], rtol=1e-4, atol=0)
    assert (parts[4] == whole[4]).float().mean() > .98


@cuda
def test_stored_proposals_accept_as_those_in_order():
    """An index picks each request's q from a store of more rows; a greedy
    request accepts by its one token whatever q its row names."""
    n, k, vocab = 32, 3, 151936
    generator = torch.Generator(device="cuda").manual_seed(43)
    logits = torch.randn(n * (k + 1), vocab, device="cuda", generator=generator).bfloat16() * 2.5
    logits[:, :6] += 12
    ks = torch.full((n * (k + 1),), 20, dtype=torch.int32, device="cuda")
    ks[-4 * (k + 1):] = 1
    ones = torch.ones(n * (k + 1), device="cuda")
    q = ProposalDist.zeros(n, k, vocab, torch.bfloat16, "cuda")
    drafts = torch.stack([
        q.draw(j, logits.view(n, k + 1, vocab)[:, j] + 0.5 * torch.randn(
            (n, vocab), dtype=torch.bfloat16, device="cuda", generator=generator), ones[:n], ks[::k + 1], ones[:n],
            generator=generator) for j in range(k)], 1)
    drafts[-4:-2] = logits.view(n, k + 1, vocab)[-4:-2, :k].argmax(-1)
    at = torch.randperm(2 * n, device="cuda", generator=generator)[:n]
    store = ProposalDist.zeros(2 * n, k, vocab, torch.bfloat16, "cuda")
    store.probs[:, at], store.cutoff[at], store.mass[at] = q.probs, q.cutoff, q.mass
    store.index = at.clone()
    store.index[-4:] = torch.tensor([-1, at[0], -1, at[0]])
    u = torch.rand((n, k), device="cuda", generator=generator)
    got = [acceptance.target_accept(
        logits, ones, ks, ones, drafts, x, u, generator=torch.Generator("cuda").manual_seed(3))
        for x in (store, q)]
    assert torch.equal(got[0][0], got[1][0]) and 0 < int(got[0][0][:-4].sum()) < (n - 4) * k
    assert torch.equal(got[0][1], got[1][1])
    assert (got[0][0][-4:-2] == k).all()


@cuda
def test_vanished_residual_falls_back_to_the_target():
    """p == q leaves no residual; a rejection there is rounding, and the token
    comes from p."""
    n, vocab = 64, 9000
    probs = torch.zeros(2 * n, vocab, device="cuda")
    probs[:, 5000:5004] = .25
    q = _proposal(probs[:n, None].clone())
    drafts = torch.full((n, 1), 5000, device="cuda")
    na, tokens = acceptance.target_accept(
        probs.log(), torch.ones(2 * n, device="cuda"),
        torch.full((2 * n,), vocab, dtype=torch.int32, device="cuda"),
        torch.ones(2 * n, device="cuda"), drafts, q, torch.ones(n, 1, device="cuda"))
    assert not na.any()
    assert set(tokens.tolist()) == {5000, 5001, 5002, 5003}


@cuda
def test_unlimited_target_row_keeps_every_token_beside_limited_rows():
    """A top-p filter at 1 drops tokens whose mass rounds away; a row without
    a limit must not go through it."""
    vocab = 4096
    logits = torch.full((2, vocab), -20., device="cuda")
    logits[:, 0] = 0.
    ks = torch.tensor([vocab, 20], dtype=torch.int32, device="cuda")
    ps = torch.tensor([1., .5], device="cuda")
    actual = target_probs(logits, torch.ones(2, device="cuda"), ks, ps)
    expected = reference_target_probs(logits, torch.ones(2, device="cuda"), ks, ps)
    assert bool((actual[0] > 0).all())
    _assert_target_p(actual, expected)


@cuda
@pytest.mark.parametrize("library", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_scaled_softmax_rounds_only_the_probabilities(monkeypatch, library, dtype):
    """Each probability is the float64 one within a rounding of the output
    dtype, for the library's kernel and ours, whatever the temperature."""
    if not library:
        monkeypatch.setattr(kernels, "_flashinfer_softmax", None)
    rows, vocab = 16, 40000
    generator = torch.Generator("cuda").manual_seed(29)
    logits = (torch.randn(rows, vocab, device="cuda", generator=generator) * 4 + 9).to(dtype)
    logits[1, 5:] = float("-inf")
    temps = torch.linspace(.3, 1.9, rows, device="cuda")
    original = logits.clone()
    out = torch.empty_like(logits)
    actual = scaled_softmax(logits, temps, out=out)
    assert actual.data_ptr() == out.data_ptr()
    assert torch.equal(logits, original)
    expected = (logits.double() / temps.double()[:, None]).softmax(-1)
    # Half a unit in the last place, plus float32 evaluation of exp.
    normal = expected > torch.finfo(dtype).smallest_normal * 4
    error = ((actual.double() - expected).abs() / expected)[normal]
    assert float(error.max()) < torch.finfo(dtype).eps / 2 + 1e-5
    assert bool((actual[1, 5:] == 0).all())


@cuda
@pytest.mark.parametrize("dtype, depth", [(torch.bfloat16, 32), (torch.float16, 4)])
@pytest.mark.parametrize("rows", [1, kernels._SPLIT_ROWS + 1])
@pytest.mark.parametrize("draw_token", [False, True])
def test_histogram_pass_excludes_smaller_probabilities(dtype, depth, rows, draw_token):
    # The two smallest probabilities are 4096 bit patterns below 1.0. Counting
    # them in bin zero invents a probability of 1.0 instead of selecting token 1.
    tail = 2.0 ** -depth
    row = [tail] + [2.0 ** -i for i in range(1, depth + 1)]
    probs = torch.tensor(row, dtype=dtype, device="cuda").repeat(rows, 1)
    ks = torch.ones(rows, dtype=torch.int32, device="cuda")
    ps = torch.ones(rows, device="cuda")
    if draw_token:
        seeds = torch.arange(rows, dtype=torch.int64, device="cuda")
        cutoff, mass, tokens = cutoff_mass_draw(probs, ks, ps, seeds)
        assert torch.equal(tokens, torch.ones_like(tokens))
    else:
        cutoff, mass = cutoff_mass(probs, ks, ps)
    assert torch.equal(cutoff, torch.full_like(cutoff, .5))
    assert torch.equal(mass, torch.full_like(mass, .5))


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", ["flat", "peaked", "one", "equal"])
def test_cutoff_and_mass_match_sorting(dtype, shape):
    """The cutoff is exact, however many values lie above it: on a peaked row
    a large top-k reaches probabilities many histogram passes down."""
    vocab = 40001
    limits = [(vocab, 1.), (-1, 0.), (1, 1.), (20, .95), (200, .3), (-1, .95), (-1, .9999),
              (3, .5), (5000, 1.), (39000, .99), (vocab - 1, 1.)]
    generator = torch.Generator(device="cuda").manual_seed(5)
    logits = torch.randn(len(limits), vocab, device="cuda", generator=generator) * 3
    if shape == "peaked":
        logits[:, 7:40] += 25
    elif shape == "one":
        logits[:, 7] = 60
    elif shape == "equal":
        logits.zero_()
    probs = logits.to(dtype).softmax(-1)
    ks = torch.tensor([k for k, _ in limits], dtype=torch.int32, device="cuda")
    ps = torch.tensor([p for _, p in limits], device="cuda")
    cutoff, mass = cutoff_mass(probs, ks, ps)
    expected_cutoff, expected_mass = _cutoff_mass_torch(probs, ks, ps)
    positive = probs > 0
    assert torch.equal((probs >= cutoff[:, None]) & positive,
                       (probs >= expected_cutoff[:, None]) & positive)
    torch.testing.assert_close(mass, expected_mass, atol=0, rtol=2e-6)
    drawn = cutoff_mass_draw(probs, ks, ps, draw_seeds(len(limits), "cuda", generator))
    assert torch.equal(drawn[0], cutoff)
    torch.testing.assert_close(drawn[1], mass, atol=0, rtol=2e-6)
    chosen = probs.gather(1, drawn[2][:, None])[:, 0]
    assert bool(((chosen >= cutoff) & (chosen > 0)).all())


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("top_k,top_p", [(-1, 1.), (-1, .9), (300, 1.), (2500, .97)])
@pytest.mark.parametrize("shape", ["long tail", "two scales", "ties"])
def test_joint_draw_follows_the_kept_probabilities(dtype, top_k, top_p, shape):
    """Chi-square of 2^19 draws that invert the histogram. ``two scales`` puts
    half the mass on one token and half many passes below it, so the cutoff
    and the drawn value lie in different passes."""
    rows, vocab, repeats = 4096, 5000, 128
    generator = torch.Generator("cuda").manual_seed(11)
    if shape == "long tail":
        weights = torch.arange(1, vocab + 1, device="cuda").float().pow(-1.)
    elif shape == "two scales":
        weights = 1 + torch.rand(vocab, device="cuda", generator=generator)
        weights[0] = weights[1:].sum()
    else:
        weights = 1. + torch.arange(vocab, device="cuda") % 3
    weights = weights[torch.randperm(vocab, device="cuda", generator=generator)]
    probs = (weights / weights.sum()).to(dtype)
    batch = probs.expand(rows, vocab).contiguous()
    ks = torch.full((rows,), top_k, dtype=torch.int32, device="cuda")
    ps = torch.full((rows,), top_p, device="cuda")
    counts = torch.zeros(vocab, device="cuda")
    for _ in range(repeats):
        tokens = cutoff_mass_draw(batch, ks, ps, draw_seeds(rows, "cuda", generator))[2]
        counts += torch.bincount(tokens, minlength=vocab)
    cutoff, mass = _cutoff_mass_torch(probs[None], ks[:1], ps[:1])
    expected = torch.where(probs >= cutoff, probs.float(), 0.) / mass * rows * repeats
    support = expected > 0
    assert counts[~support].sum() == 0
    chi2 = float(((counts - expected)[support] ** 2 / expected[support]).sum())
    freedom = int(support.sum()) - 1
    assert abs(chi2 - freedom) < 5 * (2 * freedom) ** .5


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sharpness", [1., 4., 12., 40.])
@pytest.mark.parametrize("top_k,top_p", [(20, 1.), (1000, 1.), (39000, 1.), (300, .999), (-1, 1.)])
def test_early_stop_draws_the_token_of_the_full_search(dtype, sharpness, top_k, top_p):
    """Ending the search for a cutoff early never changes the draw: both forms
    of the kernel agree token by token on the same seeds."""
    rows, vocab = 4096, 40001
    generator = torch.Generator("cuda").manual_seed(17)
    probs = (torch.randn(rows, vocab, device="cuda", generator=generator)
             * sharpness).to(dtype).softmax(-1)
    ks = torch.full((rows,), top_k, dtype=torch.int32, device="cuda")
    ps = torch.full((rows,), top_p, device="cuda")
    for _ in range(4):
        seeds = draw_seeds(rows, "cuda", generator)
        full = cutoff_mass_draw(probs, ks, ps, seeds)[2]
        assert torch.equal(_cutoff_draw(probs, ks, ps, seeds, (0, 0)), full)


@cuda
@pytest.mark.parametrize("top_k,top_p", [(-1, 1.), (300, 1.), (300, .9)])
def test_ordinary_sampling_follows_the_kept_probabilities(top_k, top_p):
    """Chi-square of the draws keyed by the host: rows of a step and steps
    are independent."""
    rows, vocab, repeats = 4096, 5000, 128
    generator = torch.Generator("cuda").manual_seed(11)
    weights = torch.arange(1, vocab + 1, device="cuda").float().pow(-1.)
    weights = weights[torch.randperm(vocab, device="cuda", generator=generator)]
    probs = (weights / weights.sum()).bfloat16()
    batch = probs.expand(rows, vocab).contiguous()
    ks = torch.full((rows,), top_k, dtype=torch.int32, device="cuda")
    ps = torch.full((rows,), top_p, device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(23)
    counts = torch.zeros(vocab, device="cuda")
    for _ in range(repeats):
        tokens = sample(batch, ks, ps)
        assert tokens.dtype == torch.int64
        counts += torch.bincount(tokens, minlength=vocab)
    cutoff, mass = _cutoff_mass_torch(probs[None], ks[:1], ps[:1])
    expected = torch.where(probs >= cutoff, probs.float(), 0.) / mass * rows * repeats
    support = expected > 0
    assert counts[~support].sum() == 0
    chi2 = float(((counts - expected)[support] ** 2 / expected[support]).sum())
    freedom = int(support.sum()) - 1
    assert abs(chi2 - freedom) < 5 * (2 * freedom) ** .5


@cuda
def test_joint_draw_replays_fresh_draws_and_ends_on_empty_rows():
    rows, vocab = 512, 9000
    probs = torch.full((rows, vocab), 1 / vocab, device="cuda", dtype=torch.bfloat16)
    ks = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
    ps = torch.full((rows,), .5, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens = cutoff_mass_draw(probs, ks, ps, draw_seeds(rows, "cuda"))[2]
    graph.replay()
    first = tokens.clone()
    graph.replay()
    assert (tokens != first).float().mean() > .9
    for broken in (0., float("nan")):
        probs.fill_(broken)
        assert bool((cutoff_mass_draw(probs, ks, ps, draw_seeds(rows, "cuda"))[2] == 0).all())


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_draw_follows_the_kept_probabilities(dtype):
    """Chi-square of 2^19 draws over a wide vocabulary with a long tail, and
    never a token below the cutoff."""
    rows, vocab, repeats = 4096, 5000, 128
    weights = torch.arange(1, vocab + 1, device="cuda").float().pow(-1.)
    weights = weights[torch.randperm(vocab, device="cuda",
                                     generator=torch.Generator("cuda").manual_seed(1))]
    probs = (weights / weights.sum()).to(dtype)
    cutoff = probs.float().sort(descending=True).values[2000]
    kept = torch.where(probs >= cutoff, probs.float(), 0.)
    generator = torch.Generator("cuda").manual_seed(11)
    batch = probs.expand(rows, vocab).contiguous()
    counts = torch.zeros(vocab, device="cuda")
    for _ in range(repeats):
        tokens = draw(batch, cutoff.expand(rows).contiguous(), draw_seeds(rows, "cuda", generator))
        counts += torch.bincount(tokens, minlength=vocab)
    total = rows * repeats
    expected = kept / kept.sum() * total
    support = expected > 0
    assert counts[~support].sum() == 0
    chi2 = float(((counts - expected)[support] ** 2 / expected[support]).sum())
    freedom = int(support.sum()) - 1
    assert abs(chi2 - freedom) < 5 * (2 * freedom) ** .5


@cuda
def test_draw_uses_philox_noise_and_a_graph_replays_fresh_draws():
    vocab, rows = 9000, 512
    probs = torch.full((rows, vocab), 1 / vocab, device="cuda")
    cutoff = torch.zeros(rows, device="cuda")
    seeds = draw_seeds(rows, "cuda", torch.Generator("cuda").manual_seed(3))
    assert_drawn(draw(probs, cutoff, seeds), probs, seeds)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens = draw(probs, cutoff, draw_seeds(rows, "cuda"))
    graph.replay()
    first = tokens.clone()
    graph.replay()
    assert (tokens != first).float().mean() > .9
