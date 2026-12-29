import pytest
import torch

from gllm.layers import sampler
from mtp_reference import (
    proposal_probs,
    reference_accept,
    reference_target_probs,
    target_probs,
)
from staged_steps import sample_rows

# The sampling semantics checks run on the host.
pytestmark = pytest.mark.core


@pytest.mark.parametrize("device", ["cpu"])
def test_torch_fallback_returns_original_token_ids(device):
    probs = torch.tensor([[0.1, 0.7, 0.2], [0.6, 0.1, 0.3]], device=device)
    result = sampler._fused_top_k_top_p_sample(
        probs, torch.tensor([1, 1], device=device), torch.tensor([1.0, 1.0], device=device)
    )
    assert result.dtype == torch.int64
    assert result.tolist() == [1, 0]


@pytest.mark.parametrize("device", ["cpu"])
def test_torch_fallback_top_p_and_unbounded_limits(device):
    probs = torch.tensor([[0.1, 0.7, 0.2], [0.0, 0.0, 1.0]], device=device)
    result = sampler._top_k_top_p_torch(
        probs, torch.tensor([3, 0], device=device), torch.tensor([0.5, 0.0], device=device)
    )
    assert result.tolist() == [1, 2]


@pytest.mark.parametrize("device", ["cpu"])
@pytest.mark.parametrize("probabilities,k,p,expected", [
    ([0.5, 0.25, 0.125, 0.125], 2, 0.6, [2 / 3, 1 / 3, 0, 0]),
    ([0.25, 0.25, 0.25, 0.25], 2, 1.0, [0.25] * 4),
    ([0.5, 0.25, 0.25], 3, 0.5, [1, 0, 0]),
    ([1 / 129] * 129, 20, 0.1, [1 / 129] * 129),
    ([0.5, 0.25, 0.25], 2, 1.0, [0.5, 0.25, 0.25]),
    ([0, 0, 1], 0, 0.0, [0, 0, 1]),
], ids=["joint", "top-k-ties", "top-p-equality", "wide-ties",
        "partial-ties", "unbounded"])
def test_torch_fallback_joint_probabilities(
    monkeypatch, device, probabilities, k, p, expected,
):
    from gllm.layers import sampler

    captured = []
    def sample(weights, num_samples):
        assert num_samples == 1
        captured.append(weights.clone())
        return weights.argmax(dim=-1, keepdim=True)

    # Inspect the actual distribution, independently of random draw variance.
    monkeypatch.setattr(torch, "multinomial", sample)
    probs = torch.tensor([probabilities], device=device, dtype=torch.float32)
    result = sampler._fused_top_k_top_p_sample(
        probs, torch.tensor([k], device=device), torch.tensor([p], device=device),
    )
    reference = torch.tensor([expected], device=device, dtype=probs.dtype)
    torch.testing.assert_close(captured[0], reference)
    torch.testing.assert_close(captured[0].sum(dim=-1), torch.ones(1, device=device))
    assert torch.equal(captured[0] > 0, reference > 0)
    assert result.dtype == torch.int64
    assert result.item() == reference.argmax(dim=-1).item()


def _target_reference(logits, temperature, k, p):
    """Enumerate probability groups directly, independently of sort/cumsum."""
    import math

    if k == 1:
        best = max(range(len(logits)), key=lambda i: logits[i])
        return [float(i == best) for i in range(len(logits))]
    maximum = max(logits)
    weights = [math.exp((x - maximum) / temperature) for x in logits]
    total = sum(weights)
    probabilities = [x / total for x in weights]
    limit = len(logits) if k == -1 else k
    selected = []
    for probability in probabilities:
        above = [x for x in probabilities if x > probability]
        selected.append(probability > 0 and len(above) < limit
                        and (p >= 1 or sum(above) < p))
    mass = sum(x for x, keep in zip(probabilities, selected) if keep)
    return [x / mass if keep else 0.
            for x, keep in zip(probabilities, selected)]



@pytest.mark.parametrize("values,temperature,k,p", [
    ([0., -1., -2., -3.], 0.5, 2, .6), ([0., -1., -2., -3.], 2., -1, .95),
    ([0., -1., -2., -3.], 1., 1, .6), ([0.] * 129, 0.5, 2, 1.),
    ([0.] * 129, 1., -1, .95), ([0.] * 129, 2., 2, .6),
])
def test_speculative_target_matches_independent_reference(values, temperature, k, p):
    logits = torch.tensor([values], dtype=torch.float64)
    original = logits.clone()
    actual = target_probs(
        logits, torch.tensor([temperature]),
        torch.tensor([k]), torch.tensor([p], dtype=logits.dtype),
    )
    expected = torch.tensor([_target_reference(values, temperature, k, p)],
                            dtype=actual.dtype)
    torch.testing.assert_close(actual, expected)
    assert torch.equal(actual > 0, expected > 0)
    assert torch.equal(logits, original)


def test_speculative_target_retains_ties_beyond_proposal_window():
    actual = target_probs(
        torch.zeros(1, 129), torch.ones(1),
        torch.tensor([20]), torch.tensor([.1]),
    )
    torch.testing.assert_close(actual, torch.full((1, 129), 1 / 129))


def test_proposal_probabilities_follow_token_ids_and_positions():
    from gllm.layers.sampling_kernels import ProposalDist

    probs = torch.tensor([
        [[.7, .3, 0., 0., 0.], [.1, 0., .4, .5, 0.]],
        [[0., .1, .7, 0., .2], [.1, .9, 0., 0., 0.]],
        [[1., 0., 0., 0., 0.], [0., 0., 0., 0., 1.]],
    ])
    cutoff = torch.tensor([[.3, .4], [.2, 0.], [1., 1.]])
    dense = torch.where(probs >= cutoff[..., None], probs, 0.)
    mass = dense.sum(-1)
    q = ProposalDist(probs.transpose(0, 1), cutoff, mass)
    dense = dense / mass[..., None]
    torch.testing.assert_close(proposal_probs(q), dense)
    # The second request's second draft is below its cutoff.
    drafts = torch.tensor([[0, 0], [2, 1], [0, 4]])
    torch.testing.assert_close(q.at(drafts), dense.gather(2, drafts[..., None]).squeeze(-1))
    torch.testing.assert_close(q.rows(1, 3).at(drafts[1:]), q.at(drafts)[1:])
    torch.testing.assert_close(q.rows(0, 3, 1).at(drafts[:, :1]), q.at(drafts)[:, :1])


@pytest.mark.parametrize("context", ["solo", "sampled_peer", "greedy_peer"])
def test_target_temperature_boundary_matches_ordinary_entry(monkeypatch, context):
    from types import SimpleNamespace
    seqs = [SimpleNamespace(temperature=1.+5e-6, top_k=4, top_p=1.)]
    values = [[0., -1., -2., -3.]]
    if context != "solo":
        seqs.append(SimpleNamespace(temperature=.6, top_p=1.,
                                   top_k=1 if context == "greedy_peer" else 4))
        values.append([-.5, .2, 1., -1.])
    logits = torch.tensor(values)
    temps = torch.tensor([s.temperature for s in seqs])
    ks = torch.tensor([s.top_k for s in seqs])
    ps = torch.ones(len(seqs))
    ps[0] = logits[0].softmax(-1)[0]
    data = SimpleNamespace(seqs=seqs, temperature=temps, top_k=ks, top_p=ps,
                           **sample_rows(seqs))
    captured = []
    def sample(weights, count):
        assert count == 1
        captured.append(weights.clone())
        return weights.argmax(-1, keepdim=True)
    monkeypatch.setattr(torch, "multinomial", sample)
    ordinary = sampler.Sampler()
    tokens = ordinary.forward_gpu(logits.clone(), data)
    expected = captured[0]
    for i, k in enumerate(ks.tolist()):
        if k == 1:
            expected[i].zero_()
            expected[i, tokens[i]] = 1.
    actual = target_probs(logits, temps, ks, ps)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("chunk_requests", [1, 3])
@pytest.mark.parametrize("width", [1, 3])
def test_target_chunking_preserves_each_temperature(chunk_requests, width):
    from gllm.speculative.mtp import MtpMixin
    from gllm.layers.sampling_kernels import ProposalDist

    runner = MtpMixin()
    vocab = 4
    runner._TARGET_P_CHUNK_BYTES = (
        runner._TARGET_P_BYTES_PER_ELEMENT * vocab * width * chunk_requests
    )
    logits = torch.tensor([[0., -1., -2., -3.]] * 3)
    temps = torch.tensor([1.+5e-6, 1., .6])
    ks, ps = torch.full((3,), 4), torch.ones(3)
    k = width - 1
    # Every draft is token 1, certain under q: p(1)/q(1) against the uniform
    # just below and above shows which transform each request's p took.
    p = reference_target_probs(logits, temps, ks, ps)[:, 1:2]
    q = ProposalDist(torch.tensor([0., 1., 0., 0.]).expand(k, 3, vocab),
                     torch.zeros(3, k), torch.ones(3, k))
    for uniform, count in ((torch.nextafter(p, torch.zeros(())), k), (p, 0)):
        accepted, _ = runner._mtp_target_accept(
            logits.repeat_interleave(width, dim=0), temps.repeat_interleave(width),
            ks.repeat_interleave(width), ps.repeat_interleave(width),
            torch.ones((3, k), dtype=torch.int64), q if k else None, uniform.expand(3, k),
        )
        assert accepted.tolist() == [count] * 3


@pytest.mark.parametrize("sampled_peer", [False, True])
def test_greedy_token_does_not_depend_on_sampled_peers(sampled_peer):
    """Scaling these BF16 logits by .6 in BF16 would tie them."""
    from types import SimpleNamespace
    seqs = [SimpleNamespace(temperature=.6, top_k=1, top_p=1.),
            SimpleNamespace(temperature=1., top_k=2 if sampled_peer else 1, top_p=1.)]
    logits = torch.tensor([[1.21875, 1.2265625], [0., -1.]], dtype=torch.bfloat16)
    data = SimpleNamespace(seqs=seqs, **sample_rows(seqs),
                           temperature=torch.tensor([.6, 1.]),
                           top_k=torch.tensor([s.top_k for s in seqs]),
                           top_p=torch.ones(2))
    tokens = sampler.Sampler().forward_gpu(logits.clone(), data)
    actual = target_probs(logits, data.temperature, data.top_k, data.top_p)
    assert tokens[0].item() == 1
    assert actual[0].tolist() == [0., 1.]


@pytest.mark.parametrize("device", ["cpu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("top_k", [2, 64])
@pytest.mark.parametrize("top_p", [.9])
def test_target_matches_reference_and_independent_groups(device, dtype, top_k, top_p):
    values = [[2.-i/16 for i in range(129)], [0.]*129]
    logits = torch.tensor(values, dtype=dtype, device=device)
    temps = torch.full((2,), .6, device=device)
    ks = torch.full((2,), top_k, dtype=torch.int32, device=device)
    ps = torch.full((2,), top_p, device=device)
    original = logits.clone()
    p = target_probs(logits, temps, ks, ps)
    expected = reference_target_probs(logits, temps, ks, ps)
    assert torch.equal(p > 0, expected > 0)
    torch.testing.assert_close(p, expected, atol=1e-7, rtol=1e-6)
    assert torch.equal(logits, original)
    assert p[1].gt(0).all()


def test_target_routing_reads_staged_parameters():
    from types import SimpleNamespace
    from gllm.speculative.mtp import MtpMixin
    from staged_steps import staged_verify_step

    runner = MtpMixin()
    runner.memory_manager = SimpleNamespace(vocab_size=129, dtype=torch.float32)

    def routing(*settings):
        seqs = [SimpleNamespace(temperature=t, top_k=k, top_p=1.) for t, k in settings]
        runner._mtp_staged_step = staged_verify_step(seqs, 129, 2, ctx=[1] * len(seqs),
                                                     device="cpu")
        temps, _, top_ps, has_greedy = runner._mtp_target_sampling(len(seqs))
        assert temps.dtype == top_ps.dtype == torch.float32
        return temps.tolist(), has_greedy

    assert routing((1., -1)) == ([1.], False)
    assert routing((1., 20), (.5, 20)) == ([1., .5], False)
    # Temperature zero stages top-k 1 at temperature 1 whatever the
    # request's own top-k.
    assert routing((0., 64), (1., -1)) == ([1., 1.], True)


@pytest.mark.parametrize("k,chunk_requests", [(0, 1), (1, 1), (3, 3)])
def test_target_accept_draws_from_the_residual_in_every_chunk(k, chunk_requests):
    from gllm.speculative.mtp import MtpMixin
    from gllm.layers.sampling_kernels import ProposalDist

    runner = MtpMixin()
    n, width, vocab = 3, k+1, 4
    logits = torch.tensor([[2., 1., 0., -1.], [0.]*4, [0., -1., -2., -3.]])
    logits = logits.repeat_interleave(width, 0)
    temps = torch.ones(n*width)
    ks, ps = torch.full((n*width,), 2), torch.ones(n*width)
    drafts = torch.zeros(n, k, dtype=torch.long)
    q = ProposalDist(torch.tensor([.8, .2, 0., 0.]).expand(k, n, vocab),
                     torch.zeros(n, k), torch.ones(n, k)) if k else None
    uniforms = torch.full((n, k), .99)
    runner._TARGET_P_CHUNK_BYTES = runner._TARGET_P_BYTES_PER_ELEMENT * vocab * width * chunk_requests
    expected_na, weights = reference_accept(logits, temps, ks, ps, drafts, q, uniforms)
    for _ in range(20):
        accepted, tokens = runner._mtp_target_accept(logits, temps, ks, ps, drafts, q, uniforms)
        assert torch.equal(accepted, expected_na)
        assert (weights.gather(1, tokens[:, None]) > 0).all()


def test_certain_drafts_accept_as_a_one_hot_proposal():
    """A row without a stored q had certain drafts: accepted with the target's own
    probability of it, and never drawn again after its rejection."""
    from gllm.speculative.mtp import MtpMixin
    from gllm.layers.sampling_kernels import ProposalDist

    n, k, vocab = 64, 3, 5
    generator = torch.Generator().manual_seed(5)
    logits = torch.randn(n * (k + 1), vocab, generator=generator)
    temps, ps = torch.ones(n * (k + 1)), torch.ones(n * (k + 1))
    ks = torch.full((n * (k + 1),), vocab)
    drafts = logits.view(n, k + 1, vocab)[:, :k].argmax(-1)
    u = torch.rand((n, k), generator=generator)
    onehot = ProposalDist(torch.nn.functional.one_hot(drafts.t(), vocab).float(),
                          torch.zeros(n, k), torch.ones(n, k))
    expected_na, weights = reference_accept(logits, temps, ks, ps, drafts, onehot, u)
    store = ProposalDist(torch.zeros(k, 1, vocab), torch.zeros(1, k), torch.zeros(1, k),
                         torch.full((n,), -1))
    for _ in range(10):
        accepted, tokens = MtpMixin()._mtp_target_accept(logits, temps, ks, ps, drafts, store, u)
        assert torch.equal(accepted, expected_na)
        assert (weights.gather(1, tokens[:, None]) > 0).all()
        rejected = accepted < k
        assert (tokens[rejected] != drafts[rejected, accepted[rejected]]).all()


@pytest.mark.parametrize("dtype,direction", [
    (torch.float32, -1), (torch.bfloat16, 0), (torch.float32, 1),
])
def test_target_preserves_top_p_boundary_and_scaled_greedy(dtype, direction):
    logits = torch.tensor([[0., -.5, -1., -5.], [1.21875, 1.2265625, -1000., -1000.]], dtype=dtype)
    temps = torch.tensor([1., .6])
    ps = logits[0].softmax(-1)[:1].repeat(2)
    if direction:
        ps = torch.nextafter(ps, torch.full_like(ps, 0. if direction < 0 else float("inf")))
    ks = torch.tensor([2, 1])
    actual = target_probs(logits, temps, ks, ps)
    expected = reference_target_probs(logits, temps, ks, ps)
    assert torch.equal(actual > 0, expected > 0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_draft_store_hands_rows_from_draft_to_verify():
    from gllm.speculative.pipeline import DraftStore
    from gllm.layers.sampling_kernels import ProposalDist

    k, vocab = 2, 5
    store = DraftStore(3, k, vocab, torch.float32, torch.device("cpu"))
    q = lambda *v: ProposalDist(  # noqa: E731
        torch.tensor(v).view(1, -1, 1).expand(k, -1, vocab),
        torch.tensor(v).view(-1, 1).expand(-1, k), torch.ones(len(v), k))
    store.put([7, 9], q(1., 2.))
    rows = store.take([9, 4, 7])
    assert rows[1] == -1 and store.room() == 3
    picked = store.dist_at(torch.tensor(rows))
    assert picked.probs[:, picked.index[0]].eq(2).all() and picked.cutoff[picked.index[2]].eq(1).all()
    # Taken once: a later step of the same request finds none.
    assert store.take([7, 9]) == [-1, -1]
    store.put([1, 2, 3], q(3., 4., 5.))
    assert store.room() == 0 and len(set(store.take([1, 2, 3]))) == 3
