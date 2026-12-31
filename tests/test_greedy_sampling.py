"""Zero temperature means greedy, whatever the other settings."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gllm.layers import sampler as sampler_module
from gllm.runtime.input_data import InputData
from gllm._worker import Request
from staged_steps import sample_rows

pytestmark = pytest.mark.core


@pytest.mark.parametrize("device", ["cpu"])
def test_zero_temperature_uses_argmax_without_sampling(monkeypatch, device):
    seq = Request(1, [1], [], output_len=4, temperature=0, top_k=20, top_p=0.95)
    assert seq.top_k == 1
    data = SimpleNamespace(**sample_rows([seq]))
    logits = torch.tensor([[2.0, 5.0, 1.0]], device=device)

    def unexpected_sampling(*args):
        pytest.fail("Zero temperature must bypass random sampling")

    monkeypatch.setattr(sampler_module, "_fused_top_k_top_p_sample", unexpected_sampling)
    result, logprobs = sampler_module.Sampler().forward_gpu(
        logits, data, return_logprobs=True, num_logprobs=2
    )
    assert result.tolist() == [1]
    torch.testing.assert_close(logprobs[0], logits.float().log_softmax(-1)[:, 1])


@pytest.mark.parametrize("temperature,top_k", [(0.5, 1), (1.0 + 5e-6, 2)])
@pytest.mark.parametrize("sampled_peer", [False, True])
def test_logprobs_use_the_same_temperature_alone_and_in_a_batch(temperature, top_k, sampled_peer):
    seqs = [Request(1, [1], [], output_len=4, temperature=temperature, top_k=top_k, top_p=0.8)]
    if sampled_peer:
        seqs.append(Request(2, [1], [], output_len=4, temperature=0.75, top_k=2, top_p=1.0))
    data = SimpleNamespace(
        **sample_rows(seqs),
        temperature=torch.tensor([seq.temperature for seq in seqs]),
        top_k=torch.tensor([seq.top_k for seq in seqs]),
        top_p=torch.tensor([seq.top_p for seq in seqs]),
    )
    # Top-p leaves only token 1 even for the near-unit temperature.
    logits = torch.tensor([[0., 2.], [1., 0.]], dtype=torch.bfloat16)[:len(seqs)]
    expected = (logits[0].float() / temperature).log_softmax(-1)
    tokens, (sampled, top_vals, top_ids) = sampler_module.Sampler().forward_gpu(
        logits, data, return_logprobs=True, num_logprobs=2
    )
    assert tokens[0].item() == 1
    assert top_ids[0].tolist() == [1, 0]
    torch.testing.assert_close(sampled[0], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(top_vals[0], expected.flip(0), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu"])
def test_mixed_batch_keeps_zero_temperature_rows_greedy(monkeypatch, device):
    seqs = [
        Request(1, [1], [], output_len=4, temperature=0, top_k=20, top_p=0),
        Request(2, [1], [], output_len=4, temperature=0.5, top_k=3, top_p=0.7),
    ]
    data = SimpleNamespace(
        **sample_rows(seqs),
        temperature=torch.tensor([1.0, 0.5], device=device),
        top_k=torch.tensor([seq.top_k for seq in seqs], device=device),
        top_p=torch.tensor([seq.top_p for seq in seqs], device=device),
    )
    # A tie tests that greedy rows use argmax rather than a top-k sampler's
    # handling of equal probabilities. The sampled row must retain its draw.
    logits = torch.tensor([[5.0, 5.0, 1.0], [1.0, 3.0, 2.0]], device=device)
    expected = torch.stack([logits[0], logits[1] / 0.5]).softmax(-1)

    def sample(probs, top_k, top_p):
        assert torch.isfinite(probs).all()
        torch.testing.assert_close(probs, expected)
        assert top_k.tolist() == [1, 3]
        torch.testing.assert_close(top_p, torch.tensor([1.0, 0.7], device=device))
        return torch.tensor([1, 0], device=device)

    monkeypatch.setattr(sampler_module, "_fused_top_k_top_p_sample", sample)
    result = sampler_module.Sampler().forward_gpu(logits, data)
    assert result.tolist() == [0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_sample_metadata_normalizes_zero_temperature_before_gpu_staging():
    from staged_steps import pack_sampling

    data = InputData.__new__(InputData)
    data.seqs = [
        SimpleNamespace(temperature=0, top_k=20, top_p=0.95),
        SimpleNamespace(temperature=0.5, top_k=20, top_p=0.95),
    ]
    data.memory_manager = SimpleNamespace(
        dtype=torch.float32, vocab_size=32, penalty_pool=SimpleNamespace(gather=lambda seqs, ids, rows, penalties: None)
    )
    sampling = pack_sampling(data.seqs, 32)
    data.row_penalty_cpu, data.row_penalty_row_cpu = sampling[3].view(np.float32), sampling[4]
    data.row_sampling_cpu = sampling.reshape(-1)
    data.row_seq_cpu = np.zeros(len(data.seqs), dtype=np.int64)
    data.staged_dev = SimpleNamespace(sampling=torch.from_numpy(sampling.reshape(-1)).cuda())
    data.row_req_cpu = np.arange(2)
    data.staged_rows = lambda: SimpleNamespace(
        ctx=np.zeros(2), qlen=np.ones(2), samples=np.ones(2), next=np.full(2, -1))
    data = data.sample_rows()
    assert data.top_k.tolist() == [1, 20]
    assert data.temperature.tolist() == [1.0, 0.5]
