import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens", [0, 1, 37, 4096])
@pytest.mark.parametrize("heads,head_dim", [(16, 256), (4, 128), (3, 80)])
@torch.inference_mode()
def test_sigmoid_output_gate_matches_strided_reference(tokens, heads, head_dim):
    from gllm.layers.ops.output_gate import sigmoid_output_gate

    torch.manual_seed(0)
    # Fused projection: per head [q | gate], then k and v columns.
    proj = torch.randn(tokens, heads * 2 * head_dim + 512, device="cuda", dtype=torch.bfloat16)
    gate = proj[:, : heads * 2 * head_dim].view(tokens, heads, 2 * head_dim)[..., head_dim:]
    attn = torch.randn(tokens, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    expected = (attn * gate.sigmoid()).reshape(tokens, heads * head_dim)
    actual = sigmoid_output_gate(attn, gate)
    assert actual.shape == (tokens, heads * head_dim) and actual.is_contiguous()
    # The sigmoid itself may differ from the eager one by a BF16 rounding step.
    torch.testing.assert_close(actual, expected, atol=8e-3, rtol=8e-3)
    if tokens:
        assert (actual != expected).float().mean() < 1e-3
