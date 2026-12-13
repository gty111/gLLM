import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("tokens,heads,head_dim", [
    (0, 16, 256), (1, 4, 128), (37, 3, 80), (4096, 16, 256),
])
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_strided_attention_output_gate_is_bitwise_exact():
    from gllm.models.qwen3_5 import _apply_strided_attention_output_gate

    torch.manual_seed(29)
    tokens, heads, head_dim = 128, 24, 256
    q_size = heads * head_dim
    kv_size = 4 * head_dim
    qkv = torch.randn(tokens, 2 * q_size + 2 * kv_size, device="cuda", dtype=torch.bfloat16)
    q_gate = qkv[:, : 2 * q_size].view(tokens, heads, 2 * head_dim)
    _, gate = torch.chunk(q_gate, 2, dim=-1)
    attn_out = torch.randn(tokens, q_size, device="cuda", dtype=torch.bfloat16)

    expected = attn_out * torch.sigmoid(gate.reshape(tokens, q_size))
    actual = _apply_strided_attention_output_gate(attn_out, gate)

    assert not gate.is_contiguous()
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)
