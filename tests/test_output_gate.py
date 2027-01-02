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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_kv_only_pass_stores_what_forward_stores_without_attending():
    from types import SimpleNamespace

    from gllm.models.qwen3_5 import Qwen3_5FullAttention

    config = SimpleNamespace(
        hidden_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        rms_norm_eps=1e-6, attn_output_gate=True, attention_bias=False,
        max_position_embeddings=1024, rope_parameters={"rope_type": "default", "rope_theta": 1e4},
    )
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        layer = Qwen3_5FullAttention(config, 0)
    finally:
        torch.set_default_dtype(dtype)
    torch.manual_seed(3)
    for parameter in layer.parameters():
        parameter.normal_(std=0.02)
    stored, attended = [], []

    def store(cache_id, k, v, slots):
        stored.append((k.clone(), v.clone(), slots))

    def attend(q, input_data, out=None):
        attended.append(1)
        return q

    layer.attn.attend = attend
    slots = torch.arange(12, device="cuda")
    data = SimpleNamespace(
        memory_manager=SimpleNamespace(segment=object(), batch_store=store),
        get_position=lambda: slots + 100, get_slot_mapping=lambda: slots,
    )
    x = torch.randn(12, 256, device="cuda", dtype=torch.bfloat16)
    layer(data, x)
    assert attended == [1]
    assert layer.write_kv(data, x) is None
    assert attended == [1]
    for full, kv_only in zip(*stored):
        assert torch.equal(full, kv_only)
