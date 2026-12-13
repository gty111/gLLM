import pytest
import torch

from gllm.layers.rotary_embedding import apply_rotary_emb, pack_vision_qkv


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU Triton")
@pytest.mark.parametrize(
    "batch,head_dim,rotary_dim,dtype",
    [
        (1, 72, 72, torch.bfloat16),
        (1, 80, 80, torch.float16),
        (3, 80, 64, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_pack_vision_qkv_matches_eager(batch, head_dim, rotary_dim, dtype):
    seq, heads = 35, 3
    # Split a packed projection with a larger row stride than a single view.
    qkv = torch.randn(seq, batch, 3 * heads * head_dim, dtype=dtype, device="cuda")
    q, k, v = (x.view(seq, batch, heads, head_dim) for x in qkv.chunk(3, dim=-1))
    freqs = torch.randn(seq, rotary_dim // 2, device="cuda")
    cos, sin = freqs.cos(), freqs.sin()
    shape = (batch * seq, heads, head_dim)
    expected = [
        apply_rotary_emb(x.transpose(0, 1).contiguous().float(), cos[:, None], sin[:, None])
        .to(dtype)
        .reshape(shape)
        for x in (q, k)
    ]
    expected.append(v.transpose(0, 1).reshape(shape))

    for actual, reference in zip(pack_vision_qkv(q, k, v, cos, sin), expected):
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
