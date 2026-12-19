from types import SimpleNamespace

import pytest
import torch

from gllm.layers.attention.qkv_backends import SDPAAttentionBackend


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@torch.inference_mode()
def test_sdpa_paged_attention_with_cached_prefix_and_grouped_heads():
    device = "cuda"
    attention = SDPAAttentionBackend(model_max_length=8, max_running_seqs=2)
    block_table = torch.tensor([[2, 0], [1, 0]], dtype=torch.int32, device=device)
    k_cache = torch.randn(3, 4, 2, 16, device=device)
    v_cache = torch.randn_like(k_cache)
    q = torch.randn(3, 4, 16, device=device)
    input_data = SimpleNamespace(
        get_block_table=lambda: block_table,
        query_start_loc_cpu=torch.tensor([0, 2, 3]),
        row_ctx_cpu=torch.tensor([3, 2]),
    )
    metadata = attention.prepare_metadata(input_data, SimpleNamespace(batch_size=2))
    actual = attention.forward(q, k_cache, v_cache, metadata, 0.25)

    def reference(query, pages, total, prefix):
        key = k_cache[pages].flatten(0, 1)[:total].repeat_interleave(2, dim=1)
        value = v_cache[pages].flatten(0, 1)[:total].repeat_interleave(2, dim=1)
        scores = torch.einsum("qhd,khd->hqk", query, key) * 0.25
        positions = torch.arange(total, device=device)
        mask = positions[None, :] > positions[prefix:total, None]
        probs = scores.masked_fill(mask, -torch.inf).softmax(dim=-1)
        return torch.einsum("hqk,khd->qhd", probs, value)

    expected = torch.cat((
        reference(q[:2], [2, 0], 5, 3),
        reference(q[2:], [1], 3, 2),
    ))
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
