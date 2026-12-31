"""DeepSeek V3.2 DSA selection through the shared sparse backend.

The batch layout (position -> slot map, masks, indexer kernel schedule) is
built once per prepared forward and reused by every DSA layer. These tests
check that the selected slots are exactly those of the per-layer formula and
that only a prepared forward shares the layout.
"""

from types import SimpleNamespace

import pytest
import torch

deep_gemm = pytest.importorskip("deep_gemm")

PAGE, DIM, HEADS, TOPK, PAGES = 64, 128, 64, 128, 24


def _reference(q_idx, weights, cache, block_table, lens, indexer):
    """The per-layer selection every DSA layer used to compute in full."""
    rows = q_idx.shape[0]
    qf = q_idx.float().reshape(rows, HEADS, DIM // 128, 128)
    q_scale = qf.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0
    q_scale = torch.exp2(torch.ceil(torch.log2(q_scale)))
    q_fp8 = (qf / q_scale).clamp(-448, 448).to(torch.float8_e4m3fn).reshape(rows, HEADS, DIM)
    w = (weights.float() * q_scale.reshape(rows, HEADS) * indexer.softmax_scale).contiguous()
    max_len = block_table.shape[1] * PAGE
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    sched = deep_gemm.get_paged_mqa_logits_metadata(lens.unsqueeze(-1), PAGE, sm)
    logits = deep_gemm.fp8_paged_mqa_logits(
        q_fp8.unsqueeze(1), cache.view(PAGES, PAGE, 1, 132), w, lens.unsqueeze(-1),
        block_table, sched, max_len, clean_logits=False,
    )
    pos = torch.arange(max_len, device="cuda")
    slots = (block_table[:, pos // PAGE] * PAGE + pos % PAGE).to(torch.int32)
    valid = pos[None] < lens[:, None]
    sel = logits.masked_fill(~valid, float("-inf")).topk(min(TOPK, max_len), dim=-1).indices
    out = torch.where(torch.gather(valid, 1, sel), torch.gather(slots, 1, sel), -1)
    full = torch.full((rows, TOPK), -1, dtype=torch.int32, device="cuda")
    full[:, : sel.shape[1]] = out
    return full


def _setup(layers=2):
    from gllm import _custom_ops as ops

    torch.manual_seed(3)
    caches = []
    for _ in range(layers):
        cache = torch.zeros(PAGES, PAGE * 132, dtype=torch.uint8, device="cuda")
        keys = torch.randn(PAGES * PAGE, DIM, device="cuda", dtype=torch.bfloat16)
        slots = torch.arange(PAGES * PAGE, device="cuda", dtype=torch.int64)
        ops.store_index_k_fp8(keys, cache, slots, PAGE, DIM, use_ue8m0=True)
        caches.append(cache)
    segment = SimpleNamespace(
        index_k_fp8_cache=caches, page_size=PAGE, index_head_dim=DIM, index_fp8_bytes=132
    )
    indexer = SimpleNamespace(
        index_topk=TOPK, n_heads=HEADS, softmax_scale=DIM**-0.5, use_ue8m0=True
    )
    attention = [SimpleNamespace(cache_id=i, indexer=indexer) for i in range(layers)]
    return segment, indexer, attention


def _table(rows, cols):
    order = torch.randperm(PAGES, device="cuda")[: rows * cols].int()
    return order.view(rows, cols).contiguous()


def _prepare(input_data):
    from gllm.layers.attention.sparse.deepseek import DSA_BACKEND

    plan = SimpleNamespace(sparse_attention_metadata=None)
    input_data.forward_metadata_plan = plan
    plan.sparse_attention_metadata = DSA_BACKEND.prepare_metadata(input_data, plan)
    return plan.sparse_attention_metadata


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_decode_selection_matches_per_layer_formula_and_is_shared():
    from gllm.models.deepseek_v32 import DeepseekV32MLAAttention as Attn

    segment, indexer, attention = _setup()
    lens = torch.tensor([1, 70, 200, 383], dtype=torch.int32, device="cuda")
    table = _table(4, 6)
    decode = SimpleNamespace(block_table=table, seq_lens=lens)
    metadata = SimpleNamespace(decode=decode, num_decodes=4)
    input_data = SimpleNamespace(
        forward_metadata_plan=None, metadata=metadata, memory_manager=SimpleNamespace(segment=segment))
    q = torch.randn(4, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    w = torch.rand(4, HEADS, device="cuda")

    unprepared = [Attn._select_topk_decode_fp8(a, input_data, q, w) for a in attention]
    memo = _prepare(input_data)
    prepared = [Attn._select_topk_decode_fp8(a, input_data, q, w) for a in attention]
    assert len(memo.values) == 1  # both layers read one layout
    for layer, (a, b) in enumerate(zip(unprepared, prepared)):
        expected = _reference(q, w, segment.index_k_fp8_cache[layer], table, lens, indexer)
        assert torch.equal(a, expected) and torch.equal(b, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_verify_selection_matches_per_query_causal_formula():
    from gllm.models.deepseek_v32 import DeepseekV32MLAAttention as Attn

    segment, indexer, attention = _setup()
    qlen = 3
    lens = torch.tensor([3, 90, 257], dtype=torch.int32, device="cuda")
    table = _table(3, 5)
    prefill = SimpleNamespace(block_table=table, seq_lens=lens)
    input_data = SimpleNamespace(
        forward_metadata_plan=None, metadata=SimpleNamespace(prefill=prefill), memory_manager=SimpleNamespace(segment=segment)
    )
    rows = 3 * qlen
    q = torch.randn(rows, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    w = torch.rand(rows, HEADS, device="cuda")
    per_query = ((lens - qlen)[:, None] + torch.arange(qlen, device="cuda") + 1).reshape(-1).int()
    expanded = table.repeat_interleave(qlen, dim=0).contiguous()

    memo = _prepare(input_data)
    for layer, a in enumerate(attention):
        actual = Attn._select_topk_verify_fp8(a, input_data, q, w)
        expected = _reference(q, w, segment.index_k_fp8_cache[layer], expanded, per_query, indexer)
        assert torch.equal(actual, expected)
    assert len(memo.values) == 1


def test_unprepared_dsa_forwards_never_share_layout():
    """Draft chains advance seq_lens in place without new metadata; an
    unprepared forward must not see a previous forward's layout."""
    from gllm.layers.attention.sparse.deepseek import DSA_BACKEND

    holder = SimpleNamespace(forward_metadata_plan=None, metadata=object())
    assert DSA_BACKEND.memo(holder) is not DSA_BACKEND.memo(holder)
    memo = _prepare(holder)
    assert DSA_BACKEND.memo(holder) is memo
