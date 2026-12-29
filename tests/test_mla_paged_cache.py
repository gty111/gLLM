"""The MLA caches of one layer, whose pages lie an arena page apart."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch

from gllm.layers.attention.mla import MLAAttention
from gllm.runtime.cache_segments import Segment
from gllm.runtime.memory_manager import MemoryManager
from staged_steps import arena_for

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
LAYERS, PAGE, LORA, ROPE, INDEX, PAGES = 3, 4, 128, 64, 128, 6
DIM = LORA + ROPE


def _manager(fp8, device):
    manager = MemoryManager(
        0.9, num_layers=LAYERS, dtype=torch.bfloat16, page_size=PAGE, kv_head_num=1,
        kv_head_dim=DIM, vocab_size=32, use_mla=True, index_head_dim=INDEX,
        index_key_fp8=True, qk_rope_head_dim=ROPE, mla_cache_fp8=fp8,
    )
    layout = manager._kv_cache_layout()
    _, caches = arena_for([layout], PAGES * layout.entry_bytes, device=device)
    manager.segment = Segment(
        LAYERS, PAGE, 1, DIM, True, caches[layout.name], index_head_dim=INDEX,
        mla_cache_fp8=fp8, index_key_fp8=True,
    )
    for cache in manager.segment.kv_cache + manager.segment.index_k_cache:
        cache.zero_()
    return manager


SLOTS = [5, 21, 2, 8]  # pages 1, 5, 0, 2


def test_index_keys_go_to_their_layer_and_slot():
    manager = _manager(False, "cpu")
    keys = torch.randn(len(SLOTS), INDEX, dtype=torch.bfloat16)
    manager.store_index_k(1, keys, torch.tensor(SLOTS))
    for layer, cache in enumerate(manager.segment.index_k_cache):
        assert int(cache.any(-1).sum()) == (len(SLOTS) if layer == 1 else 0)
    stored = manager.segment.index_k_cache[1]
    for key, slot in zip(keys, SLOTS):
        assert torch.equal(stored[slot // PAGE, slot % PAGE], key)


@pytest.mark.parametrize("fp8", [False, True])
def test_pages_lie_a_whole_number_of_latents_apart(fp8):
    cache = _manager(fp8, "cpu").segment.kv_cache[0]
    assert cache.stride(0) % cache.shape[-1] == 0


def test_latent_rows_reach_every_layer_in_place():
    manager = _manager(False, "cpu")
    slots = torch.tensor([[*SLOTS, -1]], dtype=torch.int32)
    for layer, cache in enumerate(manager.segment.kv_cache):
        for slot in SLOTS:
            cache[slot // PAGE, slot % PAGE] = 100 * layer + slot
        rows, indices = MLAAttention._latent_rows(cache, slots)
        assert rows.data_ptr() == cache.data_ptr()
        assert indices.dtype == torch.int32 and indices[0, -1] == -1
        expected = torch.tensor([100.0 * layer + s for s in SLOTS]).bfloat16()
        assert torch.equal(rows[indices[0, :-1].long()][:, 0], expected)


@cuda
@pytest.mark.parametrize("fp8", [False, True])
@torch.inference_mode()
def test_stored_latents_read_back_from_their_layer(fp8):
    from gllm import _custom_ops as ops

    torch.manual_seed(0)
    manager = _manager(fp8, "cuda")
    caches = manager.segment.kv_cache
    latent = torch.randn(len(SLOTS), LORA, device="cuda", dtype=torch.bfloat16)
    rope = torch.randn(len(SLOTS), ROPE, device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor(SLOTS, device="cuda")
    before = [caches[0].clone(), caches[2].clone()]
    if fp8:
        ops.concat_and_cache_mla_fp8(latent, rope, caches[1], slots)
    else:
        ops.concat_and_cache_mla(latent, rope, caches[1], slots, "auto", latent)
    # A layer's neighbours in the page keep their bytes.
    assert torch.equal(caches[0].view(torch.uint8), before[0].view(torch.uint8))
    assert torch.equal(caches[2].view(torch.uint8), before[1].view(torch.uint8))

    expected = torch.cat([latent, rope], -1)
    out = torch.empty(2, DIM, device="cuda", dtype=torch.bfloat16)
    # Two one-token sequences starting at the slots 5 (page 1) and 21 (page 5).
    table = torch.tensor([[1], [5]], dtype=torch.int32, device="cuda")
    bounds = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    starts = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    if fp8:
        ops.gather_and_dequant_mla_fp8(caches[1], out, table, bounds, 2, LORA, ROPE, starts)
        rows = ops.dequant_mla_fp8_slots(caches[1], slots, LORA, ROPE)
        torch.testing.assert_close(rows, expected, atol=0.02, rtol=0.07)
        assert torch.equal(out, rows[:2])
        assert torch.equal(rows[:, LORA:], rope)
    else:
        ops.gather_and_maybe_dequant_cache(
            caches[1], out, table, bounds, 2, "auto", latent, starts)
        assert torch.equal(out, expected[:2])


@cuda
@pytest.mark.parametrize("fp8", [False, True])
@torch.inference_mode()
def test_gather_reads_pages_past_int32_element_offsets(fp8):
    from gllm import _custom_ops as ops

    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    stored = LORA + 4 + 2 * ROPE if fp8 else DIM
    shape = (PAGE, 1, stored) if fp8 else (PAGE, stored)
    stride = 2**20
    page = 2**31 // stride + 1
    total = (page + 1) * stride
    if torch.cuda.mem_get_info()[0] < total * dtype.itemsize + (1 << 30):
        pytest.skip("not enough free GPU memory for a > 2**31-element view")
    arena = torch.zeros(total * dtype.itemsize, dtype=torch.uint8, device="cuda").view(dtype)
    inner = (stored, stored, 1) if fp8 else (stored, 1)
    cache = arena.as_strided((page + 1, *shape), (stride, *inner))
    latent = torch.randn(1, LORA, device="cuda", dtype=torch.bfloat16)
    rope = torch.randn(1, ROPE, device="cuda", dtype=torch.bfloat16)
    slot = torch.tensor([page * PAGE + 2], device="cuda")
    out = torch.zeros(1, DIM, device="cuda", dtype=torch.bfloat16)
    table = torch.tensor([[page]], dtype=torch.int32, device="cuda")
    bounds = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    starts = torch.tensor([2], dtype=torch.int32, device="cuda")
    if fp8:
        ops.concat_and_cache_mla_fp8(latent, rope, cache, slot)
        ops.gather_and_dequant_mla_fp8(cache, out, table, bounds, 1, LORA, ROPE, starts)
        assert torch.equal(out, ops.dequant_mla_fp8_slots(cache, slot, LORA, ROPE))
    else:
        ops.concat_and_cache_mla(latent, rope, cache, slot, "auto", latent)
        ops.gather_and_maybe_dequant_cache(cache, out, table, bounds, 1, "auto", latent, starts)
    assert torch.equal(out[:, LORA:], rope)
    torch.testing.assert_close(out[:, :LORA], latent, atol=0.02, rtol=0.07)


def test_mla_backbone_embeds_text_for_the_piecewise_graphs():
    from gllm.models.deepseek_v2 import DeepseekV2Model

    assert callable(getattr(DeepseekV2Model, "embed_input_ids", None))


def test_prefill_selection_ignores_the_scores_the_kernel_leaves_unwritten(monkeypatch):
    from gllm.models.deepseek_v32 import DeepseekV32MLAAttention

    def fp8_mqa_logits(q, kv, weights, ks, ke, clean_logits=False):
        scores = torch.arange(6.0).repeat(q.shape[0], 1)
        return scores.masked_fill(torch.arange(6) >= ke.unsqueeze(1), 1e9)

    monkeypatch.setitem(sys.modules, "deep_gemm", NS(fp8_mqa_logits=fp8_mqa_logits))
    layer = NS(layer_id=0, indexer=NS(index_topk=2, softmax_scale=1.0, use_ue8m0=False))
    memory = NS(segment=NS(index_k_cache=[torch.randn(4, 4, 128)]))
    prefill = NS(
        block_table=torch.tensor([[2, 1]]), query_start_loc=torch.tensor([0, 6]),
        seq_lens=torch.tensor([6]), context_lens=torch.tensor([0]),
    )
    step = NS(memory_manager=memory, metadata=NS(prefill=prefill))
    chosen = DeepseekV32MLAAttention._select_topk_prefill_fp8(
        layer, step, torch.randn(6, 2, 128), torch.ones(6, 2)
    )
    # Slots of the positions 0..5 are 8..11, 4, 5; a query sees up to its own.
    assert [sorted(row) for row in chosen.tolist()] == [
        [-1, 8], [8, 9], [9, 10], [10, 11], [4, 11], [4, 5]]


def test_the_projections_are_split_at_load_and_not_in_a_forward():
    heads, latent, nope, value = 2, 6, 3, 5
    weight = torch.randn(heads * (nope + value), latent)
    layer = object.__new__(MLAAttention)
    vars(layer).update(
        num_heads=heads, kv_lora_rank=latent, qk_nope_head_dim=nope, qk_rope_head_dim=1,
        v_head_dim=value, W_UK_T=None, W_UV=None,
        kv_b_proj=NS(
            input_size_per_partition=latent, weight=weight,
            quant_method=lambda x, w, bias: x @ w.T),
    )
    q = torch.randn(4, heads, nope + 1)
    # A split on first use would be recorded, not run, inside a graph capture.
    with pytest.raises(AttributeError):
        layer._absorb_q_latent(q)
    layer.process_weights()
    up = weight.view(heads, nope + value, latent)[:, :nope]
    expected = torch.einsum("bhp,hpl->bhl", q[..., :nope], up)
    torch.testing.assert_close(layer._absorb_q_latent(q)[..., :latent], expected)
