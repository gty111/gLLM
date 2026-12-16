"""FP8 (float8_e4m3fn) K/V cache: codec, QSA cache publication and attention."""

import pytest
import torch
import triton
import triton.language as tl

from test_sparse_attention_fused import reference

from gllm.layers.attention.paged_sparse import (
    fp8_prefill_staging_pages,
    paged_sparse_attention,
    stage_prefill_fp8_kv,
)
from gllm.layers.ops.fp8_e4m3 import E4M3_HALF_SCALE, e4m3_to_half, float_to_e4m3

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
_SM100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="SM100 required",
)
FP8 = torch.float8_e4m3fn


@triton.jit
def _codec(X, Encoded, Bits, Decoded, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Encoded + i, float_to_e4m3(tl.load(X + i, i < N, 0)), i < N)
    tl.store(Decoded + i, e4m3_to_half(tl.load(Bits + i, i < 256, 0)).to(tl.float32), i < 256)


def _quantize(x, scale):
    return (x.float() / scale).clamp(-448, 448).to(FP8)


@_CUDA
@torch.inference_mode()
def test_codec_matches_torch_conversion():
    torch.manual_seed(3)
    magnitudes = torch.logspace(-12, 10, 40000, base=2, device="cuda")
    signs = torch.where(torch.rand_like(magnitudes) < 0.5, -1.0, 1.0)
    special = torch.tensor(
        [0.0, -0.0, 448.0, -448.0, 464.0, 1e6, -1e6, 2.0**-6, 2.0**-9, 2.0**-10, 2.0**-11],
        device="cuda",
    )
    x = torch.cat((magnitudes * signs, special))
    n = x.numel()
    encoded = torch.empty(n, dtype=torch.uint8, device="cuda")
    bits = torch.arange(256, dtype=torch.uint8, device="cuda")
    decoded = torch.empty(256, dtype=torch.float32, device="cuda")
    block = 1024
    _codec[(triton.cdiv(max(n, 256), block),)](x, encoded, bits, decoded, n, block)
    expected = x.clamp(-448, 448).to(FP8).view(torch.uint8)
    assert torch.equal(encoded, expected)
    finite = (bits & 0x7F) != 0x7F
    torch.testing.assert_close(
        decoded[finite] * E4M3_HALF_SCALE, bits.view(FP8).float()[finite], atol=0, rtol=0
    )


@_CUDA
@pytest.mark.parametrize(
    "rows,heads,kv_heads,dim,width", [(32, 6, 1, 256, 2051), (257, 8, 2, 64, 131)]
)
@pytest.mark.parametrize("k_scale,v_scale", [(0.5, 0.25), (0.37, 1.9)])
@torch.inference_mode()
def test_sparse_gqa_reads_fp8_cache(rows, heads, kv_heads, dim, width, k_scale, v_scale):
    torch.manual_seed(17)
    k = torch.randn((160, 16, kv_heads, dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn((rows, heads, dim), device="cuda", dtype=k.dtype)
    table = torch.randperm(160, device="cuda").reshape(2, 80).int()
    requests = (torch.arange(rows, device="cuda") % 2).int()
    selected = torch.randint(0, 1280, (rows, width), device="cuda", dtype=torch.int64)
    selected[:, width // 2 :] = -1
    selected[0].fill_(-1)
    k8, v8 = _quantize(k, k_scale), _quantize(v, v_scale)
    k32, v32 = k8.float() * k_scale, v8.float() * v_scale
    scale = dim**-0.5
    actual = paged_sparse_attention(
        q, k8, v8, table, selected, requests, page_size=16, scale=scale,
        k_scale=k_scale, v_scale=v_scale,
    )
    torch.testing.assert_close(
        actual, reference(q, k32, v32, table, selected, requests), atol=2e-3, rtol=1e-2
    )
    # A complete causal prefix read straight from the page table.
    positions = torch.randint(0, 1280, (rows,), device="cuda")
    actual = paged_sparse_attention(
        q, k8, v8, table, None, requests, page_size=16, scale=scale,
        causal_positions=positions, k_scale=k_scale, v_scale=v_scale,
    )
    prefix = torch.arange(1280, device="cuda").expand(rows, -1)
    prefix = torch.where(prefix <= positions[:, None], prefix, -1)
    torch.testing.assert_close(
        actual, reference(q, k32, v32, table, prefix, requests), atol=2e-3, rtol=1e-2
    )


@_CUDA
@torch.inference_mode()
def test_qsa_stages_ragged_fp8_pages():
    torch.manual_seed(33)
    page_size, kv_heads, dim = 16, 2, 256
    page_counts = (1024, 256, 256, 256)
    pages = sum(page_counts)
    capacity = fp8_prefill_staging_pages(page_size, kv_heads, dim)
    assert pages <= capacity < len(page_counts) * max(page_counts)

    shape = (pages, page_size, kv_heads, dim)
    k_scale, v_scale = 0.5, 0.25
    keys = _quantize(torch.randn(shape, device="cuda", dtype=torch.bfloat16), k_scale)
    values = _quantize(torch.randn(shape, device="cuda", dtype=torch.bfloat16), v_scale)
    table = torch.full((4, 1056), -1, dtype=torch.int32, device="cuda")[:, :1024]
    physical_pages = torch.randperm(pages, device="cuda", dtype=torch.int32)
    offsets = [0]
    for row, count in enumerate(page_counts):
        table[row, :count] = physical_pages[offsets[-1]:offsets[-1] + count]
        offsets.append(offsets[-1] + count)
    page_offsets = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    staged = stage_prefill_fp8_kv(keys, values, table, page_offsets, pages)
    assert staged is not None
    assert stage_prefill_fp8_kv(keys, values, table, page_offsets, capacity + 1) is None
    boundaries = torch.tensor(offsets[:-1] + [end - 1 for end in offsets[1:]], device="cuda")
    sources = physical_pages[boundaries].long()
    for packed, original in zip(staged, (keys, values)):
        expected = original.view(torch.uint8)[sources].view(FP8).to(torch.bfloat16)
        torch.testing.assert_close(
            packed[boundaries] * E4M3_HALF_SCALE, expected, atol=0, rtol=0
        )

    rows_per_request = 64
    requests = torch.arange(4, device="cuda", dtype=torch.int32).repeat_interleave(rows_per_request)
    query = torch.randn((requests.numel(), 16, dim), dtype=torch.bfloat16, device="cuda")
    selected = torch.vstack([
        torch.randint(0, count * page_size, (rows_per_request, 131), device="cuda")
        for count in page_counts
    ])
    selected[:, -1] = -1
    kwargs = dict(page_size=page_size, scale=dim**-0.5, k_scale=k_scale, v_scale=v_scale)
    reference_fp8 = paged_sparse_attention(query, keys, values, table, selected, requests, **kwargs)
    actual = paged_sparse_attention(
        query, *staged, table, selected, requests, prefill_num_warps=2,
        staged_page_offsets=page_offsets, **kwargs,
    )
    torch.testing.assert_close(actual, reference_fp8, atol=1e-3, rtol=1e-2)


@_CUDA
@torch.inference_mode()
def test_qsa_publication_quantizes_kv():
    from gllm.layers.ops.qsa import prepare_qsa

    torch.manual_seed(71)
    rows, heads, kv_heads, dim, index_heads, idim, rot = 40, 6, 2, 256, 4, 128, 64
    k_scale, v_scale = 0.05, 0.02
    qkv = torch.randn(rows, (heads * 2 + kv_heads * 2) * dim, device="cuda", dtype=torch.bfloat16)
    index = torch.randn(rows, (index_heads + 1) * idim, device="cuda", dtype=torch.bfloat16)
    weights = [torch.randn(d, device="cuda", dtype=torch.bfloat16) * 0.2 for d in (dim, dim, idim)]
    positions = torch.arange(rows, device="cuda", dtype=torch.int64) + 5
    slots = torch.randperm(256, device="cuda")[:rows]
    slots[-1] = -1  # graph padding stores nothing
    bounds = torch.tensor([0, 7, rows], device="cuda", dtype=torch.int32)
    cos_sin = torch.randn(4096, rot, device="cuda")
    axes = torch.zeros(rot // 2, device="cuda", dtype=torch.int32)

    def publish(dtype, **scales):
        keys = torch.zeros(16, 16, kv_heads, dim, device="cuda", dtype=dtype)
        values = torch.zeros_like(keys)
        cache = torch.zeros(16, 16, 384, device="cuda", dtype=torch.bfloat16)
        out = prepare_qsa(
            qkv, index, *weights, positions, axes, slots, bounds, keys, values, cache,
            cos_sin, heads=heads, kv_heads=kv_heads, index_heads=index_heads, head_dim=dim,
            index_dim=idim, rotary_dim=rot, eps=1e-6, page_size=16, **scales,
        )
        return out, keys, values, cache

    ref, keys, values, cache = publish(torch.bfloat16)
    out, k8, v8, cache8 = publish(FP8, k_scale=k_scale, v_scale=v_scale)
    for a, b in zip(out, ref):
        assert torch.equal(a, b)
    assert torch.equal(cache8, cache)
    live = slots[slots >= 0]
    pages, offsets = live // 16, live % 16
    # E4M3 keeps three mantissa bits: relative error at most 2^-4.
    for quantized, exact, scale in ((k8, keys, k_scale), (v8, values, v_scale)):
        torch.testing.assert_close(
            quantized[pages, offsets].float() * scale, exact[pages, offsets].float(),
            atol=2.0**-9 * scale, rtol=2.0**-4,
        )
    untouched = torch.ones(256, device="cuda", dtype=torch.bool)
    untouched[live] = False
    assert not k8.view(torch.uint8).flatten(0, 1)[untouched].count_nonzero()
    assert not v8.view(torch.uint8).flatten(0, 1)[untouched].count_nonzero()


@_SM100
@pytest.mark.parametrize("k_scale,v_scale", [(0.5, 0.25), (0.37, 1.9)])
@torch.inference_mode()
def test_block_sparse_reads_fp8_cache(k_scale, v_scale):
    from test_sparse_attention_fused import _block_sparse_case, _expanded_selection, _plan_args

    from gllm.layers.attention.sparse.qsa import BlockSparsePlan, block_sparse_attention

    reqs = [(0, 3000), (1000, 1500), (5000, 600), (700, 1), (3, 6), (2047, 3)]
    case = _block_sparse_case(reqs)
    query, ratio, page = case["query"], case["ratio"], case["page"]
    # One FP8 arena with the same entry layout as the BF16 one.
    keys, values = case["keys"], case["values"]
    arena = torch.empty(keys.untyped_storage().nbytes() // 2, dtype=FP8, device="cuda")
    k8 = arena.as_strided(keys.shape, keys.stride(), keys.storage_offset())
    v8 = arena.as_strided(values.shape, values.stride(), values.storage_offset())
    k8.copy_(_quantize(keys, k_scale))
    v8.copy_(_quantize(values, v_scale))
    selected = _expanded_selection(case)
    plan = BlockSparsePlan().prepare(
        case["starts"], case["lengths"], **_plan_args(case, page), kv_dtype=FP8
    )
    scale = query.shape[2] ** -0.5
    query8 = query.to(FP8).to(torch.bfloat16)
    for layer in range(keys.shape[1]):
        actual = block_sparse_attention(
            query, k8[:, layer], v8[:, layer], case["table"], case["block_ids"],
            case["requests"], case["positions"], plan, page_size=page, ratio=ratio,
            scale=scale, layer=layer, k_scale=k_scale, v_scale=v_scale,
        )
        # The kernel reads the query in FP8 too; the reference gets the same.
        expected = paged_sparse_attention(
            query8, k8[:, layer], v8[:, layer], case["table"], selected, case["requests"],
            page_size=page, scale=scale, k_scale=k_scale, v_scale=v_scale,
        )
        assert not actual.isnan().any()
        # With FP8 Q/K/V the kernel also rounds the probabilities to FP8 for
        # P @ V, which the BF16 reference does not: compare by error size.
        error = (actual.float() - expected.float()).abs()
        assert error.max().item() < 0.15
        assert error.mean().item() < 2e-3
