import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="FlashInfer RoPE requires CUDA",
)


@torch.inference_mode()
def test_rotary_cache_stays_fp32_with_bf16_model_dtype():
    from gllm.layers.rotary_embedding import RotaryEmbedding, apply_rotary_emb

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        rope = RotaryEmbedding(
            head_size=64,
            rotary_dim=64,
            max_position_embeddings=16,
            base=10_000,
            is_neox_style=True,
        )
    finally:
        torch.set_default_dtype(previous_dtype)

    assert rope.cos_sin_cache.dtype == torch.float32

    positions = torch.tensor([0, 3, 9], device="cuda", dtype=torch.int64)
    query = torch.randn(3, 2 * 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16)
    query_reference = query.clone().view(3, 2, 64)
    key_reference = key.clone().view(3, 1, 64)
    cache = rope.cos_sin_cache[positions]
    cos, sin = cache.chunk(2, dim=-1)
    query_reference = apply_rotary_emb(
        query_reference, cos[:, None, :], sin[:, None, :]
    ).to(query.dtype)
    key_reference = apply_rotary_emb(
        key_reference, cos[:, None, :], sin[:, None, :]
    ).to(key.dtype)

    rope(positions, query, key)

    torch.testing.assert_close(
        query, query_reference.flatten(1), rtol=0.02, atol=0.02
    )
    torch.testing.assert_close(
        key, key_reference.flatten(1), rtol=0.02, atol=0.02
    )


@torch.inference_mode()
def test_partial_neox_rope_single_cat_is_bitwise_exact():
    from gllm.layers.rotary_embedding import apply_rotary_emb

    torch.manual_seed(41)
    x = torch.randn(128, 24, 256, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(128, 1, 32, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(128, 1, 32, device="cuda", dtype=torch.bfloat16)

    x_rot = x[..., :64]
    x_pass = x[..., 64:]
    x1, x2 = x_rot.chunk(2, dim=-1)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    reference = torch.cat((torch.cat((o1, o2), dim=-1), x_pass), dim=-1)

    actual = apply_rotary_emb(x, cos, sin, interleaved=False)
    assert torch.equal(actual, reference)


def _axes(section, interleaved):
    if not interleaved:
        return [axis for axis, size in enumerate(section) for _ in range(size)]
    return [i % 3 if i < 3 * section[i % 3] else 0 for i in range(sum(section))]


class _Ops(TorchDispatchMode):
    """Names of the PyTorch operators run inside the block."""

    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("text", [False, True])
@pytest.mark.parametrize(
    "dim, rotary_dim, section, interleaved",
    [(256, 64, [11, 11, 10], True), (128, 128, [24, 20, 20], True),
     (128, 128, [16, 24, 24], False), (96, 96, [12, 18, 18], False)],
)
@pytest.mark.parametrize("rows", [1, 128])
@torch.inference_mode()
def test_mrope_rotates_in_place_with_one_kernel(rows, dim, rotary_dim, section, interleaved, text):
    from gllm.layers.rotary_embedding import MRotaryEmbedding, apply_rotary_emb

    torch.manual_seed(43)
    rope = MRotaryEmbedding(dim, rotary_dim, 512, 10_000, True, section, interleaved)
    # The runner passes a slice of a wider buffer.
    buffer = torch.randint(0, 2048, (3, 200), device="cuda")
    positions = buffer[0, :rows] if text else buffer[:, :rows]
    axes = torch.tensor(_axes(section, interleaved), device="cuda")
    assert torch.equal(rope.pair_axes.long(), axes)

    per_axis = positions.expand(3, -1) if text else positions
    row = per_axis[axes].T  # [rows, pairs]
    pair = torch.arange(rotary_dim // 2, device="cuda")
    cos = rope.cos_sin_cache[row, pair][:, None]
    sin = rope.cos_sin_cache[row, pair + rotary_dim // 2][:, None]

    inputs = [torch.randn(rows, h * dim, device="cuda", dtype=torch.bfloat16) for h in (24, 3)]
    outputs = [x.clone() for x in inputs]
    with _Ops() as ops:
        results = rope(positions, *outputs)
    # No lookup, gather or copy is launched ahead of the kernel.
    assert not {"index", "gather", "clone", "copy_", "cat"} & set(ops.names), ops.names
    for x, y, result in zip(inputs, outputs, results):
        assert result.data_ptr() == y.data_ptr()
        heads = x.view(rows, -1, dim)
        # FP32 products rounded once; the last FP32 bit may move a tie.
        expected = apply_rotary_emb(heads.float(), cos, sin).to(x.dtype)
        actual = y.view_as(heads)
        assert torch.equal(actual[..., rotary_dim:], heads[..., rotary_dim:])
        assert (actual == expected).float().mean() > 0.999
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=1e-6)


@pytest.mark.parametrize("scaling, interleaved", [
    ({"mrope_section": [24, 20, 20], "mrope_interleaved": True}, True),  # Qwen3-VL
    ({"mrope_section": [16, 24, 24]}, False),  # Qwen2.5-VL
])
def test_attention_takes_the_mrope_layout_from_the_config(scaling, interleaved):
    from types import SimpleNamespace

    from gllm.models.qwen2 import Qwen2Attention

    layer = SimpleNamespace(head_dim=128, rope_theta=10_000)
    rope = Qwen2Attention._make_rotary_emb(
        layer, SimpleNamespace(max_position_embeddings=512), None, scaling)
    assert rope.pair_axes.tolist() == _axes(scaling["mrope_section"], interleaved)
