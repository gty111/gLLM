import pytest
import torch

from gllm.layers.attention.deepseek_v4.indexer import (
    indexer_scores,
    prepare_indexer_query_and_weights,
    rotate_and_quantize,
)


def _reference_hadamard(x):
    """Plain-PyTorch oracle: fp32 butterfly, then the 1/sqrt(width) scale.

    Pairing and order follow the official fast-hadamard-transform kernel,
    whose output this reproduces bit for bit.
    """
    width = x.shape[-1]
    y = x.float().reshape(-1, width)
    half = 1
    while half < width:
        y = y.view(-1, width // (2 * half), 2, half)
        low, high = y[:, :, 0], y[:, :, 1]
        y = torch.stack((low + high, low - high), dim=2)
        half *= 2
    return (y.reshape(x.shape) * width**-0.5).to(torch.bfloat16)


def _reference_mxfp4(x, group_size=32):
    """Independent MXFP4 E2M1/E8M0 oracle, kept in the test on purpose.

    ``rotate_and_quantize`` is a single Triton kernel in production. Spelling
    the spec out here in plain PyTorch means the oracle cannot drift along with
    the implementation it checks -- and it documents exactly what the E2M1
    ladder is.
    """
    shape = x.shape
    grouped = x.float().reshape(-1, shape[-1] // group_size, group_size)
    amax = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(6.0 * (2.0**-126))
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / 6.0)))
    scaled = grouped / scale

    magnitude = scaled.abs()
    code = torch.zeros_like(magnitude, dtype=torch.int64)
    for midpoint in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        code += magnitude > midpoint
    # E2M1 magnitudes are [0, .5, 1, 1.5, 2, 3, 4, 6].
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device
    )
    magnitude_q = levels[code]
    quantized = magnitude_q * torch.sign(scaled) * scale
    return quantized.reshape(shape).to(x.dtype)


def test_index_scores_match_explicit_formula():
    torch.manual_seed(59)
    q = torch.randn(1, 8, 4, 16, dtype=torch.bfloat16)
    kv = torch.randn(1, 2, 16, dtype=torch.bfloat16)
    weights = torch.randn(1, 8, 4, dtype=torch.bfloat16)
    scores = indexer_scores(q, kv, weights)
    expected = torch.einsum("bshd,btd->bsht", q, kv)
    expected = (expected.relu_() * weights.unsqueeze(-1)).sum(dim=2)
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)
    assert scores.dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_indexer_query_accepts_tp_local_heads_with_global_scaling():
    torch.manual_seed(61)
    query = torch.randn(1, 2, 16, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(1, 2, 16, device="cuda", dtype=torch.bfloat16)
    actual_query, actual_weights = prepare_indexer_query_and_weights(
        query, weights, num_heads=64
    )
    expected_query = _reference_mxfp4(_reference_hadamard(query))
    expected_weights = weights * (128**-0.5 * 64**-0.5)
    torch.testing.assert_close(actual_query, expected_query, rtol=0, atol=0)
    torch.testing.assert_close(actual_weights, expected_weights, rtol=0, atol=0)


# ``rotate_and_quantize`` sits inside the indexer's top-k selection, so a
# drifted code would silently change which compressed positions attention
# reads -- and never raise.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(4, 64, 128), (1, 1, 16, 128), (3, 5, 8, 256)])
@pytest.mark.parametrize("magnitude", [1e-3, 1.0, 1e3])
def test_rotate_and_quantize_is_bit_exact(shape, magnitude):
    torch.manual_seed(sum(shape))
    x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * magnitude
    x[..., 7] *= 50  # an outlier channel, the case the rotation exists for
    expected = _reference_mxfp4(_reference_hadamard(x))
    assert torch.equal(rotate_and_quantize(x), expected)


def test_rotate_and_quantize_rejects_non_bfloat16_input():
    with pytest.raises(TypeError, match="must be bfloat16"):
        rotate_and_quantize(torch.randn(2, 128))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "name",
    ["zeros", "denormal", "negative", "at_midpoints", "at_codepoints"],
)
def test_quantization_edge_values(name):
    """Zero, denormals and exact ladder boundaries are where rounding splits.

    The transform is its own inverse and scales a 256-wide row by exactly 1/16,
    so rotating the wanted values first makes the quantizer see them."""
    shape = (2, 1, 4, 256)
    if name == "zeros":
        x = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
    elif name == "denormal":
        x = torch.full(shape, 1e-38, device="cuda", dtype=torch.bfloat16)
    elif name == "negative":
        x = -torch.rand(shape, device="cuda", dtype=torch.bfloat16)
    elif name == "at_midpoints":
        ladder = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.0],
                              device="cuda", dtype=torch.bfloat16)
        x = ladder.repeat(2 * 1 * 4 * 32).reshape(shape)
    else:
        codes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
                             device="cuda", dtype=torch.bfloat16)
        x = codes.repeat(2 * 1 * 4 * 32).reshape(shape)
    rotated = _reference_hadamard(x)
    if name.startswith("at_"):
        assert torch.equal(_reference_hadamard(rotated), x)
    expected = _reference_mxfp4(_reference_hadamard(rotated))
    if name == "at_codepoints":
        assert torch.equal(expected, x)
    assert torch.equal(rotate_and_quantize(rotated), expected)
