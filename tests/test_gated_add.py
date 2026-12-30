import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("tokens,width", [(0, 2048), (1, 2048), (32, 2048), (37, 96), (300, 3000)])
@torch.inference_mode()
def test_sigmoid_gated_add_matches_the_composition(tokens, width):
    from gllm.layers.ops.gated_add import sigmoid_gated_add

    torch.manual_seed(0)
    base, branch, x = torch.randn(3, tokens, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(1, width, device="cuda", dtype=torch.bfloat16) * 0.05
    gate = torch.sigmoid(torch.nn.functional.linear(x, weight))
    expected = torch.addcmul(base, gate, branch)
    actual = sigmoid_gated_add(base, branch, x, weight)
    assert actual.shape == expected.shape
    # The logit is summed in another order: one BF16 step of it may differ.
    torch.testing.assert_close(actual, expected, atol=4e-2, rtol=2e-2)


@torch.inference_mode()
def test_sigmoid_gated_add_reads_strided_rows():
    from gllm.layers.ops.gated_add import sigmoid_gated_add

    torch.manual_seed(1)
    wide = torch.randn(3, 5, 300, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    base, branch, x = wide[..., 7:263]
    actual = sigmoid_gated_add(base, branch, x, weight)
    packed = sigmoid_gated_add(base.contiguous(), branch.contiguous(), x.contiguous(), weight)
    assert torch.equal(actual, packed)
