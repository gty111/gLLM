"""DeepSeek grouped routing against a per-row reference."""

import pytest
import torch

from gllm import _custom_ops as ops
from gllm.layers.moe.topk import grouped_topk


def _reference(logits, top_k, renormalize, groups, topk_group, scoring_func, bias):
    logits = logits.double()
    scores = logits.sigmoid() if scoring_func == "sigmoid" else logits.softmax(-1)
    size = logits.shape[1] // groups
    weights, ids = [], []
    for row in scores:
        rank = row if bias is None else row + bias.double()
        best = 1 if bias is None else 2
        totals = [rank[g * size:(g + 1) * size].topk(best).values.sum() for g in range(groups)]
        chosen = sorted(range(groups), key=lambda g: -totals[g])[:topk_group]
        experts = [e for g in chosen for e in range(g * size, (g + 1) * size)]
        picked = sorted(sorted(experts, key=lambda e: -rank[e])[:top_k])
        weight = row[picked]
        weights.append(weight / weight.sum() if renormalize else weight)
        ids.append(torch.tensor(picked))
    return torch.stack(weights).float(), torch.stack(ids)


def _check(logits, *args):
    weights, ids = grouped_topk(logits, *args)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    order = ids.argsort(-1)
    expected_weights, expected_ids = _reference(logits.cpu(), *(
        a.cpu() if isinstance(a, torch.Tensor) else a for a in args))
    assert torch.equal(ids.gather(1, order).cpu().long(), expected_ids)
    torch.testing.assert_close(weights.gather(1, order).cpu(), expected_weights)


CASES = [
    ("softmax", False, False), ("softmax", False, True),
    ("sigmoid", True, False), ("sigmoid", False, True),
]


@pytest.mark.parametrize("scoring_func,biased,renormalize", CASES)
def test_grouped_topk_matches_the_reference(scoring_func, biased, renormalize):
    generator = torch.Generator().manual_seed(3)
    # Distinct per row, so that every ranking is unique.
    logits = torch.stack([torch.randperm(64, generator=generator) for _ in range(40)])
    logits = (logits / 16).bfloat16()
    bias = torch.randn(64, generator=generator) * 0.1 if biased else None
    _check(logits, 6, renormalize, 8, 3, scoring_func, bias)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("groups,topk_group,top_k,renormalize", [
    (8, 4, 8, True),  # one fused kernel
    (8, 4, 8, False),  # torch
    (1, 1, 6, True),  # flat top-k
])
def test_grouped_topk_kernels_match_the_reference(groups, topk_group, top_k, renormalize):
    generator = torch.Generator().manual_seed(4)
    logits = torch.randn(40, 64, generator=generator).cuda()
    bias = (torch.randn(64, generator=generator) * 0.1).cuda()
    _check(logits, top_k, renormalize, groups, topk_group, "sigmoid", bias)


def test_fused_kernel_limits():
    assert ops.supports_fused_grouped_topk(256, 8, 4, 8)
    assert ops.supports_fused_grouped_topk(64, 1, 1, 1)
    assert not ops.supports_fused_grouped_topk(64, 1, 1, 6)
    assert not ops.supports_fused_grouped_topk(256, 4, 2, 8)
    assert not ops.supports_fused_grouped_topk(256, 8, 4, 9)
