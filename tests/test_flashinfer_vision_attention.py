"""Exercise the Qwen vision head dimension with inference-mode metadata."""

import pytest
import torch

from gllm.layers.ops import flash_attn_compat as compat
from gllm.layers.ops.flash_attn_compat import flash_attn_varlen_func


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("return_lse", [False, True])
@torch.inference_mode()
def test_vision_attention_uses_updated_inference_lengths(return_lse):
    torch.manual_seed(123)
    q = torch.randn(7, 16, 72, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(9, 16, 72, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    starts_q = torch.tensor([0, 2, 7], device="cuda", dtype=torch.int32)
    starts_k = torch.tensor([0, 3, 9], device="cuda", dtype=torch.int32)
    for q_bounds, k_bounds in [([0, 2, 7], [0, 3, 9]), ([0, 4, 7], [0, 5, 9])]:
        starts_q.copy_(torch.tensor(q_bounds, device="cuda", dtype=torch.int32))
        starts_k.copy_(torch.tensor(k_bounds, device="cuda", dtype=torch.int32))
        output = flash_attn_varlen_func(
            q, k, v, starts_q, starts_k, backend="flashinfer", causal=False,
            max_seqlen_q=7, max_seqlen_k=9,
            return_softmax_lse=return_lse,
        )
        if return_lse:
            output, lse = output
        expected = []
        expected_lse = []
        for i in range(2):
            qi = q[q_bounds[i]:q_bounds[i + 1]].float().transpose(0, 1)
            ki = k[k_bounds[i]:k_bounds[i + 1]].float().transpose(0, 1)
            vi = v[k_bounds[i]:k_bounds[i + 1]].float().transpose(0, 1)
            scores = (qi @ ki.transpose(-1, -2)) * 72 ** -0.5
            expected.append((scores.softmax(-1) @ vi).transpose(0, 1))
            expected_lse.append(scores.logsumexp(-1))
        torch.testing.assert_close(output.float(), torch.cat(expected), atol=0.02, rtol=0.02)
        if return_lse:
            torch.testing.assert_close(lse, torch.cat(expected_lse, dim=1), atol=0.02, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_vision_reuses_plan_across_layers_only(monkeypatch):
    plan_calls = []
    original = compat._planned_wrapper

    def record_plan(*args, **kwargs):
        plan_calls.append(kwargs.get("cu_seqlens_cpu"))
        return original(*args, **kwargs)

    monkeypatch.setattr(compat, "_planned_wrapper", record_plan)
    layers = [torch.randn(3, 48, 2, 72, dtype=torch.bfloat16, device="cuda") for _ in range(2)]

    # Equal total lengths with different image boundaries need separate plans.
    for boundary in (16, 32):
        lengths_cpu = torch.tensor([0, boundary, 48], dtype=torch.int32)
        lengths = lengths_cpu.to("cuda")
        plan = compat.FlashInferRaggedPrefillPlan(lengths, lengths_cpu)
        expected = [
            compat.flash_attn_varlen_func(*qkv, lengths, lengths, backend="flashinfer")
            for qkv in layers
        ]
        plan_calls.clear()
        for qkv, output in zip(layers, expected):
            result = compat.flash_attn_varlen_func(
                *qkv, lengths, lengths, backend="flashinfer", flashinfer_plan=plan
            )
            torch.testing.assert_close(result, output, rtol=0, atol=0)
        assert len(plan_calls) == 1
        assert plan_calls[0] is lengths_cpu


def test_vision_backend_preference_follows_the_server():
    assert compat.varlen_backend_preference("auto", (10, 0)) == ("fa4", "flashinfer", "fa3")
    assert compat.varlen_backend_preference("auto", (8, 0)) == ("fa3", "fa4", "flashinfer")
    assert compat.varlen_backend_preference("flashinfer", (10, 0))[0] == "flashinfer"
    assert compat._varlen_unsupported("fa3", (10, 0)) is not None
    assert compat._varlen_unsupported("flashinfer", (8, 0)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("head_dim", [64, 72, 80])
@torch.inference_mode()
def test_auto_vision_backend_is_batch_invariant_when_fa4(head_dim):
    """Segmented video encoding relies on a frame's attention not depending on
    the other frames in the batch; fa4 has that property, FlashInfer's ragged
    plan does not."""
    device = torch.device("cuda")
    backend, _ = compat.resolve_varlen_backend("auto", 16, head_dim, torch.bfloat16, device)
    if backend != "fa4":
        pytest.skip(f"auto resolved to {backend}")
    torch.manual_seed(0)
    frames, rows = 6, 576
    q, k, v = (torch.randn(frames * rows, 16, head_dim, device=device, dtype=torch.bfloat16)
               for _ in range(3))
    cu = torch.arange(0, frames * rows + 1, rows, device=device, dtype=torch.int32)
    whole = flash_attn_varlen_func(q, k, v, cu, cu, backend=backend,
                                   max_seqlen_q=rows, max_seqlen_k=rows)
    one = cu[:2]
    for f in range(frames):
        s = slice(f * rows, (f + 1) * rows)
        alone = flash_attn_varlen_func(q[s], k[s], v[s], one, one, backend=backend,
                                       max_seqlen_q=rows, max_seqlen_k=rows)
        assert torch.equal(alone, whole[s])


def test_vision_tower_must_be_built_with_the_resolved_backend():
    from types import SimpleNamespace

    from gllm.runtime.model_loader import check_vision_attention_backend

    class Attn(torch.nn.Module):
        def __init__(self, backend):
            super().__init__()
            self.attention_backend = backend

    def model(*backends):
        return SimpleNamespace(visual=torch.nn.Sequential(*(Attn(b) for b in backends)))

    check_vision_attention_backend(model("fa4", "fa4"), "fa4")
    check_vision_attention_backend(SimpleNamespace(visual=None), "fa4")
    with pytest.raises(RuntimeError, match="flashinfer"):
        check_vision_attention_backend(model("fa4", "flashinfer"), "fa4")
