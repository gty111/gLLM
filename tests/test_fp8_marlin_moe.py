from importlib.util import find_spec

import pytest
import torch
from torch import nn
from torch.nn import functional as F


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0)
    or find_spec("vllm") is None,
    reason="requires SM80 and the vLLM Marlin wheel",
)
@torch.inference_mode()
def test_marlin_moe_block_fp8_with_bf16_activations():
    from gllm.layers.moe.fused_moe_triton.layer import Fp8MoEMethod

    layer = nn.Module()
    layer.tp_size = layer.ep_size = 1
    layer.params_dtype = torch.bfloat16
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    experts, hidden, intermediate, top_k = 16, 2048, 512, 8
    generator = torch.Generator(device="cuda").manual_seed(801)

    def projection(output_size, input_size):
        weight = torch.randn(
            experts, output_size, input_size, generator=generator, device="cuda",
        ).to(torch.float8_e4m3fn)
        scales = torch.rand(
            experts, output_size // 128, input_size // 128, generator=generator, device="cuda",
        ) * 0.006 + 0.008
        expanded = scales.repeat_interleave(128, 1).repeat_interleave(128, 2)
        reference = (weight.float() * expanded).bfloat16()
        return nn.Parameter(weight, requires_grad=False), nn.Parameter(scales, requires_grad=False), reference

    layer.w13_weight, layer.w13_weight_scale_inv, ref13 = projection(2 * intermediate, hidden)
    layer.w2_weight, layer.w2_weight_scale_inv, ref2 = projection(hidden, intermediate)
    method = Fp8MoEMethod({"weight_block_size": [128, 128]})
    method.process_weights_after_loading(layer)
    assert method.backend == "marlin_fp8_w8a16"
    assert layer.w13_weight.element_size() * layer.w13_weight.numel() == experts * 2 * intermediate * hidden

    for rows in (1, 16, 128):
        x = torch.randn(rows, hidden, generator=generator, device="cuda", dtype=torch.bfloat16)
        scores = torch.randn(rows, experts, generator=generator, device="cuda")
        routing, indices = scores.softmax(-1).topk(top_k, dim=-1)
        routing = routing / routing.sum(-1, keepdim=True)
        gate, up = torch.einsum("mk,enk->emn", x, ref13).chunk(2, dim=-1)
        activated = (F.silu(gate.float()) * up.float()).bfloat16()
        expert_out = torch.einsum("emn,ekn->emk", activated, ref2).float()
        weights = torch.zeros_like(scores).scatter_(1, indices, routing)
        reference = (expert_out * weights.T.unsqueeze(-1)).sum(0)

        def execute():
            return method.apply(layer, x, scores, top_k=top_k, renormalize=True)

        actual = execute()
        diff = torch.linalg.vector_norm(actual.float() - reference)
        assert torch.isfinite(actual).all()
        assert diff / torch.linalg.vector_norm(reference) < 0.02
        if rows == 16:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = execute()
            graph.replay()
            torch.testing.assert_close(captured, actual, rtol=0, atol=0)
