# SPDX-License-Identifier: Apache-2.0
"""SM80 block-FP8 MoE using the native Marlin ops from vLLM 0.29.0."""

from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import torch
from logger import logger

from gllm import _custom_ops as ops
from gllm.layers.moe.moe_align_block_size import moe_align_block_size


# vLLM ScalarType ABI: exponent=4, mantissa=3, signed, finite, NaN repr=2.
_E4M3FN_ID = 4 | (3 << 8) | (1 << 16) | (1 << 49) | (2 << 50)


@lru_cache(maxsize=1)
def _load_ops():
    spec = find_spec("vllm")
    if spec is None or spec.origin is None:
        raise RuntimeError("SM80 FP8 MoE requires the vLLM 0.29.0 CUDA 13 wheel's Marlin ops")
    directory = Path(spec.origin).parent
    try:
        for name in ("_C_stable_libtorch.abi3.so", "_moe_C_stable_libtorch.abi3.so"):
            torch.ops.load_library(str(directory / name))
        repack = torch.ops._C.gptq_marlin_repack.default
        gemm = torch.ops._moe_C.moe_wna16_marlin_gemm.default
    except (OSError, RuntimeError, AttributeError) as error:
        raise RuntimeError(f"Could not load vLLM Marlin MoE ops from {directory}") from error
    logger.info("FP8 MoE backend: Marlin W8A16 (SM80)")
    return repack, gemm


def _prepare_projection(weight, scales):
    repack, _ = _load_ops()
    experts, n, k = weight.shape
    packed = torch.empty((experts, k // 16, n * 4), dtype=torch.int32, device=weight.device)
    permutation = torch.empty(0, dtype=torch.int32, device=weight.device)
    for expert in range(experts):
        words = weight[expert].contiguous().view(torch.int32).T.contiguous()
        packed[expert].copy_(repack(words, permutation, k, n, 8, False))

    # Adapted from vLLM v0.29.0 marlin_utils_fp8.py. Expand the
    # checkpoint's N-axis blocks to Marlin group scales and reorder them.
    scales = scales.to(torch.bfloat16).transpose(1, 2).repeat_interleave(128, dim=2)
    if k > 128:
        order = [i + 8 * j for i in range(8) for j in range(8)]
    else:
        order = [2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)]
    scales = scales.reshape(-1, len(order))[:, order].reshape(experts, k // 128, n)
    # Fold Marlin's E4M3-to-BF16 exponent bias into the group scales.
    return packed, scales.contiguous() * (2.0 ** 120)


def supports_fp8_moe_layer(layer, block_shape, use_ue8m0):
    return (
        layer.tp_size == layer.ep_size == 1
        and layer.params_dtype == torch.bfloat16
        and layer.activation == "silu"
        and not layer.apply_router_weight_on_input
        and tuple(block_shape or ()) == (128, 128)
        and not use_ue8m0
        and all(dim % 128 == 0 for dim in layer.w2_weight.shape[1:])
    )


def prepare_fp8_moe_layer(layer):
    w13, s13 = _prepare_projection(layer.w13_weight.data, layer.w13_weight_scale_inv.data)
    w2, s2 = _prepare_projection(layer.w2_weight.data, layer.w2_weight_scale_inv.data)
    sm_count = torch.cuda.get_device_properties(w13.device).multi_processor_count
    layer.register_buffer(
        "marlin_workspace", torch.zeros(4 * sm_count, dtype=torch.int32, device=w13.device),
        persistent=False,
    )
    layer.w13_weight.data, layer.w2_weight.data = w13, w2
    layer.w13_weight_scale_inv.data, layer.w2_weight_scale_inv.data = s13, s2


def fp8_marlin_moe(layer, hidden_states, topk_weights, topk_ids):
    m, k = hidden_states.shape
    if m == 0:
        return torch.empty_like(hidden_states)
    _, gemm = _load_ops()
    experts = layer.w13_weight.shape[0]
    n = layer.w2_weight.shape[1] * 16
    top_k = topk_ids.shape[1]
    # Use vLLM's token-per-expert heuristic and the same row IDs for both GEMMs.
    for block in (8, 16, 32, 48, 64):
        if m * top_k < 0.9 * experts * block:
            break
    sorted_ids, expert_ids, padded = moe_align_block_size(
        topk_ids, block, experts, pad_sorted_ids=True,
    )
    topk_weights = topk_weights.float().contiguous()
    rows = m * top_k
    scratch = hidden_states.new_empty((rows, max(k, 2 * n)))
    gate_up = scratch.view(-1)[:rows * 2 * n].view(rows, 2 * n)
    activated = hidden_states.new_empty((rows, n))
    down = scratch.view(-1)[:rows * k].view(rows, k)

    def project(x, out, weight, scales, routes, apply_weights):
        gemm(
            x, out, weight, None, scales, None, None, None, None, None,
            layer.marlin_workspace, sorted_ids, expert_ids, padded, topk_weights,
            block, routes, apply_weights, _E4M3FN_ID, x.shape[0], out.shape[1],
            x.shape[1], True, False, True, False, -1, -1, -1,
        )

    project(hidden_states.contiguous(), gate_up, layer.w13_weight, layer.w13_weight_scale_inv, top_k, False)
    ops.silu_and_mul(activated, gate_up)
    project(activated, down, layer.w2_weight, layer.w2_weight_scale_inv, 1, True)
    output = torch.empty_like(hidden_states)
    ops.moe_sum(down.view(m, top_k, k), output)
    return output
