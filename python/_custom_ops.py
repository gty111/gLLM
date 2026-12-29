"""
Custom ops wrapper for gllm.

This module provides the kernel operation interface used throughout gllm.
All kernel calls go through this abstraction, making it the single point
where we can swap backends (sgl-kernel, Triton, etc.).

The current backends are FlashInfer, sgl-kernel, and in-tree Triton kernels.
Kernels whose interface needs no adapting are re-exported (``name as name``).
"""

from typing import Optional

import torch
from gllm.layers.ops.flashinfer_utils import ensure_ninja_on_path

ensure_ninja_on_path()

from flashinfer.activation import (
    gelu_and_mul as _flashinfer_gelu_and_mul,
    silu_and_mul as _flashinfer_silu_and_mul,
)
from flashinfer.fused_moe import (
    convert_to_block_layout as _flashinfer_convert_to_block_layout,
    fused_topk_deepseek as _flashinfer_fused_topk_deepseek,
    trtllm_mxint4_block_scale_moe as _flashinfer_mxint4_moe,
)
from flashinfer.norm import (
    fused_add_rmsnorm as _flashinfer_fused_add_rmsnorm,
    rmsnorm as _flashinfer_rmsnorm,
)
from flashinfer.rope import (
    apply_rope_with_cos_sin_cache_inplace as rotary_embedding,
)

# sgl-kernel imports
from sgl_kernel import (
    moe_align_block_size as _sgl_moe_align_block_size,
    moe_sum as _sgl_moe_sum,
    moe_sum_reduce as _sgl_moe_sum_reduce,
    topk_softmax as topk_softmax,
    topk_sigmoid as topk_sigmoid,
    merge_state_v2 as _sgl_merge_state_v2,
)

# Custom Triton kernels
from gllm.layers.ops.cache_kernels import (
    concat_and_cache_mla as concat_and_cache_mla,
    concat_and_cache_mla_fp8 as concat_and_cache_mla_fp8,
    dequant_mla_fp8_slots as dequant_mla_fp8_slots,
    gather_and_dequant_mla_fp8 as gather_and_dequant_mla_fp8,
    gather_mla_cache as gather_mla_cache,
    reshape_and_cache_flash as reshape_and_cache_flash,
    store_index_k_fp8 as store_index_k_fp8,
)
from gllm.layers.ops.batched_rotary_kernel import (
    batched_rotary_embedding as batched_rotary_embedding,
)
from gllm.layers.ops.gemma_rmsnorm import (
    gemma_fused_add_rms_norm as gemma_fused_add_rms_norm,
    gemma_rms_norm as gemma_rms_norm,
)
from gllm.layers.ops.silu_and_mul import silu_and_mul as _triton_silu_and_mul


# =============================================================================
# Merge attention states
# =============================================================================


def merge_attn_states(
    output: torch.Tensor,
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output_lse: Optional[torch.Tensor] = None,
) -> None:
    """
    Merge two partial attention outputs using log-sum-exp trick.

    sgl_kernel.merge_state_v2 signature:
        merge_state_v2(v_a, s_a, v_b, s_b, v_merged=None, s_merged=None)
    """
    _sgl_merge_state_v2(
        v_a=prefix_output,
        s_a=prefix_lse,
        v_b=suffix_output,
        s_b=suffix_lse,
        v_merged=output,
        s_merged=output_lse,
    )


# =============================================================================
# Activation ops
# =============================================================================


def silu_and_mul(out: torch.Tensor, x: torch.Tensor) -> None:
    """
    Fused SiLU activation: out = silu(x[..., :d]) * x[..., d:]

    Note: the fused kernel requires 16-byte alignment on the last dimension.
    Falls back to PyTorch native when alignment is not met.
    """
    # sgl_kernel requires output rows to be 16-byte aligned for subsequent ops
    d = x.shape[-1] // 2
    if d * x.element_size() % 16 != 0:
        # Fallback: output dim not 16-byte aligned (e.g., vision encoder dim=3420 in bf16)
        x_flat = x.view(-1, x.shape[-1])
        out_flat = out.view(-1, d)
        out_flat.copy_(torch.nn.functional.silu(x_flat[..., :d]) * x_flat[..., d:])
        return
    if x.dtype == torch.bfloat16 and x.is_contiguous() and out.is_contiguous():
        _triton_silu_and_mul(out, x)
        return
    _flashinfer_silu_and_mul(x, out=out)


def gelu_and_mul(out: torch.Tensor, x: torch.Tensor) -> None:
    """
    Fused GELU activation: out = gelu(x[..., :d]) * x[..., d:]

    Note: the fused kernel requires 16-byte alignment on the last dimension.
    Falls back to PyTorch native when alignment is not met.
    """
    d = x.shape[-1] // 2
    if d * x.element_size() % 16 != 0:
        x_flat = x.view(-1, x.shape[-1])
        out_flat = out.view(-1, d)
        out_flat.copy_(torch.nn.functional.gelu(x_flat[..., :d]) * x_flat[..., d:])
        return
    _flashinfer_gelu_and_mul(x, out=out)


# =============================================================================
# Layer norm ops
# =============================================================================


def rms_norm(
    out: torch.Tensor, input: torch.Tensor, weight: torch.Tensor, epsilon: float
) -> None:
    """
    RMS normalization: out = (input / RMS(input)) * weight

    FlashInfer RMSNorm requires 2D input; reshape if needed.
    """
    input = input.contiguous()
    if input.ndim != 2:
        input = input.view(-1, input.shape[-1])
        out_2d = out.view(-1, out.shape[-1])
        _flashinfer_rmsnorm(input, weight, eps=epsilon, out=out_2d)
    else:
        _flashinfer_rmsnorm(input, weight, eps=epsilon, out=out)


def fused_add_rms_norm(
    input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, epsilon: float
) -> None:
    """
    Fused residual + RMS norm (in-place):
      Step 1: residual += input
      Step 2: input = (residual / RMS(residual)) * weight

    FlashInfer requires 2D tensors; reshape if needed.
    """
    if input.ndim != 2:
        input_2d = input.view(-1, input.shape[-1])
        residual_2d = residual.view(-1, residual.shape[-1])
        _flashinfer_fused_add_rmsnorm(
            input_2d, residual_2d, weight, eps=epsilon
        )
    else:
        _flashinfer_fused_add_rmsnorm(input, residual, weight, eps=epsilon)


# =============================================================================
# MoE ops
# =============================================================================


def moe_sum(input: torch.Tensor, output: torch.Tensor):
    """Sum expert outputs across topk dim: output = sum(input, dim=1).

    sgl_kernel.moe_sum only ships specialized CUDA kernels for topk in
    {2, 3, 4}; everything else (e.g. Qwen3-MoE / DeepSeek topk=8) falls
    back to ``at::sum_out``, which on bf16 input launches a multi-kernel
    chain (cast -> reduce -> cast). On Qwen3-VL-30B-A3B-Instruct prefill
    that fallback was the dominant CPU-dispatch source of cross-rank
    skew right before each ``cross_device_reduce_2stage`` call. Route
    those non-specialized topk values through ``moe_sum_reduce``, which
    has dedicated bf16/fp16 kernels for arbitrary topk in a single
    launch.
    """
    topk = input.size(1)
    if topk in (2, 3, 4):
        _sgl_moe_sum(input, output)
    else:
        # routed_scaling_factor=1.0 -> plain sum (kernel computes
        # ``out[t,d] = scale * sum_k(input[t,k,d])``).
        _sgl_moe_sum_reduce(input, output, 1.0)


def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    """
    Align token distribution across experts to be compatible with block size.

    Note: sgl_kernel internally does expert_id = topk_ids[i] + 1, so we must
    pass num_experts + 1 to account for the shifted indexing. The output
    expert_ids will be in range [-1, num_experts - 1].
    """
    cumsum_buffer = torch.empty(
        (num_experts + 2,), dtype=torch.int32, device=topk_ids.device
    )
    _sgl_moe_align_block_size(
        topk_ids,
        num_experts + 1,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        True,
    )


def supports_fused_grouped_topk(
    num_experts: int, num_expert_group: int, topk_group: int, topk: int
) -> bool:
    """Whether the routing is within the limits of :func:`fused_grouped_topk`."""
    if topk > 8:
        return False
    if num_expert_group == 1:
        return topk_group == topk == 1 and num_experts <= 384
    group_size = num_experts // num_expert_group
    return (
        num_expert_group <= 32
        and num_experts % num_expert_group == 0
        and topk_group <= num_expert_group
        and topk_group * num_expert_group >= topk
        and group_size <= 32
        and group_size * topk_group <= 128
    )


def fused_grouped_topk(
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Renormalized DeepSeek routing by sigmoid + ``correction_bias`` (fp32).

    The kernel applies the sigmoid itself, so it must receive raw logits, in
    fp32 like the reference.
    """
    rows, device = router_logits.shape[0], router_logits.device
    topk_weights = torch.empty(rows, topk, dtype=torch.float32, device=device)
    topk_ids = torch.empty(rows, topk, dtype=torch.int32, device=device)
    _flashinfer_fused_topk_deepseek(
        scores=router_logits.float().contiguous(),
        bias=correction_bias.contiguous(),
        n_group=num_expert_group,
        topk_group=topk_group,
        topk=topk,
        routed_scaling_factor=1.0,
        topk_values=topk_weights,
        topk_indices=topk_ids,
    )
    return topk_weights, topk_ids


def _uint4b8_to_signed_int4_(packed: torch.Tensor) -> None:
    """Convert eight biased INT4 values in each int32 to signed nibbles."""
    if packed.dtype != torch.int32:
        raise TypeError(f"expected int32 packed weights, got {packed.dtype}")

    # Bound the temporary nibble tensor while processing large expert shards.
    flat = packed.view(-1)
    chunk_elems = (64 << 20) // packed.element_size()
    for start in range(0, flat.numel(), chunk_elems):
        chunk = flat[start : start + chunk_elems]
        for lane in range(8):
            shift = 4 * lane
            nibble = (chunk >> shift) & 0xF
            chunk &= ~(0xF << shift)
            chunk |= ((nibble - 8) & 0xF) << shift


def prepare_flashinfer_mxint4_moe_weight(
    packed_weight: torch.Tensor,
    scales: torch.Tensor,
    *,
    gated: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare checkpoint uint4b8 weights for FlashInfer MXINT4 MoE.

    The checkpoint stores eight biased INT4 values per int32. FlashInfer uses
    signed INT4 bytes, TensorRT-LLM row shuffles, interleaved block scales, and
    a BlockMajorK weight layout.
    """
    from flashinfer.quantization.fp4_quantization import block_scale_interleave
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    if packed_weight.ndim != 3 or scales.ndim != 3:
        raise ValueError("MXINT4 MoE weights and scales must both be 3D")
    if packed_weight.dtype == torch.int32:
        _uint4b8_to_signed_int4_(packed_weight)
    elif packed_weight.dtype != torch.uint8:
        raise TypeError(
            "MXINT4 MoE weights must be checkpoint int32 or packed uint8, "
            f"got {packed_weight.dtype}"
        )
    if scales.dtype != torch.bfloat16:
        raise TypeError(f"MXINT4 MoE scales must be bfloat16, got {scales.dtype}")

    weights_u8 = packed_weight.view(torch.uint8)
    num_experts, rows, _ = weights_u8.shape
    if gated and rows % 2:
        raise ValueError(f"gated MXINT4 weight row count must be even, got {rows}")

    row_swap = None
    if gated:
        half = rows // 2
        # Checkpoints use [gate, up], while TRT-LLM's fused SwiGLU consumes
        # [up, gate] before applying its gated-row interleave.
        row_swap = torch.cat((torch.arange(half, rows), torch.arange(half))).to(
            weights_u8.device
        )

    permutation_cache: dict[tuple[str, torch.Size], torch.Tensor] = {}
    prepared_weights = None
    prepared_scales = []
    epilogue_tile_m = 128
    block_k_bytes = 128

    for expert in range(num_experts):
        weight = weights_u8[expert]
        scale = scales[expert]
        if gated:
            weight_perm = _maybe_get_cached_w3_w1_permute_indices(
                permutation_cache, weight, epilogue_tile_m
            )
            scale_perm = _maybe_get_cached_w3_w1_permute_indices(
                permutation_cache,
                scale,
                epilogue_tile_m,
                num_elts_per_sf=32,
            )
            weight_perm = row_swap[weight_perm].to(weight.device)
            scale_perm = row_swap[scale_perm].to(scale.device)
        else:
            weight_perm = get_w2_permute_indices_with_cache(
                permutation_cache, weight, epilogue_tile_m
            )
            scale_perm = get_w2_permute_indices_with_cache(
                permutation_cache,
                scale,
                epilogue_tile_m,
                num_elts_per_sf=16,
            )

        block_weight = _flashinfer_convert_to_block_layout(
            weight[weight_perm].contiguous(), block_k_bytes
        )
        if prepared_weights is None:
            prepared_weights = torch.empty(
                (num_experts, *block_weight.shape),
                dtype=block_weight.dtype,
                device=block_weight.device,
            )
        prepared_weights[expert].copy_(block_weight)
        prepared_scales.append(
            block_scale_interleave(scale[scale_perm].contiguous())
        )

    assert prepared_weights is not None
    return prepared_weights, torch.stack(prepared_scales).view(torch.bfloat16)


def flashinfer_mxint4_moe(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_scales: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_scales: torch.Tensor,
    *,
    global_num_experts: int,
    local_num_experts: int,
    local_expert_offset: int,
    top_k: int,
    intermediate_size: int,
    renormalize: bool,
    use_grouped_topk: bool,
    num_expert_group: Optional[int],
    topk_group: Optional[int],
    scoring_func: str,
    correction_bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """Run the monolithic FlashInfer TensorRT-LLM MXINT4 MoE kernel."""
    from flashinfer import RoutingMethodType

    if hidden_states.dtype != torch.bfloat16:
        raise TypeError(
            f"FlashInfer MXINT4 MoE requires bfloat16 activations, got "
            f"{hidden_states.dtype}"
        )

    routing_bias = None
    routing_logits = router_logits
    if use_grouped_topk:
        if scoring_func != "sigmoid" or correction_bias is None:
            raise ValueError(
                "FlashInfer MXINT4 grouped routing requires sigmoid scoring "
                "and a correction bias"
            )
        routing_method = RoutingMethodType.DeepSeekV3
        routing_logits = router_logits.float()
        routing_bias = correction_bias.to(torch.bfloat16)
        n_group = num_expert_group
        selected_groups = topk_group
    else:
        if scoring_func != "softmax":
            raise ValueError(
                "FlashInfer MXINT4 ungrouped routing requires softmax scoring"
            )
        routing_method = (
            RoutingMethodType.RenormalizeNaive
            if renormalize
            else RoutingMethodType.Default
        )
        n_group = None
        selected_groups = None

    output = _flashinfer_mxint4_moe(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        gemm1_weights_scale=gemm1_scales,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=gemm2_weights,
        gemm2_weights_scale=gemm2_scales,
        num_experts=global_num_experts,
        top_k=top_k,
        n_group=n_group,
        topk_group=selected_groups,
        intermediate_size=intermediate_size,
        local_expert_offset=local_expert_offset,
        local_num_experts=local_num_experts,
        routed_scaling_factor=None,
        routing_method_type=routing_method,
        do_finalize=True,
        enable_pdl=None,
        output=None,
        tune_max_num_tokens=8192,
        norm_topk_prob=renormalize,
    )
    if isinstance(output, (tuple, list)):
        output = output[0]
    return output.to(hidden_states.dtype)
