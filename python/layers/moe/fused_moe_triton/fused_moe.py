import functools
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import triton
import triton.language as tl
from logger import logger

from gllm import _custom_ops as ops
from gllm.layers.moe.moe_align_block_size import moe_align_block_size
from gllm.layers.quantization.fp8 import per_token_group_quant_fp8
from gllm.utils import get_device_name

# Bounds each launch, whose routing buffers and grid dimensions have limits.
_CHUNK_SIZE = 64 * 1024

_COMPUTE_TYPES = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


@dataclass
class FusedMoEWorkspace:
    """Scratch buffers of MoE calls inside a CUDA graph, which need stable
    addresses across capture and replay."""

    cache13: torch.Tensor
    cache2: torch.Tensor
    sorted_token_ids: torch.Tensor
    expert_ids: torch.Tensor
    num_tokens_post_padded: torch.Tensor


def make_fused_moe_workspace(
    dtype: torch.dtype,
    w1: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    global_num_experts: int,
    token_counts: Iterable[int],
    block_shape: Optional[List[int]] = None,
) -> FusedMoEWorkspace:
    """Allocate the scratch that covers a call with any of ``token_counts``."""
    _, N, _ = w1.shape
    K = w2.shape[1]
    # A smaller token bucket may be tuned to a smaller BLOCK_SIZE_M, so the
    # most expert-id blocks need not come from the largest bucket. Take the
    # maxima over all buckets independently.
    max_rows = max_sorted = max_blocks = 0
    for tokens in token_counts:
        m = min(int(tokens), _CHUNK_SIZE)
        block_m = moe_config(w1.shape, w2.shape, m, block_shape)["BLOCK_SIZE_M"]
        padded = m * top_k + (global_num_experts + 1) * (block_m - 1)
        max_rows = max(max_rows, m * top_k)
        max_sorted = max(max_sorted, padded)
        max_blocks = max(max_blocks, triton.cdiv(padded, block_m))
    floats = functools.partial(torch.empty, device=w1.device, dtype=dtype)
    ints = functools.partial(torch.empty, device=w1.device, dtype=torch.int32)
    return FusedMoEWorkspace(
        cache13=floats(max_rows * max(N, K)),
        cache2=floats(max_rows * (N // 2)),
        sorted_token_ids=ints(max_sorted),
        expert_ids=ints(max_blocks),
        num_tokens_post_padded=ints(1),
    )


@functools.lru_cache
def _tuned_configs(E: int, N: int, block_shape: Optional[Tuple[int, int]]) -> Dict[int, Any]:
    """The kernel configurations tuned for this device, by token count; empty
    without a file for these weights in ``configs``."""
    device_name = get_device_name().replace(" ", "_")
    if "H200" in device_name.split("_"):
        device_name = "NVIDIA_H200"
    name = f"E={E},N={N},device_name={device_name}"
    if block_shape is not None:
        name += f",dtype=fp8_w8a8,block_shape=[{block_shape[0]},{block_shape[1]}]"
    path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "configs", f"{name}.json")
    if not os.path.exists(path):
        logger.debug("No tuned MoE kernel config at %s; using the default", path)
        return {}
    logger.debug("Using MoE kernel config from %s.", path)
    with open(path) as f:
        configs = json.load(f)
    # Records the tuning environment; the other keys are token counts.
    configs.pop("triton_version", None)
    return {int(key): value for key, value in configs.items()}


def moe_config(
    w1_shape: Tuple[int, ...],
    w2_shape: Tuple[int, ...],
    M: int,
    block_shape: Optional[List[int]] = None,
) -> Dict[str, int]:
    """The kernel configuration for ``M`` tokens: that of the closest tuned
    token count, else a default. ``block_shape`` is that of FP8 weights."""
    E, _, N = w2_shape
    configs = _tuned_configs(E, N, tuple(block_shape) if block_shape else None)
    if configs:
        return configs[min(configs, key=lambda tokens: abs(tokens - M))]
    if block_shape:
        # BLOCK_SIZE_K must divide the quantization block.
        return {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": block_shape[0],
            "BLOCK_SIZE_K": block_shape[1],
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 3,
        }
    if M <= E:
        return {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 32,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
        }
    return {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 8,
    }


@triton.jit
def write_zeros_to_output(
    c_ptr,
    stride_cm,
    stride_cn,
    pid_n,
    N,
    offs_token,
    token_mask,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    compute_type,
):
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def fused_moe_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    # Matrix dimensions
    N,
    K,
    EM,
    num_valid_tokens,
    # The stride variables represent how much to increase the ptr by when
    # moving by 1 element in a particular dimension. E.g. `stride_am` is
    # how much to increase `a_ptr` by to get the element one row down
    # (A has M rows).
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bse,
    stride_bsk,
    stride_bsn,
    # Block size for block-wise quantization
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    USE_FP8: tl.constexpr,
):
    """
    Implements the fused computation for a Mixture of Experts (MOE) using
    token and expert matrices.

    Key Parameters:
    - A: The input tensor representing tokens with shape (*, K), where '*' can
        be any shape representing batches and K is the feature dimension of
        each token.
    - B: The stacked MOE weight tensor with shape (E, N, K), where E is
        the number of experts, K is the input feature dimension, and N is
        the output feature dimension.
    - C: The output cache tensor with shape (M, topk, N), where M is the
        total number of tokens post padding, topk is the number of times
        each token is repeated, and N is the output feature dimension.
    - sorted_token_ids: A tensor containing the sorted indices of tokens,
        repeated topk times and arranged by the expert index they are
        assigned to.
    - expert_ids: A tensor containing the indices of the expert for each
        block. It determines which expert matrix from B should be used for
        each block in A.
    This kernel performs the multiplication of a token by its corresponding
    expert matrix as determined by `expert_ids`. The sorting of
    `sorted_token_ids` by expert index and padding ensures divisibility by
    BLOCK_SIZE_M, which is necessary to maintain consistency in block matrix
    multiplication across different blocks processed by the same expert.
    """
    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ----------------------------------------------------------
    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate
    # `a_ptrs` is a block of [BLOCK_SIZE_M, BLOCK_SIZE_K] pointers
    # `b_ptrs` is a block of [BLOCK_SIZE_K, BLOCK_SIZE_N] pointers
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        # -----------------------------------------------------------
        # Write back zeros to the output when the expert is not
        # in the current expert parallel rank.
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )

    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    )
    if USE_FP8:
        a_scale_ptrs = a_scale_ptr + (offs_token // top_k) * stride_asm
        b_scale_ptrs = (
            b_scale_ptr + off_experts * stride_bse + offs_bn // group_n * stride_bsn
        )

    # -----------------------------------------------------------
    # Iterate to compute a block of the C matrix.
    # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
    # of fp32 values for higher accuracy.
    # `accumulator` is converted to the output type after the loop.
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Load the next block of A and B, generate a mask by checking the
        # K dimension.
        a = tl.load(
            a_ptrs,
            mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        # We accumulate along the K dimension.
        if USE_FP8:
            offs_ks = k * BLOCK_SIZE_K // group_k
            a_scale = tl.load(
                a_scale_ptrs + offs_ks * stride_ask, mask=token_mask, other=0.0
            )
            b_scale = tl.load(b_scale_ptrs + offs_ks * stride_bsk)
            accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]
        else:
            accumulator += tl.dot(a, b)
        # Advance the ptrs to the next K block.
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]
    accumulator = accumulator.to(compute_type)
    # -----------------------------------------------------------
    # Write back the block of the output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def _expert_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    B_scale: Optional[torch.Tensor],
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    block_shape: Optional[List[int]],
) -> None:
    """``C = A @ B[expert]^T`` for every routed row; ``A`` holds each row
    ``top_k`` times fewer than ``C``."""
    use_fp8 = block_shape is not None
    if use_fp8:
        assert triton.cdiv(B.size(-2), block_shape[0]) == B_scale.size(-2)
        assert triton.cdiv(B.size(-1), block_shape[1]) == B_scale.size(-1)
    M = A.shape[0]
    EM = sorted_token_ids.shape[0]
    if M < config["BLOCK_SIZE_M"]:
        # The experts of one token are distinct, so at most M * top_k of them
        # have a block, each no more than one; skip the rest of the grid.
        EM = min(EM, M * top_k * config["BLOCK_SIZE_M"])

    config = config.copy()
    if use_fp8:
        config["BLOCK_SIZE_K"] = min(config["BLOCK_SIZE_K"], *block_shape)
    grid = (
        triton.cdiv(EM, config["BLOCK_SIZE_M"])
        * triton.cdiv(B.shape[1], config["BLOCK_SIZE_N"]),
    )
    fused_moe_kernel[grid](
        A,
        B,
        C,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        B.shape[1],
        B.shape[2],
        EM,
        M * top_k,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        A_scale.stride(0) if use_fp8 else 0,
        A_scale.stride(1) if use_fp8 else 0,
        B_scale.stride(0) if use_fp8 else 0,
        B_scale.stride(2) if use_fp8 else 0,
        B_scale.stride(1) if use_fp8 else 0,
        block_shape[0] if use_fp8 else 0,
        block_shape[1] if use_fp8 else 0,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=_COMPUTE_TYPES[C.dtype],
        USE_FP8=use_fp8,
        **config,
    )


def _scratch(buffer: Optional[torch.Tensor], like: torch.Tensor, *shape: int) -> torch.Tensor:
    """``shape`` elements at the start of a workspace buffer, or new ones."""
    if buffer is None:
        return like.new_empty(shape)
    size = 1
    for dim in shape:
        size *= dim
    if buffer.numel() < size:
        raise ValueError(f"MoE workspace of {buffer.numel()} elements is too small for {shape}")
    return buffer[:size].view(shape)


def fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    inplace: bool = False,
    global_num_experts: Optional[int] = None,
    expert_map: Optional[torch.Tensor] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[List[int]] = None,
    use_ue8m0: bool = False,
    workspace: Optional[FusedMoEWorkspace] = None,
) -> torch.Tensor:
    """SwiGLU experts over routed tokens. ``block_shape`` marks FP8 weights
    with ``w*_scale`` per block, whose inputs are quantized per group."""
    assert hidden_states.shape[1] == w1.shape[2], (
        f"Hidden size mismatch {hidden_states.shape[1]} != {w1.shape[2]}")
    assert topk_weights.shape == topk_ids.shape, "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.stride(-1) == 1 and w2.stride(-1) == 1, "Stride of last dimension must be 1"
    assert topk_weights.stride(1) == 1

    E, N, _ = w1.shape
    K = w2.shape[1]
    top_k = topk_ids.shape[1]
    out = hidden_states if inplace else torch.empty_like(hidden_states)
    cache13 = cache2 = align_workspace = None
    if workspace is not None:
        cache13, cache2 = workspace.cache13, workspace.cache2
        align_workspace = (
            workspace.sorted_token_ids,
            workspace.expert_ids,
            workspace.num_tokens_post_padded,
        )

    def quantize(x):
        if block_shape is None:
            return x, None
        return per_token_group_quant_fp8(x, block_shape[1], round_scale=use_ue8m0)

    for begin in range(0, hidden_states.shape[0], _CHUNK_SIZE):
        chunk = slice(begin, begin + _CHUNK_SIZE)
        x, weights = hidden_states[chunk], topk_weights[chunk]
        M = x.shape[0]
        config = moe_config(w1.shape, w2.shape, M, block_shape)
        # The first GEMM's output is done with when the second's is written.
        if cache13 is None:
            cache13 = x.new_empty(M * top_k * max(N, K))
        gate_up = _scratch(cache13, x, M, top_k, N)
        activated = _scratch(cache2, x, M * top_k, N // 2)
        down = _scratch(cache13, x, M, top_k, K)
        routing = moe_align_block_size(
            topk_ids[chunk],
            config["BLOCK_SIZE_M"],
            global_num_experts or E,
            expert_map,
            workspace=align_workspace,
        )
        quantized, scale = quantize(x)
        _expert_gemm(quantized, w1, gate_up, scale, w1_scale, weights, *routing,
                     False, top_k, config, block_shape)
        ops.silu_and_mul(activated, gate_up.view(-1, N))
        quantized, scale = quantize(activated)
        _expert_gemm(quantized, w2, down, scale, w2_scale, weights, *routing,
                     True, 1, config, block_shape)
        ops.moe_sum(down, out[chunk])
    return out
