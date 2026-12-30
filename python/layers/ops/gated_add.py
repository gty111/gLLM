"""Add a dense branch scaled by a per-token sigmoid gate.

The gate of a shared expert is one logit per token, ``x @ weight``. Composed
from tensor ops it takes a GEMM, its split-K reduction, a sigmoid and an
``addcmul``: four launches around a dot product. One program per token does
all of it.
"""

import torch
import triton
import triton.language as tl

from gllm.layers.ops.pdl import pdl_epilogue, pdl_mode, pdl_prologue


@triton.jit
def _sigmoid_gated_add(
    out_ptr,
    base_ptr,
    branch_ptr,
    x_ptr,
    weight_ptr,
    base_stride,
    branch_stride,
    x_stride,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl_prologue(PDL)
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    logit = 0.0
    for start in range(0, width, BLOCK):
        cols = start + lanes
        mask = cols < width
        x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0)
        weight = tl.load(weight_ptr + cols, mask=mask, other=0.0)
        logit += tl.sum(x.to(tl.float32) * weight.to(tl.float32), axis=0)
    # Round the logit and the gate like the composition does.
    dtype = out_ptr.dtype.element_ty
    gate = tl.sigmoid(logit.to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + lanes
        mask = cols < width
        base = tl.load(base_ptr + row * base_stride + cols, mask=mask, other=0.0)
        branch = tl.load(branch_ptr + row * branch_stride + cols, mask=mask, other=0.0)
        total = base.to(tl.float32) + gate * branch.to(tl.float32)
        tl.store(out_ptr + row * width + cols, total.to(dtype), mask=mask)
    pdl_epilogue(PDL)


def sigmoid_gated_add(
    base: torch.Tensor, branch: torch.Tensor, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``base + sigmoid(x @ weight.T) * branch`` for ``[tokens, width]``
    inputs and a ``[1, width]`` gate weight."""
    tokens, width = x.shape
    tensors = (base, branch, x, weight)
    if not x.is_cuda or any(t.stride(-1) != 1 or t.dtype != x.dtype for t in tensors):
        gate = torch.sigmoid(torch.nn.functional.linear(x, weight))
        return torch.addcmul(base, gate, branch)
    out = torch.empty((tokens, width), device=x.device, dtype=x.dtype)
    if tokens == 0:
        return out
    _sigmoid_gated_add[(tokens,)](
        out,
        base,
        branch,
        x,
        weight,
        base.stride(0),
        branch.stride(0),
        x.stride(0),
        width=width,
        BLOCK=min(1024, triton.next_power_of_2(width)),
        PDL=pdl_mode(x, tokens),
        num_warps=4,
    )
    return out
