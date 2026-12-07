"""Sigmoid output gate of attention whose gate lives in the fused projection.

Gated attention projects ``[q | gate]`` per head in one GEMM, so the gate is
a strided view of the projection output. Gating in one kernel reads the
view in place and writes the contiguous ``[tokens, heads * head_dim]`` input
of the output projection, instead of a sigmoid pass over the strided view
followed by a multiply and a compaction.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid_output_gate(
    out_ptr,
    attn_ptr,
    gate_ptr,
    attn_row_stride,
    gate_row_stride,
    gate_head_stride,
    head_dim: tl.constexpr,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    head = cols // head_dim
    lane = cols - head * head_dim
    attn = tl.load(attn_ptr + row * attn_row_stride + cols, mask=mask).to(tl.float32)
    gate = tl.load(
        gate_ptr + row * gate_row_stride + head * gate_head_stride + lane, mask=mask
    ).to(tl.float32)
    dtype = out_ptr.dtype.element_ty
    # Round the gate like the eager composition (sigmoid, then multiply).
    gate = tl.sigmoid(gate).to(dtype).to(tl.float32)
    tl.store(out_ptr + row * width + cols, (attn * gate).to(dtype), mask=mask)


def sigmoid_output_gate(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Return ``attn * sigmoid(gate)`` as contiguous ``[tokens, heads * dim]``.

    ``gate`` is ``[tokens, heads, dim]`` with a unit last stride (any row and
    head strides); ``attn`` holds the same elements per token, contiguous
    within a row.
    """
    tokens, heads, head_dim = gate.shape
    width = heads * head_dim
    attn = attn.reshape(attn.shape[0], width)
    if gate.stride(-1) != 1 or attn.stride(-1) != 1:
        return (attn.view(tokens, heads, head_dim) * torch.sigmoid(gate)).reshape(
            tokens, width
        )
    out = torch.empty((tokens, width), device=attn.device, dtype=attn.dtype)
    if tokens == 0:
        return out
    block = min(1024, triton.next_power_of_2(width))
    _sigmoid_output_gate[(tokens, triton.cdiv(width, block))](
        out,
        attn,
        gate,
        attn.stride(0),
        gate.stride(0),
        gate.stride(1),
        head_dim=head_dim,
        width=width,
        BLOCK=block,
        num_warps=4,
    )
    return out
