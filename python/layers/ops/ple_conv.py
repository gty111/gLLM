"""Fused PLE causal convolution and residual for packed requests.

Each token's dilated depthwise convolution reads earlier rows of its own
request, or the request's carried history when the lag reaches before the
chunk. One kernel gathers the taps, accumulates in FP32 and applies the
branch and residual adds, so the ``[tokens, hc_count * hidden]`` activations
are read once instead of once per tap and per elementwise step.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _ple_conv_residual(
    out_ptr,
    streams_ptr,
    gated_ptr,
    normalized_ptr,
    history_ptr,
    weight_ptr,
    requests_ptr,
    relative_ptr,
    history_request_stride,
    history_row_stride,
    width: tl.constexpr,
    taps: tl.constexpr,
    dilation: tl.constexpr,
    length: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    request = tl.load(requests_ptr + token).to(tl.int64)
    relative = tl.load(relative_ptr + token).to(tl.int64)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for tap in tl.static_range(taps):
        lag = (taps - 1 - tap) * dilation
        weight = tl.load(weight_ptr + cols * taps + tap, mask=mask).to(tl.float32)
        if relative >= lag:
            value = tl.load(normalized_ptr + (token - lag) * width + cols, mask=mask)
        else:
            row = length + relative - lag
            value = tl.load(
                history_ptr
                + request * history_request_stride
                + row * history_row_stride
                + cols,
                mask=mask,
            )
        acc += value.to(tl.float32) * weight
    dtype = out_ptr.dtype.element_ty
    conv = acc.to(dtype).to(tl.float32)
    silu = (conv / (1.0 + tl.exp(-conv))).to(dtype).to(tl.float32)
    gated = tl.load(gated_ptr + token * width + cols, mask=mask).to(tl.float32)
    branch = (gated + silu).to(dtype).to(tl.float32)
    streams = tl.load(streams_ptr + token * width + cols, mask=mask).to(tl.float32)
    tl.store(out_ptr + token * width + cols, (streams + branch).to(dtype), mask=mask)


def ple_conv_residual(streams, gated, normalized, history, weight, requests, relative, *, dilation):
    """``streams + (gated + silu(conv))`` with the packed causal convolution.

    ``history`` is ``[requests, (taps - 1) * dilation, width]`` oldest to
    newest; ``requests`` / ``relative`` give each token's request and offset
    within its chunk. Rounding follows the eager composition: the FP32
    convolution, SiLU and branch sum each round to the activation dtype.
    """
    tokens, width = streams.shape
    out = torch.empty_like(streams)
    if tokens == 0:
        return out
    streams, gated, normalized = (t.contiguous() for t in (streams, gated, normalized))
    if history.stride(-1) != 1:
        history = history.contiguous()
    block = 1024
    _ple_conv_residual[(tokens, triton.cdiv(width, block))](
        out,
        streams,
        gated,
        normalized,
        history,
        weight.reshape(width, -1).contiguous(),
        requests,
        relative,
        history.stride(0),
        history.stride(1),
        width=width,
        taps=weight.shape[-1],
        dilation=dilation,
        length=history.shape[1],
        BLOCK=block,
        num_warps=4,
    )
    return out
