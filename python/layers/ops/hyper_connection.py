"""Inference kernels for grouped normalization and gated residual streams."""

import torch
import triton
import triton.language as tl

from gllm.layers.ops.pdl import pdl_epilogue, pdl_mode, pdl_prologue


@triton.jit
def _grouped_norm(
    X,
    W,
    O,
    H: tl.constexpr,
    G: tl.constexpr,
    EPS: tl.constexpr,
    B: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl_prologue(PDL)
    row, group = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, B)
    x = tl.load(X + (row * G + group) * H + d, d < H, 0).to(tl.float32)
    w = tl.load(W + group * H + d, d < H, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / H + EPS)
    tl.store(O + (row * G + group) * H + d, x * inv * (1 + w), d < H)
    pdl_epilogue(PDL)


@triton.jit
def _gate_mix(
    X,
    Gate,
    O,
    H: tl.constexpr,
    G: tl.constexpr,
    BG: tl.constexpr,
    B: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl_prologue(PDL)
    row, tile = tl.program_id(0), tl.program_id(1)
    g = tl.arange(0, BG)
    d = tile * B + tl.arange(0, B)
    offsets = row * G * H + g[:, None] * H + d[None, :]
    mask = (g[:, None] < G) & (d[None, :] < H)
    x = tl.load(X + offsets, mask, 0)
    gate = tl.load(Gate + offsets, mask, 0).to(tl.float32)
    # Keep eager BF16/FP16 rounding at the sigmoid and product boundaries.
    weight = tl.sigmoid(gate).to(x.dtype)
    product = (x.to(tl.float32) * weight.to(tl.float32)).to(x.dtype)
    mixed = tl.sum(tl.where(mask, product.to(tl.float32), 0), 0) / G
    tl.store(O + row * H + d, mixed, d < H)
    pdl_epilogue(PDL)


@triton.jit
def _combine(
    X,
    Block,
    Inject,
    O,
    Shared,
    SharedGate,
    INJECT_STRIDE: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    BG: tl.constexpr,
    B: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl_prologue(PDL)
    row, tile = tl.program_id(0), tl.program_id(1)
    g = tl.arange(0, BG)
    d = tile * B + tl.arange(0, B)
    logits = tl.load(Inject + row * INJECT_STRIDE + g, g < G, 0)
    scaled = (logits.to(tl.float32) / G).to(logits.dtype)
    injection = tl.sigmoid(scaled.to(tl.float32)).to(logits.dtype)
    injection = (2 * injection.to(tl.float32)).to(logits.dtype)
    block = tl.load(Block + row * H + d, d < H, 0)
    if HAS_SHARED:
        # Gated shared expert added to the routed output, rounded once.
        shared = tl.load(Shared + row * H + d, d < H, 0).to(tl.float32)
        # The gate arrives as logits; round its sigmoid like the eager op.
        logit = tl.load(SharedGate + row)
        gate = tl.sigmoid(logit.to(tl.float32)).to(logit.dtype).to(tl.float32)
        block = (block.to(tl.float32) + gate * shared).to(block.dtype)
    offsets = row * G * H + g[:, None] * H + d[None, :]
    mask = (g[:, None] < G) & (d[None, :] < H)
    streams = tl.load(X + offsets, mask, 0)
    product = (block[None, :].to(tl.float32) * injection[:, None].to(tl.float32)).to(
        streams.dtype
    )
    tl.store(O + offsets, streams.to(tl.float32) + product.to(tl.float32), mask)
    pdl_epilogue(PDL)


@triton.jit
def _combine_norm(
    X,
    Block,
    Inject,
    W,
    O,
    N,
    IS: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    EPS: tl.constexpr,
    B: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl_prologue(PDL)
    row, group = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, B)
    offsets = (row * G + group) * H + d
    x = tl.load(X + offsets, d < H, 0)
    block = tl.load(Block + row * H + d, d < H, 0)
    logits = tl.load(Inject + row * IS + group)
    scaled = (logits.to(tl.float32) / G).to(logits.dtype)
    injection = tl.sigmoid(scaled.to(tl.float32)).to(logits.dtype)
    injection = (2 * injection.to(tl.float32)).to(logits.dtype)
    product = (block.to(tl.float32) * injection.to(tl.float32)).to(x.dtype)
    # Materialize the canonical residual with the same rounding as combine.
    combined = (x.to(tl.float32) + product.to(tl.float32)).to(x.dtype)
    tl.store(O + offsets, combined, d < H)
    z = tl.where(d < H, combined.to(tl.float32), 0)
    inv = tl.rsqrt(tl.sum(z * z, 0) / H + EPS)
    w = tl.load(W + group * H + d, d < H, 0).to(tl.float32)
    tl.store(N + offsets, z * inv * (1 + w), d < H)
    pdl_epilogue(PDL)


@triton.jit
def _scaled_silu(
    X,
    O,
    STRIDE: tl.constexpr,
    R: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
    PDL: tl.constexpr,
):
    pdl_prologue(PDL)
    row = tl.program_id(0)
    d = tl.arange(0, B)
    x = tl.load(X + row * STRIDE + d, d < R, 0)
    scaled = (x.to(tl.float32) / G).to(x.dtype).to(tl.float32)
    tl.store(O + row * R + d, scaled * tl.sigmoid(scaled), d < R)
    pdl_epilogue(PDL)


def scaled_silu(x, groups):
    rank = x.shape[-1]
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    rows = x.reshape(-1, rank)
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    pdl = pdl_mode(x, x.numel() // rank)
    _scaled_silu[(x.numel() // rank,)](
        rows,
        output,
        rows.stride(0),
        rank,
        groups,
        triton.next_power_of_2(rank),
        pdl,
        launch_pdl=pdl > 0,
        enable_fp_fusion=False,
    )
    return output


def combine_norm(streams, block, logits, weight, hidden_size, groups, eps):
    streams, block = streams.contiguous(), block.contiguous()
    logits = logits.reshape(-1, groups)
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    output, normalized = torch.empty_like(streams), torch.empty_like(streams)
    rows = streams.numel() // (hidden_size * groups)
    pdl = pdl_mode(streams, rows * groups)
    _combine_norm[(rows, groups)](
        streams,
        block,
        logits,
        weight,
        output,
        normalized,
        logits.stride(0),
        hidden_size,
        groups,
        eps,
        triton.next_power_of_2(hidden_size),
        pdl,
        launch_pdl=pdl > 0,
        enable_fp_fusion=False,
    )
    return output, normalized


def grouped_norm(x, weight, hidden_size, groups, eps):
    x = x.contiguous()
    output = torch.empty_like(x)
    rows = x.numel() // (hidden_size * groups)
    pdl = pdl_mode(x, rows * groups)
    _grouped_norm[(rows, groups)](
        x,
        weight,
        output,
        hidden_size,
        groups,
        eps,
        triton.next_power_of_2(hidden_size),
        pdl,
        launch_pdl=pdl > 0,
        enable_fp_fusion=False,
    )
    return output


def gate_mix(x, gate, hidden_size, groups):
    x, gate = x.contiguous(), gate.contiguous()
    output = x.new_empty((*x.shape[:-1], hidden_size))
    rows = x.numel() // (hidden_size * groups)
    # Small row counts favor narrow CTAs; larger rows need wide tiles, since
    # 256-wide tiles reach only a tenth of memory bandwidth at prefill sizes.
    tile, warps = (128, 8) if rows <= 16 else (min(1024, triton.next_power_of_2(hidden_size)), 4)
    tiles = triton.cdiv(hidden_size, tile)
    pdl = pdl_mode(x, rows * tiles)
    _gate_mix[(rows, tiles)](
        x,
        gate,
        output,
        hidden_size,
        groups,
        triton.next_power_of_2(groups),
        tile,
        pdl,
        num_warps=warps,
        launch_pdl=pdl > 0,
        enable_fp_fusion=False,
    )
    return output


def combine(streams, block, logits, hidden_size, groups, out=None, shared=None):
    """``streams + 2 sigmoid(logits / groups) * block`` per stream group.

    ``shared``, an optional ``(output, gate_logits)`` pair with one logit
    per row, adds ``sigmoid(gate_logits) * output`` to ``block`` first (the
    sigmoid rounded, then one rounding like ``torch.addcmul``).
    """
    streams, block = streams.contiguous(), block.contiguous()
    logits = logits.reshape(-1, groups)
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    output = torch.empty_like(streams) if out is None else out
    if shared is not None:
        shared_output, shared_gate = shared[0].contiguous(), shared[1].reshape(-1).contiguous()
    else:
        shared_output = shared_gate = block
    grid = (streams.numel() // (hidden_size * groups), triton.cdiv(hidden_size, 256))
    pdl = pdl_mode(streams, grid[0] * grid[1])
    _combine[grid](
        streams,
        block,
        logits,
        output,
        shared_output,
        shared_gate,
        logits.stride(0),
        hidden_size,
        groups,
        triton.next_power_of_2(groups),
        256,
        shared is not None,
        pdl,
        launch_pdl=pdl > 0,
        enable_fp_fusion=False,
    )
    return output
