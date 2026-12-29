# Copyright (c) 2024, Tri Dao.
# Adapted from https://github.com/Dao-AILab/causal-conv1d/blob/main/causal_conv1d/causal_conv1d_interface.py
"""Depthwise causal conv (width 4, SiLU) of the GDN layers, over paged state.

Two kernels: one runs packed prefill sequences of any length, the other a fixed
number of tokens per row and checkpoints the window after each. A window is the
last ``WIDTH - 1`` inputs, oldest first, in ``[blocks, dim, WIDTH - 1]``.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from gllm.layers.ops.triton_launch import launcher

WIDTH = 4
# Tokens and channels per program of the prefill kernel.
CONV_BLOCK_M = 8
_BLOCK_N = 256


@triton.jit()
def _conv_step(col0, col1, col2, current, w0, w1, w2, w3):
    acc = tl.zeros(col0.shape, dtype=tl.float32)
    acc += col0 * w0
    acc += col1 * w1
    acc += col2 * w2
    acc += current * w3
    return acc / (1 + tl.exp(-acc))


@triton.jit()
def _load_weights(w_ptr, stride_w_dim, stride_w_width, feats, feat_mask):
    w = w_ptr + feats * stride_w_dim
    return (
        tl.load(w, feat_mask, 0.0),
        tl.load(w + stride_w_width, feat_mask, 0.0),
        tl.load(w + 2 * stride_w_width, feat_mask, 0.0),
        tl.load(w + 3 * stride_w_width, feat_mask, 0.0),
    )


@triton.jit()
def _causal_conv1d_fwd_kernel(
    x_ptr,  # (dim, tokens), sequences packed along the tokens
    w_ptr,  # (dim, WIDTH)
    state_ptr,
    state_indices_ptr,
    has_initial_state_ptr,
    query_start_loc_ptr,
    program_table_ptr,  # optional (programs, 2) of (sequence, chunk); -1 = idle
    o_ptr,
    dim: tl.constexpr,
    stride_x_dim: tl.constexpr,
    stride_x_token: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_state_seq: tl.constexpr,
    stride_state_dim: tl.constexpr,
    stride_state_token: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PROGRAM_TABLE: tl.constexpr,
):
    """One program owns one chunk of one sequence, so that only the program of
    chunk 0 touches the sequence's state."""
    if USE_PROGRAM_TABLE:
        # A graph launches a fixed program count; the table maps each program
        # to this step's (sequence, chunk) pairs.
        idx_seq = tl.load(program_table_ptr + 2 * tl.program_id(0))
        chunk = tl.load(program_table_ptr + 2 * tl.program_id(0) + 1)
        if idx_seq < 0:
            return
    else:
        idx_seq = tl.program_id(0)
        chunk = tl.program_id(1)
    feats = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    feat_mask = feats < dim

    seq_start = tl.load(query_start_loc_ptr + idx_seq)
    seqlen = tl.load(query_start_loc_ptr + idx_seq + 1) - seq_start
    token_offset = BLOCK_M * chunk
    segment_len = min(BLOCK_M, seqlen - token_offset)
    if segment_len <= 0:
        return
    block = tl.load(state_indices_ptr + idx_seq).to(tl.int64)
    if block < 0:
        return

    x_base = x_ptr + seq_start * stride_x_token + feats * stride_x_dim
    if chunk == 0:
        # The window before the sequence, then the one it leaves behind.
        state = state_ptr + block * stride_state_seq + feats * stride_state_dim
        has_state = tl.load(has_initial_state_ptr + idx_seq).to(tl.int1)
        prior = feat_mask & has_state
        col0 = tl.load(state, prior, 0.0)
        col1 = tl.load(state + stride_state_token, prior, 0.0)
        col2 = tl.load(state + 2 * stride_state_token, prior, 0.0)

        x_end = x_base + (seqlen - 1) * stride_x_token
        last = tl.load(x_end, feat_mask, 0.0)
        if seqlen >= 3:
            new0 = tl.load(x_end - 2 * stride_x_token, feat_mask, 0.0)
            new1 = tl.load(x_end - stride_x_token, feat_mask, 0.0)
        elif seqlen == 2:
            new0 = col2
            new1 = tl.load(x_end - stride_x_token, feat_mask, 0.0)
        else:
            new0 = col1
            new1 = col2
        # Keep the stores behind the loads they overwrite.
        tl.debug_barrier()
        tl.store(state, new0, mask=feat_mask)
        tl.store(state + stride_state_token, new1, mask=feat_mask)
        tl.store(state + 2 * stride_state_token, last, mask=feat_mask)
    else:
        prior_x = x_base + (token_offset - 3) * stride_x_token
        col0 = tl.load(prior_x, feat_mask, 0.0, cache_modifier=".ca")
        col1 = tl.load(prior_x + stride_x_token, feat_mask, 0.0, cache_modifier=".ca")
        col2 = tl.load(prior_x + 2 * stride_x_token, feat_mask, 0.0, cache_modifier=".ca")

    w0, w1, w2, w3 = _load_weights(w_ptr, stride_w_dim, stride_w_width, feats, feat_mask)
    x_chunk = x_base + token_offset * stride_x_token
    o_chunk = o_ptr + (seq_start + token_offset) * stride_o_token + feats * stride_o_dim
    for token in range(segment_len):
        current = tl.load(x_chunk + token * stride_x_token, feat_mask, 0.0)
        out = _conv_step(col0, col1, col2, current, w0, w1, w2, w3)
        tl.store(o_chunk + token * stride_o_token, out, mask=feat_mask)
        col0 = col1
        col1 = col2
        col2 = current


_fwd_launch = launcher(_causal_conv1d_fwd_kernel)


def _check_shapes(dim: int, weight: torch.Tensor, conv_state: torch.Tensor) -> None:
    if weight.shape != (dim, WIDTH):
        raise ValueError(f"expected conv weights of {(dim, WIDTH)}, got {tuple(weight.shape)}")
    if conv_state.shape[1:] != (dim, WIDTH - 1):
        raise ValueError(
            f"expected conv states of {(dim, WIDTH - 1)}, got {tuple(conv_state.shape[1:])}")


def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: Optional[torch.Tensor],
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    program_table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Conv of packed sequences ``x`` ``(dim, tokens)``.

    Sequence ``i`` holds the tokens ``query_start_loc[i:i + 2]``. It starts from
    the window in block ``state_indices[i]``, or from zeros where
    ``has_initial_state`` is false, and leaves its last window there; a negative
    block skips the sequence. ``seq_lens_cpu`` sizes the launch, unless
    ``program_table`` (``(programs, 2)`` int32 of ``(sequence, chunk of
    CONV_BLOCK_M tokens)``, -1 = idle) names the programs, so that a graph can
    launch a fixed count for varying lengths.
    """
    dim, tokens = x.shape
    _check_shapes(dim, weight, conv_state)
    out = torch.empty_like(x)
    blocks_n = triton.cdiv(dim, _BLOCK_N)
    if program_table is not None:
        grid = (program_table.shape[0], 1, blocks_n)
    else:
        lens = torch.as_tensor(seq_lens_cpu)
        # The lengths may include cached history, which adds no tokens to the
        # packed input and could exceed the grid's bounds.
        longest = min(int(lens.amax()), tokens)
        grid = (lens.numel(), triton.cdiv(longest, CONV_BLOCK_M), blocks_n)
    # Positional: per-launch host time is exposed in eager steps.
    _fwd_launch[grid](
        x,
        weight,
        conv_state,
        state_indices,
        has_initial_state,
        query_start_loc,
        program_table,
        out,
        dim,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        weight.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        out.stride(0),
        out.stride(1),
        CONV_BLOCK_M,
        _BLOCK_N,
        program_table is not None,  # USE_PROGRAM_TABLE
        num_stages=2,
    )
    return out


@triton.jit()
def _causal_conv1d_update_paged_kernel(
    x_ptr,
    w_ptr,
    conv_state_ptr,
    block_table_ptr,
    num_accepted_tokens_ptr,
    row_count_ptr,
    o_ptr,
    batch: int,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    stride_x_seq: tl.constexpr,
    stride_x_dim: tl.constexpr,
    stride_x_token: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_state_seq: tl.constexpr,
    stride_state_dim: tl.constexpr,
    stride_state_token: tl.constexpr,
    stride_table_seq: tl.constexpr,
    stride_table_token: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_ROW_COUNT: tl.constexpr,
):
    """One program owns one ``(row, feature tile)``. The whole incoming window
    is in registers before any checkpoint is overwritten, so the source block
    may also be one of the row's destination blocks."""
    idx_seq = tl.program_id(0)
    if HAS_ROW_COUNT:
        batch = tl.load(row_count_ptr)
    if idx_seq >= batch:
        return
    feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    feat_mask = feats < dim

    row_table = block_table_ptr + idx_seq * stride_table_seq
    source_col = 0
    if seqlen > 1:
        accepted = tl.load(num_accepted_tokens_ptr + idx_seq).to(tl.int32)
        source_col = tl.minimum(tl.maximum(accepted - 1, 0), seqlen - 1)
    source_block = tl.load(row_table + source_col * stride_table_token).to(tl.int64)
    if source_block < 0:
        return

    state = conv_state_ptr + source_block * stride_state_seq + feats * stride_state_dim
    col0 = tl.load(state, mask=feat_mask, other=0.0)
    col1 = tl.load(state + stride_state_token, mask=feat_mask, other=0.0)
    col2 = tl.load(state + 2 * stride_state_token, mask=feat_mask, other=0.0)
    w0, w1, w2, w3 = _load_weights(w_ptr, stride_w_dim, stride_w_width, feats, feat_mask)

    x_base = x_ptr + idx_seq * stride_x_seq + feats * stride_x_dim
    o_base = o_ptr + idx_seq * stride_o_seq + feats * stride_o_dim
    for token in tl.static_range(seqlen):
        current = tl.load(x_base + token * stride_x_token, mask=feat_mask, other=0.0)
        out = _conv_step(col0, col1, col2, current, w0, w1, w2, w3)
        tl.store(o_base + token * stride_o_token, out, mask=feat_mask)
        col0 = col1
        col1 = col2
        col2 = current

        dest_block = tl.load(row_table + token * stride_table_token).to(tl.int64)
        if dest_block >= 0:
            dest = conv_state_ptr + dest_block * stride_state_seq + feats * stride_state_dim
            tl.store(dest, col0, mask=feat_mask)
            tl.store(dest + stride_state_token, col1, mask=feat_mask)
            tl.store(dest + 2 * stride_state_token, col2, mask=feat_mask)


_paged_update_launch = launcher(_causal_conv1d_update_paged_kernel)


def causal_conv1d_update_paged(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    block_table: torch.Tensor,
    num_accepted_tokens: Optional[torch.Tensor],
    row_count: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Conv of ``x`` ``(batch, dim, seqlen)`` that checkpoints every token.

    A row starts from the window in column ``num_accepted_tokens - 1`` of
    ``block_table`` ``(batch, >=seqlen)`` (rows of one token have only column 0
    and take no counts) and token ``t`` writes the window after it to column
    ``t``, the protocol of the GDN recurrent spec kernel. ``row_count`` (a
    one-element device tensor) limits the rows processed, so a graph can launch
    a fixed batch.
    """
    batch, dim, seqlen = x.shape
    if block_table.ndim != 2 or block_table.shape[0] != batch or block_table.shape[1] < seqlen:
        raise ValueError(f"block table {tuple(block_table.shape)} for {batch} rows of {seqlen}")
    if seqlen > 1 and num_accepted_tokens.shape != (batch,):
        raise ValueError(f"{tuple(num_accepted_tokens.shape)} accepted counts for {batch} rows")
    _check_shapes(dim, weight, conv_state)
    out = torch.empty_like(x)
    _paged_update_launch[(batch, triton.cdiv(dim, _BLOCK_N))](
        x,
        weight,
        conv_state,
        block_table,
        num_accepted_tokens,
        row_count,
        out,
        batch,
        dim,
        seqlen,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        weight.stride(0),
        weight.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        block_table.stride(0),
        block_table.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        _BLOCK_N,
        row_count is not None,  # HAS_ROW_COUNT
    )
    return out


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    state_indices: torch.Tensor,
    row_count: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Conv of one token per row, ``x`` ``(batch, dim)``: every row continues
    from, and updates, the window in its block of ``state_indices``."""
    return causal_conv1d_update_paged(
        x.unsqueeze(-1), conv_state, weight, state_indices.unsqueeze(-1), None, row_count
    ).squeeze(-1)
