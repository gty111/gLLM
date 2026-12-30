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
def _causal_conv1d_update_kernel(
    x_ptr,
    w_ptr,
    conv_state_ptr,
    windows_ptr,
    state_slots_ptr,
    window_slots_ptr,
    accepted_ptr,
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
    stride_windows_seq: tl.constexpr,
    stride_windows_step: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_WINDOWS: tl.constexpr,
    HAS_ROW_COUNT: tl.constexpr,
):
    """One program owns one ``(row, feature tile)``. The whole incoming window
    is in registers before any is overwritten, so the source may also be one
    of the row's destinations."""
    idx_seq = tl.program_id(0)
    if HAS_ROW_COUNT:
        batch = tl.load(row_count_ptr)
    if idx_seq >= batch:
        return
    feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    feat_mask = feats < dim

    state = conv_state_ptr + tl.load(state_slots_ptr + idx_seq).to(tl.int64) * stride_state_seq
    source, dest = state, state
    if HAS_WINDOWS:
        dest = windows_ptr + tl.load(window_slots_ptr + idx_seq).to(tl.int64) * stride_windows_seq
        accepted = tl.load(accepted_ptr + idx_seq).to(tl.int32)
        if accepted > 0:
            source = dest + (accepted - 1) * stride_windows_step
    source = source + feats * stride_state_dim
    dest = dest + feats * stride_state_dim
    col0 = tl.load(source, mask=feat_mask, other=0.0)
    col1 = tl.load(source + stride_state_token, mask=feat_mask, other=0.0)
    col2 = tl.load(source + 2 * stride_state_token, mask=feat_mask, other=0.0)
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

        after = dest + token * stride_windows_step
        tl.store(after, col0, mask=feat_mask)
        tl.store(after + stride_state_token, col1, mask=feat_mask)
        tl.store(after + 2 * stride_state_token, col2, mask=feat_mask)


_update_launch = launcher(_causal_conv1d_update_kernel)


def _launch_update(x, conv_state, weight, state_slots, windows, window_slots, accepted, row_count):
    batch, dim, seqlen = x.shape
    _check_shapes(dim, weight, conv_state)
    out = torch.empty_like(x)
    _update_launch[(batch, triton.cdiv(dim, _BLOCK_N))](
        x,
        weight,
        conv_state,
        windows,
        state_slots,
        window_slots,
        accepted,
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
        0 if windows is None else windows.stride(0),
        0 if windows is None else windows.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        _BLOCK_N,
        windows is not None,  # HAS_WINDOWS
        row_count is not None,  # HAS_ROW_COUNT
    )
    return out


def causal_conv1d_update_window(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    windows: torch.Tensor,
    weight: torch.Tensor,
    rows,
) -> torch.Tensor:
    """Conv of ``x`` ``(batch, dim, seqlen)``, a speculative window per row.

    ``windows`` ``(window slots, >=seqlen, dim, width - 1)`` receives the conv
    history after every token; a row continues from the one after its last
    accepted token, or from ``conv_state`` when it has no window before this.
    ``rows`` is a :class:`gllm.layers.ops.fla.gdn_window.WindowRows`.
    """
    if windows.shape[1] < x.shape[2] or windows.shape[2:] != conv_state.shape[1:]:
        raise ValueError(
            f"windows {tuple(windows.shape)} of state {tuple(conv_state.shape)} "
            f"for {x.shape[2]} tokens")
    if windows.stride()[2:] != conv_state.stride()[1:]:
        raise ValueError("windows and conv state must share their inner layout")
    return _launch_update(
        x, conv_state, weight, rows.state, windows, rows.window, rows.accepted, rows.row_count)


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    state_indices: torch.Tensor,
    row_count: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Conv of one token per row, ``x`` ``(batch, dim)``: every row continues
    from, and updates, the history in its slot ``state_indices``. ``row_count``
    (a one-element device tensor) limits the rows processed, so a graph can
    launch a fixed batch."""
    return _launch_update(
        x.unsqueeze(-1), conv_state, weight, state_indices, None, None, None, row_count
    ).squeeze(-1)
