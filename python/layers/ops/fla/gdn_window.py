"""Gated delta rule over a speculative window whose accepted length is not
known yet.

One token changes a head's state ``S`` (``[V, K]``) by a decay and a rank-1
update::

    S_t = exp(g_t) S_{t-1} + d_t k_t^T,   o_t = S_t q_t
    d_t = beta_t (v_t - exp(g_t) S_{t-1} k_t)

so the state after any token of the window is the state before it and the
``(g, d, k)`` of the tokens up to there. A request therefore keeps one full
state and a ring of updates instead of a full state per token of its window:

* the state, which lags the request by the ring's ``live`` updates;
* the ring's updates, of which the last window's rejected ones are dropped by
  not counting them.

:func:`begin_windows` runs once per forward and settles how many updates of
each row are live; :func:`gdn_window` runs a layer; :func:`fold_windows`
applies what is live to the state when the request leaves speculation.

A window reads the state once. Small batches run the recurrence on it in one
kernel (:func:`_window_kernel`), which folds the ring as it goes. For larger
ones only the state's products with the window's ``k`` and ``q`` matter, so
three kernels split the work: fold the rings that have no room for another
window, project the states, and run the recurrence on the projections.

Matrix products run on the tensor cores in TF32, whose 10 mantissa bits would
leave errors of 1e-3 in the states. Two things keep them at FP32's 1e-6: the
ring holds ``k`` as the model computed it, in a 16-bit type TF32 represents
exactly, with its normalization moved into ``d``; and an FP32 operand is split
into two TF32 ones (:func:`_split`).
"""

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from gllm.layers.ops.pdl import pdl_epilogue, pdl_mode, pdl_prologue
from gllm.layers.ops.triton_launch import launcher

# Rows up to which the single kernel is faster (measured with 32 heads of
# 128 x 128 and windows of 4).
SINGLE_KERNEL_ROWS = 4


def ring_size(window: int) -> int:
    """Updates a ring holds for windows of ``window`` tokens: a power of two,
    at least 8 (the inner dimension a matrix product needs)."""
    return max(8, triton.next_power_of_2(4 * window))


@dataclass
class WindowRows:
    """The rows of one speculative forward: ``[rows]`` int32 each.

    ``start`` and ``live`` (the ring's first live update and their number)
    are written by :func:`begin_windows`.
    """

    state: torch.Tensor     # state slot
    window: torch.Tensor    # window slot, which holds the ring
    accepted: torch.Tensor  # tokens kept of the previous window, 0 without one
    start: torch.Tensor
    live: torch.Tensor
    row_count: Optional[torch.Tensor] = None  # rows in use, on the device

    @property
    def num_rows(self) -> int:
        return self.state.shape[0]


@triton.jit
def _begin_kernel(
    window_slots, accepted_ptr, cursor, cursor_stride, start_ptr, live_ptr, row_count,
    T: tl.constexpr, R: tl.constexpr, FOLDS_ALL: tl.constexpr, HAS_ROW_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    if HAS_ROW_COUNT:
        if row >= tl.load(row_count):
            return
    p = cursor + tl.load(window_slots + row).to(tl.int64) * cursor_stride
    accepted = tl.load(accepted_ptr + row).to(tl.int32)
    start, live = 0, 0
    if accepted > 0:
        start = tl.load(p)
        live = tl.load(p + 1) + accepted
    tl.store(start_ptr + row, start)
    tl.store(live_ptr + row, live)
    if FOLDS_ALL:
        full = True
    else:
        full = live + 2 * T > R
    # Where this forward leaves the ring, not counting its own window.
    tl.store(p, tl.where(full, (start + live) % R, start))
    tl.store(p + 1, tl.where(full, 0, live))


@triton.jit
def _gate(a, b, A_log, dt_bias, at_a, at_b, i_hv):
    x = tl.load(a + at_a).to(tl.float32) + tl.load(dt_bias + i_hv).to(tl.float32)
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    g = -tl.exp(tl.load(A_log + i_hv).to(tl.float32)) * softplus
    return g, tl.sigmoid(tl.load(b + at_b).to(tl.float32))


@triton.jit
def _split(x):
    """``x`` as the sum of what TF32 keeps of it and the rest."""
    high = (x.to(tl.int32, bitcast=True) & -8192).to(tl.float32, bitcast=True)
    return high, x - high


@triton.jit
def _window_kernel(
    qkv, a, b, A_log, dt_bias, out, state, delta, key, decay,
    state_slots, window_slots, start_ptr, live_ptr, row_count, scale,
    qkv_stride, a_stride, b_stride, state_stride, delta_stride, key_stride, decay_stride,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    T: tl.constexpr, R: tl.constexpr, HAS_ROW_COUNT: tl.constexpr, PDL: tl.constexpr,
):
    """Fold the ring, then run the window token by token on the state."""
    pdl_prologue(PDL)
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if HAS_ROW_COUNT:
        if i_n >= tl.load(row_count):
            return
    i_h = i_hv // (HV // H)
    slot = tl.load(state_slots + i_n).to(tl.int64)
    win = tl.load(window_slots + i_n).to(tl.int64)
    live, start = tl.load(live_ptr + i_n), tl.load(start_ptr + i_n)
    ok, ov = tl.arange(0, K), i_v * BV + tl.arange(0, BV)
    p_d = delta + win * delta_stride + i_hv * R * V + ov
    p_k = key + win * key_stride + i_h * R * K + ok
    p_g = decay + win * decay_stride + i_hv * R
    p_s = state + slot * state_stride + (i_hv * V + ov[:, None]) * K + ok[None, :]
    s = tl.load(p_s).to(tl.float32)
    if live > 0:
        for i in range(0, live):
            at = (start + i) % R
            s *= tl.exp(tl.load(p_g + at))
            s += tl.load(p_d + at * V)[:, None] * tl.load(p_k + at * K).to(tl.float32)[None, :]
        tl.store(p_s, s.to(state.dtype.element_ty))
    for t in range(0, T):
        row = (i_n * T + t).to(tl.int64)
        px = qkv + row * qkv_stride
        q = tl.load(px + i_h * K + ok).to(tl.float32)
        k = tl.load(px + (H + i_h) * K + ok).to(tl.float32)
        v = tl.load(px + 2 * H * K + i_hv * V + ov).to(tl.float32)
        g, beta = _gate(a, b, A_log, dt_bias, row * a_stride + i_hv, row * b_stride + i_hv, i_hv)
        q = q * tl.rsqrt(tl.sum(q * q) + 1e-6) * scale
        norm = tl.rsqrt(tl.sum(k * k) + 1e-6)
        s *= tl.exp(g)
        d = norm * beta * (v - norm * tl.sum(s * k[None, :], 1))
        s += d[:, None] * k[None, :]
        o = tl.sum(s * q[None, :], 1)
        tl.store(out + (row * HV + i_hv) * V + ov, o.to(out.dtype.element_ty))
        at = (start + live + t) % R
        tl.store(p_d + at * V, d)
        if i_v == 0:
            tl.store(p_g + at, g)
            if i_hv % (HV // H) == 0:
                tl.store(p_k + at * K, k.to(key.dtype.element_ty))
    pdl_epilogue(PDL)


@triton.jit
def _ring_weights(p_g, start, live, R: tl.constexpr):
    """The decay each live update has seen since, and that of the state."""
    ol = tl.arange(0, R)
    g = tl.load(p_g + (start + ol) % R, mask=ol < live, other=0.0)
    since = tl.sum(tl.where(ol[None, :] > ol[:, None], g[None, :], 0.0), 1)
    return tl.exp(since), tl.exp(tl.sum(g, 0))


@triton.jit
def _folded(s, p_d, p_k, p_g, start, live, ov, ok, K: tl.constexpr, V: tl.constexpr, R: tl.constexpr):
    """The state block ``s`` with the ring's live updates applied."""
    ol = tl.arange(0, R)
    weight, base = _ring_weights(p_g, start, live, R)
    at, mask = (start + ol) % R, ol < live
    k = tl.load(p_k + at[:, None] * K + ok[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    d = tl.load(p_d + at[None, :] * V + ov[:, None], mask=mask[None, :], other=0.0)
    high, low = _split(d * weight[None, :])
    return base * s + tl.dot(high, k) + tl.dot(low, k)


@triton.jit
def _load_columns(qkv, qkv_stride, i_n, i_h, H: tl.constexpr, K: tl.constexpr,
                  T: tl.constexpr, W: tl.constexpr):
    """The window's raw ``k``, then its ``q``, a row each of ``[2 * W, K]``:
    ``W`` is ``T`` rounded up to a power of two, with zero rows past ``T``."""
    ok, oc = tl.arange(0, K), tl.arange(0, 2 * W)
    at = (i_n * T + oc % W) * qkv_stride + tl.where(oc < W, H * K, 0) + i_h * K
    return tl.load(qkv + at[:, None] + ok[None, :], mask=(oc % W < T)[:, None], other=0.0).to(tl.float32)


@triton.jit
def _project_kernel(
    qkv, projections, state, delta, key, decay,
    state_slots, window_slots, start_ptr, live_ptr, row_count,
    qkv_stride, state_stride, delta_stride, key_stride, decay_stride,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    T: tl.constexpr, W: tl.constexpr, R: tl.constexpr, FOLD: tl.constexpr,
    HAS_ROW_COUNT: tl.constexpr,
    PDL: tl.constexpr,
):
    """The state times the window's raw ``k`` (columns ``0..W``) and ``q``.

    ``FOLD`` takes the rows whose ring has no room for another window after
    this one, and folds it first; the other launch takes the rest.
    """
    pdl_prologue(PDL)
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if HAS_ROW_COUNT:
        if i_n >= tl.load(row_count):
            return
    live = tl.load(live_ptr + i_n)
    if FOLD:
        if live + 2 * T <= R:
            return
    else:
        if live + 2 * T > R:
            return
    i_h = i_hv // (HV // H)
    C: tl.constexpr = 2 * W
    ok, ov, oc = tl.arange(0, K), i_v * BV + tl.arange(0, BV), tl.arange(0, C)
    slot = tl.load(state_slots + i_n).to(tl.int64)
    p_s = state + slot * state_stride + (i_hv * V + ov[:, None]) * K + ok[None, :]
    s = tl.load(p_s).to(tl.float32)
    if FOLD:
        win = tl.load(window_slots + i_n).to(tl.int64)
        s = _folded(
            s, delta + win * delta_stride + i_hv * R * V, key + win * key_stride + i_h * R * K,
            decay + win * decay_stride + i_hv * R, tl.load(start_ptr + i_n), live, ov, ok, K, V, R)
        tl.store(p_s, s.to(state.dtype.element_ty))
    x = tl.trans(_load_columns(qkv, qkv_stride, i_n, i_h, H, K, T, W))
    row = (i_n * HV + i_hv).to(tl.int64)
    high, low = _split(s)
    tl.store(
        projections + (row * C + oc[None, :]) * V + ov[:, None], tl.dot(high, x) + tl.dot(low, x))
    pdl_epilogue(PDL)


@triton.jit
def _recur_kernel(
    qkv, a, b, A_log, dt_bias, out, projections, delta, key, decay,
    window_slots, start_ptr, live_ptr, row_count, scale,
    qkv_stride, a_stride, b_stride, delta_stride, key_stride, decay_stride,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    T: tl.constexpr, W: tl.constexpr, R: tl.constexpr, HAS_ROW_COUNT: tl.constexpr,
    PDL: tl.constexpr,
):
    """The window's recurrence on the projections, which every update moves
    by a rank-1 term too."""
    pdl_prologue(PDL)
    i_n, i_hv = tl.program_id(0), tl.program_id(1)
    if HAS_ROW_COUNT:
        if i_n >= tl.load(row_count):
            return
    i_h = i_hv // (HV // H)
    C: tl.constexpr = 2 * W
    win = tl.load(window_slots + i_n).to(tl.int64)
    live, start = tl.load(live_ptr + i_n), tl.load(start_ptr + i_n)
    if live + 2 * T > R:  # folded just now
        start = (start + live) % R
        live = 0
    p_d = delta + win * delta_stride + i_hv * R * V
    p_k = key + win * key_stride + i_h * R * K
    p_g = decay + win * decay_stride + i_hv * R
    ok, ov, oc, ol = tl.arange(0, K), tl.arange(0, V), tl.arange(0, C), tl.arange(0, R)
    x = _load_columns(qkv, qkv_stride, i_n, i_h, H, K, T, W)
    norm = tl.rsqrt(tl.sum(x * x, 1) + 1e-6) * tl.where(oc < W, 1.0, scale)
    head = (i_n * HV + i_hv).to(tl.int64)
    m = tl.load(projections + (head * C + oc[:, None]) * V + ov[None, :])  # [C, V]
    if live > 0:
        weight, base = _ring_weights(p_g, start, live, R)
        at, mask = (start + ol) % R, (ol < live)[:, None]
        rk = tl.load(p_k + at[:, None] * K + ok[None, :], mask=mask, other=0.0).to(tl.float32)
        rd = tl.load(p_d + at[:, None] * V + ov[None, :], mask=mask, other=0.0)
        xk_high, xk_low = _split(tl.dot(x, tl.trans(rk)))
        rd_high, rd_low = _split(rd * weight[:, None])
        m = m * base + tl.dot(xk_high, rd_high)
        m += tl.dot(xk_high, rd_low)
        m += tl.dot(xk_low, rd_high)
    m = m * norm[:, None]
    x = x * norm[:, None]
    for t in tl.static_range(T):
        row = (i_n * T + t).to(tl.int64)
        g, beta = _gate(a, b, A_log, dt_bias, row * a_stride + i_hv, row * b_stride + i_hv, i_hv)
        k = tl.load(qkv + row * qkv_stride + (H + i_h) * K + ok).to(tl.float32)
        k_norm = tl.sum(tl.where(oc == t, norm, 0.0), 0)
        v = tl.load(qkv + row * qkv_stride + 2 * H * K + i_hv * V + ov).to(tl.float32)
        m = m * tl.exp(g)
        d = k_norm * beta * (v - tl.sum(tl.where((oc == t)[:, None], m, 0.0), 0))
        m += tl.sum(x * k[None, :], 1)[:, None] * d[None, :]
        o = tl.sum(tl.where((oc == W + t)[:, None], m, 0.0), 0)
        tl.store(out + (row * HV + i_hv) * V + ov, o.to(out.dtype.element_ty))
        at = (start + live + t) % R
        tl.store(p_d + at * V + ov, d)
        tl.store(p_g + at, g)
        if i_hv % (HV // H) == 0:
            tl.store(p_k + at * K + ok, k.to(key.dtype.element_ty))
    pdl_epilogue(PDL)


@triton.jit
def _fold_kernel(
    state, delta, key, decay, cursor, state_slots, window_slots, accepted_ptr,
    state_layer, state_stride, delta_layer, delta_stride, key_layer, key_stride,
    decay_layer, decay_stride, cursor_stride, LAYERS: tl.constexpr,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    R: tl.constexpr,
):
    i_v, i_hv = tl.program_id(0), tl.program_id(2)
    i_n, layer = tl.program_id(1) // LAYERS, (tl.program_id(1) % LAYERS).to(tl.int64)
    slot = tl.load(state_slots + i_n).to(tl.int64)
    win = tl.load(window_slots + i_n).to(tl.int64)
    start = tl.load(cursor + win * cursor_stride)
    live = tl.load(cursor + win * cursor_stride + 1) + tl.load(accepted_ptr + i_n).to(tl.int32)
    ok, ov = tl.arange(0, K), i_v * BV + tl.arange(0, BV)
    p_s = state + layer * state_layer + slot * state_stride + (i_hv * V + ov[:, None]) * K + ok[None, :]
    s = _folded(
        tl.load(p_s).to(tl.float32),
        delta + layer * delta_layer + win * delta_stride + i_hv * R * V,
        key + layer * key_layer + win * key_stride + (i_hv // (HV // H)) * R * K,
        decay + layer * decay_layer + win * decay_stride + i_hv * R,
        start, live, ov, ok, K, V, R)
    tl.store(p_s, s.to(state.dtype.element_ty))


_begin_launch = launcher(_begin_kernel)
_window_launch = launcher(_window_kernel)
_project_launch = launcher(_project_kernel)
_recur_launch = launcher(_recur_kernel)


def _folds_all(rows: int) -> bool:
    return rows <= SINGLE_KERNEL_ROWS


def begin_windows(rows: WindowRows, cursor: torch.Tensor, window: int, ring: int) -> None:
    """Settle ``rows.start`` and ``rows.live`` for a forward of windows of
    ``window`` tokens, and move each row's ``cursor`` (``[window slots, 2]``)
    past what the forward folds."""
    _begin_launch[(rows.num_rows,)](
        rows.window, rows.accepted, cursor, cursor.stride(0), rows.start, rows.live,
        rows.row_count, T=window, R=ring, FOLDS_ALL=_folds_all(rows.num_rows),
        HAS_ROW_COUNT=rows.row_count is not None,
    )


def _head_shape(state, key):
    heads, value_dim, key_dim = state.shape[1:]
    if triton.next_power_of_2(key_dim) != key_dim or triton.next_power_of_2(value_dim) != value_dim:
        raise ValueError(f"head dimensions must be powers of two, got {value_dim} x {key_dim}")
    return key.shape[1], heads, key_dim, value_dim


def gdn_window(
    rows: WindowRows, mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
    A_log: torch.Tensor, dt_bias: torch.Tensor, scale: float,
    state: torch.Tensor, delta: torch.Tensor, key: torch.Tensor, decay: torch.Tensor,
    *, out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One layer's output ``[tokens, value heads, V]`` for windows packed row
    after row, whose updates it appends to the rings.

    ``mixed_qkv`` is ``[tokens, q | k | v]``; ``state`` ``[state slots, value
    heads, V, K]``, ``delta`` ``[window slots, value heads, ring, V]``, ``key``
    ``[window slots, key heads, ring, K]`` and ``decay`` ``[window slots, value
    heads, ring]`` are this layer's; ``key`` has the type of ``mixed_qkv``, the
    others are FP32.
    """
    H, HV, K, V = _head_shape(state, key)
    n, ring = rows.num_rows, delta.shape[2]
    tokens = mixed_qkv.shape[0]
    window = tokens // n
    if key.dtype != mixed_qkv.dtype or key.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"{mixed_qkv.dtype} inputs for rings of {key.dtype}")
    if tokens != n * window or 4 * window > ring:
        raise ValueError(f"{tokens} tokens in {n} windows for rings of {ring}")
    if out is None:
        out = mixed_qkv.new_empty((tokens, HV, V))
    BV = min(V, 32)
    shape = dict(H=H, HV=HV, K=K, V=V, T=window, R=ring, HAS_ROW_COUNT=rows.row_count is not None)
    blocks = (V // BV) * n * HV
    slots = (rows.state, rows.window, rows.start, rows.live, rows.row_count)
    rings = (delta.stride(0), key.stride(0), decay.stride(0))
    if _folds_all(n):
        if n <= 2:
            # Too few blocks to fill the device: smaller ones finish sooner.
            BV, blocks = min(V, 16), (V // min(V, 16)) * n * HV
        _window_launch[(V // BV, n, HV)](
            mixed_qkv, a, b, A_log, dt_bias, out, state, delta, key, decay, *slots, scale,
            mixed_qkv.stride(0), a.stride(0), b.stride(0), state.stride(0), *rings,
            BV=BV, PDL=pdl_mode(state, blocks), num_warps=4, **shape,
        )
        return out
    padded = triton.next_power_of_2(window)
    projections = torch.empty((n, HV, 2 * padded, V), dtype=torch.float32, device=state.device)
    for fold in (True, False):
        _project_launch[(V // BV, n, HV)](
            mixed_qkv, projections, state, delta, key, decay, *slots,
            mixed_qkv.stride(0), state.stride(0), *rings,
            BV=BV, W=padded, FOLD=fold, PDL=pdl_mode(state, blocks), num_warps=4, **shape,
        )
    _recur_launch[(n, HV)](
        mixed_qkv, a, b, A_log, dt_bias, out, projections, delta, key, decay, *slots[1:], scale,
        mixed_qkv.stride(0), a.stride(0), b.stride(0), *rings,
        W=padded, PDL=pdl_mode(state, n * HV), num_warps=4, **shape,
    )
    return out


def fold_windows(
    state_slots: torch.Tensor, window_slots: torch.Tensor, accepted: torch.Tensor,
    cursor: torch.Tensor, state: torch.Tensor, delta: torch.Tensor, key: torch.Tensor,
    decay: torch.Tensor,
) -> None:
    """Bring the states of requests that leave speculation up to date, in
    every layer: the tensors are :func:`gdn_window`'s with a leading layer
    axis, ``accepted`` the tokens kept of each row's last window."""
    H, HV, K, V = _head_shape(state[0], key[0])
    layers, ring, BV = state.shape[0], delta.shape[3], min(V, 32)
    _fold_kernel[(V // BV, state_slots.numel() * layers, HV)](
        state, delta, key, decay, cursor, state_slots, window_slots, accepted,
        state.stride(0), state.stride(1), delta.stride(0), delta.stride(1),
        key.stride(0), key.stride(1), decay.stride(0), decay.stride(1), cursor.stride(0),
        LAYERS=layers, H=H, HV=HV, K=K, V=V, BV=BV, R=ring, num_warps=4,
    )
