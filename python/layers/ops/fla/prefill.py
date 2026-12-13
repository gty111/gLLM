"""Indexed GDN prefill using a persistent recurrent state pool."""

import inspect
from functools import cache
from math import gcd

import torch
import triton
import triton.language as tl

from gllm.layers.ops.fla.l2norm import l2norm_fwd
from gllm.layers.ops.triton_launch import launcher

FLASHINFER_CHECKPOINT_ALIGNMENT = 64


@triton.jit
def _prepare_prefill_kernel(
    Q,
    K,
    V,
    A,
    B,
    A_LOG,
    BIAS,
    Q_OUT,
    K_OUT,
    V_OUT,
    ALPHA,
    BETA,
    T,
    QS,
    KS,
    VS,
    AS,
    BS,
    HK: tl.constexpr,
    HV: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = rows // HV
    head = rows % HV
    col = tl.arange(0, D)
    live = token < T
    q_live = live & (head < HK)
    q = tl.load(
        Q + token[:, None] * QS + head[:, None] * D + col[None, :],
        q_live[:, None],
        other=0,
    ).to(tl.float32)
    k = tl.load(
        K + token[:, None] * KS + head[:, None] * D + col[None, :],
        q_live[:, None],
        other=0,
    ).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None]
    k = k / tl.sqrt(tl.sum(k * k, axis=1) + 1e-6)[:, None]
    q_off = (token[:, None] * HK + head[:, None]) * D + col[None, :]
    tl.store(Q_OUT + q_off, q, q_live[:, None])
    tl.store(K_OUT + q_off, k, q_live[:, None])
    v = tl.load(
        V + token[:, None] * VS + head[:, None] * D + col[None, :],
        live[:, None],
        other=0,
    )
    tl.store(V_OUT + rows[:, None] * D + col[None, :], v, live[:, None])
    a = tl.load(A + token * AS + head, live, other=0).to(tl.float32)
    b = tl.load(B + token * BS + head, live, other=0).to(tl.float32)
    bias = tl.load(BIAS + head).to(tl.float32)
    a_log = tl.load(A_LOG + head).to(tl.float32)
    x = a + bias
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_alpha = -tl.exp(a_log) * softplus
    # PyTorch's exp uses expf. Preserve the separate FP32 log-alpha boundary.
    alpha = tl.extra.cuda.libdevice.exp(log_alpha)
    # The existing gate rounds sigmoid to the projection dtype before FP32 storage.
    beta = tl.sigmoid(b).to(B.dtype.element_ty).to(tl.float32)
    tl.store(ALPHA + rows, alpha, live)
    tl.store(BETA + rows, beta, live)


_prepare_launch = launcher(_prepare_prefill_kernel)


class PrefillInputWorkspace:
    """Retain scratch addresses for eager callbacks and captured graph replays."""

    def __init__(self):
        self._buffers = {}
        # Every GDN layer of a forward prepares the same token count; reuse
        # the sliced views instead of re-slicing five buffers per layer.
        self._views_key = None
        self._views = None

    def prepare(self, q, k, v, a, b, a_log, bias):
        """``q``/``k``/``v`` are ``[1, tokens, heads, dim]`` token-major views."""
        _, tokens, hk, dim = q.shape
        hv = v.shape[2]
        capacity = triton.next_power_of_2(max(tokens, 1))
        key = (q.dtype, hk, hv, dim, capacity)
        if key != self._views_key or self._views[0].shape[0] != tokens:
            buffers = self._buffers.get(key)
            if buffers is None:
                assert dim == 128 and v.shape[3] == dim and hk <= hv
                # Keep every allocated capacity alive: an earlier graph may retain it.
                buffers = self._buffers[key] = (
                    torch.empty((capacity, hk, dim), device=q.device, dtype=q.dtype),
                    torch.empty((capacity, hk, dim), device=q.device, dtype=k.dtype),
                    torch.empty((capacity, hv, dim), device=q.device, dtype=v.dtype),
                    torch.empty((capacity, hv), device=q.device, dtype=torch.float32),
                    torch.empty((capacity, hv), device=q.device, dtype=torch.float32),
                )
            self._views_key = key
            self._views = tuple(x[:tokens] for x in buffers)
        outputs = self._views
        q_token, q_head, q_dim = q.stride()[1:]
        k_token, k_head, k_dim = k.stride()[1:]
        v_token, v_head, v_dim = v.stride()[1:]
        a_token, a_head = a.stride()
        b_token, b_head = b.stride()
        assert q_dim == k_dim == v_dim == a_head == b_head == 1
        assert q_head == k_head == v_head == dim
        _prepare_launch[(triton.cdiv(tokens * hv, 16),)](
            q, k, v, a, b, a_log, bias, *outputs, tokens,
            q_token, k_token, v_token, a_token, b_token,
            hk, hv, dim, 16,
            num_warps=8,
        )
        return outputs


def share_prefill_input_workspace(layers):
    """Sequential decoder layers consume each prepared input before reusing it."""
    workspace = PrefillInputWorkspace()
    for layer in layers:
        attention = getattr(layer, "linear_attn", None)
        if attention is not None:
            attention._prefill_input_workspace = workspace


@cache
def supports_flashinfer_prefill(key_dim, value_dim):
    if key_dim != 128 or value_dim != 128 or not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability()
    kernel = {
        (8, 0): "chunk_gated_delta_rule_sm80",
        (9, 0): "chunk_gated_delta_rule_sm90",
    }.get(capability)
    if capability[0] == 10:
        kernel = "chunk_gated_delta_rule_sm100"
    if kernel is None:
        return False
    if torch.version.cuda is None or int(torch.version.cuda.split(".")[0]) < 13:
        return False
    try:
        from flashinfer import gdn_prefill
    except ImportError:
        return False
    return (
        getattr(gdn_prefill, kernel, None) is not None
        and "state_indices" in inspect.signature(gdn_prefill.chunk_gated_delta_rule).parameters
    )


@cache
def supports_flashinfer_checkpoints():
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    parameters = inspect.signature(chunk_gated_delta_rule).parameters
    return {
        "state_checkpoints", "checkpoint_cu_starts",
        "checkpoint_every_n_tokens", "checkpoint_state_indices",
    } <= parameters.keys()


def _checkpoint_plan(checkpoints, boundaries):
    """Plan indexed writes once for all layers of the same prefill partition."""
    if hasattr(boundaries, "_flashinfer_checkpoint_plan"):
        return boundaries._flashinfer_checkpoint_plan

    rows = checkpoints._cpu_view.tolist()
    interval = gcd(*(offset for offset, slot in rows if slot >= 0))
    if not interval:
        boundaries._flashinfer_checkpoint_plan = {}
        return boundaries._flashinfer_checkpoint_plan

    starts, slots = [0], []
    bounds = boundaries._cpu_view.tolist()
    for (offset, slot), start, end in zip(rows, bounds, bounds[1:]):
        slots.extend([-1] * ((end - start) // interval))
        if slot >= 0:
            slots[starts[-1] + offset // interval - 1] = slot
        starts.append(len(slots))

    def upload(values):
        return torch.tensor(values, dtype=torch.int32, pin_memory=True).to(
            checkpoints.device, non_blocking=True
        )

    plan = {
        "cu_seqlens_cpu": boundaries._cpu_view,
        "checkpoint_every_n_tokens": interval,
        "checkpoint_cu_starts": upload(starts),
        "checkpoint_state_indices": upload(slots),
    }
    boundaries._flashinfer_checkpoint_plan = plan
    return plan


def flashinfer_prefill(
    q,
    k,
    v,
    g,
    beta,
    state,
    slots,
    boundaries,
    scale,
    *,
    out=None,
    gate_inputs=None,
    workspace=None,
    checkpoints=None,
    checkpoint_plan=None,
    output_slots=None,
):
    """``checkpoint_plan`` replaces the plan derived from ``checkpoints``:
    device tensors and a fixed interval only, as a graph replays them.
    ``output_slots`` are the final-state rows when they differ from
    ``slots``; ``-1`` stores no final state (padding sequences)."""
    from flashinfer.gdn_prefill import chunk_gated_delta_rule

    # FlashInfer's indexed kernel consumes normalized vectors and decay alpha.
    # The vendored FLA API consumes raw vectors and log(alpha).
    if gate_inputs is not None:
        a, b, a_log, bias = gate_inputs
        q, k, v, alpha, beta = workspace.prepare(q, k, v, a, b, a_log, bias)
    else:
        q = l2norm_fwd(q).squeeze(0).contiguous()
        k = l2norm_fwd(k).squeeze(0).contiguous()
        v = v.squeeze(0).contiguous()
        alpha = g.squeeze(0).exp()
        beta = beta.squeeze(0).contiguous()
    checkpoint_args = {}
    if checkpoint_plan is not None:
        checkpoint_args = dict(checkpoint_plan, state_checkpoints=state)
    elif checkpoints is not None:
        checkpoint_args = _checkpoint_plan(checkpoints, boundaries)
        if checkpoint_args:
            # The indexed API supports the arena's padded outer slot stride.
            # Export straight into the same pool used for the working state.
            checkpoint_args = dict(checkpoint_args, state_checkpoints=state)
    output, _ = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=alpha,
        beta=beta,
        scale=scale,
        initial_state=state,
        output_state=state,
        output_final_state=True,
        state_indices=slots,
        cu_seqlens=boundaries,
        output=out,
        use_cp=False,
        **({} if output_slots is None else {"output_state_indices": output_slots}),
        **checkpoint_args,
    )
    return output
