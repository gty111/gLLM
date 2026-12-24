# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

from typing import Optional

import torch

from gllm.layers.ops.fla.chunk_delta_h import CHUNK_SIZE, chunk_gated_delta_rule_fwd_h
from gllm.layers.ops.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from gllm.layers.ops.fla.chunk_o import chunk_fwd_o
from gllm.layers.ops.fla.cumsum import chunk_local_cumsum
from gllm.layers.ops.fla.index import prepare_chunk_indices
from gllm.layers.ops.fla.l2norm import l2norm_fwd


@torch.compiler.disable
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    scale: float = None,
    initial_state_indices: torch.Tensor = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    checkpoints: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""
    Args:
        q, k (torch.Tensor):
            queries and keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        g (torch.Tensor):
            (forget) gating tensor (in log space!) of shape `[B, T, H]`.
        beta (torch.Tensor):
            betas of shape `[B, T, H]`.
        initial_state (torch.Tensor):
            State pool of shape `[N, H, V, K]`; the rows in use are updated in
            place to the final state.
        scale (Optional[float]):
            Scale factor for the attention scores. Default: `1 / sqrt(K)`.
        initial_state_indices (Optional[torch.Tensor]):
            The state row of each sequence.
        cu_seqlens (Optional[torch.LongTensor]):
            Cumulative sequence lengths of shape `[N+1]`; `B` must then be 1.
        use_qk_l2norm_in_kernel (bool):
            Whether to L2-normalize `q` and `k` first.
        checkpoints (Optional[torch.Tensor]):
            Per sequence, the token position and state row of a snapshot.

    Returns:
        Outputs of shape `[B, T, H, V]`.
    """
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype != torch.float32, "float32 is not supported; use bfloat16"
    assert beta.ndim == 3, "beta must be of shape [B, T, H]"
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size must be 1, not {q.shape[0]}, with `cu_seqlens`."
            )
        if (
            initial_state_indices is not None
            and initial_state_indices.shape[0] != len(cu_seqlens) - 1
        ):
            raise ValueError(
                f"Expected {len(cu_seqlens) - 1} initial states, "
                f"got {initial_state_indices.shape[0]}."
            )

    # The kernels take compact Q/K and gating tensors. V is read through its
    # explicit strides, and ``initial_state`` must stay the arena view: it is
    # updated in place, so a compact copy would lose every state update.
    if use_qk_l2norm_in_kernel:
        q, k = l2norm_fwd(q), l2norm_fwd(k)
    else:
        q, k = q.contiguous(), k.contiguous()
    g, beta = g.contiguous(), beta.contiguous()
    if initial_state_indices is not None:
        initial_state_indices = initial_state_indices.contiguous()
    chunk_indices = None
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.contiguous()
        chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    g = chunk_local_cumsum(g, chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens)
    # fused kkt + solve_tril + recompute_w_u
    w, u, _ = chunk_gated_delta_rule_fwd_intra(
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h, v_new = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        checkpoints=checkpoints,
    )
    return chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
    ).to(q.dtype)
