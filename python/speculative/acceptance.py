"""Accepting drafts by rejection sampling, which keeps the target's distribution."""

import torch
import torch.distributed as dist

from gllm.distributed.parallel_state import get_rank, get_tp_group, get_tp_rank, get_tp_size
from gllm.layers.sampling_kernels import accept_and_draw, cutoff_mass, draw_seeds, scaled_softmax

# Planning allowance for the target accept, per element of a chunk's
# ``[rows, vocab]`` logits: their probabilities, which the kernels read in
# place. This is not a measured allocator bound: arena profiling must
# exercise the same transforms. One complete request is the minimum block
# even if it exceeds this budget.
_TARGET_P_CHUNK_BYTES = 512 << 20
_TARGET_P_BYTES_PER_ELEMENT = 2


def broadcast_tp(tok: torch.Tensor) -> torch.Tensor:
    """Broadcast an int64 token tensor from TP-rank-0 across the TP group.

    Rejection sampling draws random tokens, so unlike greedy argmax it is NOT
    deterministic across TP ranks (per-rank logits differ by fp all-reduce
    epsilon, and multinomial amplifies that into different token picks). To
    keep every column driver's committed tokens + draft-forward inputs
    identical, TP-rank-0's draws win. No-op for tp_size==1.

    Uses the SAME TP communicator (``get_tp_group``) as the model's
    all-reduces and the sampled tokens' broadcast, NOT the IPC group:
    NCCL's per-communicator FIFO ordering then implicitly serializes this
    broadcast against the surrounding forward all-reduces on every rank,
    which is exactly what prevents the cross-communicator ordering hazard
    that otherwise deadlocks (broadcast on one communicator racing the
    forward all-reduce on another when ranks reach them in different orders).
    """
    if get_tp_size() <= 1:
        return tok
    dist.broadcast(tok, src=get_rank() - get_tp_rank(), group=get_tp_group())
    return tok


def target_stats(
    logits, temps, top_ks, top_ps, *, has_greedy=True,
):
    """Target p of each row as ``(probs, cutoff, mass, greedy_ids)``.

    p follows ordinary sampling's joint top-k / top-p rule on the original
    probabilities, which stay in the softmax dtype until consumed. A
    greedy row's p is one-hot at its ``greedy_ids`` entry (-1 elsewhere).
    """
    # The argmax is that of the logits, as in ordinary sampling: scaling
    # preserves it, and rounded probabilities could tie.
    probs = scaled_softmax(logits, temps)
    greedy_ids = torch.where(top_ks == 1, logits.argmax(-1), -1) if has_greedy else None
    cutoff, mass = cutoff_mass(probs, top_ks, top_ps)
    return probs, cutoff, mass, greedy_ids


def target_accept(
    logits, temps, top_ks, top_ps, drafts, q, u, *,
    generator=None, has_greedy=True,
):
    """Rejection accept against the target distribution p.

    ``logits`` holds ``1 + k`` verify rows per request and ``drafts``
    ``[nd, k]`` tokens drawn from ``q``: accept each with probability
    ``min(1, p/q)`` (``u`` holds the uniforms). Returns the accepted count
    ``[nd]`` and the token drawn after the accepted drafts ``[nd]``, from
    the residual ``(p-q)+`` of the first rejection or from p.
    """
    nd, k = drafts.shape
    width, vocab = k + 1, logits.shape[-1]
    per = max(_TARGET_P_CHUNK_BYTES
              // (_TARGET_P_BYTES_PER_ELEMENT * vocab * width), 1)
    seeds = draw_seeds(nd, logits.device, generator)
    accepted = torch.empty(nd, dtype=torch.int64, device=logits.device)
    tokens = torch.empty_like(accepted)
    for a in range(0, nd, per):
        b = min(a + per, nd)
        rows = slice(a * width, b * width)
        probs, cutoff, mass, greedy_ids = target_stats(
            logits[rows], temps[rows], top_ks[rows], top_ps[rows],
            has_greedy=has_greedy,
        )
        accept_and_draw(
            probs, cutoff, mass, greedy_ids, drafts[a:b],
            q.rows(a, b) if q is not None and k else None, u[a:b], seeds[a:b], accepted[a:b], tokens[a:b],
        )
        del probs, cutoff, mass, greedy_ids
    return accepted, tokens
