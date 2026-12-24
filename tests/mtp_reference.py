"""Dense reference of the MTP accept: filter whole rows by sorting, then read
the drafts and the stopping row. Slow and obvious on purpose."""
import numpy as np
import torch

from gllm.layers.sampler import _joint_top_k_top_p_probs
from gllm.speculative.mtp import MtpMixin


def _dense(probs, cutoff, mass):
    probs = probs.float()
    return torch.where(probs >= cutoff[..., None], probs / mass[..., None], 0.)


def proposal_probs(q):
    """The distributions a ``ProposalDist`` describes, ``[n, k, vocab]``."""
    return _dense(q.probs.transpose(0, 1), q.cutoff, q.mass)


def target_probs(logits, temps, top_ks, top_ps, **routing):
    """The runner's own target p of each row."""
    probs, cutoff, mass, greedy = MtpMixin._mtp_target_stats(
        logits, temps, top_ks, top_ps, **routing)
    p = _dense(probs, cutoff, mass)
    if greedy is None:
        return p
    ids = torch.arange(p.shape[1], device=p.device)
    return torch.where(greedy[:, None] >= 0, (ids == greedy[:, None]).float(), p)


def reference_target_probs(logits, temps, top_ks, top_ps, *, need_temperature=True):
    scaled = logits.clone().div_(temps) if need_temperature else logits
    result = _joint_top_k_top_p_probs(torch.softmax(scaled, dim=-1).float(), top_ks, top_ps)
    one_hot = torch.zeros_like(result).scatter_(1, scaled.argmax(1, keepdim=True), 1.)
    return torch.where((top_ks == 1).unsqueeze(1), one_hot, result)


def reference_accept(logits, temps, top_ks, top_ps, drafts, q, u, *, need_temperature=True):
    """``(accepted[n], weights[n, vocab])``: what the token after the accepted
    drafts must be drawn from."""
    n, k = drafts.shape
    p = reference_target_probs(
        logits, temps, top_ks, top_ps, need_temperature=need_temperature).view(n, k + 1, -1)
    rows = torch.arange(n, device=p.device)
    if k == 0:
        return torch.zeros_like(rows), p[:, 0]
    dense_q = proposal_probs(q)
    p_d = p[:, :k].gather(2, drafts.unsqueeze(-1)).squeeze(-1)
    q_d = dense_q.gather(2, drafts.unsqueeze(-1)).squeeze(-1)
    ratio = torch.where(q_d > 0, (p_d / q_d.clamp_min(1e-30)).clamp_max(1.), 1.)
    accepted = torch.cumprod((u < ratio).to(torch.int32), dim=1).sum(dim=1)
    p = p[rows, accepted]
    residual = (p - dense_q[rows, accepted.clamp(max=k - 1)]).clamp_min(0)
    rejected = (accepted < k) & (residual.sum(1) > 0)
    return accepted, torch.where(rejected[:, None], residual, p)


def philox_words(seeds, vocab):
    """Philox-2x32-10 words of counters ``0..vocab`` under each 64-bit seed."""
    seeds = seeds.cpu().numpy().astype(np.uint64)
    mask, half = np.uint64(0xFFFFFFFF), np.uint64(32)
    x = np.broadcast_to(np.arange(vocab, dtype=np.uint64), (len(seeds), vocab)).copy()
    y = np.broadcast_to((seeds >> half)[:, None], x.shape).copy()
    key = (seeds & mask)[:, None]
    for _ in range(10):
        product = x * np.uint64(0xD256D193)
        x, y = (product >> half) ^ key ^ y, product & mask
        key = (key + np.uint64(0x9E3779B9)) & mask
    return x


def assert_drawn(tokens, weights, seeds):
    """``tokens`` are the seeded draws from ``weights``: each maximizes
    ``weight / Exp(1)`` (up to the rounding of two equal scores)."""
    u = (philox_words(seeds, weights.shape[1]) + .5) * 2. ** -32
    scores = weights.double().cpu().numpy() / -np.log1p(-u)
    drawn = np.take_along_axis(scores, tokens.cpu().numpy()[:, None], 1)[:, 0]
    assert (drawn > 0).all()
    np.testing.assert_allclose(drawn, scores.max(1), rtol=1e-4)
