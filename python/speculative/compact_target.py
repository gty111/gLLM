"""Fused kernels of speculative sampling.

A sampling distribution keeps the most probable tokens under the joint
top-k / top-p rule, whole tie groups included, so two numbers describe it:
the cutoff (the smallest kept probability) and the kept mass. No row is
sorted, filtered or renormalized in memory: a token's probability is
``x / mass if x >= cutoff else 0``, read only where it is needed.
"""

import torch
import triton
import triton.language as tl

_ROW_BLOCK = 4096
# Distinct probabilities one pass over a row counts, and tokens per read.
_BINS = 2048
_HIST_BLOCK = 8192
# Bit pattern of 1.0. A positive probability's pattern, read as an integer,
# lies in [1, _ONE] and orders like its value.
_ONE = {torch.bfloat16: 0x3F80, torch.float16: 0x3C00}


@triton.jit
def _from_bits(bits, BF16: tl.constexpr):
    if BF16:
        return bits.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    else:
        return bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _cutoff_kernel(bits, stride, top_ks, top_ps, cutoff, mass, VOCAB, ONE: tl.constexpr,
                   BF16: tl.constexpr, BINS: tl.constexpr, BLOCK: tl.constexpr):
    """Per row: the cutoff and the kept mass, exactly.

    A 16-bit probability takes so few values that a histogram can hold one
    bin per value. Each pass counts the next ``BINS`` values in descending
    order and stops at the first one where the running count reaches top-k
    or the running mass reaches top-p: the last tie group kept. The first
    pass nearly always finds it."""
    row = tl.program_id(0).to(tl.int64)
    base = bits + row * stride
    k = tl.load(top_ks + row)
    p = tl.load(top_ps + row).to(tl.float32)
    limit_k = (k > 0) & (k < VOCAB)
    limit_p = (p > 0) & (p < 1)
    cut = 0.
    kept = 0.
    if limit_k | limit_p:
        k = tl.where(limit_k, k, VOCAB + 1)
        p = tl.where(limit_p, p, float("inf"))
        bins = tl.arange(0, BINS)
        count = 0
        found = 0
        for step in range(0, tl.cdiv(ONE, BINS)):
            if found == 0:
                top = ONE - step * BINS
                hist = tl.zeros([BINS], tl.int32)
                for start in range(0, VOCAB, BLOCK):
                    offs = start + tl.arange(0, BLOCK)
                    x = tl.load(base + offs, offs < VOCAB, other=0).to(tl.int32)
                    hist += tl.histogram(top - x, BINS, mask=x > 0)
                values = _from_bits(tl.maximum(top - bins, 0), BF16)
                masses = hist.to(tl.float32) * values
                counts = count + tl.cumsum(hist, 0)
                totals = kept + tl.cumsum(masses, 0)
                last = tl.min(tl.where((counts >= k) | (totals >= p), bins, BINS), 0)
                count += tl.sum(hist, 0)
                kept += tl.sum(tl.where(bins <= last, masses, 0.), 0)
                if last < BINS:
                    found = 1
                    cut = tl.sum(tl.where(bins == last, values, 0.), 0)
    else:
        total = tl.zeros([BLOCK], tl.float32)
        for start in range(0, VOCAB, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            total += _from_bits(tl.load(base + offs, offs < VOCAB, other=0), BF16)
        kept = tl.sum(total, 0)
    tl.store(cutoff + row, cut)
    tl.store(mass + row, kept)


@triton.jit
def _accept_kernel(probs, stride, cutoff, mass, greedy, drafts, drafts_stride,
                   q_d, q_stride, u, u_stride, accepted, K, WIDTH,
                   HAS_GREEDY: tl.constexpr, BLOCK_K: tl.constexpr):
    """Per request: accept draft ``j`` with probability ``min(1, p/q)``;
    the accepted count is the leading run of acceptances."""
    seq = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK_K)
    valid = j < K
    row = seq * WIDTH + j
    draft = tl.load(drafts + seq * drafts_stride + j, valid, other=0)
    w = tl.load(probs + row * stride + draft, valid, other=0.).to(tl.float32)
    cut = tl.load(cutoff + row, valid, other=1.)
    m = tl.load(mass + row, valid, other=1.)
    p = tl.where(w >= cut, w / m, 0.)
    if HAS_GREEDY:
        best = tl.load(greedy + row, valid, other=-1)
        p = tl.where(best >= 0, (draft == best).to(tl.float32), p)
    q = tl.load(q_d + seq * q_stride + j, valid, other=1.)
    r = tl.load(u + seq * u_stride + j, valid, other=0.)
    ratio = tl.where(q > 0, tl.minimum(p / tl.maximum(q, 1e-30), 1.), 1.)
    first_reject = tl.min(tl.where(valid & ~(r < ratio), j, K), 0)
    tl.store(accepted + seq, first_reject.to(tl.int64))


@triton.jit
def _selected_row_kernel(probs, stride, cutoff, mass, greedy, accepted, out, WIDTH, VOCAB,
                         HAS_GREEDY: tl.constexpr, BLOCK: tl.constexpr):
    """p over the vocabulary on the row where each request stopped."""
    seq = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = offs < VOCAB
    row = seq * WIDTH + tl.load(accepted + seq)
    cut = tl.load(cutoff + row)
    x = tl.load(probs + row * stride + offs, inside, other=0.).to(tl.float32)
    p = tl.where(x >= cut, x / tl.load(mass + row), 0.)
    if HAS_GREEDY:
        best = tl.load(greedy + row)
        p = tl.where(best >= 0, (offs == best).to(tl.float32), p)
    tl.store(out + seq * VOCAB + offs, p, inside)


def _cutoff_mass_torch(probs, top_ks, top_ps):
    """:func:`cutoff_mass` by sorting each row."""
    values = probs.float().sort(dim=-1, descending=True).values
    top_ks = torch.where(top_ks <= 0, values.shape[1], top_ks)
    ranks = torch.arange(values.shape[1], device=values.device).expand_as(values)
    starts = torch.cat((torch.ones_like(values[:, :1], dtype=torch.bool),
                        values[:, 1:] != values[:, :-1]), dim=1)
    groups = torch.where(starts, ranks, 0).cummax(1).values
    above = values.cumsum(1).gather(1, (groups - 1).clamp_min_(0))
    above.masked_fill_(groups == 0, 0.)
    keep = (groups < top_ks[:, None]) & (values > 0)
    keep &= ((top_ps[:, None] <= 0) | (top_ps[:, None] >= 1)
             | (above < top_ps[:, None]))
    return (torch.where(keep, values, torch.inf).amin(1),
            torch.where(keep, values, 0.).sum(1))


def cutoff_mass(probs, top_ks, top_ps):
    """``(cutoff, mass)`` (``[rows]``, f32) of each row of ``probs`` under its
    joint top-k / top-p limits. A top-k outside ``(0, vocab)`` or a top-p
    outside ``(0, 1)`` does not limit its row."""
    if not probs.is_cuda or probs.dtype not in _ONE:
        return _cutoff_mass_torch(probs, top_ks, top_ps)
    rows, vocab = probs.shape
    cutoff = torch.empty(rows, dtype=torch.float32, device=probs.device)
    mass = torch.empty_like(cutoff)
    _cutoff_kernel[(rows,)](
        probs.view(torch.int16), probs.stride(0), top_ks, top_ps, cutoff, mass, vocab,
        ONE=_ONE[probs.dtype], BF16=probs.dtype == torch.bfloat16, BINS=_BINS, BLOCK=_HIST_BLOCK)
    return cutoff, mass


def accept_and_select(probs, cutoff, mass, greedy, drafts, q_d, u, accepted, p_row):
    """Write each request's accepted draft count into ``accepted`` and the
    target p of the row it stopped on into ``p_row``."""
    n, k = drafts.shape
    width = k + 1
    vocab = probs.shape[1]
    if not probs.is_cuda:
        _accept_and_select_torch(probs, cutoff, mass, greedy, drafts, q_d, u, accepted, p_row)
        return
    has_greedy = greedy is not None
    greedy = greedy if has_greedy else cutoff
    _accept_kernel[(n,)](
        probs, probs.stride(0), cutoff, mass, greedy, drafts, drafts.stride(0),
        q_d, q_d.stride(0), u, u.stride(0), accepted, k, width,
        HAS_GREEDY=has_greedy, BLOCK_K=max(triton.next_power_of_2(k), 1),
    )
    _selected_row_kernel[(n, triton.cdiv(vocab, _ROW_BLOCK))](
        probs, probs.stride(0), cutoff, mass, greedy, accepted, p_row, width, vocab,
        HAS_GREEDY=has_greedy, BLOCK=_ROW_BLOCK,
    )


def _accept_and_select_torch(probs, cutoff, mass, greedy, drafts, q_d, u, accepted, p_row):
    n, k = drafts.shape
    width = k + 1
    rows = probs.view(n, width, -1)
    weights = rows[:, :k].gather(2, drafts.unsqueeze(-1)).squeeze(-1).float()
    p_d = torch.where(weights >= cutoff.view(n, width)[:, :k],
                      weights / mass.view(n, width)[:, :k], 0.)
    if greedy is not None:
        best = greedy.view(n, width)[:, :k]
        p_d = torch.where(best >= 0, drafts == best, p_d)
    ratio = torch.where(q_d > 0, (p_d / q_d.clamp_min(1e-30)).clamp_max(1.0), torch.ones_like(p_d))
    na = torch.cumprod((u < ratio).to(torch.int32), dim=1).sum(dim=1)
    index = torch.arange(n, device=probs.device) * width + na
    selected = probs[index].float()
    selected_p = torch.where(selected >= cutoff[index, None], selected / mass[index, None], 0.)
    if greedy is not None:
        best = greedy[index, None]
        token_ids = torch.arange(probs.shape[1], device=probs.device)
        selected_p = torch.where(best >= 0, token_ids == best, selected_p)
    accepted.copy_(na)
    p_row.copy_(selected_p)
