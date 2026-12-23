"""Fused kernels of the MTP target accept.

A verify row's target p keeps the most probable tokens under the joint
top-k / top-p rule, whole tie groups included, so two numbers describe it:
the cutoff (the smallest kept probability) and the kept mass. No row is
filtered or renormalized in memory: the accept reads p only where it is
needed -- at each draft and on the row where a request stops -- as
``x / mass if x >= cutoff else 0``.

``window_cutoff_mass`` finds the two numbers from a row's largest
probabilities, when every top-k is small. ``filtered_cutoff_mass`` takes any
limits, by reducing FlashInfer's top-k / top-p results.
"""

import torch
import triton
import triton.language as tl

try:
    from flashinfer.sampling import top_k_renorm_probs, top_p_renorm_probs
except (ImportError, OSError):  # FlashInfer is unavailable on ROCm.
    top_k_renorm_probs = top_p_renorm_probs = None

_ROW_BLOCK = 4096


@triton.jit
def _max_combine(a, b):
    return tl.maximum(a, b)


@triton.jit
def _window_kernel(values, top_ks, top_ps, cutoff, mass, WIDTH, BLOCK: tl.constexpr):
    """Per row: cutoff = the smallest kept window value, mass = their sum.

    A token is kept when its whole tie group starts within top-k and the
    mass of the more probable groups is below top-p (or top-p is off)."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    valid = offs < WIDTH
    v = tl.load(values + row * WIDTH + offs, valid, other=0.)
    prev = tl.load(values + row * WIDTH + offs - 1, valid & (offs > 0), other=0.)
    starts = (offs == 0) | (v != prev)
    group = tl.associative_scan(tl.where(starts, offs, 0), 0, _max_combine)
    # Mass of every more probable group: the exclusive prefix sum at the
    # group's first token (prefix sums never decrease, so the running max
    # over group starts carries it to the whole group).
    above = tl.associative_scan(tl.where(starts, tl.cumsum(prev, 0), 0.), 0, _max_combine)
    k = tl.load(top_ks + row)
    p = tl.load(top_ps + row).to(tl.float32)
    keep = valid & (group < k) & (v > 0) & ((p <= 0) | (p >= 1) | (above < p))
    tl.store(cutoff + row, tl.min(tl.where(keep, v, float("inf")), 0))
    tl.store(mass + row, tl.sum(tl.where(keep, v, 0.), 0))


@triton.jit
def _count_kernel(probs, stride, cutoff, mass, WIDTH, VOCAB, BLOCK: tl.constexpr):
    """Add the kept tokens past the window: they all sit at the cutoff."""
    row = tl.program_id(0).to(tl.int64)
    cut = tl.load(cutoff + row)
    count = tl.zeros([BLOCK], tl.int32)
    for start in range(0, VOCAB, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(probs + row * stride + offs, offs < VOCAB, other=0.).to(tl.float32)
        count += ((x >= cut) & (offs < VOCAB)).to(tl.int32)
    extra = tl.maximum(tl.sum(count, 0) - WIDTH, 0)
    tl.store(mass + row, tl.load(mass + row) + cut * extra.to(tl.float32))


@triton.jit
def _raise_cutoff_kernel(probs, stride, kept, limited, cutoff, VOCAB, BLOCK: tl.constexpr):
    """Raise a limited row's cutoff to the smallest probability its filter
    kept. A filter keeps every token at or above a threshold, so the larger
    cutoff of two filters keeps exactly the tokens both of them kept."""
    row = tl.program_id(0).to(tl.int64)
    if tl.load(limited + row) != 0:
        low = tl.full([BLOCK], float("inf"), tl.float32)
        for start in range(0, VOCAB, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            inside = offs < VOCAB
            x = tl.load(probs + row * stride + offs, inside, other=0.).to(tl.float32)
            keep = (x > 0) & (tl.load(kept + row * VOCAB + offs, inside, other=0.) > 0)
            low = tl.where(keep, tl.minimum(low, x), low)
        tl.store(cutoff + row, tl.maximum(tl.load(cutoff + row), tl.min(low, 0)))


@triton.jit
def _mass_kernel(probs, stride, cutoff, mass, VOCAB, BLOCK: tl.constexpr):
    """Per row: the sum of the probabilities at or above the cutoff."""
    row = tl.program_id(0).to(tl.int64)
    cut = tl.load(cutoff + row)
    total = tl.zeros([BLOCK], tl.float32)
    for start in range(0, VOCAB, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(probs + row * stride + offs, offs < VOCAB, other=0.).to(tl.float32)
        total += tl.where(x >= cut, x, 0.)
    tl.store(mass + row, tl.sum(total, 0))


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


def _window_cutoff_mass_torch(probs, values, top_ks, top_ps):
    width = values.shape[1]
    ranks = torch.arange(width, device=values.device).expand_as(values)
    starts = torch.cat((torch.ones_like(values[:, :1], dtype=torch.bool),
                        values[:, 1:] != values[:, :-1]), dim=1)
    groups = torch.where(starts, ranks, 0).cummax(1).values
    cumulative = values.cumsum(1)
    above = cumulative.gather(1, (groups - 1).clamp_min_(0))
    above.masked_fill_(groups == 0, 0.)
    keep = (groups < top_ks[:, None]) & (values > 0)
    keep &= ((top_ps[:, None] <= 0) | (top_ps[:, None] >= 1)
             | (above < top_ps[:, None]))
    cutoff = torch.where(keep, values, torch.inf).amin(1, keepdim=True)
    count = (probs >= cutoff).sum(1, keepdim=True, dtype=torch.int32)
    mass = torch.where(keep, values, 0.).sum(1, keepdim=True)
    mass += cutoff * (count - width).clamp_min_(0)
    return cutoff.view(-1), mass.view(-1)


def window_cutoff_mass(probs, values, top_ks, top_ps):
    """``(cutoff, mass)`` of each row (``[rows]``, f32) of ``probs``,
    given its sorted top ``values``."""
    if not probs.is_cuda:
        return _window_cutoff_mass_torch(probs, values, top_ks, top_ps)
    rows, width = values.shape
    cutoff = torch.empty(rows, dtype=torch.float32, device=probs.device)
    mass = torch.empty_like(cutoff)
    _window_kernel[(rows,)](values, top_ks, top_ps, cutoff, mass, width,
                            BLOCK=triton.next_power_of_2(width))
    _count_kernel[(rows,)](probs, probs.stride(0), cutoff, mass, width, probs.shape[1],
                           BLOCK=_ROW_BLOCK)
    return cutoff, mass


def filtered_cutoff_mass(probs, top_ks, top_ps, limit_k=True, limit_p=True):
    """:func:`window_cutoff_mass` for any top-k / top-p.

    ``limit_k`` / ``limit_p`` say whether any row has that limit; a filter no
    row needs is skipped. Rows without a limit (top-k outside ``(0, vocab)``,
    top-p outside ``(0, 1)``) keep every token even beside limited ones: the
    filter itself would drop tokens whose mass rounds away at a top-p of 1.
    """
    rows, vocab = probs.shape
    if not probs.is_cuda or (top_p_renorm_probs is None and (limit_k or limit_p)):
        values = probs.float().sort(dim=-1, descending=True).values
        return _window_cutoff_mass_torch(
            probs, values, torch.where(top_ks <= 0, vocab, top_ks), top_ps)
    cutoff = torch.zeros(rows, dtype=torch.float32, device=probs.device)
    mass = torch.empty_like(cutoff)
    wide = probs.float() if limit_k or limit_p else None
    if limit_k:
        limited = (top_ks > 0) & (top_ks < vocab)
        kept = top_k_renorm_probs(wide, torch.where(limited, top_ks, vocab).to(torch.int32))
        _raise_cutoff_kernel[(rows,)](probs, probs.stride(0), kept, limited.to(torch.uint8),
                                      cutoff, vocab, BLOCK=_ROW_BLOCK)
        del kept
    if limit_p:
        limited = (top_ps > 0) & (top_ps < 1)
        kept = top_p_renorm_probs(wide, torch.where(limited, top_ps, 1.).float())
        _raise_cutoff_kernel[(rows,)](probs, probs.stride(0), kept, limited.to(torch.uint8),
                                      cutoff, vocab, BLOCK=_ROW_BLOCK)
        del kept
    _mass_kernel[(rows,)](probs, probs.stride(0), cutoff, mass, vocab, BLOCK=_ROW_BLOCK)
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
