"""Fused kernels of sampling, ordinary and speculative.

A sampling distribution keeps the most probable tokens under the joint
top-k / top-p rule, whole tie groups included, so two numbers describe it:
the cutoff (the smallest kept probability) and the kept mass. No row is
sorted, filtered or renormalized in memory: a token's probability is
``x / mass if x >= cutoff else 0``, read only where it is needed. Drafts are
drawn from, and rejection-tested against, that same form.

Temperatures and top-p stay in float32 and the logits are scaled in float32:
only the finished probabilities are rounded to the logits dtype, whose few
distinct values the kernels build on.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

try:
    from flashinfer.batch_invariant.support import BatchInvariantUnsupportedError
    from flashinfer.sampling import softmax as _flashinfer_softmax
except (ImportError, OSError):
    _flashinfer_softmax = None

_ROW_BLOCK = 4096
# Distinct probabilities one pass over a row counts, and tokens per read. A
# bfloat16 has 128 values per octave, so 2048 bins reach down to 2**-16 and
# 4096 to 2**-32, below which even a 400k vocabulary holds less than 1e-4 of
# the mass. Fewer bins make a pass cheaper, which is what counts over the many
# rows of an accept; a draw has few rows and waits for its slowest one, so its
# passes are made to suffice.
_BINS = 2048
_DRAW_BINS = 4096
_HIST_BLOCK = 8192
# A few rows leave most of the GPU idle while one program each reads them
# through, so up to ``_SPLIT_ROWS`` rows are first counted in parts of
# ``_PART_BLOCKS`` blocks. More rows fill the GPU by themselves.
_PART_BLOCKS = 4
_SPLIT_ROWS = 128
# Bit pattern of 1.0. A positive probability's pattern, read as an integer,
# lies in [1, _ONE] and orders like its value.
_ONE = {torch.bfloat16: 0x3F80, torch.float16: 0x3C00}


@triton.jit
def _from_bits(bits, BF16: tl.constexpr):
    if BF16:
        return bits.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    else:
        return bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit(do_not_specialize_on_alignment=["temps"])
def _softmax_kernel(logits, stride, temps, probs, probs_stride, VOCAB, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = logits + row * stride
    scale = 1.0 / tl.load(temps + row).to(tl.float32)
    peaks = tl.full([BLOCK], float("-inf"), tl.float32)
    for start in range(0, VOCAB, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(base + offs, offs < VOCAB, other=float("-inf")).to(tl.float32)
        peaks = tl.maximum(peaks, x)
    peak = tl.max(peaks, 0)
    sums = tl.zeros([BLOCK], tl.float32)
    for start in range(0, VOCAB, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(base + offs, offs < VOCAB, other=float("-inf")).to(tl.float32)
        sums += tl.exp((x - peak) * scale)
    norm = 1.0 / tl.sum(sums, 0)
    for start in range(0, VOCAB, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(base + offs, offs < VOCAB, other=float("-inf")).to(tl.float32)
        p = tl.exp((x - peak) * scale) * norm
        tl.store(probs + row * probs_stride + offs, p.to(probs.dtype.element_ty), offs < VOCAB)


def scaled_softmax(logits, temps, out=None):
    """``softmax(logits / temps)`` of each row (``temps`` is ``[rows]``),
    computed in float32 and rounded once, to the logits dtype. ``logits`` are
    left as they are."""
    if not logits.is_cuda:
        probs = (logits.float() / temps[:, None]).softmax(-1).to(logits.dtype)
        return probs if out is None else out.copy_(probs)
    if out is None:
        out = torch.empty_like(logits)
    # The library's kernel wants a recent GPU and aligned, contiguous rows.
    if (_flashinfer_softmax is not None and logits.is_contiguous() and out.is_contiguous()
            and logits.data_ptr() % 16 == 0 and out.data_ptr() % 16 == 0):
        try:
            return _flashinfer_softmax(logits, temps, batch_invariant=True, out=out)
        except BatchInvariantUnsupportedError:
            pass
    _softmax_kernel[(logits.shape[0],)](
        logits, logits.stride(0), temps, out, out.stride(0), logits.shape[1], BLOCK=_ROW_BLOCK)
    return out


@triton.jit
def _count_kernel(bits, stride, hists, sums, VOCAB, ONE: tl.constexpr, BF16: tl.constexpr,
                  BINS: tl.constexpr, BLOCK: tl.constexpr, PART_BLOCKS: tl.constexpr):
    """The first pass of :func:`_cutoff_kernel` over one part of a row: how
    often each of the ``BINS`` largest values occurs, and the part's sum."""
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    base = bits + row * stride
    hist = tl.zeros([BINS], tl.int32)
    total = tl.zeros([BLOCK], tl.float32)
    for block in range(0, PART_BLOCKS):
        offs = (part * PART_BLOCKS + block) * BLOCK + tl.arange(0, BLOCK)
        word = tl.load(base + offs, offs < VOCAB, other=0)
        total += _from_bits(word, BF16)
        x = word.to(tl.int32)
        here = (x > 0) & (x <= ONE) & (x > ONE - BINS)
        if BINS == 4096:
            hist += tl.histogram((ONE - x) & (BINS - 1), BINS, mask=here)
        else:
            hist += tl.histogram(tl.where(here, ONE - x, 0), BINS, mask=here)
    at = row * tl.num_programs(1) + part
    tl.store(hists + at * BINS + tl.arange(0, BINS), hist)
    tl.store(sums + at, tl.sum(total, 0))


@triton.jit(do_not_specialize_on_alignment=["top_ks", "top_ps"])
def _cutoff_kernel(bits, stride, hists, sums, PARTS, top_ks, top_ps, cutoff, mass, VOCAB,
                   ONE: tl.constexpr, BF16: tl.constexpr, BINS: tl.constexpr,
                   BLOCK: tl.constexpr):
    """Per row: the cutoff and the kept mass, exactly.

    A 16-bit probability takes so few values that a histogram can hold one
    bin per value. Each pass counts the next ``BINS`` values in descending
    order and stops at the first one where the running count reaches top-k
    or the running mass reaches top-p: the last tie group kept. The first
    pass nearly always finds it; ``hists`` and ``sums`` (or None) hold it,
    as :func:`_count_kernel` made it."""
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
                counted = 0
                if hists is not None:
                    if step == 0:
                        counted = 1
                        for part in range(0, PARTS):
                            hist += tl.load(hists + (row * PARTS + part) * BINS + bins)
                if counted == 0:
                    for start in range(0, VOCAB, BLOCK):
                        offs = start + tl.arange(0, BLOCK)
                        x = tl.load(base + offs, offs < VOCAB, other=0).to(tl.int32)
                        here = (x > 0) & (x <= top) & (x > top - BINS)
                        hist += tl.histogram(tl.where(here, top - x, 0), BINS, mask=here)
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
        if sums is not None:
            for part in range(0, PARTS):
                kept += tl.load(sums + row * PARTS + part)
        else:
            total = tl.zeros([BLOCK], tl.float32)
            for start in range(0, VOCAB, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                total += _from_bits(tl.load(base + offs, offs < VOCAB, other=0), BF16)
            kept = tl.sum(total, 0)
    tl.store(cutoff + row, cut)
    tl.store(mass + row, kept)


@triton.jit
def _uniform_bits(counter, key0, key1):
    """Philox-2x32-10: 32 random bits per ``counter`` under a 64-bit key."""
    x = counter.to(tl.uint32)
    y = key1.to(tl.uint32)
    key = key0.to(tl.uint32)
    y = tl.zeros_like(x) + y
    for _ in tl.static_range(10):
        high = tl.math.umulhi(x, tl.full(x.shape, 0xD256D193, tl.uint32))
        low = x * tl.full(x.shape, 0xD256D193, tl.uint32)
        x = high ^ key ^ y
        y = low
        key = key + tl.full([], 0x9E3779B9, tl.uint32)
    return x


@triton.jit
def _uniform(bits):
    """Uniforms in (0, 1). Exact near 0; the upper clamp keeps them below 1."""
    return tl.minimum((bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10, 0.99999994)


@triton.jit
def _pick(block, index, at):
    """``block[at]`` of a block indexed by ``index``."""
    return tl.sum(tl.where(index == at, block, 0), 0)


@triton.jit
def _nth_equal(base, value, nth, start, VOCAB, BLOCK: tl.constexpr):
    """The ``nth`` (from 1) token from ``start`` on whose bits equal ``value``."""
    token = 0
    while (nth > 0) & (start < VOCAB):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(base + offs, offs < VOCAB, other=0).to(tl.int32)
        equal = (x == value).to(tl.int32)
        found = tl.sum(equal, 0)
        if found >= nth:
            hit = (tl.cumsum(equal, 0) == nth) & (equal == 1)
            token = tl.min(tl.where(hit, offs, VOCAB), 0)
        nth -= found
        start += BLOCK
    return token


@triton.jit(do_not_specialize=["seed0", "seed1"],
            do_not_specialize_on_alignment=["top_ks", "top_ps"])
def _cutoff_draw_kernel(bits, stride, hists, sums, PARTS, top_ks, top_ps, seeds, seed0, seed1, cutoff, mass,
                        tokens, VOCAB,
                        ONE: tl.constexpr, BF16: tl.constexpr, BINS: tl.constexpr,
                        BLOCK: tl.constexpr, PART_BLOCKS: tl.constexpr, STATS: tl.constexpr):
    """:func:`_cutoff_kernel` and a token drawn from what each row keeps.

    The draw inverts the running mass of the same histogram, which gives a
    value, and then takes any of the tokens that share it: two random numbers
    a row. The first pass nearly always settles both, but for a large top-k
    whose last tokens hold next to nothing. Without ``STATS`` only the token
    is wanted, and a pass ends the search once the mass still below it could
    not change the drawn value. ``hists`` and ``sums`` (or None) hold the
    first pass, as :func:`_count_kernel` made it.

    A row's random numbers come from its entry of ``seeds``, or without them
    from its counters under the key ``seed0``, ``seed1``."""
    row = tl.program_id(0).to(tl.int64)
    base = bits + row * stride
    k = tl.load(top_ks + row)
    p = tl.load(top_ps + row).to(tl.float32)
    limit_k = (k > 0) & (k < VOCAB)
    limit_p = (p > 0) & (p < 1)
    k = tl.where(limit_k, k, VOCAB + 1)
    p = tl.where(limit_p, p, float("inf"))
    words = tl.arange(0, 2)
    if seeds is not None:
        seed = tl.load(seeds + row)
        random = _uniform_bits(words, seed.to(tl.int32), (seed >> 32).to(tl.int32))
    else:
        random = _uniform_bits(2 * tl.program_id(0) + words, seed0, seed1)
    uniforms = _uniform(random)
    u = _pick(uniforms, words, 0)

    bins = tl.arange(0, BINS)
    top = tl.full([], ONE, tl.int32)
    state = 0  # 0: find the cutoff, 1: draw a value, 2: drawn
    cut = 0.
    kept = 0.
    count = 0
    above = 0.
    value = 0
    ties = 0
    while state < 2:
        hist = tl.zeros([BINS], tl.int32)
        whole = 0.
        counted = 0
        if hists is not None:
            if top == ONE:
                counted = 1
                for part in range(0, PARTS):
                    hist += tl.load(hists + (row * PARTS + part) * BINS + bins)
                    whole += tl.load(sums + row * PARTS + part)
        if counted == 0:
            row_sum = tl.zeros([BLOCK], tl.float32)
            for start in range(0, VOCAB, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                word = tl.load(base + offs, offs < VOCAB, other=0)
                row_sum += _from_bits(word, BF16)
                x = word.to(tl.int32)
                here = (x > 0) & (x <= top) & (x > top - BINS)
                hist += tl.histogram(tl.where(here, top - x, 0), BINS, mask=here)
            whole = tl.sum(row_sum, 0)
        values = _from_bits(tl.maximum(top - bins, 0), BF16)
        totals = above + tl.cumsum(hist.to(tl.float32) * values, 0)
        end = _pick(totals, bins, BINS - 1)
        restart = 0
        if state == 0:
            if limit_k | limit_p:
                counts = count + tl.cumsum(hist, 0)
                last = tl.min(tl.where((counts >= k) | (totals >= p), bins, BINS), 0)
                count += tl.sum(hist, 0)
                if last < BINS:
                    cut = _pick(values, bins, last)
                    kept = _pick(totals, bins, last)
                    state = 1
                elif top <= BINS:
                    kept = end
                    state = 1
            else:
                kept = whole
                state = 1
            if not STATS:
                if (state == 0) & (u * end >= above):
                    # The kept mass lies between what is counted and the whole
                    # row's, widened by the rounding of the two sums.
                    most = tl.maximum(whole, end) * 1.00001
                    low = tl.min(tl.where((totals >= u * end) & (hist > 0), bins, BINS), 0)
                    high = tl.min(tl.where((totals >= u * most) & (hist > 0), bins, BINS), 0)
                    if (low == high) & (high < BINS):
                        kept = end
                        state = 1
            if (state == 1) & (u * kept < above):
                restart = 1  # The drawn value lies in an earlier pass.
        if restart == 1:
            top = tl.full([], ONE, tl.int32)
            above = 0.
        else:
            # The rarest value so far stands in where rounding puts the target
            # past the end.
            rarest = tl.max(tl.where(hist > 0, bins, -1), 0)
            if rarest >= 0:
                value = top - rarest
                ties = _pick(hist, bins, rarest)
            if state == 1:
                hit = tl.min(tl.where((totals >= u * kept) & (hist > 0), bins, BINS), 0)
                if hit < BINS:
                    value = top - hit
                    ties = _pick(hist, bins, hit)
                    state = 2
                elif top <= BINS:
                    state = 2
            top -= BINS
            above = end
    nth = tl.minimum((_pick(uniforms, words, 1) * ties.to(tl.float32)).to(tl.int32) + 1, ties)
    if STATS:
        tl.store(cutoff + row, cut)
        tl.store(mass + row, kept)
    start = 0
    if hists is not None:
        # The counts name the part that holds the token.
        at = ONE - value
        if at < BINS:
            found = 0
            for part in range(0, PARTS):
                here = tl.load(hists + (row * PARTS + part) * BINS + at)
                if found == 0:
                    if nth > here:
                        nth -= here
                        start += PART_BLOCKS * BLOCK
                    else:
                        found = 1
    tl.store(tokens + row, _nth_equal(base, value, nth, start, VOCAB, BLOCK).to(tl.int64))


@triton.jit
def _offer(best, weights, offs, seed, rank):
    """Enter one block's best candidate of a weighted draw into ``best``.

    The draw is the argmax of ``weight / Exp(1)`` (the Gumbel-max trick), so
    weights need no normalization and blocks of a row run in parallel. An
    offer packs ``rank``, the score's bits and the token into one integer
    ordered like that triple; no positive weight, no offer."""
    if tl.max(weights, 0) > 0:
        bits = _uniform_bits(offs, seed.to(tl.int32), (seed >> 32).to(tl.int32))
        # The winning draws have uniforms near 0, where they are exact.
        score = tl.where(weights > 0, weights / -libdevice.log1p(-_uniform(bits)), 0.)
        top = tl.max(score, 0)
        token = tl.max(tl.where(score == top, offs, 0), 0)
        packed = (rank << 62) | (top.to(tl.int32, bitcast=True).to(tl.int64) << 31)
        tl.atomic_max(best, packed | token.to(tl.int64))


@triton.jit
def _draw_kernel(probs, stride, cutoff, seeds, best, VOCAB, BLOCK: tl.constexpr):
    """Offer the kept tokens of one block of one row."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(probs + row * stride + offs, offs < VOCAB, other=0.).to(tl.float32)
    weights = tl.where(x >= tl.load(cutoff + row), x, 0.)
    _offer(best + row, weights, offs, tl.load(seeds + row), tl.full([], 0, tl.int64))


@triton.jit
def _kept(row, offs, valid, cut, mass):
    """The probabilities of some tokens of a row under its cutoff."""
    x = tl.load(row + offs, valid, other=0.).to(tl.float32)
    return tl.where((x > 0) & (x >= cut), x / mass, 0.)


@triton.jit
def _accept_kernel(probs, stride, cutoff, mass, greedy, drafts, drafts_stride,
                   q, q_pos_stride, q_row_stride, q_cutoff, q_mass, q_stride, u, u_stride,
                   q_index, accepted, best, K, HAS_GREEDY: tl.constexpr, INDEXED: tl.constexpr,
                   BLOCK_K: tl.constexpr):
    """Per request: accept draft ``j`` with probability ``min(1, p/q)``;
    the accepted count is the leading run of acceptances. Opens ``best`` for
    the offers of the token after them. With ``INDEXED``, ``q_index`` names
    the row of q of each request, or -1 where q was certain of each draft."""
    seq = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK_K)
    valid = j < K
    first = seq * (K + 1)
    row = first + j
    draft = tl.load(drafts + seq * drafts_stride + j, valid, other=0)
    p_d = _kept(probs, row * stride + draft, valid, tl.load(cutoff + row, valid, other=1.),
                tl.load(mass + row, valid, other=1.))
    source = tl.load(q_index + seq) if INDEXED else seq
    q_row = tl.maximum(source, 0)
    at = q_row * q_stride + j
    q_d = _kept(q, j.to(tl.int64) * q_pos_stride + q_row * q_row_stride + draft, valid,
                tl.load(q_cutoff + at, valid, other=1.), tl.load(q_mass + at, valid, other=1.))
    ratio = tl.where(q_d > 0, tl.minimum(p_d / tl.maximum(q_d, 1e-30), 1.), 1.)
    if INDEXED:
        ratio = tl.where(source >= 0, ratio, p_d)
    if HAS_GREEDY:
        # Whatever q was, a greedy row accepts its one token and no other.
        token = tl.load(greedy + row, valid, other=-1)
        ratio = tl.where(token >= 0, (draft == token).to(tl.float32), ratio)
    accept = tl.load(u + seq * u_stride + j, valid, other=0.) < ratio
    pos = tl.min(tl.where(valid & ~accept, j, K), 0)
    tl.store(accepted + seq, pos.to(tl.int64))
    opening = tl.full([], 0, tl.int64)
    if HAS_GREEDY:
        # p is one-hot: a rejected draft was another token, so the residual,
        # like p itself, holds only the greedy one. No offer outranks it.
        token = tl.load(greedy + first + pos).to(tl.int64)
        opening = tl.where(token >= 0, 0x7FFFFFFF80000000 | token, opening)
    tl.store(best + seq, opening)


@triton.jit
def _bonus_kernel(probs, stride, cutoff, mass, accepted, drafts, drafts_stride,
                  q, q_pos_stride, q_row_stride, q_cutoff, q_mass, q_stride, q_index, seeds,
                  best, K, VOCAB, INDEXED: tl.constexpr, BLOCK: tl.constexpr):
    """Offer the token after a request's accepted drafts: from the residual
    ``max(p - q, 0)`` where a draft was rejected, from p when all were
    accepted. Residual offers outrank the others, so a residual that vanished
    to rounding everywhere falls back to p."""
    seq = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(accepted + seq)
    row = seq * (K + 1) + pos
    weights = _kept(probs, row * stride + offs, offs < VOCAB, tl.load(cutoff + row),
                    tl.load(mass + row))
    rank = tl.full([], 0, tl.int64)
    if pos < K:
        source = tl.load(q_index + seq) if INDEXED else seq
        q_row = tl.maximum(source, 0)
        at = q_row * q_stride + pos
        residual = weights - _kept(q, pos * q_pos_stride + q_row * q_row_stride + offs,
                                   offs < VOCAB, tl.load(q_cutoff + at), tl.load(q_mass + at))
        if INDEXED:
            draft = tl.load(drafts + seq * drafts_stride + pos)
            residual = tl.where(source >= 0, residual, tl.where(offs == draft, 0., weights))
        if tl.max(residual, 0) > 0:
            weights = residual
            rank = tl.full([], 1, tl.int64)
    _offer(best + seq, weights, offs, tl.load(seeds + seq), rank)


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


def _count(probs, bins):
    """The first pass over each of a few rows: ``(hists, sums, parts)``."""
    rows, vocab = probs.shape
    if rows > _SPLIT_ROWS:
        return None, None, 0
    parts = triton.cdiv(vocab, _PART_BLOCKS * _HIST_BLOCK)
    hists = torch.empty((rows, parts, bins), dtype=torch.int32, device=probs.device)
    sums = torch.empty((rows, parts), dtype=torch.float32, device=probs.device)
    _count_kernel[(rows, parts)](
        probs.view(torch.int16), probs.stride(0), hists, sums, vocab, ONE=_ONE[probs.dtype],
        BF16=probs.dtype == torch.bfloat16, BINS=bins, BLOCK=_HIST_BLOCK,
        PART_BLOCKS=_PART_BLOCKS)
    return hists, sums, parts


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
        probs.view(torch.int16), probs.stride(0), *_count(probs, _BINS), top_ks, top_ps, cutoff,
        mass, vocab, ONE=_ONE[probs.dtype], BF16=probs.dtype == torch.bfloat16, BINS=_BINS,
        BLOCK=_HIST_BLOCK)
    return cutoff, mass


def cutoff_mass_draw(probs, top_ks, top_ps, seeds):
    """:func:`cutoff_mass` and one token per row drawn from what it keeps."""
    if not probs.is_cuda or probs.dtype not in _ONE:
        cutoff, mass = _cutoff_mass_torch(probs, top_ks, top_ps)
        return cutoff, mass, draw(probs, cutoff, seeds)
    cutoff = torch.empty(probs.shape[0], dtype=torch.float32, device=probs.device)
    mass = torch.empty_like(cutoff)
    return cutoff, mass, _cutoff_draw(
        probs, top_ks, top_ps, seeds, (0, 0), cutoff, mass, first=_count(probs, _DRAW_BINS))


def _cutoff_draw(probs, top_ks, top_ps, seeds, key, cutoff=None, mass=None,
                 first=(None, None, 0)):
    rows, vocab = probs.shape
    tokens = torch.empty(rows, dtype=torch.int64, device=probs.device)
    _cutoff_draw_kernel[(rows,)](
        probs.view(torch.int16), probs.stride(0), *first, top_ks, top_ps, seeds, *key, cutoff,
        mass, tokens, vocab, ONE=_ONE[probs.dtype], BF16=probs.dtype == torch.bfloat16,
        BINS=_DRAW_BINS, BLOCK=_HIST_BLOCK, PART_BLOCKS=_PART_BLOCKS, STATS=cutoff is not None)
    return tokens


def sample(probs, top_ks, top_ps):
    """One token ``[rows]`` per row of ``probs`` under its joint top-k / top-p
    limits. The key comes from the host's default generator, so a CUDA graph
    must not capture this: every replay would draw alike."""
    if not probs.is_cuda or probs.dtype not in _ONE:
        return cutoff_mass_draw(
            probs, top_ks, top_ps, draw_seeds(probs.shape[0], probs.device))[2]
    key = torch.randint(0, 2 ** 31 - 1, (2,)).tolist()
    return _cutoff_draw(probs, top_ks, top_ps, None, key)


def _unit_stride(x: torch.Tensor) -> torch.Tensor:
    return x if x.stride(-1) == 1 else x.contiguous()


def draw_seeds(rows, device, generator=None):
    """One seed per row. Without a ``generator`` they come from the device's
    default one, the only one a CUDA graph can capture: each replay draws
    afresh."""
    return torch.empty(rows, dtype=torch.int64, device=device).random_(generator=generator)


def draw(probs, cutoff, seeds):
    """One token ``[rows]`` per row, drawn from its kept probabilities."""
    rows, vocab = probs.shape
    if not probs.is_cuda:
        return torch.multinomial(
            torch.where(probs >= cutoff[:, None], probs, 0.).float(), 1).squeeze(1)
    best = torch.zeros_like(seeds)
    _draw_kernel[(rows, triton.cdiv(vocab, _ROW_BLOCK))](
        probs, probs.stride(0), cutoff, seeds, best, vocab, BLOCK=_ROW_BLOCK)
    return best & 0x7FFFFFFF


@dataclass
class ProposalDist:
    """The distributions q a draft chain drew from: ``probs`` ``[k, n,
    vocab]`` before filtering, ``cutoff`` and ``mass`` ``[n, k]``. ``index``
    (or None: in order) names the row of each request an accept looks at, -1
    for one whose drafts were certain: its argmax, not draws."""

    probs: torch.Tensor
    cutoff: torch.Tensor
    mass: torch.Tensor
    index: Optional[torch.Tensor] = None

    @classmethod
    def zeros(cls, n, k, vocab, dtype, device):
        return cls(torch.zeros((k, n, vocab), dtype=dtype, device=device),
                   torch.zeros((n, k), dtype=torch.float32, device=device),
                   torch.zeros((n, k), dtype=torch.float32, device=device))

    def rows(self, start, stop, k=None):
        """The first ``k`` positions of some requests, as views."""
        if self.index is not None:
            return ProposalDist(self.probs[:k], self.cutoff[:, :k], self.mass[:, :k],
                                self.index[start:stop])
        return ProposalDist(self.probs[:k, start:stop], self.cutoff[start:stop, :k],
                            self.mass[start:stop, :k])

    def draw(self, j, logits, temps, top_ks, top_ps, generator=None):
        """Draw draft ``j`` of the leading rows from their ``logits`` under
        their sampling settings (``temps`` is ``[rows]``), recording the
        distribution. No scalar reads, so CUDA graphs capture it."""
        n = logits.shape[0]
        probs = scaled_softmax(logits, temps, out=self.probs[j, :n])
        cutoff, mass, tokens = cutoff_mass_draw(
            probs, top_ks, top_ps, draw_seeds(n, logits.device, generator))
        self.cutoff[:n, j].copy_(cutoff)
        self.mass[:n, j].copy_(mass)
        return tokens

    def at(self, drafts):
        """q of each draft token ``[n, k]``."""
        return self.dense(drafts).gather(2, drafts.unsqueeze(-1)).squeeze(-1)

    def dense(self, drafts):
        """q ``[n, k, vocab]`` of the requests that drew ``drafts``."""
        index = self.index
        rows = slice(None) if index is None else index.clamp_min(0)
        cutoff, mass = self.cutoff[rows, :, None], self.mass[rows, :, None]
        probs = self.probs[:, rows].transpose(0, 1).float()
        q = torch.where(probs >= cutoff, probs / mass, 0.)
        if index is None:
            return q
        certain = torch.zeros_like(q).scatter_(2, drafts.unsqueeze(-1), 1.)
        return torch.where(index[:, None, None] >= 0, q, certain)


def accept_and_draw(probs, cutoff, mass, greedy, drafts, q, u, seeds, accepted, tokens):
    """Rejection accept of ``n`` requests' ``k`` drafts, drawn from ``q``.

    ``probs`` / ``cutoff`` / ``mass`` describe the target p of ``k + 1`` rows
    per request, and ``greedy`` (or None) the one token of greedy rows (-1
    elsewhere). Writes the count of leading drafts accepted, each with
    probability ``min(1, p/q)``, into ``accepted``, and the token drawn after
    them into ``tokens``. ``q`` is None when there are no drafts."""
    n, k = drafts.shape
    if k == 0:
        accepted.zero_()
        tokens.copy_(draw(probs, cutoff, seeds))
    elif probs.is_cuda:
        _accept_on_cuda(probs, cutoff, mass, greedy, drafts, q, u, seeds, accepted, tokens)
        return
    else:
        _accept_and_draw_torch(probs, cutoff, mass, greedy, drafts, q, u, accepted, tokens)
    if greedy is not None:
        best = greedy[torch.arange(n, device=probs.device) * (k + 1) + accepted]
        tokens.copy_(torch.where(best >= 0, best, tokens))


def _accept_on_cuda(probs, cutoff, mass, greedy, drafts, q, u, seeds, accepted, tokens):
    n, k = drafts.shape
    vocab = probs.shape[1]
    drafts, u = _unit_stride(drafts), _unit_stride(u)
    q_cutoff, q_mass = q.cutoff, q.mass
    if q_cutoff.stride() != q_mass.stride() or q_cutoff.stride(-1) != 1:
        q_cutoff, q_mass = q_cutoff.contiguous(), q_mass.contiguous()
    proposal = (q.probs, q.probs.stride(0), q.probs.stride(1), q_cutoff, q_mass,
                q_cutoff.stride(0))
    indexed = q.index is not None
    # ``tokens`` collects the offers, then sheds their rank and score.
    _accept_kernel[(n,)](
        probs, probs.stride(0), cutoff, mass, greedy, drafts, drafts.stride(0), *proposal,
        u, u.stride(0), q.index, accepted, tokens, k, HAS_GREEDY=greedy is not None, INDEXED=indexed,
        BLOCK_K=triton.next_power_of_2(k))
    _bonus_kernel[(n, triton.cdiv(vocab, _ROW_BLOCK))](
        probs, probs.stride(0), cutoff, mass, accepted, drafts, drafts.stride(0), *proposal,
        q.index, seeds, tokens, k, vocab, INDEXED=indexed, BLOCK=_ROW_BLOCK)
    tokens.bitwise_and_(0x7FFFFFFF)


def _accept_and_draw_torch(probs, cutoff, mass, greedy, drafts, q, u, accepted, tokens):
    n, k = drafts.shape
    p = torch.where(probs >= cutoff[:, None], probs / mass[:, None], 0.).float().view(n, k + 1, -1)
    p_d = p[:, :k].gather(2, drafts.unsqueeze(-1)).squeeze(-1)
    q_d = q.at(drafts)
    ratio = torch.where(q_d > 0, (p_d / q_d.clamp_min(1e-30)).clamp_max(1.0), 1.)
    if greedy is not None:
        best = greedy.view(n, k + 1)[:, :k]
        ratio = torch.where(best >= 0, (drafts == best).float(), ratio)
    accepted.copy_(torch.cumprod((u < ratio).to(torch.int32), dim=1).sum(dim=1))
    index = torch.arange(n, device=probs.device)
    p = p[index, accepted]
    pos = accepted.clamp(max=k - 1)
    residual = (p - q.dense(drafts)[index, pos]).clamp_min(0)
    residual = torch.where((residual.sum(1) > 0)[:, None] & (accepted < k)[:, None], residual, p)
    tokens.copy_(torch.multinomial(residual, 1).squeeze(1))
