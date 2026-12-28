"""Causal repetition penalties for speculative draft and target distributions."""

from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl

from gllm.layers.repetition_penalty import RepetitionPenaltyPool
from gllm.utils import async_tensor_h2d


@triton.jit
def _apply_kernel(
    logits, history, penalties, candidates, allowed,
    VOCAB: tl.constexpr, WIDTH: tl.constexpr,
    LOGIT_STRIDE: tl.constexpr, HISTORY_STRIDE: tl.constexpr,
    CANDIDATE_STRIDE: tl.constexpr, UPDATE_HISTORY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    seq = row // WIDTH
    position = row % WIDTH
    token = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = token < VOCAB
    scale = tl.load(history + seq * HISTORY_STRIDE + token, valid, other=1)
    penalty = tl.load(penalties + seq)
    seen = tl.full((BLOCK,), False, tl.int1)
    for j in tl.static_range(WIDTH):
        candidate = tl.load(candidates + seq * CANDIDATE_STRIDE + j)
        seen |= (j <= position) & (candidate == token)
    scale = tl.where(seen, penalty, scale)
    value = tl.load(logits + row * LOGIT_STRIDE + token, valid, other=0)
    result = tl.where(value < 0, value * scale, value / scale)
    if allowed is not None:
        at = tl.program_id(1) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
        words = (VOCAB + 31) // 32
        word = tl.load(allowed + row * words + at, at < words, other=0)
        bits = (word[:, None] >> tl.arange(0, 32)[None, :]) & 1
        result = tl.where(bits.reshape(BLOCK) == 0, float("-inf"), result)
    tl.store(logits + row * LOGIT_STRIDE + token, result, valid)
    if UPDATE_HISTORY:
        tl.store(history + seq * HISTORY_STRIDE + token, scale, valid)


def apply_speculative_penalties(logits, history, penalties, candidates, *, allowed=None,
                                update_history=False):
    """Row j sees history plus candidates[:j+1], never the speculative tail.

    A one-position draft call may update its private scratch history. Target
    verification never mutates committed history. Repeated tokens are penalized
    once, just like the ordinary sampler's set-membership mask. ``allowed``
    (or None) packs a grammar's allowed tokens of each row into int32 words;
    the others drop to -inf.
    """
    batch, width = candidates.shape
    assert logits.shape == (batch * width, history.shape[1])
    assert not update_history or width == 1
    assert logits.stride(1) == history.stride(1) == candidates.stride(1) == 1
    _apply_kernel[(batch * width, triton.cdiv(logits.shape[1], 1024))](
        logits, history, penalties, candidates, allowed,
        VOCAB=logits.shape[1], WIDTH=width,
        LOGIT_STRIDE=logits.stride(0), HISTORY_STRIDE=history.stride(0),
        CANDIDATE_STRIDE=candidates.stride(0), UPDATE_HISTORY=update_history,
        BLOCK=1024,
    )


@triton.jit
def _commit_kernel(pool, slots, penalties, candidates, accepted,
                   VOCAB: tl.constexpr, WIDTH: tl.constexpr,
                   STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    seq = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    slot = tl.load(slots + seq)
    count = tl.load(accepted + seq) + 1  # Always commit x1, plus accepted drafts.
    token = tl.load(candidates + seq * STRIDE + col, col < WIDTH, other=-1)
    valid = (slot > 0) & (col < count) & (col < WIDTH) & (token >= 0) & (token < VOCAB)
    # Avoid multiple lanes writing the same token, even when the value agrees.
    for j in tl.static_range(WIDTH):
        earlier = tl.load(candidates + seq * STRIDE + j)
        valid &= ~((col > j) & (token == earlier))
    penalty = tl.load(penalties + seq)
    tl.store(pool + slot * VOCAB + token, penalty, valid)


@dataclass
class SpeculativeRepetitionPenalty:
    pool: RepetitionPenaltyPool
    history: torch.Tensor
    slots: torch.Tensor
    values: torch.Tensor

    @classmethod
    def prepare(cls, pool, seqs, seq_ids, rows, penalties):
        """``seq_ids``, ``rows`` and ``penalties`` hold each row's request,
        penalty-pool row and repetition penalty, as the engine core packed
        them (host arrays)."""
        if not np.asarray(rows).any():
            return None
        # The pool seeds each request's prompt once; the commit below adds
        # the accepted tokens on the device.
        history = pool.gather(seqs, seq_ids, rows, penalties)
        if history is None:
            return None
        slots = async_tensor_h2d(
            np.asarray(rows, dtype=np.int64).tolist(), torch.int64, history.device, True,
        )
        values = async_tensor_h2d(
            np.asarray(penalties, dtype=np.float32).tolist(), history.dtype, history.device, True,
        )
        return cls(pool, history, slots, values)

    def verify(self, logits, candidates):
        apply_speculative_penalties(logits, self.history, self.values, candidates)

    def commit(self, candidates, accepted):
        # Mixed-prefill sampling may grow the pool after prepare(). Look up the
        # current allocation here; row numbers survive pool growth.
        _commit_kernel[(candidates.shape[0],)](
            self.pool.rows, self.slots, self.values, candidates, accepted,
            VOCAB=self.history.shape[1], WIDTH=candidates.shape[1],
            STRIDE=candidates.stride(0), BLOCK=triton.next_power_of_2(candidates.shape[1]),
        )
