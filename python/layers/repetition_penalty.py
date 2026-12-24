"""Repetition-penalty utilities.

The design here is sglang-inspired -- in particular the in-place
``apply_scaling_penalties`` helper mirrors
``sglang/srt/sampling/penaltylib/repetition_penalty.py``. We deliberately
diverge in two places that matter for gLLM:

1. **What goes into the mask.** SGLang only feeds *output tokens* into
   ``cumulated_repetition_penalties`` (see
   ``BatchedRepetitionPenalizer._cumulate_output_tokens``). That works for
   their streaming/session model, but for stateless OpenAI-style chat in
   gLLM the previous assistant turn lives inside the next request's
   *prompt*, not in ``output_ids``. If we mirrored sglang verbatim,
   greedy decoding with ``repetition_penalty=1.05`` from
   ``generation_config.json`` would still happily spell the same reply
   token-by-token. So we seed the mask with **every token in the sequence
   history** -- prompt and generated alike, as required by the
   OpenAI-compatible request semantics.

2. **Where the mask lives.** SGLang keeps a persistent ``[batch, vocab]``
   tensor on the orchestrator and updates it incrementally with one
   ``scatter_`` per decode step. gLLM now follows the same idea: each seq
   with ``repetition_penalty != 1.0`` owns a persistent row in a
   worker-local pool (:class:`RepetitionPenaltyPool`), allocated on first
   use. Every decode step scatters only the newly appended token into that
   row and gathers the per-batch ``[batch, vocab]`` mask in a single
   ``index_select`` -- O(batch) work per step instead of an
   ``O(sum(len(seq.token_ids)))`` rebuild.
"""

from typing import List, Optional

import numpy as np
import torch
import triton
import triton.language as tl

from gllm.utils import async_tensor_h2d


@triton.jit
def _scaling_penalty_kernel(
    logits_ptr,
    penalties_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    logit = tl.load(logits_ptr + offsets, mask=mask)
    pen = tl.load(penalties_ptr + offsets, mask=mask)
    out = tl.where(logit < 0, logit * pen, logit / pen)
    tl.store(logits_ptr + offsets, out, mask=mask)


def apply_scaling_penalties(
    logits: torch.Tensor, scaling_penalties: torch.Tensor
) -> None:
    """Apply per-token scaling penalty to ``logits`` in-place.

    ``scaling_penalties[i, t]`` is ``1.0`` for tokens that haven't appeared
    in row ``i``'s seq and the seq's ``repetition_penalty`` otherwise.
    Positive logits are divided (decrease their score) and non-positive
    logits are multiplied (push them further negative). Tokens whose mask
    value is ``1.0`` are left unchanged.

    Mirrors sglang's ``apply_scaling_penalties``. The earlier eager
    formulation (``logits[:] = torch.where(logits < 0, logits * p,
    logits / p)``) made five full-vocab passes -- ``lt`` + ``mul`` + ``div``
    over the whole ``[batch, vocab]`` tensor, then a ``where`` select and a
    ``copy_`` back through ``logits[:]``. The Triton kernel below fuses all
    of that into a single in-place pass over the flattened tensor.
    """
    if not logits.is_contiguous():
        # Fall back to the eager path for the (unexpected) non-contiguous
        # case so the in-place write still lands on ``logits``' storage.
        logits[:] = torch.where(
            logits < 0,
            logits * scaling_penalties,
            logits / scaling_penalties,
        )
        return

    penalties = scaling_penalties.contiguous()
    n_elements = logits.numel()
    if n_elements == 0:
        return
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _scaling_penalty_kernel[grid](logits, penalties, n_elements, BLOCK_SIZE=1024)


class RepetitionPenaltyPool:
    """One persistent ``[vocab]`` penalty row per request that sets one.

    ``rows[0]`` is an immutable all-ones row shared by every request without a
    penalty. The engine core hands each request with a penalty its row and
    passes the row on once the holder is released; the next holder then seeds
    it afresh.
    """

    def __init__(self, vocab_size: int, dtype: torch.dtype, max_running_seqs: int):
        self.vocab_size = vocab_size
        self.dtype = dtype
        self.max_running_seqs = max_running_seqs
        self.rows: Optional[torch.Tensor] = None
        # The request (seq id) whose history each row holds, -1 for none.
        self._owner: Optional[np.ndarray] = None

    def _grow(self, count: int) -> None:
        """Grow the pool (all-ones rows) to hold rows ``0 .. count - 1``.

        The engine core hands out rows compactly to running requests with a
        penalty, so the pool stays within ``max_running_seqs`` rows in
        steady state and is allocated in steps of that size."""
        have = 0 if self.rows is None else self.rows.shape[0]
        if count <= have:
            return
        count = max(count, have + max(self.max_running_seqs, 1) + (have == 0))
        new_rows = torch.ones((count - have, self.vocab_size), dtype=self.dtype, device="cuda")
        self.rows = new_rows if self.rows is None else torch.cat([self.rows, new_rows])
        owner = np.full(count, -1, dtype=np.int64)
        if self._owner is not None:
            owner[:have] = self._owner
        self._owner = owner

    def gather(self, seqs, seq_ids, rows, penalties):
        """Return a ``[batch, vocab]`` scaling-penalty mask, or ``None``.

        ``seq_ids``, ``rows`` and ``penalties`` give each row's request, pool
        row and penalty, as the engine core packed them (row 0, the all-ones
        row, for none); a record of ``seqs`` is read only to seed a row.
        Persistent: a row is seeded with its request's prompt (the record as
        admitted) the first time the request is seen there; its outputs
        reach the row on the device, as the next step's inputs
        (:meth:`apply_resolved_tokens`) or through the speculative commit. The
        batch mask gathers those rows in one op.
        """
        rows = np.asarray(rows, dtype=np.int64)
        if not rows.any():
            return None
        self._grow(int(rows.max()) + 1)
        owner = self._owner
        new_rows: List[int] = []
        new_tokens: List[int] = []
        new_pens: List[float] = []
        reset_rows: List[int] = []
        for i in np.flatnonzero(rows).tolist():
            row, seq_id = int(rows[i]), int(seq_ids[i])
            if owner[row] == seq_id:
                continue
            owner[row] = seq_id
            seq = seqs[i]
            reset_rows.append(row)
            prompt = seq.token_ids
            new_rows.extend([row] * len(prompt))
            new_tokens.extend(prompt)
            new_pens.extend([float(penalties[i])] * len(prompt))

        if reset_rows:
            self.rows[reset_rows] = 1.0
        if new_rows:
            row_t = async_tensor_h2d(new_rows, torch.long, "cuda", True)
            token_t = async_tensor_h2d(new_tokens, torch.long, "cuda", True)
            pen_t = async_tensor_h2d(new_pens, self.dtype, "cuda", True)
            self.rows[row_t, token_t] = pen_t
        batch_rows_t = async_tensor_h2d(rows.tolist(), torch.long, "cuda", True)
        return self.rows.index_select(0, batch_rows_t)

    def apply_resolved_tokens(self, input_data) -> None:
        """Add overlap-resolved decode tokens to persistent penalty rows.

        In the overlap path, CPU metadata may contain FutureMap placeholders
        while ``input_data.tokens`` already contains their real GPU values.
        Update both the persistent pool and this batch's gathered mask before
        sampling so PP followers never need a CPU token round trip merely to
        apply repetition penalty correctly.
        """
        mask = getattr(input_data, "repetition_penalty", None)
        num_decodes = int(getattr(input_data, "num_decodes", 0))
        if mask is None or num_decodes <= 0:
            return

        pool_rows = np.asarray(input_data.rep_rows[:num_decodes])
        rows = np.flatnonzero(pool_rows).tolist()
        if not rows:
            return
        slots = pool_rows[rows].tolist()
        penalties = np.asarray(input_data.rep_penalties)[rows].tolist()

        # Pinned + non_blocking: this runs on ``forward_stream`` right after the
        # forward is enqueued, and a pageable ``as_tensor(..., device=cuda)``
        # copy would block the host until that whole forward finished,
        # serializing the overlap pipeline.
        device = input_data.tokens.device
        row_t = async_tensor_h2d(rows, torch.long, device, True)
        slot_t = async_tensor_h2d(slots, torch.long, device, True)
        penalty_t = async_tensor_h2d(penalties, self.dtype, device, True)
        # Ordinary overlap decode has one input token per decode row and decode
        # rows form the leading batch partition.
        token_t = input_data.tokens[:num_decodes].index_select(0, row_t)
        self.rows[slot_t, token_t] = penalty_t
        mask[row_t, token_t] = penalty_t
