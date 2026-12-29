"""GPU-resident state for overlapped MTP speculative decoding.

The ordinary overlap pipeline can represent one future token with
``LastTokens``.  MTP produces a variable-width committed prefix, so keeping the
same pipeline depth requires two additional pieces of state:

* the real context length and next relay seed stay in persistent GPU buffers;
  and
* a fixed-width, ``-1`` padded completion record is copied to pinned host
  memory asynchronously for deferred scheduler finalization.

This module owns those buffers only. The worker launches a successor directly
from the producing step's GPU state, then collects the predecessor while that
successor runs. Optimistic placeholders and GDN state-column selection remain
explicit in the worker so the synchronization boundary is easy to audit.
"""

from dataclasses import dataclass, field
from typing import List, Sequence as SequenceType, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

from gllm.layers.ops.triton_launch import launcher


@triton.jit
def _publish_kernel(
    out_ptr, out_stride, x1_ptr, drafts_ptr, drafts_stride,
    na_ptr, bonus_ptr, vp_ptr, vp_stride, na_out_ptr,
    hidden_ptr, hidden_stride, context_ptr, relay_tok_ptr,
    relay_hidden_ptr, relay_hidden_stride, resume_ptr, H,
    K: tl.constexpr, BLOCK_K: tl.constexpr, GREEDY: tl.constexpr,
    QLEN: tl.constexpr, BLOCK_H: tl.constexpr,
):
    """One row of an MTP acceptance: completion record + relay state.

    ``GREEDY`` derives the accepted count and bonus from the target argmax
    ``vp`` (``[n, 1+K]``) and gathers the bonus hidden from verify row
    ``i * QLEN + na``; otherwise ``na``/``bonus``/``hidden[i]`` are given.
    """
    i = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    drafts = tl.load(drafts_ptr + i * drafts_stride + cols, mask=cols < K, other=0).to(tl.int64)
    if GREEDY:
        target = tl.load(vp_ptr + i * vp_stride + cols, mask=cols < K + 1, other=0).to(tl.int64)
        rejected = (target != drafts) & (cols < K)
        na = tl.min(tl.where(rejected, cols, K), axis=0).to(tl.int64)
        bonus = tl.sum(tl.where(cols == na, target, 0), axis=0)
        tl.store(na_out_ptr + i, na)
        hidden_row = i * QLEN + na
    else:
        na = tl.load(na_ptr + i).to(tl.int64)
        bonus = tl.load(bonus_ptr + i).to(tl.int64)
        hidden_row = i
    valid = na + 1
    row = out_ptr + i * out_stride
    tl.store(row, valid)
    tl.store(row + 1, tl.load(x1_ptr + i).to(tl.int64))
    record = tl.where(cols < na, drafts, tl.where(cols == na, bonus, -1))
    tl.store(row + 2 + cols, record, mask=cols < K + 1)
    tl.store(context_ptr + i, tl.load(context_ptr + i) + valid)
    tl.store(relay_tok_ptr + i, bonus)
    tl.store(resume_ptr + i, valid)
    src = hidden_ptr + hidden_row * hidden_stride
    dst = relay_hidden_ptr + i * relay_hidden_stride
    for h in range(0, H, BLOCK_H):
        offs = h + tl.arange(0, BLOCK_H)
        tl.store(dst + offs, tl.load(src + offs, mask=offs < H), mask=offs < H)


_publish = launcher(_publish_kernel)


@dataclass
class MtpAsyncCompletion:
    """One in-flight MTP completion copied into a pinned ring slot."""

    owner: "MtpAsyncBatchState"
    slot: int
    seq_ids: Tuple[int, ...]
    batch_size: int
    event: torch.cuda.Event
    output_seq_ids: Tuple[int, ...] = ()
    extra_batch_size: int = 0
    _result: object = field(default=None, init=False, repr=False)
    _inputs: object = field(default=None, init=False, repr=False)

    def read(self) -> Tuple[List[int], List[List[int]]]:
        """Read acceptance without retiring the scheduler's completion slot.

        Each decode row emits its accepted drafts followed by the target bonus;
        the consumed input x1 was emitted by the step that sampled it. Grammar
        can consume this at the successor's mask boundary while that
        successor's forward runs. CPU scheduling/slot retirement happens later.
        """
        if self._result is not None:
            return self._result
        self.event.synchronize()
        host = self.owner._host[self.slot][: self.batch_size]
        valid = host[:, 0].tolist()
        self._inputs = host[:, 1].tolist()
        grid = host[:, 2:].tolist()
        committed = [row[:n] for row, n in zip(grid, valid)]
        if self.extra_batch_size:
            extra = self.owner._extra_host[self.slot][: self.extra_batch_size]
            committed.extend([[int(token)] for token in extra.tolist()])
        self._result = valid, committed
        return self._result

    def consumed_inputs(self) -> List[int]:
        """The x1 token each decode row consumed (already emitted earlier)."""
        self.read()
        return self._inputs

    def collect(self) -> Tuple[List[int], List[List[int]]]:
        """Return the emitted tokens (drafts + bonus), then release the slot."""
        result = self.read()
        self.owner._release(self.slot)
        return result

    def collect_host(self) -> Tuple[bytes, int, bytes]:
        """The emitted tokens as the engine core reads them: ``(grid, width,
        extra)``, the int64 bytes of the rows ``[count, consumed input,
        tokens...]`` and of the one-token extra rows. Then release the slot."""
        self.event.synchronize()
        host = self.owner._host[self.slot][: self.batch_size]
        extra = b""
        if self.extra_batch_size:
            extra = self.owner._extra_host[self.slot][: self.extra_batch_size].numpy().tobytes()
        tokens = (host.numpy().tobytes(), host.shape[1], extra)
        self.owner._release(self.slot)
        return tokens


class MtpAsyncBatchState:
    """Double-buffered GPU state for an overlapped MTP request cohort.

    Rows are keyed by ``seq_id`` rather than by their transient batch index.
    When requests retire or the scheduler compacts/reorders a batch,
    :meth:`remap` gathers the surviving GPU state into the successor's row
    order.  The completion ring is independent of these live state buffers, so
    an older completion can still be copied/finalized using the row ids it
    captured at publication time without draining the MTP pipeline.
    """

    def __init__(
        self,
        *,
        max_batch_size: int,
        k: int,
        hidden_size: int,
        hidden_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.max_batch_size = max_batch_size
        self.k = k
        self.width = 1 + k
        self.device = device
        self.seq_ids: Tuple[int, ...] = ()
        # Each live row's request slot (the engine core's), as ``seq_ids``.
        self.reqs: Tuple[int, ...] = ()
        self.batch_size = 0

        self.context_lens = torch.zeros(
            max_batch_size, dtype=torch.int64, device=device
        )
        self.relay_tokens = torch.zeros(
            max_batch_size, dtype=torch.int64, device=device
        )
        self.relay_hidden = torch.empty(
            (max_batch_size, hidden_size), dtype=hidden_dtype, device=device
        )
        # Number of tokens consumed by the latest verify step (x1 plus the
        # accepted draft prefix).  During a stable async cohort the CPU block
        # table deliberately stays unchanged; the next GDN verify reads this
        # tensor and resumes directly from column ``valid_count - 1``.
        self.resume_num_accepted = torch.ones(
            max_batch_size, dtype=torch.int64, device=device
        )
        # Accepted draft counts of the latest greedy publish.
        self.num_accepted = torch.zeros(
            max_batch_size, dtype=torch.int64, device=device
        )

        # Persistent row-remap storage. Cohort compaction is infrequent, but it
        # sits exactly on the async launch boundary; keeping indices and gather
        # destinations stable avoids allocator work and lets the remap enqueue
        # on the producer stream behind the predecessor's state publication.
        self._remap_idx_host = torch.empty(
            max_batch_size, dtype=torch.int64, device="cpu", pin_memory=True
        )
        self._remap_idx_host_np = self._remap_idx_host.numpy()
        self._remap_host_slots = [
            self._remap_idx_host,
            torch.empty_like(self._remap_idx_host, pin_memory=True),
        ]
        self._remap_copy_done = [torch.cuda.Event(), torch.cuda.Event()]
        self._remap_copy_pending = [False, False]
        self._remap_host_next = 0
        self._remap_idx_device = torch.empty(
            max_batch_size, dtype=torch.int64, device=device
        )
        self._scratch_context_lens = torch.empty_like(self.context_lens)
        self._scratch_relay_tokens = torch.empty_like(self.relay_tokens)
        self._scratch_relay_hidden = torch.empty_like(self.relay_hidden)
        self._scratch_resume_num_accepted = torch.empty_like(
            self.resume_num_accepted
        )

        # Completion layout per row:
        #   [valid_count, consumed_x1, accepted_drafts..., bonus, -1 padding]
        # ``valid_count`` counts the emitted tokens (drafts + bonus). The bonus
        # also stays in the GPU state as the successor's x1.
        shape = (max_batch_size, 2 + self.width)
        self._device = [
            torch.empty(shape, dtype=torch.int64, device=device) for _ in range(2)
        ]
        self._host = [
            torch.empty(
                shape, dtype=torch.int64, device="cpu", pin_memory=True
            )
            for _ in range(2)
        ]
        # Mixed target forwards also sample one token for every prefill row.
        # Keep those tokens in the same completion slot/event as the decode
        # acceptance record so deferred scheduler finalization has one atomic
        # batch result in the original [decode | prefill] row order.
        self._extra_device = [
            torch.empty(max_batch_size, dtype=torch.int64, device=device)
            for _ in range(2)
        ]
        self._extra_host = [
            torch.empty(
                max_batch_size, dtype=torch.int64, device="cpu", pin_memory=True
            )
            for _ in range(2)
        ]
        self._events = [torch.cuda.Event() for _ in range(2)]
        self._busy = [False, False]
        self._next_slot = 0
        self.copy_stream = torch.cuda.Stream(device=device)

    def install(
        self,
        seq_ids: SequenceType[int],
        reqs: SequenceType[int],
        context_lens: torch.Tensor,
        relay_tokens: torch.Tensor,
        relay_hidden: torch.Tensor,
    ) -> None:
        """Install a synchronized CPU/GPU boundary as the async batch base."""
        n = len(seq_ids)
        if n > self.max_batch_size:
            raise ValueError((n, self.max_batch_size))
        if any(self._busy):
            raise RuntimeError("cannot replace MTP async batch with pending completions")
        self.seq_ids = tuple(int(x) for x in seq_ids)
        self.reqs = tuple(int(x) for x in reqs)
        if len(self.reqs) != n:
            raise ValueError(f"{n} MTP async rows with {len(self.reqs)} request slots")
        self.batch_size = n
        self.context_lens[:n].copy_(context_lens[:n], non_blocking=True)
        self.relay_tokens[:n].copy_(relay_tokens[:n])
        self.relay_hidden[:n].copy_(relay_hidden[:n])
        self.resume_num_accepted[:n].fill_(1)

    @torch.inference_mode()
    def remap(self, rows: np.ndarray, seq_ids: np.ndarray, reqs: np.ndarray) -> bool:
        """Gather live state into the successor's order without
        synchronizing: successor row ``i`` takes the live row ``rows[i]``
        and holds request ``seq_ids[i]`` in slot ``reqs[i]``, as the engine
        core's plan names them.

        Returns ``True`` when a physical remap was enqueued and ``False`` for
        an already-identical cohort. This method must run on the same CUDA
        stream as :meth:`publish`; stream order then guarantees that it reads
        the predecessor's latest relay/context/GDN state.

        Busy completion slots are legal: their D2H source is the immutable
        per-slot completion record, not the live tensors rearranged here.
        """
        n = len(rows)
        live = np.fromiter(self.seq_ids, np.int64, self.batch_size)
        if (not n or rows.min() < 0 or rows.max() >= self.batch_size
                or np.unique(rows).size != n
                or not np.array_equal(live[rows], seq_ids)):
            raise ValueError(
                f"cannot remap MTP async rows {rows.tolist()} of {self.batch_size}: "
                "the engine core's cohort names other requests")
        if n == self.batch_size and np.array_equal(rows, np.arange(n)):
            return False
        ids = tuple(seq_ids.tolist())
        reqs = tuple(reqs.tolist())
        # A successor remap may be submitted while the predecessor's index
        # H2D is still queued. Preserve the pinned source until that copy ends.
        slot = self._remap_host_next
        self._remap_host_next = 1 - slot
        if self._remap_copy_pending[slot]:
            self._remap_copy_done[slot].synchronize()
        self._remap_idx_host = self._remap_host_slots[slot]
        self._remap_idx_host_np = self._remap_idx_host.numpy()
        self._remap_idx_host_np[:n] = rows
        self._remap_idx_device[:n].copy_(
            self._remap_idx_host[:n], non_blocking=True
        )
        self._remap_copy_done[slot].record(torch.cuda.current_stream(self.device))
        self._remap_copy_pending[slot] = True
        idx = self._remap_idx_device[:n]
        torch.index_select(
            self.context_lens,
            0,
            idx,
            out=self._scratch_context_lens[:n],
        )
        torch.index_select(
            self.relay_tokens,
            0,
            idx,
            out=self._scratch_relay_tokens[:n],
        )
        torch.index_select(
            self.relay_hidden,
            0,
            idx,
            out=self._scratch_relay_hidden[:n],
        )
        torch.index_select(
            self.resume_num_accepted,
            0,
            idx,
            out=self._scratch_resume_num_accepted[:n],
        )
        # The gathered destinations are already full-size persistent buffers.
        # Swap their roles instead of copying all four tensors back into the
        # previous live buffers. This halves remap kernels and bytes moved while
        # preserving stable storage for the next gather.
        self.context_lens, self._scratch_context_lens = (
            self._scratch_context_lens,
            self.context_lens,
        )
        self.relay_tokens, self._scratch_relay_tokens = (
            self._scratch_relay_tokens,
            self.relay_tokens,
        )
        self.relay_hidden, self._scratch_relay_hidden = (
            self._scratch_relay_hidden,
            self.relay_hidden,
        )
        self.resume_num_accepted, self._scratch_resume_num_accepted = (
            self._scratch_resume_num_accepted,
            self.resume_num_accepted,
        )
        self.seq_ids = ids
        self.reqs = reqs
        self.batch_size = n
        return True

    def publish(
        self,
        *,
        current_x1: torch.Tensor,
        drafts: torch.Tensor,
        producer_stream: torch.cuda.Stream,
        num_accepted_drafts: torch.Tensor | None = None,
        next_bonus: torch.Tensor | None = None,
        next_hidden: torch.Tensor | None = None,
        verify_argmax: torch.Tensor | None = None,
        verify_hidden: torch.Tensor | None = None,
        extra_tokens: torch.Tensor | None = None,
        extra_seq_ids: SequenceType[int] = (),
        new_state_seq_ids: SequenceType[int] = (),
        new_state_reqs: SequenceType[int] = (),
        new_state_context_lens: torch.Tensor | None = None,
        new_state_tokens: torch.Tensor | None = None,
        new_state_hidden: torch.Tensor | None = None,
    ) -> MtpAsyncCompletion:
        """Advance GPU relay/context state and enqueue a nonblocking D2H record.

        The acceptance comes either decided (``num_accepted_drafts``,
        ``next_bonus``, ``next_hidden``) or, for a greedy target, as the verify
        argmax ``[n, 1+k]`` and hidden rows; ``num_accepted`` then holds the
        accepted draft counts for the caller.
        """
        n = self.batch_size
        if n == 0:
            raise RuntimeError("MTP async batch is not installed")
        slot = self._next_slot
        if self._busy[slot]:
            raise RuntimeError("MTP async completion ring overflow")
        self._next_slot = 1 - slot
        self._busy[slot] = True

        out = self._device[slot][:n]
        greedy = verify_argmax is not None
        if greedy:
            if verify_hidden is None or verify_hidden.stride(-1) != 1:
                raise ValueError("greedy publish needs contiguous verify hidden rows")
            hidden = verify_hidden
        else:
            if num_accepted_drafts is None or next_bonus is None or next_hidden is None:
                raise ValueError("publish needs the acceptance or the verify argmax")
            hidden = next_hidden
        if self.k and drafts.shape[1] < self.k:
            raise ValueError("publish drafts are narrower than k")
        # These tensors are the authoritative inputs for the next iteration;
        # no CPU acceptance result is needed to advance the model pipeline.
        _publish[(n,)](
            out, out.stride(0), current_x1, drafts, drafts.stride(0),
            num_accepted_drafts if not greedy else self.num_accepted,
            next_bonus if not greedy else self.relay_tokens,
            verify_argmax if greedy else out, (
                verify_argmax.stride(0) if greedy else 0),
            self.num_accepted, hidden, hidden.stride(0), self.context_lens,
            self.relay_tokens, self.relay_hidden, self.relay_hidden.stride(0),
            self.resume_num_accepted, hidden.shape[-1],
            K=self.k, BLOCK_K=triton.next_power_of_2(self.k + 1),
            GREEDY=greedy, QLEN=self.k + 1, BLOCK_H=1024,
        )

        # A prefill row whose prompt completes in this mixed forward already
        # has exactly the relay MTP needs: its final prompt hidden predicts the
        # sampled x1 token. Append those rows to the live request-id keyed GPU
        # cohort immediately, before the CPU scheduler sees the completion.
        # The next batch can therefore include them without a bootstrap/drain.
        new_ids = tuple(int(x) for x in new_state_seq_ids)
        nn = len(new_ids)
        if nn:
            if (
                new_state_context_lens is None
                or new_state_tokens is None
                or new_state_hidden is None
            ):
                raise ValueError("new MTP state rows require context/token/hidden")
            if n + nn > self.max_batch_size:
                raise RuntimeError(
                    f"MTP async cohort overflow: {n}+{nn}>{self.max_batch_size}"
                )
            if set(new_ids).intersection(self.seq_ids):
                raise RuntimeError("new MTP state rows duplicate an existing request")
            sl = slice(n, n + nn)
            self.context_lens[sl].copy_(new_state_context_lens[:nn])
            self.relay_tokens[sl].copy_(new_state_tokens[:nn])
            self.relay_hidden[sl].copy_(new_state_hidden[:nn])
            self.resume_num_accepted[sl].fill_(1)
            self.seq_ids = self.seq_ids + new_ids
            self.reqs = self.reqs + tuple(int(x) for x in new_state_reqs)
            if len(self.reqs) != n + nn:
                raise ValueError("new MTP state rows need their request slots")
            self.batch_size = n + nn

        extra_ids = tuple(int(x) for x in extra_seq_ids)
        ne = len(extra_ids)
        if ne:
            if extra_tokens is None or extra_tokens.numel() < ne:
                raise ValueError("mixed MTP completion is missing prefill tokens")
            self._extra_device[slot][:ne].copy_(extra_tokens[:ne].to(torch.int64))

        event = self._events[slot]
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_stream(producer_stream)
            self._host[slot][:n].copy_(out, non_blocking=True)
            if ne:
                self._extra_host[slot][:ne].copy_(
                    self._extra_device[slot][:ne], non_blocking=True
                )
            event.record(self.copy_stream)
        return MtpAsyncCompletion(
            self,
            slot,
            tuple(int(x) for x in self.seq_ids[:n]),
            n,
            event,
            output_seq_ids=tuple(int(x) for x in self.seq_ids[:n]) + extra_ids,
            extra_batch_size=ne,
        )

    def _release(self, slot: int) -> None:
        if not self._busy[slot]:
            raise RuntimeError("MTP async completion slot released twice")
        self._busy[slot] = False

    def reset(self) -> None:
        if any(self._busy):
            raise RuntimeError("drain MTP async completions before reset")
        self.seq_ids = ()
        self.reqs = ()
        self.batch_size = 0
