"""GPU-resident state for overlapped MTP speculative decoding.

The ordinary overlap pipeline can represent one future token with
``FutureMap``.  MTP produces a variable-width committed prefix, so keeping the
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
import time
from typing import List, Sequence as SequenceType, Tuple

import torch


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
    # Only observation-enabled owners use generations. Cached host values
    # remain readable after reuse; any fresh slot access/release must match.
    generation: int | None = None
    confidence_rows: tuple = ()
    # Snapshot from publish, independent of the reusable K-sized owner/slots.
    # None is retained only for legacy manually constructed completion fixtures.
    _verify_length: int | None = field(default=None, repr=False)
    confidence_ready_ns: int | None = field(default=None, init=False)
    _confidence_result: object = field(default=None, init=False, repr=False)
    confidence_batch: object = field(default=None, init=False, repr=False)
    _confidence_collected: bool = field(default=False, init=False, repr=False)
    _confidence_finalize_started: bool = field(default=False, init=False, repr=False)
    _confidence_finalize_finished: bool = field(default=False, init=False, repr=False)
    _confidence_settled: bool = field(default=False, init=False, repr=False)
    _result: object = field(default=None, init=False, repr=False)
    _inputs: object = field(default=None, init=False, repr=False)

    @property
    def verify_length(self) -> int | None:
        """Read-only logical L; physical record and proposal capacity stay K."""
        return self._verify_length

    def read(self) -> Tuple[List[int], List[List[int]]]:
        """Read acceptance without retiring the scheduler's completion slot.

        Each decode row emits its accepted drafts followed by the target bonus;
        the consumed input x1 was emitted by the step that sampled it. Grammar
        can consume this at the successor's mask boundary while that
        successor's forward runs. CPU scheduling/slot retirement happens later.
        """
        if self._result is not None:
            return self._result
        if self.generation is not None:
            self.check_pending()
        self.event.synchronize()
        host = self.owner._host[self.slot][: self.batch_size]
        valid = host[:, 0].tolist()
        if self.verify_length is not None and any(
            not 1 <= count <= self.verify_length + 1 for count in valid
        ):
            # Read only after the original completion event. Never clamp a
            # malformed accepted count or read GPU values on the launch path.
            raise ValueError("completion output exceeds its frozen Verify length")
        inputs = host[:, 1].tolist()
        grid = host[:, 2:].tolist()
        committed = [row[:n] for row, n in zip(grid, valid)]
        if self.extra_batch_size:
            extra = self.owner._extra_host[self.slot][: self.extra_batch_size]
            committed.extend([[int(token)] for token in extra.tolist()])
        confidence = None
        if self.confidence_rows:
            scores, metadata = self.owner._confidence_host[self.slot]
            positions_and_drafts = metadata[:self.batch_size].tolist()
            confidence = (
                tuple(row[0] for row in positions_and_drafts),
                tuple(tuple(row) for row in scores[:self.batch_size].tolist()),
                tuple(tuple(row[1:]) for row in positions_and_drafts),
            )
        # Cache only after all reads succeed. Nothing retained here aliases a
        # pinned slot that a later generation can overwrite.
        self._inputs = inputs
        self._confidence_result = confidence
        if confidence is not None:
            self.confidence_ready_ns = time.perf_counter_ns()
        self._result = valid, committed
        return self._result

    def consumed_inputs(self) -> List[int]:
        """The x1 token each decode row consumed (already emitted earlier)."""
        self.read()
        return self._inputs

    def read_confidence(self):
        """Return detached (positions, scores, complete proposals), or None.

        This materializes transport data only. It never publishes request
        history and deliberately preserves read()'s original return value.
        """
        if not self.confidence_rows:
            return None
        self.read()
        return self._confidence_result

    def check_pending(self) -> None:
        """Check ownership before a caller performs fallible finalization."""
        if self.generation is not None:
            self.owner._check_slot(self.slot, self.generation)

    def collect(self) -> Tuple[List[int], List[List[int]]]:
        """Return the emitted tokens (drafts + bonus), then release the slot."""
        self.check_pending()
        result = self.read()
        if self.generation is None:
            self.owner._release(self.slot)
        else:
            self.owner._release(self.slot, self.generation)
        if self.confidence_rows:
            self._confidence_collected = True
        return result


    def _start_confidence_finalize(self) -> None:
        """Claim an observed completion before grammar/cache state can change."""
        if not self.confidence_rows:
            return
        if self._confidence_finalize_started or self._confidence_settled:
            raise RuntimeError("confidence completion finalized twice or discarded")
        if self.generation is None:
            raise RuntimeError("confidence completion requires a slot generation")
        self.check_pending()
        self._confidence_finalize_started = True

    def _finish_confidence_finalize(self) -> None:
        """Detach CPU observations after normal runner finalization succeeds.

        collect() already read every payload and released its slot. These
        cached reads cannot wait on GPU work or access a reused pinned slot.
        Scheduler/IPC commit still has to succeed before history publication.
        """
        if not self.confidence_rows:
            return
        if (
            not self._confidence_finalize_started or not self._confidence_collected
            or self._confidence_finalize_finished or self._confidence_settled
        ):
            raise RuntimeError("confidence completion has no unique successful finalize")
        positions, scores, proposals = self.read_confidence()
        valid, committed = self.read()
        observer = self.confidence_rows[0].observer
        self.confidence_batch = observer.materialize_async(
            self.confidence_rows, positions, self.consumed_inputs(), scores,
            [count - 1 for count in valid], proposals,
            [row[-1] for row in committed[:self.batch_size]],
            host_materialized_ns=self.confidence_ready_ns,
        )
        self._confidence_finalize_finished = True

    def publish_confidence(self, *, committed_seqs):
        """Publish once after the worker's normal Scheduler/IPC commit."""
        if not self.confidence_rows:
            return ()
        if self._confidence_settled:
            raise RuntimeError("confidence completion settled twice")
        if not self._confidence_finalize_finished or self.confidence_batch is None:
            raise RuntimeError("confidence history requires successful finalize")
        try:
            published = self.confidence_batch.owner.publish_async(
                self.confidence_batch, committed_seqs=committed_seqs,
            )
        except BaseException:
            self.discard_confidence()
            raise
        self._confidence_settled = True
        return published

    def discard_confidence(self) -> None:
        """Invalidate host observations without waiting on or releasing GPU work."""
        if not self.confidence_rows or self._confidence_settled:
            return
        self._confidence_settled = True
        if self.confidence_batch is None:
            self.confidence_rows[0].observer.discard_async_rows(self.confidence_rows)
        elif not self.confidence_batch.finalized:
            self.confidence_batch.owner.discard_async(self.confidence_batch)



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
        confidence_dtype: torch.dtype | None = None,
    ) -> None:
        if confidence_dtype is not None and (
            k < 1 or not confidence_dtype.is_floating_point
        ):
            raise ValueError("confidence transport requires k > 0 and floating scores")
        self.max_batch_size = max_batch_size
        self.k = k
        self.width = 1 + k
        self.device = device
        self.seq_ids: Tuple[int, ...] = ()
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
        # Read-only draft-column ids are reused by every acceptance pack.
        self._draft_cols = torch.arange(
            k, dtype=torch.int64, device=device
        ).unsqueeze(0)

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
        # Optional payloads share the original two completion slots/event.
        # No observation tensor or generation storage is allocated by default.
        self._confidence_dtype = confidence_dtype
        self._confidence_device = self._confidence_host = None
        self._slot_generations = None
        if confidence_dtype is not None:
            self._slot_generations = [0, 0]
            score_shape = (max_batch_size, k)
            meta_shape = (max_batch_size, k + 1)  # actual anchor position | all drafts
            self._confidence_device = [
                (torch.empty(score_shape, dtype=confidence_dtype, device=device),
                 torch.empty(meta_shape, dtype=torch.int64, device=device))
                for _ in range(2)
            ]
            self._confidence_host = [
                (torch.empty(score_shape, dtype=confidence_dtype, device="cpu", pin_memory=True),
                 torch.empty(meta_shape, dtype=torch.int64, device="cpu", pin_memory=True))
                for _ in range(2)
            ]

    def install(
        self,
        seq_ids: SequenceType[int],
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
        self.batch_size = n
        self.context_lens[:n].copy_(context_lens[:n], non_blocking=True)
        self.relay_tokens[:n].copy_(relay_tokens[:n])
        self.relay_hidden[:n].copy_(relay_hidden[:n])
        self.resume_num_accepted[:n].fill_(1)

    def matches(self, seq_ids: SequenceType[int]) -> bool:
        return tuple(int(x) for x in seq_ids) == self.seq_ids

    def can_remap(self, seq_ids: SequenceType[int]) -> bool:
        """Whether every successor row already has authoritative GPU state."""
        ids = tuple(int(x) for x in seq_ids)
        if not ids or len(ids) != len(set(ids)):
            return False
        current = set(self.seq_ids)
        return all(seq_id in current for seq_id in ids)

    @torch.inference_mode()
    def remap(self, seq_ids: SequenceType[int]) -> bool:
        """Gather live state into ``seq_ids`` order without synchronizing.

        Returns ``True`` when a physical remap was enqueued and ``False`` for
        an already-identical cohort. This method must run on the same CUDA
        stream as :meth:`publish`; stream order then guarantees that it reads
        the predecessor's latest relay/context/GDN state.

        Busy completion slots are legal: their D2H source is the immutable
        per-slot completion record, not the live tensors rearranged here.
        """
        ids = tuple(int(x) for x in seq_ids)
        if ids == self.seq_ids:
            return False
        if not self.can_remap(ids):
            raise ValueError(
                f"cannot remap MTP async cohort {self.seq_ids} to {ids}"
            )

        old_row = {seq_id: i for i, seq_id in enumerate(self.seq_ids)}
        n = len(ids)
        # A successor remap may be submitted while the predecessor's index
        # H2D is still queued. Preserve the pinned source until that copy ends.
        slot = self._remap_host_next
        self._remap_host_next = 1 - slot
        if self._remap_copy_pending[slot]:
            self._remap_copy_done[slot].synchronize()
        self._remap_idx_host = self._remap_host_slots[slot]
        self._remap_idx_host_np = self._remap_idx_host.numpy()
        self._remap_idx_host_np[:n] = [old_row[seq_id] for seq_id in ids]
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
        self.batch_size = n
        return True

    def publish(
        self,
        *,
        current_x1: torch.Tensor,
        drafts: torch.Tensor,
        num_accepted_drafts: torch.Tensor,
        next_bonus: torch.Tensor,
        next_hidden: torch.Tensor,
        producer_stream: torch.cuda.Stream,
        extra_tokens: torch.Tensor | None = None,
        extra_seq_ids: SequenceType[int] = (),
        new_state_seq_ids: SequenceType[int] = (),
        new_state_context_lens: torch.Tensor | None = None,
        new_state_tokens: torch.Tensor | None = None,
        new_state_hidden: torch.Tensor | None = None,
        confidence_logits: torch.Tensor | None = None,
        confidence_positions: torch.Tensor | None = None,
        confidence_rows: tuple = (),
        verify_length: int | None = None,
    ) -> MtpAsyncCompletion:
        """Advance GPU relay/context state and enqueue a nonblocking D2H record."""
        n = self.batch_size
        if n == 0:
            raise RuntimeError("MTP async batch is not installed")
        slot = self._next_slot
        if self._busy[slot]:
            raise RuntimeError("MTP async completion ring overflow")
        observed = (
            confidence_logits is not None or confidence_positions is not None
            or bool(confidence_rows)
        )
        length = verify_length
        if length is None and confidence_rows:
            length = getattr(confidence_rows[0], "verify_length", None)
        if length is None:
            length = self.k
        if (
            type(length) is not int or not (0 if self.k == 0 else 1) <= length <= self.k
            or any(type(row_length) is not int or row_length != length
                   for row_length in (self.k if getattr(row, "verify_length", None) is None
                                      else row.verify_length for row in confidence_rows))
        ):
            raise ValueError("completion requires one valid frozen Verify length")
        if length < self.k and drafts.shape != (n, self.k):
            raise ValueError("variable Verify transport keeps full-K proposals")
        if observed:
            # Validate the optional CPU/shape contract before taking a slot or
            # advancing relay state. No GPU values are read on the launch path.
            if (
                self._confidence_device is None
                or confidence_logits is None or confidence_positions is None
                or len(confidence_rows) != n
                or confidence_logits.shape != (n, self.k)
                or confidence_positions.shape != (n,)
                or drafts.shape != (n, self.k)
                or confidence_logits.dtype != self._confidence_dtype
                or confidence_positions.dtype != torch.int64
                or confidence_logits.device != self.context_lens.device
                or confidence_positions.device != self.context_lens.device
                or drafts.device != self.context_lens.device
                or tuple(row.request_identity[1] for row in confidence_rows) != self.seq_ids
            ):
                raise ValueError("confidence payload does not match the decode cohort")
        self._next_slot = 1 - slot
        self._busy[slot] = True
        generation = None
        if self._slot_generations is not None:
            self._slot_generations[slot] += 1
            generation = self._slot_generations[slot]
        if observed:
            scores, metadata = self._confidence_device[slot]
            scores[:n].copy_(confidence_logits)
            # Positions may alias live context_lens: snapshot before add_(valid).
            metadata[:n, 0].copy_(confidence_positions)
            metadata[:n, 1:].copy_(drafts)

        na = num_accepted_drafts[:n].to(torch.int64)
        valid = na + 1
        out = self._device[slot][:n]
        out[:, 0].copy_(valid)
        out[:, 1].copy_(current_x1[:n].to(torch.int64))
        grid = out[:, 2:]
        grid.fill_(-1)
        if self.k:
            accepted = self._draft_cols < na.unsqueeze(1)
            grid[:, : self.k].copy_(
                torch.where(
                    accepted,
                    drafts[:n, : self.k].to(torch.int64),
                    torch.full_like(
                        drafts[:n, : self.k], -1, dtype=torch.int64
                    ),
                )
            )
        grid.scatter_(1, na.unsqueeze(1), next_bonus[:n].to(torch.int64).unsqueeze(1))

        # These tensors are the authoritative inputs for the next iteration;
        # no CPU acceptance result is needed to advance the model pipeline.
        self.context_lens[:n].add_(valid)
        self.relay_tokens[:n].copy_(next_bonus[:n])
        self.relay_hidden[:n].copy_(next_hidden[:n])
        self.resume_num_accepted[:n].copy_(valid)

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
            if observed:
                score_device, meta_device = self._confidence_device[slot]
                score_host, meta_host = self._confidence_host[slot]
                score_host[:n].copy_(score_device[:n], non_blocking=True)
                meta_host[:n].copy_(meta_device[:n], non_blocking=True)
            # One event fences both the original completion and observations.
            event.record(self.copy_stream)
        return MtpAsyncCompletion(
            self,
            slot,
            tuple(int(x) for x in self.seq_ids[:n]),
            n,
            event,
            output_seq_ids=tuple(int(x) for x in self.seq_ids[:n]) + extra_ids,
            extra_batch_size=ne,
            generation=generation,
            confidence_rows=tuple(confidence_rows) if observed else (),
            _verify_length=length,
        )

    def _check_slot(self, slot: int, generation: int) -> None:
        if (
            self._slot_generations is None or slot not in (0, 1)
            or self._slot_generations[slot] != generation or not self._busy[slot]
        ):
            raise RuntimeError("stale MTP async completion generation")

    def _release(self, slot: int, generation: int | None = None) -> None:
        if self._slot_generations is not None:
            self._check_slot(slot, generation)
        if not self._busy[slot]:
            raise RuntimeError("MTP async completion slot released twice")
        self._busy[slot] = False

    def reset(self) -> None:
        if any(self._busy):
            raise RuntimeError("drain MTP async completions before reset")
        self.seq_ids = ()
        self.batch_size = 0
