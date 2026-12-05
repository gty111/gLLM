"""GPU-side overlap scheduling primitives (FutureMap + CUDA streams)."""

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _resolve_future_kernel(ids_ptr, buf_ptr, n, BLOCK: tl.constexpr):
    """In-place substitution of FutureMap placeholders by their sampled token.

    A negative id ``-slot`` stands for "whatever the producer wrote into slot
    ``slot``"; anything else is already a real token.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(ids_ptr + offs, mask=mask, other=0)
    is_future = x < 0
    slot = tl.where(is_future, -x, 0)
    tok = tl.load(buf_ptr + slot, mask=mask & is_future, other=0)
    tl.store(ids_ptr + offs, tl.where(is_future, tok, x), mask=mask)


def resolve_future_inplace(input_ids: torch.Tensor, token_ids_buf: torch.Tensor):
    """Replace placeholders in ``input_ids`` with the tokens they reference.

    One launch rather than the six that the equivalent ``torch.where`` over a
    ``clamp``/gather expression compiles to.  That matters here and nowhere
    else: this runs at the launch boundary, where the GPU has just drained the
    previous forward and every extra launch is a gap the host has to fill.
    """
    n = input_ids.numel()
    if n == 0:
        return
    BLOCK = 256
    _resolve_future_kernel[(triton.cdiv(n, BLOCK),)](
        input_ids, token_ids_buf, n, BLOCK=BLOCK, num_warps=4
    )


@dataclass
class FutureIndices:
    # NOTE: ``indices`` is intentionally optional. Allocating a GPU tensor for
    # the future slot ids forced a ``.cpu().tolist()`` on the calling stream,
    # which inserted a hidden host-side sync on every batch. The slot ids are
    # purely a CPU concept (used by the scheduler) and ``interval`` carries the
    # information ``store_to_map`` and ``resolve_future`` actually need, so we
    # avoid materializing the GPU tensor by default.
    indices: Optional[torch.Tensor] = None
    interval: Optional[slice] = None
    # Host copy of the slots, when they are not an interval.
    slots: Optional[list] = None


class FutureMap:
    """Circular GPU buffer for sampled token IDs consumed by the next batch."""

    def __init__(
        self,
        max_running_requests: int,
        context_len: int = 8192,
        chunked_prefill_size: Optional[int] = None,
        device: Union[torch.device, str] = "cuda:0",
    ):
        self.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        if chunked_prefill_size and chunked_prefill_size > 0:
            max_num_chunks = (
                context_len + chunked_prefill_size - 1
            ) // chunked_prefill_size
        else:
            max_num_chunks = 1
        self.future_limit = max_running_requests * (3 + max_num_chunks)
        self.future_buffer_len = self.future_limit + 2 * max_running_requests
        self.future_ct = 0
        self.token_ids_buf = torch.empty(
            (self.future_buffer_len,), dtype=torch.int64, device=self.device
        )
        # PP stages before the sampler receive completed future values on a
        # dedicated feedback stream.  Keep the completion event per circular
        # slot so a dependent microbatch waits for exactly the producer it
        # consumes, rather than for every newer feedback receive already queued.
        self._slot_ready_events: list[Optional[torch.cuda.Event]] = [
            None
        ] * self.future_buffer_len

    def alloc_future_indices(self, batch_size: int) -> FutureIndices:
        cur = self.future_ct
        self.future_ct = (cur + batch_size) % self.future_limit
        start = cur + 1
        end = cur + 1 + batch_size
        # ``store_to_map`` and ``resolve_future`` only need ``interval``;
        # ``indices`` is lazily materialized on the rare paths that want it.
        return FutureIndices(indices=None, interval=slice(start, end))

    def resolve_future(self, input_ids: torch.Tensor) -> None:
        resolve_future_inplace(input_ids, self.token_ids_buf)

    @staticmethod
    def slot_ids(future_indices: FutureIndices) -> list[int]:
        """The slots a step's rows produce, in row order."""
        interval = future_indices.interval
        return list(range(interval.start, interval.stop))

    def store_to_map(
        self, future_indices: FutureIndices, next_token_ids: torch.Tensor
    ) -> None:
        if future_indices.interval is None:
            raise ValueError("FutureIndices.interval is required")
        self.token_ids_buf[future_indices.interval] = next_token_ids

    def feedback_buffer(self, slot_ids: list[int]) -> torch.Tensor:
        """Where an earlier PP stage receives a step's sampled tokens."""
        return self.token_ids_buf[slot_ids[0] : slot_ids[-1] + 1]

    def commit_feedback(self, slot_ids: list[int], tokens: torch.Tensor) -> None:
        """Received in place: nothing to do."""

    def mark_ready(self, slot_ids: list[int], event: torch.cuda.Event) -> None:
        """Associate remotely-produced future slots with their CUDA event."""
        for slot in slot_ids:
            self._slot_ready_events[slot] = event

    def wait_for_inputs(
        self, input_ids_cpu: torch.Tensor, stream: torch.cuda.Stream
    ) -> bool:
        """Wait only for remote futures referenced by this input batch.

        ``input_ids_cpu`` is the pinned staging tensor built by the scheduler,
        so discovering negative FutureMap placeholders is CPU-only and does not
        introduce a device synchronization.
        """
        slots = self.referenced_slots(input_ids_cpu)
        if not slots:
            return False
        seen = set()
        for slot in slots:
            event = self._slot_ready_events[slot]
            if event is None:
                raise RuntimeError(f"FutureMap slot {slot} has no ready event")
            event_id = id(event)
            if event_id not in seen:
                stream.wait_event(event)
                seen.add(event_id)
        return True

    @staticmethod
    def has_futures(input_ids_cpu: torch.Tensor) -> bool:
        """Return whether a pinned CPU token batch contains placeholders."""
        return bool(np.any(input_ids_cpu.numpy() < 0))

    @staticmethod
    def referenced_slots(input_ids_cpu: torch.Tensor) -> list[int]:
        """Return the distinct FutureMap slots a pinned token batch reads."""
        values = input_ids_cpu.numpy()
        return [int(slot) for slot in np.unique(-values[values < 0])]

    def reset(self) -> None:
        self.future_ct = 0
        self._slot_ready_events[:] = [None] * self.future_buffer_len


class LastTokens:
    """Each request's newest sampled token, on the device, indexed by ``req``.

    The engine core names a decode row's first input as ``last_token[req]``
    instead of a token value. The runner stages that input as ``-(req + 1)``,
    the forward resolves it from this array, and the sampler scatters every
    row's sample back into it by the step's ``req`` column. Producer and
    consumer run on the forward stream, so stream order is the only
    synchronization. Offers the subset of :class:`FutureMap` that one pipeline
    stage uses.

    Under pipeline parallelism every stage holds one: the last stage samples
    into it, and each earlier stage receives the step's tokens in row order,
    scatters them by ``req`` on the feedback stream and records when that
    finished, so a step that reads ``last_token[req]`` waits for exactly the
    step that produced it.
    """

    def __init__(
        self,
        capacity: int,
        device: Union[torch.device, str],
        feedback_stream: Optional[torch.cuda.Stream] = None,
    ):
        self.device = torch.device(device)
        # Entry 0 is never addressed: placeholders start at ``-1``. Every
        # request the core holds has a slot, waiting ones included, so start
        # well past the running limit.
        self.token_ids_buf = torch.zeros(
            (max(capacity, 4096) + 1,), dtype=torch.int64, device=self.device
        )
        # PP: where earlier stages scatter fed-back tokens.
        self._feedback = feedback_stream
        self._rows: Optional[torch.Tensor] = None
        self._row_slots: list[int] = []
        # Slot -> the feedback event after which it holds its newest token.
        self._ready: dict = {}

    def set_rows(self, reqs, stream: torch.cuda.Stream) -> None:
        """Name the request of each row of the step about to launch."""
        with torch.cuda.stream(stream):
            self._fit(reqs)
            self._row_slots = [r + 1 for r in reqs]
            host = torch.tensor(self._row_slots, dtype=torch.int64, pin_memory=True)
            self._rows = host.to(self.device, non_blocking=True)

    def set_rows_device(self, reqs, slots: torch.Tensor, stream: torch.cuda.Stream) -> None:
        """:meth:`set_rows` with the rows' slots (``req + 1``) already on
        the device."""
        with torch.cuda.stream(stream):
            self._fit(reqs)
        self._row_slots = [r + 1 for r in reqs]
        self._rows = slots

    def _fit(self, reqs) -> None:
        """Grow on the current stream, ordered against the feedback stream:
        scatters already enqueued land in the old array before it is copied,
        later ones after the copy."""
        need = max(reqs, default=-1) + 2
        if need > self.token_ids_buf.numel():
            stream = torch.cuda.current_stream()
            if self._feedback is not None:
                stream.wait_stream(self._feedback)
            grown = torch.zeros(
                (max(need, 2 * self.token_ids_buf.numel()),),
                dtype=torch.int64, device=self.device,
            )
            grown[: self.token_ids_buf.numel()] = self.token_ids_buf
            self.token_ids_buf = grown
            if self._feedback is not None:
                self._feedback.wait_stream(stream)

    def write(self, reqs, tokens, stream: torch.cuda.Stream) -> None:
        """Set ``last_token[req]`` from the host, in ``stream`` order.

        A speculative step commits on the device without the sampler's
        scatter; its collected tokens are written back for a plain step that
        follows.
        """
        with torch.cuda.stream(stream):
            self._fit(reqs)
            index = torch.tensor([r + 1 for r in reqs], dtype=torch.int64, pin_memory=True)
            values = torch.tensor(tokens, dtype=torch.int64, pin_memory=True)
            self.token_ids_buf.index_copy_(
                0, index.to(self.device, non_blocking=True),
                values.to(self.device, non_blocking=True),
            )

    def alloc_future_indices(self, batch_size: int) -> FutureIndices:
        rows, self._rows = self._rows, None
        if rows is None or rows.numel() != batch_size:
            raise RuntimeError("LastTokens.set_rows must name every row of the step")
        return FutureIndices(indices=rows, interval=slice(0, 0), slots=self._row_slots)

    @staticmethod
    def slot_ids(future_indices: FutureIndices) -> list[int]:
        return list(future_indices.slots)

    has_futures = staticmethod(FutureMap.has_futures)
    referenced_slots = staticmethod(FutureMap.referenced_slots)

    def resolve_future(self, input_ids: torch.Tensor) -> None:
        resolve_future_inplace(input_ids, self.token_ids_buf)

    def store_to_map(self, future_indices: FutureIndices, next_token_ids: torch.Tensor) -> None:
        self.token_ids_buf.index_copy_(0, future_indices.indices, next_token_ids)

    def feedback_buffer(self, slot_ids: list[int]) -> torch.Tensor:
        """A step's tokens in row order; ``commit_feedback`` scatters them."""
        return torch.empty((len(slot_ids),), dtype=torch.int64, device=self.device)

    def commit_feedback(self, slot_ids: list[int], tokens: torch.Tensor) -> None:
        """Scatter received tokens by request, on the current stream."""
        index = torch.tensor(slot_ids, dtype=torch.int64, pin_memory=True)
        self.token_ids_buf.index_copy_(0, index.to(self.device, non_blocking=True), tokens)

    def mark_ready(self, slot_ids: list[int], event: torch.cuda.Event) -> None:
        for slot in slot_ids:
            self._ready[slot] = event

    def wait_for_inputs(self, input_ids_cpu, stream) -> bool:
        """Make ``stream`` wait for the feedback of every slot this step reads.

        A slot's producer is the newest launched step with a row of that
        request, so its event is the newest one recorded for the slot.
        """
        slots = self.referenced_slots(input_ids_cpu)
        if not slots:
            return False
        seen = set()
        for slot in slots:
            event = self._ready.get(slot)
            if event is None:
                raise RuntimeError(f"last_token[{slot - 1}] was never received")
            if id(event) not in seen:
                stream.wait_event(event)
                seen.add(id(event))
        return True

    def reset(self) -> None:
        self._rows = None
        self._ready.clear()


class OverlapRuntime:
    """CUDA streams used to overlap scheduling, forward, and D2H copies.

    Input H2D, model forward, and sampling share ``forward_stream``. The input
    buffers are shared across batches, so prep cannot legally begin before the
    previous forward has consumed them; FIFO ordering on one stream expresses
    that dependency without a pair of per-batch CUDA events. The host can still
    prepare and enqueue batch N+1 while batch N is executing.

    ``copy_stream`` handles sampled-token D2H, and ``feedback_stream`` carries
    PP sampled-token broadcasts independently of model execution.
    """

    def __init__(self, device: Union[torch.device, str]):
        self.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.forward_stream = torch.cuda.Stream(device=self.device)
        self.copy_stream = torch.cuda.Stream(device=self.device)
        # PP sampled-token feedback must not sit behind the next model forward.
        # A slot-specific event reconnects the dependency only when a later
        # microbatch actually consumes that future token.
        self.feedback_stream = torch.cuda.Stream(device=self.device)
