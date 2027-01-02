"""What lets a step launch before the previous one ends: the tokens of steps in
flight, on the device, and the CUDA streams."""

from typing import List, NamedTuple, Optional, Union

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _resolve_future_kernel(ids_ptr, buf_ptr, n, BLOCK: tl.constexpr):
    """In-place substitution of placeholders by the sampled tokens they name.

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


class StepOutput(NamedTuple):
    """Where a launched step's output will be."""

    # A plain step, or one of a pipeline: the event after which host slot
    # ``buf_idx`` holds it, and how many top alternatives its logprobs have
    # (``None`` without any).
    done: Optional[torch.cuda.Event] = None
    buf_idx: Optional[int] = None
    lp_k: Optional[int] = None
    # A speculative step within one stage: its ``MtpAsyncCompletion``.
    completion: Optional[object] = None


class StepRows(NamedTuple):
    """The entries of :class:`LastTokens` a step's rows sample into."""

    # In row order; the host's copy spares reading the device's back.
    slots: List[int]
    device: torch.Tensor


class LastTokens:
    """Each request's newest sampled token, on the device, indexed by ``req``.

    The engine core names a decode row's first input as ``last_token[req]``
    instead of a token value. The runner stages that input as ``-(req + 1)``,
    the forward resolves it from this array, and the sampler scatters every
    row's sample back into it by the step's ``req`` column. Producer and
    consumer run on the forward stream, so stream order is the only
    synchronization.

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
        self._rows: Optional[StepRows] = None
        # Slot -> the feedback event after which it holds its newest token.
        self._ready: dict = {}

    def set_rows(self, reqs, slots: torch.Tensor, stream: torch.cuda.Stream) -> None:
        """Name the request of each row of the step about to launch; ``slots``
        are its entries (``req + 1``) on the device."""
        with torch.cuda.stream(stream):
            self._fit(reqs)
        self._rows = StepRows([r + 1 for r in reqs], slots)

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

    def scatter(self, reqs, tokens: torch.Tensor, stream: torch.cuda.Stream) -> None:
        """Set ``last_token[req]`` from device ``tokens``, in ``stream``
        order: a speculative step's last committed token of each row, for a
        plain step that follows it."""
        with torch.cuda.stream(stream):
            self._fit(reqs)
            index = torch.tensor([r + 1 for r in reqs], dtype=torch.int64, pin_memory=True)
            self.token_ids_buf.index_copy_(
                0, index.to(self.device, non_blocking=True), tokens[: len(reqs)].to(torch.int64))

    def take_rows(self, batch_size: int) -> StepRows:
        """The rows named for the step being launched."""
        rows, self._rows = self._rows, None
        if rows is None or len(rows.slots) != batch_size:
            raise RuntimeError("LastTokens.set_rows must name every row of the step")
        return rows

    @staticmethod
    def has_placeholders(input_ids_cpu: torch.Tensor) -> bool:
        """Whether a step's pinned host ids name tokens of this array."""
        return bool(np.any(input_ids_cpu.numpy() < 0))

    def resolve(self, input_ids: torch.Tensor) -> None:
        resolve_future_inplace(input_ids, self.token_ids_buf)

    def store(self, rows: StepRows, tokens: torch.Tensor) -> None:
        """Set each row's entry to its sampled token."""
        self.token_ids_buf.index_copy_(0, rows.device, tokens)

    def store_received(self, rows: StepRows, tokens: torch.Tensor) -> None:
        """:meth:`store` tokens the last stage sent, on the current stream."""
        index = torch.tensor(rows.slots, dtype=torch.int64, pin_memory=True)
        self.token_ids_buf.index_copy_(0, index.to(self.device, non_blocking=True), tokens)

    def mark_ready(self, slot_ids: list[int], event: torch.cuda.Event) -> None:
        for slot in slot_ids:
            self._ready[slot] = event

    def wait_for_inputs(self, input_ids_cpu, stream) -> bool:
        """Make ``stream`` wait for the feedback of every slot this step reads.

        A slot's producer is the newest launched step with a row of that
        request, so its event is the newest one recorded for the slot.
        """
        ids = input_ids_cpu.numpy()
        slots = np.unique(-ids[ids < 0]).tolist()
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
