"""Breakable piecewise CUDA graphs for dynamic mixed forwards.

Static model regions are captured into CUDA graph segments. Attention/GDN
modules are eager breaks which consume only the real token prefix and publish
their result into a persistent bucket-sized tensor. The next graph segment
therefore sees a stable address even though the dynamic core ran eagerly.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from logger import logger

from gllm.runtime.graph_capture import GraphRecording, PausedGC


# Producer-written boundary values pay off where the copies are large; small
# buckets (speculative verify) measured faster keeping the publishing copy.
PRODUCER_WRITE_MIN_TOKENS = 1024


class BoundaryBuffers:
    """Persistent storage of the values that cross a segment boundary.

    Buckets replay serially, so they alias buffers sized for the largest one:
    an input per slot, a passthrough per live skip tensor, and two outputs that
    alternate. Nothing that crosses a boundary then lives in the graph pool.
    ``workspaces`` holds layer scratch shared the same way (MoE).
    """

    def __init__(self, token_sizes: list[int]):
        self.token_sizes = tuple(token_sizes)
        self.max_tokens = max(self.token_sizes, default=0)
        self.workspaces: dict = {}
        self._buffers: dict = {}

    def get(self, role: str, slot: int, tail, dtype, device) -> torch.Tensor:
        # Layers of one model may carry different shapes in the same slot
        # (e.g. a GDN gate vs. an attention output gate), so a slot owns one
        # buffer per signature.
        tail = tuple(tail)
        key = (role, slot, tail, dtype, torch.device(device))
        buffer = self._buffers.get(key)
        if buffer is None:
            buffer = torch.zeros((self.max_tokens, *tail), dtype=dtype, device=device)
            self._buffers[key] = buffer
        return buffer


def _publish_boundary(value: torch.Tensor, buffer: torch.Tensor) -> torch.Tensor:
    """Copy ``value`` into ``buffer`` unless its producer wrote it there."""
    if not _same_storage(value, buffer):
        buffer.copy_(value)
    return buffer


def _same_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.data_ptr() == b.data_ptr()
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype == b.dtype
    )


class PiecewiseRuntime:
    """Thread-local layer hook active during warmup/capture."""

    _tls = threading.local()

    def __init__(
        self,
        buffers: BoundaryBuffers,
        bucket: int,
        num_tokens: int,
        *,
        recording: Optional[GraphRecording] = None,
        mixed_graph=None,
    ):
        self.buffers = buffers
        self.bucket = bucket
        self.num_tokens = num_tokens
        # ``None`` while warming up the graph-resident regions.
        self.recording = recording
        self._break_index = 0
        # Fixed-shape step layout (``runtime.mixed_graph``); when set, GDN
        # and attention layers it covers run inside the graph instead of
        # breaking.
        self.mixed_graph = mixed_graph

    @classmethod
    def current(cls) -> Optional["PiecewiseRuntime"]:
        return getattr(cls._tls, "current", None)

    @contextlib.contextmanager
    def activate(self):
        previous = getattr(self._tls, "current", None)
        if previous is not None:
            raise RuntimeError("nested piecewise CUDA graph runtime")
        self._tls.current = self
        try:
            yield self
        finally:
            self._tls.current = previous

    def _buffer(self, role, slot, tail, like) -> torch.Tensor:
        return self.buffers.get(role, slot, tail, like.dtype, like.device)[: self.bucket]

    def input_target(self, slot: int, shape, dtype, device) -> Optional[torch.Tensor]:
        """Persistent storage for input ``slot`` (0 is ``x``, then
        ``inputs``) of the next eager boundary, or ``None`` outside a
        capture. A producer writing there spares the boundary its copy."""
        if self.recording is None or shape[0] != self.bucket:
            return None
        return self.buffers.get("input", slot, shape[1:], dtype, device)[: self.bucket]

    def passthrough_target(self, index: int, like: torch.Tensor) -> Optional[torch.Tensor]:
        """Persistent storage for a value the next boundary passes through.

        A graph-resident producer may write the tensor that will cross the
        next eager boundary as passthrough ``index`` straight into this
        buffer, so the boundary skips its publishing copy. The value must not
        be read after a later producer overwrites the same slot; ``None``
        outside a capture.
        """
        if (
            self.recording is None
            or like.shape[0] != self.bucket
            or self.bucket < PRODUCER_WRITE_MIN_TOKENS
        ):
            return None
        return self._buffer("passthrough", index, like.shape[1:], like)

    def dynamic_tensor(
        self,
        fn: Callable[..., torch.Tensor],
        x,
        *passthrough: torch.Tensor,
        inputs: tuple[torch.Tensor, ...] = (),
        output_shape: Optional[tuple[int, ...]] = None,
        out_fn: Optional[Callable[..., torch.Tensor]] = None,
        return_input: bool = False,
    ):
        """Bridge a dynamic core's inputs, output, and live residuals.

        Additional inputs use separate persistent slots even when their shapes
        match. ``output_shape`` declares the output dimensions after tokens.
        ``out_fn(out, *inputs)`` may write directly into the persistent output.
        ``return_input`` also returns the published ``x`` (after the output),
        valid until the next boundary, so the following segment can read the
        rest of a projection without passing a strided slice through.
        """
        if self.recording is None:
            # Warm only the graph-resident regions without advancing KV/GDN.
            output = (
                x.new_zeros((x.shape[0], *output_shape))
                if output_shape is not None
                else torch.zeros_like(x)
            )
            return _boundary_result(output, x, passthrough, return_input)

        # The graph publishes everything that crosses the boundary into
        # persistent storage: the eager callable then retains no graph-owned
        # tensor, and the shared pool cannot overwrite a residual before the
        # segment after the break reads it.
        boundary_input, *boundary_inputs = (
            _publish_boundary(value, self._buffer("input", slot, value.shape[1:], value))
            for slot, value in enumerate((x, *inputs))
        )
        bridged_passthrough = [
            _publish_boundary(value, self._buffer("passthrough", slot, value.shape[1:], value))
            for slot, value in enumerate(passthrough)
        ]
        # Adjacent boundaries use different buffers; boundary i+2 may safely
        # reuse boundary i's storage because graph i+1 and its eager call are
        # ordered on the same replay stream. This bounds persistent eager
        # activations at two max-token buffers regardless of layer count.
        output = self._buffer(
            "output", self._break_index % 2,
            x.shape[1:] if output_shape is None else output_shape, x,
        )
        self._break_index += 1

        def eager_call():
            n = self.num_tokens
            args = (boundary_input[:n], *(value[:n] for value in boundary_inputs))
            value = fn(*args) if out_fn is None else out_fn(output[:n], *args)
            if value.shape != output[:n].shape:
                raise RuntimeError(
                    "piecewise eager boundary output signature changed: "
                    f"input={tuple(boundary_input[:n].shape)}, "
                    f"output={tuple(value.shape)}"
                )
            if out_fn is None:
                output[:n].copy_(value)
            elif not _same_storage(value, output[:n]):
                raise RuntimeError("piecewise out_fn must return its output buffer")
            if n < self.bucket:
                output[n:].zero_()

        self.recording.add_eager(eager_call)
        return _boundary_result(output, boundary_input, bridged_passthrough, return_input)


def _boundary_result(output, x, passthrough, return_input):
    head = (output, x) if return_input else (output,)
    if len(head) == 1 and not passthrough:
        return output
    return (*head, *passthrough)


def project_into_boundary(linear, x: torch.Tensor, slot: int) -> torch.Tensor:
    """``linear(x)``, written into input ``slot`` of the next boundary when
    capturing and the layer is a plain local GEMM, so the boundary does not
    copy the projection."""
    runtime = PiecewiseRuntime.current()
    if (
        runtime is None
        or getattr(linear, "quant_method", None) is not torch.nn.functional.linear
        or getattr(linear, "bias", None) is not None
        or getattr(linear, "gather_output", False)
        or getattr(linear, "return_bias", False)
        or x.dim() != 2
    ):
        return linear(x)
    weight = linear.weight
    target = runtime.input_target(slot, (x.shape[0], weight.shape[0]), x.dtype, x.device)
    if target is None or weight.dtype != x.dtype:
        return linear(x)
    return torch.mm(x, weight.t(), out=target)


def piecewise_dynamic_tensor(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x,
    *passthrough: torch.Tensor,
    inputs: tuple[torch.Tensor, ...] = (),
    output_shape: Optional[tuple[int, ...]] = None,
    out_fn: Optional[Callable[..., torch.Tensor]] = None,
    return_input: bool = False,
):
    """Layer-side hook; eager outside a piecewise capture."""
    runtime = PiecewiseRuntime.current()
    if runtime is None:
        return _boundary_result(fn(x, *inputs), x, passthrough, return_input)
    return runtime.dynamic_tensor(
        fn,
        x,
        *passthrough,
        inputs=inputs,
        output_shape=output_shape,
        out_fn=out_fn,
        return_input=return_input,
    )


@dataclass
class _PiecewiseGraph:
    bucket: int
    inputs: tuple[torch.Tensor, ...]
    runtime: PiecewiseRuntime
    recording: GraphRecording
    # Empty for a forward that only writes cache state.
    outputs: tuple[torch.Tensor, ...]

    def rows(self, n: int):
        """The first ``n`` rows of the output, as the model returns it."""
        rows = tuple(output[:n] for output in self.outputs)
        return rows[0] if len(rows) == 1 else rows or None


class PiecewiseGraphRunner:
    """Breakable graphs dispatched with the model runner's fixed buckets.

    A geometric ``capture_sizes`` table supplies the smallest captured size
    which can contain the real batch. All buckets are captured during model
    initialization; request-time execution is replay-only, with eager fallback
    if initialization did not produce a graph for a bucket.

    The model is called as ``model(input_data, *inputs)`` with one row per
    token in each input: the embeddings, or the hidden states and residual a
    pipeline stage receives. It returns one tensor, or the pair the next stage
    reads.

    A forward that runs right after another runner's, on the same batch (the
    draft head's KV refresh after the target), can follow it with
    :meth:`follow`: it then shares that runner's buckets, graph pool, step
    layout and boundary buffers, and reads the other runner's output in place.
    """

    def __init__(
        self,
        model: Callable,
        capture_sizes: list[int],
    ):
        self.model = model
        self.capture_sizes = sorted(
            {int(size) for size in capture_sizes if int(size) > 0}
        )
        self.size_to_graph: dict[int, _PiecewiseGraph] = {}
        # Shared with every other graph of the runner once capture starts
        # (see ``runtime.graph_capture``).
        self.pool = None
        # One maximum-size buffer per model input and per output, which every
        # bucket aliases.
        self.static_inputs: tuple[torch.Tensor, ...] = ()
        self.static_outputs: tuple[torch.Tensor, ...] = ()
        self.buffers = BoundaryBuffers(self.capture_sizes)
        # ``MixedGraphLayout`` when GDN/attention cores are captured; a step
        # it cannot describe runs eagerly.
        self.mixed_graph = None

    @classmethod
    def follow(cls, leader: "PiecewiseGraphRunner", model: Callable) -> "PiecewiseGraphRunner":
        """A runner for ``model(input_data, leader_output)``, replayed after
        ``leader`` on the same stream.

        Serialized replay is what makes the sharing safe: every value crossing
        a segment of either runner lives in the shared external buffers, never
        in the pool, and is dead once its consumer ran. Call after the leader
        captured its first bucket, so its output buffer exists.
        """
        if not leader.static_outputs:
            raise RuntimeError("follow() needs a leader with a captured bucket")
        runner = cls(model, leader.capture_sizes)
        runner.pool = leader.pool
        runner.mixed_graph = leader.mixed_graph
        runner.buffers = leader.buffers
        runner.static_inputs = leader.static_outputs
        return runner

    @staticmethod
    def build_capture_sizes(max_capture_size: int) -> list[int]:
        """Build CUDA Graph token buckets up to the full token budget.

        Keep fine-grained buckets where padding is most visible: exact tiny
        sizes, stride 8 below 256, stride 16 through 512, then four buckets per
        power-of-two interval. This is the original piecewise bucket policy;
        startup/memory optimizations must not trade away its steady-state
        padding efficiency.
        """
        max_capture_size = int(max_capture_size)
        if max_capture_size <= 0:
            return []
        sizes = [size for size in (1, 2, 4) if size <= max_capture_size]
        if max_capture_size >= 8:
            sizes.extend(range(8, min(max_capture_size + 1, 256), 8))
        dense_max = min(max_capture_size, 512)
        if dense_max >= 256:
            sizes.extend(range(256, dense_max + 1, 16))
        interval_start = 512
        while max_capture_size > interval_start:
            interval_end = min(max_capture_size, interval_start * 2)
            step = interval_start // 4
            sizes.extend(
                range(interval_start + step, interval_end + 1, step)
            )
            if sizes[-1] != interval_end:
                sizes.append(interval_end)
            interval_start *= 2
        return sorted(set(sizes))

    def bucket_for(self, num_tokens: int) -> Optional[int]:
        return next(
            (size for size in self.capture_sizes if size >= num_tokens), None
        )

    def can_run(self, num_tokens: int) -> bool:
        return self.bucket_for(num_tokens) is not None

    def fits(self, steps) -> bool:
        """Whether one captured bucket holds each of ``steps``, given as
        ``(tokens, decode rows, prefill rows)``, so that :meth:`run` takes it
        with that bucket."""
        bucket = self.bucket_for(max(tokens for tokens, _, _ in steps))
        if bucket not in self.size_to_graph:
            return False
        layout = self.mixed_graph
        # ``prepare`` leaves a batch of one-token prompts to the eager path.
        return layout is None or all(
            (decodes or tokens > prefills) and layout.fits(bucket, tokens, decodes, prefills)
            for tokens, decodes, prefills in steps
        )

    def _static_like(self, value: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            (self.capture_sizes[-1], *value.shape[1:]), dtype=value.dtype, device=value.device
        )

    @torch.inference_mode()
    def capture_bucket(self, input_data, *inputs: torch.Tensor):
        n = int(inputs[0].shape[0])
        bucket = self.bucket_for(n)
        if bucket is None:
            return None
        if n != bucket:
            raise ValueError(
                f"initial piecewise capture needs an exact bucket, got {n}->{bucket}"
            )
        if bucket in self.size_to_graph:
            return self.size_to_graph[bucket].rows(n)

        if not self.static_inputs:
            self.static_inputs = tuple(self._static_like(value) for value in inputs)
        elif [_signature(value) for value in self.static_inputs] != [
            _signature(value) for value in inputs
        ]:
            raise RuntimeError("piecewise model input signature changed")
        static_inputs = tuple(value[:bucket] for value in self.static_inputs)
        _publish(static_inputs, inputs, n)
        if self.mixed_graph is not None and not self.mixed_graph.prepare(
            input_data, bucket, capture=True
        ):
            raise RuntimeError(f"piecewise capture request does not fit bucket {bucket}")

        def runtime(recording=None):
            return PiecewiseRuntime(
                self.buffers, bucket, n, recording=recording, mixed_graph=self.mixed_graph
            )

        # Shape/JIT warmup without touching attention or recurrent state.
        with runtime().activate():
            self.model(input_data, *static_inputs)
        torch.cuda.synchronize()
        _publish(static_inputs, inputs, n)

        recording = GraphRecording(self.pool)
        active = runtime(recording)
        with PausedGC(), active.activate(), recording:
            outputs = self.model(input_data, *static_inputs)
            if not isinstance(outputs, tuple):
                outputs = () if outputs is None else (outputs,)
            if not self.static_outputs:
                self.static_outputs = tuple(self._static_like(value) for value in outputs)
            static_outputs = tuple(value[:bucket] for value in self.static_outputs)
            for static_output, output in zip(static_outputs, outputs, strict=True):
                static_output.copy_(output)

        graph = _PiecewiseGraph(bucket, static_inputs, active, recording, static_outputs)
        self.size_to_graph[bucket] = graph
        logger.debug(
            "Captured piecewise CUDA graph: token_bucket=%d real_tokens=%d "
            "graph_segments=%d eager_breaks=%d",
            bucket,
            n,
            recording.num_graphs,
            recording.num_eager_breaks,
        )
        return graph.rows(n)

    @torch.inference_mode()
    def run(self, input_data, *inputs: torch.Tensor, bucket: Optional[int] = None):
        """Replay ``bucket``, by default the smallest holding ``inputs``;
        ``None`` means the caller must run eagerly. A forward without output
        returns ``True``."""
        n = int(inputs[0].shape[0])
        if bucket is None:
            bucket = self.bucket_for(n)
        if bucket is None:
            return None
        graph = self.size_to_graph.get(bucket)
        if graph is None:
            # All configured buckets are captured during model initialization.
            # A miss is a safe eager fallback, never an online capture.
            return None
        if self.mixed_graph is not None and not self.mixed_graph.prepare(input_data, bucket):
            return None
        graph.runtime.num_tokens = n
        _publish(graph.inputs, inputs, n)
        if n < bucket:
            # Segments may store K/V for every bucket row; a negative slot
            # makes the cache write skip the padding rows.
            slots = getattr(input_data, "slot_mapping", None)
            if slots is not None:
                slots[n:bucket].fill_(-1)
            if self.mixed_graph is not None and self.mixed_graph.sequences:
                # Padding tokens sit at position 0: they complete no
                # compressed block and see no context.
                input_data.positions[n:bucket].zero_()
                mrope = getattr(input_data, "mrope_positions", None)
                if mrope is not None:
                    mrope[:, n:bucket].zero_()
        graph.recording.replay()
        return graph.rows(n) if graph.outputs else True


def _signature(value: torch.Tensor):
    return value.shape[1:], value.dtype, value.device


def _publish(static_inputs, inputs, n: int) -> None:
    """Copy the real rows into the bucket inputs and zero their padding; a
    follower already reading its leader's output in place copies nothing."""
    for static_input, value in zip(static_inputs, inputs, strict=True):
        if value.data_ptr() == static_input.data_ptr():
            continue
        static_input[:n].copy_(value)
        if n < static_input.shape[0]:
            static_input[n:].zero_()
