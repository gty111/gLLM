"""Breakable piecewise CUDA graphs for dynamic mixed forwards.

Static model regions are captured into CUDA graph segments. Attention/GDN
modules are eager breaks which consume only the real token prefix and publish
their result into a persistent bucket-sized tensor. The next graph segment
therefore sees a stable address even though the dynamic core ran eagerly.
"""

from __future__ import annotations

import contextlib
import gc
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from logger import logger


class PausedGC:
    """Keep the garbage collector from running on its own while graphs are
    captured. A collection may free CUDA objects in reference cycles (an old
    graph, a tensor with pending events), and the CUDA calls that takes
    invalidate the capture under way, at a random point."""

    def __enter__(self):
        self._enabled = gc.isenabled()
        gc.disable()

    def __exit__(self, *exc):
        if self._enabled:
            gc.enable()


class PiecewiseCapture:
    """A sequence of CUDA graphs interleaved with eager callables."""

    def __init__(self, graph_pool: list | None = None):
        # All piecewise graphs may use one pool when replay is serialized on
        # one stream and no graph-owned tensor is live across a segment. The
        # runner enforces the latter by copying every eager input, passthrough,
        # and final output into persistent external buffers. This is the same
        # lifetime rule used by vLLM's global CUDA graph pool: alternative
        # bucket graphs may then reuse scratch addresses without retaining the
        # sum of every bucket's peak activation footprint.
        self.graph_pool = graph_pool if graph_pool is not None else []
        self.segments: list[Callable[[], object]] = []
        self.num_graphs = 0
        self.num_eager_breaks = 0
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._capturing = False

    def _begin(self):
        graph = torch.cuda.CUDAGraph()
        pool = self.graph_pool[0] if self.graph_pool else None
        graph.capture_begin(pool=pool)
        self._graph = graph
        self._capturing = True

    def _end(self):
        if not self._capturing:
            return
        assert self._graph is not None
        self._graph.capture_end()
        if not self.graph_pool:
            self.graph_pool.append(self._graph.pool())
        # Do not replay during capture. TP graph segments may contain the
        # repository's registered custom all-reduce, whose cross-rank graph
        # buffers are exchanged only after the outer capture context closes.
        # Replaying here dereferences unregistered peer pointers and can
        # segfault. Adjacent segments are connected through persistent
        # placeholder/boundary buffers, so their values need not be initialized
        # while kernels are merely being recorded.
        self.segments.append(self._graph.replay)
        self.num_graphs += 1
        self._graph = None
        self._capturing = False

    def __enter__(self):
        self._begin()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._end()

    def add_eager(
        self,
        fn: Callable[[], object],
        *,
        capture_result: object | None = None,
    ):
        self._end()
        # Attention/SSM is intentionally not executed while graphs are being
        # captured. Its output shape matches the hidden-state input, so the
        # runtime can supply a persistent zero buffer to connect the adjacent
        # static segments. The callable itself remains in the replay sequence
        # and executes with real metadata and the real token count at runtime.
        # This avoids an O(sequence_length^2) prefill attention pass for every
        # startup bucket.
        result = fn() if capture_result is None else capture_result
        self.segments.append(fn)
        self.num_eager_breaks += 1
        self._begin()
        return result

    def replay(self):
        for segment in self.segments:
            segment()


# Producer-written boundary values pay off where the copies are large; small
# buckets (speculative verify) measured faster keeping the publishing copy.
PRODUCER_WRITE_MIN_TOKENS = 1024


class PiecewiseRuntime:
    """Thread-local layer hook active during warmup/capture."""

    _tls = threading.local()

    def __init__(
        self,
        bucket: int,
        num_tokens: int,
        *,
        warmup: bool = False,
        workspace_tokens: Optional[int] = None,
        workspace_token_sizes: Optional[list[int]] = None,
        break_buffers: Optional[list[torch.Tensor]] = None,
        break_input_buffers: Optional[list[torch.Tensor]] = None,
        passthrough_buffers: Optional[list[torch.Tensor]] = None,
        workspaces: Optional[dict] = None,
        mixed_graph=None,
    ):
        self.bucket = bucket
        self.num_tokens = num_tokens
        self.warmup = warmup
        self.workspace_tokens = int(workspace_tokens or bucket)
        self.workspace_token_sizes = tuple(
            int(size) for size in (workspace_token_sizes or [self.workspace_tokens])
        )
        self.capture: Optional[PiecewiseCapture] = None
        self.break_buffers = break_buffers if break_buffers is not None else []
        self.break_input_buffers = (
            break_input_buffers if break_input_buffers is not None else []
        )
        self.passthrough_buffers = (
            passthrough_buffers if passthrough_buffers is not None else []
        )
        self.workspaces = workspaces if workspaces is not None else {}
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

    def _passthrough_buffer(self, index: int, value: torch.Tensor) -> torch.Tensor:
        # Layers of one model may carry different passthrough shapes in the
        # same slot (e.g. a GDN gate vs. an attention output gate), so a slot
        # owns one buffer per signature.
        shape = (self.workspace_tokens, *value.shape[1:])
        buffer = next(
            (
                buffer
                for buffer in self.passthrough_buffers
                if buffer.shape == shape
                and buffer.dtype == value.dtype
                and buffer.device == value.device
                and getattr(buffer, "_piecewise_passthrough_slot", 0) == index
            ),
            None,
        )
        if buffer is None:
            buffer = torch.zeros(shape, dtype=value.dtype, device=value.device)
            buffer._piecewise_passthrough_slot = index
            self.passthrough_buffers.append(buffer)
        return buffer[: self.bucket]

    def _input_buffer(self, slot, tail, dtype, device) -> torch.Tensor:
        shape = (self.workspace_tokens, *tail)
        buffer = next(
            (
                buffer
                for buffer in self.break_input_buffers
                if buffer.shape == shape
                and buffer.dtype == dtype
                and buffer.device == device
                and getattr(buffer, "_piecewise_input_slot", 0) == slot
            ),
            None,
        )
        if buffer is None:
            buffer = torch.zeros(shape, dtype=dtype, device=device)
            buffer._piecewise_input_slot = slot
            self.break_input_buffers.append(buffer)
        return buffer[: self.bucket]

    def input_target(self, slot: int, shape, dtype, device) -> Optional[torch.Tensor]:
        """Persistent storage for input ``slot`` (0 is ``x``, then
        ``inputs``) of the next eager boundary, or ``None`` outside a
        capture. A producer writing there spares the boundary its copy."""
        if self.warmup or self.capture is None or shape[0] != self.bucket:
            return None
        return self._input_buffer(slot, tuple(shape[1:]), dtype, device)

    def passthrough_target(self, index: int, like: torch.Tensor) -> Optional[torch.Tensor]:
        """Persistent storage for a value the next boundary passes through.

        A graph-resident producer may write the tensor that will cross the
        next eager boundary as passthrough ``index`` straight into this
        buffer, so the boundary skips its publishing copy. The value must not
        be read after a later producer overwrites the same slot; ``None``
        outside a capture.
        """
        if (
            self.warmup
            or self.capture is None
            or like.shape[0] != self.bucket
            or self.bucket < PRODUCER_WRITE_MIN_TOKENS
        ):
            return None
        return self._passthrough_buffer(index, like)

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
        if self.warmup:
            # Warm only the graph-resident regions without advancing KV/GDN.
            output = (
                x.new_zeros((x.shape[0], *output_shape))
                if output_shape is not None
                else torch.zeros_like(x)
            )
            return _boundary_result(output, x, passthrough, return_input)
        if self.capture is None:
            output = fn(
                x[: self.num_tokens], *(value[: self.num_tokens] for value in inputs)
            )
            return _boundary_result(output, x, passthrough, return_input)

        break_index = self._break_index
        self._break_index += 1

        def bridge_input(value, slot):
            bridged = self._input_buffer(slot, value.shape[1:], value.dtype, value.device)
            # A producer that wrote into :meth:`input_target` already
            # published the value.
            if not (
                value.data_ptr() == bridged.data_ptr()
                and value.shape == bridged.shape
                and value.stride() == bridged.stride()
            ):
                bridged.copy_(value)
            return bridged

        boundary_input = bridge_input(x, 0)
        boundary_inputs = tuple(
            bridge_input(value, index + 1) for index, value in enumerate(inputs)
        )
        # Make the graph publish its boundary into one persistent address.
        # The eager callable then no longer retains the graph-owned ``x``
        # tensor. Segments sharing this bucket's CUDA graph pool can therefore
        # recycle internal activations instead of keeping one live output per
        # layer and token bucket.

        bridged_passthrough = []
        for index, value in enumerate(passthrough):
            bridged = self._passthrough_buffer(index, value)
            # Residual/skip tensors bypass the eager operator but remain live
            # in the following graph segment. Publish them just like the
            # dynamic operator input so a shared graph pool cannot overwrite
            # their storage before the consumer runs. A producer that wrote
            # into :meth:`passthrough_target` already published it.
            if not (
                value.data_ptr() == bridged.data_ptr()
                and value.shape == bridged.shape
                and value.stride() == bridged.stride()
            ):
                bridged.copy_(value)
            bridged_passthrough.append(bridged)

        # Adjacent boundaries use different buffers; boundary i+2 may safely
        # reuse boundary i's storage because graph i+1 and its eager call are
        # ordered on the same replay stream. This bounds persistent eager
        # activations at two max-token buffers regardless of layer count.
        buffer_slot = break_index % 2
        expected_shape = (
            self.workspace_tokens,
            *(x.shape[1:] if output_shape is None else output_shape),
        )
        output_buffer = next(
            (
                buffer
                for buffer in self.break_buffers
                if buffer.shape == expected_shape
                and buffer.dtype == x.dtype
                and buffer.device == x.device
                and buffer._piecewise_buffer_slot == buffer_slot
            ),
            None,
        )
        if output_buffer is None:
            output_buffer = torch.zeros(expected_shape, dtype=x.dtype, device=x.device)
            output_buffer._piecewise_buffer_slot = buffer_slot
            self.break_buffers.append(output_buffer)
        output = output_buffer[: self.bucket]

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
            elif (
                value.data_ptr() != output.data_ptr()
                or value.stride() != output[:n].stride()
                or value.dtype != output.dtype
            ):
                raise RuntimeError("piecewise out_fn must return its output buffer")
            if n < self.bucket:
                output[n:].zero_()
            return output

        output = self.capture.add_eager(
            eager_call,
            capture_result=output,
        )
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
    capture: PiecewiseCapture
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
        self.graph_pool: list = []
        # Buckets replay serially, so they can safely alias one maximum-size
        # buffer per model input, one boundary input, two ping-pong eager
        # outputs, one passthrough per live skip tensor, and one buffer per
        # final output. Since those
        # buffers externalize every value that crosses a segment boundary, all
        # buckets can share one graph scratch pool under serialized replay.
        self.static_inputs: tuple[torch.Tensor, ...] = ()
        self.break_buffers: list[torch.Tensor] = []
        self.break_input_buffers: list[torch.Tensor] = []
        self.passthrough_buffers: list[torch.Tensor] = []
        self.static_outputs: tuple[torch.Tensor, ...] = ()
        self.workspaces: dict = {}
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
        runner.graph_pool = leader.graph_pool
        runner.mixed_graph = leader.mixed_graph
        runner.break_buffers = leader.break_buffers
        runner.break_input_buffers = leader.break_input_buffers
        runner.passthrough_buffers = leader.passthrough_buffers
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

        # Shape/JIT warmup without touching attention or recurrent state.
        warmup = PiecewiseRuntime(
            bucket,
            n,
            warmup=True,
            workspace_tokens=self.capture_sizes[-1],
            workspace_token_sizes=self.capture_sizes,
            break_buffers=self.break_buffers,
            break_input_buffers=self.break_input_buffers,
            passthrough_buffers=self.passthrough_buffers,
            workspaces=self.workspaces,
            mixed_graph=self.mixed_graph,
        )
        with warmup.activate():
            self.model(input_data, *static_inputs)
        torch.cuda.synchronize()
        _publish(static_inputs, inputs, n)

        runtime = PiecewiseRuntime(
            bucket,
            n,
            workspace_tokens=self.capture_sizes[-1],
            workspace_token_sizes=self.capture_sizes,
            break_buffers=self.break_buffers,
            break_input_buffers=self.break_input_buffers,
            passthrough_buffers=self.passthrough_buffers,
            workspaces=self.workspaces,
            mixed_graph=self.mixed_graph,
        )
        capture = PiecewiseCapture(graph_pool=self.graph_pool)
        runtime.capture = capture
        with PausedGC(), runtime.activate(), capture:
            outputs = self.model(input_data, *static_inputs)
            if not isinstance(outputs, tuple):
                outputs = () if outputs is None else (outputs,)
            if not self.static_outputs:
                self.static_outputs = tuple(self._static_like(value) for value in outputs)
            static_outputs = tuple(value[:bucket] for value in self.static_outputs)
            for static_output, output in zip(static_outputs, outputs, strict=True):
                static_output.copy_(output)

        graph = _PiecewiseGraph(bucket, static_inputs, runtime, capture, static_outputs)
        self.size_to_graph[bucket] = graph
        logger.debug(
            "Captured piecewise CUDA graph: token_bucket=%d real_tokens=%d "
            "graph_segments=%d eager_breaks=%d",
            bucket,
            n,
            capture.num_graphs,
            capture.num_eager_breaks,
        )
        return graph.rows(n)

    @torch.inference_mode()
    def run(self, input_data, *inputs: torch.Tensor):
        """Replay the bucket holding ``inputs``; ``None`` means the caller must
        run eagerly. A forward without output returns ``True``."""
        n = int(inputs[0].shape[0])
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
        graph.capture.replay()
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
