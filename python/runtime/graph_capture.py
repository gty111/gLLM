"""The one way this engine records and replays CUDA graphs.

A :class:`GraphRecording` is a sequence of graph segments. A forward whose
operators are all graph-safe is one segment; one with eager breaks
(``runtime.piecewise_cuda_graph``) is several, with the eager calls in between.
:class:`GraphBuckets` holds the recordings of one fixed-batch forward (decode,
MTP verify, a draft chain) by batch size.

Every recording of a runner shares one memory pool, so a graph reuses the
scratch memory of the others instead of keeping its own peak. That is safe
under two rules: all graphs replay on one stream, one after another, and no
value allocated inside a graph is read after that graph (or segment) ends --
what must outlive it is copied into a buffer allocated outside.

Callers capture inside ``torch.cuda.stream(...)`` of the stream they replay on.
"""

import gc
from typing import Callable, Iterable, Optional

import torch
from logger import logger
from tqdm import tqdm

from gllm.distributed.parallel_state import get_local_rank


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


class GraphRecording:
    """CUDA graph segments interleaved with eager callables.

    Used as a context manager around the forward to record. ``pool=None``
    gives every segment a memory pool of its own.
    """

    def __init__(self, pool=None):
        self.pool = pool
        self.segments: list[Callable[[], object]] = []
        self.num_graphs = 0
        self.num_eager_breaks = 0
        self._graph: Optional[torch.cuda.CUDAGraph] = None

    def _begin(self):
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=self.pool)
        self._graph = graph

    def _end(self):
        graph, self._graph = self._graph, None
        graph.capture_end()
        # Do not replay during capture. TP graph segments may contain the
        # repository's registered custom all-reduce, whose cross-rank graph
        # buffers are exchanged only after the outer capture context closes.
        # Replaying here dereferences unregistered peer pointers and can
        # segfault. Adjacent segments are connected through persistent
        # placeholder/boundary buffers, so their values need not be initialized
        # while kernels are merely being recorded.
        self.segments.append(graph.replay)
        self.num_graphs += 1

    def __enter__(self):
        self._begin()
        return self

    def __exit__(self, exc_type, exc, tb):
        # An eager break that failed has already closed its segment.
        if self._graph is not None:
            self._end()

    def add_eager(self, fn: Callable[[], object]) -> None:
        """Break the graph here and call ``fn`` at every replay.

        ``fn`` does not run now: its output buffer is persistent, so the next
        segment can be recorded against it, and running attention over every
        startup bucket would cost O(sequence_length^2).
        """
        self._end()
        self.segments.append(fn)
        self.num_eager_breaks += 1
        self._begin()

    def replay(self):
        for segment in self.segments:
            segment()


class GraphBuckets(dict):
    """Batch size -> :class:`GraphRecording` of one fixed-batch forward."""

    def bucket_for(self, n: int) -> Optional[int]:
        """The smallest captured batch size that holds ``n`` rows."""
        return min((size for size in self if size >= n), default=None)

    def capture(self, size: int, forward: Callable[[], object], pool) -> None:
        # Staging copies and warm-up runs must have finished: a first-use
        # allocation or compilation inside the capture would abort it.
        torch.cuda.synchronize()
        recording = GraphRecording(pool)
        with recording:
            forward()
        self[size] = recording


def capture_sizes_progress(what: str, sizes: list[int]) -> Iterable[int]:
    """Iterate over ``sizes``, announced and with a progress bar on rank 0."""
    if get_local_rank() != 0:
        return sizes
    logger.info("Capturing %s CUDA graphs for sizes: %s", what, sorted(sizes))
    return tqdm(sizes, desc=f"Capturing {what} graphs", ncols=100)


def release_capture_scratch() -> None:
    """Return the allocator's cached blocks. Per bucket this would defeat reuse
    and make startup scale with it, so call it around a whole capture."""
    gc.collect()
    torch.cuda.empty_cache()
