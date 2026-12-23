"""Cross-request pipelined encoder: ViT -> staging -> NIXL, overlapped.

The encoder service preprocesses every item (the server's own media
processing) and hands this worker the vision tower's inputs. Items run at the
granularity of *segments* -- a run of whole temporal groups of a video, or a
whole image -- so a long video streams its rows to the LM while later
segments are still encoding:

    main thread    commands in, every NIXL call (posting writes, polling
                   completions, in-order notifications)
    GPU thread     pops the highest-priority segment of *any* item, runs the
                   ViT and stages the rows in pages of a registered send buffer

Segments of one item are encoded in order; the LM is notified of each item's
landed rows as a growing prefix (``embp`` partial notifs, then the final
``emb`` notif), which is what its in-order prefill gate needs. Scheduling is
FCFS by item arrival, then segment order.
"""

from __future__ import annotations

import heapq
import itertools
import queue
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
from logger import logger

from gllm._engine_core import MediaStaging
from gllm.disagg.paging import num_pages, row_index


class PagedStaging:
    """Paged staging rows over the registered send buffer.

    The buffer's row pages are the engine core's media staging
    (``MediaStaging``): an item or segment takes any free pages (no
    contiguous run, no fragmentation), and a finished item stays cached by
    content in its pages until they are wanted, least recently sent first,
    so a repeated item is sent again without encoding or copying it. An
    allocation that finds too few pages free first takes back the pages
    kept for items still encoding (they then go uncached), then blocks
    until enough are free, which also back-pressures the GPU stage when the
    transport (or the LM's page supply) falls behind.
    """

    def __init__(self, backing: torch.Tensor, dtype: torch.dtype, feat_dim: int,
                 rows_per_page: int):
        self.row_bytes = feat_dim * torch.empty((), dtype=dtype).element_size()
        page_bytes = rows_per_page * self.row_bytes
        if backing.numel() % page_bytes:
            raise ValueError("staging rows must pack pages exactly")
        self.rows_per_page = rows_per_page
        self.num_pages = backing.numel() // page_bytes
        self.capacity = self.num_pages * rows_per_page
        self.pages = MediaStaging(self.num_pages)
        # Page ``p`` holds flat rows ``[p * rows_per_page, (p + 1) * rows_per_page)``.
        self.rows = backing.view(dtype).view(-1, feat_dim)
        self._cv = threading.Condition()
        # Each cached item's segments: ``(pages, (lo, hi))``.
        self._layouts: Dict[int, List[Tuple[List[int], Tuple[int, int]]]] = {}
        # Items still encoding whose written segments' pages are kept.
        self._partial: Dict[int, "WorkItem"] = {}

    def alloc(self, rows: int) -> List[int]:
        if rows > self.capacity:
            raise ValueError(f"{rows} rows exceed staging capacity {self.capacity}")
        n = num_pages(rows, self.rows_per_page)
        with self._cv:
            while True:
                pages = self.pages.alloc(n)
                if pages is not None:
                    return pages
                if self._partial:
                    for w in list(self._partial.values()):
                        self._discard(w)
                    continue
                self._cv.wait()

    def free(self, pages: List[int]) -> None:
        with self._cv:
            self.pages.free(pages)
            self._cv.notify_all()

    def lookup(self, key: int) -> Optional[Tuple[int, List[Tuple[List[int], Tuple[int, int]]]]]:
        """The cached item with content ``key`` and its segments, held once
        per segment (each sent segment releases one)."""
        with self._cv:
            hit = self.pages.lookup(key)
            if hit is None:
                return None
            item = hit[0]
            segments = self._layouts[item]
            for _ in segments[1:]:
                self.pages.hold(item)
            return item, segments

    def release(self, item: int) -> None:
        with self._cv:
            self.pages.release(item)
            self._cv.notify_all()

    def keep(self, w: "WorkItem", seg: int, pages: List[int]) -> None:
        """Segment ``seg`` of freshly encoded ``w`` was sent: keep its pages,
        and cache the item once every segment was."""
        with self._cv:
            if w.kept is None or w.failed:
                self.pages.free(pages)
                self._discard(w)
                self._cv.notify_all()
                return
            w.kept[seg] = pages
            if len(w.kept) < w.num_segments:
                self._partial[id(w)] = w
                return
            self._partial.pop(id(w), None)
            segments = [(w.kept[i], w.seg_rows[i]) for i in range(w.num_segments)]
            w.kept = None
            item = self.pages.cache(w.key, [p for pages, _ in segments for p in pages])
            if item is not None:
                self._layouts[item] = segments
            self._cv.notify_all()

    def drop(self, w: "WorkItem", pages: List[int]) -> None:
        """A staged segment of ``w`` that will not be sent."""
        if w.cached is not None:
            self.release(w.cached)
            return
        with self._cv:
            self.pages.free(pages)
            self._discard(w)
            self._cv.notify_all()

    def discard(self, w: "WorkItem") -> None:
        """``w`` will not be cached: free the pages kept for it."""
        with self._cv:
            self._discard(w)
            self._cv.notify_all()

    def _discard(self, w: "WorkItem") -> None:
        self._partial.pop(id(w), None)
        kept, w.kept = w.kept, None
        for pages in (kept or {}).values():
            self.pages.free(pages)

    def row_index(self, pages: List[int], rows: int) -> torch.Tensor:
        """Flat row ids of rows ``[0, rows)`` staged in ``pages``."""
        page, off = row_index(pages, rows, self.rows_per_page)
        return torch.tensor(page) * self.rows_per_page + torch.tensor(off)

    @property
    def free_rows(self) -> int:
        """Rows free or held only by cached items."""
        with self._cv:
            free, cached = self.pages.counts()
            return (free + cached) * self.rows_per_page


class _PriorityQueue:
    """Blocking min-heap keyed by ``(priority, tiebreak)``."""

    def __init__(self):
        self._heap: list = []
        self._cv = threading.Condition()
        self._count = itertools.count()
        self._closed = False

    def put(self, priority, item) -> None:
        with self._cv:
            heapq.heappush(self._heap, (priority, next(self._count), item))
            self._cv.notify()

    def get(self):
        """Highest-priority item, or ``None`` once closed and drained."""
        with self._cv:
            while not self._heap and not self._closed:
                self._cv.wait()
            if not self._heap:
                return None
            return heapq.heappop(self._heap)[2]

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()


@dataclass
class WorkItem:
    """One EncoderJob flowing through the pipeline."""

    order: int  # arrival order (FCFS priority)
    job: object  # EncoderJob
    num_tokens: int
    # The core's key for the item's content (``None``: not cached).
    key: Optional[int]
    # The ViT inputs of each segment (views of shared memory until encoded).
    segments: List[Optional[dict]] = field(default_factory=list)
    # A cache hit: the staged item sent from its pages, one per segment.
    cached: Optional[int] = None
    cached_pages: List[List[int]] = field(default_factory=list)
    # Sent segments' pages kept to cache the item (``None``: not cached).
    kept: Optional[Dict[int, List[int]]] = None
    seg_rows: List[Tuple[int, int]] = field(default_factory=list)  # embedding rows
    seg_done: List[bool] = field(default_factory=list)
    notified_rows: int = 0
    failed: bool = False
    t_arrive: float = 0.0
    # Called once the GPU stage no longer reads ``segments`` (shared memory).
    on_consumed: Optional[Callable[[], None]] = None

    @property
    def num_segments(self) -> int:
        return len(self.seg_rows)

    def priority(self, seg: int) -> Tuple[int, int]:
        return (self.order, seg)

    def done_prefix_rows(self) -> int:
        """Rows covered by the leading run of finished segments."""
        rows = 0
        for done, (_, hi) in zip(self.seg_done, self.seg_rows):
            if not done:
                break
            rows = hi
        return rows


_GRIDS = {"pixel_values": "image_grid_thw", "pixel_values_videos": "video_grid_thw"}


def split_segments(mm_input: dict, merge: int, max_segments: int,
                   max_rows: int) -> Tuple[List[dict], List[Tuple[int, int]]]:
    """Split one item's ViT inputs into runs of whole temporal groups: at
    most ``max_segments`` of them, each at most ``max_rows`` embedding rows.
    Qwen-VL vision towers attend within a temporal group, so the segments'
    embeddings, concatenated, are the item's up to rounding: the vision
    attention kernel's rounding depends on how many groups it sees at once."""
    pixels_key = next(k for k in _GRIDS if k in mm_input)
    grid_key = _GRIDS[pixels_key]
    (t, h, w), = mm_input[grid_key].tolist()
    group_rows = h * w // (merge * merge)
    if group_rows > max_rows:
        raise ValueError(f"a temporal group of {group_rows} rows exceeds {max_rows}")
    per_seg = min(-(-t // max(1, max_segments)), max_rows // group_rows)
    pixels = mm_input[pixels_key]
    segments, rows = [], []
    for lo in range(0, t, per_seg):
        hi = min(t, lo + per_seg)
        seg = dict(mm_input)
        seg[pixels_key] = pixels[lo * h * w:hi * h * w]
        seg[grid_key] = torch.tensor([[hi - lo, h, w]], dtype=mm_input[grid_key].dtype)
        segments.append(seg)
        rows.append((lo * group_rows, hi * group_rows))
    return segments, rows


def _consumed(w: WorkItem) -> None:
    """Hand ``w``'s input memory back, once."""
    w.segments = []
    if w.on_consumed is not None:
        done, w.on_consumed = w.on_consumed, None
        done()


class EncoderPipeline:
    """Runs the GPU stage for :class:`gllm.engine.encoder_worker.EncoderWorker`,
    which keeps the main loop (ZMQ, NIXL) and calls :meth:`start` and
    :meth:`poll_staged` from it."""

    def __init__(self, runner, staging: PagedStaging):
        self.runner = runner
        self.staging = staging
        self.device = staging.rows.device
        self._order = itertools.count()
        self.failed: "queue.Queue[WorkItem]" = queue.Queue()  # failed in the ViT
        self._ready_q = _PriorityQueue()
        self._staged: "queue.Queue[tuple]" = queue.Queue()
        self._lock = threading.Lock()
        self._outstanding = 0  # segments started but not yet staged/dropped
        self._thread = threading.Thread(target=self._gpu_worker, name="enc-gpu", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # main thread API
    # ------------------------------------------------------------------
    def next_order(self) -> int:
        """Arrival order (FCFS priority) of a new item."""
        return next(self._order)

    def start(self, w: WorkItem) -> None:
        """Queue the item's segments for the GPU; a cached item's are
        staged already."""
        if w.cached is not None:
            for seg, pages in enumerate(w.cached_pages):
                lo, hi = w.seg_rows[seg]
                self._staged.put((w, seg, pages, hi - lo))
            return
        with self._lock:
            self._outstanding += w.num_segments
        for seg in range(w.num_segments):
            self._ready_q.put(w.priority(seg), (w, seg))

    def poll_staged(self) -> List[tuple]:
        """``(work, seg, staging_pages, rows)`` whose embedding rows are in
        the send buffer and visible to the transport."""
        out = []
        while True:
            try:
                out.append(self._staged.get_nowait())
            except queue.Empty:
                return out

    def segment_written(self, w: WorkItem, seg: int, pages: List[int]) -> None:
        """The segment's NIXL writes landed: its staging pages go back, or
        stay to cache the item."""
        w.seg_done[seg] = True
        if w.cached is not None:
            self.staging.release(w.cached)
        else:
            self.staging.keep(w, seg, pages)

    @property
    def busy(self) -> bool:
        """Anything encoding or staged."""
        return self._outstanding > 0 or not self._staged.empty()

    def close(self) -> None:
        self._ready_q.close()

    # ------------------------------------------------------------------
    # GPU thread
    # ------------------------------------------------------------------
    def _encode(self, w: WorkItem, seg: int) -> torch.Tensor:
        vis = self.runner.encode_segment(w.segments[seg])
        w.segments[seg] = None
        return vis

    def _gpu_worker(self) -> None:
        # The CUDA current device is per thread; new threads start on GPU 0.
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        with torch.inference_mode():
            while True:
                task = self._ready_q.get()
                if task is None:
                    return
                w, seg = task
                try:
                    if w.failed:
                        continue
                    vis = self._encode(w, seg)
                    if seg == w.num_segments - 1:
                        _consumed(w)
                    lo, hi = w.seg_rows[seg]
                    if vis.shape[0] != hi - lo:
                        raise RuntimeError(
                            f"segment {seg} produced {vis.shape[0]} rows, planned {hi - lo}"
                        )
                    rows = hi - lo
                    pages = self.staging.alloc(rows)
                    st = self.staging
                    st.rows.index_copy_(
                        0, st.row_index(pages, rows).to(self.device), vis.to(st.rows.dtype)
                    )
                    # NIXL reads the raw device pointer outside CUDA stream
                    # order; make the staged rows visible before handing off.
                    if self.device.type == "cuda":
                        torch.cuda.current_stream().synchronize()
                    self._staged.put((w, seg, pages, rows))
                except Exception as e:
                    self._fail(w, f"encode segment {seg}", e)
                finally:
                    if w.failed:
                        _consumed(w)
                    with self._lock:
                        self._outstanding -= 1

    def _fail(self, w: WorkItem, what: str, e: Exception) -> None:
        if not w.failed:
            w.failed = True
            self.failed.put(w)
            logger.error(
                f"[encoder] job seq={w.job.seq_id} item={w.job.item_idx} failed "
                f"({what}): {type(e).__name__}: {e}; LM will re-dispatch"
            )
