"""Cross-request pipelined encoder (staging, ordering, in-order notification)."""
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from gllm.engine.encoder_pipeline import (
    EncoderPipeline,
    PagedStaging,
    WorkItem,
    _PriorityQueue,
    split_segments,
)

pytestmark = pytest.mark.core


def _staging(rows, feat=4, per_page=2):
    backing = torch.zeros(rows * feat * 4, dtype=torch.uint8)
    return PagedStaging(backing, torch.float32, feat, per_page)


def test_paged_staging_takes_any_free_pages():
    st = _staging(10)
    assert st.num_pages == 5 and st.capacity == 10
    x, y, z = st.alloc(4), st.alloc(3), st.alloc(2)
    assert len(x) == 2 and len(y) == 2 and len(z) == 1 and st.free_rows == 0
    st.free(y)
    st.free(z)
    # Non-adjacent free pages still serve a 5-row request.
    w = st.alloc(5)
    assert sorted(w) == sorted(y + z) and st.free_rows == 0
    idx = st.row_index(w, 5)
    assert idx.tolist() == [w[0] * 2, w[0] * 2 + 1, w[1] * 2, w[1] * 2 + 1, w[2] * 2]
    with pytest.raises(ValueError):
        st.alloc(11)


def test_paged_staging_blocks_until_free():
    st = _staging(4)
    pages = st.alloc(4)
    got = []
    t = threading.Thread(target=lambda: got.append(st.alloc(2)))
    t.start()
    time.sleep(0.05)
    assert got == []
    st.free(pages)
    t.join(1)
    assert len(got) == 1 and len(got[0]) == 1


def test_priority_queue_orders_and_closes():
    q = _PriorityQueue()
    for p in [(2, 0), (1, 1), (1, 0)]:
        q.put(p, p)
    assert [q.get() for _ in range(3)] == [(1, 0), (1, 1), (2, 0)]
    q.close()
    assert q.get() is None


def test_done_prefix_rows_requires_leading_run():
    w = WorkItem(order=0, job=None, num_tokens=9, key=None)
    w.seg_rows = [(0, 3), (3, 6), (6, 9)]
    w.seg_done = [False, True, True]
    assert w.done_prefix_rows() == 0
    w.seg_done[0] = True
    assert w.done_prefix_rows() == 9


def test_video_splits_into_runs_of_whole_temporal_groups():
    # 5 temporal groups of 4x6 patches (6 rows each after a 2x2 merge).
    pixels = torch.arange(5 * 24, dtype=torch.float32).view(-1, 1)
    mm = {"pixel_values_videos": pixels, "video_grid_thw": torch.tensor([[5, 4, 6]]),
          "second_per_grid_ts": torch.tensor([1.0])}
    segs, rows = split_segments(mm, 2, 3, 100)
    assert rows == [(0, 12), (12, 24), (24, 30)]
    assert [s["video_grid_thw"].tolist() for s in segs] == [[[2, 4, 6]], [[2, 4, 6]], [[1, 4, 6]]]
    assert torch.equal(torch.cat([s["pixel_values_videos"] for s in segs]), pixels)
    assert all(s["second_per_grid_ts"] is mm["second_per_grid_ts"] for s in segs)
    # Staging room caps a segment: 13 rows hold two groups at most.
    _, rows = split_segments(mm, 2, 1, 13)
    assert rows == [(0, 12), (12, 24), (24, 30)]
    with pytest.raises(ValueError):
        split_segments(mm, 2, 1, 5)
    image = {"pixel_values": torch.zeros(16, 3), "image_grid_thw": torch.tensor([[1, 4, 4]])}
    segs, rows = split_segments(image, 2, 1, 100)
    assert rows == [(0, 4)] and segs[0]["pixel_values"] is not image["pixel_values"]


class _FakeRunner:
    """Each temporal group's rows are valued by its first pixel."""

    feat = 4

    def __init__(self):
        self.encoded = 0

    def encode_segment(self, mm):
        self.encoded += 1
        px = mm["pixel_values_videos"]
        if px[0, 0] < 0:
            raise RuntimeError("corrupt segment")
        t, h, w = mm["video_grid_thw"][0].tolist()
        return px[:: h * w, :1].repeat_interleave(h * w, 0).expand(-1, self.feat).clone()


def _item(order, key, groups, value=0.0, merge=1, max_segments=4):
    t = groups
    px = torch.arange(t, dtype=torch.float32).repeat_interleave(2).view(-1, 1) + value
    mm = {"pixel_values_videos": px, "video_grid_thw": torch.tensor([[t, 1, 2]])}
    segs, rows = split_segments(mm, merge, max_segments, 100)
    consumed = []
    w = WorkItem(order=order, job=SimpleNamespace(seq_id=order, item_idx=0), num_tokens=2 * t,
                 key=key, segments=segs, seg_rows=rows, seg_done=[False] * len(rows),
                 kept={}, on_consumed=lambda: consumed.append(key))
    return w, consumed


def _run(pipe, items, timeout=10):
    for w in items:
        pipe.start(w)
    staged, deadline = [], time.monotonic() + timeout
    while time.monotonic() < deadline:
        for w, seg, pages, rows in pipe.poll_staged():
            st = pipe.staging
            staged.append((w, seg, st.rows[st.row_index(pages, rows)].clone()))
            pipe.segment_written(w, seg, pages)
        if not pipe.busy:
            break
        time.sleep(0.001)
    return staged


def test_pipeline_streams_all_segments_with_correct_rows():
    runner = _FakeRunner()
    pipe = EncoderPipeline(runner, _staging(8))
    items = [_item(i, 10 + i, 4) for i in range(3)]
    staged = _run(pipe, [w for w, _ in items])
    pipe.close()
    assert len(staged) == 12
    for w, seg, rows in staged:
        assert torch.equal(rows, torch.full((2, 4), float(seg)))
        assert w.seg_rows[seg] == (2 * seg, 2 * seg + 2)
    for w, consumed in items:
        assert all(w.seg_done) and w.done_prefix_rows() == w.num_tokens == 8
        assert consumed == [w.key] and w.segments == []
    # Staging holds one item: the pages kept for earlier ones went to later
    # segments, and the last item is cached in its segments' pages.
    st = pipe.staging
    assert st.lookup(10) is None and st.lookup(11) is None
    item, segments = st.lookup(12)
    rows = torch.cat([st.rows[st.row_index(pages, hi - lo)] for pages, (lo, hi) in segments])
    assert rows[:, 0].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    for _ in segments:
        st.release(item)
    assert st.free_rows == 8


def test_a_cached_item_is_sent_from_its_pages_without_encoding():
    runner = _FakeRunner()
    pipe = EncoderPipeline(runner, _staging(16))
    first, _ = _item(0, 5, 2, value=3.0)
    _run(pipe, [first])
    assert runner.encoded == 2
    again = WorkItem(order=1, job=SimpleNamespace(seq_id=1, item_idx=0), num_tokens=4, key=5)
    again.cached, segments = pipe.staging.lookup(5)
    again.cached_pages = [pages for pages, _ in segments]
    again.seg_rows = [rows for _, rows in segments]
    again.seg_done = [False] * len(segments)
    staged = _run(pipe, [again])
    pipe.close()
    assert runner.encoded == 2 and all(again.seg_done)
    assert [rows[:, 0].tolist() for _, _, rows in staged] == [[3.0, 3.0], [4.0, 4.0]]
    # Unheld again: a later allocation may take its pages.
    assert pipe.staging.free_rows == 16 and len(pipe.staging.alloc(16)) == 8


def test_pipeline_drops_failed_item_but_serves_others():
    pipe = EncoderPipeline(_FakeRunner(), _staging(8))
    bad, bad_consumed = _item(0, 1, 3)
    bad.segments[1]["pixel_values_videos"] = -bad.segments[1]["pixel_values_videos"] - 1
    good, _ = _item(1, 2, 3)
    staged = _run(pipe, [bad, good])
    pipe.close()
    assert len([s for s in staged if s[0] is good]) == 3 and not good.failed
    assert bad.failed and pipe.failed.get_nowait() is bad
    assert bad_consumed == [1]
    assert [s[1] for s in staged if s[0] is bad] == [0]
