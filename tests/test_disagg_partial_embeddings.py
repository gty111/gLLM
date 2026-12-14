"""Encoder-disaggregation embeddings in cache-arena pages: streamed readiness,
in-place reads, page allocation / release."""
import time
from types import SimpleNamespace

import torch

from gllm.disagg.lm_manager import DisaggCoordinator, DisaggEvents, _PendingItem, _PendingSeq
from gllm.disagg.paging import PagedRows, copy_runs, row_index
from gllm.disagg.protocol import (
    emb_notif,
    emb_partial_notif,
    parse_emb_notif,
    parse_emb_partial_notif,
)
from gllm.disagg.runner_mixin import DisaggMixin, DisaggSeqState
from gllm.multimodal.mixin import MmMixin


def test_partial_notif_roundtrip_and_disjoint_from_full():
    msg = emb_partial_notif(7, 1, 4096)
    assert parse_emb_partial_notif(msg) == (7, 1, 4096)
    assert parse_emb_notif(msg) is None
    assert parse_emb_partial_notif(emb_notif(7, 1)) is None
    assert parse_emb_partial_notif(b"embp:1:2") is None


def test_copy_runs_split_at_both_page_boundaries():
    # Source pages of 4 rows, destination pages of 3 rows starting at row 2.
    runs = copy_runs([5, 1], 4, 0, [7, 3, 9], 3, 2, 6)
    assert runs == [(5, 0, 7, 2, 1), (5, 1, 3, 0, 3), (1, 0, 9, 0, 2)]
    assert sum(r[-1] for r in runs) == 6


def test_paged_rows_gathers_in_row_order():
    pool = torch.arange(3 * 2 * 2, dtype=torch.float32).reshape(3, 2, 2)
    page, off = row_index([2, 0], 3, 2)
    rows = PagedRows(pool, torch.tensor(page), torch.tensor(off))
    assert rows.shape == (3, 2)
    assert torch.equal(rows[0:3], torch.stack([pool[2, 0], pool[2, 1], pool[0, 0]]))
    assert torch.equal(rows[1:3, :1], torch.stack([pool[2, 1], pool[0, 0]])[:, :1])
    assert torch.equal(rows.prefix(1)[0:1], pool[2, :1])


def _runner(pool=None, rows_per_page=4):
    r = SimpleNamespace()
    DisaggMixin._init_disagg_state(r)
    if pool is not None:
        DisaggMixin.disagg_attach_pool(r, pool, rows_per_page)
    return r


def _state(pages=([0], [1, 2])):
    # text(0-2) | image span [3, 7) with 4 visual tokens | text(7-8) |
    # video span [9, 19) where positions 10 and 15 are interleaved text
    # (timestamps) and the rest are 8 visual tokens | text(19)
    mask = torch.zeros(20, dtype=torch.bool)
    mask[3:7] = True
    mask[9:19] = True
    mask[10] = mask[15] = False
    return DisaggSeqState(
        num_items=2,
        item_span=[(3, 7), (9, 19)],
        item_modality=["image", "video"],
        item_ready=[False, False],
        image_grid_thw=None,
        video_grid_thw=None,
        input_ids_cpu=torch.arange(20),
        is_multimodal_cpu=mask,
        prompt_len=20,
        item_rows=[0, 0],
        item_pages=[list(p) for p in pages],
    )


def _registered():
    # Pages of 4 rows x 2 features; each row holds (page, row) for checking.
    pool = torch.stack(
        [torch.stack([torch.tensor([p, r], dtype=torch.float32) for r in range(4)])
         for p in range(4)]
    )
    r = _runner(pool)
    st = _state()
    DisaggMixin.disagg_register(r, 0, st)
    return r, st


def test_collect_reads_ready_rows_in_place():
    r, st = _registered()
    DisaggMixin.disagg_mark_ready(r, 0, 0, 4, True)
    DisaggMixin.disagg_mark_ready(r, 0, 1, 3, False)
    works = []
    runner = SimpleNamespace(
        embedding_cache={}, _disagg_ready_len=DisaggMixin._disagg_ready_len,
        uses_mrope=False,
    )
    runner._mm_positions = lambda seq, start, end: MmMixin._mm_positions(runner, seq, start, end)
    span = {"seq": SimpleNamespace(seq_id=0), "start": 0, "end": 13, "ids": None,
            "finishes": False}
    DisaggMixin._mm_disagg_collect(runner, span, st, works, [])
    (work,) = works
    assert work["coverage_len"] == 13
    rows = work["visual_rows"]
    assert rows.shape == (7, 2) and int(work["is_multimodal_cpu"].sum()) == 7
    # image rows: page 0 rows 0-3; video rows: page 1 rows 0-2
    assert rows[0:7].tolist() == [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2]]
    # rows 4.. of the video continue on page 2
    assert st.visual_rows[8:12].tolist() == [[2, 0], [2, 1], [2, 2], [2, 3]]


def test_emit_ready_streams_row_ranges():
    item = SimpleNamespace(
        emitted_final=False, meta=SimpleNamespace(num_tokens=8), embedding_ready=False,
        ready_rows=0, emitted_rows=0, content=object(),
    )
    ps = SimpleNamespace(ordered=[item], seq=SimpleNamespace(seq_id=11))

    def emit():
        ev = DisaggEvents()
        DisaggCoordinator._emit_ready(None, ps, ev)
        return ev.emb_ready

    assert emit() == []
    item.ready_rows = 3
    assert emit() == [(11, 0, 0, 3, False)]
    assert emit() == []
    item.ready_rows, item.embedding_ready = 6, True
    assert emit() == [(11, 0, 3, 8, True)]
    assert item.emitted_final and item.content is None
    assert emit() == []


def _unpin_coordinator(timeout=20.0):
    coord = DisaggCoordinator.__new__(DisaggCoordinator)
    coord._writing, coord._aborted = {}, set()
    coord.redispatch_timeout_s = timeout
    return coord


def _writing_seq(admitted, *items):
    ps = _PendingSeq(seq=SimpleNamespace(seq_id=1), items=list(items), admitted=admitted)
    return ps


def test_unpin_waits_for_admission_and_every_item():
    """An admitted seq is unpinned once every item landed; one not yet
    admitted keeps its claims pinned even when its rows are all in."""
    coord = _unpin_coordinator()
    done = _PendingItem(0, "image", pages=[3], target_sent=True, embedding_ready=True)
    late = _PendingItem(1, "image", pages=[4], target_sent=True)
    coord._writing[1] = _writing_seq(False, done)
    coord._writing[2] = _writing_seq(True, done, late)
    events = DisaggEvents()
    coord._unpin_settled(events)
    assert events.unpins == [] and set(coord._writing) == {1, 2}
    coord._writing[1].admitted = True
    late.embedding_ready = True
    coord._unpin_settled(events)
    assert events.unpins == [1, 2] and coord._writing == {}


def test_aborted_seq_unpins_once_no_encoder_writes():
    coord = _unpin_coordinator(timeout=20.0)
    item = _PendingItem(0, "image", pages=[3], target_sent=True)
    item.dispatched_at = time.monotonic()
    coord._writing[5] = _writing_seq(False, item)
    coord._aborted.add(5)
    events = DisaggEvents()
    coord._unpin_settled(events)
    assert events.unpins == []  # the encoder may still be writing
    item.dispatched_at -= 30.0  # the writer timed out
    coord._unpin_settled(events)
    assert events.unpins == [5] and not coord._writing and not coord._aborted


def test_fail_notif_roundtrip():
    from gllm.disagg.protocol import emb_fail_notif, parse_emb_fail_notif

    assert parse_emb_fail_notif(emb_fail_notif(3, 1)) == (3, 1)
    assert parse_emb_notif(emb_fail_notif(3, 1)) is None
    assert parse_emb_fail_notif(emb_notif(3, 1)) is None
