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


def _runner():
    r = DisaggMixin()
    r._init_disagg_state()
    return r


def _state():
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
    )


def test_prefill_stops_at_the_first_missing_row():
    r = _runner()
    DisaggMixin.disagg_register(r, 0, _state())
    seq = SimpleNamespace(seq_id=0)
    limit = lambda: DisaggMixin.disagg_prefill_limit(r, seq)  # noqa: E731
    assert limit() == 3
    DisaggMixin.disagg_mark_ready(r, 0, 0, 4, True)
    assert limit() == 9
    # Three video rows landed: positions 9, 11 and 12 (10 is text).
    DisaggMixin.disagg_mark_ready(r, 0, 1, 3, False)
    assert limit() == 13
    DisaggMixin.disagg_mark_ready(r, 0, 1, 8, True)
    assert limit() == 20
    # Encoded again after the core reclaimed its rows.
    DisaggMixin.disagg_refetch(r, 0, 0)
    assert limit() == 3
    assert DisaggMixin.disagg_prefill_limit(r, SimpleNamespace(seq_id=1)) is None


def test_emit_ready_streams_row_ranges():
    item = _PendingItem(2, "video", meta=SimpleNamespace(num_tokens=8), content=object())
    ps = SimpleNamespace(items=[item], seq=SimpleNamespace(seq_id=11))

    def emit():
        ev = DisaggEvents()
        DisaggCoordinator._emit_ready(None, ps, ev)
        return ev.emb_ready

    assert emit() == []
    item.ready_rows = 3
    assert emit() == [(11, 2, 0, 3, False)]
    assert emit() == []
    item.ready_rows, item.embedding_ready = 6, True
    assert emit() == [(11, 2, 3, 8, True)]
    # Kept: a recompute may need it encoded again.
    assert item.emitted_final and item.content is not None
    assert emit() == []


def _coordinator(timeout=20.0):
    coord = DisaggCoordinator.__new__(DisaggCoordinator)
    coord._writing, coord._aborted = {}, set()
    coord._pending, coord._done, coord._requested = {}, {}, {}
    coord._page_q, coord._refetched, coord._encoders = [], [], {}
    coord._admission_q = []
    coord.redispatch_timeout_s = timeout
    coord._polls = 3
    coord.lm_id = "lm"
    return coord


def _writing_seq(admitted, *items, seq_id=1):
    return _PendingSeq(seq=SimpleNamespace(seq_id=seq_id), items=list(items), admitted=admitted)


def test_unpin_waits_for_admission_and_each_item():
    """An admitted seq's items are unpinned as each lands, complete; one
    not yet admitted keeps its claims pinned even when its rows are in."""
    coord = _coordinator()
    done = _PendingItem(0, "image", pages=[3], pinned=True, target_sent=True, embedding_ready=True)
    other = _PendingItem(0, "image", pages=[5], pinned=True, target_sent=True, embedding_ready=True)
    late = _PendingItem(1, "image", pages=[4], pinned=True, target_sent=True)
    coord._writing[1] = _writing_seq(False, done, seq_id=1)
    coord._writing[2] = _writing_seq(True, other, late, seq_id=2)
    events = DisaggEvents()
    coord._unpin_settled(events)
    assert events.unpins == [(2, 0, True)] and set(coord._writing) == {1, 2}
    coord._writing[1].admitted = True
    late.embedding_ready = True
    coord._unpin_settled(events)
    assert events.unpins == [(2, 0, True), (1, 0, True), (2, 1, True)]
    assert coord._writing == {}


def test_aborted_seq_unpins_once_no_encoder_writes():
    coord = _coordinator(timeout=20.0)
    item = _PendingItem(0, "image", pages=[3], pinned=True, target_sent=True)
    item.dispatched_at = time.monotonic()
    coord._writing[5] = _writing_seq(False, item, seq_id=5)
    coord._aborted.add(5)
    events = DisaggEvents()
    coord._unpin_settled(events)
    assert events.unpins == []  # the encoder may still be writing
    item.dispatched_at -= 30.0  # the writer timed out
    coord._unpin_settled(events)
    assert events.unpins == [(5, 0, False)] and not coord._writing and not coord._aborted


def test_cached_item_needs_no_write():
    """A claim the core answers from its cache is ready at once; the
    encoder working on it is told to stop."""
    sent = []
    coord = _coordinator()
    conn = SimpleNamespace(identity="enc", job_sock=SimpleNamespace(send=sent.append))
    coord._encoders = {"enc": conn}
    meta = SimpleNamespace(num_tokens=4, content_hash=b"x" * 8)
    hit = _PendingItem(0, "image", meta=meta, encoder_identity="enc", page_requested=True)
    miss = _PendingItem(1, "image", meta=meta, encoder_identity="enc", page_requested=True)
    ps = _writing_seq(False, hit, miss, seq_id=7)
    coord._pending[7] = ps
    coord._page_q = [(7, 0), (7, 1)]
    coord._requested = {(7, 0): ps, (7, 1): ps}
    coord.on_pages([(7, 0, 1, 1), (7, 1, 1, 1)], [(True, [4]), (False, [6])])
    assert hit.embedding_ready and hit.pages == [4] and len(sent) == 1
    assert not miss.embedding_ready and miss.pages == [6] and miss.claim_poll == 3
    assert coord._page_q == [] and coord._writing == {7: ps}
    # Held for the seq until admission; then nothing to wait for.
    ps.admitted = True
    events = DisaggEvents()
    coord._unpin_settled(events)
    assert events.unpins == [(7, 0, True)]


def test_refetch_encodes_an_item_again():
    jobs = []
    coord = _coordinator()
    coord._send_job = lambda seq_id, item, avoid=None: jobs.append((seq_id, item.item_idx))
    meta = SimpleNamespace(num_tokens=4, content_hash=b"x" * 8)
    item = _PendingItem(0, "image", meta=meta, pages=[2], embedding_ready=True,
                        emitted_final=True, emitted_rows=4, target_sent=True)
    ps = _writing_seq(True, item, seq_id=9)
    coord._done[9] = ps
    coord.refetch([(9, 0), (9, 0)])
    assert jobs == [(9, 0)] and coord._pending == {9: ps} and coord._done == {}
    assert item.pages is None and not item.embedding_ready and not item.emitted_final
    assert coord._page_q == [(9, 0)] and coord._refetched == [(9, 0)]
    coord.forget(9)
    assert coord._pending == {} and coord._done == {}


def test_fail_notif_roundtrip():
    from gllm.disagg.protocol import emb_fail_notif, parse_emb_fail_notif

    assert parse_emb_fail_notif(emb_fail_notif(3, 1)) == (3, 1)
    assert parse_emb_notif(emb_fail_notif(3, 1)) is None
    assert parse_emb_fail_notif(emb_notif(3, 1)) is None
