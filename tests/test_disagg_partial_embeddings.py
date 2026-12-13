"""Encoder-disaggregation embeddings in cache-arena pages: streamed readiness,
in-place reads, page allocation / release."""
from types import SimpleNamespace

import pytest
import torch

from gllm.disagg.lm_manager import DisaggCoordinator, DisaggEvents
from gllm.disagg.paging import MM_EMBED, PagedRows, copy_runs, embed_layout, row_index
from gllm.disagg.protocol import (
    emb_notif,
    emb_partial_notif,
    parse_emb_notif,
    parse_emb_partial_notif,
)
from gllm.disagg.runner_mixin import DisaggMixin, DisaggSeqState
from gllm.multimodal.mixin import MmMixin
from gllm.runtime.cache_arena import CacheArena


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
        prompt_positions=torch.zeros(3, 20, dtype=torch.long),
        mrope_position_delta=torch.zeros(1),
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
        _mm_span_positions=MmMixin._mm_span_positions,
    )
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA events")
def test_pages_alloc_in_order_and_free_after_tick():
    arena = CacheArena(torch.zeros(4 * 64, dtype=torch.uint8, device="cuda"), 64)
    arena.register_cache(embed_layout(MM_EMBED, 4, torch.float32, 4))
    r = _runner()
    r.memory_manager = SimpleNamespace(cache_arena=arena)
    got = DisaggMixin.disagg_alloc_pages(r, [(1, 0, 2), (2, 0, 3), (3, 0, 1)])
    # The second request does not fit; the third is skipped behind it.
    assert len(got[0]) == 2 and got[1] is None and got[2] is None
    assert arena.allocator.num_free_slots(MM_EMBED) == 2
    DisaggMixin.disagg_free_pages(r, [1])
    assert arena.allocator.num_free_slots(MM_EMBED) == 2  # quarantined
    DisaggMixin.disagg_tick(r)
    assert arena.allocator.num_free_slots(MM_EMBED) == 4 and r._disagg_pages == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA events")
def test_freed_pages_are_zeroed_before_reuse():
    """Freed embedding pages may come back as KV pages: no stale rows."""
    arena = CacheArena(torch.zeros(4 * 64, dtype=torch.uint8, device="cuda"), 64)
    cache = arena.register_cache(embed_layout(MM_EMBED, 4, torch.float32, 4))
    r = _runner()
    r.memory_manager = SimpleNamespace(cache_arena=arena)
    r._disagg_pool = cache.tensor("rows")
    pages = DisaggMixin.disagg_alloc_pages(r, [(1, 0, 2), (2, 0, 1)])
    r._disagg_pool.fill_(float("nan"))
    DisaggMixin.disagg_free_pages(r, [1])
    DisaggMixin.disagg_tick(r)
    torch.cuda.synchronize()
    assert (r._disagg_pool[pages[0]] == 0).all()
    assert r._disagg_pool[pages[1]].isnan().all()


def test_fail_notif_roundtrip():
    from gllm.disagg.protocol import emb_fail_notif, parse_emb_fail_notif

    assert parse_emb_fail_notif(emb_fail_notif(3, 1)) == (3, 1)
    assert parse_emb_notif(emb_fail_notif(3, 1)) is None
    assert parse_emb_fail_notif(emb_notif(3, 1)) is None
