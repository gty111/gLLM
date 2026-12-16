"""Encoder-disaggregation embeddings in cache-arena pages: streamed readiness,
in-place reads, the encoder's notifications."""
from types import SimpleNamespace

import torch

from gllm.disagg.paging import PagedRows, copy_runs, row_index
from gllm.disagg.protocol import emb_fail_notif, emb_notif, emb_partial_notif
from gllm.disagg.runner_mixin import DisaggMixin, DisaggSeqState


def test_notifs_match_what_the_coordinator_parses():
    # Parsed by rust/frontend/src/encoder/coordinator.rs (apply_notif).
    assert emb_notif(7, 1) == b"emb:7:1"
    assert emb_partial_notif(7, 1, 4096) == b"embp:7:1:4096"
    assert emb_fail_notif(7, 1) == b"embf:7:1"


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
