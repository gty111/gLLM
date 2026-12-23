"""Encoder-disaggregation embeddings in cache-arena pages: in-place reads,
the encoder's notifications."""
import torch

from gllm.disagg.paging import PagedRows, row_index
from gllm.disagg.protocol import emb_fail_notif, emb_notif, emb_partial_notif


def test_notifs_match_what_the_coordinator_parses():
    # Parsed by rust/frontend/src/encoder/coordinator.rs (apply_notif).
    assert emb_notif(7, 1) == b"emb:7:1"
    assert emb_partial_notif(7, 1, 4096) == b"embp:7:1:4096"
    assert emb_fail_notif(7, 1) == b"embf:7:1"


def test_paged_rows_gathers_in_row_order():
    pool = torch.arange(3 * 2 * 2, dtype=torch.float32).reshape(3, 2, 2)
    page, off = row_index([2, 0], 3, 2)
    rows = PagedRows(pool, torch.tensor(page), torch.tensor(off))
    assert rows.shape == (3, 2)
    assert torch.equal(rows[0:3], torch.stack([pool[2, 0], pool[2, 1], pool[0, 0]]))
    assert torch.equal(rows[1:3, :1], torch.stack([pool[2, 1], pool[0, 0]])[:, :1])
    assert torch.equal(rows.prefix(1)[0:1], pool[2, :1])
