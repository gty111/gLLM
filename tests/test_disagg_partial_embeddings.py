"""Encoder-disaggregation embeddings in cache-arena pages: in-place reads."""
import torch

from gllm.multimodal.paged_rows import PagedRows


def test_paged_rows_gathers_in_row_order():
    pool = torch.arange(3 * 2 * 2, dtype=torch.float32).reshape(3, 2, 2)
    rows = PagedRows(pool, torch.tensor([2, 2, 0]), torch.tensor([0, 1, 0]))
    assert rows.shape == (3, 2)
    assert torch.equal(rows[0:3], torch.stack([pool[2, 0], pool[2, 1], pool[0, 0]]))
    assert torch.equal(rows[1:3, :1], torch.stack([pool[2, 1], pool[0, 0]])[:, :1])
    assert torch.equal(rows.prefix(1)[0:1], pool[2, :1])
