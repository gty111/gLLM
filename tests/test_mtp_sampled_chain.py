from types import SimpleNamespace

import torch

from gllm.speculative.mtp_head import MtpHeadDrafter


def _chain_drafter(bucket, k, vocab):
    drafter = object.__new__(MtpHeadDrafter)
    drafter.runner = SimpleNamespace(
        memory_manager=SimpleNamespace(page_size=4),
        use_mla=False,
        speculative_num_draft_tokens=k,
    )
    drafter.input = SimpleNamespace(
        positions=torch.arange(bucket, dtype=torch.long) + 2,
        block_table=torch.arange(bucket * 4, dtype=torch.int32).view(bucket, 4),
        slot_mapping=torch.zeros(bucket, dtype=torch.int64),
        seq_lens=torch.full((bucket,), 3, dtype=torch.int32),
    )
    drafter._d_base_pos = torch.empty(bucket, dtype=torch.long)
    drafter._d_row_idx = torch.arange(bucket)
    drafter._d_tok = torch.zeros(bucket, dtype=torch.int64)
    drafter._d_next_tok = torch.zeros(bucket, dtype=torch.int64)
    drafter._d_hidden = torch.zeros(bucket, 2)
    drafter._d_out_hidden = torch.zeros(bucket, 2)
    drafter._d_drafts = torch.zeros(bucket, k, dtype=torch.int64)
    drafter._d_q_steps = torch.zeros(bucket, k, vocab)
    drafter._q_slot = 0
    return drafter


def test_captured_chain_gives_every_step_its_own_q_slot():
    bucket, k, vocab = 3, 3, 5
    drafter = _chain_drafter(bucket, k, vocab)
    seen = []

    def forward():
        slot = drafter._q_slot
        seen.append(slot)
        # Each step's q differs and its token seeds the next step's input.
        drafter._d_q_steps[:, slot].fill_(slot + 1)
        drafter._d_next_tok.copy_(drafter._d_tok + 10)

    drafter._chain_captured(bucket, forward)

    assert seen == [0, 1, 2]
    assert drafter._q_slot == 0
    for j in range(k):
        assert torch.all(drafter._d_q_steps[:, j] == j + 1)
    assert drafter._d_drafts.tolist() == [[10, 20, 30]] * bucket
    assert drafter.input.seq_lens.tolist() == [5] * bucket
