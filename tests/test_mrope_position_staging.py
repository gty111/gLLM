import torch


def test_decode_positions_match_per_seq_reference():
    from types import SimpleNamespace

    from gllm.layers.rotary_embedding import MRotaryEmbedding
    from gllm.multimodal.mixin import MmMixin

    seqs = [
        SimpleNamespace(seq_id=i, computed_token_num=c, seq_len=c + n, to_compute_token_num=n)
        for i, (c, n) in enumerate([(5, 1), (17, 4), (0, 2), (9, 4)])
    ]
    # seq 2 is a runtime dummy with no embedding-cache entry.
    cache = {0: SimpleNamespace(mrope_position_delta=-3),
             1: SimpleNamespace(mrope_position_delta=0),
             3: SimpleNamespace(mrope_position_delta=40)}
    owner = SimpleNamespace(uses_mrope=True, embedding_cache=cache)
    got, n = MmMixin._mm_decode_positions(owner, seqs)
    want = torch.cat([
        torch.tensor(MRotaryEmbedding.get_next_input_positions(
            cache[s.seq_id].mrope_position_delta if s.seq_id in cache else 0,
            s.computed_token_num, s.seq_len))
        for s in seqs
    ], dim=1)
    assert n == 11
    assert got.dtype == torch.int64 and torch.equal(got, want)

    owner.uses_mrope = False
    got, _ = MmMixin._mm_decode_positions(owner, seqs)
    assert torch.equal(got, torch.cat([torch.arange(s.computed_token_num, s.seq_len) for s in seqs]))
