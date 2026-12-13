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
    ctx = [s.computed_token_num for s in seqs]
    qlen = [s.to_compute_token_num for s in seqs]
    got, n = MmMixin._mm_decode_positions(owner, seqs, ctx, qlen)
    want = torch.cat([
        torch.tensor(MRotaryEmbedding.get_next_input_positions(
            cache[s.seq_id].mrope_position_delta if s.seq_id in cache else 0,
            s.computed_token_num, s.seq_len))
        for s in seqs
    ], dim=1)
    assert n == 11
    assert got.dtype == torch.int64 and torch.equal(got, want)

    owner.uses_mrope = False
    got, _ = MmMixin._mm_decode_positions(owner, seqs, ctx, qlen)
    assert torch.equal(got, torch.cat([torch.arange(s.computed_token_num, s.seq_len) for s in seqs]))


def test_staged_partition_ignores_records_and_counts_verify_rows():
    """A staged step's leading decode rows come from the plan, verify rows
    included; the records may still say the prompt is uncomputed."""
    from types import SimpleNamespace

    import numpy as np

    from gllm.runtime.input_data import InputData

    stale = SimpleNamespace(computed_token_num=0, seq_len=0)
    data = SimpleNamespace(
        row_meta_cpu=object(), seqs=[stale] * 3, num_decodes=0, num_mtp_verify_rows=2,
        query_start_loc_cpu=torch.tensor([0, 4, 8, 13]),
        row_ctx_cpu=np.array([10, 20, 30]), row_qlen_cpu=np.array([4, 4, 5]),
    )
    data.num_decode_rows = lambda: InputData.num_decode_rows(data)
    assert InputData.num_decode_rows(data) == 2
    assert InputData.num_leading_decode_tokens(data) == 8
    assert InputData.row_span(data, 2) == (30, 35)


def test_prefill_positions_continue_past_the_prompt_grid():
    """Output tokens prefilled again after a preemption continue the text
    positions with the prompt's rotary offset."""
    from gllm.multimodal.mixin import MmMixin

    grid = torch.tensor([[0, 1, 2, 2, 3], [0, 1, 1, 2, 3], [0, 1, 2, 3, 3]])
    got = MmMixin._mm_span_positions(grid, -1, 3, 8)
    want = torch.cat([grid[:, 3:], (torch.arange(5, 8) - 1).expand(3, -1)], dim=1)
    assert torch.equal(got, want)
    assert torch.equal(MmMixin._mm_span_positions(grid, -1, 1, 4), grid[:, 1:4])
    assert torch.equal(MmMixin._mm_span_positions(torch.arange(5), None, 6, 8),
                       torch.arange(6, 8))


def test_prebuilt_input_embeds_verify_rows_as_decode_rows(monkeypatch):
    """A mixed MTP step installs a prebuilt input; its multimodal prep takes
    the partition from the input, not from records that never left
    admission (their verify placeholders are not token ids)."""
    from types import SimpleNamespace

    import gllm.runtime.model_runner as model_runner

    monkeypatch.setattr(model_runner, "is_first_pp_rank", lambda: True)
    seen = {}
    data = SimpleNamespace(
        seqs=["a", "b", "c"], set_input_from_prebuilt=lambda prebuilt: None,
        num_decode_rows=lambda: 2, staged_rows=lambda: "rows",
        set_mrope_position=lambda positions: None,
    )

    def mm_prepare_inputs(seqs, *, num_decodes, rows):
        seen.update(num_decodes=num_decodes, rows=rows)
        return None, None

    runner = SimpleNamespace(
        input_data=data, use_mm=True, uses_mrope=True,
        mm_prepare_inputs=mm_prepare_inputs, prepare_input_embeddings=lambda e: None,
    )
    model_runner.ModelRunner.prepare_input(runner, input_data=object())
    assert seen == {"num_decodes": 2, "rows": "rows"}
