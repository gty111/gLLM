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


def _text_owner(**kw):
    from types import SimpleNamespace

    return SimpleNamespace(**{"uses_mrope": True, "disagg_embeds": {}, **kw})


def test_steps_without_media_skip_the_host_pass():
    """A step whose prefill rows carry no media embeds and positions every
    token on the device; one media row (or a pending disaggregated encode)
    keeps the multimodal pass."""
    from types import SimpleNamespace

    from gllm.multimodal.mixin import MmMixin

    owner = _text_owner()
    owner._mm_text_only = lambda seqs, nd: MmMixin._mm_text_only(owner, seqs, nd)
    media = SimpleNamespace(seq_id=1, mm_contents={"image": [object()]})
    text = SimpleNamespace(seq_id=2, mm_contents=None)
    rows = SimpleNamespace(qsl=torch.tensor([0, 2, 9, 14]))
    # A media request's decode row does not count.
    ctx = MmMixin._mm_prepare_cpu(owner, [media, text, text], num_decodes=1, rows=rows)
    assert ctx["num_text_tokens"] == 14 and ctx["num_decode_tokens"] == 2
    assert ctx["mrope_positions"] is None and ctx["prefill_works"] == []
    assert not MmMixin._mm_text_only(owner, [text, media], 1)
    owner.disagg_embeds = {2: object()}
    assert not MmMixin._mm_text_only(owner, [media, text], 1)
    assert not MmMixin._mm_text_only(_text_owner(uses_mrope=False), [text], 0)


def test_text_mrope_positions_add_each_rows_delta():
    """Device-derived positions of a step without media match the host
    pass: the plain position plus the row's rotary offset on all axes."""
    from types import SimpleNamespace

    import numpy as np

    from gllm.runtime.input_data import InputData
    from gllm.runtime.input_kernels import ROW_W, RowField

    ctx, qlen, delta = [5, 9, 0, 3], [1, 1, 4, 2], [-3, 40, 0, 0]
    meta = np.zeros((4, ROW_W), dtype=np.int64)
    meta[:, RowField.DELTA] = delta
    positions = torch.cat([torch.arange(c, c + n) for c, n in zip(ctx, qlen)])
    data = SimpleNamespace(
        tokens_cpu=torch.zeros(8), positions=positions,
        mrope_positions=torch.full((3, 16), -1, dtype=torch.long),
        row_meta_cpu=meta, row_qlen_cpu=np.array(qlen, dtype=np.int32))
    InputData.derive_text_mrope_positions(data)
    want = positions + torch.tensor(np.repeat(delta, qlen))
    assert torch.equal(data.mrope_positions[:, :8], want.expand(3, -1))
    assert data.mrope_positions_cpu.shape == (3, 8)
    assert InputData.get_position(data).data_ptr() == data.mrope_positions.data_ptr()


def test_text_tokens_embed_prompt_placeholders_as_zero():
    """The leading text tokens embed from their ids; a prompt token naming a
    media placeholder embeds as id 0, decode tokens as sampled."""
    from types import SimpleNamespace

    import gllm.multimodal.mixin as mixin

    table = torch.nn.Embedding(16, 4)
    model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(embed_tokens=table)),
                            get_mm_placeholder_token_ids=lambda: [9])
    hidden = torch.zeros(8, 4)
    owner = SimpleNamespace(
        use_mm=True, model=model, input_hidden_states=hidden, _vl_text_tokens=(6, 2),
        input_data=SimpleNamespace(embedding_size=6, tokens=torch.tensor([9, 3, 4, 9, 5, 9, 7, 7])))
    owner._mm_placeholder_ids = lambda: mixin.MmMixin._mm_placeholder_ids(owner)
    orig = mixin.is_first_pp_rank
    mixin.is_first_pp_rank = lambda: True
    with torch.no_grad():
        mixin.MmMixin._fixup_vl_decode_embeddings(owner)
    mixin.is_first_pp_rank = orig
    with torch.no_grad():
        want = table(torch.tensor([9, 3, 4, 0, 5, 0]))
    assert torch.equal(hidden[:6], want) and torch.equal(hidden[6:], torch.zeros(2, 4))
