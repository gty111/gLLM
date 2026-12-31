import torch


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


def test_prefill_positions_continue_past_the_prompt_grid():
    """Output tokens prefilled again after a preemption continue the text
    positions with the prompt's rotary offset."""
    import numpy as np

    from mm_reference import mrope_segments, span_positions

    # text(0) | image 2x2 at [1, 5) | text(5)
    tokens = [1, 9, 9, 9, 9, 2]
    table, delta = mrope_segments(tokens, [[1, 4, 4]], [], image_token_id=9,
                                  video_token_id=8, spatial_merge_size=2)
    assert delta == -2
    full = span_positions(table, 0, 9)
    assert full.tolist() == [[0, 1, 1, 1, 1, 3, 4, 5, 6],
                             [0, 1, 1, 2, 2, 3, 4, 5, 6],
                             [0, 1, 2, 1, 2, 3, 4, 5, 6]]
    assert np.array_equal(full[:, 6:], np.arange(6, 9) + delta + np.zeros((3, 1), dtype=np.int64))
    assert np.array_equal(span_positions(table, 2, 7), full[:, 2:7])


def test_staged_input_embeds_verify_rows_as_decode_rows(monkeypatch):
    """A mixed MTP step's multimodal prep takes the partition from the input, not from records that never left
    admission (their verify placeholders are not token ids)."""
    from types import SimpleNamespace

    import gllm.runtime.model_runner as model_runner

    monkeypatch.setattr(model_runner, "is_first_pp_rank", lambda: True)
    seen = {}
    data = SimpleNamespace(
        seqs=["a", "b", "c"], copy_to_input_buffer=lambda: None,
        num_decode_rows=lambda: 2, staged_rows=lambda: "rows",
        set_mrope_position=lambda positions: None,
    )

    def mm_prepare(seqs, *, num_decodes, rows):
        seen.update(num_decodes=num_decodes, rows=rows)
        return None

    runner = SimpleNamespace(
        input_data=data, use_mm=True, uses_mrope=True,
        media=SimpleNamespace(prepare=mm_prepare),
    )
    model_runner.ModelRunner.prepare_input(runner)
    assert seen == {"num_decodes": 2, "rows": "rows"}


def _text_owner(**kw):
    from types import SimpleNamespace

    return SimpleNamespace(**{"uses_mrope": True, "input_data": SimpleNamespace(), **kw})


def test_steps_without_media_skip_the_host_pass():
    """A step the core describes no media rows for embeds and positions
    every token on the device; a media row without them is an error."""
    from types import SimpleNamespace

    import pytest

    from gllm.multimodal.step_media import StepMedia

    owner = _text_owner()
    media = SimpleNamespace(seq_id=1, has_media=True)
    text = SimpleNamespace(seq_id=2, has_media=False)
    rows = SimpleNamespace(qsl=torch.tensor([0, 2, 9, 14]), mm=None,
                           ids=torch.zeros(14, dtype=torch.long), encodes=())
    # A media request's decode row does not count.
    assert StepMedia(owner).prepare([media, text, text], num_decodes=1, rows=rows) is None
    assert owner.input_data.mm_step == (2, 14, None, None)
    with pytest.raises(RuntimeError, match="without the plan's media rows"):
        StepMedia(owner).prepare([text, media], num_decodes=1, rows=rows)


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
        tokens_cpu=torch.zeros(8), positions=positions, uses_mrope=True,
        mrope_positions=torch.nn.functional.pad(positions.expand(3, -1), (0, 8), value=-1).clone(),
        row_meta_cpu=meta, row_qlen_cpu=np.array(qlen, dtype=np.int32))
    InputData.derive_text_mrope_positions(data)
    want = positions + torch.tensor(np.repeat(delta, qlen))
    assert torch.equal(data.mrope_positions[:, :8], want.expand(3, -1))
    assert (data.mrope_positions[:, 8:] == -1).all()
    assert InputData.get_position(data).data_ptr() == data.mrope_positions.data_ptr()


def test_text_tokens_embed_prompt_placeholders_as_zero():
    """A prompt token naming a media placeholder embeds as id 0, decode
    tokens as sampled."""
    from types import SimpleNamespace

    from gllm.multimodal.step_media import MmStep, StepMedia

    table = torch.nn.Embedding(16, 4)
    data = SimpleNamespace(mm_step=MmStep(2, 6, None), tokens=torch.tensor([9, 3, 4, 9, 5, 9, 7, 7]))
    owner = SimpleNamespace(
        input_data=data, input_hidden_states=torch.empty(0),
        model=SimpleNamespace(get_mm_placeholder_token_ids=lambda: [9], embed_input_ids=lambda ids, media, mask: (table(ids), None)))
    want = table(torch.tensor([9, 3, 4, 0, 5, 0]))
    assert torch.equal(StepMedia(owner).embeddings(), want)
    assert data.tokens[3] == 9


def test_later_pipeline_stage_installs_the_same_positions(monkeypatch):
    """A later stage embeds nothing, but every step installs its rotary
    positions there too: the plan's for a step with media rows, else ``None``,
    which derives them on the device (its graphs read that buffer)."""
    from types import SimpleNamespace

    import gllm.runtime.model_runner as model_runner

    monkeypatch.setattr(model_runner, "is_first_pp_rank", lambda: False)
    calls = []
    for positions in (None, "plan"):
        data = SimpleNamespace(
            copy_to_input_buffer=lambda: calls.append("copy"),
            staged_rows=lambda positions=positions: SimpleNamespace(positions=positions),
            set_mrope_position=calls.append,
        )
        model_runner.ModelRunner.prepare_input(
            SimpleNamespace(input_data=data, use_mm=True, uses_mrope=True))
    assert calls == ["copy", None, "copy", "plan"]
