from types import SimpleNamespace

import numpy as np
import pytest
import torch

import gllm.runtime.model_runner as runner_module
from gllm.runtime.forward_metadata import ForwardMetadataPlan, MetadataMaterialization
from gllm.runtime.input_data import InputData
from gllm.runtime.model_runner import ModelRunner
from gllm.runtime.sequence import GenerationSequence
from gllm.speculative.mtp_head import MtpHeadDrafter
from gllm.speculative.staging import MtpStagingBuffers


class _MtpStub:
    def __init__(self):
        self.forward_calls = 0

    def forward(self, input_data, hidden, token):
        assert input_data.attention_prepared
        self.forward_calls += 1
        return hidden + token.to(hidden.dtype).unsqueeze(1)

    def logits_from_hidden(self, hidden):
        logits = torch.zeros((hidden.shape[0], 8), dtype=torch.float32)
        logits[:, 3] = 4.0
        return logits


def _staged(rows):
    """The step's staged plan: each row's device page-table row and pages."""
    meta = np.zeros((rows, 8), dtype=np.int64)
    meta[:, 3] = np.arange(rows) + 10
    meta[:, 4] = 2
    return SimpleNamespace(meta=meta, state=None), None


def _runner_stub():
    mtp = _MtpStub()
    runner = SimpleNamespace(model=SimpleNamespace(mtp=mtp), input_data=None)

    def prepare_input(_seqs, *, num_decodes, lead, layout):
        assert num_decodes == len(_seqs) == len(lead[0]) == len(lead[1])
        # The draft rows use the requests' own page-table rows.
        assert layout.table.tolist() == [10 + i for i in range(num_decodes)]
        runner.input_data = SimpleNamespace(attention_prepared=False)

    def prepare_attention(input_data):
        input_data.attention_prepared = True

    runner.prepare_input = prepare_input
    runner._mtp_staged = _staged
    runner._prepare_attention_metadata = prepare_attention
    runner._mtp_probs_from_logits = lambda logits, _seqs: torch.softmax(logits, dim=-1)
    runner._mtp_bcast_tp = lambda token: token
    runner._q_dense = ModelRunner._q_dense
    return runner, mtp


def _inputs():
    seqs = [SimpleNamespace(), SimpleNamespace()]
    # Token histories [1, 2] and [4, 5, 6]: everything before the uncached
    # last token (the draft chain's first input) is cached.
    ctx_lens = [1, 2]
    first_tokens = [2, 6]
    hidden = torch.zeros((2, 4), dtype=torch.float32)
    return seqs, ctx_lens, first_tokens, hidden


def test_eager_mtp_draft_prepares_attention_metadata_each_step():
    runner, mtp = _runner_stub()
    seqs, ctx_lens, first_tokens, hidden = _inputs()

    drafts = MtpHeadDrafter(runner)._chain_eager(
        seqs, ctx_lens, first_tokens, hidden, k=3, nd=2
    )

    assert mtp.forward_calls == 3
    assert drafts == [[3, 3, 3], [3, 3, 3]]


def test_sampled_eager_mtp_draft_prepares_attention_metadata_each_step():
    runner, mtp = _runner_stub()
    seqs, ctx_lens, first_tokens, hidden = _inputs()

    drafts, q_dist = MtpHeadDrafter(runner)._chain_eager(
        seqs,
        ctx_lens,
        first_tokens,
        hidden,
        k=3,
        nd=2,
        gen=torch.Generator().manual_seed(7),
    )

    assert mtp.forward_calls == 3
    assert len(drafts) == 2
    assert all(len(row) == 3 for row in drafts)
    assert q_dist.dense.shape == (2, 3, 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_mtp_staging_patches_host_and_device_boundary_tokens():
    staging = MtpStagingBuffers(
        capacity=4,
        max_tokens=8,
        hidden_size=16,
        hidden_dtype=torch.bfloat16,
        device=torch.device("cuda"),
    )
    shifted = torch.zeros(8, dtype=torch.int64, device="cuda")
    gpu_values = torch.tensor([31, 47], dtype=torch.int64, device="cuda")

    staging.patch_shifted_tokens(
        shifted,
        host_pairs=[(1, 13)],
        gpu_src=gpu_values,
        gpu_pairs=[(5, 1)],
    )

    assert shifted.tolist() == [0, 13, 0, 0, 0, 47, 0, 0]

@pytest.mark.parametrize("new_first", [False, True])
@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("uses_mrope", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="pinned MRoPE metadata requires CUDA")),
])
def test_eager_draft_keeps_new_request_in_decode_partition(
    make_mm_runner, monkeypatch, new_first, k, uses_mrope
):
    """Shifted positions must not reclassify a completed prompt as prefill."""
    monkeypatch.setattr(runner_module, "is_first_pp_rank", lambda: True)
    runner, _, _ = make_mm_runner(uses_mrope, False)
    runner.use_mm = True
    runner.model.mtp = _MtpStub()
    data = InputData.__new__(InputData)
    seen = []
    positions = []

    def materialize(seqs, plan):
        assert plan.num_decodes == len(seqs) == 2
        assert plan.query_lens == (1, 1)
        data.seqs = seqs
        data.num_decodes = plan.num_decodes
        data.num_prefills = 0
        data.attention_prepared = False

    def stage(seqs, *, num_decodes=None, num_mtp_verify_rows=0, lead=None, layout=None):
        ctx, ids = lead
        seen.append(tuple(ctx))
        data.row_ctx_cpu = np.asarray(ctx, dtype=np.int32)
        data.row_qlen_cpu = np.asarray([len(t) for t in ids], dtype=np.int32)
        plan = ForwardMetadataPlan(
            materialization=MetadataMaterialization.CPU,
            query_lens=tuple(len(t) for t in ids),
            num_decodes=num_decodes,
            num_mtp_verify_rows=num_mtp_verify_rows,
        )
        plan.materialize(data, SimpleNamespace(
            materialization=plan.materialization,
            materialize_buffers=lambda current, p: materialize(seqs, p),
        ))

    data.stage_sequences = stage
    data.copy_to_input_buffer = lambda: None
    data.set_mrope_position = lambda value: positions.append(value.clone())
    runner.input_data = data

    def attention(current):
        assert current.forward_metadata_plan.num_decodes == 2
        current.attention_prepared = True

    runner._prepare_attention_metadata = attention
    runner._mtp_staged = _staged
    fresh = GenerationSequence(1, [1, 2, 3], [], output_len=32)
    fresh.append(4)
    old = GenerationSequence(2, [1, 2, 3, 4], [], output_len=32)
    old.token_ids.extend([5, 6, 7])
    seqs = [fresh, old] if new_first else [old, fresh]
    ctx = [len(s) - 1 for s in seqs]
    prompts = [s.prompt_len for s in seqs]
    histories = [s.token_ids[:] for s in seqs]
    views = [(s.computed_token_num, s.to_compute_token_num, s.to_compute_tokens)
             for s in seqs]
    drafts = MtpHeadDrafter(runner)._chain_eager(
        seqs, ctx, [s[-1] for s in seqs], torch.zeros((2, 4)), k=k, nd=2
    )
    assert drafts == [[3] * k, [3] * k]
    assert seen == [tuple(c + j - 1 for c in ctx) for j in range(k)]
    assert [s.prompt_len for s in seqs] == prompts
    assert [s.token_ids for s in seqs] == histories
    # The sequences never describe the draft rows.
    assert [(s.computed_token_num, s.to_compute_token_num, s.to_compute_tokens)
            for s in seqs] == views
    if uses_mrope:
        assert len(positions) == k
        for j, pos in enumerate(positions):
            assert pos.tolist() == [[c + j - 1 for c in ctx]] * 3


@pytest.mark.parametrize("count", [-1, 2])
def test_eager_draft_rejects_invalid_mm_decode_partition(make_mm_runner, count):
    runner, _, _ = make_mm_runner(False, False)
    seq = GenerationSequence(1, [1, 2, 3], [], output_len=8)
    with pytest.raises(ValueError, match="decode partition"):
        runner._mm_prepare_cpu([seq], num_decodes=count)


def test_eager_draft_does_not_override_prebuilt_partition():
    runner = ModelRunner.__new__(ModelRunner)
    with pytest.raises(ValueError, match="prebuilt input"):
        runner.prepare_input(input_data=SimpleNamespace(), num_decodes=1)


def test_eager_draft_default_mm_still_rejects_prefill_before_decode(make_mm_runner):
    runner, _, _ = make_mm_runner(False, False)
    fresh = GenerationSequence(1, [1, 2, 3], [], output_len=8)
    fresh.computed_token_num, fresh.to_compute_token_num = 2, 1
    old = GenerationSequence(2, [1, 2, 3], [], output_len=8)
    old.computed_token_num, old.to_compute_token_num = 4, 1
    with pytest.raises(AssertionError, match="decode seqs must precede"):
        runner._mm_prepare_cpu([fresh, old])
