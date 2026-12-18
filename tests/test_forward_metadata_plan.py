from types import SimpleNamespace

import pytest

from gllm.runtime.forward_metadata import (
    ForwardMetadataPlan,
    MetadataMaterialization,
)

pytestmark = pytest.mark.core


def _cpu_plan(query_lens, *, num_decodes=0, num_mtp_verify_rows=0):
    return ForwardMetadataPlan(
        materialization=MetadataMaterialization.CPU,
        query_lens=tuple(query_lens),
        num_decodes=num_decodes,
        num_mtp_verify_rows=num_mtp_verify_rows,
    )


def test_cpu_mixed_decode_plan_geometry():
    plan = _cpu_plan([1, 1, 37], num_decodes=2)
    assert plan.materialization is MetadataMaterialization.CPU
    assert plan.batch_size == 3
    assert plan.num_tokens == 39
    assert plan.fast_path_rows == 2
    assert plan.fast_path_tokens == 2
    assert plan.fast_q_len_per_req == 1
    assert plan.context_max_query_len == 37


def test_mtp_mixed_gpu_patch_keeps_one_layout():
    plan = _cpu_plan([4, 4, 21, 53], num_mtp_verify_rows=2)
    corrected = plan.with_gpu_patch(num_rows=2, qlen=4)
    assert corrected.materialization is MetadataMaterialization.CPU_WITH_GPU_PATCH
    assert corrected.gpu_patch_rows == 2
    assert corrected.fast_path_tokens == 8
    assert corrected.context_max_query_len == 53


def test_uniform_gpu_plan_includes_cuda_graph_padding_rows():
    plan = ForwardMetadataPlan.uniform_gpu(
        num_rows=8,
        qlen=4,
        is_mtp_verify=True,
    )
    assert plan.materialization is MetadataMaterialization.GPU_UNIFORM
    assert plan.batch_size == 8
    assert plan.num_tokens == 32
    assert plan.fast_path_rows == 8
    assert plan.fast_q_len_per_req == 4
    assert plan.context_max_query_len == 0


def test_plan_rejects_nonuniform_attention_fast_prefix():
    try:
        ForwardMetadataPlan(
            materialization=MetadataMaterialization.CPU,
            query_lens=(1, 2, 8),
            num_decodes=2,
        )
    except ValueError as exc:
        assert "uniform query length" in str(exc)
    else:
        raise AssertionError("nonuniform attention prefix was accepted")


def test_deferred_mtp_plan_cannot_prepare_attention():
    plan = ForwardMetadataPlan.deferred_mtp(2)
    backend = SimpleNamespace(prepare_metadata=lambda *_: object())
    try:
        plan.prepare_attention(backend, SimpleNamespace())
    except RuntimeError as exc:
        assert "before deferred MTP input was materialized" in str(exc)
    else:
        raise AssertionError("deferred MTP metadata reached attention")


def test_host_rows_encode_as_a_staged_plan():
    from types import SimpleNamespace

    import numpy as np
    import torch

    from gllm._engine_core import encode_host_rows
    from gllm.runtime.core_plan import DeviceStep, Plan

    ctx, table, pages = [4, 0, 9], [7, 2, 5], [1, 1, 2]
    ids = [[11], [21, 22, 23], [31, 32]]
    seqs = [SimpleNamespace(temperature=0.0, top_p=1.0, top_k=-1),
            SimpleNamespace(temperature=0.7, top_p=0.9, top_k=20, repetition_penalty=1.2),
            SimpleNamespace(temperature=1.3, top_p=0.5, top_k=-1)]
    words = lambda xs: np.asarray(xs, dtype=np.int64).tobytes()
    plan = Plan(encode_host_rows(seqs, ctx, ids, vocab_size=1000,
                                 layout=(words(table), words(pages), b"")))
    assert plan.staged and plan.num_rows == 3 and plan.num_decode == 0
    assert plan.meta[:, 2].tolist() == [0, 1, 4]
    assert plan.meta[:, [0, 1, 3, 4]].tolist() == [list(r) for r in zip(ctx, [1, 3, 2], table, pages)]
    assert plan.ids.tolist() == [t for row in ids for t in row]
    sampling = plan.sampling
    # Temperature 0 is greedy at temperature 1; top-k -1 is the vocabulary.
    assert sampling[0:3].view(np.float32).tolist() == np.float32([1.0, 0.7, 1.3]).tolist()
    assert sampling[3:6].view(np.float32).tolist() == np.float32([1.0, 0.9, 0.5]).tolist()
    assert sampling[6:9].tolist() == [1, 20, 1000]
    assert plan.penalty.tolist() == np.float32([1.0, 1.2, 1.0]).tolist()
    assert plan.penalty_row.tolist() == [0, 0, 0]
    assert plan.view("next").tolist() == [-1] * 3
    step = DeviceStep(plan, torch.from_numpy(plan.words.copy()))
    assert step.writes is None
    assert step.query_start.tolist() == [0, 1, 4, 6]
    assert step.sampling[6:9].tolist() == [1, 20, 1000]
    # The runner's host lengths: ctx, qlen, pages, seq lens, query starts,
    # then the longest sequence and query and the page-table width.
    assert plan.lens.dtype == np.int32
    assert plan.lens.tolist() == [4, 0, 9, 1, 3, 2, 1, 1, 2, 5, 3, 11, 0, 1, 4, 6, 11, 3, 2]
    # The eager MTP path gives verify rows their real context.
    copy = Plan(None, words=plan.words.copy())
    copy.set_row_ctx([20])
    assert copy.meta[:, 0].tolist() == [20, 0, 9]
    assert copy.lens.tolist() == [20, 0, 9, 1, 3, 2, 1, 1, 2, 21, 3, 11, 0, 1, 4, 6, 21, 3, 2]


def test_host_rows_default_to_the_dummy_row():
    from types import SimpleNamespace

    from gllm._engine_core import encode_host_rows
    from gllm.runtime.core_plan import Plan

    seqs = [SimpleNamespace(temperature=0.0, top_p=1.0, top_k=-1)] * 3
    plan = Plan(encode_host_rows(seqs, [0, 15, 40], [[1] * 5, [1], [1] * 3], vocab_size=8,
                                 dummy_row=9, page_size=16, max_pages=2, state_width=2))
    assert plan.meta[:, 3].tolist() == [9, 9, 9]
    # Pages the context and query span, at least 1 and at most the table's.
    assert plan.meta[:, 4].tolist() == [1, 1, 2]
    assert plan.state.tolist() == [[0, 0]] * 3


def test_host_rows_carry_their_snapshot_work():
    from types import SimpleNamespace

    import numpy as np

    from gllm._engine_core import encode_host_rows
    from gllm.runtime.core_plan import Plan

    seqs = [SimpleNamespace(temperature=0.0, top_p=1.0, top_k=-1)] * 3
    state = np.asarray([[7, 70], [8, 80], [9, 90]], dtype=np.int64)
    words = lambda xs: np.asarray(xs, dtype=np.int64).tobytes()
    # Row 0 snapshots at its end, row 1 inside the row, row 2 not at all.
    plan = Plan(encode_host_rows(
        seqs, [0, 16, 4], [[1] * 32, [1] * 40, [1]], vocab_size=8,
        layout=(words([0, 1, 2]), words([2, 4, 1]), state.tobytes()), state_width=2,
        snapshots=([3, 5, -1], [32, 48, 0])))
    assert plan.ssm.tolist() == [[0, 1, 1], [3, -1, -1]]
    checkpoints, rows, src, dst = plan.ssm_rows()
    assert checkpoints.dtype == np.int32
    assert checkpoints.tolist() == [[-1, -1], [32, 5], [-1, -1]]
    assert (rows.tolist(), src.tolist(), dst.tolist()) == ([0], [7], [3])
    # Without snapshots: no checkpoints and no copies.
    plan = Plan(encode_host_rows(
        seqs, [0, 16, 4], [[1] * 32, [1] * 40, [1]], vocab_size=8,
        layout=(words([0, 1, 2]), words([2, 4, 1]), state.tobytes()), state_width=2))
    checkpoints, rows, src, dst = plan.ssm_rows()
    assert checkpoints is None and rows.size == src.size == dst.size == 0


def test_mla_context_chunks_match_the_torch_reference():
    import random

    import numpy as np
    import torch

    from gllm._engine_core import mla_context_chunks

    def reference(ctx, workspace, page_size):
        ctx = torch.tensor(ctx, dtype=torch.int32)
        size = (workspace // int((ctx > 0).sum())) // page_size * page_size
        num_chunks = -(-int(ctx.max()) // size)
        starts = torch.arange(num_chunks, dtype=torch.int32).unsqueeze(1).expand(-1, len(ctx)) * size
        lens = (torch.min(ctx.unsqueeze(0), starts + size) - starts).clamp(min=0)
        cu = torch.zeros(num_chunks, len(ctx) + 1, dtype=torch.int32)
        torch.cumsum(lens, dim=1, out=cu[:, 1:], dtype=torch.int32)
        return (num_chunks, starts.tolist(), lens.tolist(), cu.tolist(),
                lens.sum(dim=1).tolist(), lens.max(dim=1).values.tolist())

    rng = random.Random(0)
    assert mla_context_chunks([0, 0], 1 << 17, 64) is None
    for _ in range(200):
        ctx = [rng.choice([0, rng.randrange(1, 300_000)]) for _ in range(rng.randrange(1, 9))]
        if not any(ctx):
            ctx[0] = 1
        page = rng.choice([16, 64])
        c, tables, totals, maxima = mla_context_chunks(ctx, 1 << 17, page)
        p = len(ctx)
        t = np.frombuffer(tables, dtype=np.int32)
        got = (c, t[:c * p].reshape(c, p).tolist(), t[c * p:2 * c * p].reshape(c, p).tolist(),
               t[2 * c * p:].reshape(c, p + 1).tolist(), totals, maxima)
        assert got == reference(ctx, 1 << 17, page)
