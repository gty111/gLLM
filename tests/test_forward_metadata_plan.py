from types import SimpleNamespace

import pytest

from gllm.runtime.forward_metadata import ForwardMetadataPlan

pytestmark = pytest.mark.core


def _cpu_plan(query_lens, *, num_decodes=0, num_mtp_verify_rows=0):
    return ForwardMetadataPlan(
        query_lens=tuple(query_lens),
        num_decodes=num_decodes,
        num_mtp_verify_rows=num_mtp_verify_rows,
    )


def test_cpu_mixed_decode_plan_geometry():
    plan = _cpu_plan([1, 1, 37], num_decodes=2)
    assert plan.batch_size == 3
    assert plan.num_tokens == 39
    assert plan.fast_path_rows == 2
    assert plan.fast_path_tokens == 2
    assert plan.fast_q_len_per_req == 1
    assert plan.context_max_query_len == 37


def test_gpu_patch_must_match_the_staged_verify_rows():
    """The MTP GPU prep rewrites a mixed step's verify rows in place; it may
    not change how many there are or how long."""
    from gllm.speculative.gpu_prep import MtpGpuPrep

    plan = _cpu_plan([4, 4, 21, 53], num_mtp_verify_rows=2)
    assert plan.fast_path_tokens == 8 and plan.context_max_query_len == 53
    data = SimpleNamespace(forward_metadata_plan=plan)
    for nd, qlen in ((1, 4), (2, 3)):
        with pytest.raises(RuntimeError, match="verify rows"):
            MtpGpuPrep.patch_verify_rows(SimpleNamespace(nd=nd), data, qlen, None)


def test_uniform_gpu_plan_includes_cuda_graph_padding_rows():
    plan = ForwardMetadataPlan.uniform_gpu(
        num_rows=8,
        qlen=4,
        is_mtp_verify=True,
    )
    assert plan.batch_size == 8
    assert plan.num_tokens == 32
    assert plan.fast_path_rows == 8
    assert plan.fast_q_len_per_req == 4
    assert plan.context_max_query_len == 0


def test_plan_rejects_nonuniform_attention_fast_prefix():
    try:
        ForwardMetadataPlan(
            query_lens=(1, 2, 8),
            num_decodes=2,
        )
    except ValueError as exc:
        assert "uniform query length" in str(exc)
    else:
        raise AssertionError("nonuniform attention prefix was accepted")


def test_the_tests_encode_steps_as_rust_does():
    """``encode_rows``, which stages the made-up requests of other tests, and
    Rust agree word for word on the steps Rust encodes without a core."""
    from types import SimpleNamespace

    import numpy as np

    from gllm._worker import draft_step, padding_step
    from staged_steps import RowLayout, encode_rows, pack_sampling

    greedy = SimpleNamespace(temperature=0.0, top_p=1.0, top_k=-1)

    def check(encoded, ctx, ids, layout, **kwargs):
        words = encode_rows(ctx, ids, layout, pack_sampling([greedy] * len(ctx), 8), **kwargs)
        assert np.frombuffer(encoded, dtype=np.int64).tolist() == words.tolist()

    # Every row reads row 9, as many pages as it spans and at most 2.
    for state in (0, 1, 2):
        layout = RowLayout([9] * 4, [1, 1, 2, 2], np.asarray([[0, 3][:state]] * 4))
        for width in (1, 4):
            encoded = padding_step(2, width, [20, 40], row=9, page_size=16, max_pages=2, state=[0, 3][:state])
            check(encoded, [1, 1, 0, 0], [[1] * width] * 2 + [[1] * 20, [1] * 40], layout,
                  num_decode=2, decode_width=width)
    blocks = np.asarray([[5, 50], [6, 60]])
    check(draft_step([4, 20], [7, 2], [1, 2], blocks.reshape(-1).tolist(), [0, 0]), [4, 20], [[1], [1]],
          RowLayout([7, 2], [1, 2], blocks), num_decode=2)
    for bad in ((1, 0, []), (1, 1, [0])):
        with pytest.raises(ValueError, match="empty"):
            padding_step(*bad, row=9, page_size=16, max_pages=2, state=[])


def test_a_step_carries_its_snapshot_work():
    from types import SimpleNamespace

    import numpy as np

    from gllm.runtime.core_plan import Plan
    from staged_steps import RowLayout, encode_rows, pack_sampling

    sampling = pack_sampling([SimpleNamespace(temperature=0.0, top_p=1.0, top_k=-1)] * 3, 8)
    rows = [0, 16, 4], [[1] * 32, [1] * 40, [1]]
    layout = RowLayout([0, 1, 2], [2, 4, 1], np.asarray([[7, 70], [8, 80], [9, 90]]))
    # Row 0 snapshots at its end, row 1 inside the row, row 2 not at all.
    plan = Plan(None, encode_rows(*rows, layout, sampling, snapshots=([3, 5, -1], [32, 48, 0])))
    assert plan.ssm.tolist() == [[0, 1, 1], [3, -1, -1]]
    checkpoints, at, src, dst = plan.ssm_rows()
    assert checkpoints.dtype == np.int32
    assert checkpoints.tolist() == [[-1, -1], [32, 5], [-1, -1]]
    assert (at.tolist(), src.tolist(), dst.tolist()) == ([0], [7], [3])
    # Without snapshots: no checkpoints and no copies.
    checkpoints, at, src, dst = Plan(None, encode_rows(*rows, layout, sampling)).ssm_rows()
    assert checkpoints is None and at.size == src.size == dst.size == 0


def test_mla_context_chunks_match_the_torch_reference():
    import random

    import numpy as np
    import torch

    from gllm._worker import mla_context_chunks

    def reference(ctx, workspace, page_size):
        ctx = torch.tensor(ctx, dtype=torch.int32)
        size = (workspace // int((ctx > 0).sum())) // page_size * page_size
        num_chunks = -(-int(ctx.max()) // size)
        starts = torch.arange(num_chunks, dtype=torch.int32).unsqueeze(1).expand(-1, len(ctx)) * size
        lens = (torch.min(ctx.unsqueeze(0), starts + size) - starts).clamp(min=0)
        cu = torch.zeros(num_chunks, len(ctx) + 1, dtype=torch.int32)
        torch.cumsum(lens, dim=1, out=cu[:, 1:], dtype=torch.int32)
        return (num_chunks, starts.tolist(), cu.tolist(),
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
        got = (c, t[:c * p].reshape(c, p).tolist(),
               t[c * p:].reshape(c, p + 1).tolist(), totals, maxima)
        assert got == reference(ctx, 1 << 17, page)
