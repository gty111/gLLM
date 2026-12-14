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
    import numpy as np
    import torch

    from gllm.runtime.core_plan import ROW_W, DeviceStep, Plan, encode_rows

    meta = np.zeros((3, ROW_W), dtype=np.int64)
    meta[:, 0] = [4, 0, 9]          # ctx
    meta[:, 1] = [1, 3, 2]          # qlen
    meta[:, 3] = [7, 2, 5]          # table row
    meta[:, 4] = [1, 1, 2]          # pages
    ids = np.array([11, 21, 22, 23, 31, 32], dtype=np.int64)
    sampling = np.zeros((5, 3), dtype=np.int32)
    sampling[0].view(np.float32)[:] = [1.0, 0.7, 1.3]
    sampling[1].view(np.float32)[:] = [1.0, 0.9, 0.5]
    sampling[2] = [1, 20, 1000]
    sampling[3].view(np.float32)[:] = [1.0, 1.2, 1.0]
    plan = Plan(encode_rows(meta, ids, sampling))
    assert plan.staged and plan.num_rows == 3 and plan.num_decode == 0
    assert plan.meta[:, 2].tolist() == [0, 1, 4]
    np.testing.assert_array_equal(plan.meta[:, [0, 1, 3, 4]], meta[:, [0, 1, 3, 4]])
    assert plan.ids.tolist() == ids.tolist()
    assert plan.sampling.tolist() == sampling.reshape(-1).tolist()
    assert plan.penalty.tolist() == np.float32([1.0, 1.2, 1.0]).tolist()
    assert plan.penalty_row.tolist() == [0, 0, 0]
    step = DeviceStep(plan, torch.from_numpy(plan.words.copy()))
    assert step.writes is None
    assert step.query_start.tolist() == [0, 1, 4, 6]
    assert step.sampling[6:9].tolist() == [1, 20, 1000]
