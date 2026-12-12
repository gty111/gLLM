"""Snapshot targets and the length each captures come from the engine
core's plan; the runner only places them in the forward."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gllm.runtime.input_data import InputData

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned metadata requires CUDA")


def _input_data():
    manager = SimpleNamespace(
        page_size=16,
        use_mla=False,
        use_recurrent_state=True,
        use_ssm_cache=True,
    )
    data = InputData(False, manager, max_seq_length=512)
    data._ssm_checkpoint_buffer = torch.empty((4, 2), dtype=torch.int32, device="cuda")
    return data


def _rows(data, slots, ctx, qlen, snapshots, ends=()):
    data.recurrent_state_slot_per_seq_cpu = torch.tensor(slots, dtype=torch.int32)
    data._cal_ssm_metadata([None] * len(slots), np.asarray(ctx), np.asarray(qlen), None,
                           np.asarray(snapshots), np.asarray(ends))
    data._materialize_ssm_snapshot_targets()


def test_row_ending_on_the_grid_snapshots_its_final_state():
    data = _input_data()
    _rows(data, [3, 4], ctx=[40, 0], qlen=[1, 256], snapshots=[-1, 7], ends=[0, 256])
    assert data.has_initial_state_per_seq_cpu.tolist() == [True, False]
    assert data.ssm_snapshot_write_slot_per_seq_cpu.tolist() == [-1, 7]
    assert data.ssm_chunk_checkpoints is None
    assert data._ssm_snapshot_valid_rows == (1,)
    assert data.ssm_snapshot_src_idx_cpu.tolist() == [4]
    assert data.ssm_snapshot_dst_idx_cpu.tolist() == [7]


def test_snapshot_inside_the_row_checkpoints_the_chunk():
    # A chunk 16..100 whose plan captures the state at 64.
    data = _input_data()
    _rows(data, [3], ctx=[16], qlen=[84], snapshots=[9], ends=[64])
    assert data.ssm_snapshot_write_slot_per_seq_cpu.tolist() == [-1]
    assert data.ssm_chunk_checkpoints._cpu_view.tolist() == [[48, 9]]
    assert data._ssm_snapshot_valid_rows == ()


def test_no_snapshots_without_plan_blocks():
    data = _input_data()
    _rows(data, [3, 5], ctx=[0, 15], qlen=[256, 1], snapshots=[])
    assert data.ssm_snapshot_write_slot_per_seq_cpu.tolist() == [-1, -1]
    assert data.ssm_chunk_checkpoints is None


def test_row_end_off_the_grid_snapshots_its_final_state():
    # The plan, not the snapshot stride, says where the state is captured:
    # a row resuming off the grid snapshots at its own (page-aligned) end.
    data = _input_data()
    _rows(data, [3], ctx=[24], qlen=[40], snapshots=[5], ends=[64])
    assert data.ssm_snapshot_write_slot_per_seq_cpu.tolist() == [5]
    assert data.ssm_chunk_checkpoints is None


def test_snapshot_outside_its_row_is_refused():
    data = _input_data()
    with pytest.raises(RuntimeError, match="outside"):
        _rows(data, [3], ctx=[64], qlen=[16], snapshots=[5], ends=[64])
