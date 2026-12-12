from types import SimpleNamespace

import numpy as np
import torch

from gllm.runtime.device_page_table import DevicePageTables
from gllm.runtime.input_data import InputData
from gllm.runtime.input_kernels import ROW_W, RowField


def _input(dummy_page, width=0):
    tables = DevicePageTables(4, 8, torch.device("cpu"))
    manager = SimpleNamespace(_device_page_tables=tables, dummy_page=dummy_page, page_size=16)
    host_state = (lambda n: np.zeros((n, width), dtype=np.int64)) if width else (lambda n: None)
    return SimpleNamespace(memory_manager=manager, _host_state=host_state), tables


def _meta(ctx, qlen):
    meta = np.zeros((len(ctx), ROW_W), dtype=np.int64)
    meta[:, RowField.CTX], meta[:, RowField.QLEN] = ctx, qlen
    return meta


def test_dummy_rows_write_to_reserved_page():
    # Init-time capture too: any other page may be an unallocated arena page
    # whose frame another cache owns.
    data, tables = _input(7, width=3)
    layout = InputData._dummy_layout(data, _meta([1, 0, 40], [1, 33, 300]))
    assert layout.table.tolist() == [tables.dummy_row] * 3
    # Pages cover each row, within the table's width.
    assert layout.pages.tolist() == [1, 3, 8]
    assert (tables.table[tables.dummy_row] == 7).all()
    assert layout.state.tolist() == [[0, 0, 0]] * 3


def test_dummy_rows_without_reserved_page():
    # Before the cache exists (profiling) attention never reads the table.
    data, tables = _input(None)
    layout = InputData._dummy_layout(data, _meta([0], [5]))
    assert layout.table.tolist() == [tables.dummy_row] and layout.state is None
    assert (tables.table[tables.dummy_row] == 0).all()
