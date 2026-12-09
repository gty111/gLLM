from types import SimpleNamespace

from gllm.runtime.model_runner import ModelRunner


def _runner(dummy_page):
    return SimpleNamespace(memory_manager=SimpleNamespace(dummy_page=dummy_page))


def test_dummy_seqs_write_to_reserved_page():
    # Init-time capture too: pages 0..size-1 are unallocated arena pages whose
    # frames other caches may own.
    seqs = ModelRunner.create_dummy_seqs(_runner(7), 3)
    assert [s.page_table for s in seqs] == [[7], [7], [7]]


def test_dummy_seqs_without_reserved_page_use_own_ids():
    seqs = ModelRunner.create_dummy_seqs(_runner(None), 3)
    assert [s.page_table for s in seqs] == [[0], [1], [2]]
