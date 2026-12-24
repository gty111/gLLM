"""The cache of compiled grammars (CPU only). How requests wait for theirs is
tested with the worker loop (test_core_worker.py, rust/worker/src/intake.rs)."""
import threading
from types import SimpleNamespace

import pytest

import gllm.structured_output as so
from gllm._worker import Request

pytestmark = pytest.mark.core

SCHEMA = '{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}'


class _Compiler:
    """Compiles once ``release`` is set."""

    def __init__(self):
        self.release = threading.Event()
        self.calls = 0

    def compile_json_schema(self, schema, strict_mode):
        self.calls += 1
        assert self.release.wait(10)
        if "broken" in schema:
            raise RuntimeError("cannot compile")
        return SimpleNamespace(schema=schema, memory_size_bytes=1 << 20)


@pytest.fixture
def slow(monkeypatch):
    compiler = _Compiler()
    monkeypatch.setattr(so, "compiler", lambda *args: compiler)
    yield compiler
    compiler.release.set()


def _seq(seq_id, schema=None):
    spec = so.StructuredOutput(schema) if schema else None
    return Request(seq_id, [1, 2, 3], [0], 8, temperature=0, structured_output=spec)


def test_cache_keeps_recent_grammars_within_its_budget(slow, monkeypatch):
    slow.release.set()
    grammars = so.Grammars(lambda: None, 131)
    monkeypatch.setattr(grammars, "CACHE_BYTES", 3 << 20)
    held = _seq(0, '{"title":"0"}')
    first = grammars.request(held)
    for i in range(1, 6):
        grammars.compile('{"title":"%d"}' % i, None, [0]).result(10)
    grammars.compile('{"title":"5"}', None, [0])
    assert [k[0] for k in grammars._recent] == ['{"title":"%d"}' % i for i in (3, 4, 5)]
    # A live request keeps its grammar, whatever the cache dropped.
    assert grammars.request(held) is first
    # A failure is not remembered.
    calls = slow.calls
    for _ in range(2):
        with pytest.raises(ValueError):
            grammars.compile('{"title":"broken"}', None, [0]).result(10)
    assert slow.calls == calls + 2


def test_warm_up_failure_is_not_fatal():
    def missing():
        raise OSError("no tokenizer")

    grammars = so.Grammars(missing, 131)
    grammars.warm_up()
    with pytest.raises(OSError):
        grammars.compile(SCHEMA, None, [0]).result(10)
