"""Requests with an output constraint wait for their grammar outside the
scheduler (CPU only)."""
import threading
import time
from types import SimpleNamespace

import pytest

import gllm.structured_output as so
import gllm.workers.worker as worker_mod
from gllm.distributed import wire
from gllm.distributed.comm import IPCPackage
from gllm.runtime.sequence import GenerationSequence
from gllm.workers.worker import COMPILE_GRAMMAR_CMD, Worker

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


class _Frame:
    def __init__(self, data):
        self.bytes = bytes(data)
        self.buffer = memoryview(self.bytes)


@pytest.fixture
def slow(monkeypatch):
    compiler = _Compiler()
    monkeypatch.setattr(so, "compiler", lambda *args: compiler)
    yield compiler
    compiler.release.set()


def _seq(seq_id, schema=None):
    spec = so.StructuredOutput(schema) if schema else None
    return GenerationSequence(seq_id, [1, 2, 3], [0], 8, temperature=0, structured_output=spec)


def _frame(*seqs, aborts=()):
    pkg = IPCPackage(list(seqs))
    pkg.abort_ids = list(aborts)
    pkg.log = None
    return wire.encode_input(pkg)


def _rank(monkeypatch, polls, tp_rank, pp_size=1):
    worker = Worker.__new__(Worker)
    worker.rank, worker._is_disagg_lm = tp_rank, False
    worker.config = SimpleNamespace(nnodes=1)
    worker.model_runner = SimpleNamespace(grammars=so.Grammars(lambda: object(), 131))
    worker.admitted, worker.aborted, worker.sent, worker.staged = [], [], [], []
    worker.scheduler = SimpleNamespace(
        add_new_requests=lambda seqs: worker.admitted.extend(s.seq_id for s in seqs),
        add_abort_ids=worker.aborted.extend, set_log=lambda log: None,
    )
    worker.inbox = []
    worker.comm = SimpleNamespace(
        recv_input_frame=lambda: worker.inbox.pop(0) if worker.inbox else None,
        send_output=worker.sent.append,
        broadcast_control_cmd=lambda code, data: worker.staged.append((code, data)),
    )
    worker._polls_frontend = lambda: polls
    worker._maybe_run_memory_cmd = lambda: None
    return worker


@pytest.fixture
def driver(monkeypatch, slow):
    monkeypatch.setattr(worker_mod, "get_tp_size", lambda: 1)
    monkeypatch.setattr(worker_mod, "get_pp_size", lambda: 1)
    return _rank(monkeypatch, True, 0)


def _until(worker, condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        worker.recv_ipc_package()
        time.sleep(0.001)


def test_other_requests_run_while_a_grammar_compiles(driver, slow):
    driver.inbox = [_frame(_seq(1, SCHEMA), _seq(2))]
    driver.recv_ipc_package()
    driver.inbox = [_frame(_seq(3))]
    driver.recv_ipc_package()
    assert driver.admitted == [2, 3] and list(driver._compiling) == [1]
    slow.release.set()
    _until(driver, lambda: 1 in driver.admitted)
    assert driver.admitted == [2, 3, 1] and not driver._compiling
    # A schema seen before does not wait.
    driver.inbox = [_frame(_seq(4, SCHEMA))]
    driver.recv_ipc_package()
    assert driver.admitted[-1] == 4 and slow.calls == 1


def test_bad_constraints_are_refused(driver, slow):
    slow.release.set()
    driver.inbox = [_frame(_seq(1, '{"type":"bad"}'), _seq(2, '{"title":"broken"}'), _seq(3))]
    _until(driver, lambda: sum(len(p.free_ids) for p in driver.sent) == 2)
    assert driver.admitted == [3] and not driver._compiling
    codes = {k: v for p in driver.sent for k, v in p.request_error_codes.items()}
    assert codes == {1: "invalid_request", 2: "invalid_request"}


def test_abort_of_a_held_request_is_answered(driver, slow):
    driver.inbox = [_frame(_seq(1, SCHEMA))]
    driver.recv_ipc_package()
    driver.inbox = [_frame(aborts=[1, 9])]
    driver.recv_ipc_package()
    assert [p.free_ids for p in driver.sent] == [[1]]
    assert driver.aborted == [9] and not driver._compiling
    slow.release.set()
    driver.recv_ipc_package()
    assert driver.admitted == []


@pytest.mark.parametrize("pp_size", [1, 2])
def test_tp_peer_admits_in_the_drivers_order(monkeypatch, slow, pp_size):
    monkeypatch.setattr(worker_mod, "get_tp_size", lambda: 2)
    monkeypatch.setattr(worker_mod, "get_pp_size", lambda: pp_size)
    monkeypatch.setattr(worker_mod, "is_last_pp_rank", lambda: pp_size == 1)
    driver, peer = _rank(monkeypatch, True, 0), _rank(monkeypatch, False, 1)
    fan_out = []
    driver.comm.send_input_to_tp = lambda parts: fan_out.append([_Frame(p) for p in parts])
    peer.comm.recv_input_from_tp = lambda: fan_out.pop(0)

    def step(*frames):
        driver.inbox = list(frames)
        monkeypatch.setattr(worker_mod, "get_tp_rank", lambda: 0)
        driver.recv_ipc_package()
        monkeypatch.setattr(worker_mod, "get_tp_rank", lambda: 1)
        peer.recv_ipc_package()
        assert driver.admitted == peer.admitted and driver.aborted == peer.aborted
        assert list(driver._compiling or ()) == list(peer._compiling or ())

    step(_frame(_seq(1, SCHEMA), _seq(2)), _frame(_seq(3, '{"title":"broken"}'), _seq(4, SCHEMA)))
    assert driver.admitted == [2] and list(peer._compiling) == [1, 3, 4]
    step(_frame(aborts=[4]))
    slow.release.set()
    deadline = time.monotonic() + 10
    while driver._compiling and time.monotonic() < deadline:
        step()
    assert driver.admitted == [2, 1]
    assert [sorted(p.free_ids) for p in driver.sent] == [[4], [3]] and peer.sent == []
    # Later stages hear of each held request in time to compile alongside.
    expected = [] if pp_size == 1 else [
        (COMPILE_GRAMMAR_CMD, [schema, None, [0]])
        for schema in (SCHEMA, '{"title":"broken"}', SCHEMA)
    ]
    assert driver.staged == peer.staged == expected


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
