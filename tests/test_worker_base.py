"""CPU-only tests for the :class:`Worker` base: the process entry point and
TP input fan-out. Everything uses ``Worker.__new__`` plus ``SimpleNamespace``
duck-typed comms."""
from types import SimpleNamespace

import pytest

import gllm.workers.worker as worker_mod
from gllm.distributed import wire
from gllm.distributed.comm import IPCPackage
from gllm.runtime.sequence import GenerationSequence
from gllm.workers.worker import (
    Worker,
    _merge_inputs,
    _pack_tp_input,
    _unpack_tp_input,
    run_worker,
)


def make_worker(**attrs):
    worker = Worker.__new__(Worker)
    for name, value in attrs.items():
        setattr(worker, name, value)
    return worker


# ------------------------------------------------------------------
# Process entry point
# ------------------------------------------------------------------


@pytest.mark.parametrize("pp_rank,expected", [(0, "pp0"), (2, "other")])
def test_run_worker_dispatches_on_pp_rank(pp_rank, expected):
    events = []

    class FakeWorker:
        def __init__(self):
            self.pp_rank = pp_rank

        def init(self):
            events.append("init")

        def run_pp0(self):
            events.append("pp0")
            raise KeyboardInterrupt

        def run_other(self):
            events.append("other")
            raise KeyboardInterrupt

        def handle_keyboardInterrupt(self):
            events.append("kb")

        def handle_exception(self, e):
            events.append(("exc", type(e).__name__))

    run_worker(FakeWorker())
    assert events == ["init", expected, "kb"]


def test_run_worker_routes_exceptions_to_handler():
    events = []

    class FakeWorker:
        pp_rank = 0

        def init(self):
            events.append("init")

        def run_pp0(self):
            raise RuntimeError("boom")

        def handle_keyboardInterrupt(self):
            events.append("kb")

        def handle_exception(self, e):
            events.append(("exc", type(e).__name__))

    run_worker(FakeWorker())
    assert events == ["init", ("exc", "RuntimeError")]


# ------------------------------------------------------------------
# IPC input fan-out application
# ------------------------------------------------------------------


def _ipc_worker(monkeypatch, tp_size=1, pp_size=1):
    monkeypatch.setattr(worker_mod, "get_tp_size", lambda: tp_size)
    monkeypatch.setattr(worker_mod, "get_pp_size", lambda: pp_size)
    admitted, aborted, applied, logs = [], [], [], []
    worker = make_worker(
        rank=0,
        _disagg_coord=None,
        _disagg_recv=None,
        _is_disagg_lm=False,
        scheduler=SimpleNamespace(
            add_new_requests=admitted.append,
            add_abort_ids=aborted.append,
            set_log=logs.append,
        ),
    )
    worker._apply_control_cmd = lambda code, data: applied.append((code, data))
    return worker, admitted, aborted, applied, logs


class _Frame:
    """A received zmq frame (``copy=False``)."""

    def __init__(self, data):
        self.bytes = bytes(data)
        self.buffer = memoryview(self.bytes)


def _seq(seq_id):
    return GenerationSequence(seq_id, [1, 2, 3], [0], 8, temperature=0)


def _frame(seqs=(), aborts=(), control=None, log=None):
    pkg = IPCPackage(list(seqs))
    pkg.abort_ids = list(aborts)
    pkg.control_cmd = control
    pkg.log = log
    return wire.encode_input(pkg)


def test_recv_ipc_package_non_poller_applies_the_drivers_fan_out(monkeypatch):
    worker, admitted, aborted, applied, logs = _ipc_worker(monkeypatch, tp_size=2)
    monkeypatch.setattr(worker_mod, "get_tp_rank", lambda: 1)
    worker.rank = 1  # not the coordinator rank; skips the disagg poll
    frames = [_frame([_seq(7), _seq(8)], aborts=[11]), _frame(log=True)]
    driver = _merge_inputs([wire.decode_input(f) for f in frames])
    driver.control_cmd_code, driver.control_data = 2, None
    parts = [_Frame(p) for p in _pack_tp_input(driver, frames, refused=[8])]
    worker.comm = SimpleNamespace(recv_input_from_tp=lambda: parts)
    worker._polls_frontend = lambda: False
    worker.recv_ipc_package()
    # The driver refused seq 8: the peer drops it from the same frames.
    assert [[s.seq_id for s in seqs] for seqs in admitted] == [[7]]
    assert aborted == [[11]]
    assert logs == [True]
    assert applied == [(2, None)]


def test_tp_fan_out_of_an_empty_iteration_is_one_part():
    assert _unpack_tp_input([_Frame(p) for p in _pack_tp_input(None, [], [])]) is None


def test_recv_ipc_package_poller_aggregates_and_translates(monkeypatch):
    worker, admitted, aborted, applied, logs = _ipc_worker(monkeypatch)
    worker._refuse_invalid_requests = lambda seqs: seqs
    incoming = iter([_frame([_seq(3)], control="stop_profile"), _frame(aborts=[5], log=True), None])
    worker.comm = SimpleNamespace(recv_input_frame=lambda: next(incoming))
    worker._polls_frontend = lambda: True
    worker.recv_ipc_package()
    assert [[s.seq_id for s in seqs] for seqs in admitted] == [[3]]
    assert aborted == [[5]]
    assert applied == [(2, None)]  # stop_profile -> code 2
    assert logs == [True]  # the one log override survives aggregation
