"""CPU-only tests for the :class:`Worker` base: process entry point, frontend
polling, the DP barrier, input fan-out, control commands and encoder
disaggregation's admission routing. Everything uses ``Worker.__new__`` plus
``SimpleNamespace`` duck-typed runners and comms."""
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
# Frontend polling role
# ------------------------------------------------------------------


def test_polls_frontend_non_dp_is_rank0_only(monkeypatch):
    monkeypatch.setattr(worker_mod, "is_dp_attn", lambda: False)
    assert make_worker(rank=0)._polls_frontend()
    assert not make_worker(rank=3)._polls_frontend()


def test_polls_frontend_dp_is_tp0_only(monkeypatch):
    monkeypatch.setattr(worker_mod, "is_dp_attn", lambda: True)
    monkeypatch.setattr(worker_mod, "get_tp_rank", lambda: 0)
    assert make_worker(rank=4)._polls_frontend()
    monkeypatch.setattr(worker_mod, "get_tp_rank", lambda: 1)
    assert not make_worker(rank=4)._polls_frontend()


# ------------------------------------------------------------------
# DP forward barrier: dummy/skip logic
# ------------------------------------------------------------------


def _barrier_worker(bucket=8, dp_size=2):
    return make_worker(
        dp_size=dp_size,
        model_runner=SimpleNamespace(
            dp_select_bucket=lambda n: bucket if n <= bucket else None
        ),
    )


def test_dp_barrier_skips_forward_when_every_group_idle(monkeypatch):
    monkeypatch.setattr(worker_mod, "dp_all_gather_meta", lambda n, d, idle=False: ([0, 0], [True, True], True))
    worker = _barrier_worker()
    assert worker._dp_forward_barrier(0, True, idle=True) is None
    assert worker._dp_world_idle


def test_dp_barrier_publishes_common_bucket_for_pure_decode(monkeypatch):
    monkeypatch.setattr(worker_mod, "dp_all_gather_meta", lambda n, d, idle=False: ([2, 3], [True, True], False))
    counts, padded = _barrier_worker()._dp_forward_barrier(2, True)
    assert padded == 8
    assert counts == [8, 8]


def test_dp_barrier_pads_idle_group_to_one_token_in_eager_mode(monkeypatch):
    monkeypatch.setattr(worker_mod, "dp_all_gather_meta", lambda n, d, idle=False: ([2, 0], [False, True], False))
    counts, padded = _barrier_worker()._dp_forward_barrier(2, False)
    assert padded is None
    assert counts == [2, 1]


def test_dp_barrier_falls_back_to_eager_on_bucket_miss(monkeypatch):
    monkeypatch.setattr(worker_mod, "dp_all_gather_meta", lambda n, d, idle=False: ([9, 1], [True, True], False))
    counts, padded = _barrier_worker(bucket=8)._dp_forward_barrier(9, True)
    assert padded is None
    assert counts == [9, 1]


# ------------------------------------------------------------------
# Dummy input for an idle DP replica
# ------------------------------------------------------------------


class FakeInputData:
    """Stand-in for the GPU-touched ``InputData`` (records instead of computes)."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.staged_seqs = None
        self.staged_stream = None

    def stage_sequences(self, seqs, *, stream=None):
        self.staged_seqs = list(seqs)
        self.staged_stream = stream


def test_build_dummy_input_uses_runtime_dummy_seqs(monkeypatch):
    monkeypatch.setattr(worker_mod, "InputData", FakeInputData)
    mm = SimpleNamespace()
    runner = SimpleNamespace(
        memory_manager=mm,
        model_max_length=16,
        create_dummy_seqs=lambda n: ["d"] * n,
        forward_stream=object(),
    )
    worker = make_worker(model_runner=runner)
    dummy = worker._build_dummy_input(3)
    assert dummy.staged_seqs == ["d", "d", "d"]
    assert dummy.staged_stream is runner.forward_stream
    assert dummy.kwargs == {
        "use_buffer": False,
        "memory_manager": mm,
        "max_seq_length": 16,
    }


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


def test_recv_ipc_package_drops_empty_poll(monkeypatch):
    worker, admitted, aborted, applied, _ = _ipc_worker(monkeypatch)
    worker.comm = SimpleNamespace(recv_input_frame=lambda: None)
    worker._polls_frontend = lambda: True
    worker.recv_ipc_package()
    assert admitted == [] and aborted == [] and applied == []


# ------------------------------------------------------------------
# Control command translation
# ------------------------------------------------------------------


def test_translate_control_cmd_known_and_unknown():
    worker = make_worker(profile_output_dir="/tmp/prof_test")
    code, data = worker._translate_control_cmd("start_profile")
    assert code == 1
    assert data.startswith("/tmp/prof_test/trace_session_")
    assert worker._translate_control_cmd("stop_profile") == (2, None)
    assert worker._translate_control_cmd("bogus") == (0, None)


# ------------------------------------------------------------------
# Disagg admission routing / event application
# ------------------------------------------------------------------


def test_admit_requests_monolith_goes_straight_to_scheduler():
    added = []
    worker = make_worker(
        _is_disagg_lm=False,
        scheduler=SimpleNamespace(add_new_requests=added.append),
    )
    worker._admit_requests(["a", "b"])
    assert added == [["a", "b"]]


def test_admit_requests_disagg_routes_mm_seqs_to_coordinator():
    submitted, added = [], []
    mm_seq = SimpleNamespace(mm_items=["img"])
    text_seq = SimpleNamespace(mm_items=None)
    worker = make_worker(
        _is_disagg_lm=True,
        _disagg_coord=SimpleNamespace(submit=submitted.append),
        scheduler=SimpleNamespace(add_new_requests=added.append),
    )
    worker._admit_requests([mm_seq, text_seq])
    assert submitted == [mm_seq]
    assert added == [[text_seq]]


def test_admit_requests_disagg_non_tp0_drops_mm_seqs():
    added = []
    worker = make_worker(
        _is_disagg_lm=True,
        _disagg_coord=None,
        scheduler=SimpleNamespace(add_new_requests=added.append),
    )
    worker._admit_requests([SimpleNamespace(mm_items=["img"])])
    assert added == []


def test_apply_disagg_events_none_is_noop():
    worker = make_worker()
    worker._apply_disagg_events(None)  # must not touch any attribute


def test_apply_disagg_events_admits_and_embeddings():
    calls, added = [], []
    seq = SimpleNamespace(seq_id=3)
    events = SimpleNamespace(
        admits=[(seq, "state")],
        allocs=[(4, 0, 2)],
        emb_ready=[(3, 0, 0, 12, True)],
        frees=[8],
        aborts=[9],
    )
    worker = make_worker(
        model_runner=SimpleNamespace(
            disagg_register=lambda *a: calls.append(("register",) + a),
            disagg_mark_ready=lambda *a: calls.append(("ready",) + a),
            disagg_alloc_pages=lambda reqs: calls.append(("alloc", reqs)) or [[5, 6]],
            disagg_free_pages=lambda ids: calls.append(("free", ids)),
        ),
        scheduler=SimpleNamespace(
            add_new_requests=added.append,
            add_abort_ids=lambda ids: calls.append(("abort", ids)),
        ),
        _disagg_coord=SimpleNamespace(
            on_pages=lambda reqs, pages: calls.append(("on_pages", reqs, pages))
        ),
    )
    worker._apply_disagg_events(events)
    assert calls == [
        ("free", [8]),
        ("alloc", [(4, 0, 2)]),
        ("on_pages", [(4, 0, 2)], [[5, 6]]),
        ("register", 3, "state"),
        ("ready", 3, 0, 12, True),
        ("abort", [9]),
    ]
    assert added == [[seq]]


# ------------------------------------------------------------------
# schedule_forward fast path
# ------------------------------------------------------------------


