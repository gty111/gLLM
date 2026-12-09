"""CPU-only tests for the :class:`Worker` base: process entry point, frontend
polling, the DP barrier, input fan-out, control commands and encoder
disaggregation's admission routing. Everything uses ``Worker.__new__`` plus
``SimpleNamespace`` duck-typed runners and comms."""
from types import SimpleNamespace

import pytest

import gllm.workers.worker as worker_mod
from gllm.distributed.comm import IPCPackage
from gllm.workers.worker import Worker, run_worker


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
        self.cal_input_seqs = None

    def cal_input(self, seqs):
        self.cal_input_seqs = list(seqs)


def test_build_dummy_input_uses_runtime_dummy_seqs(monkeypatch):
    monkeypatch.setattr(worker_mod, "InputData", FakeInputData)
    mm = SimpleNamespace()
    runner = SimpleNamespace(
        memory_manager=mm,
        model_max_length=16,
        create_dummy_seqs=lambda n, runtime=True: ["d"] * n,
    )
    worker = make_worker(model_runner=runner)
    dummy = worker._build_dummy_input(3)
    assert dummy.cal_input_seqs == ["d", "d", "d"]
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


def test_recv_ipc_package_non_poller_applies_broadcast(monkeypatch):
    worker, admitted, aborted, applied, _ = _ipc_worker(monkeypatch, tp_size=2)
    worker.rank = 1  # not the coordinator rank; skips the disagg poll
    package = IPCPackage([])
    package.log = None
    package.schedule_lists = ["seq"]
    package.abort_ids = [11]
    worker.comm = SimpleNamespace(broadcast_input_to_tp=lambda cum: package)
    worker._polls_frontend = lambda: False
    worker.recv_ipc_package()
    assert admitted == [["seq"]]
    assert aborted == [[11]]
    assert applied == []


def test_recv_ipc_package_poller_aggregates_and_translates(monkeypatch):
    worker, admitted, aborted, applied, logs = _ipc_worker(monkeypatch)
    p1 = IPCPackage([])
    p1.log = None
    p1.schedule_lists = ["seq"]
    p1.control_cmd = "stop_profile"
    p2 = IPCPackage([])
    p2.log = "lvl"
    p2.abort_ids = [5]
    incoming = iter([p1, p2, None])
    worker.comm = SimpleNamespace(recv_ipc_package=lambda: next(incoming))
    worker._polls_frontend = lambda: True
    worker.recv_ipc_package()
    assert admitted == [["seq"]]
    assert aborted == [[5]]
    assert applied == [(2, None)]  # stop_profile -> code 2
    assert logs == ["lvl"]  # the one log override survives aggregation


def test_recv_ipc_package_drops_empty_poll(monkeypatch):
    worker, admitted, aborted, applied, _ = _ipc_worker(monkeypatch)
    worker.comm = SimpleNamespace(recv_ipc_package=lambda: None)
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


