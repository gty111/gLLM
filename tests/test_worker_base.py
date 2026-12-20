"""CPU-only tests for the :class:`Worker` base: the process entry point and
TP input fan-out. Everything uses ``Worker.__new__`` plus ``SimpleNamespace``
duck-typed comms."""
from array import array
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
        config=SimpleNamespace(nnodes=1),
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


def _media_frame(seq_id, offset):
    """A front-end frame with one image whose pixels sit in the arena."""
    request = wire.Request(
        seq_id, [1, 126, 126, 2], [0], 4, None, 16, False, 0.0, 1.0, 0, 1.0,
        media=[wire.MediaItem("image")],
        media_tensors=[
            wire.Tensor("pixel_values", "float32", [2, 3], False, b"", offset),
            wire.Tensor("image_grid_thw", "int64", [1, 3], False,
                        bytes(memoryview(array("q", [1, 1, 2])).cast("B"))),
        ],
    )
    return wire.encode_raw(wire.Input([request]))


def test_tp_fan_out_sends_arena_media_to_peers_on_other_nodes(monkeypatch):
    import torch

    pixels = torch.arange(6, dtype=torch.float32).view(2, 3) + 1
    arena = bytearray(1024)
    arena[256:256 + 24] = pixels.numpy().tobytes()
    monkeypatch.setattr(wire, "_arena", arena)
    frames = [_media_frame(5, 256)]
    driver = _merge_inputs([wire.decode_input(f) for f in frames])
    media = wire.arena_ranges(driver.schedule_lists)
    assert media == [(256, 24)]

    # A peer on the same node maps the arena and reads the frames as sent.
    same = _unpack_tp_input([_Frame(p) for p in _pack_tp_input(driver, frames, [])])
    assert torch.equal(same.schedule_lists[0].mm_contents["preprocessed"]["pixel_values"], pixels)

    parts = [_Frame(p) for p in _pack_tp_input(driver, frames, [], media)]
    arena[256:256 + 24] = bytes(24)  # the bytes travel in the message
    monkeypatch.setattr(wire, "_arena", None)  # a peer on another node
    peer = _unpack_tp_input(parts)
    got = peer.schedule_lists[0].mm_contents["preprocessed"]
    assert torch.equal(got["pixel_values"], pixels)
    assert got["image_grid_thw"].tolist() == [[1, 1, 2]]


def _disagg_runner(registered):
    from gllm.multimodal.mixin import MmMixin

    mr = SimpleNamespace(
        uses_mrope=True,
        model=SimpleNamespace(
            config=SimpleNamespace(image_token_id=126, video_token_id=127,
                                   vision_config=SimpleNamespace(spatial_merge_size=1)),
            get_mm_placeholder_token_ids=lambda: [126, 127]),
        disagg_register=lambda seq_id, state: registered.append((seq_id, state)),
    )
    mr._mm_set_mrope = lambda *args: MmMixin._mm_set_mrope(mr, *args)
    return mr


def _disagg_frame(*seq_ids):
    reqs = [
        wire.Request(seq_id, [1, 126, 2], [0], 4, None, 16, False, 0.0, 1.0, 0, 1.0,
                     disagg_items=[wire.MediaItem("image", "http://img")])
        for seq_id in seq_ids
    ]
    return wire.encode_raw(wire.Input(reqs))


def test_tp_peer_rebuilds_disagg_admissions_from_the_wire(monkeypatch):
    from gllm.disagg.lm_manager import DisaggEvents, admit_seq

    frame = _disagg_frame(7, 9, 11)
    # TP0 admits seq 7 as the control plane expanded it; 9 was dropped
    # before admission and 11 is still waiting for its encoder.
    raw = ([1, 126, 126, 126, 126, 2], [(1, 5)], ["image"], [[1, 2, 2]], [b"img"])
    tp0_seq = wire.decode_input(frame).schedule_lists[0]
    tp0_seq.mm_items = None
    tp0_seq, tp0_state = admit_seq(_disagg_runner([]), tp0_seq, *raw)
    events = DisaggEvents(admits=[(tp0_seq, tp0_state)], admitted=[(7, *raw)],
                          emb_ready=[(7, 0, 0, 4, True)], dropped=[9])
    driver = IPCPackage([])
    driver.log = None
    driver.disagg_events = events
    fan_outs = iter([
        [_Frame(p) for p in _pack_tp_input(_merge_inputs([wire.decode_input(frame)]), [frame], [])],
        [_Frame(p) for p in _pack_tp_input(driver, [], [])],
    ])

    seen = []

    class Peer(Worker):
        # As the engine-core worker does: read the events after the base.
        def _apply_disagg_events(self, events):
            Worker._apply_disagg_events(self, events)
            seen.extend(seq.seq_id for seq, _ in events.admits)

    monkeypatch.setattr(worker_mod, "get_tp_size", lambda: 2)
    monkeypatch.setattr(worker_mod, "get_tp_rank", lambda: 1)
    registered, admitted = [], []
    peer = Peer.__new__(Peer)
    peer.rank, peer._is_disagg_lm, peer._disagg_coord = 1, True, None
    peer.model_runner = _disagg_runner(registered)
    peer.model_runner.disagg_mark_ready = lambda *args: None
    peer.scheduler = SimpleNamespace(add_new_requests=admitted.extend)
    peer.comm = SimpleNamespace(recv_input_from_tp=lambda: next(fan_outs))
    peer._polls_frontend = lambda: False
    peer._maybe_run_memory_cmd = lambda: None
    peer._disagg_unpin = lambda unpins: None

    peer.recv_ipc_package()  # the front end's requests
    assert sorted(peer._disagg_pending) == [7, 9, 11] and admitted == []
    peer.recv_ipc_package()  # TP0's events
    (seq,) = admitted
    assert seen == [7]
    assert sorted(peer._disagg_pending) == [11]
    for name in ("seq_id", "token_ids", "hash_token_ids", "raw_prompt_len",
                 "prompt_len", "output_len", "mrope_delta", "mm_items", "mm_contents"):
        assert getattr(seq, name) == getattr(tp0_seq, name), name
    assert seq.mrope_table.tolist() == tp0_seq.mrope_table.tolist()
    ((seq_id, state),) = registered
    assert seq_id == 7
    assert state.item_span == tp0_state.item_span == [(1, 5)]
    assert torch_equal(state.is_multimodal_cpu, tp0_state.is_multimodal_cpu)
    assert torch_equal(state.image_grid_thw, tp0_state.image_grid_thw)


def torch_equal(a, b):
    import torch

    return torch.equal(a, b)
