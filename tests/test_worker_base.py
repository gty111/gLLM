"""CPU-only tests for the worker process: its entry point, and the media it
sends to TP peers on other nodes."""
from array import array
from types import SimpleNamespace

import msgspec
import pytest
import torch

import frontend_wire
from gllm._worker import Request
from gllm.distributed import wire
from gllm.workers.worker import run_worker


@pytest.mark.parametrize("error,expected", [(KeyboardInterrupt, "kb"), (RuntimeError, "RuntimeError")])
def test_run_worker_ends_through_a_handler(error, expected):
    events = []

    def run(runner):
        assert runner is worker
        events.append("run")
        raise error

    worker = SimpleNamespace(
        init=lambda: events.append("init"), loop=SimpleNamespace(run=run),
        handle_keyboardInterrupt=lambda: events.append("kb"),
        handle_exception=lambda e: events.append(type(e).__name__),
    )
    run_worker(worker)
    assert events == ["init", "run", expected]


def _media_frame(seq_id, offset):
    """A front-end frame with one image whose pixels sit in the arena."""
    request = frontend_wire.Request(
        seq_id, [1, 126, 126, 2], [0], 4, None, 16, False, 0.0, 1.0, 0, 1.0,
        media=[frontend_wire.MediaItem("image")],
        media_tensors=[
            frontend_wire.Tensor("pixel_values", "float32", [2, 3], False, b"", offset),
            frontend_wire.Tensor("image_grid_thw", "int64", [1, 3], False,
                        bytes(memoryview(array("q", [1, 1, 2])).cast("B"))),
        ],
    )
    return msgspec.msgpack.encode(frontend_wire.Input([request]))


def test_peers_on_other_nodes_get_the_arenas_bytes(monkeypatch):
    pixels = torch.arange(6, dtype=torch.float32).view(2, 3) + 1
    arena = bytearray(1024)
    arena[256:256 + 24] = pixels.numpy().tobytes()
    monkeypatch.setattr(wire, "_arena", arena)
    frame = _media_frame(5, 256)
    (driver,) = Request.decode(frame)
    media = wire.arena_bytes([driver])
    assert [(at, len(data)) for at, data in media] == [(256, 24)]
    wire.prepare(driver)
    assert torch.equal(driver.mm_contents["preprocessed"]["pixel_values"], pixels)

    arena[256:256 + 24] = bytes(24)  # the bytes travel in the message
    monkeypatch.setattr(wire, "_arena", None)  # a peer on another node
    (peer,) = Request.decode(frame)
    wire.prepare(peer, {at: bytearray(data) for at, data in media})
    got = peer.mm_contents["preprocessed"]
    assert torch.equal(got["pixel_values"], pixels)
    assert got["image_grid_thw"].tolist() == [[1, 1, 2]]
