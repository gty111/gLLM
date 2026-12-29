"""The encoder GPU worker driven by its control plane: commands in, events
out, embeddings written to the LM pages a target names (fake runner / NIXL)."""

import mmap
import threading
import time
from types import SimpleNamespace

import msgspec
import pytest
import torch
import zmq

from gllm.engine.encoder_worker import EncoderWorker

pytestmark = pytest.mark.core

FEAT = 4


class _Runner:
    """One embedding row per pixel row, valued by the row's first pixel."""

    def __init__(self):
        self.encoded = 0
        self.spatial_merge_size = 1
        self.model_loader = SimpleNamespace(
            config=SimpleNamespace(vision_config=SimpleNamespace(out_hidden_size=FEAT))
        )
        self.dtype = torch.float32

    def encode_segment(self, mm):
        self.encoded += 1
        px = mm.get("pixel_values", mm.get("pixel_values_videos"))
        if px[0, 0] < 0:
            raise RuntimeError("corrupt segment")
        return px[:, :1].expand(-1, FEAT).clone()


class _Nixl:
    name = "encoder-test"

    def __init__(self, lm_pool):
        self.lm_pool = lm_pool  # the LM's arena, as bytes we write into
        self.src = None
        self.notifs = []
        self.connected = []

    def register(self, tensor):
        self.src = tensor.numpy().data.cast("B")
        return SimpleNamespace(base_addr=0, dev_id=0)

    def local_meta(self):
        return b"meta"

    def connect(self, meta):
        self.connected.append(meta)
        return meta.decode()

    def disconnect(self, name):
        self.connected.remove(name.encode())

    def write_descs(self, local, remote, agent):
        for (src, n, _), (dst, m, _) in zip(local, remote):
            assert n == m
            self.lm_pool[dst:dst + n] = self.src[src:src + n]
        return object()

    def is_done(self, handle):
        return True

    def release(self, handle):
        pass

    def notify(self, target, msg):
        self.notifs.append((target, msg))


@pytest.fixture
def worker(tmp_path):
    ctx = zmq.Context.instance()
    cmd_addr, evt_addr = f"ipc://{tmp_path}/cmd", f"ipc://{tmp_path}/evt"
    evt = ctx.socket(zmq.PULL)
    evt.bind(evt_addr)
    arena = mmap.mmap(-1, 1 << 16)
    lm_pool = bytearray(1 << 12)
    nixl = _Nixl(lm_pool)
    w = EncoderWorker(_Runner(), nixl, arena, max_vis_tokens=1 << 16, cache_mb=1, video_segments=2,
                      device="cpu")
    threading.Thread(target=w.serve_forever, args=("t", cmd_addr, evt_addr, "hash"), daemon=True).start()

    def events(n, timeout=5.0):
        out, deadline = [], time.monotonic() + timeout
        while len(out) < n and time.monotonic() < deadline:
            if evt.poll(50):
                out.append(msgspec.msgpack.decode(evt.recv()))
        return out

    # One page of 65536 16-byte rows for the largest item, one for the cache.
    assert events(1) == [["ready", "encoder-test", b"meta", FEAT, "hash", 2 << 16, "float32"]]
    cmd = ctx.socket(zmq.PUSH)
    cmd.connect(cmd_addr)

    def send(*fields):
        cmd.send(msgspec.msgpack.encode(list(fields)))

    yield SimpleNamespace(w=w, nixl=nixl, send=send, events=events, arena=arena, lm=lm_pool)
    cmd.close(0)
    evt.close(0)


def _job(seq, item, modality, content="x"):
    # LM pages hold 2 rows of FEAT float32 (32 bytes); its arena starts at 0.
    return msgspec.msgpack.encode(["job", seq, item, modality, content, [["lm-0", 0, 1 << 12, 0]], 32, 2,
                                   "tcp://lm:1", ["lm-0"]])


def _lm_rows(lm, page, rows):
    return torch.frombuffer(bytes(lm[page * 32:page * 32 + rows * 16]), dtype=torch.float32).view(rows, FEAT)


def _tensor(name, t, offset=None):
    """A front-end wire tensor; at ``offset`` of the arena, else inline."""
    data = b"" if offset is not None else t.numpy().tobytes()
    return [name, str(t.dtype).removeprefix("torch."), list(t.shape), data, offset]


def test_image_from_the_arena_lands_in_the_target_pages(worker):
    worker.send("connect", "lm", [b"lm-0"])
    pixels = torch.arange(3, dtype=torch.float32).repeat_interleave(6).view(3, 6) + 1
    worker.arena[256:256 + pixels.numel() * 4] = pixels.numpy().tobytes()
    tensors = [_tensor("pixel_values", pixels, 256),
               _tensor("image_grid_thw", torch.tensor([[1, 1, 3]])),
               _tensor("image_sizes", torch.tensor([[1, 3]]))]
    worker.send("encode", _job(7, 0, "image"), 3, [1, 1, 3], 104, tensors, 41)
    assert worker.events(1) == [["consumed", 41]]
    worker.send("target", 7, 0, [5, 2])
    assert worker.events(1) == [["done", 7, 0]]
    assert worker.nixl.notifs == [("lm-0", b"emb:7:0")]
    assert torch.equal(_lm_rows(worker.lm, 5, 2)[:, 0], torch.tensor([1.0, 2.0]))
    assert torch.equal(_lm_rows(worker.lm, 2, 1)[:, 0], torch.tensor([3.0]))
    # The same content again is sent from the staging pages that kept it.
    worker.send("encode", _job(8, 0, "image"), 3, [1, 1, 3], 104, tensors, 42)
    assert worker.events(1) == [["consumed", 42]]
    worker.send("target", 8, 0, [0, 7])
    assert worker.events(1) == [["done", 8, 0]]
    assert torch.equal(_lm_rows(worker.lm, 0, 2)[:, 0], torch.tensor([1.0, 2.0]))
    assert torch.equal(_lm_rows(worker.lm, 7, 1)[:, 0], torch.tensor([3.0]))
    assert worker.w.runner.encoded == 1


def test_video_streams_in_segments_of_whole_groups(worker):
    worker.send("connect", "lm", [b"lm-0"])
    pixels = torch.tensor([10.0, 10.0, 11.0, 11.0, 12.0, 12.0]).view(6, 1).expand(6, 4).contiguous()
    tensors = [_tensor("pixel_values_videos", pixels, 0),
               _tensor("video_grid_thw", torch.tensor([[3, 1, 2]]))]
    worker.arena[0:pixels.numel() * 4] = pixels.numpy().tobytes()
    worker.send("encode", _job(8, 1, "video"), 6, [3, 1, 2], 118, tensors, 5)
    assert worker.events(1) == [["consumed", 5]]
    worker.send("target", 8, 1, [3, 4, 6])
    assert worker.events(1) == [["done", 8, 1]]
    assert _lm_rows(worker.lm, 3, 2)[:, 0].tolist() == [10.0, 10.0]
    assert _lm_rows(worker.lm, 4, 2)[:, 0].tolist() == [11.0, 11.0]
    assert _lm_rows(worker.lm, 6, 2)[:, 0].tolist() == [12.0, 12.0]
    notifs = [m for _, m in worker.nixl.notifs]
    assert notifs[-1] == b"emb:8:1" and len(notifs) >= 2
    # Cached in its segments' pages: sent again segment by segment.
    worker.send("encode", _job(9, 0, "video"), 6, [3, 1, 2], 118, tensors, 6)
    assert worker.events(1) == [["consumed", 6]]
    worker.send("target", 9, 0, [0, 1, 2])
    assert worker.events(1) == [["done", 9, 0]]
    assert [_lm_rows(worker.lm, p, 2)[0, 0].item() for p in range(3)] == [10.0, 11.0, 12.0]
    assert worker.w.runner.encoded == 2


def test_bad_inputs_fail_the_item_and_free_the_tensors(worker):
    worker.send("connect", "lm", [b"lm-0"])
    tensors = [_tensor("pixel_values", torch.zeros(4, 4)),
               _tensor("image_grid_thw", torch.tensor([[1, 2, 2]]))]
    worker.send("encode", _job(9, 0, "image"), 3, [1, 2, 2], 120, tensors, 7)
    assert sorted(worker.events(2)) == [["consumed", 7], ["failed", 9, 0]]
    assert worker.nixl.notifs == [("lm-0", b"embf:9:0")]


def test_cancel_drops_the_item_and_fail_only_tells_the_lm(worker):
    worker.send("connect", "lm", [b"lm-0"])
    tensors = [_tensor("pixel_values", torch.zeros(4, 4)),
               _tensor("image_grid_thw", torch.tensor([[1, 2, 2]]))]
    worker.send("encode", _job(9, 0, "image"), 4, [1, 2, 2], 99, tensors, 3)
    assert worker.events(1) == [["consumed", 3]]
    worker.send("cancel", 9, 0)
    worker.send("target", 9, 0, [1, 2])
    worker.send("fail", _job(10, 0, "image"))
    assert worker.events(1, timeout=0.5) == []
    assert worker.nixl.notifs == [("lm-0", b"embf:10:0")]


def test_a_segment_the_tower_fails_on_fails_only_its_item(worker):
    worker.send("connect", "lm", [b"lm-0"])
    grid = _tensor("image_grid_thw", torch.tensor([[1, 1, 2]]))
    worker.send("encode", _job(9, 0, "image"), 2, [1, 1, 2], 1,
                [_tensor("pixel_values", -torch.ones(2, 4)), grid], 7)
    assert sorted(worker.events(2)) == [["consumed", 7], ["failed", 9, 0]]
    worker.send("target", 10, 0, [3])
    worker.send("encode", _job(10, 0, "image"), 2, [1, 1, 2], 2,
                [_tensor("pixel_values", torch.ones(2, 4)), grid], 8)
    assert sorted(worker.events(2)) == [["consumed", 8], ["done", 10, 0]]
    assert _lm_rows(worker.lm, 3, 2)[:, 0].tolist() == [1.0, 1.0]
    assert worker.nixl.notifs == [("lm-0", b"embf:9:0"), ("lm-0", b"emb:10:0")]


def test_disconnect_drops_the_lm_agents(worker):
    worker.send("connect", "lm", [b"lm-0"])
    worker.send("disconnect", "lm")
    # Commands are applied in order: once this one is, so are those.
    worker.send("fail", _job(1, 0, "image"))
    deadline = time.monotonic() + 5
    while not worker.nixl.notifs and time.monotonic() < deadline:
        time.sleep(0.01)
    assert worker.nixl.notifs and worker.nixl.connected == []
