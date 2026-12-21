"""The LM's disagg coordinator end to end on CPU: the Rust control plane
(``DisaggControl``) behind the Python shell, over real sockets -- a stand-in
registry, an encoder that is a pair of pyzmq sockets, and a fake NIXL
endpoint.

The state machine itself is unit-tested in
rust/frontend/src/encoder/coordinator.rs."""

import base64
import json
import socket
import threading
import time
from types import SimpleNamespace

import msgspec
import pytest
import torch
import zmq

from gllm.disagg import protocol
from gllm.distributed import wire
from gllm.distributed.comm import IPCPackage
from gllm.disagg.lm_manager import DisaggCoordinator
from gllm.runtime.sequence import GenerationSequence
from gllm.transfer.nixl_transfer import RemoteRegion

IMAGE, VIDEO = 126, 127


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Nixl:
    def __init__(self):
        self.connected, self.disconnected, self.notifs = [], [], []

    def connect(self, meta):
        self.connected.append(meta)
        return f"agent-{len(self.connected)}"

    def disconnect(self, agent):
        self.disconnected.append(agent)

    def poll_notifs(self):
        out, self.notifs = {"enc": self.notifs}, []
        return out


class _Event:
    def record(self, stream):
        pass

    def query(self):
        return True


class _Registry:
    """A stand-in for ``gllm-discovery`` (tested in rust/frontend/src/encoder/
    registry.rs): members never expire."""

    def __init__(self, ctx, endpoint):
        self.sock = ctx.socket(zmq.ROUTER)
        self.sock.bind(f"tcp://{endpoint}")
        self.members, self.stop = {}, False
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while not self.stop:
            if not self.sock.poll(20):
                continue
            sender, raw = self.sock.recv_multipart()
            msg = json.loads(raw)
            op, reply = msg["op"], {"ok": True}
            if op == "register":
                self.members[msg["identity"]] = (msg["role"], msg["payload"])
            elif op == "renew":
                reply["known"] = msg["identity"] in self.members
            elif op == "revoke":
                self.members.pop(msg["identity"], None)
            elif op == "list":
                reply["members"] = [{"identity": i, "payload": p}
                                    for i, (r, p) in self.members.items() if r == msg.get("role")]
            self.sock.send_multipart([sender, json.dumps(reply).encode()])

    def close(self):
        self.stop = True
        self.thread.join()
        self.sock.close()


@pytest.fixture
def lm(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    ctx = zmq.Context()
    registry = f"127.0.0.1:{_port()}"
    server = _Registry(ctx, registry)
    # The encoder: its job intake, and a socket to the LM's meta intake.
    jobs = ctx.socket(zmq.PULL)
    job_port = jobs.bind_to_random_port("tcp://127.0.0.1")
    rpc = ctx.socket(zmq.DEALER)
    rpc.connect(f"tcp://{registry}")

    def publish_encoder(hash_="h"):
        rpc.send(json.dumps({
            "op": "register", "role": "encoder", "identity": "enc0", "ttl_ms": 60000,
            "payload": {"nixl_meta_b64": base64.b64encode(b"enc-meta").decode(),
                        "zmq_addr": f"tcp://127.0.0.1:{job_port}",
                        "processor_config_hash": hash_},
        }).encode())
        assert json.loads(rpc.recv())["ok"]

    def lm_members():
        rpc.send(json.dumps({"op": "list", "role": "lm"}).encode())
        return json.loads(rpc.recv())["members"]

    nixl = _Nixl()
    recv = SimpleNamespace(nixl=nixl, num_pages=64, feat_dim=8, rows_per_page=4, page_stride=4096)
    mr = SimpleNamespace(
        uses_mrope=False, forward_stream=None, mm_mrope_spec=lambda: None,
        model=SimpleNamespace(
            config=SimpleNamespace(image_token_id=IMAGE, video_token_id=VIDEO),
            get_mm_placeholder_token_ids=lambda: [IMAGE, VIDEO]),
    )
    coord = DisaggCoordinator(
        mr, recv, lm_id="lm0", discovery_endpoint=registry, processor_config_hash="h",
        meta_bind="tcp://127.0.0.1:0",
        rank_handshakes=[{"agent_name": "lm-tp0", "nixl_meta": b"lm-meta",
                          "region": RemoteRegion("lm-tp0", 1 << 40, 1 << 20, 0)}],
    )
    coord.setup()
    meta = ctx.socket(zmq.PUSH)
    meta.connect(coord.ctl.meta_addr)

    def poll_until(cond, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            events = coord.poll()
            if cond(events):
                return events
            time.sleep(0.01)
        raise AssertionError("condition not met")

    def job_msgs(n, timeout=5.0):
        out, deadline = [], time.monotonic() + timeout
        while len(out) < n and time.monotonic() < deadline:
            coord.poll()
            if jobs.poll(20):
                out.append(jobs.recv())
        return out

    yield SimpleNamespace(coord=coord, nixl=nixl, meta=meta, publish_encoder=publish_encoder,
                          lm_members=lm_members, poll_until=poll_until, job_msgs=job_msgs)
    server.close()


def _seq(seq_id, tokens, items):
    """The request as the driver decodes it from the front end."""
    seq = GenerationSequence(seq_id, list(tokens), [99], 64 - len(tokens))
    seq.requested_output_len, seq.model_max_length = None, 64
    seq.mm_items = items
    return wire.decode_input(wire.encode_input(IPCPackage([seq]))).schedule_lists[0]


def test_image_request_from_job_to_admission(lm):
    # The LM publishes itself (all rank agents, its meta intake).
    deadline = time.monotonic() + 5
    while not lm.lm_members() and time.monotonic() < deadline:
        time.sleep(0.05)
    [member] = lm.lm_members()
    assert member["identity"] == "lm0"
    assert member["payload"]["zmq_addr"] == lm.coord.ctl.meta_addr
    assert base64.b64decode(member["payload"]["nixl_metas_b64"][0]) == b"lm-meta"

    seq = _seq(5, [1, IMAGE, 2], [("image", "data:image/png;base64,AA==")])
    lm.coord.submit(seq)
    assert seq.mm_items is None
    lm.publish_encoder()
    [raw] = lm.job_msgs(1)
    job = protocol.decode_job(raw)
    assert (job.seq_id, job.item_idx, job.content) == (5, 0, "data:image/png;base64,AA==")
    assert job.dst_regions == [protocol.Region("lm-tp0", 1 << 40, 1 << 20, 0)]
    assert (job.dst_page_stride, job.dst_rows_per_page) == (4096, 4)
    assert job.lm_meta_addr == lm.coord.ctl.meta_addr and job.lm_agent_names == ["lm-tp0"]
    assert lm.nixl.connected == [b"enc-meta"]

    # Its meta: 6 rows -> 2 pages.
    digest = bytes(range(1, 33))
    lm.meta.send(msgspec.msgpack.encode([5, 0, "image", 6, 8, [1, 2, 3], digest, None, [IMAGE] * 6]))
    events = lm.poll_until(lambda e: e.allocs)
    [(seq_id, idx, key, pages)] = events.allocs
    assert (seq_id, idx, pages) == (5, 0, 2)
    assert key == int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
    lm.coord.on_pages(events.allocs, [(False, [3, 4])])
    # The pages follow once the gate passed.
    [raw] = lm.job_msgs(1)
    assert msgspec.msgpack.decode(raw) == ["target", 5, 0, [3, 4]]

    lm.nixl.notifs = [b"emb:5:0"]
    events = lm.poll_until(lambda e: e.admits)
    [(admitted, state)] = events.admits
    assert admitted is seq and seq.token_ids == [1] + [IMAGE] * 6 + [2]
    assert state.item_span == [(1, 7)]
    # The TP peers' admission, as the control plane built it: six rows of
    # one item, no rotary table for a model without multimodal positions.
    [(seq_id, _, _, _, items, placeholders, _, rotary)] = events.admitted
    assert (seq_id, [i[1:] for i in items], rotary) == (5, [(6, 1, 7)], None)
    assert placeholders[0] == list(range(1, 7))
    assert seq._media.core_items() == [tuple(i) for i in items]
    assert events.emb_ready == [(5, 0, 0, 6, True)]
    assert lm.poll_until(lambda e: e.unpins).unpins == [(5, 0, True)]


def test_mismatched_encoder_is_not_connected(lm):
    lm.publish_encoder(hash_="other")
    time.sleep(0.5)
    lm.coord.poll()
    assert lm.nixl.connected == [] and lm.coord.ctl.num_encoders == 0


def test_republish_reaches_the_registry(lm):
    lm.coord.republish([{"agent_name": "lm-tp0", "nixl_meta": b"woken",
                         "region": RemoteRegion("lm-tp0", 1 << 40, 1 << 20, 0)}])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        members = lm.lm_members()
        if members and base64.b64decode(members[0]["payload"]["nixl_meta_b64"]) == b"woken":
            return
        time.sleep(0.05)
    raise AssertionError("republished payload not in the registry")
