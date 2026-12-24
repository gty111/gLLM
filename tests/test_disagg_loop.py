"""Two first-stage TP ranks of an encoder-disaggregated LM on CPU: the worker
loop with its control plane, over real sockets -- a stand-in registry, an
encoder that is a pair of pyzmq sockets, and a fake NIXL agent.

The control plane alone is tested in rust/disagg/src/lm.rs, its state
machine in rust/disagg/src/coordinator."""

import base64
import json
import socket
import threading
import time
from types import SimpleNamespace

import msgspec
import pytest
import zmq

import frontend_wire
from gllm.disagg import protocol
from gllm._worker import EngineCore, FirstStage, Pull, Push
from gllm.disagg.lm_manager import start_control_plane
from gllm.runtime.core_plan import Plan
from gllm.transfer.nixl_transfer import RemoteRegion

IMAGE, VIDEO = 126, 127


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Agent:
    """The driver's receiver as the control plane sees it."""

    num_pages, feat_dim, rows_per_page, page_stride = 64, 8, 4, 4096

    def __init__(self):
        self.connected, self.notifs = [], []

    def connect(self, meta):
        self.connected.append(meta)
        return f"agent-{len(self.connected)}"

    def disconnect(self, agent):
        pass

    def notifications(self):
        out, self.notifs = self.notifs, []
        return out

    def fence(self):
        return SimpleNamespace(query=lambda: True)


class _Rank:
    """A runner that samples token 7 and records what it launches."""

    profile_output_dir = "/tmp"

    def __init__(self):
        self.core = EngineCore(
            vocab_size=200, page_size=4, num_pages=64, kv_span=1, reserved_pages=[],
            prefix_cache=True, maxd=8, maxp=64, max_num_batched_tokens=64, minp=1, iterp=1,
            init_new_token_ratio=0.1, min_new_token_ratio=0.1, schedule_method="chunked_prefill",
            pp_size=1, world_size=2, collect_lag=1, spec_k=0, spec_max_batch=0, table_rows=16)
        self.core.register_mm(1, 4, True)
        self.core.set_mm_rows([IMAGE, VIDEO], False)
        self.plans, self.admitted, self.rows, self.released = [], [], [], []

    def launch(self, data, released, admitted, seqs, encodes, dp):
        assert encodes == [] and dp is None
        self.plans.append(bytes(data))
        self.admitted += [seq for _, seq in admitted]
        self.released += [seq_id for seq_id, _ in released]
        self.rows.append(Plan(self.plans[-1]).num_rows)

    def collect(self, step):
        return memoryview(b"\x07" + bytes(7)).tobytes() * self.rows.pop(0)

    def release(self, released):
        self.released += [seq_id for seq_id, _ in released]

    def log_stats(self):
        pass

    def mm_zero_slots(self, slots):
        pass

    def run_state_ops(self, ops):
        pass


class _Registry:
    """A stand-in for ``gllm-discovery`` (tested in rust/disagg/src/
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
def lm(tmp_path):
    ctx = zmq.Context()
    registry = f"127.0.0.1:{_port()}"
    server = _Registry(ctx, registry)
    # The encoder: its job intake, and a socket to the LM's meta intake.
    jobs = ctx.socket(zmq.PULL)
    job_port = jobs.bind_to_random_port("tcp://127.0.0.1")
    rpc = ctx.socket(zmq.DEALER)
    rpc.connect(f"tcp://{registry}")
    rpc.send(json.dumps({
        "op": "register", "role": "encoder", "identity": "enc0", "ttl_ms": 60000,
        "payload": {"nixl_meta_b64": base64.b64encode(b"enc-meta").decode(),
                    "zmq_addr": f"tcp://127.0.0.1:{job_port}", "processor_config_hash": "h"},
    }).encode())
    assert json.loads(rpc.recv())["ok"]

    agent = _Agent()
    mr = SimpleNamespace(
        mm_mrope_spec=lambda: None,
        model=SimpleNamespace(config=SimpleNamespace(image_token_id=IMAGE, video_token_id=VIDEO)))
    handshakes = [{"agent_name": f"lm-tp{i}", "nixl_meta": b"lm-meta",
                   "region": RemoteRegion(f"lm-tp{i}", 1 << 40, 1 << 20, i)} for i in range(2)]
    ctl = start_control_plane(mr, agent, handshakes, "lm0", SimpleNamespace(
        discovery_endpoint=registry, advertise_host="127.0.0.1",
        meta_bind="tcp://127.0.0.1:0", processor_config_hash="h"))
    meta = ctx.socket(zmq.PUSH)
    meta.connect(ctl.meta_addr)

    paths = {name: f"ipc://{tmp_path}/{name}" for name in ("requests", "output", "peer")}
    requests, output, peer = (Pull(paths[n]) for n in ("requests", "output", "peer"))
    ranks = [_Rank(), _Rank()]
    loops = [
        FirstStage(ranks[0].core, requests=requests, output=Push(paths["output"]),
                   peers=[Push(paths["peer"])], disagg=True, control_plane=ctl),
        FirstStage(ranks[1].core, driver=peer, disagg=True),
    ]
    sent = []

    def until(condition):
        deadline = time.monotonic() + 10
        while not condition():
            assert time.monotonic() < deadline, "timed out"
            for loop, rank in zip(loops, ranks):
                loop.step(rank)
            while (data := output.recv()) is not None:
                sent.append(frontend_wire.decode_output(data))
            # Both ranks run the same steps throughout.
            assert ranks[0].plans == ranks[1].plans

    def job():
        until(lambda: jobs.poll(1))
        return jobs.recv()

    yield SimpleNamespace(agent=agent, ctl=ctl, meta=meta, front=Push(paths["requests"]),
                          ranks=ranks, sent=sent, until=until, job=job)
    server.close()
    ctx.destroy(linger=0)  # a failed test's sockets must not block the exit


def _message(seq_id, tokens, items, aborts=()):
    return msgspec.msgpack.encode(frontend_wire.Input([frontend_wire.Request(
        seq_id, list(tokens), [99], 64 - len(tokens), 3, 64, False, 0.6, 0.9, 10, 1.0,
        disagg_items=[frontend_wire.MediaItem(modality, ref) for modality, ref in items])],
        aborts=list(aborts)))


def _finished(lm):
    return {seq_id for out in lm.sent for seq_id in out.finished}


def test_an_image_request_runs_on_every_tp_rank(lm):
    lm.front.send(_message(5, [1, IMAGE, 2], [("image", "data:image/png;base64,AA==")]))
    job = protocol.decode_job(lm.job())
    assert (job.seq_id, job.item_idx, job.content) == (5, 0, "data:image/png;base64,AA==")
    # Written into every rank's arena.
    assert job.dst_regions == [protocol.Region(f"lm-tp{i}", 1 << 40, 1 << 20, i) for i in (0, 1)]
    assert (job.dst_page_stride, job.dst_rows_per_page) == (4096, 4)
    assert job.lm_meta_addr == lm.ctl.meta_addr and job.lm_agent_names == ["lm-tp0", "lm-tp1"]
    assert lm.agent.connected == [b"enc-meta"]

    # A text request runs meanwhile.
    lm.front.send(_message(6, [1, 2, 3], []))
    lm.until(lambda: 6 in _finished(lm))
    assert [seq.seq_id for seq in lm.ranks[1].admitted] == [6]

    # Its meta: 6 rows, so 2 pages, which both cores claim.
    digest = bytes(range(1, 33))
    lm.meta.send(msgspec.msgpack.encode([5, 0, "image", 6, 8, [1, 2, 3], digest, None, [IMAGE] * 6]))
    kind, seq_id, idx, pages = msgspec.msgpack.decode(lm.job())
    assert (kind, seq_id, idx, len(pages)) == ("target", 5, 0, 2)

    lm.agent.notifs = [b"emb:5:0"]
    lm.until(lambda: 5 in _finished(lm))
    for rank in lm.ranks:
        seq = rank.admitted[-1]
        assert (seq.seq_id, seq.token_ids) == (5, [1] + [IMAGE] * 6 + [2])
        assert (seq.prompt_len, seq.output_len) == (8, 3)
        # The media positions carry the item's key, not the placeholder.
        assert seq.hash_token_ids[0::7] == [1, 2] and IMAGE not in seq.hash_token_ids
    assert [tok for out in lm.sent for sid, tok in zip(out.seq_ids, out.tokens) if sid == 5] == [7] * 3
    assert [out.prompts[5] for out in lm.sent if 5 in out.prompts] == [[1] + [IMAGE] * 6 + [2]]


def test_requests_that_never_reach_the_core_are_answered(lm):
    """An image whose rows leave no room for output is a bad request; one
    aborted while its encoder works needs no error."""
    items = [("image", "data:image/png;base64,AA==")]
    lm.front.send(_message(5, [1, IMAGE, 2], items))
    lm.job()
    lm.front.send(_message(7, [1, IMAGE, 2], items))
    lm.job()
    lm.front.send(_message(6, [1, 2, 3], [], aborts=[7]))
    lm.meta.send(msgspec.msgpack.encode(
        [5, 0, "image", 80, 8, [1, 8, 10], bytes(range(1, 33)), None, [IMAGE] * 80]))
    lm.until(lambda: {5, 6} <= _finished(lm))
    codes = {k: v for out in lm.sent for k, v in out.error_codes.items()}
    assert codes == {5: "invalid_request"}
    assert [seq.seq_id for seq in lm.ranks[1].admitted] == [6]
