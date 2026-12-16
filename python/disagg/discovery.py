"""Discovery registry for encoder disaggregation.

The Encoder and LM servers are fully decoupled processes: neither knows the
other's address at launch. They find each other through a shared *registry*
(the ``--discovery-endpoint``, :class:`DiscoveryServer`) onto which each
publishes its NIXL agent metadata + ZMQ control address + a
``processor_config_hash`` under a lease, and from which each watches the peer
role. The clients are Rust (``rust/frontend/src/encoder/discovery.rs``), in
the encoder service and in the LM's coordinator, so:

  * either side may start first (publish + watch are symmetric);
  * killing an encoder lets its lease expire -> peers drop it;
  * a restarted encoder re-publishes -> peers reconnect;
  * a processor-config mismatch is rejected at connect time.

The registry speaks JSON over ZMQ ROUTER (TCP); every op (``register``,
``renew``, ``revoke``, ``list``) is idempotent. This is the etcd stand-in for
single-/cross-node bring up without an etcd dependency. A member whose lease
is not renewed within its ``ttl_ms`` is reaped.
"""

from __future__ import annotations

import json
import socket
import time
from typing import Dict, Optional

import zmq
from logger import logger


def _now_ms() -> float:
    return time.monotonic() * 1000.0


def _normalize_tcp(endpoint: str) -> str:
    """Accept ``host:port`` or ``tcp://host:port`` and return a ZMQ tcp URL."""
    if "://" in endpoint:
        return endpoint
    return f"tcp://{endpoint}"


def _endpoint_host(endpoint: str) -> str:
    """Extract the host part from ``host:port`` / ``tcp://host:port``.

    Returns ``""`` for a malformed/empty endpoint so callers fall back to
    public-IP egress detection instead of treating a bogus string as a host
    that fails to connect and collapses to loopback.
    """
    hostport = _normalize_tcp(endpoint).split("://", 1)[-1]
    host = hostport.rsplit(":", 1)[0] if ":" in hostport else hostport
    if not host or "/" in host:
        return ""
    return host


def resolve_advertise_host(advertise: Optional[str], reference_endpoint: str = "") -> str:
    """Resolve the address peers should connect back to (multi-node safe).

    A peer publishes a ZMQ control address built from this host; cross-node
    peers must therefore receive a *routable* IP, never ``127.0.0.1``. When
    ``advertise`` is ``"auto"`` / empty we detect the local egress IP toward the
    discovery server's host (the interface on the same network the registry is
    reached on), so the advertised address is reachable by every other member.
    A literal value is returned as-is (operator override). Falls back to
    loopback only if detection fails (single-node dev).
    """
    if advertise and advertise != "auto":
        return advertise
    target = _endpoint_host(reference_endpoint) or "8.8.8.8"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # No packets are sent for a UDP "connect"; it just selects the egress
        # interface whose source IP we then read back.
        s.connect((target, 9))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


# ----------------------------------------------------------------------------
# Registry server (standalone process; etcd stand-in)
# ----------------------------------------------------------------------------
class DiscoveryServer:
    """In-memory, lease-based registry served over a ZMQ ROUTER socket.

    Single-threaded request loop; every op is idempotent so DEALER clients can
    safely resend on timeout. State is ``identity -> {role, payload,
    expire_at}``; expired members are reaped lazily on ``list`` + periodically.
    """

    def __init__(self, bind: str, *, ctx: Optional[zmq.Context] = None):
        self.bind_url = _normalize_tcp(bind)
        self.ctx = ctx or zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.ROUTER)
        self.sock.bind(self.bind_url)
        self._members: Dict[str, dict] = {}
        self._stop = False

    def _reap(self) -> None:
        now = _now_ms()
        dead = [i for i, m in self._members.items() if m["expire_at"] < now]
        for i in dead:
            m = self._members.pop(i)
            logger.info(f"[discovery-server] lease expired: {m['role']}/{i}")

    def _handle(self, msg: dict) -> dict:
        op = msg.get("op")
        if op == "register":
            self._members[msg["identity"]] = {
                "role": msg["role"],
                "payload": msg["payload"],
                "expire_at": _now_ms() + float(msg.get("ttl_ms", 10000)),
            }
            logger.info(
                f"[discovery-server] register {msg['role']}/{msg['identity']}"
            )
            return {"ok": True}
        if op == "renew":
            m = self._members.get(msg["identity"])
            if m is None:
                return {"ok": True, "known": False}
            m["expire_at"] = _now_ms() + float(msg.get("ttl_ms", 10000))
            return {"ok": True, "known": True}
        if op == "revoke":
            m = self._members.pop(msg["identity"], None)
            if m is not None:
                logger.info(
                    f"[discovery-server] revoke {m['role']}/{msg['identity']}"
                )
            return {"ok": True}
        if op == "list":
            self._reap()
            role = msg.get("role")
            members = [
                {"identity": i, "payload": m["payload"]}
                for i, m in self._members.items()
                if role is None or m["role"] == role
            ]
            return {"ok": True, "members": members}
        return {"ok": False, "error": f"unknown op {op!r}"}

    def serve_forever(self) -> None:
        poller = zmq.Poller()
        poller.register(self.sock, zmq.POLLIN)
        logger.info(f"[discovery-server] serving at {self.bind_url}")
        last_reap = _now_ms()
        while not self._stop:
            socks = dict(poller.poll(timeout=1000))
            if self.sock in socks:
                while True:
                    try:
                        frames = self.sock.recv_multipart(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    sender, raw = frames[0], frames[-1]
                    try:
                        reply = self._handle(json.loads(raw.decode()))
                    except Exception as e:  # pragma: no cover - guard
                        reply = {"ok": False, "error": str(e)}
                    self.sock.send_multipart([sender, json.dumps(reply).encode()])
            if _now_ms() - last_reap > 2000:
                self._reap()
                last_reap = _now_ms()

    def stop(self) -> None:
        self._stop = True
