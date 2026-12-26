"""Process supervision for offline handoff tests only."""

import multiprocessing as mp
from contextlib import contextmanager
from multiprocessing.connection import wait
from threading import Timer
from time import monotonic


def context():
    """Fresh processes that need not import the engine again: they fork from a
    server that did, and has run nothing else."""
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload(["gllm.workers.pd_worker", "gllm.runtime.core_plan"])
    return ctx


@contextmanager
def workers(*processes, close=()):
    """Reap every started worker, including on partial startup or a failed assertion."""
    started = []
    try:
        try:
            for proc in processes:
                proc.start()
                started.append(proc)
        finally:
            # Keep no peer copies in the parent: a dead writer must produce EOF.
            for conn in close:
                conn.close()
        yield
    finally:
        for proc in started:
            if proc.is_alive():
                proc.terminate()
        for proc in started:
            proc.join(2)
            if proc.is_alive():
                proc.kill()
                proc.join(2)
        assert not any(proc.is_alive() for proc in started), "handoff worker did not exit"


def wait_workers(processes, deadline):
    """Wait for exits only. A readable pipe may still contain an incomplete frame."""
    pending = {proc.sentinel: proc for proc in processes}
    while pending:
        ready = wait(pending, timeout=max(0, deadline - monotonic()))
        if not ready:
            raise TimeoutError("handoff deadline expired; stop both workers without retry")
        for sentinel in ready:
            proc = pending.pop(sentinel)
            proc.join(max(0, deadline - monotonic()))
            assert proc.exitcode == 0, (proc.name, proc.exitcode)


@contextmanager
def decode_peer(target, *args):
    """CPU tests keep P in pytest to inspect tickets across several attempts."""
    from gllm.disagg.pd_manager import PDManager

    source, dest = PDManager.pair()
    child = context().Process(target=target, args=(dest, *args))
    deadline = monotonic() + 60
    with source.conn, workers(child, close=[dest.conn]):
        # Close the sole peer even if P is stuck inside send() or recv().
        watchdog = Timer(max(0, deadline - monotonic()), child.kill)
        watchdog.start()
        try:
            yield source
        finally:
            watchdog.cancel()
            watchdog.join(2)
            source.conn.close()
            wait_workers([child], deadline)


class FakeAgent:
    """Exercise the actual NixlEndpoint wrapper using shared CPU storage."""

    def __init__(self, name, config):
        self.name = name
        self.regions = {}
        self.done = False

    def register_memory(self, tensor, kind):
        if not tensor.is_cuda:
            tensor.share_memory_()
        self.regions[tensor.data_ptr()] = tensor

    def get_agent_metadata(self):
        # Only the storage handle crosses processes. Descriptors use the
        # owner's address, which need not equal the mapping on the writer.
        info = self.name, self.regions
        return info if next(iter(self.regions.values())).is_cuda else bytes(mp.reduction.ForkingPickler.dumps(info))

    def add_remote_agent(self, metadata):
        if isinstance(metadata, bytes):
            metadata = mp.reduction.ForkingPickler.loads(metadata)
        name, self.targets = metadata
        return name

    def get_xfer_descs(self, pieces, kind):
        assert kind == "VRAM"
        return pieces

    def initialize_xfer(self, op, local, remote, agent, notif):
        assert op == "WRITE"
        return local, remote

    def transfer(self, handle):
        self.done = False
        return "PROC"

    def check_xfer_state(self, handle):
        def view(regions, addr, size):
            for base, tensor in regions.items():
                if base <= addr and addr + size <= base + tensor.nbytes:
                    return tensor[addr-base:addr-base+size]
            raise AssertionError("unregistered descriptor")

        # Delay the copy until wait polls, so early publication cannot pass.
        for (src, n, _), (dst, m, _) in zip(*handle, strict=True):
            assert n == m
            view(self.targets, dst, n).copy_(view(self.regions, src, n))
        if next(iter(self.regions.values())).is_cuda:
            import torch
            torch.cuda.synchronize()
        self.done = True
        return "DONE"

    def release_xfer_handle(self, handle):
        assert self.done


def fake_nixl(patch):
    from gllm.transfer import nixl_transfer

    patch.setattr(nixl_transfer, "_NIXL_AVAILABLE", True)
    patch.setattr(nixl_transfer, "nixl_agent_config", lambda **kwargs: None)
    patch.setattr(nixl_transfer, "nixl_agent", FakeAgent)
