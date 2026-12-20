"""Process supervision for offline handoff tests only."""

import multiprocessing as mp
from contextlib import contextmanager
from multiprocessing.connection import wait
from threading import Timer
from time import monotonic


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
    child = mp.get_context("spawn").Process(target=target, args=(dest, *args))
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
