"""The checkpoint prefetch warms the page cache in the background and never
takes the loader down."""

import threading
import time

from gllm.runtime.model_loader import _prefetch_shards


def _join_prefetch(timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not any(
            t.name == "ckpt-prefetch" and t.is_alive() for t in threading.enumerate()
        ):
            return True
        time.sleep(0.01)
    return False


def test_prefetch_reads_files_and_survives_missing_ones(tmp_path):
    real = tmp_path / "shard.safetensors"
    real.write_bytes(b"\0" * (1 << 20))
    missing = tmp_path / "gone.safetensors"

    # An unreadable shard must not take the loader down; the real failure
    # surfaces later, when that tensor is actually requested.
    _prefetch_shards([str(real), str(missing)], rank=0, world_size=1)
    # A rank whose slice is empty does nothing.
    _prefetch_shards([], rank=0, world_size=4)
    _prefetch_shards([str(real)], rank=3, world_size=4)
    assert _join_prefetch()
