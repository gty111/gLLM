"""Checkpoint tensors read in blocks equal the ones safetensors reads."""
import threading

import pytest
import torch
from safetensors.torch import load_file, save_file

from gllm.models.weight_utils import load_fused_w13_per_expert, owned_experts
from gllm.runtime import checkpoint
from gllm.runtime.checkpoint import LazySafetensors, open_checkpoint

pytestmark = pytest.mark.core

DTYPES = [
    torch.bfloat16, torch.float32, torch.float8_e4m3fn, torch.uint8, torch.int64, torch.bool, torch.float16,
]


@pytest.fixture
def shards(tmp_path):
    """Two shards of odd-sized tensors, so that dtypes land unaligned."""
    torch.manual_seed(0)
    for shard in range(2):
        tensors = {}
        for i in range(40):
            dtype = DTYPES[i % len(DTYPES)]
            shape = (3 + i % 5, 7) if i % 9 else ()
            tensors[f"s{shard}.t{i}"] = torch.randint(0, 2, shape).to(dtype)
        tensors[f"s{shard}.empty"] = torch.empty(0, 4)
        save_file(tensors, tmp_path / f"{shard}.safetensors")
    return tmp_path


def _raw(t):
    return t.reshape(-1).view(torch.uint8) if t.numel() and t.dtype != torch.bool else t


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("window, cache, staging", [(1 << 20, 1 << 30, 1 << 20), (300, 600, 77), (1, 1, 5)])
def test_tensors_survive_windowing_and_eviction(shards, monkeypatch, device, window, cache, staging):
    monkeypatch.setattr(checkpoint, "_WINDOW_BYTES", window)
    monkeypatch.setattr(checkpoint, "_CACHE_BYTES", cache)
    monkeypatch.setattr(checkpoint, "_STAGING_BYTES", staging)
    want = {**load_file(shards / "0.safetensors"), **load_file(shards / "1.safetensors")}
    weights = open_checkpoint(str(shards), device=device)
    assert set(weights) == set(want) and len(weights) == len(want)
    # Held views must outlive the eviction of their window.
    got = {name: weights[name] for name in sorted(want, reverse=True)}
    weights.close()
    for name, tensor in want.items():
        assert got[name].dtype == tensor.dtype and got[name].shape == tensor.shape, name
        assert torch.equal(_raw(got[name].cpu()), _raw(tensor)), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_blocks_leave_nothing_in_the_pool_weights_load_into(shards):
    from gllm.runtime.sleep_mode import WEIGHTS_TAG, SleepAllocator

    allocator = SleepAllocator.get()
    before = allocator.tag_bytes(WEIGHTS_TAG)
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved()
    with allocator.use_pool(WEIGHTS_TAG):
        weights = open_checkpoint(str(shards), device="cuda")
        kept = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
        kept[:1].copy_(weights["s0.t3"].reshape(-1)[:1])
        assert torch.cuda.memory_reserved() - reserved >= checkpoint._WINDOW_BYTES
        weights.close()
        # Derived layouts are allocated after the blocks are gone.
        derived = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    allocator.close_and_trim(WEIGHTS_TAG)
    assert allocator.tag_bytes(WEIGHTS_TAG) - before < derived.numel() + (32 << 20)
    assert torch.cuda.memory_reserved() - reserved < checkpoint._WINDOW_BYTES


def test_concurrent_lookups_agree(shards, monkeypatch):
    monkeypatch.setattr(checkpoint, "_WINDOW_BYTES", 300)
    monkeypatch.setattr(checkpoint, "_CACHE_BYTES", 600)
    want = load_file(shards / "0.safetensors")
    weights = open_checkpoint(str(shards), device="cpu")
    wrong = []

    def look():
        for name, tensor in want.items():
            if not torch.equal(_raw(weights[name]), _raw(tensor)):
                wrong.append(name)

    threads = [threading.Thread(target=look) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not wrong


def test_a_name_can_differ_from_its_checkpoint_key(shards):
    path = str(shards / "0.safetensors")
    weights = LazySafetensors({"renamed": (path, "s0.t1")}, device="cpu")
    assert "renamed" in weights and "s0.t1" not in weights
    assert torch.equal(weights["renamed"], load_file(path)["s0.t1"])
    with pytest.raises(KeyError):
        weights["s0.t1"]


def test_a_directory_without_safetensors(tmp_path):
    assert open_checkpoint(str(tmp_path)) is None


def test_owned_experts_follow_the_map():
    assert list(owned_experts(None, 3)) == [(0, 0), (1, 1), (2, 2)]
    assert list(owned_experts(torch.tensor([-1, -1, 0, 1]), 4)) == [(2, 0), (3, 1)]


def test_only_owned_experts_are_loaded(monkeypatch):
    from gllm.models import weight_utils

    monkeypatch.setattr(weight_utils, "is_use_ep", lambda: True)
    weights = {f"{i}.{n}": torch.full((2, 4), 10.0 * i + k) for i in (2, 3) for k, n in enumerate(("gate", "up"))}
    dst = torch.zeros(2, 4, 4)
    load_fused_w13_per_expert(
        dst, weights, lambda i: f"{i}.gate", lambda i: f"{i}.up", torch.tensor([-1, -1, 0, 1]), 4)
    assert dst[:, ::2, 0].tolist() == [[20.0, 21.0], [30.0, 31.0]]
