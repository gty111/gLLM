"""Opt in with PD_MODEL (local BF16 Qwen3 GQA checkpoint), NIXL and two visible GPUs."""

import json
import multiprocessing as mp
import os
import socket
from itertools import chain
from pathlib import Path
from time import monotonic

import pytest

from pd_process import wait_workers, workers


# Prompt length and output budget. The fourth case stops on the first greedy token.
CASES = [(32, 8), (33, 8), (32, 1), (32, 8), (240, 16)]
TIMEOUT = 900


def _build(mode):
    import torch

    from frontend_wire import decode_output
    from gllm.runtime.config import EngineConfig
    from gllm.workers.pd_worker import _build_pd_worker, _choose_fixed_cache, build_pd_worker

    graphs = mode == "graphs"
    config = EngineConfig(
        model_path=os.environ["PD_MODEL"], maxd=4, maxp=128, model_max_length=256,
        gpu_memory_util=0.20, page_size=16,
        enable_prefix_caching=False, speculative_backend="none",
        disable_cuda_graph=not graphs, piecewise_cuda_graph=graphs, sleep_mode=False,
    )
    events = []

    def emit(data):
        events.append(decode_output(data))

    if mode == "auto":
        fixed, _ = _choose_fixed_cache(config)
        worker = build_pd_worker(config, emit)
    else:
        fixed = mode != "vmm"
        worker = _build_pd_worker(config, emit, fixed_kv_cache=fixed)
    mm = worker.model_runner.memory_manager
    assert mm.fixed_cache == fixed
    assert worker.core.num_free_pages() >= 16
    if graphs:
        assert worker.model_runner.graphs.decode and worker.model_runner.graphs.piecewise.size_to_graph
    assert mm.dtype == mm.kv_dtype == torch.bfloat16 and mm.page_size == 16
    return worker, events


def _request(sid, prompt, limit, stops):
    from gllm._worker import Request

    return Request(sid, prompt, stops, limit, temperature=0, top_p=1, ignore_eos=not stops)


def _collect(worker, events, free, sid, *, owner):
    import torch

    if worker.model_runner.memory_manager.segment.k_cache[0].is_cuda:
        torch.cuda.synchronize()
    core = worker.core
    core.check()
    assert core.idle() and core.num_live_requests() == 0 and core.num_preempted() == 0
    assert core.num_free_pages() == free
    assert not core.num_records() and not worker._launched
    tokens, finished = [], []
    for event in events:
        assert not event.errors, event.errors
        for seq_id, row in zip(event.seq_ids, event.tokens, strict=True):
            assert seq_id == sid and not finished
            tokens.extend(row if isinstance(row, list) else [row])
        finished.extend(event.finished)
    events.clear()
    assert finished == ([sid] if owner else [])
    assert bool(tokens) == owner
    return tokens


def _run_worker(role, gpu, ends, output, mode):
    # Spawn a fresh interpreter and select the device before importing the engine.
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["HF_HUB_OFFLINE"] = "1"
    from gllm._worker import Handoff

    worker, events = _build(mode)
    free = worker.core.num_free_pages()
    baseline, actual = [], []
    if role == "P":
        text = "Explain why the sky looks blue on a clear day. " * 30
        prompt = worker.model_runner.tokenizer.encode(text, add_special_tokens=False)
        assert len(prompt) >= max(n for n, _ in CASES)
    for sid, ((n, limit), end) in enumerate(zip(CASES, ends, strict=True), 1):
        handoff = Handoff(end, timeout=TIMEOUT)
        split = sid not in (3, 4)  # Both one-token cases must finish entirely on P.
        if role == "P":
            stops = baseline[0][:1] if sid == 4 else []
            worker.core.add_request(_request(sid, prompt[:n], limit, stops))
            while not worker.core.idle():
                worker._step()
            ids = _collect(worker, events, free, sid, owner=True)
            if stops:
                assert ids == stops
            else:
                assert len(ids) == limit
            baseline.append(ids)
            status = worker.prefill(handoff, _request(sid, prompt[:n], limit, stops))
            owner = not split
        else:
            status = worker.decode(handoff)
            owner = split
        assert status is (True if split else None), (role, sid, handoff.reason)
        actual.append(_collect(worker, events, free, sid, owner=owner))
    output.write_text(json.dumps((baseline, actual)))


def _run_pair(tmp_path, devices, mode):
    ctx = mp.get_context("spawn")
    pairs = [socket.socketpair() for _ in CASES]
    children = []
    for role, gpu, ends in zip(("P", "D"), devices, zip(*pairs), strict=True):
        children.append(ctx.Process(name=role, target=_run_worker, args=(role, gpu, ends, tmp_path / role, mode)))
    deadline = monotonic() + TIMEOUT
    with workers(*children, close=chain.from_iterable(pairs)):
        wait_workers(children, deadline)

    # Only read completed files after both processes have exited successfully.
    expected, source = json.loads((tmp_path / "P").read_text())
    _, target = json.loads((tmp_path / "D").read_text())
    for sid, (want, left, right) in enumerate(zip(expected, source, target, strict=True), 1):
        assert left + right == want, (sid, want, left, right)
        print("MATCH", sid, "N", CASES[sid - 1][0], "tokens", want, "owner", "P" if left else "D")


def _dual_available():
    if not os.environ.get("PD_MODEL"):
        return False
    import torch
    from gllm.transfer.nixl_transfer import _NIXL_AVAILABLE

    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    return _NIXL_AVAILABLE and len(devices) == len(set(devices)) == 2 and torch.cuda.device_count() == 2


@pytest.mark.skipif("not _dual_available()", reason="requires NIXL, PD_MODEL and two explicitly visible GPUs")
@pytest.mark.parametrize("mode", ["auto", "vmm", "eager", "graphs"])
def test_pd_handoff_dual_cuda(tmp_path, mode):
    model = Path(os.environ["PD_MODEL"])
    config = json.loads((model / "config.json").read_text())
    assert config["architectures"] == ["Qwen3ForCausalLM"]
    assert config["num_attention_heads"] > config["num_key_value_heads"] > 0
    assert not config.get("quantization_config") and not config.get("auto_map")
    _run_pair(tmp_path, os.environ["CUDA_VISIBLE_DEVICES"].split(","), mode)
