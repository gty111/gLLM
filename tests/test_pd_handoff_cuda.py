"""Opt in with PD_MODEL (local BF16 Qwen3 GQA checkpoint), NIXL and two visible FA3 GPUs."""

import json
import multiprocessing as mp
import os
from itertools import chain
from pathlib import Path
from time import monotonic

import pytest

from pd_process import wait_workers, workers


# Prompt length and output budget. The last case stops on the first greedy token.
CASES = [(32, 8), (33, 8), (32, 1), (32, 8)]
TIMEOUT = 900


def _build():
    import torch

    from gllm.disagg.pd_manager import build_pd_worker
    from gllm.distributed.wire import decode_output
    from gllm.runtime.config import EngineConfig

    config = EngineConfig(
        model_path=os.environ["PD_MODEL"], maxd=4, maxp=128, model_max_length=256,
        gpu_memory_util=0.20, page_size=16, attention_backend="fa3",
        enable_prefix_caching=False, speculative_backend="none",
        disable_cuda_graph=True, piecewise_cuda_graph=False, sleep_mode=False,
    )
    events = []
    worker = build_pd_worker(config, lambda data: events.append(decode_output(data)))
    mm = worker.model_runner.memory_manager
    assert mm.dtype == mm.kv_dtype == torch.bfloat16 and mm.page_size == 16
    assert worker.model_runner.attention_backend == "fa3"
    return worker, events


def _request(sid, prompt, limit, stops):
    from gllm.distributed.comm import IPCPackage
    from gllm.distributed.wire import decode_input, encode_input
    from gllm.runtime.sequence import GenerationSequence

    seq = GenerationSequence(sid, prompt, stops, limit, temperature=0, top_p=1, ignore_eos=not stops)
    request, = decode_input(encode_input(IPCPackage([seq]))).schedule_lists
    return request


def _collect(worker, events, free, sid, *, owner):
    import torch

    if worker.model_runner.memory_manager.segment.k_cache[0].is_cuda:
        torch.cuda.synchronize()
    core = worker.core
    core.check()
    assert core.idle() and core.num_live_requests() == 0 and core.num_preempted() == 0
    assert core.num_free_pages() == free
    assert not worker._waiting and not worker._by_req and not worker._launched
    tokens, finished = [], []
    for event in events:
        assert not event.request_errors, event.request_errors
        for seq_id, row in zip(event.act_schedule_ids, event.next_tokens, strict=True):
            assert seq_id == sid and not finished
            tokens.extend(row if isinstance(row, list) else [row])
        finished.extend(event.free_ids)
    events.clear()
    assert finished == ([sid] if owner else [])
    assert bool(tokens) == owner
    return tokens


def _run_worker(role, gpu, pipes, output, build):
    # Spawn a fresh interpreter and select the device before importing the engine.
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["HF_HUB_OFFLINE"] = "1"
    from gllm.disagg.pd_manager import PDManager

    worker, events = build()
    free = worker.core.num_free_pages()
    baseline, actual = [], []
    if role == "P":
        text = "Explain why the sky looks blue on a clear day. " * 10
        prompt = worker.model_runner.tokenizer.encode(text, add_special_tokens=False)
        assert len(prompt) >= 33
    for sid, ((n, limit), pipe) in enumerate(zip(CASES, pipes, strict=True), 1):
        endpoint = PDManager(pipe, timeout=TIMEOUT)
        split = sid <= 2  # Both one-token cases must finish entirely on P.
        if role == "P":
            stops = baseline[0][:1] if sid == 4 else []
            worker.admit([_request(sid, prompt[:n], limit, stops)])
            while not worker.core.idle():
                worker.core.tick(worker)
                worker._publish()
            ids = _collect(worker, events, free, sid, owner=True)
            if stops:
                assert ids == stops
            else:
                assert len(ids) == limit
            baseline.append(ids)
            status = worker.run_pd_prefill(endpoint, _request(sid, prompt[:n], limit, stops))
            owner = not split
        else:
            status = worker.run_pd_decode(endpoint)
            owner = split
        assert status is (True if split else None), (role, sid, endpoint.rejection_reason, endpoint.copy_error)
        actual.append(_collect(worker, events, free, sid, owner=owner))
    output.write_text(json.dumps((baseline, actual)))


def _run_pair(tmp_path, devices, build):
    ctx = mp.get_context("spawn")
    pairs = [ctx.Pipe() for _ in CASES]
    children = []
    for role, gpu, pipes in zip(("P", "D"), devices, zip(*pairs), strict=True):
        children.append(ctx.Process(name=role, target=_run_worker, args=(role, gpu, pipes, tmp_path / role, build)))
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
    return (_NIXL_AVAILABLE and len(devices) == len(set(devices)) == 2 and torch.cuda.device_count() == 2
            and all(torch.cuda.get_device_capability(i)[0] in (8, 9) for i in range(2)))


@pytest.mark.skipif("not _dual_available()", reason="requires NIXL, PD_MODEL and two explicitly visible FA3 GPUs")
def test_pd_handoff_dual_cuda(tmp_path):
    model = Path(os.environ["PD_MODEL"])
    config = json.loads((model / "config.json").read_text())
    assert config["architectures"] == ["Qwen3ForCausalLM"]
    assert config["num_attention_heads"] > config["num_key_value_heads"] > 0
    assert not config.get("quantization_config") and not config.get("auto_map")
    _run_pair(tmp_path, os.environ["CUDA_VISIBLE_DEVICES"].split(","), _build)
