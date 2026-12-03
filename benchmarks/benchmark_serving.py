"""Concurrency-capped serving throughput / latency benchmark for gLLM.

Drives synthetic load against an OpenAI-compatible ``/v1/completions``
endpoint (the route the Rust frontend serves) using the request functions
already defined in ``benchmarks/backend_request_func.py``: each request
streams and records time-to-first-token, per-token inter-token latencies and
end-to-end latency (``RequestFuncOutput``). At most ``--concurrency`` requests
are in flight at any time (``asyncio.Semaphore``); after the run the recorded
outputs are reduced into request / output-token / total-token throughput and
mean / median / p99 TTFT, pooled ITL and request latency.

The completions payload sends ``ignore_eos: True`` and
``max_tokens: output_len``, so every successful request emits exactly
``--output-len`` tokens; token throughputs are therefore computed from the
requested lengths.

The aggregation lives in pure functions (``percentile``,
``compute_metrics``) over duck-typed records, so it is unit-testable without
a server, GPU or network (see ``tests/test_benchmark_serving_metrics.py``).
The aiohttp-dependent ``backend_request_func`` import stays lazy so that
importing this module for its metric functions pulls no HTTP stack.

Example:
    python benchmarks/benchmark_serving.py \
        --model /path/to/Qwen3-8B --host 127.0.0.1 --port 8000 \
        --num-prompts 64 --input-len 512 --output-len 128 --concurrency 16 \
        --save-json result.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from typing import Optional, Sequence

# Synthetic prompt vocabulary. One word plus its separating space tokenizes
# to roughly one token for BPE vocabularies, so ``input_len`` words make a
# prompt of approximately ``input_len`` tokens without loading a tokenizer
# (the benchmark client must not require the model's HF files).
_WORD_BANK = (
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliett", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
    "xray", "yankee", "zulu", "lorem", "ipsum", "dolor", "sit", "amet", "the",
)


def make_prompt(input_len: int, rng: random.Random) -> str:
    """Synthetic prompt of roughly ``input_len`` whitespace-separated words."""
    return " ".join(rng.choice(_WORD_BANK) for _ in range(input_len))


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    """``pct``-th percentile (0-100) with linear interpolation; None if empty."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo))


def _stats(values: Sequence[float]) -> dict:
    """mean / median / p99 of a sample; all None when the sample is empty."""
    if not values:
        return {"mean": None, "median": None, "p99": None}
    return {
        "mean": sum(values) / len(values),
        "median": percentile(values, 50),
        "p99": percentile(values, 99),
    }


def compute_metrics(outputs, output_lens, duration, input_lens=None) -> dict:
    """Reduce per-request records into aggregate serving metrics.

    Pure function: no I/O, no GPU. ``outputs`` are duck-typed records carrying
    ``success`` (bool), ``ttft`` (float), ``itl`` (list of floats) and
    ``latency`` (float) -- exactly the fields ``RequestFuncOutput`` records.
    ``output_lens`` / ``input_lens`` are the requested per-request token counts
    aligned with ``outputs``. Failed requests are excluded from every latency
    statistic and contribute no tokens, but are counted in the failure
    summary.
    """
    num_prompts = len(outputs)
    if len(output_lens) != num_prompts:
        raise ValueError(
            f"output_lens ({len(output_lens)}) must align with outputs ({num_prompts})"
        )
    if input_lens is None:
        input_lens = [getattr(o, "prompt_len", 0) for o in outputs]
    elif len(input_lens) != num_prompts:
        raise ValueError(
            f"input_lens ({len(input_lens)}) must align with outputs ({num_prompts})"
        )
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")

    ok = [i for i, o in enumerate(outputs) if getattr(o, "success", False)]
    total_input = sum(input_lens[i] for i in ok)
    total_output = sum(output_lens[i] for i in ok)
    ttfts = [float(getattr(outputs[i], "ttft", 0.0)) for i in ok]
    itls = [
        float(gap)
        for i in ok
        for gap in (getattr(outputs[i], "itl", None) or [])
    ]
    latencies = [float(getattr(outputs[i], "latency", 0.0)) for i in ok]

    return {
        "num_prompts": num_prompts,
        "num_success": len(ok),
        "num_failed": num_prompts - len(ok),
        "duration_s": duration,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "request_throughput": len(ok) / duration,
        "output_throughput": total_output / duration,
        "total_throughput": (total_input + total_output) / duration,
        "ttft_s": _stats(ttfts),
        "itl_s": _stats(itls),
        "request_latency_s": _stats(latencies),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="gLLM serving throughput / latency benchmark"
    )
    p.add_argument(
        "--backend",
        type=str,
        default="gllm",
        help="Request backend key from backend_request_func.ASYNC_REQUEST_FUNCS "
        "(default: gllm, the OpenAI-compatible completions client)",
    )
    p.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name/path the server expects in the completions payload",
    )
    p.add_argument("--host", type=str, default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--num-prompts",
        type=int,
        default=32,
        help="Total number of requests to issue",
    )
    p.add_argument(
        "--input-len",
        type=int,
        default=128,
        help="Approximate prompt token count of each synthetic request",
    )
    p.add_argument(
        "--output-len",
        type=int,
        default=128,
        help="Generated tokens per request (ignore_eos enforces exactly this many)",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Maximum number of requests in flight at any time",
    )
    p.add_argument("--seed", type=int, default=0, help="Prompt RNG seed")
    p.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Write the run configuration and computed metrics to this JSON file",
    )
    return p


def _load_backend(backend: str):
    """Import benchmarks/backend_request_func.py lazily (it pulls aiohttp)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import backend_request_func

    if backend not in backend_request_func.ASYNC_REQUEST_FUNCS:
        raise SystemExit(
            f"unknown backend {backend!r}; available: "
            f"{sorted(backend_request_func.ASYNC_REQUEST_FUNCS)}"
        )
    return backend_request_func


async def run_benchmark(args) -> dict:
    """Issue exactly ``args.num_prompts`` requests, at most ``args.concurrency``
    in flight, and return the computed metrics for the recorded outputs."""
    backend = _load_backend(args.backend)
    request_func = backend.ASYNC_REQUEST_FUNCS[args.backend]
    api_url = f"http://{args.host}:{args.port}/v1/completions"
    semaphore = asyncio.Semaphore(args.concurrency)
    rng = random.Random(args.seed)

    async def send_one():
        request = backend.RequestFuncInput(
            prompt=make_prompt(args.input_len, rng),
            api_url=api_url,
            prompt_len=args.input_len,
            output_len=args.output_len,
            model=args.model,
        )
        async with semaphore:
            return await request_func(request)

    start = time.perf_counter()
    outputs = await asyncio.gather(
        *(send_one() for _ in range(args.num_prompts))
    )
    duration = time.perf_counter() - start

    return compute_metrics(
        list(outputs),
        [args.output_len] * args.num_prompts,
        duration,
        [args.input_len] * args.num_prompts,
    )


def print_summary(metrics: dict) -> None:
    print(f"Successful requests: {metrics['num_success']}")
    print(f"Failed requests:     {metrics['num_failed']}")
    print(f"Duration (s):        {metrics['duration_s']:.3f}")
    print(f"Request throughput:  {metrics['request_throughput']:.3f} req/s")
    print(f"Output throughput:   {metrics['output_throughput']:.3f} tok/s")
    print(f"Total throughput:    {metrics['total_throughput']:.3f} tok/s")
    for name, key in (
        ("TTFT", "ttft_s"),
        ("ITL", "itl_s"),
        ("Request latency", "request_latency_s"),
    ):
        stats = metrics[key]
        if stats["mean"] is None:
            print(f"{name}: no successful samples")
            continue
        print(
            f"{name}: mean {stats['mean']:.4f} s | "
            f"median {stats['median']:.4f} s | p99 {stats['p99']:.4f} s"
        )


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    if min(args.num_prompts, args.input_len, args.output_len, args.concurrency) <= 0:
        raise SystemExit(
            "--num-prompts, --input-len, --output-len and --concurrency must be positive"
        )
    metrics = asyncio.run(run_benchmark(args))
    print_summary(metrics)
    if args.save_json:
        with open(args.save_json, "w") as f:
            json.dump({"config": vars(args), "metrics": metrics}, f, indent=2)
        print(f"Saved results to {args.save_json}")


if __name__ == "__main__":
    main()
