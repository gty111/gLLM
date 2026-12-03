"""CPU-only tests for the pure metric functions of benchmark_serving.

Loads ``benchmarks/benchmark_serving.py`` directly by path so the test needs
no server, GPU, network or installed ``gllm`` package: the module keeps its
aiohttp-dependent ``backend_request_func`` import lazy, and the metric
functions are pure functions over duck-typed records.
"""

import importlib.util
import random
from dataclasses import dataclass, field
from pathlib import Path

import pytest


def _load_benchmark_serving():
    path = (
        Path(__file__).resolve().parent.parent
        / "benchmarks"
        / "benchmark_serving.py"
    )
    spec = importlib.util.spec_from_file_location("benchmark_serving", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bs = _load_benchmark_serving()


@dataclass
class Record:
    """Duck-typed stand-in for backend_request_func.RequestFuncOutput."""

    success: bool
    ttft: float
    itl: list = field(default_factory=list)
    latency: float = 0.0


def test_percentile_linear_interpolation():
    assert bs.percentile([], 99) is None
    assert bs.percentile([7.0], 99) == pytest.approx(7.0)
    values = list(range(1, 101))  # 1..100
    assert bs.percentile(values, 50) == pytest.approx(50.5)
    # rank = 99 * 0.99 = 98.01 -> 99 + (100 - 99) * 0.01
    assert bs.percentile(values, 99) == pytest.approx(99.01)


def test_compute_metrics_throughputs_and_latency_stats():
    records = [
        Record(True, 0.5, [0.1, 0.1, 0.2], 0.8),
        Record(True, 1.0, [0.2, 0.2], 1.4),
        Record(True, 2.0, [0.3], 2.3),
        Record(False, 100.0, [50.0], 150.0),
    ]
    metrics = bs.compute_metrics(records, [8, 8, 8, 8], 3.0, [32, 32, 32, 32])

    assert metrics["num_prompts"] == 4
    assert metrics["num_success"] == 3
    assert metrics["num_failed"] == 1
    # 3 successful requests / 3.0 s; 24 output tokens / 3.0 s;
    # (96 input + 24 output) tokens / 3.0 s.
    assert metrics["request_throughput"] == pytest.approx(1.0)
    assert metrics["output_throughput"] == pytest.approx(8.0)
    assert metrics["total_throughput"] == pytest.approx(40.0)

    ttft = metrics["ttft_s"]
    assert ttft["mean"] == pytest.approx(3.5 / 3)
    assert ttft["median"] == pytest.approx(1.0)
    # rank = 2 * 0.99 = 1.98 -> 1.0 + (2.0 - 1.0) * 0.98
    assert ttft["p99"] == pytest.approx(1.98)

    itl = metrics["itl_s"]
    assert itl["mean"] == pytest.approx(1.1 / 6)
    assert itl["median"] == pytest.approx(0.2)
    # rank = 5 * 0.99 = 4.95 -> 0.2 + (0.3 - 0.2) * 0.95
    assert itl["p99"] == pytest.approx(0.295)

    latency = metrics["request_latency_s"]
    assert latency["mean"] == pytest.approx(1.5)
    assert latency["median"] == pytest.approx(1.4)
    assert latency["p99"] == pytest.approx(2.282)


def test_failed_requests_excluded_from_percentiles_but_counted():
    ok = Record(True, 0.5, [0.05], 0.6)
    failed = Record(False, 100.0, [50.0], 150.0)
    metrics = bs.compute_metrics([ok, failed], [4, 4], 1.0, [1, 1])

    # The failed record's huge timings must not leak into any percentile.
    assert metrics["ttft_s"]["p99"] == pytest.approx(0.5)
    assert metrics["itl_s"]["p99"] == pytest.approx(0.05)
    assert metrics["request_latency_s"]["p99"] == pytest.approx(0.6)
    # ...but it is still counted in the failure summary and contributes no
    # tokens to the throughput totals.
    assert metrics["num_failed"] == 1
    assert metrics["num_success"] == 1
    assert metrics["total_output_tokens"] == 4
    assert metrics["total_input_tokens"] == 1
    assert metrics["output_throughput"] == pytest.approx(4.0)


def test_all_failed_run_reports_empty_stats():
    metrics = bs.compute_metrics(
        [Record(False, 1.0, [1.0], 2.0)], [8], 2.0, [16]
    )
    assert metrics["num_failed"] == 1
    assert metrics["num_success"] == 0
    assert metrics["request_throughput"] == pytest.approx(0.0)
    assert metrics["output_throughput"] == pytest.approx(0.0)
    assert metrics["ttft_s"] == {"mean": None, "median": None, "p99": None}
    assert metrics["itl_s"]["mean"] is None
    assert metrics["request_latency_s"]["p99"] is None


def test_compute_metrics_rejects_misaligned_and_invalid_inputs():
    record = Record(True, 1.0, [], 1.0)
    with pytest.raises(ValueError):
        bs.compute_metrics([record], [1, 2], 1.0)
    with pytest.raises(ValueError):
        bs.compute_metrics([record], [1], 1.0, [1, 2])
    with pytest.raises(ValueError):
        bs.compute_metrics([record], [1], 0.0)


def test_make_prompt_word_count_and_determinism():
    prompt = bs.make_prompt(10, random.Random(7))
    assert len(prompt.split()) == 10
    assert bs.make_prompt(10, random.Random(7)) == prompt
