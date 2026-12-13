import argparse
from types import SimpleNamespace

import pytest
import torch

import gllm.runtime.model_runner as model_runner_module
from gllm.entrypoints.cli_args import engine_argv
from gllm.entrypoints.cli_args import add_runtime_args
from gllm.runtime.model_runner import ModelRunner
from gllm.runtime.piecewise_cuda_graph import (
    PiecewiseCapture,
    PiecewiseGraphRunner,
)


def test_capture_sizes_preserve_dense_padding_policy():
    sizes = PiecewiseGraphRunner.build_capture_sizes(8192)
    assert len(sizes) == 67
    assert sizes[:6] == [1, 2, 4, 8, 16, 24]
    assert sizes[-5:] == [4096, 5120, 6144, 7168, 8192]

    non_power_of_two = PiecewiseGraphRunner.build_capture_sizes(6000)
    assert non_power_of_two[-1] == 6000
    assert PiecewiseGraphRunner.build_capture_sizes(0) == []


def test_piecewise_cuda_graph_defaults_on_for_cli_and_library():
    parser = argparse.ArgumentParser()
    add_runtime_args(parser)
    assert parser.parse_args([]).piecewise_cuda_graph == "on"
    # The offline engine starts workers with the CLI defaults.
    assert engine_argv() == []
    assert engine_argv(piecewise_cuda_graph=False) == ["--piecewise-cuda-graph", "off"]


def test_capture_registers_eager_break_without_executing_it(monkeypatch):
    events = []

    class _Graph:
        def capture_begin(self, pool=None):
            events.append(("begin", pool))

        def capture_end(self):
            events.append(("end", None))

        def replay(self):
            events.append(("graph", None))

        def pool(self):
            return "pool"

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _Graph)
    capture = PiecewiseCapture()
    capture._begin()
    eager_calls = []
    placeholder = torch.zeros(2, 4)

    result = capture.add_eager(
        lambda: eager_calls.append("eager"),
        capture_result=placeholder,
    )

    assert result is placeholder
    assert eager_calls == []
    assert capture.num_eager_breaks == 1
    capture._end()
    # Capture must not replay graph segments before the outer custom-AR
    # context has registered their cross-rank buffers.
    assert [event[0] for event in events] == ["begin", "end", "begin", "end"]
    capture.replay()
    assert eager_calls == ["eager"]
    assert [event[0] for event in events] == [
        "begin",
        "end",
        "begin",
        "end",
        "graph",
        "graph",
    ]


def _backend_validation_runner(requested):
    runner = ModelRunner.__new__(ModelRunner)
    runner.attention_backend = requested
    runner.model_max_length = 128
    runner.max_running_seqs = 8
    runner.page_size = 16
    runner.use_mla = False
    runner.model_loader = SimpleNamespace(config=SimpleNamespace())
    return runner


def test_flashinfer_kernel_probe_failure_falls_back_to_fa4(monkeypatch):
    attempts = []

    class _Backend:
        def __init__(self, name):
            self.name = name

        def smoke_test(self, page_size):
            attempts.append((self.name, page_size))
            if self.name == "flashinfer":
                raise RuntimeError("Unsupported architecture")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        model_runner_module,
        "create_qkv_attention_backend",
        lambda name, *_: _Backend(name),
    )
    monkeypatch.setattr(
        model_runner_module, "propagate_serving_config", lambda config: None
    )

    runner = _backend_validation_runner("flashinfer")
    runner.verify_config()
    assert runner.attention_backend == "fa4"
    assert runner._validated_qkv_attention_backend.name == "fa4"
    assert attempts == [("flashinfer", 16)]


def test_auto_backend_keeps_fa4_without_allocating_flashinfer(monkeypatch):
    created = []

    class _Backend:
        def __init__(self, name):
            self.name = name

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(
        model_runner_module,
        "create_qkv_attention_backend",
        lambda name, *_: created.append(name) or _Backend(name),
    )
    monkeypatch.setattr(
        model_runner_module, "propagate_serving_config", lambda config: None
    )

    runner = _backend_validation_runner("auto")
    runner.verify_config()
    assert runner.attention_backend == "fa4"
    assert created == ["fa4"]


@pytest.mark.parametrize(("capability", "requested"), [((8, 0), "auto"), ((8, 9), "flashinfer")])
def test_sm8x_selects_and_probes_fa3(monkeypatch, capability, requested):
    attempts = []
    backend = SimpleNamespace(name="fa3", smoke_test=lambda page: attempts.append(page))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.setattr(model_runner_module, "propagate_serving_config", lambda _: None)

    def create(name, *_):
        assert name == "fa3"
        return backend

    monkeypatch.setattr(model_runner_module, "create_qkv_attention_backend", create)
    runner = _backend_validation_runner(requested)
    runner.verify_config()
    assert (
        runner.attention_backend
        == runner.model_loader.config.attention_backend
        == "fa3"
    )
    assert runner._validated_qkv_attention_backend is backend
    assert attempts == [16]


def test_sm8x_failed_fa3_probe_reports_all_backends(monkeypatch):
    def fail(_):
        raise RuntimeError("wheel missing SM80 kernel")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        model_runner_module,
        "create_qkv_attention_backend",
        lambda *_: SimpleNamespace(smoke_test=fail),
    )
    runner = _backend_validation_runner("auto")
    with pytest.raises(RuntimeError, match="No runnable paged-QKV") as exc:
        runner.verify_config()
    assert "wheel missing SM80 kernel" in str(exc.value)
    assert "fa4:" in str(exc.value)
    assert "flashinfer:" in str(exc.value)
