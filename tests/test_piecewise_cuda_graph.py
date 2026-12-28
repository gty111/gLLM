import argparse
import gc
from itertools import product
from types import SimpleNamespace

import pytest
import torch

import gllm.runtime.model_runner as model_runner_module
from gllm.entrypoints.cli_args import engine_argv
from gllm.entrypoints.cli_args import add_runtime_args
from gllm.runtime.dp_step import DraftGraph, ReplicaStep, filler_step
from gllm.runtime.graph_capture import GraphBuckets, GraphRecording, PausedGC
from gllm.runtime.mixed_graph import MixedGraphLayout
from gllm.runtime.model_runner import ModelRunner, OverlapModelRunner
from gllm.runtime.piecewise_cuda_graph import PiecewiseGraphRunner, piecewise_dynamic_tensor
from gllm.speculative.drafter import Drafter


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


def test_no_garbage_collection_starts_during_a_capture():
    """One that frees CUDA objects would invalidate the capture."""
    class Cycle:
        def __init__(self, freed):
            self.me, self.freed = self, freed

        def __del__(self):
            self.freed.append(1)

    freed, threshold = [], gc.get_threshold()
    gc.collect()
    gc.set_threshold(1, 1, 1)
    with PausedGC():
        with PausedGC():  # a runner's capture within the engine's
            Cycle(freed)
        garbage = [[] for _ in range(1000)]
        assert not freed and not gc.isenabled()
    garbage += [[] for _ in range(1000)]
    gc.set_threshold(*threshold)
    assert freed and gc.isenabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_bucket_capture_survives_collectable_cuda_graphs():
    """Dead graphs in reference cycles wait until the capture is over."""
    def dead_graph():
        graph, x = torch.cuda.CUDAGraph(), torch.zeros(8, device="cuda")
        with torch.cuda.graph(graph):
            y = x + 1
        cycle = [graph, x, y]
        cycle.append(cycle)

    calls = []

    def model(input_data, hidden):
        calls.append(1)
        if len(calls) == 2:  # after the warm-up: the capture
            gc.set_threshold(100, 1, 1)
        # Many container allocations: enough to start a collection.
        churn = [[i] for i in range(2000)]
        return hidden + len(churn)

    gc.collect()
    threshold = gc.get_threshold()
    gc.set_threshold(1 << 30)
    dead_graph()
    runner, stream = PiecewiseGraphRunner(model, [8]), torch.cuda.Stream()
    with torch.cuda.stream(stream):
        runner.capture_bucket(torch.arange(8), torch.zeros(8, 4, device="cuda"))
    gc.set_threshold(*threshold)
    assert 8 in runner.size_to_graph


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
    eager_calls = []
    with GraphRecording("pool") as recording:
        recording.add_eager(lambda: eager_calls.append("eager"))
        assert eager_calls == []
    assert (recording.num_graphs, recording.num_eager_breaks) == (2, 1)
    # Capture must not replay graph segments before the outer custom-AR
    # context has registered their cross-rank buffers.
    assert events == [("begin", "pool"), ("end", None)] * 2
    recording.replay()
    assert eager_calls == ["eager"]
    assert [event[0] for event in events] == [
        "begin",
        "end",
        "begin",
        "end",
        "graph",
        "graph",
    ]



def test_full_graph_buckets_share_a_pool_and_pick_the_smallest_fit(monkeypatch):
    pools = []

    class _Graph:
        def capture_begin(self, pool=None):
            pools.append(pool)

        def capture_end(self):
            pass

        def replay(self):
            replayed.append(len(pools))

    replayed, forwards = [], []
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _Graph)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    graphs = GraphBuckets()
    assert graphs.bucket_for(1) is None
    for size in (20, 16, 8):
        graphs.capture(size, lambda: forwards.append(size), "pool")
    assert forwards == [20, 16, 8] and pools == ["pool"] * 3
    assert [graphs.bucket_for(n) for n in (1, 8, 9, 17, 21)] == [8, 8, 16, 20, None]
    graphs[8].replay()
    assert len(replayed) == 1


def test_follower_reads_the_leader_output_in_place(monkeypatch):
    """A follower replays after its leader on the leader's buckets, pool and
    output buffer; a cache-only forward has no output buffer."""

    class _Graph:
        """Records nothing: replay re-runs the captured Python callable."""

        def __init__(self):
            self.fn = None

        def capture_begin(self, pool=None):
            pass

        def capture_end(self):
            pass

        def replay(self):
            pass

        def pool(self):
            return "pool"

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _Graph)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    data = SimpleNamespace(slot_mapping=torch.zeros(8, dtype=torch.int64))
    seen = []
    leader = PiecewiseGraphRunner(lambda _d, h: h * 2, [4, 8])
    leader.capture_bucket(data, torch.ones(8, 3))
    follower = PiecewiseGraphRunner.follow(leader, lambda _d, h: seen.append(h))
    assert follower.capture_sizes == leader.capture_sizes
    assert follower.pool is leader.pool
    assert follower.buffers is leader.buffers
    assert follower.static_inputs is leader.static_outputs
    follower.capture_bucket(data, leader.static_outputs[0][:8])
    leader.capture_bucket(data, torch.ones(4, 3))
    follower.capture_bucket(data, leader.static_outputs[0][:4])
    # The capture saw the leader's buffer itself, not a copy of it.
    assert all(h.data_ptr() == leader.static_outputs[0].data_ptr() for h in seen)

    out = leader.run(data, torch.full((3, 3), 5.0))
    assert out.data_ptr() == leader.static_outputs[0].data_ptr()
    before = leader.static_outputs[0].clone()
    assert follower.run(data, out) is True
    # In place: the follower neither copied nor zeroed the padding row.
    assert torch.equal(leader.static_outputs[0], before)
    # Padding rows skip the cache write.
    assert data.slot_mapping[3:4].tolist() == [-1]
    # An eager leader's output is copied in.
    assert follower.run(data, torch.full((2, 3), 7.0)) is True
    assert leader.static_outputs[0][:2].eq(7).all() and leader.static_outputs[0][2:4].eq(0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_pipeline_stage_replays_hidden_states_and_residual():
    """A stage reads and returns the (hidden, residual) pair, across an eager
    break, for a batch smaller than its bucket."""
    def stage(input_data, hidden, residual):
        hidden, residual = piecewise_dynamic_tensor(
            lambda x: x + input_data.offset, hidden * 2, residual + hidden
        )
        return hidden - residual, residual

    data = SimpleNamespace(offset=0.0, slot_mapping=torch.zeros(8, dtype=torch.int64))
    runner, stream = PiecewiseGraphRunner(stage, [4, 8]), torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for bucket in (8, 4):
            zeros = torch.zeros(bucket, 3, device="cuda")
            runner.capture_bucket(data, zeros, zeros.clone())
        for n, data.offset in ((3, 1.0), (7, 2.0)):
            hidden, residual = torch.rand(2, n, 3, device="cuda")
            expected = stage(data, hidden, residual)
            actual = runner.run(data, hidden, residual)
            assert len(actual) == 2
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got, want)
    # The stage's output buffers are its own, not the received activations.
    assert not {t.data_ptr() for t in runner.static_inputs} & {
        t.data_ptr() for t in runner.static_outputs}


def test_dp_replicas_choose_one_graph_from_the_same_rows():
    """Every replica replays the same graph or none does: a pure decode step
    of all of them the decode graph, else a piecewise bucket that takes each
    replica's rows."""
    runner = PiecewiseGraphRunner(None, [8, 16, 32])
    runner.size_to_graph = {8: object(), 16: object(), 32: object()}
    layout = object.__new__(MixedGraphLayout)
    layout.width, layout.bounds = 1, lambda bucket: (bucket, 2)
    runner.mixed_graph = layout
    mr = object.__new__(OverlapModelRunner)
    vars(mr).update(
        decode_graphs=GraphBuckets({4: object()}), verify_graphs=GraphBuckets(),
        _piecewise_generic_on=True, _piecewise_runner=runner, mtp_enabled=False,
    )

    def plan(*rows):
        planned = mr.plan_dp_step([(tokens, decodes, 0, prefills) for tokens, decodes, prefills in rows])
        assert planned.drafts == ()
        return planned.target and planned.target[:2]

    idle = (1, 1, 0)
    assert plan((3, 3, 0), idle) == ("decode", 4)
    assert plan((6, 6, 0), idle) == ("piecewise", 8)
    assert plan((3, 3, 0), (20, 0, 1)) == plan((20, 0, 1), (3, 3, 0)) == ("piecewise", 32)
    assert plan((20, 0, 3), idle) is None  # too many prefill rows for one replica
    assert plan((1, 0, 1), idle) is None  # a lone one-token prompt
    assert plan((33, 0, 1), idle) is None
    mr._piecewise_generic_on = False
    assert plan((20, 0, 1), idle) is None


def test_dp_replicas_speculate_on_graphs_they_all_hold():
    k, sampled, penalized = 3, 1, 2
    runner = PiecewiseGraphRunner(None, [32, 64])
    runner.size_to_graph = {32: object(), 64: object()}
    layout = object.__new__(MixedGraphLayout)
    layout.width, layout.bounds = 1 + k, lambda bucket: (bucket // (1 + k), 8)
    runner.mixed_graph = layout
    drafter = Drafter()
    drafter.runs_experts = True
    for mode in product((False, True), repeat=2):
        drafter.graphs(sampled=mode[0], penalized=mode[1]).update({4: object(), 8: object()})
    mr = object.__new__(OverlapModelRunner)
    vars(mr).update(
        decode_graphs=GraphBuckets({4: object(), 8: object()}),
        verify_graphs=GraphBuckets({4: object()}), _drafter=drafter,
        _piecewise_generic_on=False, _piecewise_runner=runner, mtp_enabled=True,
        speculative_num_draft_tokens=k,
    )
    verify = lambda n, mode=0: ReplicaStep(n * (1 + k), verifies=n, drafts=n, mode=mode)
    decode = lambda n: ReplicaStep(n, decodes=n)
    prompt = ReplicaStep(20, prefills=1)

    def plan(*steps):
        # An idle replica runs what fits next to the others.
        steps = [step or filler_step([s for s in steps if s], mr.verify_width) for step in steps]
        planned = mr.plan_dp_step(steps)
        assert planned == mr.plan_dp_step(steps[::-1])._replace(steps=planned.steps)
        return planned.drafts, planned.target

    greedy, none = (DraftGraph(4, False, False),), ()
    assert plan(verify(3), verify(1)) == (greedy, ("verify", 4, 16))
    assert plan(verify(3), None) == (greedy, ("verify", 4, 16))
    # One mode for all of them, the union of what their rows need.
    assert plan(verify(1, sampled), verify(5, penalized)) == (
        (DraftGraph(8, True, True),), ("piecewise", 32, 32))
    assert plan(verify(2), prompt) == (greedy, ("piecewise", 32, 32))
    # The mixed graphs take no plain decode rows next to verify rows.
    assert plan(verify(2), decode(3)) == (greedy, None)
    assert plan(decode(3), None) == (none, ("decode", 4, 4))
    # Only steps that verify use the piecewise graphs unless asked to.
    assert plan(prompt, None) == (none, None)
    mr._piecewise_generic_on = True
    assert plan(prompt, None) == (none, ("piecewise", 32, 32))
    # A pipeline's last stage drafts for more rows than its graphs hold in
    # several chains; the masks count each replica's rows of every one.
    mr._dp_padding = SimpleNamespace(set=lambda counts, bucket: marked.append((counts, bucket)))
    many = decode(8)._replace(drafts=11), decode(2)._replace(drafts=2, mode=sampled)
    planned, marked = mr.plan_dp_step(many), []
    assert planned.drafts == (DraftGraph(8, True, False), DraftGraph(4, True, False))
    assert [mr._enter_dp_draft(planned, i) for i in range(2)] == list(planned.drafts)
    assert marked == [([8, 2], 8), ([3, 0], 4)]
    # A drafter without experts needs no replica but its own.
    drafter.runs_experts = False
    assert plan(verify(3), verify(1)) == (none, ("verify", 4, 16))


def _backend_validation_runner(requested):
    runner = ModelRunner.__new__(ModelRunner)
    runner.attention_backend = requested
    runner.model_max_length = 128
    runner.max_running_seqs = 8
    runner.page_size = 16
    runner.use_mla = False
    runner.use_mm = False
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
