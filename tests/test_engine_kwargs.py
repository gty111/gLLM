"""The engine configuration in Python: options by name go through the same
defaults and checks as the command line (tested in rust/protocol), and the
choices only a checkpoint decides."""

import json

import pytest

from gllm.entrypoints import worker
from gllm.runtime.config import EngineConfig

pytestmark = pytest.mark.core


def test_options_by_name_are_checked_like_the_command_line():
    config = EngineConfig("/tmp/x", tp_size=2, mtp_enabled=False, piecewise_cuda_graph=None)
    assert (config.model_path, config.tp_size, config.mtp_enabled) == ("/tmp/x", 2, False)
    assert config.piecewise_cuda_graph is None and config.maxp == 8192
    copy = EngineConfig.from_json(json.dumps(vars(config)))
    assert vars(copy) == vars(config) and copy.disagg_config is None
    with pytest.raises(TypeError, match="mtp_k"):
        EngineConfig("/tmp/x", mtp_k=3)
    with pytest.raises(ValueError, match="node-rank"):
        EngineConfig("/tmp/x", node_rank=2)


def test_engine_layout_helpers_match_the_rank_grid():
    from gllm.entrypoints.worker import ipc_paths, rank_layout

    config = EngineConfig(model_path="/tmp/x", pp_size=2, tp_size=2, dp_size=2)
    assert config.launch_mode == "normal"
    # global_rank = pp * (dp * tp) + dp * tp + tp
    assert rank_layout(5, config) == (1, 1, 0)
    assert rank_layout(6, config) == (1, 0, 1)
    plain = EngineConfig(model_path="/tmp/x", pp_size=2, tp_size=4)
    assert [rank_layout(r, plain) for r in (0, 3, 4, 7)] == [(0, 0, 0), (0, 3, 0), (1, 0, 0), (1, 3, 0)]
    nodes = dict(model_path="/tmp/x", tp_size=8, nnodes=2, master_addr="10.0.0.1", master_port=29500)
    assert EngineConfig(**nodes).launch_mode == "master"
    assert EngineConfig(**nodes, node_rank=1).launch_mode == "slave"
    assert ipc_paths("p") == ("ipc:///tmp/p_gllm_schedule", "ipc:///tmp/p_gllm_output", "ipc:///tmp/p_gllm_token")


def test_only_an_lm_with_a_registry_receives_embeddings(monkeypatch):
    import gllm.multimodal.common as common

    monkeypatch.setattr(common, "processor_config_hash", lambda path: "hash")
    assert worker.disagg_config_from(EngineConfig("/tmp/x")) is None
    text_only = worker.disagg_config_from(EngineConfig("/tmp/x", skip_visual=True))
    assert text_only.skip_visual and not text_only.is_lm
    lm = worker.disagg_config_from(EngineConfig(
        "/tmp/x", skip_visual=True, discovery_endpoint="127.0.0.1:9500", encoder_dp=2, meta_port=7000))
    assert lm.is_lm and lm.encoder_dp == 2 and lm.discovery_endpoint == "127.0.0.1:9500"
    assert lm.meta_bind == "tcp://0.0.0.0:7000" and lm.processor_config_hash == "hash"


def _dspark_engine_options():
    return dict(
        model_path="/tmp/target", speculative_backend="dspark",
        dspark_model_path="/tmp/draft", maxd=1, maxp=16,
        enable_prefix_caching=False,
        disable_cuda_graph=True, piecewise_cuda_graph=False,
        attention_backend="fa3",
    )


@pytest.mark.parametrize("enabled,layers,architecture,expected", [
    (None, 0, "Qwen3_5ForConditionalGeneration", False),
    (None, 1, "Qwen3_5ForConditionalGeneration", True),
    (None, 3, "DeepseekV4ForCausalLM", False),
])
def test_legacy_mtp_selection_is_unchanged(enabled, layers, architecture, expected):
    config = EngineConfig(model_path="/tmp/target", mtp_enabled=enabled)
    assert config.resolve_mtp_enabled(architecture, layers) is expected


@pytest.mark.parametrize("backend,enabled,layers,expected", [
    ("none", None, 1, False), ("mtp", None, 1, True), ("dspark", None, 1, False),
])
def test_explicit_backend_resolves_head_construction(backend, enabled, layers, expected):
    values = _dspark_engine_options() if backend == "dspark" else dict(model_path="/tmp/x")
    values.update(speculative_backend=backend, mtp_enabled=enabled)
    config = EngineConfig(**values)
    assert config.resolve_mtp_enabled("Qwen3_5ForConditionalGeneration", layers) is expected
    assert config.resolve_num_draft_tokens(backend) == {"none": 0, "mtp": 3, "dspark": 7}[backend]


@pytest.mark.parametrize("architecture,layers,k", [
    ("Qwen3_5ForConditionalGeneration", 0, 3),
    ("DeepseekV4ForCausalLM", 3, 3),
])
def test_explicit_mtp_requires_compatible_head(architecture, layers, k):
    config = EngineConfig(model_path="/tmp/x", speculative_backend="mtp", speculative_num_draft_tokens=k)
    with pytest.raises(ValueError, match="compatible MTP"):
        config.resolve_mtp_enabled(architecture, layers)


@pytest.mark.parametrize("dspark,mtp,name,overlap,graph", [
    (False, False, "none", True, True),
    (False, True, "mtp", True, True),
    (True, True, "dspark", True, True),
])
def test_effective_speculative_backend_selection(dspark, mtp, name, overlap, graph):
    from gllm.speculative.backend import select_speculative_backend

    backend = select_speculative_backend(dspark_enabled=dspark, mtp_enabled=mtp)
    assert backend.name == name
    assert backend.capabilities.overlap is overlap
    assert backend.capabilities.cuda_graph is graph
    # Selection carries no model, request registry or execution-context state.
    assert not vars(backend)
    assert backend is select_speculative_backend(dspark_enabled=dspark, mtp_enabled=mtp)


def test_runtime_width_config_resolves_explicit_count():
    count = 3
    config = EngineConfig(model_path="/tmp/target", speculative_backend="mtp",
                          speculative_num_draft_tokens=count)
    assert config.resolve_num_draft_tokens("mtp") == count
    assert config.resolve_mtp_enabled("Qwen3_5ForConditionalGeneration", 1)


@pytest.mark.parametrize("backend,architecture,layers", [
    (None, "Qwen3_5ForConditionalGeneration", 0),
    ("mtp", "DeepseekV4ForCausalLM", 3),
])
def test_runtime_width_explicit_mtp_count_requires_compatible_checkpoint(backend, architecture, layers):
    config = EngineConfig(model_path="/tmp/target", speculative_backend=backend,
                          speculative_num_draft_tokens=3)
    with pytest.raises(ValueError):
        config.resolve_mtp_enabled(architecture, layers)


@pytest.mark.parametrize("backend,count,width", [("mtp", None, 4), ("mtp", 7, 8), ("dspark", None, 8), ("none", None, 1)])
def test_the_step_budget_covers_one_verify_window(backend, count, width):
    config = EngineConfig("/tmp/target", speculative_num_draft_tokens=count)
    config.validate_speculative_token_budget(width, backend)
    with pytest.raises(ValueError, match=f"{width}-row {backend} verify window"):
        config.validate_speculative_token_budget(width - 1, backend)
