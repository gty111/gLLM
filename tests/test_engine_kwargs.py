"""The engine configuration in Python: options by name go through the same
defaults and checks as the command line (tested in rust/protocol), and the
choices only a checkpoint decides."""

import json

import pytest

from gllm.runtime.config import EngineConfig
from gllm.workers.worker import Launch

pytestmark = pytest.mark.core


def test_options_by_name_are_checked_like_the_command_line():
    config = EngineConfig("/tmp/x", tp_size=2, mtp_enabled=False, piecewise_cuda_graph=None)
    assert (config.model_path, config.tp_size, config.mtp_enabled) == ("/tmp/x", 2, False)
    assert config.piecewise_cuda_graph is None and config.maxp == 8192
    with pytest.raises(TypeError, match="mtp_k"):
        EngineConfig("/tmp/x", mtp_k=3)
    with pytest.raises(ValueError, match="node-rank"):
        EngineConfig("/tmp/x", node_rank=2)


def test_a_worker_reads_the_launch_of_its_front_end():
    config = EngineConfig("/tmp/x", tp_size=2, dp_size=2)
    launch = Launch.from_json(json.dumps(dict(
        engine=vars(config), rank=3, local_rank=3, pp_rank=0, dp_rank=1, tp_rank=1, node_addr=None,
        ipc_prefix="p", media_arena="/dev/shm/a", master_fd=None)))
    assert vars(launch.engine) == vars(config)
    assert (launch.rank, launch.dp_rank, launch.tp_rank, launch.ipc_prefix) == (3, 1, 1, "p")


def test_only_an_lm_with_a_registry_receives_embeddings():
    assert not EngineConfig("/tmp/x").receives_embeddings
    assert not EngineConfig("/tmp/x", skip_visual=True).receives_embeddings
    assert EngineConfig("/tmp/x", skip_visual=True, discovery_endpoint="127.0.0.1:9500").receives_embeddings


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
    if backend != "dspark":
        assert config.resolve_num_draft_tokens(backend) == {"none": 0, "mtp": 3}[backend]


def test_a_dspark_checkpoint_bounds_the_draft_tokens(tmp_path):
    import json
    from test_dspark_model import SPECULATORS_CONFIG

    (tmp_path / "config.json").write_text(json.dumps(SPECULATORS_CONFIG))
    for count, drafts in ((None, 8), (3, 3)):
        config = EngineConfig("/tmp/target", speculative_backend="dspark", dspark_model_path=str(tmp_path),
                              speculative_num_draft_tokens=count)
        assert config.resolve_num_draft_tokens("dspark") == drafts
    config = EngineConfig("/tmp/target", speculative_backend="dspark", dspark_model_path=str(tmp_path),
                              speculative_num_draft_tokens=9)
    with pytest.raises(ValueError, match="at most 8"):
        config.resolve_num_draft_tokens("dspark")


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


@pytest.mark.parametrize("drafts", [3, 7])
def test_the_step_budget_covers_one_verify_window(drafts):
    config = EngineConfig("/tmp/target")
    config.validate_speculative_token_budget(drafts + 1, drafts)
    config.validate_speculative_token_budget(1, 0)
    with pytest.raises(ValueError, match=f"{drafts + 1}-row verify window"):
        config.validate_speculative_token_budget(drafts, drafts)
