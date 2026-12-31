"""The engine configuration in Python: options by name go through the same
defaults and checks as the command line (tested in rust/protocol), and the
choices only a checkpoint decides."""

import json
from types import SimpleNamespace

import pytest

from gllm.runtime.config import EngineConfig
from gllm.workers.launch import Launch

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


@pytest.mark.parametrize("architecture,config,expected", [
    ("Qwen3_5ForConditionalGeneration", dict(text_config=SimpleNamespace(mtp_num_hidden_layers=1)), True),
    ("Qwen3_5ForConditionalGeneration", dict(text_config=SimpleNamespace(mtp_num_hidden_layers=0)), False),
    ("DeepseekV32ForCausalLM", dict(num_nextn_predict_layers=1), True),
    # Heads that no model class builds.
    ("DeepseekV3ForCausalLM", dict(num_nextn_predict_layers=1), False),
    ("DeepseekV4ForCausalLM", dict(num_nextn_predict_layers=3), False),
])
def test_an_mtp_head_needs_layers_and_a_model_that_builds_it(architecture, config, expected):
    from gllm.runtime.model_loader import ModelLoader

    loader = ModelLoader.__new__(ModelLoader)
    loader.architecture, loader.config = architecture, SimpleNamespace(**config)
    assert loader.has_mtp_head is expected


@pytest.mark.parametrize("options,head,expected", [
    ({}, True, ("mtp", 3, False)),
    ({}, False, ("none", 0, False)),
    ({"mtp_enabled": False}, True, ("none", 0, False)),
    ({"mtp_enabled": True}, False, ("none", 0, False)),
    ({"speculative_backend": "none"}, True, ("none", 0, False)),
    ({"speculative_backend": "mtp", "speculative_num_draft_tokens": 5}, True, ("mtp", 5, False)),
    ({"pp_size": 2}, True, ("mtp", 3, True)),
    # Several stages, or replicas that share experts, speculate in graphs only.
    ({"pp_size": 2, "disable_cuda_graph": True}, True, ("none", 0, False)),
    ({"dp_size": 2, "use_ep": True, "disable_cuda_graph": True}, True, ("none", 0, False)),
    ({"dp_size": 2, "disable_cuda_graph": True}, True, ("mtp", 3, False)),
])
def test_how_steps_speculate(options, head, expected):
    assert EngineConfig("/tmp/target", **options).speculation(head) == expected


@pytest.mark.parametrize("options", [
    {"speculative_backend": "mtp"}, {"speculative_num_draft_tokens": 3}])
def test_asking_for_mtp_requires_a_head(options):
    with pytest.raises(ValueError, match="compatible MTP head"):
        EngineConfig("/tmp/target", **options).speculation(False)


def test_a_dspark_checkpoint_bounds_the_draft_tokens(tmp_path):
    from test_dspark_model import SPECULATORS_CONFIG

    (tmp_path / "config.json").write_text(json.dumps(SPECULATORS_CONFIG))

    def speculation(count):
        return EngineConfig("/tmp/target", speculative_backend="dspark", dspark_model_path=str(tmp_path),
                            speculative_num_draft_tokens=count).speculation(True)

    assert speculation(None) == ("dspark", 8, False)
    assert speculation(3) == ("dspark", 3, False)
    with pytest.raises(ValueError, match="at most 8"):
        speculation(9)


@pytest.mark.parametrize("drafts", [3, 7])
def test_the_step_budget_covers_one_verify_window(drafts):
    config = EngineConfig("/tmp/target")
    config.validate_speculative_token_budget(drafts + 1, drafts)
    config.validate_speculative_token_budget(1, 0)
    with pytest.raises(ValueError, match=f"{drafts + 1}-row verify window"):
        config.validate_speculative_token_budget(drafts, drafts)
