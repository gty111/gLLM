"""engine_kwargs is the single source of engine kwargs: the engine entrypoint
never passes EngineConfig fields explicitly, so kwargs can never collide at
the LLM call site."""

import dataclasses
import sys

import pytest

from gllm.entrypoints import cli_args, worker
from gllm.runtime.config import EngineConfig

_FIELDS = {f.name for f in dataclasses.fields(EngineConfig)}

pytestmark = pytest.mark.core


def _parse(parser_builder, argv):
    old = sys.argv
    sys.argv = argv
    try:
        return parser_builder().parse_args()
    finally:
        sys.argv = old


def test_worker_forwards_all_parser_defined_engine_fields():
    args = _parse(worker.build_arg_parser, ["engine_server", "--model-path", "/tmp/x"])
    kwargs = cli_args.engine_kwargs(args)
    # Every parser arg whose dest is an EngineConfig field must be forwarded.
    missing = {n for n in vars(args) if n in _FIELDS and n not in kwargs}
    assert not missing
    # Entrypoint-owned args never leak in.
    assert "node_addr" not in kwargs and "ipc_prefix" not in kwargs
    # Topology args arrive under their EngineConfig names.
    assert kwargs["pp_size"] == 1 and kwargs["dp_size"] == 1
    assert kwargs["use_ep"] is False
    assert kwargs["nnodes"] == 1 and kwargs["node_rank"] == 0
    assert kwargs["assigned_layers"] is None
    # Renames/tri-state conversions still work.
    assert kwargs["tp_size"] == args.tp
    assert kwargs["mtp_enabled"] is None


def test_workers_rebuild_the_full_engine_config_from_cli_args():
    """Front-end-started workers build ``EngineConfig`` from the CLI alone, so
    every field but the disaggregation config must come from a parser arg."""
    args = _parse(worker.build_arg_parser, ["engine_server", "--model-path", "/tmp/x"])
    kwargs = cli_args.engine_kwargs(args)
    assert _FIELDS - set(kwargs) == {"disagg_config"}


def test_engine_layout_helpers_match_the_rank_grid():
    from gllm.entrypoints.worker import ipc_paths, rank_layout

    config = EngineConfig(model_path="/tmp/x", pp_size=2, tp_size=2, dp_size=2)
    assert config.node_ranks() == list(range(8)) and config.launch_mode == "normal"
    # global_rank = pp * (dp * tp) + dp * tp + tp
    assert rank_layout(5, config) == (1, 1, 0)
    assert rank_layout(6, config) == (1, 0, 1)
    plain = EngineConfig(model_path="/tmp/x", pp_size=2, tp_size=4)
    assert [rank_layout(r, plain) for r in (0, 3, 4, 7)] == [(0, 0, 0), (0, 3, 0), (1, 0, 0), (1, 3, 0)]
    nodes = dict(model_path="/tmp/x", tp_size=8, nnodes=2, master_addr="10.0.0.1", master_port="29500")
    head = EngineConfig(**nodes)
    assert head.node_ranks() == [0, 1, 2, 3] and head.launch_mode == "master"
    other = EngineConfig(**nodes, node_rank=1)
    assert other.node_ranks() == [4, 5, 6, 7] and other.launch_mode == "slave"
    with pytest.raises(ValueError, match="evenly"):
        EngineConfig(**{**nodes, "tp_size": 3})
    with pytest.raises(ValueError, match="master-addr"):
        EngineConfig(model_path="/tmp/x", tp_size=8, nnodes=2)
    assert ipc_paths("p") == ("ipc:///tmp/p_gllm_schedule", "ipc:///tmp/p_gllm_output", "ipc:///tmp/p_gllm_token")


def test_worker_ep_flag_and_disagg_lm_flags():
    args = _parse(worker.build_arg_parser,
                  ["engine_server", "--model-path", "/tmp/x", "--enable-ep", "--skip-visual",
                   "--discovery-endpoint", "127.0.0.1:9500", "--encoder-dp", "2"])
    assert cli_args.engine_kwargs(args)["use_ep"] is True
    # Disaggregation flags configure the DisaggConfig, not EngineConfig fields.
    assert args.skip_visual and args.encoder_dp == 2
    assert "skip_visual" not in cli_args.engine_kwargs(args)


def test_engine_config_validation():
    base = dict(model_path="/tmp/x")
    with pytest.raises(ValueError, match="node_rank"):
        EngineConfig(**base, nnodes=2, node_rank=2, master_addr="10.0.0.1", master_port="1")
    with pytest.raises(ValueError, match="pp_size"):
        EngineConfig(**base, pp_size=0)
    # Sane defaults pass.
    EngineConfig(**base)


def _dspark_engine_options():
    return dict(
        model_path="/tmp/target", speculative_backend="dspark",
        dspark_model_path="/tmp/draft", maxd=1, maxp=16,
        enable_prefix_caching=False,
        disable_cuda_graph=True, piecewise_cuda_graph=False,
        attention_backend="fa3",
    )


def test_dspark_cli_forwards_explicit_backend_and_local_draft():
    args = _parse(worker.build_arg_parser, [
        "server", "--model-path", "/tmp/target",
        "--speculative-backend", "dspark", "--dspark-model-path", "/tmp/draft",
    ])
    values = cli_args.engine_kwargs(args)
    assert values["speculative_backend"] == "dspark"
    assert values["dspark_model_path"] == "/tmp/draft"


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


def test_dspark_accepts_the_default_serving_features():
    """DSpark runs on the shared MTP pipeline: graphs and prefix cache."""
    config = EngineConfig(
        model_path="/tmp/target", speculative_backend="dspark",
        dspark_model_path="/tmp/draft", attention_backend="flashinfer",
    )
    assert config.enable_prefix_caching
    assert not config.disable_cuda_graph and config.piecewise_cuda_graph


@pytest.mark.parametrize("options,match", [
    ({"speculative_backend": "unknown"}, "speculative_backend"),
    ({"dspark_model_path": None}, "dspark_model_path"),
    ({"tp_size": 2}, "tp_size"), ({"maxp": 7}, "maxp"),
])
def test_dspark_rejects_unsupported_engine_options(options, match):
    values = _dspark_engine_options()
    values.update(options)
    with pytest.raises(ValueError, match=match):
        EngineConfig(**values)


@pytest.mark.parametrize("backend,enabled", [("none", True), ("mtp", False)])
def test_explicit_backend_rejects_conflicting_mtp_switch(backend, enabled):
    with pytest.raises(ValueError, match="conflicts"):
        EngineConfig(model_path="/tmp/x", speculative_backend=backend, mtp_enabled=enabled)


def test_draft_path_does_not_silently_enable_dspark():
    with pytest.raises(ValueError, match="requires speculative_backend"):
        EngineConfig(model_path="/tmp/x", dspark_model_path="/tmp/draft")


@pytest.mark.parametrize("architecture,layers,k", [
    ("Qwen3_5ForConditionalGeneration", 0, 3),
    ("DeepseekV4ForCausalLM", 3, 3),
])
def test_explicit_mtp_requires_compatible_head(architecture, layers, k):
    config = EngineConfig(model_path="/tmp/x", speculative_backend="mtp", speculative_num_draft_tokens=k)
    with pytest.raises(ValueError, match="compatible MTP"):
        config.resolve_mtp_enabled(architecture, layers)


def test_dspark_config_needs_only_one_verify_window():
    batch = 64
    values = _dspark_engine_options()
    values.update(maxd=batch, maxp=8)
    config = EngineConfig(**values)
    assert config.maxd == batch and config.maxp == 8
    assert not config.resolve_mtp_enabled("Qwen3_5ForConditionalGeneration", 1)


def test_dspark_config_rejects_a_budget_below_one_verify_window():
    values = _dspark_engine_options()
    values.update(maxp=7)
    with pytest.raises(ValueError, match="8-row verify window"):
        EngineConfig(**values)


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


def test_runtime_width_cli_forwards_common_proposal_count():
    args = _parse(worker.build_arg_parser, [
        "server", "--model-path", "/tmp/target", "--speculative-backend", "mtp",
        "--speculative-num-draft-tokens", "2",
    ])
    values = cli_args.engine_kwargs(args)
    assert values["speculative_num_draft_tokens"] == 2 and "mtp_k" not in values
    config = EngineConfig(model_path="/tmp/target", **{
        key: value for key, value in values.items() if key != "model_path"
    })
    assert config.resolve_num_draft_tokens("mtp") == 2


def test_engine_argv_round_trips_through_the_worker_parser():
    """The offline engine hands its kwargs to the workers as a command line."""
    values = dict(tp_size=2, pp_size=2, use_ep=True, enable_prefix_caching=False,
                  mtp_enabled=False, piecewise_cuda_graph=None, gpu_memory_util=0.5,
                  speculative_num_draft_tokens=2)
    argv = cli_args.engine_argv(**values)
    args = _parse(worker.build_arg_parser, ["worker", "--model-path", "/tmp/x", *argv])
    kwargs = cli_args.engine_kwargs(args)
    assert {k: kwargs[k] for k in values} == values
    with pytest.raises(TypeError, match="no_such_flag"):
        cli_args.engine_argv(no_such_flag=1)


@pytest.mark.parametrize("count", [0, "3"])
def test_runtime_width_config_rejects_invalid_common_counts(count):
    with pytest.raises(ValueError, match="speculative_num_draft_tokens"):
        EngineConfig(model_path="/tmp/target", speculative_num_draft_tokens=count)


def test_runtime_width_config_resolves_explicit_count():
    count = 3
    config = EngineConfig(model_path="/tmp/target", speculative_backend="mtp",
                          speculative_num_draft_tokens=count)
    assert config.resolve_num_draft_tokens("mtp") == count
    assert config.resolve_mtp_enabled("Qwen3_5ForConditionalGeneration", 1)


@pytest.mark.parametrize("backend,enabled", [("none", None), (None, False)])
def test_runtime_width_explicit_count_cannot_be_silently_disabled(backend, enabled):
    with pytest.raises(ValueError, match="requires an enabled speculative backend"):
        EngineConfig(model_path="/tmp/target", speculative_backend=backend,
                     mtp_enabled=enabled, speculative_num_draft_tokens=3)


@pytest.mark.parametrize("backend,architecture,layers", [
    (None, "Qwen3_5ForConditionalGeneration", 0),
    ("mtp", "DeepseekV4ForCausalLM", 3),
])
def test_runtime_width_explicit_mtp_count_requires_compatible_checkpoint(backend, architecture, layers):
    config = EngineConfig(model_path="/tmp/target", speculative_backend=backend,
                          speculative_num_draft_tokens=3)
    with pytest.raises(ValueError):
        config.resolve_mtp_enabled(architecture, layers)


@pytest.mark.parametrize("count,batch", [(1, 1), (7, 4)])
def test_runtime_width_config_validates_raw_and_effective_dspark_budget(count, batch):
    """One verify window is the minimum; larger batches speculate only when they fit."""
    required = count + 1
    values = _dspark_engine_options()
    values.update(speculative_num_draft_tokens=count, maxd=batch, maxp=required)
    config = EngineConfig(**values)
    config.validate_speculative_token_budget(required, batch)
    with pytest.raises(ValueError, match="effective token budget"):
        config.validate_speculative_token_budget(required - 1, batch)
    values["maxp"] = required - 1
    with pytest.raises(ValueError, match="maxp"):
        EngineConfig(**values)


@pytest.mark.parametrize("count", [None, 7])
def test_runtime_width_mtp_budget_uses_resolved_count(count):
    config = EngineConfig(model_path="/tmp/target", speculative_backend="mtp",
                          speculative_num_draft_tokens=count)
    width = config.resolve_num_draft_tokens("mtp") + 1
    with pytest.raises(ValueError, match="MTP verify window"):
        config.validate_speculative_token_budget(width - 1, 4)
    config.validate_speculative_token_budget(width, 4)


def test_runtime_width_auto_budget_requires_backend_resolution():
    config = EngineConfig(model_path="/tmp/target")
    config.validate_speculative_token_budget(1, 4, backend="none")
    with pytest.raises(ValueError, match="MTP verify window"):
        config.validate_speculative_token_budget(3, 4, backend="mtp")


def test_runtime_width_default_and_checkpoint_maximum_remain_compatible():
    config = EngineConfig(**_dspark_engine_options())
    assert config.resolve_num_draft_tokens("dspark") == 7
    values = _dspark_engine_options()
    values["speculative_num_draft_tokens"] = 8
    with pytest.raises(ValueError, match="checkpoint range"):
        EngineConfig(**values)
    assert EngineConfig(model_path="/tmp/target").resolve_num_draft_tokens("none") == 0


def test_runtime_width_cli_rejects_removed_mtp_k():
    with pytest.raises(SystemExit):
        _parse(worker.build_arg_parser, ["server", "--model-path", "/tmp/target", "--mtp-k", "3"])


def test_runtime_width_python_rejects_removed_mtp_k():
    with pytest.raises(TypeError, match="mtp_k"):
        EngineConfig(model_path="/tmp/target", mtp_k=3)
    with pytest.raises(TypeError, match="mtp_k"):
        cli_args.engine_argv(mtp_k=3)
