"""engine_kwargs is the single source of engine kwargs: the engine entrypoint
never passes EngineConfig fields explicitly, so kwargs can never collide at
the LLM call site."""

import dataclasses
import sys

import pytest

from gllm.entrypoints import cli_args, engine_server
from gllm.runtime.config import EngineConfig

_FIELDS = {f.name for f in dataclasses.fields(EngineConfig)}


def _parse(parser_builder, argv):
    old = sys.argv
    sys.argv = argv
    try:
        return parser_builder().parse_args()
    finally:
        sys.argv = old


def test_engine_server_forwards_all_parser_defined_engine_fields():
    args = _parse(engine_server.build_arg_parser, ["engine_server", "--model-path", "/tmp/x"])
    kwargs = cli_args.engine_kwargs(args)
    # Every parser arg whose dest is an EngineConfig field must be forwarded.
    missing = {n for n in vars(args) if n in _FIELDS and n not in kwargs}
    assert not missing
    # Entrypoint-owned args never leak in.
    assert "host" not in kwargs and "ipc_prefix" not in kwargs
    # Topology args arrive under their EngineConfig names.
    assert kwargs["pp_size"] == 1 and kwargs["dp_size"] == 1
    assert kwargs["use_ep"] is False
    assert kwargs["launch_mode"] == "normal"
    assert kwargs["worker_ranks"] is None and kwargs["assigned_layers"] is None
    # Renames/tri-state conversions still work.
    assert kwargs["tp_size"] == args.tp
    assert kwargs["mtp_enabled"] is None


def test_engine_server_ep_flag_and_disagg_lm_flags():
    args = _parse(engine_server.build_arg_parser,
                  ["engine_server", "--model-path", "/tmp/x", "--enable-ep", "--skip-visual",
                   "--discovery-endpoint", "127.0.0.1:9500", "--encoder-dp", "2"])
    assert cli_args.engine_kwargs(args)["use_ep"] is True
    # Disaggregation flags configure the DisaggConfig, not EngineConfig fields.
    assert args.skip_visual and args.encoder_dp == 2
    assert "skip_visual" not in cli_args.engine_kwargs(args)


def test_engine_config_validation():
    base = dict(model_path="/tmp/x")
    with pytest.raises(ValueError, match="launch_mode"):
        EngineConfig(**base, launch_mode="bogus")
    with pytest.raises(ValueError, match="worker_ranks"):
        EngineConfig(**base, launch_mode="master")
    with pytest.raises(ValueError, match="pp_size"):
        EngineConfig(**base, pp_size=0)
    # Sane defaults pass.
    EngineConfig(**base)


def _dspark_engine_options():
    return dict(
        model_path="/tmp/target", speculative_backend="dspark",
        dspark_model_path="/tmp/draft", maxd=1, maxp=16,
        overlap_scheduling=False, enable_prefix_caching=False,
        disable_cuda_graph=True, piecewise_cuda_graph=False,
        attention_backend="fa3",
    )


@pytest.mark.parametrize("builder", [engine_server.build_arg_parser])
def test_dspark_cli_forwards_explicit_backend_and_local_draft(builder):
    args = _parse(builder, [
        "server", "--model-path", "/tmp/target",
        "--speculative-backend", "dspark", "--dspark-model-path", "/tmp/draft",
    ])
    values = cli_args.engine_kwargs(args)
    assert values["speculative_backend"] == "dspark"
    assert values["dspark_model_path"] == "/tmp/draft"


@pytest.mark.parametrize("enabled,layers,architecture,expected", [
    (None, 0, "Qwen3_5ForConditionalGeneration", False),
    (None, 1, "Qwen3_5ForConditionalGeneration", True),
    (False, 1, "Qwen3_5ForConditionalGeneration", False),
    (True, 0, "Qwen3_5ForConditionalGeneration", True),
    (None, 3, "DeepseekV4ForCausalLM", False),
    (True, 3, "DeepseekV4ForCausalLM", True),
])
def test_legacy_mtp_selection_is_unchanged(enabled, layers, architecture, expected):
    config = EngineConfig(model_path="/tmp/target", mtp_enabled=enabled)
    assert config.resolve_mtp_enabled(architecture, layers) is expected


@pytest.mark.parametrize("backend,enabled,layers,expected", [
    ("none", None, 1, False), ("none", False, 1, False),
    ("mtp", None, 1, True), ("mtp", True, 1, True),
    ("dspark", None, 1, False), ("dspark", False, 1, False),
])
def test_explicit_backend_resolves_head_construction(backend, enabled, layers, expected):
    values = _dspark_engine_options() if backend == "dspark" else dict(model_path="/tmp/x")
    values.update(speculative_backend=backend, mtp_enabled=enabled)
    config = EngineConfig(**values)
    assert config.resolve_mtp_enabled("Qwen3_5ForConditionalGeneration", layers) is expected
    assert config.resolve_num_draft_tokens(backend) == {"none": 0, "mtp": 3, "dspark": 7}[backend]


def test_dspark_accepts_the_default_serving_features():
    """DSpark runs on the shared MTP pipeline: graphs, overlap, prefix cache."""
    config = EngineConfig(
        model_path="/tmp/target", speculative_backend="dspark",
        dspark_model_path="/tmp/draft", attention_backend="flashinfer",
    )
    assert config.overlap_scheduling and config.enable_prefix_caching
    assert not config.disable_cuda_graph and config.piecewise_cuda_graph


@pytest.mark.parametrize("options,match", [
    ({"speculative_backend": "unknown"}, "speculative_backend"),
    ({"dspark_model_path": None}, "dspark_model_path"),
    ({"mtp_enabled": True}, "mtp_enabled"),
    ({"tp_size": 2}, "tp_size"), ({"pp_size": 2}, "pp_size"),
    ({"dp_size": 2}, "dp_size"), ({"maxd": 0}, "maxd"),
    ({"attention_backend": "auto"}, "attention_backend"),
    ({"schedule_method": "split_pd"}, "schedule_method"),
    ({"maxp": 7}, "maxp"), ({"load_format": "dummy"}, "load_format"),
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


@pytest.mark.parametrize("backend", [None, "mtp", "dspark"])
def test_dspark_rejects_actual_fa3_fallback_before_loading(monkeypatch, backend):
    from types import SimpleNamespace

    import torch
    from gllm.runtime import model_runner as module

    attempts, loaded = [], []

    class Backend:
        def __init__(self, name):
            self.name = name

        def smoke_test(self, page_size):
            if self.name == "fa3":
                raise RuntimeError("FA3 probe failed")

    def make_backend(name, *_):
        attempts.append(name)
        return Backend(name)

    def load_model(*_):
        loaded.append(True)
        raise LookupError("weight loading boundary")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(module, "create_qkv_attention_backend", make_backend)
    monkeypatch.setattr(module, "propagate_serving_config", lambda config: None)
    runner = module.ModelRunner.__new__(module.ModelRunner)
    runner.dspark_enabled = backend == "dspark"
    runner.config = SimpleNamespace(speculative_backend=backend)
    runner.attention_backend = "fa3"
    runner.model_max_length, runner.max_running_seqs, runner.page_size = 64, 1, 16
    runner.use_mla = False
    runner.model_loader = SimpleNamespace(config=SimpleNamespace(), load_model=load_model)

    expected = RuntimeError if backend == "dspark" else LookupError
    with pytest.raises(expected, match="requested the fa3 attention backend|weight loading boundary"):
        runner.init()
    assert runner.attention_backend == "fa4"
    assert runner._validated_qkv_attention_backend.name == "fa4"
    assert attempts == ["fa3", "fa4"]
    assert loaded == ([] if backend == "dspark" else [True])


def test_dspark_rejects_backend_object_disagreeing_with_fa3_setting():
    from types import SimpleNamespace
    from gllm.runtime.model_runner import ModelRunner

    runner = ModelRunner.__new__(ModelRunner)
    runner.dspark_enabled = True
    runner.verify_config = lambda: None
    runner.attention_backend = "fa3"
    runner._validated_qkv_attention_backend = SimpleNamespace(name="fa4")
    with pytest.raises(RuntimeError, match="requested the fa3 attention backend but fa4"):
        runner.init()


@pytest.mark.parametrize("batch", [1, 2, 64])
def test_dspark_config_needs_only_one_verify_window(batch):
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


@pytest.mark.parametrize("builder", [engine_server.build_arg_parser])
def test_runtime_width_cli_forwards_common_proposal_count(builder):
    args = _parse(builder, [
        "server", "--model-path", "/tmp/target", "--speculative-backend", "mtp",
        "--speculative-num-draft-tokens", "2",
    ])
    values = cli_args.engine_kwargs(args)
    assert values["speculative_num_draft_tokens"] == 2 and "mtp_k" not in values
    config = EngineConfig(model_path="/tmp/target", **{
        key: value for key, value in values.items() if key != "model_path"
    })
    assert config.resolve_num_draft_tokens("mtp") == 2


def test_runtime_width_llm_forwards_common_count_before_worker_construction(monkeypatch):
    from gllm.engine import llm as module

    captured = {}

    class CapturedConfig(Exception):
        pass

    def capture(**kwargs):
        captured.update(kwargs)
        raise CapturedConfig

    monkeypatch.setattr(module, "init_logger", lambda: None)
    monkeypatch.setattr(module, "EngineConfig", capture)
    with pytest.raises(CapturedConfig):
        module.LLM.__init__(object(), model_path="/tmp/target",
                            speculative_num_draft_tokens=2)
    assert captured["speculative_num_draft_tokens"] == 2 and "mtp_k" not in captured


@pytest.mark.parametrize("count", [0, -1, True, False, 1.5, "3"])
def test_runtime_width_config_rejects_invalid_common_counts(count):
    with pytest.raises(ValueError, match="speculative_num_draft_tokens"):
        EngineConfig(model_path="/tmp/target", speculative_num_draft_tokens=count)


@pytest.mark.parametrize("count", [1, 3, 7])
def test_runtime_width_config_resolves_explicit_count(count):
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
    ("mtp", "Qwen3_5ForConditionalGeneration", 0),
    (None, "DeepseekV4ForCausalLM", 3),
    ("mtp", "DeepseekV4ForCausalLM", 3),
])
def test_runtime_width_explicit_mtp_count_requires_compatible_checkpoint(backend, architecture, layers):
    config = EngineConfig(model_path="/tmp/target", speculative_backend=backend,
                          speculative_num_draft_tokens=3)
    with pytest.raises(ValueError):
        config.resolve_mtp_enabled(architecture, layers)


@pytest.mark.parametrize("count", [1, 3, 7])
@pytest.mark.parametrize("batch", [1, 4])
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


@pytest.mark.parametrize("count", [None, 1, 3, 7])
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


@pytest.mark.parametrize("last_rank", [False, True])
def test_runtime_width_loaded_mtp_head_check_respects_pipeline_owner(monkeypatch, last_rank):
    from types import SimpleNamespace
    from gllm.runtime import model_runner as module

    class SelectionReached(Exception):
        pass

    def stop_selection(**kwargs):
        raise SelectionReached

    runner = module.ModelRunner.__new__(module.ModelRunner)
    runner.config = EngineConfig(model_path="/tmp/target", speculative_num_draft_tokens=2)
    runner.dspark_enabled = False
    runner.speculative_num_draft_tokens = 2
    runner.verify_config = lambda: None
    runner.model_loader = SimpleNamespace(load_model=lambda *_: SimpleNamespace(mtp=None))
    monkeypatch.setattr(module, "is_last_pp_rank", lambda: last_rank)
    monkeypatch.setattr(module, "select_speculative_backend", stop_selection)
    expected = ValueError if last_rank else SelectionReached
    with pytest.raises(expected):
        runner.init()

@pytest.mark.parametrize("builder", [engine_server.build_arg_parser])
def test_runtime_width_cli_rejects_removed_mtp_k(builder):
    with pytest.raises(SystemExit):
        _parse(builder, ["server", "--model-path", "/tmp/target", "--mtp-k", "3"])


def test_runtime_width_python_rejects_removed_mtp_k():
    from gllm.engine.llm import LLM

    with pytest.raises(TypeError, match="mtp_k"):
        EngineConfig(model_path="/tmp/target", mtp_k=3)
    with pytest.raises(TypeError, match="mtp_k"):
        LLM(model_path="/tmp/target", mtp_k=3)



def test_dspark_verify_public_cli_forwards_profile_path():
    args = _parse(engine_server.build_arg_parser, [
        "server", "--model-path", "/tmp/target", "--speculative-backend", "dspark",
        "--dspark-model-path", "/tmp/draft", "--piecewise-cuda-graph", "off",
        "--dspark-verify-policy-path", "/tmp/verify-profile.json",
    ])
    values = cli_args.engine_kwargs(args)
    assert values["dspark_verify_policy_path"] == "/tmp/verify-profile.json"
    config = EngineConfig(**values)
    assert config.overlap_scheduling and not config.disable_cuda_graph
    assert config.piecewise_cuda_graph is False


def test_dspark_verify_public_path_defaults_to_disabled():
    args = _parse(engine_server.build_arg_parser, ["server", "--model-path", "/tmp/target"])
    assert cli_args.engine_kwargs(args)["dspark_verify_policy_path"] is None
    assert EngineConfig(model_path="/tmp/target").dspark_verify_policy_path is None


def test_dspark_verify_public_llm_forwards_path_before_runner_construction(monkeypatch):
    from gllm.engine import llm as module
    class CapturedConfig(Exception):
        pass
    captured = {}
    def capture(**kwargs):
        captured.update(kwargs)
        raise CapturedConfig
    monkeypatch.setattr(module, "init_logger", lambda: None)
    monkeypatch.setattr(module, "EngineConfig", capture)
    with pytest.raises(CapturedConfig):
        module.LLM.__init__(object(), model_path="/tmp/target",
                            dspark_verify_policy_path="/tmp/verify-profile.json")
    assert captured["dspark_verify_policy_path"] == "/tmp/verify-profile.json"


@pytest.mark.parametrize("overlap,disabled", [(False, True), (False, False), (True, False)])
def test_dspark_verify_public_config_is_picklable_and_never_reads_file(monkeypatch, overlap, disabled):
    import pickle
    from pathlib import Path
    def unexpected(*args, **kwargs):
        raise AssertionError("EngineConfig read a worker-local profile")
    monkeypatch.setattr(Path, "read_text", unexpected)
    values = _dspark_engine_options()
    values.update(dspark_verify_policy_path="/tmp/verify-profile.json",
                  overlap_scheduling=overlap, disable_cuda_graph=disabled)
    config = EngineConfig(**values)
    restored = pickle.loads(pickle.dumps(config))
    assert dataclasses.asdict(restored) == dataclasses.asdict(config)
    assert isinstance(restored.dspark_verify_policy_path, str)


@pytest.mark.parametrize("path", ["", " ", False, 1, []])
def test_dspark_verify_public_config_rejects_invalid_path(path):
    with pytest.raises(ValueError, match="dspark_verify_policy_path"):
        EngineConfig(**dict(_dspark_engine_options(), dspark_verify_policy_path=path))


@pytest.mark.parametrize("backend", [None, "none", "mtp"])
def test_dspark_verify_public_config_requires_explicit_dspark(backend):
    with pytest.raises(ValueError, match="requires speculative_backend"):
        EngineConfig(model_path="/tmp/target", speculative_backend=backend,
                     dspark_verify_policy_path="/tmp/verify-profile.json")


@pytest.mark.parametrize("options,match", [
    ({"piecewise_cuda_graph": True}, "piecewise_cuda_graph"),
    ({"piecewise_cuda_graph": None}, "piecewise_cuda_graph"),
    ({"overlap_scheduling": True, "disable_cuda_graph": True}, "CUDA Graphs"),
])
def test_dspark_verify_public_config_rejects_unsupported_execution(options, match):
    values = dict(_dspark_engine_options(), dspark_verify_policy_path="/tmp/verify-profile.json")
    values.update(options)
    with pytest.raises(ValueError, match=match):
        EngineConfig(**values)
