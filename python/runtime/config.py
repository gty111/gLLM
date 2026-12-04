"""Engine-level configuration, carried as a single object down the stack.

``EngineConfig`` is the single source of truth for the knobs that used to be
re-declared at every layer of the construction chain (``cli_args`` argparse
definitions -> the ``engine_kwargs`` remap table -> ``LLM.__init__`` kwargs ->
``ModelRunner.__init__`` params -> ``Worker.__init__`` positionals). ``LLM``
keeps its public kwargs signature (existing scripts pass them), builds one
``EngineConfig`` from them, and hands the object to the model runner and the
workers; the entrypoints' ``engine_kwargs`` filters ``vars(args)`` against
these field names instead of re-listing them.

The object crosses the ``spawn`` process boundary (pickled with the worker),
so it must stay picklable: plain dataclass, plain field types, and the
already-picklable :class:`gllm.disagg.config.DisaggConfig`.
"""

from dataclasses import dataclass
from typing import Optional

from gllm.disagg.config import DisaggConfig


# Attention backends DSpark's target verify has been validated with. It must be
# chosen explicitly: a silent fallback would change verify numerics.
DSPARK_ATTENTION_BACKENDS = ("fa3", "flashinfer", "fa4")


@dataclass
class EngineConfig:
    """All engine knobs shared by the model runner, workers, and scheduler."""

    # Model
    model_path: str
    load_format: str = "auto"
    model_max_length: Optional[int] = 8192
    # Distributed topology / launch. ``host`` is deliberately NOT here: it is a
    # frontend/server concern (each entrypoint owns its own --host/--port with
    # different defaults), only ``LLM`` itself consumes it.
    master_addr: str = "0.0.0.0"
    master_port: Optional[str] = None
    launch_mode: str = "normal"
    worker_ranks: Optional[str] = None
    pp_size: int = 1
    tp_size: int = 1
    dp_size: int = 1
    use_ep: bool = True
    assigned_layers: Optional[list] = None
    # Runtime / cache
    overlap_scheduling: bool = True
    gpu_memory_util: Optional[float] = None
    enable_prefix_caching: bool = True
    page_size: int = 16
    attention_backend: str = "flashinfer"
    mla_decode_backend: str = "fa4"
    mamba_ssm_cache_dtype: str = "auto"
    ssm_snapshot_stride_tokens: int = 256
    mla_cache_dtype: str = "bf16"
    # CUDA graphs
    disable_cuda_graph: bool = False
    piecewise_cuda_graph: Optional[bool] = True
    max_piecewise_cuda_graph_tokens: Optional[int] = None
    max_cuda_graph_bs: int = 512
    # Scheduler
    maxd: int = 512
    maxp: int = 2048
    minp: int = 32
    iterp: int = 8
    init_new_token_ratio: float = 0.7
    min_new_token_ratio: float = 0.1
    schedule_method: str = "chunked_prefill"
    # MTP speculative decoding
    mtp_enabled: Optional[bool] = None
    mtp_max_batch: int = 0
    # Multimodal processor
    mm_processor_min_pixels: Optional[int] = None
    mm_processor_max_pixels: Optional[int] = None
    # Encoder disaggregation
    disagg_config: Optional[DisaggConfig] = None
    # Sleep mode: weights and the cache arena are allocated through VMM pools
    # whose physical memory can be released while idle (see
    # ``gllm.runtime.sleep_mode``). ``sleep_idle_timeout`` > 0 additionally
    # puts the server to sleep after that many idle seconds; 0 disables it.
    sleep_mode: bool = True
    sleep_idle_timeout: float = 0.0
    sleep_idle_level: int = 1
    # Explicit selection is opt-in; None preserves the legacy MTP policy.
    speculative_backend: Optional[str] = None
    dspark_model_path: Optional[str] = None
    # None selects the backend default centrally at startup.
    speculative_num_draft_tokens: Optional[int] = None
    # Explicit worker-local prediction/cost profile; omission keeps fixed Verify.
    dspark_verify_policy_path: Optional[str] = None

    def __post_init__(self):
        # Internal consistency lives here, next to the fields, so entrypoints
        # only forward values and never re-validate them.
        if self.launch_mode not in ("normal", "master", "slave"):
            raise ValueError(f"Invalid launch_mode: {self.launch_mode!r}")
        if self.launch_mode != "normal" and not self.worker_ranks:
            raise ValueError(
                f"launch_mode={self.launch_mode!r} requires --ranks (worker_ranks)"
            )
        for name in ("pp_size", "tp_size", "dp_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.gpu_memory_util is not None and not 0 < self.gpu_memory_util <= 1:
            raise ValueError("gpu_memory_util must be in (0, 1]")
        if self.sleep_idle_timeout < 0:
            raise ValueError("sleep_idle_timeout must be >= 0 (0 disables idle sleep)")
        if self.sleep_idle_timeout > 0 and not self.sleep_mode:
            raise ValueError("sleep_idle_timeout requires sleep_mode")
        if self.sleep_idle_level not in (1, 2):
            raise ValueError("sleep_idle_level must be 1 or 2")
        if self.sleep_idle_level == 2 and not self.supports_full_sleep:
            raise ValueError("sleep_idle_level=2 requires a local, non-disaggregated server")

        backend = self.speculative_backend
        if backend not in (None, "none", "mtp", "dspark"):
            raise ValueError(f"Invalid speculative_backend: {backend!r}")
        path = self.dspark_verify_policy_path
        if path is not None:
            if not isinstance(path, str) or not path.strip():
                raise ValueError("dspark_verify_policy_path must be a nonempty string")
            if backend != "dspark":
                raise ValueError("dspark_verify_policy_path requires speculative_backend='dspark'")
            if self.piecewise_cuda_graph is not False:
                raise ValueError("dynamic Verify requires piecewise_cuda_graph=False")
            if self.overlap_scheduling and self.disable_cuda_graph:
                raise ValueError("dynamic Overlap Verify requires CUDA Graphs")
        count = self.speculative_num_draft_tokens
        if count is not None:
            if type(count) is not int or count < 1:
                raise ValueError("speculative_num_draft_tokens must be a positive integer")
            if backend == "none" or (backend is None and self.mtp_enabled is False):
                raise ValueError("speculative_num_draft_tokens requires an enabled speculative backend")
            if backend == "dspark" and count > 7:
                raise ValueError("DSpark speculative_num_draft_tokens must be within checkpoint range [1, 7]")
        if backend == "dspark":
            if not self.dspark_model_path:
                raise ValueError("DSpark requires a local dspark_model_path")
        elif self.dspark_model_path is not None:
            raise ValueError("dspark_model_path requires speculative_backend='dspark'")
        if backend in ("none", "dspark") and self.mtp_enabled is True:
            raise ValueError(f"{backend} conflicts with mtp_enabled=True")
        if backend == "mtp" and self.mtp_enabled is False:
            raise ValueError("mtp conflicts with mtp_enabled=False")
        if backend == "dspark":
            # Target hidden taps (the draft's input) are single-GPU for now.
            required = {
                "tp_size": 1, "pp_size": 1, "dp_size": 1,
                "schedule_method": "chunked_prefill", "load_format": "auto",
            }
            for name, value in required.items():
                if getattr(self, name) != value:
                    raise ValueError(f"DSpark requires {name}={value!r}")
            if self.attention_backend not in DSPARK_ATTENTION_BACKENDS:
                raise ValueError(
                    "DSpark requires an explicit attention_backend in "
                    f"{DSPARK_ATTENTION_BACKENDS}"
                )
            if type(self.maxd) is not int or self.maxd < 1:
                raise ValueError("DSpark requires maxd >= 1")
            self.validate_speculative_token_budget(self.maxp, self.maxd)
            if self.disagg_config is not None or self.assigned_layers is not None:
                raise ValueError("DSpark does not support disaggregation or assigned_layers")

    @property
    def supports_full_sleep(self) -> bool:
        return self.launch_mode == "normal" and self.disagg_config is None

    def resolve_num_draft_tokens(self, backend: str) -> int:
        """Resolve once during startup; runtime consumers use the loaded model.

        Only the current seven-position Qwen DSpark checkpoint is supported.
        Its loader checks the actual checkpoint before constructing the draft.
        Defaults are selected here: MTP=3, DSpark=7, ordinary decoding=0.
        """
        if backend not in ("none", "mtp", "dspark"):
            raise ValueError(f"Unknown speculative backend: {backend!r}")
        if backend == "none":
            if self.speculative_num_draft_tokens is not None:
                raise ValueError("speculative_num_draft_tokens requires an enabled speculative backend")
            return 0
        if self.speculative_num_draft_tokens is not None:
            return self.speculative_num_draft_tokens
        return {"mtp": 3, "dspark": 7}[backend]

    def validate_speculative_token_budget(self, token_budget: int, max_running_seqs: int, *, backend: Optional[str] = None) -> None:
        """Validate the effective buffer budget, including after runner clamping.

        MTP and DSpark must fit one verify window. Auto selection supplies the
        resolved backend after checkpoint inspection; an unresolved default
        must not enable MTP.
        """
        selected = self.speculative_backend if backend is None else backend
        if selected not in (None, "none", "mtp", "dspark"):
            raise ValueError(f"Unknown speculative backend: {selected!r}")
        if selected in ("mtp", "dspark") or (selected is None and self.speculative_num_draft_tokens is not None):
            # Both run the MTP pipeline, which speculates only when the decode
            # batch's windows fit the step budget; one window is the minimum.
            width = self.resolve_num_draft_tokens(selected or "mtp") + 1
            if token_budget < width:
                if selected == "dspark":
                    raise ValueError(f"DSpark requires maxp (effective token budget) >= one {width}-row verify window")
                raise ValueError(f"Speculative token budget must cover one {width}-row MTP verify window")

    def resolve_mtp_enabled(self, architecture: str, nextn_layers: int) -> bool:
        """Resolve head construction without confusing GDN capacity with MTP."""
        if self.speculative_backend in ("none", "dspark"):
            return False
        if self.speculative_backend == "mtp":
            # V4's joint DSpark stages are not a sequential NextN head.
            if architecture == "DeepseekV4ForCausalLM" or nextn_layers < 1 or self.resolve_num_draft_tokens("mtp") < 1:
                raise ValueError("mtp requires a compatible MTP head and positive speculative_num_draft_tokens")
            return True
        enabled = (
            False if self.mtp_enabled is None and architecture == "DeepseekV4ForCausalLM"
            else nextn_layers >= 1 if self.mtp_enabled is None else bool(self.mtp_enabled)
        )
        if self.speculative_num_draft_tokens is not None and (
            not enabled or nextn_layers < 1 or architecture == "DeepseekV4ForCausalLM"
        ):
            raise ValueError("speculative_num_draft_tokens requires a compatible enabled MTP head")
        return enabled
