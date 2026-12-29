"""The engine configuration as the workers see it.

The options, their defaults and their checks are defined once, in Rust
(``rust/protocol/src/config.rs``). The front end parses its command line there
and hands every worker the result; what only the checkpoint decides is resolved
here.
"""

import json


class EngineConfig:
    """One attribute per engine option, named as in Rust's ``EngineConfig``."""

    def __init__(self, model_path: str, **options):
        """The configuration of options given by name; ones left out keep the
        server's defaults."""
        from gllm._worker import engine_config

        self.__dict__.update(json.loads(engine_config(str(model_path), json.dumps(options))))

    @classmethod
    def from_json(cls, text: str) -> "EngineConfig":
        """The configuration the front end hands a worker."""
        config = cls.__new__(cls)
        config.__dict__.update(json.loads(text))
        return config

    # The LM side of encoder disaggregation (``gllm.disagg.config``), set by
    # the worker entrypoint.
    disagg_config = None

    @property
    def launch_mode(self) -> str:
        """``normal`` on one node, else ``master`` on node 0 and ``slave``
        on the others (they reach node 0's ranks over TCP)."""
        if self.nnodes == 1:
            return "normal"
        return "master" if self.node_rank == 0 else "slave"

    @property
    def supports_full_sleep(self) -> bool:
        return self.nnodes == 1 and not self.skip_visual

    def resolve_num_draft_tokens(self, backend: str) -> int:
        """Draft tokens per step of the backend in use (``none``: 0)."""
        if backend == "none":
            return 0
        return self.speculative_num_draft_tokens or {"mtp": 3, "dspark": 7}[backend]

    def validate_speculative_token_budget(self, token_budget: int, backend: str) -> None:
        """Speculation runs only when the decode batch's verify windows fit the
        step budget, so the budget the runner settled on must cover one."""
        width = self.resolve_num_draft_tokens(backend) + 1
        if token_budget < width:
            raise ValueError(f"the step's token budget ({token_budget}) must cover one {width}-row "
                             f"{backend} verify window")

    def resolve_mtp_enabled(self, architecture: str, nextn_layers: int) -> bool:
        """Whether to build the checkpoint's MTP head."""
        if self.speculative_backend in ("none", "dspark"):
            return False
        # V4's joint DSpark stages are not a sequential NextN head.
        compatible = nextn_layers >= 1 and architecture != "DeepseekV4ForCausalLM"
        if self.speculative_backend == "mtp":
            if not compatible:
                raise ValueError("mtp requires a compatible MTP head")
            return True
        enabled = compatible if self.mtp_enabled is None else self.mtp_enabled
        if self.speculative_num_draft_tokens is not None and not (enabled and compatible):
            raise ValueError("speculative_num_draft_tokens requires a compatible enabled MTP head")
        return enabled
