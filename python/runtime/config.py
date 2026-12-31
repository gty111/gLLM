"""The engine configuration as the workers see it.

The options, their defaults and their checks are defined once, in Rust
(``rust/protocol/src/config.rs``). The front end parses its command line there
and hands every worker the result; what only the checkpoint decides is resolved
here.
"""

import json
from typing import NamedTuple

from logger import logger


class Speculation(NamedTuple):
    """How steps speculate: ``none``, by the target's own ``mtp`` head, or by
    a ``dspark`` draft model."""

    backend: str = "none"
    # Tokens drafted per step.
    drafts: int = 0
    # The last of several pipeline stages drafts right after it samples (see
    # ``gllm.speculative.pipeline``).
    ahead: bool = False


class EngineConfig:
    """One attribute per engine option, named as in Rust's ``EngineConfig``."""

    def __init__(self, model_path: str, **options):
        """The configuration of options given by name; ones left out keep the
        server's defaults."""
        from gllm._worker import engine_config

        self.__dict__.update(json.loads(engine_config(str(model_path), json.dumps(options))))

    @classmethod
    def resolved(cls, options: dict) -> "EngineConfig":
        """A configuration whose defaults and checks were already applied, as
        the front end hands it to a worker."""
        config = cls.__new__(cls)
        config.__dict__.update(options)
        return config

    @property
    def receives_embeddings(self) -> bool:
        """The LM side of encoder disaggregation. Without a registry to find
        encoders in, a model without its vision tower serves text only."""
        return bool(self.skip_visual and self.discovery_endpoint)

    @property
    def supports_full_sleep(self) -> bool:
        return self.nnodes == 1 and not self.skip_visual

    @property
    def step_token_budget(self) -> int:
        """Most tokens the options allow one forward."""
        if self.schedule_method in ("chunked_prefill", "split_pd"):
            return self.maxp
        return self.maxp + self.maxd

    def speculation(self, has_mtp_head: bool) -> Speculation:
        """How a checkpoint with or without an MTP head speculates."""
        backend = self.speculative_backend
        if backend is None:
            # Unless told otherwise, a checkpoint's MTP head is used.
            backend = "mtp" if has_mtp_head and self.mtp_enabled is not False else "none"
            if backend == "none" and self.speculative_num_draft_tokens is not None:
                raise ValueError("speculative_num_draft_tokens requires a compatible MTP head")
            if self.mtp_enabled and not has_mtp_head:
                logger.warning("The checkpoint has no compatible MTP head: decoding without it.")
        elif backend == "mtp" and not has_mtp_head:
            raise ValueError("mtp requires a checkpoint with a compatible MTP head")
        if backend == "none":
            return Speculation()
        if self.disable_cuda_graph and (self.pp_size > 1 or (self.dp_size > 1 and self.use_ep)):
            logger.warning("Speculation across pipeline stages or DP replicas that share experts "
                           "needs CUDA graphs: decoding without it.")
            return Speculation()
        return Speculation(backend, self._draft_tokens(backend), ahead=self.pp_size > 1)

    def _draft_tokens(self, backend: str) -> int:
        """Draft tokens per step. A DSpark checkpoint proposes a block of its
        own size at most."""
        if backend == "mtp":
            return self.speculative_num_draft_tokens or 3
        from gllm.models.dspark import DSparkConfig

        block = DSparkConfig.load(self.dspark_model_path).block_size
        count = self.speculative_num_draft_tokens or block
        if count > block:
            raise ValueError(f"the DSpark checkpoint proposes at most {block} tokens, not {count}")
        return count

    def validate_speculative_token_budget(self, token_budget: int, drafts: int) -> None:
        """Speculation runs only when the decode batch's verify windows fit the
        step budget, so the budget the runner settled on must cover one."""
        width = drafts + 1
        if drafts and token_budget < width:
            raise ValueError(f"the step's token budget ({token_budget}) must cover one {width}-row "
                             "verify window")
