"""What the engine decides about a model, next to what its checkpoint says."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ModelSettings:
    """Built once, when every choice is made, and handed to the model's
    constructor beside the checkpoint's own configuration, which the engine
    does not write to."""

    # Longest sequence served; ``None``: as long as the checkpoint allows.
    max_seq_len: Optional[int] = None
    # Most tokens in one forward.
    max_num_batched_tokens: int = 8192
    page_size: int = 16
    # Kernels, validated on this GPU.
    attention_backend: str = "flashinfer"
    mla_decode_backend: str = "fa4"
    vision_attention_backend: str = "flashinfer"
    # Cache precisions; ``auto`` leaves them to the model.
    kv_cache_dtype: str = "auto"
    mamba_ssm_cache_dtype: str = "auto"
    # Keep n-gram embedding (PLE) tables in host memory.
    ple_cpu_offload: bool = False
    # Build the checkpoint's MTP head.
    mtp: bool = False
    # A separate draft model on the last pipeline stage embeds tokens there.
    draft_embeds: bool = False
    # Leave out the vision tower (a separate encoder process supplies its
    # rows), or the text model (that encoder process).
    skip_visual: bool = False
    skip_language: bool = False

    def seq_len_within(self, limit: int) -> int:
        """The longest sequence served by a model that allows ``limit``.
        Checkpoints advertise up to 1M tokens, and tables or graphs of that
        size cost what a server of shorter sequences never uses."""
        return limit if self.max_seq_len is None else min(self.max_seq_len, limit)
