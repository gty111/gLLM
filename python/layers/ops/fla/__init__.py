"""Vendored flash-linear-attention Triton kernels.

Sources: sglang's ``srt/layers/attention/fla/``, itself a port of
`fla-org/flash-linear-attention
<https://github.com/fla-org/flash-linear-attention>`_ (Apache-2.0), reduced to
the inference paths used here.

Public surface (re-exported here for convenience):

* :func:`chunk_gated_delta_rule` — chunked prefill kernel for the Gated
  DeltaNet linear-attention forward pass.
* :func:`fused_recurrent_gated_delta_rule_packed_decode` — recurrent decode
  kernel for GDN (single-token state update).
* :func:`begin_windows` / :func:`gdn_window` / :func:`fold_windows` — the
  recurrence over speculative windows.
* :func:`fused_gdn_gating` — fused ``(A_log, a, b, dt_bias) -> (g, beta)``
  precompute used before :func:`chunk_gated_delta_rule`.
* :func:`rms_norm_gated` / :class:`RMSNormGated` — fused RMSNorm + sigmoid
  gate (``norm_before_gate=True``).
"""

from gllm.layers.ops.fla.chunk import chunk_gated_delta_rule
from gllm.layers.ops.fla.fused_gdn_gating import fused_gdn_gating
from gllm.layers.ops.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from gllm.layers.ops.fla.gdn_window import (
    WindowRows,
    begin_windows,
    fold_windows,
    gdn_window,
    ring_size,
)
from gllm.layers.ops.fla.layernorm_gated import RMSNorm as RMSNormGated
from gllm.layers.ops.fla.layernorm_gated import rms_norm_gated

__all__ = [
    "RMSNormGated",
    "WindowRows",
    "begin_windows",
    "chunk_gated_delta_rule",
    "fold_windows",
    "fused_gdn_gating",
    "fused_recurrent_gated_delta_rule_packed_decode",
    "gdn_window",
    "ring_size",
    "rms_norm_gated",
]
