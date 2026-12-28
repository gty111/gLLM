"""How many rows one call of the routed experts gets."""

import os
from typing import Iterable

from gllm.distributed.parallel_state import get_dp_size, is_dp_attn, is_use_ep


def get_moe_chunk_size() -> int:
    """Max #tokens fed to the routed experts per call on the DP+EP path.

    Under DP attention the experts run over the *gathered* global batch
    (``dp_size x local_tokens``), so the ``FusedMoE`` intermediate activation
    scales with ``dp_size`` and can dominate memory -- squeezing the KV cache
    (and, before profiling was fixed to a real prefill, OOMing outright).

    Splitting the global batch into row-chunks bounds that peak to ``chunk``
    rows regardless of ``dp_size``. Routing is per-token, so processing the rows
    in chunks is bit-identical to one big call. ``<= 0`` disables chunking.

    Configured via ``GLLM_FUSED_MOE_CHUNK_SIZE`` and defaults to 32768. Lower it
    (e.g. 8192 ~ one replica's prefill budget) to bound the peak harder and free
    more KV, raise it (or set 0 to disable) to favor larger, more efficient
    expert GEMMs.
    """
    try:
        return int(os.environ.get("GLLM_FUSED_MOE_CHUNK_SIZE", "32768"))
    except ValueError:
        return 32768


def moe_batch_rows(token_sizes: Iterable[int]) -> list[int]:
    """Row counts of the expert calls of forwards with these token counts:
    with DP attention and EP, the chunks of all replicas' rows together."""
    if not (is_dp_attn() and is_use_ep()):
        return sorted(set(token_sizes))
    chunk = get_moe_chunk_size()
    rows = set()
    for size in token_sizes:
        total = size * get_dp_size()
        if chunk <= 0 or total <= chunk:
            rows.add(total)
        else:
            rows.update({chunk, total % chunk or chunk})
    return sorted(rows)
