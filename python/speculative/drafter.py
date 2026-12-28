"""The drafter interface of the shared speculative pipeline.

``MtpMixin`` (``speculative/mtp.py``) owns everything around the draft:
verify, acceptance, relay and async state, GPU input prep, the verify CUDA
graphs and overlap. A drafter owns the draft model and its graphs:

* :meth:`Drafter.draft_step` proposes ``k`` tokens per decode row;
* :meth:`Drafter.sync_kv` keeps the draft's KV cache in step with every
  target forward, and :meth:`Drafter.capture_verify_kv` folds the same write
  into the captured verify graph;
* :meth:`Drafter.capture_graphs` / :meth:`Drafter.has_graph` cover its CUDA
  graphs, which the overlap pipeline needs to chain steps on the device.

Implementations: :class:`gllm.speculative.mtp_head.MtpHeadDrafter` (the
target's own MTP head) and :class:`gllm.speculative.dspark_drafter.DSparkDrafter`.
"""

from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import torch

from gllm.layers.sampling_kernels import ProposalDist
from gllm.runtime.dp_step import DraftGraph
from gllm.runtime.graph_capture import GraphBuckets


@dataclass
class DraftRequest:
    """One draft step over the ``nd`` decode rows of a speculative batch."""

    seqs: list
    ctx_lens: List[int]
    # Host token ids after each row's cached context; placeholders when the
    # predecessor's tokens are still on the device (``x1_is_gpu``).
    x1: List[int]
    x1_tokens: Any  # what the caller passed: a host list or a device tensor
    x1_gpu: torch.Tensor
    x1_is_gpu: bool
    # Target hidden state that predicted ``x1`` (relay seed), ``[nd, H]``.
    hidden: torch.Tensor
    k: int
    nd: int
    sampled: bool = False
    # TP-synchronized generator of this step (sampled requests only).
    gen: Optional[torch.Generator] = None
    # Stages the rows' facts for a graph bucket and returns the GPU prep;
    # ``None``: the rows are the staged step's verify rows.
    prepare: Optional[Callable] = None
    # ``(temps, top_ks, top_ps)`` of the rows; ``None`` as for ``prepare``.
    sampling: Optional[tuple] = None
    # The graph all DP replicas replay for this step; ``None``: the drafter
    # chooses by its own rows.
    graph: Optional[DraftGraph] = None


@dataclass
class DraftResult:
    """Drafts on the device (graph paths) or on the host (eager fallbacks),
    plus the proposal distribution for sampled requests."""

    drafts_gpu: Optional[torch.Tensor] = None
    drafts: Optional[List[List[int]]] = None
    q: Optional[ProposalDist] = None


class Drafter:
    """Draft model behind the shared speculative pipeline."""

    def __init__(self):
        self._graphs = {}

    def graphs(self, *, sampled: bool, penalized: bool = False) -> GraphBuckets:
        """The draft graphs of one mode; empty when it was not captured."""
        return self._graphs.setdefault((sampled, penalized), GraphBuckets())

    def attach(self, runner) -> None:
        """Bind to the model runner that drives the pipeline."""
        self.runner = runner

    def capture_graphs(self, pool) -> None:
        """Capture draft graphs; runs before the verify graphs are captured,
        the order a speculative step replays them in."""

    def has_graph(self, n: int, *, sampled: bool) -> bool:
        """Whether ``n`` rows draft through a captured graph."""
        return self.graphs(sampled=sampled).bucket_for(n) is not None

    # Whether drafting runs routed experts. With DP attention their
    # collectives take every replica, whether it has rows to draft for or not.
    runs_experts = False

    def draft_step(self, request: DraftRequest) -> DraftResult:
        raise NotImplementedError

    def join_chain(self, graph: DraftGraph) -> None:
        """Replay ``graph`` without rows, next to replicas that draft
        (:attr:`runs_experts` only)."""
        raise NotImplementedError

    def kv_sync_active(self, input_data) -> bool:
        """Whether :meth:`sync_kv` can run over ``input_data``."""
        return True

    def sync_kv(
        self, input_data, target_hidden, num_tokens: int, *,
        num_verify_rows: int, tail_seqs, tail_next_tokens,
    ) -> None:
        """Write draft KV for the first ``num_tokens`` rows of a target forward.

        ``num_verify_rows`` leading rows are uniform verify rows; ``tail_seqs``
        are the ordinary rows after them, whose next tokens are
        ``tail_next_tokens`` (host list or device tensor).
        """
        raise NotImplementedError

    def capture_verify_kv(self, input_data, target_hidden, bucket: int, qlen: int) -> None:
        """The :meth:`sync_kv` of a uniform verify batch, inside its graph."""
        raise NotImplementedError

    def follow_piecewise(self, target):
        """A :class:`PiecewiseGraphRunner` replaying :meth:`sync_kv`'s forward
        right after the target's piecewise forward, or ``None`` to keep it
        eager. Called once while the target's buckets are captured."""
        return None
