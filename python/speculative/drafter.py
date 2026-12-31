"""The drafter interface of the shared speculative pipeline.

The speculators (``speculative/speculator.py``) own everything around the draft:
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
from typing import Callable, List, Optional

import torch

from gllm.layers.sampling_kernels import ProposalDist
from gllm.runtime.core_plan import DeviceStep, Plan
from gllm.runtime.dp_step import DraftGraph
from gllm.runtime.graph_capture import GraphBuckets


@dataclass
class SpecStep:
    """A speculative step being launched: the engine core's plan, whose first
    ``num_decode`` rows verify, its device section, and what the DP replicas
    run together (a ``DpPlan``), if there are any."""

    plan: Plan
    device: DeviceStep
    dp: Optional[object] = None

    @property
    def num_verify(self) -> int:
        return self.plan.num_decode

    def sampling(self):
        """``(temps, top_ks, top_ps)`` of the verify rows: views of the plan
        on the device, as ordinary sampling reads them (temperature 1 when at
        most 1e-5, top-k 1 for greedy rows and the vocabulary size for -1). A
        greedy row's draft therefore proposes its argmax, as an all-greedy
        batch's does."""
        n, nd, values = self.plan.num_rows, self.num_verify, self.device.sampling
        return (values[:nd].view(torch.float32), values[2 * n:2 * n + nd],
                values[n:n + nd].view(torch.float32))

    def greedy_rows(self):
        """Per verify row, whether it takes the argmax; on the host."""
        n = self.plan.num_rows
        return self.plan.sampling[2 * n:2 * n + self.num_verify] == 1


@dataclass
class DraftRequest:
    """One draft step over the decode rows ``seqs`` of a speculative batch."""

    seqs: list
    # Each row's uncached last token ``[nd]`` and the target hidden state that
    # predicted it ``[nd, H]``.
    x1: torch.Tensor
    hidden: torch.Tensor
    k: int
    step: SpecStep
    # Stages the rows' facts for a graph bucket and returns the GPU prep.
    prepare: Callable
    # ``(temps, top_ks, top_ps)`` of the rows, on the device.
    sampling: tuple
    # The rows' repetition penalties, if one has any.
    penalties: Optional[object] = None
    # Each row's cached tokens: on the host an upper bound while a step is in
    # flight, on the device ``[nd]`` exact. Only drafts outside a graph read
    # them, which never follow a step in flight.
    ctx_lens: List[int] = ()
    contexts: Optional[torch.Tensor] = None
    sampled: bool = False
    # TP-synchronized generator of this step (sampled requests only).
    gen: Optional[torch.Generator] = None
    # The graph all DP replicas replay for this step; ``None``: the drafter
    # chooses by its own rows.
    graph: Optional[DraftGraph] = None


@dataclass
class DraftResult:
    """Drafts ``[nd, k]`` on the device, and the distribution they were drawn
    from for sampled requests."""

    drafts: torch.Tensor
    q: Optional[ProposalDist] = None


class Drafter:
    """Draft model behind the shared speculative pipeline."""

    def __init__(self):
        self._graphs = {}

    def graphs(self, *, sampled: bool, penalized: bool = False) -> GraphBuckets:
        """The draft graphs of one mode; empty when it was not captured."""
        return self._graphs.setdefault((sampled, penalized), GraphBuckets())

    # KV layers the draft adds to the target's, if the target model does not
    # count them itself.
    num_kv_layers = 0

    def attach(self, speculator) -> None:
        """Bind to the speculator that drives this drafter, and its runner."""
        self.speculator, self.runner = speculator, speculator.runner

    def bind_kv(self, segment) -> None:
        """The caches exist: ``segment`` holds the target's KV."""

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
