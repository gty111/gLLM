"""What the replicas of DP attention run together in one step.

The MoE layers run collectives over every replica, and a captured collective
has its graph's fixed shape and may use buffers NCCL registered for that very
graph. So in each phase of a step (a speculative one drafts, then verifies)
either every replica replays the same graph or all of them run eagerly. Each
rank decides which from the rows the replicas' barrier gathered
(``Worker.dp_join``), and from nothing else.

:class:`DpStepMixin` is mixed into ``ModelRunner``.
"""

from typing import List, NamedTuple, Optional

from gllm.distributed.parallel_state import set_dp_forward_counts

# ``ReplicaStep.mode`` bits, set by the worker loop (``rust/protocol``).
DRAFT_SAMPLED = 1
DRAFT_PENALIZED = 2


class ReplicaStep(NamedTuple):
    """One replica's step, as the worker loop counts it."""

    tokens: int
    decodes: int = 0  # plain one-token decode rows
    verifies: int = 0  # rows of ``1 + k`` tokens that verify drafts
    prefills: int = 0
    drafts: int = 0  # rows drafted for before the target forward
    mode: int = 0


class DraftGraph(NamedTuple):
    """The draft graph of one step: its bucket and its mode."""

    bucket: int
    sampled: bool
    penalized: bool


class TargetGraph(NamedTuple):
    kind: str  # "decode", "verify" or "piecewise"
    bucket: int
    tokens: int  # each replica's share of a captured MoE batch


class DpPlan(NamedTuple):
    steps: List[ReplicaStep]
    # ``None``: no replica drafts, or drafting involves no other replica.
    draft: Optional[DraftGraph]
    # ``None``: every replica runs the target eagerly.
    target: Optional[TargetGraph]


def filler_step(steps, width: int) -> ReplicaStep:
    """What an idle replica runs next to ``steps``: a verify row of ``width``
    tokens (1 without speculation), the only fixed-width row the graphs of
    verify and mixed steps take, or a decode row if the others only decode."""
    if width > 1 and any(step.verifies or step.prefills for step in steps):
        return ReplicaStep(width, verifies=1)
    return ReplicaStep(1, decodes=1)


class DpStepMixin:
    """Choosing and entering the graphs all replicas replay."""

    @property
    def verify_width(self) -> int:
        """Tokens of the verify rows this replica's steps may have, else 1."""
        return 1 + self.speculative_num_draft_tokens if self.mtp_enabled else 1

    def plan_dp_step(self, rows) -> DpPlan:
        steps = [ReplicaStep(*row) for row in rows]
        return DpPlan(steps, self._plan_dp_draft(steps), self._plan_dp_target(steps))

    def _plan_dp_draft(self, steps) -> Optional[DraftGraph]:
        drafts = max(step.drafts for step in steps)
        if not drafts or not self._drafter.runs_experts:
            return None
        # A captured mode serves the rows of the plainer ones too.
        sampled = any(step.mode & DRAFT_SAMPLED for step in steps)
        penalized = any(step.mode & DRAFT_PENALIZED for step in steps)
        bucket = self._drafter.graphs(sampled=sampled, penalized=penalized).bucket_for(drafts)
        if bucket is None:
            raise RuntimeError(f"no draft graph holds the DP step {steps}")
        return DraftGraph(bucket, sampled, penalized)

    def _plan_dp_target(self, steps) -> Optional[TargetGraph]:
        if all(step.tokens == step.decodes for step in steps):
            bucket = self.decode_graphs.bucket_for(max(step.decodes for step in steps))
            if bucket is not None:
                return TargetGraph("decode", bucket, bucket)
        if all(step.verifies and not (step.decodes or step.prefills) for step in steps):
            bucket = self.verify_graphs.bucket_for(max(step.verifies for step in steps))
            if bucket is not None:
                return TargetGraph("verify", bucket, bucket * self.verify_width)
        runner = self._piecewise_runner
        # Without ``--piecewise-cuda-graph on`` only speculative steps use them.
        speculative = any(step.drafts for step in steps)
        if runner is not None and (self._piecewise_generic_on or speculative) and runner.fits(steps):
            bucket = runner.bucket_for(max(step.tokens for step in steps))
            return TargetGraph("piecewise", bucket, bucket)
        return None

    def _enter_dp_draft(self, plan: DpPlan) -> None:
        """Call before the draft graph of ``plan`` replays."""
        if self._dp_padding is not None:
            self._dp_padding.set([step.drafts for step in plan.steps], plan.draft.bucket)

    def _enter_dp_target(self, plan: DpPlan) -> None:
        """Call before the target forward of ``plan``."""
        counts = [step.tokens for step in plan.steps]
        if plan.target is None:
            # Each replica's exact rows, gathered at their real lengths.
            set_dp_forward_counts(counts)
        elif self._dp_padding is not None:
            self._dp_padding.set(counts, plan.target.tokens)

    def _dp_forward_eager(self) -> None:
        """The target forward of a step no graph takes."""
        self.forward()
        set_dp_forward_counts(None)

    def _join_dp_draft(self, plan: DpPlan) -> None:
        """Replay the others' draft graph on a replica that drafts nothing."""
        if plan.draft is not None:
            self._enter_dp_draft(plan)
            self._drafter.join_chain(plan.draft)
