"""What the replicas of DP attention run together in one step.

The MoE layers run collectives over every replica, and a captured collective
has its graph's fixed shape and may use buffers NCCL registered for that very
graph. So in each phase of a step (a speculative one drafts and verifies)
either every replica replays the same graph or all of them run eagerly. Each
rank decides which from the rows the replicas' barrier gathered
(``Worker.dp_join``), and from nothing else.
"""

from typing import List, NamedTuple, Optional, Tuple

import torch

from gllm.distributed.parallel_state import (
    is_first_pp_rank,
    is_last_pp_rank,
    set_dp_forward_counts,
)

# ``ReplicaStep.mode`` bits, set by the worker loop (``rust/protocol``).
DRAFT_SAMPLED = 1
DRAFT_PENALIZED = 2


class ReplicaStep(NamedTuple):
    """One replica's step, as the worker loop counts it."""

    tokens: int
    decodes: int = 0  # plain one-token decode rows
    verifies: int = 0  # rows of ``1 + k`` tokens that verify drafts
    prefills: int = 0
    # Rows drafted for: before the target forward the rows it verifies, or
    # after it at most these on the last of several pipeline stages.
    drafts: int = 0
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
    # One graph per draft chain. Empty if no replica drafts, or drafting
    # involves no other replica.
    drafts: Tuple[DraftGraph, ...]
    # ``None``: every replica runs the target eagerly.
    target: Optional[TargetGraph]


class DpSteps:
    """Choosing and entering the graphs all replicas of a runner replay."""

    def __init__(self, runner):
        self.runner = runner

    def plan(self, rows) -> DpPlan:
        steps = [ReplicaStep(*row) for row in rows]
        return DpPlan(steps, self._plan_dp_drafts(steps), self._plan_dp_target(steps))

    def _plan_dp_drafts(self, steps) -> Tuple[DraftGraph, ...]:
        drafts = max(step.drafts for step in steps)
        # Of several pipeline stages only the last one drafts.
        if not drafts or self.runner.speculator.drafter is None or not self.runner.speculator.drafter.runs_experts:
            return ()
        # A captured mode serves the rows of the plainer ones too.
        sampled = any(step.mode & DRAFT_SAMPLED for step in steps)
        penalized = any(step.mode & DRAFT_PENALIZED for step in steps)
        graphs = self.runner.speculator.drafter.graphs(sampled=sampled, penalized=penalized)
        most = max(graphs)
        return tuple(DraftGraph(graphs.bucket_for(min(drafts - at, most)), sampled, penalized)
                     for at in range(0, drafts, most))

    def _plan_dp_target(self, steps) -> Optional[TargetGraph]:
        if all(step.tokens == step.decodes for step in steps):
            bucket = self.runner.graphs.decode.bucket_for(max(step.decodes for step in steps))
            if bucket is not None:
                return TargetGraph("decode", bucket, bucket)
        if all(step.verifies and not (step.decodes or step.prefills) for step in steps):
            bucket = self.runner.speculator.verify_graphs.bucket_for(max(step.verifies for step in steps))
            if bucket is not None:
                return TargetGraph("verify", bucket, bucket * self.runner.speculator.verify_width)
        runner = self.runner.graphs.piecewise
        # Without ``--piecewise-cuda-graph on`` only steps with drafts to
        # verify use them, which a filler has not.
        speculative = any(step.verifies and step.drafts for step in steps)
        if runner is not None and (self.runner.graphs.piecewise_generic or speculative) and runner.fits(steps):
            bucket = runner.bucket_for(max(step.tokens for step in steps))
            return TargetGraph("piecewise", bucket, bucket)
        return None

    def enter_draft(self, plan: DpPlan, chain: int) -> DraftGraph:
        """Call before draft chain ``chain`` of ``plan``; returns its graph."""
        graph, before = plan.drafts[chain], sum(g.bucket for g in plan.drafts[:chain])
        if self.runner.graphs.dp_padding is not None:
            self.runner.graphs.dp_padding.set(
                [min(max(step.drafts - before, 0), graph.bucket) for step in plan.steps],
                graph.bucket)
        return graph

    def enter_target(self, plan: DpPlan) -> None:
        """Call before the target forward of ``plan``."""
        counts = [step.tokens for step in plan.steps]
        if plan.target is None:
            # Each replica's exact rows, gathered at their real lengths.
            set_dp_forward_counts(counts)
        elif self.runner.graphs.dp_padding is not None:
            self.runner.graphs.dp_padding.set(counts, plan.target.tokens)

    def run_target(self, num_tokens: int, plan: DpPlan) -> int:
        """The target forward over the staged rows, whichever way ``plan``
        says; returns how many output rows are the step's own."""
        self.enter_target(plan)
        target = plan.target
        if target is None:
            self.runner.forward()
            set_dp_forward_counts(None)
        elif target.kind == "decode":
            return self.runner.graphs.replay_decode(target.bucket)
        elif target.kind == "verify":
            self.runner.speculator.verify_graphs[target.bucket].replay()
        elif not self.runner.graphs.run_piecewise(num_tokens, target.bucket):
            # Running eagerly here would leave the other replicas waiting in
            # their graph's collectives.
            raise RuntimeError(f"DP step {plan} did not run on its graph")
        return num_tokens

    @torch.inference_mode()
    def run_filler(self, plan: DpPlan, own: ReplicaStep) -> torch.cuda.Event:
        """Join a step of the other replicas without a request of this one:
        ``own``, one row on the dummy page, whose output nobody samples.
        Returns the event after it."""
        default_stream, done = torch.cuda.current_stream(), torch.cuda.Event()
        stream, speculator = self.runner.forward_stream, self.runner.speculator
        with torch.cuda.stream(stream):
            stream.wait_stream(default_stream)
            speculator.join_before(plan)
            if plan.target is not None and plan.target.kind == "verify":
                speculator.stage_padding(plan.target.bucket)
            else:
                self.runner.input_data.stage_padding(decodes=1, width=own.tokens)
                self.runner.prepare_input()
            if not is_first_pp_rank():
                self.runner.receive_activations(own.tokens)
            self.run_target(own.tokens, plan)
            if not is_last_pp_rank():
                self.runner.pass_activations(own.tokens)
            else:
                speculator.join_after(plan)
            done.record()
        return done
