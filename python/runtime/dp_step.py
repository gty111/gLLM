"""What the replicas of DP attention run together in one step.

The MoE layers run collectives over every replica, and a captured collective
has its graph's fixed shape and may use buffers NCCL registered for that very
graph. So in each phase of a step (a speculative one drafts and verifies)
either every replica replays the same graph or all of them run eagerly. Each
rank decides which from the rows the replicas' barrier gathered
(``Worker.dp_join``), and from nothing else.

:class:`DpStepMixin` is mixed into ``ModelRunner``.
"""

from typing import List, NamedTuple, Optional, Tuple

import torch

from gllm.distributed.parallel_state import (
    get_last_pp_rank,
    get_next_pp_rank,
    is_first_pp_rank,
    is_last_pp_rank,
    recv_pp_data_async,
    send_pp_data_async,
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
        return DpPlan(steps, self._plan_dp_drafts(steps), self._plan_dp_target(steps))

    def _plan_dp_drafts(self, steps) -> Tuple[DraftGraph, ...]:
        drafts = max(step.drafts for step in steps)
        # Of several pipeline stages only the last one drafts.
        if not drafts or self._drafter is None or not self._drafter.runs_experts:
            return ()
        # A captured mode serves the rows of the plainer ones too.
        sampled = any(step.mode & DRAFT_SAMPLED for step in steps)
        penalized = any(step.mode & DRAFT_PENALIZED for step in steps)
        graphs = self._drafter.graphs(sampled=sampled, penalized=penalized)
        most = max(graphs)
        return tuple(DraftGraph(graphs.bucket_for(min(drafts - at, most)), sampled, penalized)
                     for at in range(0, drafts, most))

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
        # Without ``--piecewise-cuda-graph on`` only steps with drafts to
        # verify use them, which a filler has not.
        speculative = any(step.verifies and step.drafts for step in steps)
        if runner is not None and (self._piecewise_generic_on or speculative) and runner.fits(steps):
            bucket = runner.bucket_for(max(step.tokens for step in steps))
            return TargetGraph("piecewise", bucket, bucket)
        return None

    def _enter_dp_draft(self, plan: DpPlan, chain: int) -> DraftGraph:
        """Call before draft chain ``chain`` of ``plan``; returns its graph."""
        graph, before = plan.drafts[chain], sum(g.bucket for g in plan.drafts[:chain])
        if self._dp_padding is not None:
            self._dp_padding.set(
                [min(max(step.drafts - before, 0), graph.bucket) for step in plan.steps],
                graph.bucket)
        return graph

    def _enter_dp_target(self, plan: DpPlan) -> None:
        """Call before the target forward of ``plan``."""
        counts = [step.tokens for step in plan.steps]
        if plan.target is None:
            # Each replica's exact rows, gathered at their real lengths.
            set_dp_forward_counts(counts)
        elif self._dp_padding is not None:
            self._dp_padding.set(counts, plan.target.tokens)

    def _run_dp_target(self, num_tokens: int, plan: DpPlan) -> int:
        """The target forward over the staged rows, whichever way ``plan``
        says; returns how many output rows are the step's own."""
        self._enter_dp_target(plan)
        target = plan.target
        if target is None:
            self.forward()
            set_dp_forward_counts(None)
        elif target.kind == "decode":
            return self._replay_decode(target.bucket)
        elif target.kind == "verify":
            self.verify_graphs[target.bucket].replay()
        elif not self._run_piecewise_forward(num_tokens, target.bucket):
            # Running eagerly here would leave the other replicas waiting in
            # their graph's collectives.
            raise RuntimeError(f"DP step {plan} did not run on its graph")
        return num_tokens

    def _join_dp_drafts(self, plan: DpPlan) -> None:
        """Replay the others' draft chains on a replica that drafts nothing."""
        for chain in range(len(plan.drafts)):
            self._drafter.join_chain(self._enter_dp_draft(plan, chain))

    @torch.inference_mode()
    def run_filler(self, plan: DpPlan, own: ReplicaStep) -> torch.cuda.Event:
        """Join a step of the other replicas without a request of this one:
        ``own``, one row on the dummy page, whose output nobody samples.
        Returns the event after it."""
        verify, data = own.verifies > 0, self.input_data
        default_stream, done = torch.cuda.current_stream(), torch.cuda.Event()
        with torch.cuda.stream(self.forward_stream):
            self.forward_stream.wait_stream(default_stream)
            if not self.mtp_ahead:
                self._join_dp_drafts(plan)
            if plan.target is not None and plan.target.kind == "verify":
                self._stage_padding_verify(plan.target.bucket)
            else:
                rows = self._create_dummy_verify_seqs(1, own.tokens) if verify else (
                    self.create_dummy_seqs(1))
                data.stage_sequences(*rows, num_decodes=int(not verify),
                                     num_mtp_verify_rows=int(verify))
                self.prepare_input()
            if not is_first_pp_rank():
                recv_pp_data_async(get_last_pp_rank(), own.tokens, self.input_hidden_states,
                                   self.input_residual, self.model.ret_residual)
            elif self.use_mm:
                self._fixup_vl_decode_embeddings()
            self._run_dp_target(own.tokens, plan)
            if not is_last_pp_rank():
                output = self.output_hidden_states[:own.tokens]
                if self.model.ret_residual:
                    output = (output, self.output_residual[:own.tokens])
                send_pp_data_async(output, get_next_pp_rank())
            elif self.mtp_ahead:
                self._join_dp_drafts(plan)
            done.record()
        return done
