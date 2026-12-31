"""Speculation within a step: draft, verify and accept, then sample.

Every decode row starts from its uncached last token and the hidden state that
predicted it, its *seed*. Consecutive speculative steps keep both on the
device (:class:`~gllm.speculative.async_state.MtpAsyncBatchState`), so that a
step launches before the one it continues was read.
"""

from typing import Optional

import numpy as np
import torch
from attr import dataclass, field

from gllm.distributed.parallel_state import get_tp_size, is_dp_lockstep
from gllm.runtime.async_runtime import StepOutput
from gllm.runtime.input_kernels import RowField
from gllm.speculative.acceptance import broadcast_tp, target_accept
from gllm.speculative.async_state import MtpAsyncBatchState, MtpAsyncCompletion
from gllm.speculative.drafter import DraftRequest, SpecStep
from gllm.speculative.relay import DraftSeeds
from gllm.speculative.repetition_penalty import SpeculativeRepetitionPenalty
from gllm.speculative.speculator import DraftingSpeculator
from gllm.utils import async_tensor_h2d


@dataclass
class MtpVerifyResult:
    """What a target forward over the verify rows leaves for the acceptance."""

    # ``1 + k`` rows per request.
    logits: torch.Tensor
    hidden: torch.Tensor
    # The prompt rows verified along: their part of the step's completion, as
    # ``MtpAsyncBatchState.publish`` takes it.
    prompts: dict = field(factory=dict)


class InStepSpeculator(DraftingSpeculator):
    """Drafts at the start of the step that verifies them."""

    def init_buffers(self) -> None:
        super().init_buffers()
        hidden = self.runner.output_hidden_states
        # Every target forward that samples a request's next token also keeps
        # the hidden state that predicted it, which seeds the next draft, by
        # engine-core request slot, with the context ``ctx`` whose single
        # uncached token it predicts.
        self._seeds = DraftSeeds(
            self.runner.max_running_seqs, hidden.device, hidden.shape[-1], hidden.dtype)
        # The device state of the speculative batch in flight.
        self._state: Optional[MtpAsyncBatchState] = None
        # TP ranks draw from one seeded generator, or their caches would diverge.
        self._rng = None  # lazily built on the compute device
        self._rng_steps = 0

    def admit(self, req: int) -> None:
        self._seeds.admit(req)

    def release(self, req: int) -> None:
        self._seeds.release(req)

    # ---- choosing the step -------------------------------------------------

    def can_speculate(self, seq_ids, reqs, ctx) -> bool:
        """The rows also need a draft seed each, and the fixed verify window
        has to fit the context limit."""
        return bool(seq_ids) and (
            self._fits_context(ctx) and self._seeds_ready(seq_ids, reqs, ctx)
            and self._fits_batch(len(seq_ids)))

    def _fits_batch(self, num_decodes: int) -> bool:
        """Whether a step of ``num_decodes`` decode rows speculates: a pure
        function of what every TP/PP rank sees identically, so they agree
        without a collective. Declining is always safe: the uncached token
        stays the request's next input and the plain step records a fresh
        relay."""
        qlen = 1 + self.num_drafts
        fits_token_budget = (
            qlen > 1 and num_decodes * qlen <= self.runner.max_num_batched_tokens
        )
        fits_perf_gate = self.max_batch <= 0 or num_decodes <= self.max_batch
        # DP replicas in lockstep draft on one graph: each of them has to fit the
        # largest.
        drafts_together = (not is_dp_lockstep()
                           or self.drafter.has_graph(num_decodes, sampled=False))
        return fits_token_budget and fits_perf_gate and drafts_together

    def _fits_context(self, ctx) -> bool:
        """Fit the whole verify window, including optimistic overlap tokens.

        Only the context limit bounds the window: page tables and GPU metadata
        are sized for ``model_max_length``. A row near its output budget still
        verifies; commit keeps only the tokens the budget allows and retires
        it, so one short row does not push the whole cohort to plain decode.
        CPU placeholders bound the in-flight accepted length from above, so
        this check needs no device read. Declining speculation lets the worker
        drain that completion before preparing ordinary one-token decode.
        """
        width = 1 + self.num_drafts
        # ``c`` cached tokens and the uncached one before the window.
        return all(c + 1 + width <= self.runner.model_max_length for c in ctx)

    def _seeds_ready(self, seq_ids, reqs, ctx) -> bool:
        """Whether every decode row has a draft seed for its uncached last
        token; ``seq_ids``, ``reqs`` and ``ctx`` name each row's request, its
        slot and its cached tokens.

        A seed holds the target hidden state that predicted the token at
        position ``ctx``. It seeds the draft for that token only while it is
        still the request's single uncached input. Rows of the live overlap
        cohort keep the same seed on the device.
        """
        state = self._state
        live = set(state.seq_ids) if state is not None else ()
        host = [(req, c) for seq_id, req, c in zip(seq_ids, reqs, ctx) if seq_id not in live]
        return not host or bool(self._seeds.ready(*zip(*host)).all())

    def can_chain(self, top_ks) -> bool:
        """Whether the decode rows, of resolved top-k ``top_ks`` (the engine
        core's: 1 for greedy rows), can consume the predecessor wholly on
        the GPU.

        Chaining is a graph/GPU-prep optimization, never a correctness
        requirement.  A bucket miss drains and resumes from the plan, whose
        context lengths the eager draft chain reads on the host.
        """
        state = self._state
        top_ks = np.asarray(top_ks)
        n = len(top_ks)
        sampled = bool((top_ks != 1).any())
        return bool(
            n
            and state is not None
            and state.batch_size > 0
            and self.verify_on_graph
            and self.drafter.has_graph(n, sampled=sampled)
            and self.verify_graphs.bucket_for(n) is not None
        )

    def _record_seeds(self, input_data, hidden) -> None:
        """Remember each sampled row's final hidden state as its draft seed.

        Every target forward that samples a token for a request (prefill
        completion, plain decode, a mixed batch) leaves that token uncached at
        position ``ctx + qlen`` of its row. The hidden state of the row's last
        token is exactly the seed the next MTP step needs, so speculation can
        resume without another target forward. The rows come from the
        engine core's plan.
        """
        rows = np.flatnonzero(input_data.row_samples_cpu)
        if not rows.size:
            return
        ends = input_data.row_ctx_cpu[rows] + input_data.row_qlen_cpu[rows]
        last = input_data.query_start_loc_cpu.numpy()[rows + 1] - 1
        index = async_tensor_h2d(last.tolist(), torch.int64, hidden.device, True)
        self._seeds.record(input_data.row_req_cpu[rows].tolist(), ends.tolist(), hidden.index_select(0, index))

    # ---- steps -----------------------------------------------------------

    def join_before(self, plan) -> None:
        self._join_chains(plan)

    def finish_plain(self, step: SpecStep, hidden, tokens, rows) -> None:
        """Without the draft's KV these tokens leave a gap the draft would
        later read off a recycled page. It is written AFTER the token
        broadcast -- a rank that wrote different K/V would propose different
        drafts and diverge -- and BEFORE the next batch's FIFO-ordered input
        writes."""
        data = self.runner.input_data
        self.sync_kv(data, hidden, tail_seqs=data.seqs, tail_next_tokens=tokens)
        self._record_seeds(data, hidden)
        super().finish_plain(step, hidden, tokens, rows)

    def launch_verify(self, seqs, step: SpecStep) -> StepOutput:
        default_stream, stream = torch.cuda.current_stream(), self.runner.forward_stream
        with torch.cuda.stream(stream):
            stream.wait_stream(default_stream)
            if step.plan.chain:
                self._remap(step.plan)
            completion = self._run_step(seqs, step)
            # A plain step that follows reads each row's last committed token.
            self._publish_last_tokens()
        return StepOutput(completion=completion)

    def _live_rows(self, step: SpecStep) -> dict:
        # A step that continues the one in flight takes its rows' contexts,
        # tokens and accepted counts from there: the plan's are placeholders.
        if not step.plan.chain:
            return {}
        state = self._state
        return dict(ctx_lens_gpu=state.context_lens, x1_gpu=state.relay_tokens,
                    num_accepted_gpu=state.resume_num_accepted)

    def _begin_state(self, step: SpecStep) -> MtpAsyncBatchState:
        """The device state a speculative step starts from: each verify row's
        uncached last token ``x1``, the length of the context before it and
        the hidden state that predicted it, the draft's seed. The state is
        that of the step in flight if this one continues it, else installed
        from the staged plan and the recorded seeds."""
        state = self._state
        plan, device, nd = step.plan, step.device, step.num_verify
        if state is not None and plan.chain:
            return state
        reqs = plan.view("req")[:nd].tolist()
        seq_ids = plan.view("seq")[:nd].tolist()
        ready = self._seeds.ready(reqs, plan.meta[:nd, RowField.CTX])
        if not ready.all():
            missing = [seq_id for seq_id, ok in zip(seq_ids, ready) if not ok]
            raise RuntimeError(f"MTP step scheduled without draft seeds for {missing}")
        hidden = self._seeds.gather(reqs)
        if state is None:
            state = self._state = MtpAsyncBatchState(
                max_batch_size=self.runner.max_running_seqs,
                k=self.num_drafts,
                hidden_size=hidden.shape[-1],
                hidden_dtype=hidden.dtype,
                device=hidden.device,
            )
        rows = device.meta[:nd]
        state.install(seq_ids, reqs, rows[:, RowField.CTX], rows[:, RowField.X1], hidden,
                      rows[:, RowField.NUM_ACCEPTED])
        return state

    def _remap(self, plan) -> bool:
        """Align persistent MTP state with the verify rows of ``plan``, which
        continues it."""
        state = self._state
        if state is None:
            raise RuntimeError("MTP async state is not installed")
        # The engine core names each row's row in the predecessor's state.
        nd = plan.num_decode
        return state.remap(
            plan.view("prev_row")[:nd], plan.view("seq")[:nd], plan.view("req")[:nd])

    def _publish_last_tokens(self) -> None:
        """After a speculative launch, scatter each live row's last committed
        token (its relay token) into ``last_token[req]`` on the forward
        stream. A chained successor overwrites them in stream order."""
        state = self._state
        self.runner.last_tokens.scatter(list(state.reqs), state.relay_tokens, self.runner.forward_stream)

    @torch.inference_mode()
    def _run_step(self, seqs, step: SpecStep) -> MtpAsyncCompletion:
        """Run a speculative step over ``seqs``: draft ``k`` tokens for each
        of its verify rows, verify them in one target forward together
        with the prompt rows after them, and accept.

        A row emits the accepted draft prefix and the target's bonus token,
        ``1..k+1`` tokens. The token before the drafts, ``x1``, is the
        request's one uncached token, as in ordinary decode; it was emitted by
        the step that sampled it. The accepted drafts were verify inputs, so
        their KV and recurrent states are valid, and the entries of rejected
        ones are overwritten by the next step. The bonus is the next ``x1``:
        any later step, speculative or not, consumes it exactly once.

        Greedy rows emit exactly the tokens ordinary decoding would; sampled
        ones follow its distribution (:func:`target_accept`).

        Everything stays on the device. The caller collects the completion
        after launching the successor when that one can continue this step.
        """
        plan, nd = step.plan, step.num_verify
        decode_seqs, k = seqs[:nd], self.num_drafts
        # Bounds of the cached contexts: a step in flight may accept less. The
        # engine core reserved the pages of the whole window before planning.
        ctx_lens = plan.meta[:nd, RowField.CTX].tolist()
        state = self._begin_state(step)
        x1, contexts = state.relay_tokens[:nd], state.context_lens[:nd]
        penalties = SpeculativeRepetitionPenalty.prepare(
            self.runner.memory_manager.penalty_pool, decode_seqs, plan.view("seq")[:nd],
            plan.penalty_row[:nd], plan.penalty[:nd])
        self._epoch += 1

        # One TP-synced generator serves an eager sampled draft and the
        # acceptance. Draft graphs use the default CUDA generator and broadcast
        # their tokens. A batch is greedy by ordinary sampling's predicate,
        # before temperature scaling, which can round distinct logits to a tie.
        sampled = not step.greedy_rows().all()
        gen = self._step_generator(x1.device) if sampled else None
        dp = step.dp
        draft_graph = self.runner.dp.enter_draft(dp, 0) if dp is not None and dp.drafts else None
        with torch.profiler.record_function("gllm::mtp_draft_chain"):
            proposal = self.drafter.draft_step(DraftRequest(
                seqs=decode_seqs, ctx_lens=ctx_lens, contexts=contexts, x1=x1,
                hidden=state.relay_hidden[:nd], k=k, sampled=sampled, gen=gen,
                graph=draft_graph, step=step, sampling=step.sampling(), penalties=penalties,
                prepare=lambda bucket: self._stage_rows(step, decode_seqs, bucket),
            ))
        drafts = proposal.drafts

        grammar_inputs = None
        if self.runner.sampler.any_structured(plan.view("req")[:nd]):
            grammar_inputs = self.runner.sampler._structured.stage_speculative_inputs(
                contexts, x1, drafts, stream=self.runner.copy_stream)
        verify = self._verify_target(
            step=step, seqs=seqs, ctx_lens=ctx_lens, drafts=drafts)
        if penalties is not None:
            candidates = torch.cat((x1[:, None], drafts), dim=1)
            penalties.verify(verify.logits, candidates)
        grammars = []
        if grammar_inputs is not None:
            # Verify is already enqueued. Wait only for the earlier candidate
            # copy and predecessor acceptance, then build masks while it runs.
            with torch.profiler.record_function("gllm::mtp_grammar_ready"):
                host, ready = grammar_inputs
                if ready is not None:
                    ready.synchronize()
                rows = host.tolist()
                grammars = self.runner.sampler._structured.mask_speculative(
                    verify.logits, decode_seqs, [row[0] for row in rows],
                    [row[1:] for row in rows],
                )

        with torch.profiler.record_function("gllm::mtp_accept_publish"):
            acceptance = self._accept(step, verify, drafts, proposal.q, gen)
            completion = state.publish(
                current_x1=x1, drafts=drafts, producer_stream=torch.cuda.current_stream(),
                **acceptance, **verify.prompts,
            )
        if penalties is not None:
            penalties.commit(
                candidates, acceptance.get("num_accepted_drafts", state.num_accepted[:nd]))
        # The completion event orders the later CPU finalize after
        # verify/accept and the D2H record.
        if grammars:
            self.runner.sampler._structured.record_speculative(grammars, completion)
        return completion

    def _verify_target(self, step, seqs, ctx_lens, drafts) -> MtpVerifyResult:
        """One target forward over ``[x1, drafts]`` of the step's verify rows
        and the prompt rows after them."""
        plan, nd = step.plan, step.num_verify
        dp, bucket = step.dp, None
        if dp is not None:
            if dp.target is not None and dp.target.kind == "verify":
                bucket = dp.target.bucket
                self.runner.dp.enter_target(dp)
        elif self.verify_on_graph and len(seqs) == nd:
            bucket = self.verify_graphs.bucket_for(nd)
        if bucket is not None:
            with torch.profiler.record_function("gllm::mtp_target_verify_graph"):
                # The graph holds the drafter's KV write too.
                hidden = self._replay_verify(step, seqs, ctx_lens, drafts, bucket)
                return MtpVerifyResult(self.runner.model.logits_from_hidden(hidden), hidden)

        # The rows run as the engine core packed them; the verify rows'
        # tokens and contexts are filled in on the device.
        self.runner.input_data.stage_plan(
            seqs, plan, step.device, num_decodes=0, num_mtp_verify_rows=nd)
        self.runner.prepare_input()
        self._stage_rows(step, seqs[:nd]).patch_verify_rows(
            self.runner.input_data, 1 + drafts.shape[1], drafts)
        all_hidden = self._verify_forward_mixed(int(plan.ids.shape[0]), dp)

        num_verify_tokens = nd * (1 + drafts.shape[1])
        verify_hidden = all_hidden[:num_verify_tokens]
        prompts = {}
        if len(seqs) > nd:
            num_prompts = len(seqs) - nd
            last_rows = self.staging.mixed_last_rows[:num_prompts]
            last_rows.copy_(self.runner.input_data.query_start_loc[nd + 1 : len(seqs) + 1])
            last_rows.sub_(1)
            prompt_hidden = all_hidden.index_select(0, last_rows)
            # Project only verify rows and each prompt's final row. Projecting
            # every prompt token can otherwise allocate several GiB of logits.
            logits = self.runner.model.logits_from_hidden(torch.cat((verify_hidden, prompt_hidden)))
            verify_logits = logits[:num_verify_tokens]
            tokens = self._sample_prompts(logits[num_verify_tokens:], nd)
            prompts = self._prompt_records(plan, nd, tokens, prompt_hidden)
        else:
            verify_logits = self.runner.model.logits_from_hidden(verify_hidden)
        self.sync_kv(
            self.runner.input_data, all_hidden, tail_seqs=seqs[nd:],
            tail_next_tokens=prompts.get("extra_tokens"), num_verify_rows=nd,
        )
        return MtpVerifyResult(verify_logits, verify_hidden, prompts)

    def _replay_verify(self, step, decode_seqs, ctx_lens, drafts, bucket) -> torch.Tensor:
        """Replay the verify graph of ``bucket`` over ``[x1, drafts]`` of each
        row; returns the real rows' hidden states.

        The per-token inputs are derived on the device, straight into the
        static buffers the graph reads.
        """
        nd, qlen = len(decode_seqs), 1 + drafts.shape[1]
        _, graph = self._select_verify_graph(nd, qlen, ctx_lens, bucket)
        self._stage_rows(step, decode_seqs, bucket).prepare_verify(
            self.runner.input_data, decode_seqs, qlen, drafts)
        graph.replay()
        return self.runner.output_hidden_states[: nd * qlen]

    def _verify_forward_mixed(self, num_tokens: int, dp=None) -> torch.Tensor:
        """The target's hidden states of the staged verify rows and any other
        rows after them, on a piecewise graph if one takes the batch (under
        DP attention if ``dp`` says so)."""
        if dp is not None:
            self.runner.dp.run_target(num_tokens, dp)
            return self.runner.output_hidden_states[:num_tokens]
        hidden = self.runner.graphs.piecewise_output(num_tokens)
        if hidden is None:
            with torch.profiler.record_function("gllm::mtp_target_mixed_eager"):
                self.runner.forward()
            hidden = self.runner.output_hidden_states[:num_tokens]
        return hidden

    def _prompt_records(self, plan, nd: int, tokens, hidden) -> dict:
        """The completion's part of the prompt rows after the ``nd`` verify
        rows: their sampled ``tokens``, and the draft state of those whose
        prompt is complete, which speculate from the next step on."""
        seq_ids = plan.view("seq")[nd:]
        records = dict(extra_tokens=tokens, extra_seq_ids=tuple(seq_ids.tolist()))
        completed = np.flatnonzero(plan.view("samples")[nd:])
        if completed.size:
            ends = (plan.view("ctx") + plan.view("qlen"))[nd:]
            index, contexts = self.staging.stage_completed_prefills(
                completed.tolist(), ends[completed].tolist())
            records.update(
                new_state_seq_ids=tuple(seq_ids[completed].tolist()),
                new_state_reqs=tuple(plan.view("req")[nd:][completed].tolist()),
                new_state_context_lens=contexts,
                new_state_tokens=tokens.index_select(0, index),
                new_state_hidden=hidden.index_select(0, index),
            )
        return records

    def _accept(self, step: SpecStep, verify: MtpVerifyResult, drafts, q, gen) -> dict:
        """The step's acceptance, as ``MtpAsyncBatchState.publish`` takes it.

        Verify row ``j`` of a request predicts the token after its input
        ``[x1, d1..dk][j]``. A greedy batch (``gen`` is ``None``) accepts the
        drafts up to the first that differs from the prediction, which
        ``publish`` derives from the argmax. A sampled one decides here.
        """
        nd, k = drafts.shape
        width = 1 + k
        if gen is None:
            return dict(verify_argmax=verify.logits.argmax(dim=-1).view(nd, width),
                        verify_hidden=verify.hidden)
        temps, top_ks, top_ps = step.sampling()
        accepted, bonus = target_accept(
            verify.logits, temps.repeat_interleave(width), top_ks.repeat_interleave(width),
            top_ps.repeat_interleave(width), drafts, q,
            torch.rand((nd, k), generator=gen, device=drafts.device),
            generator=gen, has_greedy=bool(step.greedy_rows().any()),
        )
        # Rank zero's acceptance must win BEFORE gathering hidden state,
        # committing penalties or publishing the next GPU relay. Use the
        # model TP communicator so collectives retain forward-stream order.
        if get_tp_size() > 1:
            decisions = torch.stack((accepted, bonus))
            broadcast_tp(decisions)
            accepted, bonus = decisions.unbind(0)
        # The hidden state the bonus was drawn from seeds the next draft.
        rows = self.staging.row_idx[:nd] * width + accepted
        return dict(num_accepted_drafts=accepted, next_bonus=bonus,
                    next_hidden=verify.hidden.index_select(0, rows))

    def _step_generator(self, device):
        """Return a TP-synchronized ``torch.Generator`` seeded for this step.

        Every column driver runs the same deterministic schedule, so seeding
        from a per-runner step counter makes the seed identical on every TP
        rank -> identical draws -> TP-consistent committed tokens (the sampling
        analog of the greedy-argmax determinism the MTP sync path relies on).
        """
        if self._rng is None:
            self._rng = torch.Generator(device=device)
        # A fixed base keeps runs reproducible; the counter advances in lockstep
        # across ranks. 0x9E3779B9 (golden-ratio) spreads consecutive seeds.
        self._rng.manual_seed(
            0x9E3779B9 * (self._rng_steps + 1) & 0x7FFFFFFFFFFFFFFF
        )
        self._rng_steps += 1
        return self._rng

    def collect(
        self,
        completion: MtpAsyncCompletion,
        seqs,
        seq_ids,
        *,
        materialize_state=True,
        materialize_seqs=None,
    ):
        """Collect one result; publish CPU relay/GDN mirrors only at a drain.

        Stable overlap cohorts collect older user-visible outputs after their
        successor has already launched.  Mutating the CPU block table for such
        an intermediate completion would make it describe an obsolete GPU
        checkpoint.  The latest completion is materialized only when the MTP
        pipeline drains or changes cohort. ``seq_ids`` are the request ids
        of ``seqs``, as the step's plan names them.
        """
        if self.runner.sampler._structured is not None:
            self.runner.sampler._structured.finish_speculative(seqs, completion)
        committed = completion.collect_host()
        if tuple(seq_ids) != completion.seq_ids:
            raise RuntimeError("MTP async completion no longer matches its cohort")
        state = completion.owner
        if materialize_state:
            # One batched copy is paid only at a real drain boundary, not once
            # per speculative iteration.
            state_n = state.batch_size
            relay_hidden = state.relay_hidden[:state_n]
            contexts = state.context_lens[:state_n].cpu().tolist()
            candidates = list(materialize_seqs or seqs)
            by_id = {s.seq_id: s for s in candidates}
            missing = [seq_id for seq_id in state.seq_ids if seq_id not in by_id]
            if missing:
                raise RuntimeError(
                    f"cannot materialize MTP async state; missing seq ids {missing}"
                )
            # A request released since keeps no seed: its slot may be reused.
            keep = [i for i, seq_id in enumerate(state.seq_ids)
                    if by_id[seq_id].slot is not None]
            if keep:
                index = async_tensor_h2d(keep, torch.int64, relay_hidden.device, True)
                self._seeds.record(
                    [by_id[state.seq_ids[i]].slot for i in keep],
                    [int(contexts[i]) for i in keep], relay_hidden.index_select(0, index))
            # The GPU state resumes from the block of each request's last
            # consumed token; the engine core makes that block the first one
            # at this drain. Invalidate the state so a later async run starts
            # from the core's order (resume column 0).
            state.reset()
        return committed
