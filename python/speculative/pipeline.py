"""MTP speculation across pipeline stages.

The draft head sits on the last stage, and the first stage starts each
forward. A verify step therefore needs its drafts before it launches, so the
last stage drafts *ahead*: right after a step samples, it drafts the ``k``
tokens that follow each sampled one and sends both back to the first stage.
The engine core puts them into the request's next step as ordinary input ids,
and every stage runs that step as a plain fixed-width forward.

The record a step returns has one row per request::

    [count, consumed input, 1 + k committed tokens (-1 padded), k drafts]

with drafts of -1 for a row that got none (its pages or the context limit do
not hold them, or it does not sample).

Sampled requests get sampled drafts. The distributions q they were drawn from
stay on the last stage, in a :class:`DraftStore`, until the request's next step
accepts against them; only tokens travel.
"""

from dataclasses import dataclass, field

import numpy as np
import torch

from gllm.distributed.parallel_state import (
    get_last_pp_rank,
    get_next_pp_rank,
    get_tp_size,
    is_first_pp_rank,
    is_last_pp_rank,
    recv_pp_data_async,
    recv_pp_tokens_from_last_stage,
    send_pp_data_async,
    send_pp_tokens_to_previous_stages,
)
from gllm.layers.sampling_kernels import ProposalDist
from gllm.runtime.graph_capture import GraphBuckets, capture_sizes_progress
from gllm.runtime.input_kernels import RowField
from gllm.speculative.drafter import DraftRequest
from gllm.speculative.repetition_penalty import (
    SpeculativeRepetitionPenalty,
    apply_speculative_penalties,
)
from gllm.utils import async_tensor_h2d


@dataclass
class AheadCompletion:
    """The records of a step's verify rows on the last stage's host, from
    which grammars learn the tokens they accepted."""

    host: torch.Tensor
    event: torch.cuda.Event
    _rows: list = field(default=None, init=False, repr=False)

    def _read(self) -> list:
        if self._rows is None:
            self.event.synchronize()
            self._rows = self.host.tolist()
        return self._rows

    def read(self):
        rows = self._read()
        return [r[0] for r in rows], [r[2:2 + r[0]] for r in rows]

    def consumed_inputs(self):
        return [r[1] for r in self._read()]


class DraftStore:
    """The distributions q of drafts whose verify step has not launched yet,
    one row per sampled request.

    Rows are assigned in launch order on the host, and every read and write of
    them is enqueued on the forward stream in that order, so a row can be
    assigned again as soon as the step that reads it is enqueued."""

    def __init__(self, rows: int, k: int, vocab: int, dtype, device):
        self.dist = ProposalDist.zeros(rows, k, vocab, dtype, device)
        self._free = list(range(rows))
        self._row_of = {}  # request slot -> row

    def take(self, reqs) -> list:
        """The rows the requests' drafts were drawn from, -1 for certain
        drafts. Whatever step a request launches in ends its drafts' use."""
        rows = [self._row_of.pop(req, -1) for req in reqs]
        self._free.extend(r for r in rows if r >= 0)
        return rows

    def room(self) -> int:
        return len(self._free)

    def put(self, reqs, q: ProposalDist) -> None:
        """Keep ``q``, whose rows are those of ``reqs``."""
        rows = [self._free.pop() for _ in reqs]
        self._row_of.update(zip(reqs, rows))
        at = async_tensor_h2d(rows, torch.int64, q.probs.device, q.probs.is_cuda)
        self.dist.probs.index_copy_(1, at, q.probs)
        self.dist.cutoff.index_copy_(0, at, q.cutoff)
        self.dist.mass.index_copy_(0, at, q.mass)

    def dist_at(self, index: torch.Tensor) -> ProposalDist:
        """q of the requests whose rows (or -1) ``index`` holds."""
        return ProposalDist(self.dist.probs, self.dist.cutoff, self.dist.mass, index)


class MtpPipelineMixin:
    """Drafting ahead, mixed into ``OverlapModelRunner``."""

    def _init_ahead_buffers(self) -> None:
        """A device and host record per step that can be in flight."""
        k = self.speculative_num_draft_tokens
        self._ahead_width = 3 + 2 * k
        shape = (self.max_running_seqs, self._ahead_width)
        device = self.forward_stream.device
        self._ahead_device = [] if is_last_pp_rank() else [
            torch.empty(shape, dtype=torch.int64, device=device)
            for _ in range(self._num_output_bufs)
        ]
        self._ahead_host = [] if not is_first_pp_rank() else [
            torch.empty(shape, dtype=torch.int64, pin_memory=True)
            for _ in range(self._num_output_bufs)
        ]

    # Requests an accept graph holds. Its cost is in the vocabulary rows, padding
    # included, so the sizes lie closer than those of the forward's graphs. The
    # logits a graph pins bound the largest; a step with more replays again.
    _ACCEPT_BUCKETS = (8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256)

    @torch.inference_mode()
    def _capture_accept_graphs(self, pool) -> None:
        """Set up what the last stage accepts with: the draft store, and a
        graph per bucket from a verify forward's hidden states to its records
        and draft seeds. Eagerly that is some fifty launches, more than a
        small model's stage takes on the device.

        Greedy batches have their own graph, and so do those with a penalty or
        a grammar, which change the logits first."""
        self._draft_store = None
        self._accept_graphs = {kind: GraphBuckets() for kind in ("greedy", "sampled", "edited")}
        if not is_last_pp_rank():
            return
        k = self.speculative_num_draft_tokens
        width, hidden, dev = 1 + k, self.output_hidden_states, self.output_hidden_states.device
        self._draft_store = DraftStore(
            self.max_running_seqs, k, self.memory_manager.vocab_size, hidden.dtype, dev)
        rows = min(self._ACCEPT_BUCKETS[-1], self.max_running_seqs, hidden.shape[0] // width)
        buckets = [rows, *(b for b in reversed(self._ACCEPT_BUCKETS) if b < rows)]
        vocab = self.memory_manager.vocab_size
        # What a step does not fill stays valid: padding rows accept something
        # nobody reads.
        self._accept_ids = torch.zeros((rows, width), dtype=torch.int64, device=dev)
        self._accept_params = torch.ones((3, rows), dtype=torch.int32, device=dev)
        self._accept_params[:2].view(torch.float32).fill_(1.0)
        self._accept_index = torch.full((rows,), -1, dtype=torch.int64, device=dev)
        self._accept_allowed = torch.full(
            (rows * width, (vocab + 31) // 32), -1, dtype=torch.int32, device=dev)
        self._accept_record = torch.zeros((rows, 2 + width), dtype=torch.int64, device=dev)
        self._accept_seeds = torch.zeros((rows, hidden.shape[-1]), dtype=hidden.dtype, device=dev)

        def accept(b, kind):
            verified = hidden[: b * width]
            logits = self.model.logits_from_hidden(verified)
            if kind == "edited":
                history, values = self._drafter.penalty_buffers
                apply_speculative_penalties(
                    logits, history[:b], values[:b], self._accept_ids[:b],
                    allowed=self._accept_allowed)
            record, seeds = self._accept_rows(
                logits, verified, self._accept_ids[:b], self._accept_params[:, :b],
                None if kind == "greedy" else self._draft_store.dist_at(self._accept_index[:b]))
            self._accept_record[:b].copy_(record)
            self._accept_seeds[:b].copy_(seeds)

        for b in capture_sizes_progress("accept", buckets):
            for kind, graphs in self._accept_graphs.items():
                accept(b, kind)  # compiles kernels outside the capture
                graphs.capture(b, lambda: accept(b, kind), pool)

    def release_ahead(self, req: int) -> None:
        """A request ended: its drafts are never verified."""
        if self._draft_store is not None:
            self._draft_store.take([req])

    def run_ahead(self, seqs, plan, step, dp=None):
        """Launch this stage's part of a step on the forward stream; returns
        ``(done, buf_idx, lp_k)`` as :meth:`run_batch_async` does, which also
        describes ``dp``."""
        self._mtp_staged_step, self._mtp_dp = (plan, step), dp
        if self._draft_store is not None:
            self._draft_rows = self._draft_store.take(plan.view("req").tolist())
        if plan.decode_width > 1:
            done, buf_idx = self._run_verify_ahead(seqs, plan, step)
            lp_k = None
        else:
            self.input_data.stage_plan(seqs, plan, step, num_decodes=plan.num_decode)
            self.future_map.set_rows_device(
                plan.view("req").tolist(), step.slots, self.forward_stream)
            with torch.cuda.stream(self.forward_stream):
                self.prepare_input()
            done, _, _, buf_idx, lp_k = self.run_batch_async(dp)
        self._mtp_staged_step = self._mtp_dp = None
        return done, buf_idx, lp_k

    def ahead_records(self, buf_idx: int, num_rows: int):
        """A finished step's records as the engine core reads them."""
        rows = self._ahead_host[buf_idx][:num_rows]
        return rows.numpy().tobytes(), self._ahead_width, b"", self.speculative_num_draft_tokens

    # ---- the verify step -------------------------------------------------

    @torch.inference_mode()
    def _run_verify_ahead(self, seqs, plan, step):
        num_tokens, buf_idx = int(plan.ids.shape[0]), self._next_output_buf()
        dp, default_stream = self._mtp_dp, torch.cuda.current_stream()
        with torch.cuda.stream(self.forward_stream):
            if dp is not None:
                # The replicas' barrier ran there.
                self.forward_stream.wait_stream(default_stream)
            graph = self._stage_verify_ahead(seqs, plan, step)
            if not is_first_pp_rank():
                recv_pp_data_async(
                    get_last_pp_rank(), num_tokens, self.input_hidden_states,
                    self.input_residual, self.model.ret_residual,
                )
            with torch.profiler.record_function("gllm::mtp_target_verify"):
                if dp is not None:
                    self._run_dp_target(num_tokens, dp)
                elif graph is not None:
                    graph.replay()
                elif not self._run_piecewise_forward(num_tokens):
                    self.forward()
            if not is_last_pp_rank():
                output = self.output_hidden_states[:num_tokens]
                if self.model.ret_residual:
                    output = (output, self.output_residual[:num_tokens])
                send_pp_data_async(output, get_next_pp_rank())
                return self._recv_ahead(len(seqs), buf_idx), buf_idx
            self._accept_ahead(seqs, plan, step, graphed=graph is not None)
            done = torch.cuda.Event()
            done.record(self.forward_stream)
        return done, buf_idx

    def _stage_verify_ahead(self, seqs, plan, step):
        """Fill the device inputs of a verify step; returns the graph that
        holds its forward, if one does."""
        nd, width = plan.num_decode, plan.decode_width
        self._mtp_prep_epoch += 1
        dp, selected = self._mtp_dp, None
        if dp is not None:
            on_graph = dp.target is not None and dp.target.kind == "verify"
        else:
            on_graph = self._mtp_verify_graph and nd == plan.num_rows
        if on_graph:
            selected = self._select_verify_graph(
                nd, width, plan.meta[:, RowField.CTX].tolist(),
                None if dp is None else dp.target.bucket)
        if selected is None:
            self.input_data.stage_plan(
                seqs, plan, step, num_decodes=0, num_mtp_verify_rows=nd)
            self.prepare_input()
            return None
        bucket, graph = selected
        prep = self._mtp_gpu_prep_batch(seqs, None, bucket)
        prep.prepare_verify(self.input_data, seqs, width, step.ids.view(nd, width)[:, 1:])
        return graph

    def _accept_ahead(self, seqs, plan, step, *, graphed: bool) -> None:
        """Sample a verify step on the last stage: accept the verify rows'
        drafts, sample the prompts beside them, and draft ahead for all."""
        nd, width, n = plan.num_decode, plan.decode_width, plan.num_rows
        num_verify = nd * width
        hidden = self.output_hidden_states[: plan.ids.shape[0]]
        verify_hidden = hidden[:num_verify]
        candidates = step.ids[:num_verify].view(nd, width)
        penalties = SpeculativeRepetitionPenalty.prepare(
            self.memory_manager.penalty_pool, seqs[:nd], plan.view("seq")[:nd],
            plan.penalty_row[:nd], plan.penalty[:nd])

        tail_tokens = tail_hidden = None
        if n > nd:
            tail_hidden = self._last_token_hidden(hidden, nd, n)
            tail_tokens = self._mtp_sample_tail(
                self.model.logits_from_hidden(tail_hidden), seqs[nd:], nd)
        if not graphed:
            # A verify graph refreshes the head's KV itself.
            self.input_data.seqs = seqs
            self._mtp_sync_kv(self.input_data, hidden, tail_seqs=seqs[nd:],
                              tail_next_tokens=tail_tokens, num_verify_rows=nd)

        grammars, allowed = [], None
        if self.sampler.any_structured(plan.view("req")[:nd]):
            grammars, allowed = self.sampler._structured.speculative_mask(
                seqs[:nd], plan.meta[:nd, RowField.CTX].tolist(),
                plan.ids[:num_verify].reshape(nd, width).tolist(),
                num_verify, self.memory_manager.vocab_size, True)
        record = torch.full((n, self._ahead_width), -1, dtype=torch.int64, device=hidden.device)
        with torch.profiler.record_function("gllm::mtp_accept"):
            seeds = self._replay_accept(
                verify_hidden, candidates, step.sampling[:3 * n].view(3, n)[:, :nd],
                penalties, allowed, record[:nd, :2 + width])
        if penalties is not None:
            penalties.commit(candidates, record[:nd, 0] - 1)

        ctx = step.meta[:, RowField.CTX] + step.meta[:, RowField.QLEN]
        ctx[:nd] = step.meta[:nd, RowField.CTX] + record[:nd, 0]
        # The last token of each row, where the accepted ones end.
        newest = record[:nd].gather(1, record[:nd, :1] + 1).squeeze(1)
        if tail_tokens is not None:
            record[nd:, 0] = 1
            record[nd:, 2] = tail_tokens
            seeds = torch.cat((seeds, tail_hidden))
            newest = torch.cat((newest, tail_tokens.to(torch.int64)))
        if grammars:
            self.sampler._structured.record_speculative(grammars, self._copy_ahead(record[:nd]))
        self._draft_ahead(seqs, newest, seeds, ctx, record[:, 2 + width:])
        self._send_ahead(record)

    def _replay_accept(self, hidden, candidates, params, penalties, allowed, record):
        """Accept a step's verify rows on the captured graphs, writing the
        leading columns of their records into ``record``; returns their draft
        seeds. Overwrites ``hidden`` when the rows take several replays."""
        nd, width = candidates.shape
        edited = penalties is not None or allowed is not None
        kind = "edited" if edited else "sampled" if self._mtp_any_sampled(nd) else "greedy"
        most = self._accept_ids.shape[0]
        seeds = []
        for at in range(0, nd, most):
            m = min(nd - at, most)
            rows, tokens = slice(at, at + m), slice(at * width, (at + m) * width)
            if at:
                # The graphs read the front of the forward's output, whose
                # requests are done.
                hidden[: m * width].copy_(hidden[tokens])
            self._accept_ids[:m].copy_(candidates[rows])
            if kind != "greedy":
                self._accept_params[:, :m].copy_(params[:, rows])
                index = torch.tensor(self._draft_rows[rows], pin_memory=True)
                self._accept_index[:m].copy_(index, non_blocking=True)
            if edited:
                history, values = self._drafter.penalty_buffers
                if penalties is None:
                    history[:m].fill_(1.0)
                    values[:m].fill_(1.0)
                else:
                    history[:m].copy_(penalties.history[rows])
                    values[:m].copy_(penalties.values[rows])
                if allowed is None:
                    self._accept_allowed[: m * width].fill_(-1)
                else:
                    self._accept_allowed[: m * width].copy_(allowed[tokens], non_blocking=True)
            graphs = self._accept_graphs[kind]
            graphs[graphs.bucket_for(m)].replay()
            record[rows] = self._accept_record[:m]
            seeds.append(self._accept_seeds[:m] if nd <= most else self._accept_seeds[:m].clone())
        return seeds[0] if nd <= most else torch.cat(seeds)

    def _accept_rows(self, logits, hidden, candidates, params, q):
        """Accept each request's drafts against the ``width`` rows of
        ``logits`` that verified ``candidates`` ``[x1, drafts]``: by argmax
        without ``q``, else against the target under the bits of ``params``
        (temperature, top-p, top-k). Returns the leading columns of the
        requests' records and the hidden state behind each newest token.
        Reads nothing on the host, so CUDA graphs capture it."""
        nd, width = candidates.shape
        k, drafts = width - 1, candidates[:, 1:]
        if q is not None:
            temps, top_ps = params[0].view(torch.float32), params[1].view(torch.float32)
            accepted, bonus = self._mtp_target_accept(
                logits, temps.repeat_interleave(width), params[2].repeat_interleave(width),
                top_ps.repeat_interleave(width), drafts, q,
                torch.rand((nd, k), device=logits.device))
            if get_tp_size() > 1:
                accepted, bonus = self._mtp_bcast_tp(torch.stack((accepted, bonus))).unbind(0)
        else:
            target = logits.argmax(dim=-1).view(nd, width)
            accepted = (target[:, :k] == drafts).long().cumprod(1).sum(1)
            bonus = target.gather(1, accepted[:, None]).squeeze(1)
        cols = torch.arange(k, device=logits.device)
        # Accepted drafts, then the target's own token.
        tokens = torch.full((nd, width), -1, dtype=torch.int64, device=logits.device)
        tokens[:, :k] = torch.where(cols < accepted[:, None], drafts, -1)
        tokens.scatter_(1, accepted[:, None], bonus[:, None])
        rows = torch.arange(nd, device=logits.device) * width + accepted
        return (torch.cat((accepted[:, None] + 1, candidates[:, :1], tokens), 1),
                hidden.index_select(0, rows))

    def _last_token_hidden(self, hidden, start: int, stop: int):
        """The hidden state of the last token of rows ``[start, stop)``."""
        ends = self.input_data.query_start_loc[start + 1:stop + 1].to(torch.int64) - 1
        return hidden.index_select(0, ends)

    # ---- drafting ahead --------------------------------------------------

    def publish_ahead(self, seqs, tokens, hidden) -> None:
        """Last stage, after a one-token step sampled ``tokens``: draft what
        follows them and return both."""
        n = len(seqs)
        step = self._mtp_staged_step[1]
        record = torch.full((n, self._ahead_width), -1, dtype=torch.int64, device=tokens.device)
        record[:, 0] = 1
        record[:, 2] = tokens
        ctx = step.meta[:, RowField.CTX] + step.meta[:, RowField.QLEN]
        self._draft_ahead(seqs, record[:, 2], self._last_token_hidden(hidden, 0, n), ctx,
                          record[:, 3 + self.speculative_num_draft_tokens:])
        self._send_ahead(record)

    def _can_draft_ahead(self, plan) -> np.ndarray:
        """Rows that sample and whose pages and context hold drafts after
        all the tokens this step may commit."""
        k = self.speculative_num_draft_tokens
        meta = plan.meta
        ends = meta[:, RowField.CTX] + meta[:, RowField.QLEN]
        return np.flatnonzero(
            (plan.view("samples") != 0)
            & (meta[:, RowField.PAGES] * self.page_size >= ends + k)
            & (ends + k + 2 <= self.model_max_length))

    def _draft_ahead(self, seqs, tokens, hidden, ctx, out) -> None:
        """Draft the ``k`` tokens after each row's newest one, ``tokens`` at
        position ``ctx`` predicted by ``hidden``, into ``out`` ``[rows, k]``.
        Runs on the head's captured chains, in as many as the rows need.

        A batch with sampled rows draws its drafts. Those the store has no
        room for (preempted requests can hold some rows) take the argmax: it
        is certain, and as lossless. With DP attention the replicas replay
        the chains together, some of them perhaps without rows."""
        plan, step = self._mtp_staged_step
        rows = self._can_draft_ahead(plan)
        most = max(self._drafter.graphs(sampled=False, penalized=False))
        n, reqs = plan.num_rows, plan.view("req")
        any_sampled = bool((plan.sampling[2 * n:3 * n][rows] != 1).any())
        room = self._draft_store.room() if any_sampled else 0
        params = (step.sampling[:n].view(torch.float32), step.sampling[2 * n:3 * n],
                  step.sampling[n:2 * n].view(torch.float32))
        dp = self._mtp_dp
        chains = 0 if dp is None else len(dp.drafts)
        for chain in range(max(chains, -(-len(rows) // most))):
            part = rows[chain * most:(chain + 1) * most]
            graph = self._enter_dp_draft(dp, chain) if chains else None
            if not len(part):
                self._drafter.join_chain(graph)
                continue
            pick = None
            if len(part) != plan.num_rows:
                pick = async_tensor_h2d(part.tolist(), torch.int64, tokens.device, True)

            def take(x):
                return x if pick is None or x is None else x.index_select(0, pick)

            chosen = [seqs[i] for i in part]
            newest = take(tokens)
            self._mtp_penalties = SpeculativeRepetitionPenalty.prepare(
                self.memory_manager.penalty_pool, chosen, plan.view("seq")[part],
                plan.penalty_row[part], plan.penalty[part])
            self._mtp_prep_epoch += 1
            temps, top_ks, top_ps = map(take, params)
            drawn = min(len(part), room) if any_sampled else 0
            room -= drawn
            if any_sampled and drawn < len(part):
                top_ks = top_ks.clone()
                top_ks[drawn:] = 1

            def prepare(bucket):
                self._mtp_gpu_prep.push_meta(
                    chosen, bucket, epoch=self._mtp_prep_epoch, row_meta=plan.meta[part],
                    device_meta=take(step.meta), row_state=take(step.state),
                    dummy_page=self.memory_manager.dummy_page,
                    ctx_lens_gpu=take(ctx), x1_gpu=newest,
                )
                return self._mtp_gpu_prep

            with torch.profiler.record_function("gllm::mtp_draft_chain"):
                proposal = self._drafter.draft_step(DraftRequest(
                    seqs=chosen, ctx_lens=[], x1=[], x1_tokens=newest, x1_gpu=newest,
                    x1_is_gpu=True, hidden=take(hidden), k=out.shape[1], nd=len(part),
                    prepare=prepare, sampled=any_sampled,
                    sampling=(temps, top_ks, top_ps), graph=graph,
                ))
                drafts = proposal.drafts_gpu
                if drawn:
                    self._draft_store.put(reqs[part[:drawn]].tolist(), proposal.q.rows(0, drawn))
            if pick is None:
                out.copy_(drafts)
            else:
                out.index_copy_(0, pick, drafts)
        self._mtp_penalties = None

    # ---- records between the stages --------------------------------------

    def _send_ahead(self, record) -> None:
        # On the feedback stream, as ordinary sampled tokens: the broadcast
        # must not hold up this stage's next forward.
        self.feedback_stream.wait_stream(self.forward_stream)
        record.record_stream(self.feedback_stream)
        with torch.cuda.stream(self.feedback_stream):
            send_pp_tokens_to_previous_stages(record)

    def _recv_ahead(self, num_rows: int, buf_idx: int) -> torch.cuda.Event:
        """Receive a step's records on an earlier stage; the first one
        copies them to the host."""
        record = self._ahead_device[buf_idx][:num_rows]
        done = torch.cuda.Event()
        with torch.cuda.stream(self.feedback_stream):
            recv_pp_tokens_from_last_stage(record)
            done.record(self.feedback_stream)
        if not is_first_pp_rank():
            return done
        copied = torch.cuda.Event()
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(done)
            self._ahead_host[buf_idx][:num_rows].copy_(record, non_blocking=True)
            copied.record(self.copy_stream)
        return copied

    def _copy_ahead(self, record) -> AheadCompletion:
        host = torch.empty(record.shape, dtype=record.dtype, pin_memory=True)
        event = torch.cuda.Event()
        self.copy_stream.wait_stream(self.forward_stream)
        with torch.cuda.stream(self.copy_stream):
            host.copy_(record, non_blocking=True)
            event.record(self.copy_stream)
        record.record_stream(self.copy_stream)
        return AheadCompletion(host, event)
