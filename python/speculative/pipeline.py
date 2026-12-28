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

Drafts are the head's argmax, for sampled requests too: q is certain of each,
so a draft is accepted with the target's own probability of it and a rejected
one leaves the target distribution without it. That stays lossless and needs
no draft distribution to be kept until the next step.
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
from gllm.runtime.input_kernels import RowField
from gllm.speculative.drafter import DraftRequest
from gllm.speculative.repetition_penalty import SpeculativeRepetitionPenalty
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

    def run_ahead(self, seqs, plan, step):
        """Launch this stage's part of a step on the forward stream; returns
        ``(done, buf_idx, lp_k)`` as :meth:`run_batch_async` does."""
        self._mtp_staged_step = (plan, step)
        if plan.decode_width > 1:
            done, buf_idx = self._run_verify_ahead(seqs, plan, step)
            lp_k = None
        else:
            self.input_data.stage_plan(seqs, plan, step, num_decodes=plan.num_decode)
            self.future_map.set_rows_device(
                plan.view("req").tolist(), step.slots, self.forward_stream)
            with torch.cuda.stream(self.forward_stream):
                self.prepare_input()
            done, _, _, buf_idx, lp_k = self.run_batch_async()
        self._mtp_staged_step = None
        return done, buf_idx, lp_k

    def ahead_records(self, buf_idx: int, num_rows: int):
        """A finished step's records as the engine core reads them."""
        rows = self._ahead_host[buf_idx][:num_rows]
        return rows.numpy().tobytes(), self._ahead_width, b"", self.speculative_num_draft_tokens

    # ---- the verify step -------------------------------------------------

    @torch.inference_mode()
    def _run_verify_ahead(self, seqs, plan, step):
        num_tokens, buf_idx = int(plan.ids.shape[0]), self._next_output_buf()
        with torch.cuda.stream(self.forward_stream):
            graph = self._stage_verify_ahead(seqs, plan, step)
            if not is_first_pp_rank():
                recv_pp_data_async(
                    get_last_pp_rank(), num_tokens, self.input_hidden_states,
                    self.input_residual, self.model.ret_residual,
                )
            with torch.profiler.record_function("gllm::mtp_target_verify"):
                if graph is not None:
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
        selected = None
        if self._mtp_verify_graph and nd == plan.num_rows:
            selected = self._select_verify_graph(nd, width, plan.meta[:, RowField.CTX].tolist())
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
        k, num_verify = width - 1, nd * width
        hidden = self.output_hidden_states[: plan.ids.shape[0]]
        verify_hidden = hidden[:num_verify]
        candidates = step.ids[:num_verify].view(nd, width)
        penalties = SpeculativeRepetitionPenalty.prepare(
            self.memory_manager.penalty_pool, seqs[:nd], plan.view("seq")[:nd],
            plan.penalty_row[:nd], plan.penalty[:nd])

        tail_tokens = tail_hidden = None
        if n > nd:
            tail_hidden = self._last_token_hidden(hidden, nd, n)
            # Project only the verify rows and each prompt's last token.
            logits = self.model.logits_from_hidden(torch.cat((verify_hidden, tail_hidden)))
            tail_tokens = self._mtp_sample_tail(logits[num_verify:], seqs[nd:], nd)
            logits = logits[:num_verify]
        else:
            logits = self.model.logits_from_hidden(verify_hidden)
        if not graphed:
            # A verify graph refreshes the head's KV itself.
            self.input_data.seqs = seqs
            self._mtp_sync_kv(self.input_data, hidden, tail_seqs=seqs[nd:],
                              tail_next_tokens=tail_tokens, num_verify_rows=nd)

        if penalties is not None:
            penalties.verify(logits, candidates)
        grammars = []
        if self.sampler.any_structured(plan.view("req")[:nd]):
            grammars = self.sampler._structured.mask_speculative(
                logits, seqs[:nd], plan.meta[:nd, RowField.CTX].tolist(),
                plan.ids[:num_verify].reshape(nd, width).tolist())
        drafts = candidates[:, 1:]
        with torch.profiler.record_function("gllm::mtp_accept"):
            if self._mtp_any_sampled(nd):
                temps, top_ks, top_ps, has_greedy = self._mtp_target_sampling(nd)
                generator = self._mtp_rng_step(logits.device)
                accepted, bonus = self._mtp_target_accept(
                    logits, temps.repeat_interleave(width), top_ks.repeat_interleave(width),
                    top_ps.repeat_interleave(width), drafts, None,
                    torch.rand((nd, k), generator=generator, device=logits.device),
                    generator=generator, has_greedy=has_greedy,
                )
                if get_tp_size() > 1:
                    accepted, bonus = self._mtp_bcast_tp(
                        torch.stack((accepted, bonus))).unbind(0)
            else:
                target = logits.argmax(dim=-1).view(nd, width)
                accepted = (target[:, :k] == drafts).long().cumprod(1).sum(1)
                bonus = target.gather(1, accepted[:, None]).squeeze(1)
            if penalties is not None:
                penalties.commit(candidates, accepted)
            cols = torch.arange(width, device=logits.device)
            record = torch.full((n, self._ahead_width), -1, dtype=torch.int64,
                                device=logits.device)
            record[:nd, 0] = accepted + 1
            record[:nd, 1] = candidates[:, 0]
            # Accepted drafts, then the target's own token.
            tokens = record[:nd, 2:2 + width]
            tokens[:, :k] = torch.where(cols[:k] < accepted[:, None], drafts, -1)
            tokens.scatter_(1, accepted[:, None], bonus[:, None])

        ctx = step.meta[:, RowField.CTX] + step.meta[:, RowField.QLEN]
        ctx[:nd] = step.meta[:nd, RowField.CTX] + accepted + 1
        rows = torch.arange(nd, device=logits.device) * width + accepted
        seeds = verify_hidden.index_select(0, rows)
        newest = bonus
        if tail_tokens is not None:
            record[nd:, 0] = 1
            record[nd:, 2] = tail_tokens
            seeds = torch.cat((seeds, tail_hidden))
            newest = torch.cat((bonus, tail_tokens.to(torch.int64)))
        if grammars:
            self.sampler._structured.record_speculative(grammars, self._copy_ahead(record[:nd]))
        self._draft_ahead(seqs, newest, seeds, ctx, record[:, 2 + width:])
        self._send_ahead(record)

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
        Runs on the head's captured chains, in as many as the rows need."""
        plan, step = self._mtp_staged_step
        rows = self._can_draft_ahead(plan)
        most = max(self._drafter.greedy_graphs)
        for at in range(0, len(rows), most):
            part = rows[at:at + most]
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

            def prepare(bucket):
                self._mtp_gpu_prep.push_meta(
                    chosen, bucket, epoch=self._mtp_prep_epoch, row_meta=plan.meta[part],
                    device_meta=take(step.meta), row_state=take(step.state),
                    dummy_page=self.memory_manager.dummy_page,
                    ctx_lens_gpu=take(ctx), x1_gpu=newest,
                )
                return self._mtp_gpu_prep

            with torch.profiler.record_function("gllm::mtp_draft_chain"):
                drafts = self._drafter.draft_step(DraftRequest(
                    seqs=chosen, ctx_lens=[], x1=[], x1_tokens=newest, x1_gpu=newest,
                    x1_is_gpu=True, hidden=take(hidden), k=out.shape[1], nd=len(part),
                    prepare=prepare,
                )).drafts_gpu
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
