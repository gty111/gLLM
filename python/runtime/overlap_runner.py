"""The model runner of the overlap worker loop: a step is launched on its own
CUDA stream while the one before it still runs, its inputs resolved on the
device, and its output copied to the host behind it."""

from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
from logger import logger

from gllm.distributed.parallel_state import (
    get_last_pp_rank,
    get_local_rank,
    get_next_pp_rank,
    get_output_rank,
    get_pp_size,
    get_rank,
    get_tp_group,
    get_tp_rank,
    get_tp_size,
    is_dp_attn,
    is_first_pp_rank,
    is_last_pp_rank,
    is_output_rank,
    recv_pp_data_async,
    recv_pp_tokens_from_last_stage,
    send_pp_data_async,
    send_pp_tokens_to_previous_stages,
)
from gllm.runtime.async_runtime import FutureMap, OverlapRuntime
from gllm.runtime.dp_step import DpPlan
from gllm.runtime.model_runner import ModelRunner
from gllm.speculative.pipeline import MtpPipelineMixin


class OverlapModelRunner(MtpPipelineMixin, ModelRunner):
    """ModelRunner with FutureMap-based overlap scheduling across TP and PP."""

    def init(self, mp_load_progress=None):
        # Create the overlap CUDA streams BEFORE ``super().init()`` so that
        # ``capture_graph`` (invoked from inside ``super().init()``) can use
        # ``forward_stream`` as the capture stream. Capture stream must equal
        # replay stream: a mismatch makes the NCCL kernels baked into the
        # graph drift TP ranks out of lockstep over many decode steps.
        device = torch.device(f"cuda:{get_local_rank()}")
        self.overlap_runtime = OverlapRuntime(device)
        self.forward_stream = self.overlap_runtime.forward_stream
        self.copy_stream = self.overlap_runtime.copy_stream
        self.feedback_stream = self.overlap_runtime.feedback_stream
        super().init(mp_load_progress)
        # Route hybrid (GDN/Mamba) prefix-cache snapshot restores onto
        # ``forward_stream``. The snapshot WRITE runs inside the forward on
        # this stream; the restore is issued later from the scheduler on the
        # CPU thread (otherwise the default stream), so without sharing a
        # stream the restore could read a snapshot the in-flight forward has
        # not finished writing. Same-stream FIFO ordering closes that race.
        if getattr(self.memory_manager, "ssm_segment", None) is not None:
            self.memory_manager.ssm_segment.restore_stream = self.forward_stream
        self._init_overlap_buffers()

    def capture_graph(self, stream: Optional[torch.cuda.Stream] = None):
        # Capture stream must equal replay stream (see ``init``), or NCCL
        # kernels baked into the graph drift TP ranks out of lockstep.
        super().capture_graph(stream=self.forward_stream)

    # Read-only facades over the overlap-only state built by
    # ``_init_overlap_buffers`` during ``init``; consumed by the worker.

    @property
    def overlap_depth(self) -> int:
        """How many launched batches may stay un-retired."""
        return self._overlap_depth

    @property
    def next_tokens_bufs(self):
        """Pinned CPU staging slots for sampled tokens, keyed by buf idx."""
        return self._next_tokens_bufs

    @property
    def lp_sampled_bufs(self):
        return self._lp_sampled_bufs

    @property
    def lp_topval_bufs(self):
        return self._lp_topval_bufs

    @property
    def lp_topid_bufs(self):
        return self._lp_topid_bufs

    def _init_overlap_buffers(self, num_prefill_chunks: int = 256) -> None:
        device = self.forward_stream.device
        self.future_map = FutureMap(
            max_running_requests=self.max_running_seqs,
            context_len=self.model_max_length,
            chunked_prefill_size=num_prefill_chunks,
            device=device,
        )
        # How many launched batches the overlap worker leaves un-retired.
        #
        # Under PP the pipeline stalls once per turn-over of the in-flight set
        # -- measured as a bubble of ~1.7 ms recurring with a period of exactly
        # ``depth + 1`` launches, against ~0.44 ms for every other launch --
        # so a deeper queue amortizes that fixed stall over more batches. The
        # cost is latency, not throughput: a batch's tokens reach the frontend
        # ``depth`` launches after it runs, and a finished sequence keeps its
        # row (and pages) for that long too.
        # ``pp_size + 2`` for PP: the stall recurs once per ``depth + 1``
        # launches, and a sweep at PP=2 measured 1983 / 2020 / 2023 / 2019
        # tok/s at depths 2 / 4 / 6 / 8 -- flat from 4 on, because the stall
        # itself grows as it is spread thinner. 4 and 6 tie within noise, so
        # take the shallower one: depth also delays output publication and
        # EOS detection by that many launches. PP=1 has no cross-stage token
        # round-trip and keeps the historical lag of one.
        self._overlap_depth = get_pp_size() + 2 if get_pp_size() > 1 else 1
        # One pinned staging slot per batch that can be live at once: ``depth``
        # un-retired, the one just launched, and the one being written.
        self._num_output_bufs = max(2, self._overlap_depth + 2)
        def output_bufs(dtype, *width):
            return [torch.zeros((self.max_running_seqs, *width), dtype=dtype, pin_memory=True)
                    for _ in range(self._num_output_bufs)]

        self._next_tokens_bufs = output_bufs(torch.long)
        self._next_tokens_buf_idx = 0
        # Per-token logprobs, by the same ``buf_idx``. Only written on the
        # output rank and when a batch requested some; sized to the OpenAI
        # ``top_logprobs`` ceiling so the top-k columns never overflow.
        self._max_top_logprobs = 20
        self._lp_sampled_bufs = output_bufs(torch.float32)
        self._lp_topval_bufs = output_bufs(torch.float32, self._max_top_logprobs)
        self._lp_topid_bufs = output_bufs(torch.long, self._max_top_logprobs)
        if self.mtp_ahead:
            self._init_ahead_buffers()
        logger.info(
            "Overlap scheduling enabled: future_limit=%s tp_size=%s",
            self.future_map.future_limit,
            get_tp_size(),
        )

    def _next_output_buf(self) -> int:
        """The host output slot of the step about to launch."""
        idx = self._next_tokens_buf_idx
        self._next_tokens_buf_idx = (idx + 1) % self._num_output_bufs
        return idx

    def _run_forward_on_stream(self, num_cal_tokens: int, dp=None) -> int:
        if dp is not None:
            return self._run_dp_forward(num_cal_tokens, dp)
        bucket = None
        if self.check_decode_batch():
            bucket = self.decode_graphs.bucket_for(num_cal_tokens)
        if bucket is not None:
            return self._replay_decode(bucket)
        if not self._run_generic_piecewise_forward(num_cal_tokens):
            self.forward()
        return num_cal_tokens

    def _replay_decode(self, bucket: int) -> int:
        num_cal_tokens = self.input_data.pad_for_cuda_graph(bucket)
        self.decode_graphs[bucket].replay()
        return num_cal_tokens

    def _run_dp_forward(self, num_cal_tokens: int, plan: DpPlan) -> int:
        if not self.mtp_ahead:
            self._join_dp_drafts(plan)
        return self._run_dp_target(num_cal_tokens, plan)

    @torch.inference_mode()
    def run_batch_async(
        self, dp: Optional[DpPlan] = None
    ) -> Tuple[torch.cuda.Event, int, Optional[int]]:
        """Launch one pipeline stage on ``forward_stream`` without host waits.

        ``dp`` (DP attention only) is what the replicas run together this
        step; see :meth:`plan_dp_step`. Returns ``(done, buf_idx, lp_k)``: the
        event after which host slot ``buf_idx`` holds the step's output, and
        how many top alternatives its logprobs have (``None`` without any).
        """
        batch_size = len(self.input_data.seqs)
        buf_idx = self._next_output_buf()
        # Which slots a step's tokens take is known on the CPU, so that no
        # device value has to be read back for it.
        future_indices = self.future_map.alloc_future_indices(batch_size)

        # ``prepare_input`` enqueued all H2D + (VL) embed work immediately
        # before this call on ``forward_stream``. FIFO ordering protects the
        # shared input buffers without cross-stream events.
        default_stream = torch.cuda.current_stream()
        with torch.cuda.stream(self.forward_stream):
            if is_dp_attn():
                # DP metadata collectives run on the worker's default stream
                # and must precede the forward. Nothing else does.
                self.forward_stream.wait_stream(default_stream)
            num_tokens = self._receive_inputs()
            num_tokens = self._run_forward_on_stream(num_tokens, dp)
            if not is_last_pp_rank():
                return self._send_activations(num_tokens, future_indices, buf_idx)

            hidden = self.output_hidden_states[:num_tokens]
            next_tokens, logprobs, lp_k = self._sample(hidden)
            self.sampler.stage_structured_feedback(next_tokens, stream=self.copy_stream)
            self._sync_draft_state(hidden, next_tokens)
            self._publish_tokens(hidden, next_tokens, future_indices)
        return self._stage_output(next_tokens, logprobs, lp_k, buf_idx), buf_idx, lp_k

    def _receive_inputs(self) -> int:
        """Complete the staged input on the device: the tokens of steps still
        in flight, the activations of the stage before this one, and the
        embeddings of media. Returns the step's token count."""
        tokens_cpu = self.input_data.tokens_cpu
        num_tokens = tokens_cpu.shape[0]
        if is_last_pp_rank():
            has_futures = self.future_map.has_futures(tokens_cpu)
        else:
            has_futures = self.future_map.wait_for_inputs(tokens_cpu, self.forward_stream)
        if has_futures:
            self.future_map.resolve_future(self.input_data.tokens[:num_tokens])

        # PP followers receive activations directly on the forward stream.
        # ``irecv`` establishes stream ordering, so the model forward below
        # consumes the buffer only after its upstream producer has sent it;
        # the worker thread remains free to prepare later batches.
        #
        # Staging this in a two-slot ring on its own stream -- to break the
        # write-after-read coupling that makes the pipeline critically
        # damped -- measured 1.2% slower for the send half and 2.3% for both
        # halves, bitwise-identical output either way: at decode microbatch
        # widths (16 tokens, 164 KB) the cross-stream handoff costs more
        # than the slack it buys.
        if not is_first_pp_rank():
            recv_pp_data_async(
                get_last_pp_rank(),
                num_tokens,
                self.input_hidden_states,
                self.input_residual,
                self.model.ret_residual,
            )

        # The VL re-embed of the leading text tokens.
        if self.use_mm:
            self._fixup_vl_decode_embeddings()
        return num_tokens

    def _send_activations(self, num_tokens: int, future_indices, buf_idx: int):
        """Pass the stage's activations on and post the receive of the tokens
        they lead to; returns what :meth:`run_batch_async` does."""
        # The input metadata may be overwritten as soon as this stage's
        # forward completes; activation/token P2P below touches only the
        # output and FutureMap buffers.
        output = (self.output_hidden_states[:num_tokens], self.output_residual[:num_tokens])
        send_pp_data_async(output if self.model.ret_residual else output[0], get_next_pp_rank())
        # Post the sampled-token receive now, outside the
        # ``forward_stream`` context: this batch's activations are on
        # their way, so the collective has a full stage time to drain
        # before any collect asks for it. Deferring it to the collect
        # step (or to whenever a successor's input happens to reference
        # the slot) pinned the receive to two launches after dispatch,
        # i.e. always while the last stage was still forwarding this
        # batch -- its NCCL kernel then spun ~one forward and the
        # driver's ``copy_done.synchronize()`` paid for it, no matter
        # how deep the collect lag was.
        batch_size = len(self.input_data.seqs)
        if self.mtp_ahead:
            copy_done = self._recv_ahead(batch_size, buf_idx)
        else:
            copy_done = self.complete_pp_token_feedback(
                self.future_map.slot_ids(future_indices), batch_size, buf_idx)
        return copy_done, buf_idx, None

    def _sample(self, hidden):
        """Sample each row's next token from the forward's ``hidden`` states;
        returns ``(tokens, logprobs, lp_k)``, the tokens the same on every TP
        rank. ``logprobs`` are the sampler's when a row asked for some on the
        output rank, which alone reports them, with ``lp_k`` alternatives."""
        logits = self.model.compute_logits(self.input_data, hidden)
        self.input_data.prepare_sample()
        self.memory_manager.penalty_pool.apply_resolved_tokens(self.input_data)
        tokens = logprobs = lp_k = None
        # Determinism/deadlock note: ``compute_logits`` all-gathers, so EVERY
        # TP rank holds full logits and CAN sample -- and under the overlap
        # pipeline every rank MUST. If only the output rank ran the (heavier,
        # multi-round rejection) sampling kernel, the per-rank GPU-time
        # asymmetry would drift ranks out of lockstep and interleave the
        # get_tp_group collective sequence (graph all-reduce -> LM-head
        # all-gather -> token broadcast) across iterations -> NCCL deadlock.
        # All ranks therefore run the sampler for timing symmetry; the
        # broadcast below keeps the output rank's draw authoritative for
        # correctness (sampling amplifies fp all-reduce epsilon).
        # MTP verifies on every TP rank, including greedy batches. Keep
        # grammar histories alive on all ranks already during prefill and
        # ordinary decode, so entering MTP never starts a fresh matcher
        # after tokens have been emitted on the output rank.
        if (is_output_rank() or not self.input_data.sample_flags.all_greedy
                or self.sampler.structured_step(self.input_data)):
            # The current forward is already enqueued. Advance grammar
            # from the previous authoritative D2H result while it runs;
            # only mask application and sampling follow on the GPU stream.
            if self.mtp_ahead and self.sampler._structured is not None:
                # What a request's last verify step accepted.
                self.sampler._structured.finish_speculative(self.input_data.seqs)
            structured = self.sampler.prepare_structured(logits, self.input_data)
            tops = self.input_data.row_logprobs_cpu
            if is_output_rank() and (tops >= 0).any():
                lp_k = min(self._max_top_logprobs, int(tops.max()))
                tokens, logprobs = self.sampler.forward_gpu(
                    logits, self.input_data, True, lp_k, structured=structured)
            else:
                tokens = self.sampler.forward_gpu(logits, self.input_data, structured=structured)
        # Prompt logprobs accumulate directly onto the (real) seqs; the
        # scheduler ships the completed list once the prompt finishes
        # prefill. Gated inside the helper on the plan's prompt-logprobs
        # counts.
        # Run on ALL last-PP TP ranks (outside the output-rank block): it
        # re-enters the LM head (a TP all-gather) and must stay balanced
        # across the TP group. Every rank has identical seqs, so the result
        # is identical; only the output rank's IPC package is forwarded.
        self._compute_prompt_logprobs(self.input_data.seqs, hidden)
        if get_tp_size() > 1:
            if tokens is None:
                tokens = torch.empty(
                    len(self.input_data.seqs), dtype=torch.long, device=self.input_data.tokens.device)
            # Use the TP group so that this broadcast goes through the
            # same NCCL communicator as the model's all_reduces. Sharing
            # one communicator means NCCL's per-communicator FIFO
            # ordering implicitly serializes broadcast vs all_reduce
            # within a rank, removing a class of cross-communicator
            # ordering hazards that were occasionally letting TP ranks
            # store stale tokens into ``token_ids_buf`` and surface as
            # repetition loops in long generations.
            #
            # ``src`` is a *global* rank. In DP+EP each DP group is its own
            # TP subgroup, so the group's output rank is its local tp_rank-0
            # (``get_rank() - get_tp_rank()``), not the world's output rank
            # 0 (which isn't even a member of group>0's TP subgroup).
            tp_src = get_rank() - get_tp_rank() if is_dp_attn() else get_output_rank()
            dist.broadcast(tokens, src=tp_src, group=get_tp_group())
        return tokens, logprobs, lp_k

    def _sync_draft_state(self, hidden, next_tokens) -> None:
        """Keep the drafter's K/V and seeds up to date over a step that did
        not speculate.

        Without its K/V these tokens leave a gap the draft would later read
        off a recycled page. It is written AFTER the token broadcast -- a rank
        that wrote different K/V would propose different drafts and diverge --
        and BEFORE the next batch's FIFO-ordered input writes.
        """
        with torch.profiler.record_function("gllm::mtp_head_kv_sync"):
            self._mtp_sync_kv(
                self.input_data, hidden, tail_seqs=self.input_data.seqs,
                tail_next_tokens=next_tokens,
            )
        self._mtp_record_relay(self.input_data, hidden)

    def _publish_tokens(self, hidden, next_tokens, future_indices) -> None:
        """Hand the sampled tokens to the steps and stages that read them."""
        if self.mtp_ahead:
            self.publish_ahead(self.input_data.seqs, next_tokens, hidden)
            return
        self.future_map.store_to_map(future_indices, next_tokens)
        if get_pp_size() > 1:
            # Issue the feedback broadcast on ``feedback_stream``, not on
            # ``forward_stream``. ``Work.wait()`` blocks the issuing stream
            # until the collective completes, and a broadcast completes
            # only once every earlier stage has posted its matching
            # receive -- which happens on their collect step, several
            # launches later. Leaving it on ``forward_stream`` therefore
            # gated this stage's *next* forward on the driver's CPU loop
            # and serialized the whole pipeline.
            self.feedback_stream.wait_stream(self.forward_stream)
            next_tokens.record_stream(self.feedback_stream)
            with torch.cuda.stream(self.feedback_stream):
                send_pp_tokens_to_previous_stages(next_tokens)

    def _stage_output(self, next_tokens, logprobs, lp_k, buf_idx: int) -> torch.cuda.Event:
        """Copy what this rank reports to host slot ``buf_idx``; the event
        that ends the step. The first stage reports the tokens, the output
        rank the logprobs."""
        copies = []
        if is_first_pp_rank() and (get_tp_size() > 1 or is_output_rank()):
            copies.append((self._next_tokens_bufs[buf_idx], next_tokens))
        if logprobs is not None:
            sampled, top_vals, top_ids = logprobs
            copies.append((self._lp_sampled_bufs[buf_idx], sampled))
            if lp_k > 0:
                copies.append((self._lp_topval_bufs[buf_idx][:, :lp_k], top_vals))
                copies.append((self._lp_topid_bufs[buf_idx][:, :lp_k], top_ids))
        done = torch.cuda.Event()
        if not copies:
            done.record(self.forward_stream)
            return done
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_stream(self.forward_stream)
            for host, value in copies:
                # These sources were allocated on ``forward_stream`` and
                # die with this call. Without ``record_stream`` the caching
                # allocator hands their blocks to the next batch's
                # forward-stream allocations while this D2H is still
                # queued, and the copy reads that batch's int32 metadata
                # as "tokens".
                value.record_stream(self.copy_stream)
                host[: value.shape[0]].copy_(value, non_blocking=True)
        done.record(self.copy_stream)
        return done

    def complete_pp_token_feedback(
        self, future_slot_ids: List[int], batch_size: int, buf_idx: int
    ) -> torch.cuda.Event:
        """Post delayed PP sampled-token feedback for one pending batch.

        Delaying this receive until collect keeps the launch-current then
        correct-previous ordering.  FutureMap still records a slot-specific
        event, so a dependent successor can wait on the GPU without a global
        stream synchronization.
        """
        if is_last_pp_rank():
            raise RuntimeError("last PP rank produces rather than receives feedback")
        if not future_slot_ids:
            raise ValueError("PP feedback requires at least one future slot")
        with torch.cuda.stream(self.feedback_stream):
            future_tokens = self.future_map.feedback_buffer(future_slot_ids)
            recv_pp_tokens_from_last_stage(future_tokens)
            self.future_map.commit_feedback(future_slot_ids, future_tokens)
            feedback_done = torch.cuda.Event()
            feedback_done.record(self.feedback_stream)
        self.future_map.mark_ready(future_slot_ids, feedback_done)

        if is_first_pp_rank():
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(feedback_done)
                future_tokens.record_stream(self.copy_stream)
                self._next_tokens_bufs[buf_idx][:batch_size].copy_(
                    future_tokens, non_blocking=True
                )
            copy_done = torch.cuda.Event()
            copy_done.record(self.copy_stream)
            return copy_done
        return feedback_done
