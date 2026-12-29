"""MTP (Multi-Token Prediction) speculative decoding.

Method bodies here were moved verbatim out of ``gllm.runtime.model_runner``;
:class:`MtpMixin` is mixed into ``ModelRunner`` (and thereby
``OverlapModelRunner``) so every ``self`` reference and call site keeps its
original meaning.
"""

import contextlib
from typing import List, Optional

import numpy as np
import torch
import torch.distributed as dist
from attr import dataclass, field
from logger import logger

from gllm.distributed.parallel_state import (
    get_rank,
    get_tp_group,
    get_tp_rank,
    get_tp_size,
    is_dp_attn,
    is_last_pp_rank,
)
from gllm.runtime.graph_capture import capture_sizes_progress
from gllm.runtime.input_kernels import RowField
from gllm._worker import Request
from gllm.speculative.async_state import MtpAsyncBatchState, MtpAsyncCompletion
from gllm.layers.sampling_kernels import (
    ProposalDist,
    accept_and_draw,
    cutoff_mass,
    draw_seeds,
    scaled_softmax,
)
from gllm.runtime.graph_capture import GraphBuckets
from gllm.speculative.backend import select_speculative_backend
from gllm.speculative.drafter import DraftRequest
from gllm.speculative.dspark_drafter import DSparkDrafter
from gllm.speculative.gpu_prep import MtpGpuPrep
from gllm.speculative.mtp_head import MtpHeadDrafter
from gllm.speculative.relay import DraftSeeds
from gllm.speculative.repetition_penalty import SpeculativeRepetitionPenalty
from gllm.speculative.staging import MtpStagingBuffers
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


class MtpMixin:
    """MTP speculative-decoding methods mixed into ``ModelRunner``."""

    # ``(plan, DeviceStep)`` of a speculative step the engine core staged,
    # set by the worker for the duration of its launch.
    _mtp_staged_step = None
    # What the DP replicas run together during that launch (a ``DpPlan``).
    _mtp_dp = None
    # The last of several pipeline stages drafts right after it samples
    # (``gllm.speculative.pipeline``) instead of when the next step starts.
    mtp_ahead = False

    def _init_drafter(self) -> None:
        """Settle on a drafter, now that the model is loaded."""
        # An MTP head was built if the checkpoint has one and MTP was asked for.
        has_head = getattr(self.model, "mtp", None) is not None
        if self.mtp_ahead:
            # The head is on the last stage, but every stage verifies.
            heads = [None] * dist.get_world_size()
            dist.all_gather_object(heads, has_head)
            has_head = self.mtp_ahead = any(heads)
        if not self.dspark_enabled and not has_head:
            self.speculative_num_draft_tokens = 0
        # From here on, whether steps can speculate.
        self.mtp_enabled = has_head and self.speculative_num_draft_tokens > 0
        # The drafter behind the shared speculative pipeline: DSpark, or the
        # target's own MTP head.
        self._drafter = None
        if self.dspark_enabled:
            # DSpark drives the shared MTP pipeline through a drafter: its K/V
            # are extra layers of the target segment, fed from hidden taps that
            # every target forward writes to a persistent sink.
            self.mtp_enabled = True
            text = getattr(self.model, "language_model", self.model)
            layer_ids = tuple(self.dspark.config.target_layer_ids)
            taps = torch.empty(
                (self.max_num_batched_tokens, len(layer_ids) * text.config.hidden_size),
                dtype=self.model_loader.dtype, device="cuda",
            )
            text.model.set_hidden_tap_sink(layer_ids, taps)
            self._drafter = DSparkDrafter(
                self.dspark,
                kv_base_layer=getattr(self.model, "num_kv_layers", self.model.num_layers),
                taps=taps,
            )
            self._drafter.attach(self)
        elif self.mtp_enabled and is_last_pp_rank():
            self._drafter = MtpHeadDrafter(self)
        if self.config.speculative_backend == "mtp" and not self.mtp_enabled:
            raise ValueError("mtp requires a loaded compatible MTP head")
        if (
            self.config.speculative_num_draft_tokens is not None
            and not self.dspark_enabled and not self.mtp_enabled and is_last_pp_rank()
        ):
            raise ValueError("speculative_num_draft_tokens requires a loaded compatible MTP head")
        self.speculative_backend = select_speculative_backend(
            dspark_enabled=self.dspark_enabled, mtp_enabled=self.mtp_enabled,
        )
        count = self.speculative_num_draft_tokens
        logger.info(
            "Speculative backend=%s, requested_proposals=%s, proposals=%d, verify_width=%d",
            self.speculative_backend.name,
            self.config.speculative_num_draft_tokens, count, count + 1,
        )

    def _init_speculation(self) -> None:
        """State of the speculative steps, by what the drafter needs."""
        device = self.output_hidden_states.device
        self._mtp_draft_graph = (
            self.speculative_backend.capabilities.cuda_graph
            and isinstance(self._drafter, MtpHeadDrafter)
            and not self.disable_cuda_graph
        )
        self._mtp_penalties = None
        # The verify forward, ``1 + k`` tokens per decode row, takes nearly all of
        # a speculative step, most of it launch overhead when it runs eagerly.
        self._mtp_verify_graph = (
            self.speculative_backend.capabilities.cuda_graph
            and self.mtp_enabled
            and not self.disable_cuda_graph
            and getattr(self.model, "supports_mtp_verify_cuda_graph", True)
        )
        self.verify_graphs = GraphBuckets()
        self.verify_prefix_graphs = GraphBuckets()
        self._verify_prefix_budget = 0
        # Every target forward that samples a request's next token also keeps
        # the hidden state that predicted it, which seeds the next draft, by
        # engine-core request slot, with the context ``ctx`` whose single
        # uncached token it predicts.
        self._mtp_seeds = DraftSeeds(
            self.max_running_seqs, device,
            self.output_hidden_states.shape[-1] if self.mtp_enabled and not self.mtp_ahead else 0,
            self.output_hidden_states.dtype,
        )
        # The device state of the speculative batch in flight.
        self._mtp_async_state: Optional[MtpAsyncBatchState] = None
        # One-shot warning for unsupported visual KV refresh (e.g. a last PP
        # stage without the encoder's features). Qwen's local encoder supplies
        # shifted visual rows, including prefill chunk-boundary lookahead.
        self._mtp_kv_sync_mm_warned = False
        # Speculating multiplies a step's target work by ``1 + k``, which pays
        # only while the decode batch leaves the GPU under-utilized. Larger
        # batches than this take plain steps; 0 sets no limit.
        self._mtp_max_batch = int(self.config.mtp_max_batch or 0)
        if self.mtp_enabled and self._mtp_max_batch > 0:
            logger.info(
                f"MTP batch gate: speculating only while the decode batch is "
                f"<= {self._mtp_max_batch} seqs; larger batches take a plain "
                f"decode step."
            )
        # Derives the draft and verify inputs on the device.
        self._mtp_gpu_prep = None
        if self.mtp_enabled:
            self._mtp_gpu_prep = MtpGpuPrep(
                max_bs=max(self.max_running_seqs, 1),
                page_tables=self.input_data.page_tables,
                bt_width=(1 + self.speculative_num_draft_tokens if self.memory_manager.use_ssm_cache else 0),
                page_size=self.page_size,
                uses_mrope=self.uses_mrope,
                device=device,
            )
        # TP ranks draw from one seeded generator, or their caches would diverge.
        self._mtp_rng = None  # lazily built on the compute device
        self._mtp_step = 0
        # Pinned and device buffers that spare each step allocations and pageable
        # copies, which synchronize with the device.
        self._mtp_staging = MtpStagingBuffers(
            capacity=max(self.max_running_seqs, 1),
            max_tokens=self.max_num_batched_tokens,
            device=device,
        )
        # Bumped once per :meth:`step_once_mtp` so the GPU prep can memoize its
        # per-step staging across the draft and verify phases.
        self._mtp_prep_epoch = 0

    def _mtp_decide(self, num_decodes: int) -> bool:
        """Whether a step of ``num_decodes`` decode rows speculates: a pure
        function of what every TP/PP rank sees identically, so they agree
        without a collective. Declining is always safe: the uncached token
        stays the request's next input and the plain step records a fresh
        relay."""
        qlen = 1 + self.speculative_num_draft_tokens
        fits_token_budget = (
            qlen > 1 and num_decodes * qlen <= self.max_num_batched_tokens
        )
        fits_perf_gate = self._mtp_max_batch <= 0 or num_decodes <= self._mtp_max_batch
        # DP replicas draft on one graph: each of them has to fit the largest.
        # Drafting ahead takes as many chains as the rows need.
        drafts_together = (not is_dp_attn() or self.mtp_ahead
                           or self._drafter.has_graph(num_decodes, sampled=False))
        return fits_token_budget and fits_perf_gate and drafts_together

    def mtp_context_compatible(self, ctx) -> bool:
        """Fit the whole verify window, including optimistic overlap tokens.

        Only the context limit bounds the window: page tables and GPU metadata
        are sized for ``model_max_length``. A row near its output budget still
        verifies; commit keeps only the tokens the budget allows and retires
        it, so one short row does not push the whole cohort to plain decode.
        CPU placeholders bound the in-flight accepted length from above, so
        this check needs no device read. Declining speculation lets the worker
        drain that completion before preparing ordinary one-token decode.
        """
        width = 1 + self.speculative_num_draft_tokens
        # ``c`` cached tokens and the uncached one before the window.
        return all(c + 1 + width <= self.model_max_length for c in ctx)

    def mtp_begin_iter(self, num_decodes: Optional[int], *, seq_ids=None, reqs=None,
                       ctx=None) -> bool:
        """Decide whether the iteration speculates.

        ``num_decodes=None`` marks an iteration without an eligible decode
        partition. When supplied, the decode rows' ``seq_ids``, request
        slots ``reqs`` and cached tokens ``ctx`` (all the engine core's) also
        bound the fixed verify window by the context limit and need draft
        seeds.
        """
        if not num_decodes or not self.mtp_enabled:
            return False
        if reqs is not None and not (
            self.mtp_context_compatible(ctx) and self.mtp_relay_ready(seq_ids, reqs, ctx)
        ):
            return False
        return self._mtp_decide(num_decodes)

    def mtp_relay_ready(self, seq_ids, reqs, ctx) -> bool:
        """Whether every decode row has a draft seed for its uncached last
        token; ``seq_ids``, ``reqs`` and ``ctx`` name each row's request, its
        slot and its cached tokens.

        A seed holds the target hidden state that predicted the token at
        position ``ctx``. It seeds the draft for that token only while it is
        still the request's single uncached input. Rows of the live overlap
        cohort keep the same seed on the device.
        """
        state = self._mtp_async_state
        live = set(state.seq_ids) if state is not None else ()
        host = [(req, c) for seq_id, req, c in zip(seq_ids, reqs, ctx) if seq_id not in live]
        return not host or bool(self._mtp_seeds.ready(*zip(*host)).all())

    def _mtp_begin_state(self, nd: int) -> MtpAsyncBatchState:
        """The device state a speculative step of ``nd`` rows starts from: each
        row's uncached last token ``x1``, the length of the context before it
        and the hidden state that predicted it, the draft's seed. The state is
        that of the step in flight if this one continues it, else installed
        from the staged plan and the recorded seeds."""
        state = self._mtp_async_state
        if state is not None and self._mtp_chained():
            return state
        plan, device = self._mtp_staged(nd)
        reqs = plan.view("req")[:nd].tolist()
        seq_ids = plan.view("seq")[:nd].tolist()
        ready = self._mtp_seeds.ready(reqs, plan.meta[:nd, RowField.CTX])
        if not ready.all():
            missing = [seq_id for seq_id, ok in zip(seq_ids, ready) if not ok]
            raise RuntimeError(f"MTP step scheduled without draft seeds for {missing}")
        hidden = self._mtp_seeds.gather(reqs)
        if state is None:
            state = self._mtp_async_state = MtpAsyncBatchState(
                max_batch_size=self.max_running_seqs,
                k=self.speculative_num_draft_tokens,
                hidden_size=hidden.shape[-1],
                hidden_dtype=hidden.dtype,
                device=hidden.device,
            )
        rows = device.meta[:nd]
        state.install(seq_ids, reqs, rows[:, RowField.CTX], rows[:, RowField.X1], hidden)
        return state

    def _mtp_record_relay(self, input_data, hidden) -> None:
        """Remember each sampled row's final hidden state as its draft seed.

        Every target forward that samples a token for a request (prefill
        completion, plain decode, a mixed batch) leaves that token uncached at
        position ``ctx + qlen`` of its row. The hidden state of the row's last
        token is exactly the seed the next MTP step needs, so speculation can
        resume without another target forward. The rows come from the
        engine core's plan.
        """
        if not self.mtp_enabled or self.mtp_ahead or not is_last_pp_rank():
            return
        reqs = getattr(input_data, "row_req_cpu", None)
        if reqs is None:
            return  # a filler or warmup step
        rows = np.flatnonzero(input_data.row_samples_cpu)
        if not rows.size:
            return
        ends = input_data.row_ctx_cpu[rows] + input_data.row_qlen_cpu[rows]
        last = input_data.query_start_loc_cpu.numpy()[rows + 1] - 1
        index = async_tensor_h2d(last.tolist(), torch.int64, hidden.device, True)
        self._mtp_seeds.record(reqs[rows].tolist(), ends.tolist(), hidden.index_select(0, index))

    def mtp_async_can_chain(self, top_ks) -> bool:
        """Whether the decode rows, of resolved top-k ``top_ks`` (the engine
        core's: 1 for greedy rows), can consume the predecessor wholly on
        the GPU.

        Chaining is a graph/GPU-prep optimization, never a correctness
        requirement.  A bucket miss drains and resumes from the plan, whose
        context lengths the eager draft chain reads on the host.
        """
        state = self._mtp_async_state
        top_ks = np.asarray(top_ks)
        n = len(top_ks)
        sampled = bool((top_ks != 1).any())
        return bool(
            n
            and state is not None
            and state.batch_size > 0
            and self._mtp_verify_graph
            and self._drafter.has_graph(n, sampled=sampled)
            and self.verify_graphs.bucket_for(n) is not None
        )

    def mtp_publish_last_tokens(self) -> None:
        """After a speculative launch, scatter each live row's last committed
        token (its relay token) into ``last_token[req]`` on the forward
        stream. A chained successor overwrites them in stream order."""
        state = self._mtp_async_state
        self.last_tokens.scatter(list(state.reqs), state.relay_tokens, self.forward_stream)

    def mtp_async_remap(self, nd: int) -> bool:
        """Align persistent MTP state with the successor's ``nd`` verify
        rows."""
        state = self._mtp_async_state
        if state is None:
            raise RuntimeError("MTP async state is not installed")
        # The engine core names each row's row in the predecessor's state.
        plan = self._mtp_staged_step[0]
        return state.remap(
            plan.view("prev_row")[:nd], plan.view("seq")[:nd], plan.view("req")[:nd])

    # MTP rejection sampling (lossless speculative decoding under sampling)
    def _mtp_rng_step(self, device):
        """Return a TP-synchronized ``torch.Generator`` seeded for this step.

        Every column driver runs the same deterministic schedule, so seeding
        from a per-runner step counter makes the seed identical on every TP
        rank -> identical draws -> TP-consistent committed tokens (the sampling
        analog of the greedy-argmax determinism the MTP sync path relies on).
        """
        if self._mtp_rng is None:
            self._mtp_rng = torch.Generator(device=device)
        # A fixed base keeps runs reproducible; the counter advances in lockstep
        # across ranks. 0x9E3779B9 (golden-ratio) spreads consecutive seeds.
        self._mtp_rng.manual_seed(
            0x9E3779B9 * (self._mtp_step + 1) & 0x7FFFFFFFFFFFFFFF
        )
        self._mtp_step += 1
        return self._mtp_rng

    def _mtp_bcast_tp(self, tok: torch.Tensor) -> torch.Tensor:
        """Broadcast an int64 token tensor from TP-rank-0 across the TP group.

        Rejection sampling draws random tokens, so unlike greedy argmax it is NOT
        deterministic across TP ranks (per-rank logits differ by fp all-reduce
        epsilon, and multinomial amplifies that into different token picks). To
        keep every column driver's committed tokens + draft-forward inputs
        identical (the invariant the MTP sync path relies on), TP-rank-0's draws
        win: sample only there, broadcast to peers. No-op for tp_size==1.

        Uses the SAME TP communicator (``get_tp_group``) as the model's
        all-reduces and ``run_batch_async``'s token broadcast, NOT the IPC group:
        NCCL's per-communicator FIFO ordering then implicitly serializes this
        broadcast against the surrounding forward all-reduces on every rank,
        which is exactly what prevents the cross-communicator ordering hazard
        that otherwise deadlocks (broadcast on one communicator racing the
        forward all-reduce on another when ranks reach them in different orders).
        """
        if get_tp_size() <= 1:
            return tok
        dist.broadcast(tok, src=get_rank() - get_tp_rank(), group=get_tp_group())
        return tok

    def _mtp_chained(self) -> bool:
        """Whether this speculative step continues the one in flight on the
        device, which the engine core decides and has remapped the state
        for."""
        staged = self._mtp_staged_step
        return staged is not None and bool(staged[0].chain)

    def _mtp_staged(self, nd: int):
        """This step's staged ``(plan, DeviceStep)``, which the worker sets
        for every speculative launch; its first ``nd`` rows verify."""
        staged = self._mtp_staged_step
        if staged is None:
            raise RuntimeError("an MTP step runs from a staged plan")
        if staged[0].num_decode != nd:
            raise RuntimeError(f"staged step verifies {staged[0].num_decode} rows, MTP step {nd}")
        return staged

    def _mtp_any_sampled(self, nd: int) -> bool:
        """Whether a verify row samples (its top-k is not 1)."""
        plan = self._mtp_staged(nd)[0]
        n = plan.num_rows
        return bool((plan.sampling[2 * n:2 * n + nd] != 1).any())

    def _mtp_target_sampling(self, nd: int):
        """Target p's inputs: ``(temps, top_ks, top_ps)`` on the device, and
        from the host whether a row is greedy."""
        plan = self._mtp_staged(nd)[0]
        n = plan.num_rows
        return *self._mtp_sample_params(nd), bool((plan.sampling[2 * n:2 * n + nd] == 1).any())

    def _mtp_sample_params(self, nd: int):
        """``(temps, top_ks, top_ps)`` (``[nd]`` each) of the verify
        rows: views of the staged plan already on the device, as
        ordinary sampling reads them (temperature 1 when at most 1e-5, top-k
        1 for greedy rows and the vocabulary size for -1). A greedy row's
        draft therefore proposes its argmax, as an all-greedy batch's does.
        """
        plan, device = self._mtp_staged(nd)
        n = plan.num_rows
        dev = device.sampling
        return (
            dev[:nd].view(torch.float32),
            dev[2 * n:2 * n + nd],
            dev[n:n + nd].view(torch.float32),
        )

    @contextlib.contextmanager
    def mtp_profile_step(self):
        """Hold a speculative step's largest tensors around the profiled forward.

        The cache arena is sized from what the profiled target forward leaves
        free, but at the largest MTP batch a step also needs the verify logits
        over ``nd * (1 + k)`` rows and, when sampling, the draft
        distributions ``q`` ``[nd, k, vocab]``, which stay alive through the
        verify forward and the accept (captured draft graphs own a static
        one). Running the same ops at that shape keeps their blocks in the
        caching allocator, so the arena is sized from what remains.
        """
        if not (self.mtp_enabled and is_last_pp_rank()):
            yield
            return
        k = self.speculative_num_draft_tokens
        nd = min(self.max_running_seqs, self.max_num_batched_tokens // (1 + k))
        if self._mtp_max_batch > 0:
            nd = min(nd, self._mtp_max_batch)
        # Hybrid models run out of recurrent state slots long before the token
        # budget; the arena will be at most this large.
        by_state = self.memory_manager.max_recurrent_requests(self.memory_manager.usable_free())
        if by_state is not None:
            nd = min(nd, by_state)
        if k < 1 or nd < 1:
            yield
            return
        vocab = self.memory_manager.vocab_size
        dev = torch.device("cuda", torch.cuda.current_device())
        dtype = self.model_loader.dtype
        rows = nd * (1 + k)

        def params(n):
            return (
                torch.ones(n, device=dev),
                torch.full((n,), vocab, dtype=torch.int32, device=dev),
                torch.full((n,), 0.95, device=dev),
            )

        # Draft: the logits it samples from (DSpark's block forward yields
        # all k positions at once) and one position's transform into q.
        width = k if getattr(self, "dspark_enabled", False) else 1
        graphed = self._drafter.has_graph(nd, sampled=True)
        q = ProposalDist.zeros(1 if graphed else nd, k, vocab, dtype, dev)
        logits = torch.zeros((nd, width, vocab), dtype=dtype, device=dev)
        if graphed:
            q = ProposalDist(q.probs.expand(k, nd, vocab), q.cutoff.expand(nd, k),
                             q.mass.expand(nd, k))
        else:
            q.draw(0, logits[:, 0], *params(nd))
        del logits
        yield
        v_logits = torch.zeros((rows, vocab), dtype=dtype, device=dev)
        self._mtp_target_accept(
            v_logits, *params(rows),
            torch.zeros((nd, k), dtype=torch.int64, device=dev), q,
            torch.zeros((nd, k), device=dev), has_greedy=False,
        )
        torch.cuda.synchronize()
        del q, v_logits

    # Planning allowance for the target accept, per element of a chunk's
    # ``[rows, vocab]`` logits: their probabilities, which the kernels read in
    # place. This is not a measured allocator bound: arena profiling must
    # exercise the same transforms. One complete request is the minimum block
    # even if it exceeds this budget.
    _TARGET_P_CHUNK_BYTES = 512 << 20
    _TARGET_P_BYTES_PER_ELEMENT = 2

    @staticmethod
    def _mtp_target_stats(
        logits, temps, top_ks, top_ps, *, has_greedy=True,
    ):
        """Target p of each row as ``(probs, cutoff, mass, greedy_ids)``.

        p follows ordinary sampling's joint top-k / top-p rule on the original
        probabilities, which stay in the softmax dtype until consumed. A
        greedy row's p is one-hot at its ``greedy_ids`` entry (-1 elsewhere).
        """
        # The argmax is that of the logits, as in ordinary sampling: scaling
        # preserves it, and rounded probabilities could tie.
        probs = scaled_softmax(logits, temps)
        greedy_ids = torch.where(top_ks == 1, logits.argmax(-1), -1) if has_greedy else None
        cutoff, mass = cutoff_mass(probs, top_ks, top_ps)
        return probs, cutoff, mass, greedy_ids

    def _mtp_target_accept(
        self, logits, temps, top_ks, top_ps, drafts, q, u, *,
        generator=None, has_greedy=True,
    ):
        """Rejection accept against the target distribution p.

        ``logits`` holds ``1 + k`` verify rows per request and ``drafts``
        ``[nd, k]`` tokens drawn from ``q``: accept each with probability
        ``min(1, p/q)`` (``u`` holds the uniforms). Returns the accepted count
        ``[nd]`` and the token drawn after the accepted drafts ``[nd]``, from
        the residual ``(p-q)+`` of the first rejection or from p.
        """
        nd, k = drafts.shape
        width, vocab = k + 1, logits.shape[-1]
        per = max(self._TARGET_P_CHUNK_BYTES
                  // (self._TARGET_P_BYTES_PER_ELEMENT * vocab * width), 1)
        seeds = draw_seeds(nd, logits.device, generator)
        accepted = torch.empty(nd, dtype=torch.int64, device=logits.device)
        tokens = torch.empty_like(accepted)
        for a in range(0, nd, per):
            b = min(a + per, nd)
            rows = slice(a * width, b * width)
            probs, cutoff, mass, greedy_ids = self._mtp_target_stats(
                logits[rows], temps[rows], top_ks[rows], top_ps[rows],
                has_greedy=has_greedy,
            )
            accept_and_draw(
                probs, cutoff, mass, greedy_ids, drafts[a:b],
                q.rows(a, b) if q is not None and k else None, u[a:b], seeds[a:b], accepted[a:b], tokens[a:b],
            )
            del probs, cutoff, mass, greedy_ids
        return accepted, tokens

    def _create_dummy_verify_seqs(self, nd: int, qlen: int, ctx: int = 1):
        """``(seqs, rows)`` of ``nd`` dummy MTP-verify rows (each: ``ctx``
        cached + ``qlen`` new).

        Host staging puts every dummy row on the page table's dummy row and
        its state on the padding block 0, so all KV reads and writes land
        there harmlessly; staged as verify rows they build the uniform 1+k
        shape the captured graph expects.
        """
        seqs = [
            Request(1_000_000 + i, [1] * (ctx + qlen), [], output_len=1)
            for i in range(nd)
        ]
        return seqs, ([ctx] * nd, [[1] * qlen] * nd)

    def _verify_capture_sizes(self) -> List[int]:
        """Decode buckets that get a verify graph.

        ``capture_sizes`` is expressed in decode requests, while the verify
        forward consumes ``bucket * (1+k)`` token rows. Keep verify graphs
        within the same hard token capacity used by the scheduler and the
        persistent activation buffers. Plain decode/draft graphs can still
        retain the larger request buckets because their query length is one.
        """
        qlen = 1 + self.speculative_num_draft_tokens
        return [
            bucket
            for bucket in self.capture_sizes
            if bucket * qlen <= self.max_num_batched_tokens
        ]

    @torch.inference_mode()
    def _capture_verify_graphs(self, pool):
        """Capture the full MTP-verify forward per decode bucket (init-time).

        The verify forward (target model over the uniform 1+k query per decode
        seq) is 99% of MTP step time and pure eager per-layer launch overhead.
        Capture ``self.forward()`` at each bucket into a graph keyed by bucket
        size; :meth:`step_once_mtp` pads the real verify batch up to a bucket and
        replays. Uses the fp8 decode-sparse verify kernel + batched selector,
        both graph-safe (the selector reads only static-buffer views; the kernel
        + ``get_mla_metadata`` already run inside the captured decode graph).
        """
        qlen = 1 + self.speculative_num_draft_tokens
        verify_capture_sizes = self._verify_capture_sizes()
        sparse_backend = getattr(self.model, "sparse_attention_backend", None)
        self._verify_prefix_budget = getattr(sparse_backend, "verify_direct_prefix_budget", 0)
        graph_sets = [(self.verify_graphs, False)]
        if self._verify_prefix_budget:
            graph_sets.append((self.verify_prefix_graphs, True))
            logger.info(
                "Capturing direct-prefix QSA verify graphs for up to %d tokens",
                self._verify_prefix_budget,
            )
        for bucket in capture_sizes_progress(f"MTP verify (qlen={qlen})", verify_capture_sizes):
            def verify():
                self.forward()
                self._capture_verify_head_kv(bucket, qlen)

            self.input_data.stage_and_set_input(
                *self._create_dummy_verify_seqs(bucket, qlen), num_mtp_verify_rows=bucket)
            if is_dp_attn():
                self._set_dp_capture(bucket * qlen)
            for graphs, direct_prefix in graph_sets:
                self.input_data.qsa_verify_direct_prefix = direct_prefix
                # Warm up the target and the drafter's KV write outside capture.
                verify()
                graphs.capture(bucket, verify, pool)
        self.input_data.qsa_verify_direct_prefix = False

    def _capture_verify_head_kv(self, bucket: int, qlen: int) -> None:
        """Fold the drafter's KV write for this verify batch into its graph."""
        if qlen < 2 or self._drafter is None:
            return  # an earlier pipeline stage holds no head
        self._drafter.capture_verify_kv(
            self.input_data, self.output_hidden_states, bucket, qlen
        )

    def _select_verify_graph(self, nd, qlen, ctx_lens, bucket=None):
        if qlen != 1 + self.speculative_num_draft_tokens:
            return None
        if bucket is None:
            bucket = self.verify_graphs.bucket_for(nd)
        if bucket is None:
            return None
        graph = self.verify_graphs[bucket]
        # Host context lengths bound the live device lengths from above
        # during overlap. Include all candidates in the verify window.
        if self._verify_prefix_budget and max(ctx_lens) + qlen <= self._verify_prefix_budget:
            graph = self.verify_prefix_graphs.get(bucket, graph)
        return bucket, graph

    def _verify_forward_graph(self, decode_seqs, ctx_lens, drafts, bucket) -> torch.Tensor:
        """Replay the verify graph of ``bucket`` over ``[x1, drafts]`` of each
        row; returns the real rows' hidden states.

        The per-token inputs are derived on the device, straight into the
        static buffers the graph reads.
        """
        nd, qlen = len(decode_seqs), 1 + drafts.shape[1]
        _, graph = self._select_verify_graph(nd, qlen, ctx_lens, bucket)
        self._mtp_gpu_prep_batch(decode_seqs, bucket).prepare_verify(
            self.input_data, decode_seqs, qlen, drafts)
        graph.replay()
        return self.output_hidden_states[: nd * qlen]

    def _mtp_staged_rows(self, nd: int):
        """The engine core's row meta (``[nd, ROW_W]``, host) of this step's
        verify rows."""
        return self._mtp_staged(nd)[0].meta[:nd]

    def _mtp_gpu_prep_batch(self, decode_seqs, bucket=None):
        """Stage this MTP step's per-seq facts, returning the prep helper.

        Staging is memoized per (step, bucket), so calling this from both the
        draft and the verify phase costs one pass. ``bucket=None`` takes the
        rows without padding, or as the draft staged them.
        """
        gp = self._mtp_gpu_prep
        nd = len(decode_seqs)
        if bucket is None:
            bucket = gp.bucket if gp.staged_for(self._mtp_prep_epoch) else nd
        # A step that continues the one in flight takes its rows' contexts,
        # tokens and accepted counts from there: the plan's are placeholders.
        async_state = self._mtp_async_state if self._mtp_chained() else None
        plan, device = self._mtp_staged(nd)
        gp.push_meta(
            decode_seqs,
            bucket,
            epoch=self._mtp_prep_epoch,
            row_meta=plan.meta[:nd],
            device_meta=device.meta[:nd],
            row_state=device.state,
            dummy_page=self.memory_manager.dummy_page,
            ctx_lens_gpu=async_state and async_state.context_lens,
            x1_gpu=async_state and async_state.relay_tokens,
            num_accepted_gpu=async_state and async_state.resume_num_accepted,
        )
        return gp

    def _mtp_kv_sync_active(self, input_data) -> bool:
        """Whether the drafter's KV write may run over ``input_data``."""
        if not self.mtp_enabled or not is_last_pp_rank():
            return False
        drafter = getattr(self, "_drafter", None)
        return drafter is not None and drafter.kv_sync_active(input_data)

    @torch.inference_mode()
    def _mtp_sync_kv(
        self,
        input_data,
        target_hidden,
        *,
        tail_seqs=(),
        tail_next_tokens=None,
        num_verify_rows: int = 0,
    ) -> None:
        """Keep the drafter's KV in step with a target forward.

        ``num_verify_rows`` leading rows are uniform verify rows; ``tail_seqs``
        are the ordinary (prefill / decode) rows that follow, whose next
        tokens are ``tail_next_tokens`` (a host list or a device tensor).
        """
        if not self._mtp_kv_sync_active(input_data):
            return
        plan = input_data.forward_metadata_plan
        if plan is None:
            return
        ntok = int(plan.num_tokens)
        if ntok <= 0:
            return
        self._drafter.sync_kv(
            input_data, target_hidden, ntok, num_verify_rows=num_verify_rows,
            tail_seqs=tail_seqs, tail_next_tokens=tail_next_tokens,
        )

    def _mtp_shifted_visual_inputs(self, input_data):
        """The batch's shifted media rows: ``(batch positions, rows)``, or
        ``None`` without any."""
        visual = getattr(self, "_mtp_prefill_visual", None)
        if visual is None or visual.rows is None:
            return None
        if visual.tokens != input_data.tokens_cpu.shape[0]:
            raise RuntimeError("MTP visual inputs do not match the batch")
        return visual.indices, visual.rows

    def _mtp_sample_tail(self, logits, seqs, nd: int) -> torch.Tensor:
        """One token for each of ``seqs``, the prompt rows after the ``nd``
        verify rows of the staged step. Leaves ``input_data.seqs`` narrowed
        to them."""
        data = self.input_data
        data.seqs = seqs
        data.sample_first_row = nd
        plan = self._mtp_staged(nd)[0]
        n, end = plan.num_rows, nd + len(seqs)
        if ((plan.sampling[2 * n + nd:2 * n + end] == 1).all()
                and (plan.penalty[nd:end] == 1.0).all()):
            data.prepare_sample_flags(first_row=nd)
            data.needs_repetition_penalty = False
        else:
            data.prepare_sample(first_row=nd)
        tokens = self.sampler.forward_gpu(logits, data)
        if get_tp_size() > 1:
            self._mtp_bcast_tp(tokens)
        self.sampler.stage_structured_feedback(tokens, stream=self.copy_stream)
        return tokens

    def _mtp_verify_target(self, seqs, nd: int, ctx_lens, drafts) -> MtpVerifyResult:
        """One target forward over ``[x1, drafts]`` of the first ``nd`` of
        ``seqs`` and the prompt rows after them."""
        dp, bucket = self._mtp_dp, None
        if dp is not None:
            if dp.target is not None and dp.target.kind == "verify":
                bucket = dp.target.bucket
                self._enter_dp_target(dp)
        elif self._mtp_verify_graph and len(seqs) == nd:
            bucket = self.verify_graphs.bucket_for(nd)
        if bucket is not None:
            with torch.profiler.record_function("gllm::mtp_target_verify_graph"):
                # The graph holds the drafter's KV write too.
                hidden = self._verify_forward_graph(seqs, ctx_lens, drafts, bucket)
                return MtpVerifyResult(self.model.logits_from_hidden(hidden), hidden)

        # The rows run as the engine core packed them; the verify rows'
        # tokens and contexts are filled in on the device.
        plan, device_step = self._mtp_staged(nd)
        self.input_data.stage_plan(
            seqs, plan, device_step, num_decodes=0, num_mtp_verify_rows=nd)
        self.prepare_input()
        self._mtp_gpu_prep_batch(seqs[:nd]).patch_verify_rows(
            self.input_data, 1 + drafts.shape[1], drafts)
        all_hidden = self._verify_forward_mixed(int(plan.ids.shape[0]), dp)

        num_verify_tokens = nd * (1 + drafts.shape[1])
        verify_hidden = all_hidden[:num_verify_tokens]
        prompts = {}
        if len(seqs) > nd:
            num_prompts = len(seqs) - nd
            last_rows = self._mtp_staging.mixed_last_rows[:num_prompts]
            last_rows.copy_(self.input_data.query_start_loc[nd + 1 : len(seqs) + 1])
            last_rows.sub_(1)
            prompt_hidden = all_hidden.index_select(0, last_rows)
            # Project only verify rows and each prompt's final row. Projecting
            # every prompt token can otherwise allocate several GiB of logits.
            logits = self.model.logits_from_hidden(torch.cat((verify_hidden, prompt_hidden)))
            verify_logits = logits[:num_verify_tokens]
            tokens = self._mtp_sample_tail(logits[num_verify_tokens:], seqs[nd:], nd)
            prompts = self._mtp_prompt_records(plan, nd, tokens, prompt_hidden)
            # Sampling narrowed ``input_data.seqs`` to the prompt rows; the
            # drafter's KV write takes all of them.
            self.input_data.seqs = seqs
        else:
            verify_logits = self.model.logits_from_hidden(verify_hidden)
        with torch.profiler.record_function("gllm::mtp_head_kv_sync"):
            self._mtp_sync_kv(
                self.input_data, all_hidden, tail_seqs=seqs[nd:],
                tail_next_tokens=prompts.get("extra_tokens"), num_verify_rows=nd,
            )
        return MtpVerifyResult(verify_logits, verify_hidden, prompts)

    def _mtp_prompt_records(self, plan, nd: int, tokens, hidden) -> dict:
        """The completion's part of the prompt rows after the ``nd`` verify
        rows: their sampled ``tokens``, and the draft state of those whose
        prompt is complete, which speculate from the next step on."""
        seq_ids = plan.view("seq")[nd:]
        records = dict(extra_tokens=tokens, extra_seq_ids=tuple(seq_ids.tolist()))
        completed = np.flatnonzero(plan.view("samples")[nd:])
        if completed.size:
            ends = (plan.view("ctx") + plan.view("qlen"))[nd:]
            index, contexts = self._mtp_staging.stage_completed_prefills(
                completed.tolist(), ends[completed].tolist())
            records.update(
                new_state_seq_ids=tuple(seq_ids[completed].tolist()),
                new_state_reqs=tuple(plan.view("req")[nd:][completed].tolist()),
                new_state_context_lens=contexts,
                new_state_tokens=tokens.index_select(0, index),
                new_state_hidden=hidden.index_select(0, index),
            )
        return records

    def _verify_forward_mixed(self, num_tokens: int, dp=None) -> torch.Tensor:
        """The target's hidden states of the staged verify rows and any other
        rows after them, on a piecewise graph if one takes the batch (under
        DP attention if ``dp`` says so)."""
        if dp is not None:
            self._run_dp_target(num_tokens, dp)
            return self.output_hidden_states[:num_tokens]
        hidden = self._piecewise_forward(num_tokens)
        if hidden is None:
            with torch.profiler.record_function("gllm::mtp_target_mixed_eager"):
                self.forward()
            hidden = self.output_hidden_states[:num_tokens]
        return hidden

    def _stage_padding_verify(self, bucket: int) -> None:
        """Fill the device inputs of a verify graph without a real row."""
        prep, data, k = self._mtp_gpu_prep, self.input_data, self.speculative_num_draft_tokens
        prep.push_padding(bucket, self.memory_manager.dummy_page)
        prep.prepare_verify(data, [], 1 + k, data.tokens.new_zeros((0, k)))

    @torch.inference_mode()
    def step_once_mtp(self, seqs, nd: int) -> MtpAsyncCompletion:
        """Run the staged speculative step: draft ``k`` tokens for each of the
        first ``nd`` of ``seqs``, verify them in one target forward together
        with the prompt rows after them, and accept.

        A row emits the accepted draft prefix and the target's bonus token,
        ``1..k+1`` tokens. The token before the drafts, ``x1``, is the
        request's one uncached token, as in ordinary decode; it was emitted by
        the step that sampled it. The accepted drafts were verify inputs, so
        their KV and recurrent states are valid, and the entries of rejected
        ones are overwritten by the next step. The bonus is the next ``x1``:
        any later step, speculative or not, consumes it exactly once.

        Greedy rows emit exactly the tokens ordinary decoding would; sampled
        ones follow its distribution (:meth:`_mtp_target_accept`).

        Everything stays on the device. The caller collects the completion
        after launching the successor when that one can continue this step.
        """
        plan = self._mtp_staged(nd)[0]
        decode_seqs, k = seqs[:nd], self.speculative_num_draft_tokens
        # Bounds of the cached contexts: a step in flight may accept less. The
        # engine core reserved the pages of the whole window before planning.
        ctx_lens = self._mtp_staged_rows(nd)[:, RowField.CTX].tolist()
        state = self._mtp_begin_state(nd)
        x1, contexts = state.relay_tokens[:nd], state.context_lens[:nd]
        self._mtp_penalties = SpeculativeRepetitionPenalty.prepare(
            self.memory_manager.penalty_pool, decode_seqs, plan.view("seq")[:nd],
            plan.penalty_row[:nd], plan.penalty[:nd])
        self._mtp_prep_epoch += 1

        # One TP-synced generator serves an eager sampled draft and the
        # acceptance. Draft graphs use the default CUDA generator and broadcast
        # their tokens. A batch is greedy by ordinary sampling's predicate,
        # before temperature scaling, which can round distinct logits to a tie.
        sampled = self._mtp_any_sampled(nd)
        gen = self._mtp_rng_step(x1.device) if sampled else None
        dp = self._mtp_dp
        draft_graph = self._enter_dp_draft(dp, 0) if dp is not None and dp.drafts else None
        with torch.profiler.record_function("gllm::mtp_draft_chain"):
            proposal = self._drafter.draft_step(DraftRequest(
                seqs=decode_seqs, ctx_lens=ctx_lens, contexts=contexts, x1=x1,
                hidden=state.relay_hidden[:nd], k=k, sampled=sampled, gen=gen,
                graph=draft_graph,
            ))
        drafts = proposal.drafts

        grammar_inputs = None
        if self.sampler.any_structured(plan.view("req")[:nd]):
            grammar_inputs = self.sampler._structured.stage_speculative_inputs(
                contexts, x1, drafts, stream=getattr(self, "copy_stream", None))
        verify = self._mtp_verify_target(
            seqs=seqs, nd=nd, ctx_lens=ctx_lens, drafts=drafts)
        if self._mtp_penalties is not None:
            candidates = torch.cat((x1[:, None], drafts), dim=1)
            self._mtp_penalties.verify(verify.logits, candidates)
        grammars = []
        if grammar_inputs is not None:
            # Verify is already enqueued. Wait only for the earlier candidate
            # copy and predecessor acceptance, then build masks while it runs.
            with torch.profiler.record_function("gllm::mtp_grammar_ready"):
                host, ready = grammar_inputs
                if ready is not None:
                    ready.synchronize()
                rows = host.tolist()
                grammars = self.sampler._structured.mask_speculative(
                    verify.logits, decode_seqs, [row[0] for row in rows],
                    [row[1:] for row in rows],
                )

        with torch.profiler.record_function("gllm::mtp_accept_publish"):
            acceptance = self._mtp_accept(verify, drafts, proposal.q, gen)
            completion = state.publish(
                current_x1=x1, drafts=drafts, producer_stream=torch.cuda.current_stream(),
                **acceptance, **verify.prompts,
            )
        if self._mtp_penalties is not None:
            self._mtp_penalties.commit(
                candidates, acceptance.get("num_accepted_drafts", state.num_accepted[:nd]))
        # The completion event orders the later CPU finalize after
        # verify/accept and the D2H record.
        if grammars:
            self.sampler._structured.record_speculative(grammars, completion)
        return completion

    def _mtp_accept(self, verify: MtpVerifyResult, drafts, q, gen) -> dict:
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
        temps, top_ks, top_ps, has_greedy = self._mtp_target_sampling(nd)
        accepted, bonus = self._mtp_target_accept(
            verify.logits, temps.repeat_interleave(width), top_ks.repeat_interleave(width),
            top_ps.repeat_interleave(width), drafts, q,
            torch.rand((nd, k), generator=gen, device=drafts.device),
            generator=gen, has_greedy=has_greedy,
        )
        # Rank zero's acceptance must win BEFORE gathering hidden state,
        # committing penalties or publishing the next GPU relay. Use the
        # model TP communicator so collectives retain forward-stream order.
        if get_tp_size() > 1:
            decisions = torch.stack((accepted, bonus))
            self._mtp_bcast_tp(decisions)
            accepted, bonus = decisions.unbind(0)
        # The hidden state the bonus was drawn from seeds the next draft.
        rows = self._mtp_staging.row_idx[:nd] * width + accepted
        return dict(num_accepted_drafts=accepted, next_bonus=bonus,
                    next_hidden=verify.hidden.index_select(0, rows))

    def finalize_mtp_async(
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
        if self.sampler._structured is not None:
            self.sampler._structured.finish_speculative(seqs, completion)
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
                self._mtp_seeds.record(
                    [by_id[state.seq_ids[i]].slot for i in keep],
                    [int(contexts[i]) for i in keep], relay_hidden.index_select(0, index))
            # The GPU state resumes from the block of each request's last
            # consumed token; the engine core makes that block the first one
            # at this drain. Invalidate the state so a later async run starts
            # from the core's order (resume column 0).
            state.reset()
        return committed
