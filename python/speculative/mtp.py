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
from attr import dataclass
from logger import logger
from tqdm import tqdm

from gllm.distributed.parallel_state import (
    get_local_rank,
    get_rank,
    get_tp_group,
    get_tp_rank,
    get_tp_size,
    is_dp_attn,
    is_last_pp_rank,
)
from gllm.runtime.core_plan import shared_host_plan_staging
from gllm.runtime.forward_metadata import ForwardMetadataPlan
from gllm.runtime.input_data import InputData, RowLayout
from gllm.runtime.input_kernels import RowField
from gllm.runtime.sequence import GenerationSequence
from gllm.speculative.async_state import MtpAsyncBatchState, MtpAsyncCompletion
from gllm.speculative.sampling_kernels import (
    ProposalDist,
    accept_and_draw,
    cutoff_mass,
    draw_seeds,
)
from gllm.speculative.drafter import DraftRequest
from gllm.speculative.repetition_penalty import SpeculativeRepetitionPenalty
from gllm.utils import async_tensor_h2d


@dataclass
class MtpVerifyResult:
    """Outputs carried from target verification into draft acceptance."""

    logits: torch.Tensor
    hidden: torch.Tensor
    drafts: object
    prefill_tokens_gpu: Optional[torch.Tensor] = None
    new_state_seq_ids: tuple = ()
    new_state_reqs: tuple = ()
    new_state_context_lens: Optional[torch.Tensor] = None
    new_state_tokens: Optional[torch.Tensor] = None
    new_state_hidden: Optional[torch.Tensor] = None


class MtpMixin:
    """MTP speculative-decoding methods mixed into ``ModelRunner``."""

    # ``(plan, DeviceStep)`` of a speculative step the engine core staged,
    # set by the worker for the duration of its launch.
    _mtp_staged_step = None

    def mtp_speculate_batch(self, num_decodes: int) -> bool:
        """Should this step speculate, given the decode batch size?

        A pure function of ``num_decodes``, which every rank sees identically, so
        TP/PP ranks always agree without a collective (MTP's sync design requires
        TP-identical tokens). Declining is always safe: the uncached token stays
        in ``token_ids`` and the plain step records a fresh relay.
        """
        if not self.mtp_enabled:
            return False
        # The decision is taken ONCE per iteration (``mtp_begin_iter``) and
        # cached: the four gate sites must agree within a step. If they could
        # disagree, a step whose prep was skipped as "fused MTP" could then take
        # the plain path -- running the plain forward on minimal input prep.
        cached = self._mtp_spec_decision
        if cached is not None and cached[0] == num_decodes:
            return cached[1]
        return self._mtp_decide(num_decodes)

    def _mtp_decide(self, num_decodes: int) -> bool:
        qlen = 1 + self.speculative_num_draft_tokens
        fits_token_budget = (
            qlen > 1 and num_decodes * qlen <= self.max_num_batched_tokens
        )
        fits_perf_gate = self._mtp_max_batch <= 0 or num_decodes <= self._mtp_max_batch
        # DP-attention replicas must agree on the whole multi-forward MTP
        # cadence and publish different row counts for each draft step and
        # verify. That protocol is not wired yet; entering MTP with
        # the ordinary decode counts can mismatch MoE collectives and deadlock.
        dec = not is_dp_attn() and fits_token_budget and fits_perf_gate
        self._mtp_spec_decision = (num_decodes, dec)
        return dec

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
        """Open an iteration: decide once whether it speculates, and cache it.

        ``num_decodes=None`` marks an iteration without an eligible decode
        partition. When supplied, the decode rows' ``seq_ids``, request
        slots ``reqs`` and cached tokens ``ctx`` (all the engine core's) also
        bound the fixed verify window by the context limit and need draft
        seeds. Both worker loops call this before prep, so every later gate
        site reads the same decision.
        """
        if not num_decodes or not self.mtp_enabled:
            self._mtp_spec_decision = None
            return False
        if reqs is not None and not (
            self.mtp_context_compatible(ctx) and self.mtp_relay_ready(seq_ids, reqs, ctx)
        ):
            self._mtp_spec_decision = (num_decodes, False)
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

    def _mtp_step_inputs(self, seqs):
        """x1 tokens and draft seeds of a speculative step's rows: on the
        device when it continues the step in flight, else the committed
        tokens and recorded seeds."""
        state = self._mtp_async_state
        if state is not None and self._mtp_chained():
            # Predecessor acceptance, relay token, hidden state and real
            # context length stay on the GPU.
            return state.relay_tokens[: len(seqs)], state.relay_hidden[: len(seqs)]
        reqs = self._mtp_staged(len(seqs))[0].view("req")[: len(seqs)].tolist()
        rows = self._mtp_staged_rows(len(seqs))
        ready = self._mtp_seeds.ready(reqs, rows[:, RowField.CTX])
        if not ready.all():
            missing = [s.seq_id for s, ok in zip(seqs, ready) if not ok]
            raise RuntimeError(f"MTP step scheduled without draft seeds for {missing}")
        # The engine core names each verify row's last committed token.
        return rows[:, RowField.X1].tolist(), self._mtp_seeds.gather(reqs)

    def _mtp_record_relay(self, input_data, hidden) -> None:
        """Remember each sampled row's final hidden state as its draft seed.

        Every target forward that samples a token for a request (prefill
        completion, plain decode, a mixed batch) leaves that token uncached at
        position ``ctx + qlen`` of its row. The hidden state of the row's last
        token is exactly the seed the next MTP step needs, so speculation can
        resume without another target forward. The rows come from the
        engine core's plan.
        """
        if not self.mtp_enabled or not is_last_pp_rank():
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

    def prepare_input_mtp(self, seqs: List[GenerationSequence]) -> None:
        """Minimal prep for a fused MTP step: batch bookkeeping only.

        Sets just what ``step_once_mtp_async``'s gate and ``_mtp_decode`` read
        (``seqs`` + the decode/prefill split). No per-token arrays, no H2D, no
        multimodal pass -- ``_mtp_decode``'s GPU-native prep fills the device
        buffers for the draft and verify forwards from scratch.
        """
        idata = self.input_data
        idata.seqs = seqs
        idata.embedding_size = 0
        idata.is_mtp_verify = False
        idata.num_mtp_verify_rows = 0
        idata.num_decodes = len(seqs)
        idata.num_decode_tokens = len(seqs)
        idata.num_prefills = 0
        idata.max_query_len = 1
        idata.install_forward_metadata_plan(ForwardMetadataPlan.deferred_mtp(len(seqs)))

    def mtp_async_can_chain(self, top_ks) -> bool:
        """Whether the decode rows, of resolved top-k ``top_ks`` (the engine
        core's: 1 for greedy rows), can consume the predecessor wholly on
        the GPU.

        Chaining is a graph/GPU-prep optimization, never a correctness
        requirement.  A bucket miss drains and resumes from the host relay so
        eager fallbacks never see placeholder x1 token ids.
        """
        state = self._mtp_async_state
        top_ks = np.asarray(top_ks)
        n = len(top_ks)
        sampled = self._mtp_can_sample and bool((top_ks != 1).any())
        return bool(
            n
            and state is not None
            and state.batch_size > 0
            and self._mtp_verify_graph
            and self._drafter.has_graph(n, sampled=sampled)
            and any(b >= n for b in self._verify_size_to_graph)
        )

    def mtp_publish_last_tokens(self) -> None:
        """After a speculative launch, scatter each live row's last committed
        token (its relay token) into ``last_token[req]`` on the forward
        stream. A chained successor overwrites them in stream order."""
        state = self._mtp_async_state
        self.future_map.scatter(list(state.reqs), state.relay_tokens, self.forward_stream)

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

    def _mtp_host_verify_plan(self, plan, ctx_lens, x1, drafts):
        """A copy of the staged ``plan`` whose verify rows hold their real
        context and ``[x1, drafts]`` ids, uploaded on the current stream (the
        page-table writes are already applied)."""
        nd = len(ctx_lens)
        width = plan.decode_width
        if any(1 + len(row) != width for row in drafts[:nd]):
            raise RuntimeError(f"verify rows of width {width}, drafts {[len(r) for r in drafts]}")
        staging = shared_host_plan_staging(self.memory_manager, self.output_hidden_states.device)
        copy = staging.load(plan.words.tobytes())
        ids = copy.ids[: nd * width].reshape(nd, width)
        ids[:, 0] = x1[:nd]
        ids[:, 1:] = drafts[:nd]
        copy.set_row_ctx(ctx_lens)
        return copy, staging.upload(copy, torch.cuda.current_stream())

    def _mtp_staged_sampling(self, nd: int):
        """The staged sampling inputs of the ``nd`` verify rows, on the host
        (``temps, top_ks`` arrays) and the device (``temps[nd, 1], top_ks,
        top_ps`` in the target's dtypes).

        The core packs what ordinary sampling reads: temperature (1 when at
        most 1e-5), top-p, and top-k (1 for temperature 0, the vocabulary
        size for -1)."""
        plan, device = self._mtp_staged(nd)
        n = plan.num_rows
        host = plan.sampling
        dtype = self.memory_manager.dtype
        dev = device.sampling
        return (
            host[:nd].view(np.float32), host[2 * n:2 * n + nd],
            dev[:nd].view(torch.float32).to(dtype).unsqueeze(1),
            dev[2 * n:2 * n + nd],
            dev[n:n + nd].view(torch.float32).to(dtype),
        )

    def _mtp_any_sampled(self, nd: int) -> bool:
        """Whether a verify row samples (its top-k is not 1)."""
        plan = self._mtp_staged(nd)[0]
        n = plan.num_rows
        return bool((plan.sampling[2 * n:2 * n + nd] != 1).any())

    def _mtp_target_sampling(self, nd: int):
        """Target p's inputs: ``(temps, top_ks, top_ps)`` on the device, and
        from the host whether a row is greedy and whether any row scales by
        temperature (as :func:`~gllm.runtime.input_data.sample_flags`,
        resolved once so chunking cannot change a row's transform)."""
        host_temps, host_ks, temps, top_ks, top_ps = self._mtp_staged_sampling(nd)
        return (temps, top_ks, top_ps, bool((host_ks == 1).any()),
                bool((np.abs(host_temps - 1.0) > 1e-5).any()))

    def _mtp_sample_params(self, nd: int):
        """The draft's ``(temps[nd,1], top_ks[nd], top_ps[nd])`` for the
        verify rows: views of the staged plan already on the device, as
        ordinary sampling reads them (temperature 1 when at most 1e-5, top-k
        1 for greedy rows and the vocabulary size for -1). A greedy row's
        draft therefore proposes its argmax, as an all-greedy batch's does.
        """
        plan, device = self._mtp_staged(nd)
        n = plan.num_rows
        dev = device.sampling
        return (
            dev[:nd].view(torch.float32).unsqueeze(1),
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

        def params(n, *, param_dtype=torch.float32):
            return (
                torch.ones((n, 1), dtype=param_dtype, device=dev),
                torch.full((n,), vocab, dtype=torch.int32, device=dev),
                torch.full((n,), 0.95, dtype=param_dtype, device=dev),
            )

        q = None
        if self._mtp_can_sample:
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
        if q is not None:
            self._mtp_target_accept(
                v_logits, *params(rows, param_dtype=self.memory_manager.dtype),
                torch.zeros((nd, k), dtype=torch.int64, device=dev), q,
                torch.zeros((nd, k), device=dev), has_greedy=False,
            )
        torch.cuda.synchronize()
        del q, v_logits

    # Planning allowance for the target accept, per element of a chunk's
    # ``[rows, vocab]`` logits: the scaled logits and their probabilities,
    # which the kernels read in place. This is not a measured allocator
    # bound: arena profiling must exercise the same transforms. One complete request is the minimum block even if it exceeds
    # this budget.
    _TARGET_P_CHUNK_BYTES = 512 << 20
    _TARGET_P_BYTES_PER_ELEMENT = 4

    @staticmethod
    def _mtp_target_stats(
        logits, temps, top_ks, top_ps, *, need_temperature=True, has_greedy=True,
    ):
        """Target p of each row as ``(probs, cutoff, mass, greedy_ids)``.

        p follows ordinary sampling's joint top-k / top-p rule on the original
        probabilities, which stay in the softmax dtype until consumed. A
        greedy row's p is one-hot at its ``greedy_ids`` entry (-1 elsewhere).
        """
        # Match ordinary sampling's in-place temperature rounding (in the
        # logits dtype) without modifying verify logits shared by later
        # consumers. A greedy row takes its argmax after that rounding, as in
        # ordinary mixed batches: a BF16 scaling tie can change the token.
        scaled = (torch.div(logits, temps, out=torch.empty_like(logits))
                  if need_temperature else logits)
        probs = scaled.softmax(-1)
        greedy_ids = torch.where(top_ks == 1, scaled.argmax(-1), -1) if has_greedy else None
        del scaled
        cutoff, mass = cutoff_mass(probs, top_ks, top_ps)
        return probs, cutoff, mass, greedy_ids

    def _mtp_target_accept(
        self, logits, temps, top_ks, top_ps, drafts, q, u, *,
        generator=None, need_temperature=True, has_greedy=True,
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
                need_temperature=need_temperature, has_greedy=has_greedy,
            )
            accept_and_draw(
                probs, cutoff, mass, greedy_ids, drafts[a:b],
                q.rows(a, b) if k else None, u[a:b], seeds[a:b], accepted[a:b], tokens[a:b],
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
            GenerationSequence(1_000_000 + i, [1] * (ctx + qlen), [], output_len=1)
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
    def _capture_verify_graphs(self, memory_pool, stream):
        """Capture the full MTP-verify forward per decode bucket (init-time).

        The verify forward (target model over the uniform 1+k query per decode
        seq) is 99% of MTP step time and pure eager per-layer launch overhead.
        Capture ``self.forward()`` at each bucket into a graph keyed by bucket
        size; ``_mtp_decode`` pads the real verify batch up to a bucket and
        replays. Uses the fp8 decode-sparse verify kernel + batched selector,
        both graph-safe (the selector reads only static-buffer views; the kernel
        + ``get_mla_metadata`` already run inside the captured decode graph).
        """
        qlen = 1 + self.speculative_num_draft_tokens
        verify_capture_sizes = self._verify_capture_sizes()
        sparse_backend = getattr(self.model, "sparse_attention_backend", None)
        self._verify_prefix_budget = getattr(sparse_backend, "verify_direct_prefix_budget", 0)
        graph_sets = [(self._verify_size_to_graph, False)]
        if self._verify_prefix_budget:
            graph_sets.append((self._verify_prefix_size_to_graph, True))
        iterator = verify_capture_sizes
        if get_local_rank() == 0:
            logger.info(
                f"Capturing MTP verify CUDA graphs (qlen={qlen}) for bucket sizes: "
                f"{list(reversed(verify_capture_sizes))}"
            )
            if self._verify_prefix_budget:
                logger.info(
                    "Capturing direct-prefix QSA verify graphs for up to %d tokens",
                    self._verify_prefix_budget,
                )
            iterator = tqdm(
                verify_capture_sizes,
                desc="Capturing MTP Verify Graphs",
                ncols=100,
            )
        try:
            for bucket in iterator:
                self.input_data.stage_and_set_input(
                    *self._create_dummy_verify_seqs(bucket, qlen), num_mtp_verify_rows=bucket)
                for graphs, direct_prefix in graph_sets:
                    self.input_data.qsa_verify_direct_prefix = direct_prefix
                    # Warm up the target and the drafter's KV write outside capture.
                    self.forward()
                    self._capture_verify_head_kv(bucket, qlen)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cuda_graph=graph, pool=memory_pool, stream=stream):
                        self.forward()
                        self._capture_verify_head_kv(bucket, qlen)
                    graphs[bucket] = graph
        finally:
            self.input_data.qsa_verify_direct_prefix = False

    def _capture_verify_head_kv(self, bucket: int, qlen: int) -> None:
        """Fold the drafter's KV write for this verify batch into its graph."""
        if qlen < 2:
            return
        self._drafter.capture_verify_kv(
            self.input_data, self.output_hidden_states, bucket, qlen
        )

    def _select_verify_graph(self, nd, qlen, ctx_lens):
        if qlen != 1 + self.speculative_num_draft_tokens:
            return None
        for bucket in sorted(self._verify_size_to_graph):
            if bucket >= nd:
                graph = self._verify_size_to_graph[bucket]
                # Host context lengths bound the live device lengths from above
                # during overlap. Include all candidates in the verify window.
                if (
                    self._verify_prefix_budget
                    and max(ctx_lens) + qlen <= self._verify_prefix_budget
                ):
                    graph = self._verify_prefix_size_to_graph.get(bucket, graph)
                return bucket, graph
        return None

    @torch.inference_mode()
    def _verify_forward_graph(self, decode_seqs, ctx_lens, x1, drafts, nd, kk):
        """Run the verify forward via a captured graph if the batch fits a bucket.

        Sets up ``decode_seqs`` as the uniform ``1+kk`` verify batch, selects the
        smallest captured bucket >= nd, fills the static ``input_data`` buffers,
        replays, and returns ``(v_logits, query_start_loc, v_hidden)`` for the
        REAL rows -- matching the eager path's contract. Returns ``None`` when no
        bucket fits (caller falls back to eager).
        """
        qlen = 1 + kk
        selected = self._select_verify_graph(nd, qlen, ctx_lens)
        if selected is None:
            return None
        bucket, graph = selected

        # Write the verify batch's per-token arrays straight into the static
        # graph buffers from the staged per-seq facts + the GPU draft tensor --
        # no Python array rebuild, no dummy pad seqs, no H2D of the token ids.
        # ``drafts_gpu`` is threaded from the draft chain; the eager draft path
        # leaves it unset, so fall back to a one-shot H2D.
        gp = self._mtp_gpu_prep_batch(decode_seqs, x1, bucket)
        dg = getattr(self, "_drafts_gpu", None)
        if dg is None or tuple(dg.shape) != (nd, kk):
            dg = (
                torch.tensor(
                    drafts, device=self.input_data.tokens.device, dtype=torch.int64
                )
                if kk
                else self.input_data.tokens.new_zeros((nd, 0))
            )
        plan = ForwardMetadataPlan.uniform_gpu(
            num_rows=bucket,
            qlen=qlen,
            is_mtp_verify=True,
        )
        plan.materialize(
            self.input_data,
            gp.verify_materializer(
                seqs=decode_seqs,
                drafts_gpu=dg,
            ),
        )
        graph.replay()
        num_real = nd * qlen
        v_hidden = self.output_hidden_states[:num_real]
        # Return the raw verify LOGITS, not the argmax: the greedy accept wants
        # ``argmax`` while the rejection accept wants the transformed prob dist,
        # and computing them from one lm-head pass avoids a second full
        # ``[nd*qlen, vocab]`` GEMM + write (the rejection path used to call
        # ``logits_from_hidden`` again on the same hidden). Everything downstream
        # stays on the GPU; only a tiny ``[nd]``-shaped result is ever D2H'd.
        v_logits = self.model.logits_from_hidden(v_hidden)
        # query_start_loc over the REAL seqs only (uniform qlen).
        qsl = [i * qlen for i in range(nd + 1)]
        return v_logits, qsl, v_hidden

    def _mtp_staged_rows(self, nd: int):
        """The engine core's row meta (``[nd, ROW_W]``, host) of this step's
        verify rows."""
        return self._mtp_staged(nd)[0].meta[:nd]

    def _mtp_gpu_prep_batch(self, decode_seqs, x1, bucket):
        """Stage this MTP step's per-seq facts, returning the prep helper.

        Staging is memoized per (step, bucket), so calling this from both the
        draft and the verify phase costs one pass.
        """
        gp = self._mtp_gpu_prep
        async_state = None
        if torch.is_tensor(x1):
            candidate = self._mtp_async_state
            if candidate is not None and self._mtp_chained():
                async_state = candidate
        nd = len(decode_seqs)
        plan, device = self._mtp_staged(nd)
        gp.push_meta(
            decode_seqs,
            bucket,
            epoch=self._mtp_prep_epoch,
            row_meta=plan.meta[:nd],
            device_meta=device.meta[:nd],
            row_state=device.state,
            dummy_page=self.memory_manager.dummy_page,
            ctx_lens_gpu=(async_state.context_lens if async_state else None),
            x1_gpu=(
                async_state.relay_tokens
                if async_state
                else (x1 if torch.is_tensor(x1) else None)
            ),
            num_accepted_gpu=(async_state.resume_num_accepted if async_state else None),
        )
        return gp

    def _mtp_kv_sync_active(self, input_data) -> bool:
        """Whether the drafter's KV write may run over ``input_data``."""
        if not self.mtp_enabled or not is_last_pp_rank():
            return False
        if is_dp_attn():
            # DP-attention never enters the speculative path, so nothing ever
            # reads the draft KV -- and the idle-group dummy rows here are not
            # real requests.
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

    def _drafts_host(self, drafts, nd: int, kk: int):
        """Host-side ``[nd][kk]`` draft token ids, materializing on demand.

        The graph draft chain returns ``None`` and leaves its output on the GPU
        (``self._drafts_gpu``) so the hot path never syncs mid-step. Only the
        CPU-side fallbacks (eager verify) need the host copy; they pay the D2H
        here.
        """
        if drafts is not None:
            return drafts
        dg = getattr(self, "_drafts_gpu", None)
        if dg is None or nd == 0 or kk == 0:
            return [[] for _ in range(nd)]
        return dg[:nd, :kk].tolist()

    @torch.inference_mode()
    def _mtp_verify_target(
        self,
        decode_seqs,
        ctx_lens,
        x1_tokens,
        x1,
        drafts,
        nd: int,
        kk: int,
        extra_prefill_seqs,
    ) -> MtpVerifyResult:
        """Verify a draft batch, optionally fused with a ragged prefill suffix."""
        if (
            not extra_prefill_seqs
            and self._mtp_verify_graph
            and self._verify_size_to_graph
            and nd <= max(self._verify_size_to_graph.keys())
        ):
            with torch.profiler.record_function("gllm::mtp_target_verify_graph"):
                graph_result = self._verify_forward_graph(
                    decode_seqs, ctx_lens, x1_tokens, drafts, nd, kk
                )
            if graph_result is not None:
                logits, _, hidden = graph_result
                # Verify capture includes ``_capture_verify_head_kv``.
                return MtpVerifyResult(logits, hidden, drafts)

        # A chained mixed batch keeps graph-produced drafts on the GPU: it
        # runs from the core's staged rows, whose verify rows the
        # materializer patches from device state. Otherwise the verify rows
        # are staged on the host from the host drafts. The sequences describe
        # neither and are left alone.
        mixed_gpu_prep = None
        drafts_gpu_for_mixed = getattr(self, "_drafts_gpu", None)
        if (
            extra_prefill_seqs
            and drafts is None
            and drafts_gpu_for_mixed is not None
            and self._mtp_gpu_prep is not None
            and self._mtp_gpu_prep._staged[0] == self._mtp_prep_epoch
        ):
            mixed_gpu_prep = self._mtp_gpu_prep
            drafts = [[0] * kk for _ in range(nd)]
        else:
            drafts = self._drafts_host(drafts, nd, kk)

        verify_and_prefill = list(decode_seqs) + extra_prefill_seqs
        if extra_prefill_seqs:
            # The engine core packed this step's rows. The graph path patches
            # the verify rows on the device below; the eager path writes
            # them into a host copy of the plan.
            plan, device_step = self._mtp_staged(nd)
            if plan.num_rows != len(verify_and_prefill):
                raise RuntimeError(
                    f"staged step of {plan.num_rows} rows, mixed batch of "
                    f"{len(verify_and_prefill)}"
                )
            if mixed_gpu_prep is None:
                plan, device_step = self._mtp_host_verify_plan(plan, ctx_lens, x1, drafts)
            prebuilt = InputData(
                use_buffer=False,
                memory_manager=self.memory_manager,
                max_seq_length=self.model_max_length,
            )
            prebuilt.cal_input_staged(
                verify_and_prefill, plan, device_step,
                num_decodes=0, num_mtp_verify_rows=nd,
            )
            self.prepare_input(input_data=prebuilt)
        else:
            self.prepare_input(
                verify_and_prefill, num_mtp_verify_rows=nd,
                rows=(ctx_lens, [[x1[i]] + drafts[i] for i in range(nd)]),
                layout=RowLayout.of_plan(self._mtp_staged(nd)[0]),
            )
        if mixed_gpu_prep is not None:
            plan = self.input_data.forward_metadata_plan
            if plan is None:
                raise RuntimeError("mixed MTP forward has no metadata plan")
            plan = plan.with_gpu_patch(num_rows=nd, qlen=1 + kk)
            plan.materialize(
                self.input_data,
                mixed_gpu_prep.mixed_patch_materializer(
                    drafts_gpu=drafts_gpu_for_mixed
                ),
            )

        total_tokens = int(self.input_data.tokens_cpu.shape[0])
        all_hidden = None
        if (
            self._piecewise_runner is not None
            and self.input_data.embedding_size == total_tokens
            and self._piecewise_runner.can_run(total_tokens)
        ):
            self._prepare_attention_metadata(self.input_data)
            self._fixup_vl_decode_embeddings()
            mixed_embeddings = self.input_hidden_states[:total_tokens]
            with torch.profiler.record_function("gllm::mtp_target_mixed_piecewise"):
                all_hidden = self._piecewise_runner.run(
                    self.input_data, mixed_embeddings
                )
        if all_hidden is None:
            with torch.profiler.record_function("gllm::mtp_target_mixed_eager"):
                self.forward()
            all_hidden = self.output_hidden_states[:total_tokens]

        num_verify_tokens = nd * (1 + kk)
        verify_hidden = all_hidden[:num_verify_tokens]
        prefill_tokens_gpu = None
        new_state_seq_ids = new_state_reqs = ()
        new_state_context_lens = None
        new_state_tokens = None
        new_state_hidden = None

        if extra_prefill_seqs:
            num_extra = len(extra_prefill_seqs)
            last_rows = self._mtp_staging.mixed_last_rows[:num_extra]
            last_rows.copy_(
                self.input_data.query_start_loc[nd + 1 : nd + num_extra + 1]
            )
            last_rows.sub_(1)
            prefill_hidden = all_hidden.index_select(0, last_rows)

            # Project only verify rows and each prefill's final row. Projecting
            # every prompt token can otherwise allocate several GiB of logits.
            selected_hidden = torch.cat((verify_hidden, prefill_hidden), dim=0)
            selected_logits = self.model.logits_from_hidden(selected_hidden)
            verify_logits = selected_logits[:num_verify_tokens]
            prefill_logits = selected_logits[num_verify_tokens:]

            self.input_data.seqs = extra_prefill_seqs
            # The prefill rows follow the ``nd`` verify rows.
            self.input_data.sample_first_row = nd
            plan = self._mtp_staged(nd)[0]
            num_rows = nd + len(extra_prefill_seqs)
            n = plan.num_rows
            mixed_greedy = bool(
                (plan.sampling[2 * n + nd:2 * n + num_rows] == 1).all()
                and (plan.penalty[nd:num_rows] == 1.0).all()
            )
            if mixed_greedy:
                self.input_data.prepare_sample_flags(first_row=nd)
                self.input_data.needs_repetition_penalty = False
            else:
                self.input_data.prepare_sample(first_row=nd)
            prefill_tokens_gpu = self.sampler.forward_gpu(
                prefill_logits, self.input_data
            )
            if get_tp_size() > 1:
                self._mtp_bcast_tp(prefill_tokens_gpu)
            self.sampler.stage_structured_feedback(
                prefill_tokens_gpu, stream=self.copy_stream,
            )

            # The prefill rows whose prompt completes sample a token; the
            # plan's rows after the ``nd`` verify rows name them.
            row_ends = (plan.view("ctx") + plan.view("qlen"))[nd:num_rows]
            completed = np.flatnonzero(plan.view("samples")[nd:num_rows]).tolist()
            if completed:
                new_state_seq_ids = tuple(plan.view("seq")[nd:num_rows][completed].tolist())
                new_state_reqs = tuple(plan.view("req")[nd:num_rows][completed].tolist())
                completed_contexts = row_ends[completed].tolist()
                completed_gpu, new_state_context_lens = (
                    self._mtp_staging.stage_completed_prefills(
                        completed, completed_contexts
                    )
                )
                new_state_tokens = prefill_tokens_gpu.index_select(
                    0, completed_gpu
                )
                new_state_hidden = prefill_hidden.index_select(0, completed_gpu)
        else:
            verify_logits = self.model.logits_from_hidden(verify_hidden)

        # Sampling above temporarily narrows ``input_data.seqs`` to prefill
        # rows. Restore the real mixed layout for the head KV replay.
        self.input_data.seqs = verify_and_prefill
        with torch.profiler.record_function("gllm::mtp_head_kv_sync"):
            self._mtp_sync_kv(
                self.input_data,
                all_hidden,
                tail_seqs=extra_prefill_seqs,
                tail_next_tokens=prefill_tokens_gpu,
                num_verify_rows=nd,
            )

        return MtpVerifyResult(
            logits=verify_logits,
            hidden=verify_hidden,
            drafts=drafts,
            prefill_tokens_gpu=prefill_tokens_gpu,
            new_state_seq_ids=new_state_seq_ids,
            new_state_reqs=new_state_reqs,
            new_state_context_lens=new_state_context_lens,
            new_state_tokens=new_state_tokens,
            new_state_hidden=new_state_hidden,
        )

    @torch.inference_mode()
    def _mtp_decode(
        self,
        hidden: torch.Tensor,
        x1_tokens: list,
        extra_prefill_seqs=None,
    ):
        """MTP speculative decode, optionally sharing verify with prefill.

        ``x1`` is each request's single uncached token, ``token_ids[-1]``,
        exactly as in ordinary decode. Returns one emitted-token list per seq:
        the accepted draft prefix plus the target's bonus token (1..k+1
        tokens). The bonus is committed immediately and becomes the next
        step's uncached ``token_ids[-1]``; the relay keeps only the hidden
        state that predicted it, so any later step -- speculative or not --
        consumes it exactly once.

        Correctness model (greedy): with a greedy target and greedy draft, the
        accepted tokens are exactly the tokens the target would have produced
        one-at-a-time, so committing them is identical to non-speculative greedy
        decoding. KV for committed tokens is written by the verify forward into
        the seqs' real slots; rejected-tail slots are simply overwritten next
        step (seq length only advances by the accepted count).
        """
        extra_prefill_seqs = list(extra_prefill_seqs or ())
        nd = self.input_data.num_decodes
        k = self.speculative_num_draft_tokens
        mtp = self.model.mtp
        decode_seqs = self.input_data.seqs[:nd]
        dev = hidden.device
        # ``hidden`` is a view into the persistent output_hidden_states buffer;
        # clone so subsequent forwards (draft/verify) can't mutate it underfoot.
        seed_hidden = self._mtp_staging.seed_hidden[:nd]
        seed_hidden.copy_(hidden[:nd])
        hidden = seed_hidden

        x1_is_gpu = torch.is_tensor(x1_tokens)
        if x1_is_gpu:
            x1_gpu = x1_tokens[:nd].to(device=dev, dtype=torch.int64)
            # The graph fast path consumes x1 directly from ``x1_gpu``
            # through MtpGpuPrep, so no D2H is needed here.
            x1 = [0] * nd
        else:
            x1 = [int(x1_tokens[i]) for i in range(nd)]
            self._mtp_staging.x1_host_np[:nd] = x1
            x1_gpu = self._mtp_staging.x1_gpu[:nd]
            x1_gpu.copy_(self._mtp_staging.x1_host[:nd], non_blocking=True)
        # x1 is already TP-synchronized (each rank holds the same committed
        # or relayed token), so no broadcast here. Runtime dispatch: if ANY seq in the
        # batch samples take the lossless rejection path. Match ordinary
        # sampling's all-greedy predicate before temperature scaling: BF16
        # scaling can round distinct logits to a tie. No env flag.
        _rej_active = self._mtp_can_sample and self._mtp_any_sampled(nd)
        # Cached context per seq: everything before the uncached x1. Under
        # overlap these lengths include optimistic placeholders and therefore
        # bound the device-side context from above. The staged step carries
        # them, with each row's device page-table row and page count; the
        # core reserved the pages of the whole window (the draft chain writes
        # ctx .. ctx+k-1, the verify ctx .. ctx+k) before planning it.
        ctx_lens = self._mtp_staged_rows(nd)[:, RowField.CTX].tolist()
        staged_plan = self._mtp_staged(nd)[0]
        self._mtp_penalties = SpeculativeRepetitionPenalty.prepare(
            self.memory_manager, decode_seqs, staged_plan.view("seq")[:nd],
            staged_plan.penalty_row[:nd], staged_plan.penalty[:nd])
        self._mtp_prep_epoch += 1

        # A target bonus is not a verify input, so it has no KV/GDN state yet:
        # it is emitted as the seq's new uncached last token. Its draft seed is
        # the target hidden at the accepted verify row, and the recurrent state
        # before the bonus is the verify checkpoint of its last consumed token,
        # which the engine core makes the request's first state block. Whatever
        # step runs next (verify or plain decode) consumes the bonus once.

        # --- 1. Draft k tokens per seq. ---
        # The drafter proposes on the device when its graphs cover the batch;
        # eager fallbacks return host token lists. ``_rej_active`` (computed
        # above for the x1 broadcast) also selects the sampling draft, which
        # keeps the per-step draft dist ``q``.
        _use_rej = _rej_active
        # One TP-synced generator per MTP step, used by BOTH an eager sampled
        # draft (if taken) AND the accept-step residual/bonus draws below.
        # (Graph drafts use the default CUDA generator internally and
        # broadcast their tokens, so they don't consume ``gen``.)
        gen = self._mtp_rng_step(dev) if _use_rej else None
        with torch.profiler.record_function("gllm::mtp_draft_chain"):
            proposal = self._drafter.draft_step(DraftRequest(
                seqs=decode_seqs, ctx_lens=ctx_lens, x1=x1, x1_tokens=x1_tokens,
                x1_gpu=x1_gpu, x1_is_gpu=x1_is_gpu, hidden=hidden, k=k, nd=nd,
                sampled=_use_rej, gen=gen,
            ))
        self._drafts_gpu = proposal.drafts_gpu
        drafts = proposal.drafts
        q_dists = proposal.q

        # --- 2. Verify: one base forward over [x1, d1..dk] per seq. ---
        kk = (k if drafts is None else len(drafts[0])) if nd else 0
        structured_inputs = None
        if self.sampler.any_structured(staged_plan.view("req")[:nd]):
            dg = self._drafts_gpu
            if dg is None:
                dg = torch.tensor(drafts, dtype=torch.int64, device=dev)
            contexts = (self._mtp_async_state.context_lens[:nd] if x1_is_gpu else
                        torch.tensor(ctx_lens, dtype=torch.int64, device=dev))
            structured_inputs = self.sampler._structured.stage_speculative_inputs(
                contexts, x1_gpu, dg, stream=getattr(self, "copy_stream", None)
            )
        verify = self._mtp_verify_target(
            decode_seqs=decode_seqs,
            ctx_lens=ctx_lens,
            x1_tokens=x1_tokens,
            x1=x1,
            drafts=drafts,
            nd=nd,
            kk=kk,
            extra_prefill_seqs=extra_prefill_seqs,
        )
        v_logits = verify.logits
        v_hidden = verify.hidden
        drafts = verify.drafts
        prefill_tokens_gpu = verify.prefill_tokens_gpu
        new_state_seq_ids = verify.new_state_seq_ids
        new_state_context_lens = verify.new_state_context_lens
        new_state_tokens = verify.new_state_tokens
        new_state_hidden = verify.new_state_hidden

        penalty_candidates = None
        if self._mtp_penalties is not None:
            dg = self._drafts_gpu
            if dg is None:
                dg = torch.tensor(drafts, dtype=torch.int64, device=dev)
            penalty_candidates = torch.cat((x1_gpu[:, None], dg), dim=1)
            self._mtp_penalties.verify(v_logits, penalty_candidates)

        structured_active = []
        if structured_inputs is not None:
            # Verify is already enqueued. Wait only for the earlier candidate
            # copy and predecessor acceptance, then build masks while it runs.
            with torch.profiler.record_function("gllm::mtp_grammar_ready"):
                host, ready = structured_inputs
                if ready is not None:
                    ready.synchronize()
                rows = host.tolist()
                structured_active = self.sampler._structured.mask_speculative(
                    v_logits, decode_seqs, [row[0] for row in rows],
                    [row[1:] for row in rows],
                )

        # Target p follows ordinary sampling; proposal q records the actual
        # draft distribution and may have a smaller or different support.
        # p uses original masses and full tie support.
        p_inputs = None
        if _use_rej:
            num_v = nd * (1 + kk)
            (temps, top_ks, top_ps, target_has_greedy,
             target_need_temperature) = self._mtp_target_sampling(nd)
            rep = 1 + kk
            p_inputs = (
                v_logits[:num_v], temps.repeat_interleave(rep, dim=0),
                top_ks.repeat_interleave(rep), top_ps.repeat_interleave(rep),
            )

        # --- 3. Greedy accept per seq. ---
        # Verify inputs per seq are [x1, d1..dk] at positions start..start+k.
        # v_pred[start+p] = target's greedy token AFTER consuming input p. So the
        # target's token following x1 is v_pred[start+0]; accept d_{p+1} iff it
        # equals v_pred[start+p]. Commit x1 always; append accepted drafts; the
        # bonus token is the target prediction at the first rejection (or after
        # the last accepted draft).
        # Emit the longest prefix of drafts the target agrees with, followed by
        # the target's bonus/corrected token. x1 was emitted by the step that
        # sampled it. Every accepted draft was a verify INPUT, so its KV and GDN
        # state are valid; the bonus is the new uncached ``token_ids[-1]``.
        # Size to ``nd`` (the real decode seqs captured at entry). The graph path
        # leaves ``self.input_data.seqs`` holding bucket-padded seqs, so it is no
        # longer a reliable count here -- use ``nd`` directly. This batch is pure
        # decode/verify (no real non-decode seqs), so there is no tail to fill.

        if _use_rej:
            # --- 3b. Rejection-sampling accept (distribution-lossless). ---
            # x1 is an already-emitted target sample. For each draft d_p ~ q,
            # accept with prob min(1, p/q);
            # on reject, resample the position from the residual (p-q)+ and stop;
            # if all accepted, sample a bonus from p at the last position.
            #
            # The bonus is emitted with the accepted drafts and becomes the next
            # step's uncached x1. ``bonus_hidden`` is the verify hidden at the
            # last-accepted position (start+na), exactly the state the bonus was
            # sampled from, so it correctly seeds the next draft.
            # Fully vectorized on the GPU: every decision is a batched tensor op
            # and the host learns the outcome from the async completion.
            qlen = 1 + kk
            seq_ar = self._mtp_staging.row_idx[:nd]
            if kk > 0:
                dg = getattr(self, "_drafts_gpu", None)
                if dg is not None and tuple(dg.shape) == (nd, kk):
                    d_gpu = dg.to(torch.int64)
                else:
                    d_gpu = torch.tensor(drafts, device=dev, dtype=torch.int64)
            else:
                d_gpu = torch.empty((nd, 0), device=dev, dtype=torch.int64)
            u = torch.rand((nd, kk), generator=gen, device=dev)
            na_gpu, bonus_gpu = self._mtp_target_accept(
                *p_inputs, d_gpu, q_dists, u, generator=gen,
                need_temperature=target_need_temperature, has_greedy=target_has_greedy,
            )
            # Rank zero's acceptance must win BEFORE gathering hidden state,
            # committing penalties or publishing the next GPU relay. Use the
            # model TP communicator so collectives retain forward-stream order.
            if get_tp_size() > 1:
                decisions = torch.stack((na_gpu, bonus_gpu))
                self._mtp_bcast_tp(decisions)
                na_gpu, bonus_gpu = decisions.unbind(0)
            drafts_gpu = d_gpu if kk > 0 else None
            next_bonus = bonus_gpu
            bonus_hidden_all = v_hidden.index_select(0, seq_ar * qlen + na_gpu)
        else:
            # --- 3. Greedy accept per seq (vectorized on GPU). ---
            # Verify inputs per seq are [x1, d1..dk] at positions start..start+k.
            # v_pred[start+p] = target's greedy token AFTER consuming input p, so
            # accept d_{p+1} iff it equals v_pred[start+p]; the accepted count is
            # the length of the leading all-match prefix, which the publish
            # kernel computes on the device.
            qlen = 1 + kk
            # Greedy target: one argmax over the verify logits (the rejection
            # branch instead transforms the same logits into ``p``).
            vp = v_logits[: nd * qlen].argmax(dim=-1).view(nd, qlen)
            if kk > 0:
                # Prefer the GPU draft tensor threaded from the draft chain (the
                # graph chain never materializes the drafts on the host at all).
                # Fall back to a one-shot H2D only when a host-side chain ran.
                dg = getattr(self, "_drafts_gpu", None)
                if dg is not None and tuple(dg.shape) == (nd, kk):
                    drafts_gpu = dg.to(vp.dtype)
                else:
                    drafts_gpu = torch.tensor(drafts, device=dev, dtype=vp.dtype)
            else:
                drafts_gpu = None
            # The async publish below derives the acceptance itself (one fused
            # kernel for the count, bonus, relay hidden and completion record).

        greedy_accept = not _use_rej
        state = self._mtp_async_state
        seq_ids = tuple(staged_plan.view("seq")[:nd].tolist())
        if state is None:
            state = MtpAsyncBatchState(
                max_batch_size=self.max_running_seqs,
                k=kk,
                hidden_size=v_hidden.shape[-1],
                hidden_dtype=v_hidden.dtype,
                device=dev,
            )
            self._mtp_async_state = state
        if not (self._mtp_chained() and state.seq_ids == seq_ids):
            if any(state._busy):
                raise RuntimeError(
                    "MTP async cohort changed before pending completion was collected"
                )
            self._mtp_staging.install_ctx_host_np[:nd] = [
                ctx for ctx in ctx_lens
            ]
            state.install(
                seq_ids,
                staged_plan.view("req")[:nd].tolist(),
                self._mtp_staging.install_ctx_host[:nd],
                x1_gpu,
                hidden,
            )
        with torch.profiler.record_function("gllm::mtp_accept_publish"):
            completion = state.publish(
                current_x1=x1_gpu,
                drafts=(
                    drafts_gpu
                    if drafts_gpu is not None
                    else torch.empty((nd, 0), dtype=torch.int64, device=dev)
                ),
                num_accepted_drafts=None if greedy_accept else na_gpu,
                next_bonus=None if greedy_accept else next_bonus,
                next_hidden=None if greedy_accept else bonus_hidden_all,
                verify_argmax=vp if greedy_accept else None,
                verify_hidden=v_hidden if greedy_accept else None,
                producer_stream=torch.cuda.current_stream(),
                extra_tokens=prefill_tokens_gpu,
                extra_seq_ids=tuple(
                    staged_plan.view("seq")[nd:nd + len(extra_prefill_seqs)].tolist()),
                new_state_seq_ids=new_state_seq_ids,
                new_state_reqs=verify.new_state_reqs,
                new_state_context_lens=new_state_context_lens,
                new_state_tokens=new_state_tokens,
                new_state_hidden=new_state_hidden,
            )
        if self._mtp_penalties is not None:
            if greedy_accept:
                na_gpu = state.num_accepted[:nd]
            self._mtp_penalties.commit(penalty_candidates, na_gpu)
        # The completion event orders the later CPU finalize after
        # verify/accept and the D2H record.
        if structured_active:
            self.sampler._structured.record_speculative(structured_active, completion)
        return completion

    @torch.inference_mode()
    def step_once_mtp_async(self) -> MtpAsyncCompletion:
        """Enqueue a greedy or sampled MTP step with deferred host output.

        Every row of the prepared batch is a decode row the engine core chose
        to speculate. Acceptance and relay state stay on device; the overlap
        worker collects this completion only after launching its successor
        when chaining fits.
        """
        nd = self.input_data.num_decodes
        if not (
            self.mtp_enabled
            and not is_dp_attn()
            and is_last_pp_rank()
            and self.input_data.num_prefills == 0
            and nd > 0
            and self.mtp_speculate_batch(nd)
        ):
            raise RuntimeError("the prepared batch is not a speculative MTP step")
        x1, hidden = self._mtp_step_inputs(self.input_data.seqs[:nd])
        return self._mtp_decode(hidden, x1)

    @torch.inference_mode()
    def step_once_mtp_mixed(self, decode_seqs, prefill_seqs) -> MtpAsyncCompletion:
        """Run one mixed verify+prefill step with exactly one input prepare.

        The overlap worker calls this directly from its prefetched sequence
        list.  Going through ordinary ``prepare_input`` first would build and
        release Qwen-VL-compatible prompt embeddings, only for ``_mtp_decode``
        to request the same prefill rows again.
        """
        decode_seqs = list(decode_seqs)
        prefill_seqs = list(prefill_seqs)
        if not decode_seqs or not prefill_seqs:
            raise ValueError("mixed MTP requires both decode and prefill rows")
        # A chained step consumes the predecessor's device state directly;
        # collecting its host completion first would break the pipeline.
        x1, hidden = self._mtp_step_inputs(decode_seqs)
        self.prepare_input_mtp(decode_seqs)
        return self._mtp_decode(hidden, x1, extra_prefill_seqs=prefill_seqs)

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
                    if by_id[seq_id]._core_req is not None]
            if keep:
                index = async_tensor_h2d(keep, torch.int64, relay_hidden.device, True)
                self._mtp_seeds.record(
                    [by_id[state.seq_ids[i]]._core_req for i in keep],
                    [int(contexts[i]) for i in keep], relay_hidden.index_select(0, index))
            # The GPU state resumes from the block of each request's last
            # consumed token; the engine core makes that block the first one
            # at this drain. Invalidate the state so a later async run starts
            # from the core's order (resume column 0).
            state.reset()
        return committed


def __getattr__(name: str):
    # ``EmbeddingInfo`` is defined in ``gllm.multimodal.mixin`` (it is shared
    # with the multimodal embedding cache there). Resolve it lazily so this
    # module does not import the mixin at module level, keeping the import
    # graph one-directional.
    if name == "EmbeddingInfo":
        from gllm.multimodal.mixin import EmbeddingInfo

        return EmbeddingInfo
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
