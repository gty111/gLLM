"""What a runner's steps do about speculation.

A :class:`~gllm.runtime.overlap_runner.OverlapModelRunner` calls its
``speculator`` at the points where speculation can matter; :class:`Speculator`
itself does nothing there. Two ways to speculate implement them:

* :class:`gllm.speculative.in_step.InStepSpeculator`: a step drafts, verifies
  and accepts;
* :class:`gllm.speculative.ahead.AheadSpeculator`: across pipeline stages, the
  last one drafts right after it samples, for the request's next step.

What both share is in :class:`DraftingSpeculator`. Either works with any
:class:`~gllm.speculative.drafter.Drafter`.
"""

import contextlib
from typing import List

import torch
from logger import logger

from gllm.distributed.parallel_state import is_dp_lockstep, is_first_pp_rank, is_last_pp_rank
from gllm.layers.sampling_kernels import ProposalDist
from gllm.runtime.graph_capture import GraphBuckets, capture_sizes_progress
from gllm.speculative.acceptance import broadcast_tp, target_accept
from gllm.speculative.drafter import SpecStep
from gllm.speculative.dspark_drafter import DSparkDrafter, TargetTaps
from gllm.speculative.gpu_prep import MtpGpuPrep
from gllm.speculative.mtp_head import MtpHeadDrafter
from gllm.speculative.staging import MtpStagingBuffers


def make_speculator(runner, speculation) -> "Speculator":
    """The speculator ``speculation`` (``EngineConfig.speculation``) asks for."""
    if speculation.backend == "none":
        return Speculator(runner)
    if speculation.ahead:
        from gllm.speculative.ahead import AheadSpeculator as kind
    else:
        from gllm.speculative.in_step import InStepSpeculator as kind
    return kind(runner, speculation)


class Speculator:
    """No speculation."""

    backend = "none"
    enabled = False
    # Tokens drafted per step.
    num_drafts = 0
    # Tokens of a verify row: the uncached last one and the drafts.
    verify_width = 1
    # Whether verify steps have CUDA graphs.
    verify_on_graph = False
    # Speculate only while the decode batch has at most this many rows; 0: always.
    max_batch = 0
    # Drafts ahead need pages for them, up to this sequence length.
    draft_page_limit = 0
    # Drafts for this stage's requests; ``None`` on a stage that does not.
    drafter = None
    # Hidden states of the target's layers on their way to a separate draft
    # model (``TargetTaps``).
    taps = None

    def __init__(self, runner):
        self.runner = runner
        self.verify_graphs = GraphBuckets()

    # ---- start-up --------------------------------------------------------

    def load_draft(self) -> None:
        """Load a separate draft model, right after the target."""

    def init_drafter(self) -> None:
        """Set up the drafter, once the model is loaded."""

    @property
    def num_kv_layers(self) -> int:
        """KV layers the draft adds to the target's."""
        return 0 if self.drafter is None else self.drafter.num_kv_layers

    def init_buffers(self) -> None:
        """Allocate the state of speculative steps, once the caches exist."""

    def init_output_buffers(self) -> None:
        """Allocate what steps in flight report into."""

    def verify_sizes(self) -> List[int]:
        """Decode buckets that get a verify graph."""
        return []

    def capture_graphs(self, pool) -> None:
        """Capture the draft, verify and accept graphs."""

    def profile_step(self):
        """Context that holds a step's largest tensors around the profiled
        forward."""
        return contextlib.nullcontext()

    # ---- requests --------------------------------------------------------

    def admit(self, req: int) -> None:
        """Request slot ``req`` has a new tenant."""

    def release(self, req: int) -> None:
        """The request of slot ``req`` ended."""

    # ---- steps -----------------------------------------------------------

    def can_speculate(self, seq_ids, reqs, ctx) -> bool:
        """Whether the next step may verify drafts for the decode rows of
        these requests, slots and cached tokens."""
        return False

    def can_chain(self, top_ks) -> bool:
        """Whether decode rows of these top-ks can continue the speculative
        step in flight on the device."""
        return False

    def begin_step(self, step: SpecStep) -> None:
        """``step`` is about to launch, whatever it runs."""

    def launch_verify(self, seqs, step: SpecStep):
        """Launch a step that verifies drafts; returns its ``StepOutput``."""
        raise RuntimeError("this runner does not speculate")

    def before_sampling(self, seqs) -> None:
        """A plain step's logits are ready."""

    def finish_plain(self, step: SpecStep, hidden, tokens, rows) -> None:
        """The last stage sampled ``tokens`` in a plain step, from the
        forward's ``hidden`` states: hand them on (``rows``: where)."""
        self.runner.publish_tokens(tokens, rows)

    def receive_step(self, num_rows: int, rows, buf_idx: int) -> torch.cuda.Event:
        """On an earlier stage: receive what the last one makes of the step
        that just left; returns the event to wait for."""
        return self.runner.complete_pp_token_feedback(rows, buf_idx)

    def host_tokens(self, buf_idx: int, num_rows: int):
        """A finished plain step's output as the engine core reads it: int64
        bytes, one token per row."""
        return self.runner.next_tokens_bufs[buf_idx][:num_rows].numpy().tobytes()

    # ---- DP replicas in lockstep -------------------------------------------

    def join_before(self, plan) -> None:
        """Join the draft chains that others run before the target forward."""

    def join_after(self, plan) -> None:
        """Join the draft chains that others run after sampling."""


class DraftingSpeculator(Speculator):
    """The drafter, the verify forward and its graphs, and the draft's KV."""

    enabled = True

    def __init__(self, runner, speculation):
        super().__init__(runner)
        self.backend, self.num_drafts = speculation.backend, speculation.drafts
        self.verify_width = 1 + self.num_drafts
        # Speculating multiplies a step's target work by ``1 + k``, which pays
        # only while the decode batch leaves the GPU under-utilized. Larger
        # batches than this take plain steps; 0 sets no limit.
        self.max_batch = int(runner.config.mtp_max_batch or 0)
        self._draft = None

    # ---- start-up --------------------------------------------------------

    def load_draft(self) -> None:
        if self.backend != "dspark":
            return
        from gllm.runtime.model_loader import load_dspark_draft

        r = self.runner
        self._draft = load_dspark_draft(
            r.config.dspark_model_path, r.model, r.model_max_length,
            speculative_num_draft_tokens=self.num_drafts, load_format=r.model_loader.load_format)

    def init_drafter(self) -> None:
        if self.backend == "dspark":
            self._init_dspark()
        elif is_last_pp_rank():
            self.drafter = MtpHeadDrafter()
        if self.drafter is not None:
            self.drafter.attach(self)
        logger.info(
            "Speculative backend=%s, requested_proposals=%s, proposals=%d, verify_width=%d",
            self.backend, self.runner.config.speculative_num_draft_tokens,
            self.num_drafts, self.verify_width)
        if self.max_batch > 0:
            logger.info(
                f"MTP batch gate: speculating only while the decode batch is "
                f"<= {self.max_batch} seqs; larger batches take a plain decode step.")

    def _init_dspark(self) -> None:
        """Tap the target's layers, and set up the draft on the last stage: its
        K/V are extra layers of the target segment, written from the taps of
        every target forward."""
        text = getattr(self.runner.model, "language_model", self.runner.model)
        rows, hidden = self.runner.max_num_batched_tokens, text.config.hidden_size
        fc = self._draft.fc if is_last_pp_rank() else self._draft

        def buffer(width):
            return torch.zeros((rows, width), dtype=self.runner.model_loader.dtype, device="cuda")

        self.taps = TargetTaps(
            fc, buffer(len(fc.layer_ids) * hidden),
            None if is_first_pp_rank() else buffer(hidden))
        if fc.layer_ids:
            text.model.set_hidden_tap_sink(fc.layer_ids, self.taps.sink)
        if is_last_pp_rank():
            self.drafter = DSparkDrafter(
                self._draft,
                kv_base_layer=getattr(self.runner.model, "num_kv_layers", self.runner.model.num_layers),
                taps=self.taps,
            )

    def init_buffers(self) -> None:
        r = self.runner
        device = r.output_hidden_states.device
        # The verify forward, ``1 + k`` tokens per decode row, takes nearly all of
        # a speculative step, most of it launch overhead when it runs eagerly.
        self.verify_on_graph = (
            not r.disable_cuda_graph and getattr(r.model, "supports_mtp_verify_cuda_graph", True))
        self.verify_prefix_graphs = GraphBuckets()
        self._verify_prefix_budget = 0
        # Derives the draft and verify inputs on the device.
        self.prep = MtpGpuPrep(
            max_bs=max(r.max_running_seqs, 1),
            page_tables=r.input_data.page_tables,
            state_width=2 if r.memory_manager.use_ssm_cache else 0,
            page_size=r.page_size,
            uses_mrope=r.input_data.uses_mrope,
            device=device,
        )
        # Pinned and device buffers that spare each step allocations and pageable
        # copies, which synchronize with the device.
        self.staging = MtpStagingBuffers(
            capacity=max(r.max_running_seqs, 1),
            max_tokens=r.max_num_batched_tokens,
            device=device,
        )
        # Bumped once per speculative step so the GPU prep can memoize its
        # per-step staging across the draft and verify phases.
        self._epoch = 0

    def capture_graphs(self, pool) -> None:
        # The drafter's graphs, then the full verify forward: the order a
        # speculative step replays them in.
        if self.drafter is not None:
            self.drafter.capture_graphs(pool)
        if self.verify_on_graph:
            self._capture_verify_graphs(pool)

    def verify_sizes(self) -> List[int]:
        """Decode buckets that get a verify graph.

        ``capture_sizes`` is expressed in decode requests, while the verify
        forward consumes ``bucket * (1+k)`` token rows. Keep verify graphs
        within the same hard token capacity used by the scheduler and the
        persistent activation buffers. Plain decode/draft graphs can still
        retain the larger request buckets because their query length is one.
        """
        qlen = 1 + self.num_drafts
        return [
            bucket
            for bucket in self.runner.graphs.sizes
            if bucket * qlen <= self.runner.max_num_batched_tokens
        ]

    @torch.inference_mode()
    def _capture_verify_graphs(self, pool):
        """Capture the full MTP-verify forward per decode bucket (init-time).

        The verify forward (target model over the uniform 1+k query per decode
        seq) is 99% of MTP step time and pure eager per-layer launch overhead.
        Capture the runner's ``forward()`` at each bucket into a graph keyed by bucket
        size; a step pads the real verify batch up to a bucket and
        replays. Uses the fp8 decode-sparse verify kernel + batched selector,
        both graph-safe (the selector reads only static-buffer views; the kernel
        + ``get_mla_metadata`` already run inside the captured decode graph).
        """
        qlen = 1 + self.num_drafts
        verify_capture_sizes = self.verify_sizes()
        sparse_backend = getattr(self.runner.model, "sparse_attention_backend", None)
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
                self.runner.forward()
                self._capture_verify_kv(bucket, qlen)

            self.runner.input_data.stage_padding(decodes=bucket, width=qlen)
            self.runner.input_data.copy_to_input_buffer()
            if is_dp_lockstep():
                self.runner.graphs.set_dp_batch(bucket * qlen)
            for graphs, direct_prefix in graph_sets:
                self.runner.input_data.qsa_verify_direct_prefix = direct_prefix
                # Warm up the target and the drafter's KV write outside capture.
                verify()
                graphs.capture(bucket, verify, pool)
        self.runner.input_data.qsa_verify_direct_prefix = False

    def _capture_verify_kv(self, bucket: int, qlen: int) -> None:
        """Fold the drafter's KV write for this verify batch into its graph."""
        if qlen < 2 or self.drafter is None:
            return  # an earlier pipeline stage holds no head
        self.drafter.capture_verify_kv(
            self.runner.input_data, self.runner.output_hidden_states, bucket, qlen
        )

    @contextlib.contextmanager
    def profile_step(self):
        """Hold a speculative step's largest tensors around the profiled forward.

        The cache arena is sized from what the profiled target forward leaves
        free, but at the largest MTP batch a step also needs the verify logits
        over ``nd * (1 + k)`` rows and, when sampling, the draft
        distributions ``q`` ``[nd, k, vocab]``, which stay alive through the
        verify forward and the accept (captured draft graphs own a static
        one). Running the same ops at that shape keeps their blocks in the
        caching allocator, so the arena is sized from what remains.
        """
        if not is_last_pp_rank():
            yield
            return
        k = self.num_drafts
        nd = min(self.runner.max_running_seqs, self.runner.max_num_batched_tokens // (1 + k))
        if self.max_batch > 0:
            nd = min(nd, self.max_batch)
        # Hybrid models run out of recurrent state slots long before the token
        # budget; the arena will be at most this large.
        by_state = self.runner.memory_manager.max_recurrent_requests(self.runner.memory_manager.usable_free())
        if by_state is not None:
            nd = min(nd, by_state)
        if k < 1 or nd < 1:
            yield
            return
        vocab = self.runner.memory_manager.vocab_size
        dev = torch.device("cuda", torch.cuda.current_device())
        dtype = self.runner.model_loader.dtype
        rows = nd * (1 + k)

        def params(n):
            return (
                torch.ones(n, device=dev),
                torch.full((n,), vocab, dtype=torch.int32, device=dev),
                torch.full((n,), 0.95, device=dev),
            )

        # Draft: the logits it samples from (DSpark's block forward yields
        # all k positions at once) and one position's transform into q.
        width = k if self.backend == "dspark" else 1
        graphed = self.drafter.has_graph(nd, sampled=True)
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
        target_accept(
            v_logits, *params(rows),
            torch.zeros((nd, k), dtype=torch.int64, device=dev), q,
            torch.zeros((nd, k), device=dev), has_greedy=False,
        )
        torch.cuda.synchronize()
        del q, v_logits

    # ---- steps -----------------------------------------------------------

    def _select_verify_graph(self, nd, qlen, ctx_lens, bucket=None):
        if qlen != 1 + self.num_drafts:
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

    def _stage_rows(self, step: SpecStep, decode_seqs, bucket=None):
        """Stage this MTP step's per-seq facts, returning the prep helper.

        Staging is memoized per (step, bucket), so calling this from both the
        draft and the verify phase costs one pass. ``bucket=None`` takes the
        rows without padding, or as the draft staged them.
        """
        gp = self.prep
        nd = len(decode_seqs)
        if bucket is None:
            bucket = gp.bucket if gp.staged_for(self._epoch) else nd
        plan, device = step.plan, step.device
        gp.push_meta(
            decode_seqs,
            bucket,
            epoch=self._epoch,
            row_meta=plan.meta[:nd],
            device_meta=device.meta[:nd],
            row_state=device.state,
            dummy_page=self.runner.memory_manager.dummy_page,
            dummy_state=self.runner.memory_manager.dummy_state,
            **self._live_rows(step),
        )
        return gp

    def _live_rows(self, step: SpecStep) -> dict:
        """Where the device knows the rows better than the plan does, as
        ``MtpGpuPrep.push_meta`` takes it."""
        return {}

    @torch.inference_mode()
    def sync_kv(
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
        plan = input_data.forward_metadata_plan
        if (self.drafter is None or plan is None or plan.num_tokens <= 0
                or not self.drafter.kv_sync_active(input_data)):
            return
        with torch.profiler.record_function("gllm::mtp_head_kv_sync"):
            self.drafter.sync_kv(
                input_data, target_hidden, int(plan.num_tokens), num_verify_rows=num_verify_rows,
                tail_seqs=tail_seqs, tail_next_tokens=tail_next_tokens,
            )

    def _sample_prompts(self, logits, nd: int) -> torch.Tensor:
        """One token for each prompt row after the ``nd`` verify rows of the
        staged step."""
        tokens = self.runner.sampler.forward_gpu(logits, self.runner.input_data.sample_rows(nd))
        broadcast_tp(tokens)
        self.runner.sampler.stage_structured_feedback(tokens, stream=self.runner.copy_stream)
        return tokens

    def _join_chains(self, plan) -> None:
        """Replay the others' draft chains, with no rows of this replica."""
        for chain in range(len(plan.drafts)):
            self.drafter.join_chain(self.runner.dp.enter_draft(plan, chain))

    def stage_padding(self, bucket: int) -> None:
        """Fill the device inputs of a verify graph without a real row."""
        prep, data, k = self.prep, self.runner.input_data, self.num_drafts
        prep.push_padding(
            bucket, self.runner.memory_manager.dummy_page, self.runner.memory_manager.dummy_state)
        prep.prepare_verify(data, [], 1 + k, data.tokens.new_zeros((0, k)))
