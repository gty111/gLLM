"""Which CUDA graphs the model runner captures, and in which order.

:class:`CudaGraphMixin` is mixed into ``ModelRunner``. The recording itself is
in :mod:`gllm.runtime.graph_capture`; this mixin owns the bucket sizes, the
dummy batches, and the startup capture of every graph family: decode, the
drafter's graphs and the MTP verify forward (``speculative/``), and the
piecewise graphs of prefill and mixed batches.
"""

from contextlib import nullcontext as _nullcontext
from typing import Optional

import torch
from logger import logger

from gllm._worker import Request
from gllm.distributed import get_custom_allreduce
from gllm.distributed.parallel_state import (
    DpPadding,
    get_dp_size,
    is_dp_attn,
    is_first_pp_rank,
    set_dp_forward_counts,
)
from gllm.layers.moe import FusedMoE
from gllm.layers.ops.fla.layernorm_gated import set_piecewise_cuda_graph_enabled
from gllm.layers.quantization.fp8 import fp8_backend_requires_bucket_warmup
from gllm.runtime.graph_capture import (
    PausedGC,
    capture_sizes_progress,
    release_capture_scratch,
)
from gllm.runtime.piecewise_cuda_graph import PiecewiseGraphRunner


class CudaGraphMixin:
    """CUDA graph capture/replay helpers mixed into ``ModelRunner``."""

    @staticmethod
    def _build_capture_sizes(max_bs: int):
        """Return power-of-two bucket sizes up to max_bs, in descending order.

        For example, max_bs=20 → [20, 16, 8, 4, 2, 1].
        We always include 1 as a floor bucket.
        """
        if max_bs <= 0:
            return []
        sizes = []
        s = 1
        while s <= max_bs:
            sizes.append(s)
            s *= 2
        # If max_bs is not itself a power of two, add it as the top bucket so
        # that batches of exactly max_bs can still use CUDA graph.
        if sizes[-1] != max_bs:
            sizes.append(max_bs)
        return list(reversed(sizes))

    def _init_graphs(self) -> None:
        """Which graphs this model and configuration get; ``capture_graph``
        records them."""
        # Models may opt out of monolithic decode graphs while individual
        # components are still being made graph-safe.  Keep this capability on
        # the model rather than architecture-switching in the runner: new model
        # adapters get the common graph path by default, and an adapter can
        # remove the opt-out once capture *and real-data replay* are verified.
        # ``--disable-cuda-graph`` remains the user-facing global override.
        self._full_cuda_graph_on = bool(
            self.speculative_backend.capabilities.cuda_graph
            and not self.disable_cuda_graph
            and getattr(self.model, "supports_full_cuda_graph", True)
        )
        if not self.disable_cuda_graph and not self._full_cuda_graph_on:
            logger.warning(
                "%s does not yet support decode FULL CUDA graph replay; "
                "FULL graphs are disabled (piecewise graphs remain available).",
                type(self.model).__name__,
            )
        # Piecewise graphs split a dynamic forward at model-declared
        # Attention/SSM boundaries. ``auto`` (None) preserves the historical
        # behavior by enabling them only for MTP mixed forwards; explicit True
        # promotes the same runner to ordinary prefill and mixed batches.
        # Pipeline stages exchange activations outside the forward and see the
        # same rows, so each runs its own graphs. DP replicas gather their MoE
        # batches inside the forward, so they agree on a bucket first
        # (``plan_dp_step``).
        piecewise_requested = (
            self.mtp_enabled
            if self.config.piecewise_cuda_graph is None
            else bool(self.config.piecewise_cuda_graph)
        )
        piecewise_model_supported = any(
            getattr(module, "supports_piecewise_cuda_graph", False)
            for module in self.model.modules()
        ) and getattr(self.model, "supports_piecewise_cuda_graph", True)
        self._piecewise_cuda_graph_on = (
            piecewise_requested
            and piecewise_model_supported
            and not self.disable_cuda_graph
        )
        self._piecewise_generic_on = (
            self._piecewise_cuda_graph_on and self.config.piecewise_cuda_graph is True
        )
        self._dp_padding = None
        if (
            piecewise_requested
            and not self.disable_cuda_graph
            and not piecewise_model_supported
        ):
            logger.warning(
                "Piecewise CUDA graph requested, but model %s declares no "
                "dynamic Attention/SSM boundaries; using eager prefill/mixed "
                "forwards.",
                type(self.model).__name__,
            )
        set_piecewise_cuda_graph_enabled(self._piecewise_cuda_graph_on)
        self._piecewise_runner = None
        if self._piecewise_cuda_graph_on:
            piecewise_capture_limit = self.max_num_batched_tokens
            if self.config.max_piecewise_cuda_graph_tokens is not None:
                piecewise_capture_limit = min(
                    piecewise_capture_limit, self.config.max_piecewise_cuda_graph_tokens)
            piecewise_capture_sizes = PiecewiseGraphRunner.build_capture_sizes(
                piecewise_capture_limit
            )
            self._piecewise_runner = PiecewiseGraphRunner(
                self.model,
                capture_sizes=piecewise_capture_sizes,
            )
            logger.info(
                "Piecewise CUDA graph enabled (mode=%s, max_tokens=%d, "
                "bucket_sizes=%s)",
                ("auto-mtp" if self.config.piecewise_cuda_graph is None else "generic"),
                piecewise_capture_limit,
                piecewise_capture_sizes,
            )
    @torch.inference_mode()
    def capture_graph(self, stream: Optional[torch.cuda.Stream] = None):
        """Capture every graph family of this runner on ``stream``.

        Runners that replay on a known stream (``OverlapModelRunner``) pass
        that same stream: captured NCCL ops replayed on a different one let TP
        ranks drift over long runs.
        """
        # A capture is illegal on CUDA's default stream.
        if stream is None:
            stream = torch.cuda.Stream(device=torch.cuda.current_device())

        # Warm up lazy cuBLAS/Triton init on the capture stream. cuBLAS creates
        # its handle and per-stream workspace on first use; if that happens
        # mid-capture the implicit cudaMalloc is illegal and aborts the capture
        # (cudaErrorStreamCaptureInvalidated). The startup profile_run doesn't
        # survive the intervening memory_manager.init (~30 GB KV/SSM alloc), so
        # re-run it on the capture stream to force + sync that init first.
        # The same full-size forward tunes FlashInfer kernel choices.
        with self.flashinfer_autotune():
            self.profile_run(stream=stream)

        # If the custom NVLink-P2P all-reduce is active, wrap the whole
        # capture in its ``capture()`` context so that, after all buckets
        # are captured, it broadcasts the per-rank IPC handles for the
        # buffers that ended up baked into the graphs. Without this,
        # graph replay on any rank-N>0 would try to dereference a local
        # pointer baked at capture time on rank 0 and crash. NCCL kernels
        # handle their own IPC internally.
        car = get_custom_allreduce()
        capture_ctx = car.capture() if car is not None else _nullcontext()
        pool = torch.cuda.graph_pool_handle()
        release_capture_scratch()
        if is_dp_attn():
            self._dp_padding = self._make_dp_padding()
        try:
            with PausedGC(), capture_ctx, torch.cuda.stream(stream):
                if self._full_cuda_graph_on:
                    self._capture_decode_graphs(pool)
                # The drafter's graphs, then the full verify forward: the order
                # a speculative step replays them in.
                if self._drafter is not None:
                    self._drafter.capture_graphs(pool)
                if self._mtp_verify_graph:
                    self._capture_verify_graphs(pool)
                if self.mtp_ahead:
                    self._capture_accept_graphs(pool)
                if self._piecewise_runner is not None:
                    self._capture_piecewise_graphs(pool)
        finally:
            if is_dp_attn():
                set_dp_forward_counts(None)
        stream.synchronize()
        # The graphs keep their blocks in the pool; the cached rest is one-time
        # scratch that must not count against the steady-state server.
        release_capture_scratch()
        if torch.distributed.is_initialized():
            torch.distributed.barrier(device_ids=[torch.cuda.current_device()])

    def _make_dp_padding(self) -> Optional[DpPadding]:
        expert_map = next(
            (m.expert_map for m in self.model.modules() if isinstance(m, FusedMoE)), None
        )
        sizes = list(self.capture_sizes) if self._full_cuda_graph_on else []
        if self._mtp_verify_graph:
            sizes += [size * self.verify_width for size in self._verify_capture_sizes()]
        if self._piecewise_runner is not None:
            sizes += self._piecewise_runner.capture_sizes
        if expert_map is None or not sizes:
            return None
        return DpPadding(max(sizes), expert_map)

    def _set_dp_capture(self, size: int) -> None:
        """Every replica captures a bucket with a uniform global batch, so the
        MoE layer's gather and output reduction get static shapes."""
        set_dp_forward_counts([size] * get_dp_size(), self._dp_padding)

    def _capture_decode_graphs(self, pool) -> None:
        # Some FP8 backends (DeepGEMM, and FlashInfer's swapAB for M<32) JIT-
        # compile a distinct kernel per decode M-bucket on first use, which is
        # illegal mid-capture. Run those buckets eagerly once before capture.
        warmup = fp8_backend_requires_bucket_warmup(self.model_loader.quantization_config)
        for size in capture_sizes_progress("decode", self.capture_sizes):
            self.input_data.stage_and_set_input(
                *self.create_dummy_seqs(size), num_decodes=size)
            if self.uses_mrope:
                self.input_data.set_mrope_position(torch.zeros((3, size), device="cpu"))
            if is_dp_attn():
                self._set_dp_capture(size)
            if warmup:
                self.forward()
            self.decode_graphs.capture(size, self.forward, pool)

    def _capture_piecewise_graphs(self, pool) -> None:
        """Capture every configured mixed-forward bucket during startup.

        Unlike decode, a piecewise graph's eager Attention/GDN breaks need real
        metadata, so each capture uses one temporary prefill request of exactly
        the bucket size. The graph-resident regions are independent of that
        request type; replay calls the eager breaks against the current mixed
        batch and its freshly prepared metadata.
        """
        runner = self._piecewise_runner
        if not runner.capture_sizes:
            return
        runner.pool = pool
        runner.mixed_graph = self._mixed_graph_layout(runner.capture_sizes[-1])
        follower = None
        for bucket in capture_sizes_progress("piecewise", runner.capture_sizes[::-1]):
            seq = Request(1_000_000 + bucket, [1] * bucket, [], output_len=1)
            # Dynamic Attention/SSM boundaries are not executed while
            # capturing, so graph-resident regions only need a correctly
            # shaped activation. Skip token embedding, multimodal prep,
            # and backend metadata construction for the synthetic row.
            self.input_data.stage_and_set_input([seq], ([0], [[1] * bucket]))
            if is_dp_attn():
                self._set_dp_capture(bucket)
            inputs = self._stage_inputs(bucket)
            for value in inputs:
                value.zero_()
            runner.capture_bucket(self.input_data, *inputs)
            if follower is None and self._drafter is not None:
                follower = self._drafter.follow_piecewise(runner) or False
            if follower:
                # The draft head's KV refresh, replayed right after.
                follower.capture_bucket(self.input_data, runner.static_outputs[0][:bucket])

    def _mixed_graph_layout(self, max_tokens: int):
        """Capture GDN and attention cores in mixed buckets where they can be.

        GDN needs every GDN layer on FlashInfer prefill; attention needs the
        FlashInfer paged backend on every QKV layer. With MTP the fixed-width
        prefix is the verify rows; otherwise it is the one-token decode rows
        of ordinary mixed batches.
        """
        from gllm.layers.attention.qkv_backends import (
            FlashInferAttentionBackend, find_qkv_attention_layers,
        )
        from gllm.runtime.mixed_graph import MixedGraphLayout

        data = self.input_data
        if self.input_hidden_states.dtype not in (torch.bfloat16, torch.float16):
            return None
        gdn_layers = [m for m in self.model.modules() if hasattr(m, "_forward_core_graph")]
        gdn = (
            bool(gdn_layers)
            and all(m.supports_gdn_graph for m in gdn_layers)
            and getattr(data, "recurrent_state_slot_per_seq", None) is not None
            and (not self.mtp_enabled or getattr(data, "ssm_block_table_2d", None) is not None)
        )
        attention_layers = find_qkv_attention_layers(self.model)
        attention = bool(attention_layers) and all(
            isinstance(layer.backend, FlashInferAttentionBackend) for layer in attention_layers
        )
        # Models whose per-sequence layers (Qwen4 PLE and QSA) read the
        # padded step layout.
        sequences = bool(getattr(self.model, "mixed_graph_sequences", False))
        # Dynamic layers left as eager breaks between the graph segments.
        eager = [
            name for name, present, captured in (
                ("GDN", bool(gdn_layers), gdn),
                ("attention", bool(attention_layers), attention or sequences),
                ("per-sequence layers", hasattr(self.model, "mixed_graph_sequences"), sequences),
            ) if present and not captured
        ]
        if not gdn and not attention and not sequences:
            if eager:
                logger.info("Mixed steps: eager %s", ", ".join(eager))
            return None
        width = 1
        if self.mtp_enabled:
            width += int(getattr(self.memory_manager, "speculative_num_draft_tokens", 0) or 0)
        layout = MixedGraphLayout(
            max_tokens=max_tokens,
            max_rows=data.seq_lens.shape[0],
            width=width,
            device=data.seq_lens.device,
            gdn=gdn,
            attention=attention,
            page_size=data.page_size,
            block_table=data.block_table,
            mrope=bool(getattr(self, "uses_mrope", False)),
            sequences=sequences,
        )
        captured = [
            name for name, on in (
                ("GDN", gdn), ("attention", attention), ("per-sequence layers", sequences)
            ) if on
        ]
        logger.info(
            "Mixed steps: captured %s (up to %d prefill rows)%s",
            ", ".join(captured), layout.max_prefills,
            f"; eager {', '.join(eager)}" if eager else "",
        )
        return layout

    def _stage_inputs(self, num_tokens: int) -> tuple[torch.Tensor, ...]:
        """The rows this pipeline stage's layers start from: the embeddings on
        the first stage, what the previous stage sent on later ones."""
        inputs = (self.input_hidden_states[:num_tokens],)
        if not is_first_pp_rank():
            inputs += (self.input_residual[:num_tokens],)
        return inputs

    def _piecewise_input_embeddings(self, num_tokens: int) -> Optional[torch.Tensor]:
        """Return explicit model inputs for a piecewise forward.

        Piecewise capture starts immediately after token embedding so every
        graph bucket has a single ``[bucket, hidden]`` input address. VL input
        preparation already materializes the exact embeddings in the shared
        runner buffer. Text-only models use their common ``embed_input_ids``
        API here; embedding remains eager because its row count is dynamic and
        it is a negligible fraction of prefill execution.
        """
        num_tokens = int(num_tokens)
        embedding_size = int(self.input_data.embedding_size)
        if embedding_size:
            if embedding_size != num_tokens:
                return None
            self._fixup_vl_decode_embeddings()
            return self.input_hidden_states[:num_tokens]

        embed = getattr(self.model, "embed_input_ids", None)
        if embed is None:
            return None
        hidden_states = embed(self.input_data.tokens[:num_tokens])
        # Some VL wrappers return ``(text_embeddings, deepstack_embeddings)``.
        # The latter is published into a stable model-owned buffer by their
        # normal input-preparation path; only the primary embedding enters the
        # piecewise runner.
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        if not isinstance(hidden_states, torch.Tensor):
            return None
        if hidden_states.shape[0] != num_tokens:
            return None
        return hidden_states

    def _run_generic_piecewise_forward(self, num_tokens: int) -> bool:
        """Run an ordinary prefill/mixed batch through piecewise graphs.

        Returns ``True`` only after producing ``output_hidden_states``. Every
        unsupported shape or request type is a non-fatal eager fallback.
        """
        return self._piecewise_generic_on and self._run_piecewise_forward(num_tokens)

    def _run_piecewise_forward(self, num_tokens: int, bucket: Optional[int] = None) -> bool:
        """:meth:`_run_generic_piecewise_forward`, whatever batches the
        configuration sends there, on ``bucket`` if one is given."""
        output = self._piecewise_forward(num_tokens, bucket)
        if output is None:
            return False
        self._store_output(output, num_tokens)
        return True

    def _piecewise_forward(self, num_tokens: int, bucket: Optional[int] = None):
        """The output of the staged batch's rows, in the graphs' own buffer;
        ``None`` if no piecewise graph takes the batch."""
        runner = self._piecewise_runner
        if runner is None or num_tokens <= 0 or not runner.can_run(num_tokens):
            return None
        # Media runs on the graphs too: visual embeddings are merged into the
        # input before them, and deepstack residuals sit in a fixed buffer
        # the forward reads in place (zero on rows without media).
        self._prepare_attention_metadata(self.input_data)
        if is_first_pp_rank():
            inputs = (self._piecewise_input_embeddings(num_tokens),)
            if inputs[0] is None:
                return None
        else:
            inputs = self._stage_inputs(num_tokens)
        with torch.profiler.record_function("gllm::generic_piecewise_forward"):
            return runner.run(self.input_data, *inputs, bucket=bucket)
