"""CUDA graph capture and bucket-selection logic for the model runner.

Method bodies here were moved verbatim out of ``gllm.runtime.model_runner``;
:class:`CudaGraphMixin` is mixed into ``ModelRunner`` (and thereby
``OverlapModelRunner``) so every ``self`` reference and call site keeps its
original meaning.

Boundary with :mod:`gllm.runtime.piecewise_cuda_graph`: that module is the
piecewise compiler/runner proper (segment splitting, ``capture_bucket``,
``run``); this mixin owns the runner-side orchestration -- per-bucket decode
full-graph capture, piecewise bucket capture, bucket-size computation, and
bucket selection for DP decode replay. MTP draft/verify graph capture lives in
``gllm.speculative.mtp`` (:class:`MtpMixin`).
"""

import gc
from contextlib import nullcontext as _nullcontext
from typing import Optional

import torch
from logger import logger
from tqdm import tqdm

from gllm.distributed.parallel_state import (
    get_dp_size,
    get_local_rank,
    is_dp_attn,
    is_first_pp_rank,
    set_dp_forward_counts,
)
from gllm._worker import Request
from gllm.runtime.piecewise_cuda_graph import PausedGC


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

    @torch.inference_mode()
    def capture_graph(self, stream: Optional[torch.cuda.Stream] = None):
        """Capture per-bucket decode CUDA graphs.

        ``stream`` controls which CUDA stream the graph is captured on.
        ``torch.cuda.graph`` otherwise allocates a brand-new private stream
        each call, which is fine for kernels but interacts poorly with
        captured NCCL ops if replay later happens on a *different* stream
        (capture/replay stream mismatch lets TP ranks drift over long runs).
        Subclasses that replay on a known stream (e.g.
        ``OverlapModelRunner.forward_stream``) should pass that same stream
        here so capture and replay agree.
        """
        # Raw ``CUDAGraph.capture_begin`` (used by the piecewise segment
        # runner) is illegal on CUDA's default stream. The overlap runner
        # supplies its persistent forward stream; the ordinary runner creates
        # one persistent capture stream and reuses it for every graph family.
        # Replaying the resulting graphs on the caller's current stream is
        # supported by PyTorch.
        if stream is None:
            stream = getattr(self, "_cuda_graph_capture_stream", None)
            if stream is None:
                stream = torch.cuda.Stream(device=torch.cuda.current_device())
                self._cuda_graph_capture_stream = stream

        iterator = self.capture_sizes if self._full_cuda_graph_on else []
        if get_local_rank() == 0 and self._full_cuda_graph_on:
            logger.info(
                f"Capturing decode full CUDA graphs for bucket sizes: {list(reversed(self.capture_sizes))}"
            )
            iterator = tqdm(
                self.capture_sizes, desc="Capturing Decode Full Graphs", ncols=100
            )
        memory_pool = torch.cuda.graph_pool_handle()

        # If the custom NVLink-P2P all-reduce is active, wrap the whole
        # capture in its ``capture()`` context so that, after all buckets
        # are captured, it broadcasts the per-rank IPC handles for the
        # buffers that ended up baked into the graphs. Without this,
        # graph replay on any rank-N>0 would try to dereference a local
        # pointer baked at capture time on rank 0 and crash. With NCCL
        # AR there's nothing to do (NCCL kernels handle their own IPC
        # internally), so a missing/disabled custom AR is a no-op.
        from gllm.distributed import get_custom_allreduce

        car = get_custom_allreduce()

        # Warm up lazy cuBLAS/Triton init on the capture stream. cuBLAS creates
        # its handle and per-stream workspace on first use; if that happens
        # mid-capture the implicit cudaMalloc is illegal and aborts the capture
        # (cudaErrorStreamCaptureInvalidated). The startup profile_run doesn't
        # survive the intervening memory_manager.init (~30 GB KV/SSM alloc), so
        # re-run it on the capture stream to force + sync that init first.
        # The same full-size forward tunes FlashInfer kernel choices.
        with self.flashinfer_autotune():
            self.profile_run(stream=stream)

        # Some FP8 backends (DeepGEMM, and FlashInfer's swapAB for M<32) JIT-
        # compile a distinct kernel per decode M-bucket on first use. That
        # compilation issues an implicit cudaMalloc, which is illegal mid-capture
        # and aborts the graph with cudaErrorStreamCaptureInvalidated. Run one
        # eager forward per bucket (outside the capture context) so every such
        # kernel is compiled *before* we capture it.
        try:
            from gllm.layers.quantization.fp8 import fp8_backend_requires_bucket_warmup

            warmup_per_bucket = fp8_backend_requires_bucket_warmup(
                self.model_loader.quantization_config
            )
        except Exception:  # noqa: BLE001
            warmup_per_bucket = False
        # In DP+EP every group captures each bucket with a uniform global batch
        # (``dp_size * size``): publish ``[size] * dp_size`` so the MoE layer's
        # gather and output reduction use the right static shape (SGLang MAX_LEN).
        dp_size = get_dp_size() if is_dp_attn() else 1

        def _set_dp_counts(size: int) -> None:
            if is_dp_attn():
                set_dp_forward_counts([size] * dp_size)

        try:
            if self._full_cuda_graph_on and warmup_per_bucket:
                for size in self.capture_sizes:
                    self.input_data.stage_and_set_input(
                        *self.create_dummy_seqs(size), num_decodes=size)
                    if self.uses_mrope:
                        self.input_data.set_mrope_position(
                            torch.zeros((3, size), device="cpu")
                        )
                    _set_dp_counts(size)
                    self.forward()
                torch.cuda.synchronize()

            capture_ctx = car.capture() if car is not None else _nullcontext()
            with PausedGC(), capture_ctx:
                if self._full_cuda_graph_on:
                    for size in iterator:
                        self.input_data.stage_and_set_input(
                            *self.create_dummy_seqs(size), num_decodes=size)
                        if self.uses_mrope:
                            self.input_data.set_mrope_position(
                                torch.zeros((3, size), device="cpu")
                            )
                        _set_dp_counts(size)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            cuda_graph=g, pool=memory_pool, stream=stream
                        ):
                            self.forward()
                        self.size_to_graph[size] = g
                # MTP: the drafter's graphs, then the full verify forward per
                # bucket -- the order a speculative step replays them in, on
                # the same stream/pool (inside the custom-AR capture context)
                # so replays agree on stream + IPC handles. Each drafter
                # decides which graphs it can use. Verify is the dominant MTP
                # cost; replay in ``_mtp_decode`` collapses the ~250ms eager
                # forward to a graph.
                if getattr(self, "_drafter", None) is not None:
                    self._drafter.capture_graphs(memory_pool, stream)
                if self._mtp_verify_graph:
                    self._capture_verify_graphs(memory_pool, stream)
                if self.mtp_ahead:
                    self._capture_accept_graphs(memory_pool, stream)
                if self._piecewise_runner is not None:
                    self._capture_piecewise_graphs(stream)
        finally:
            if is_dp_attn():
                set_dp_forward_counts(None)
        if torch.distributed.is_initialized():
            torch.distributed.barrier(device_ids=[torch.cuda.current_device()])

    @torch.inference_mode()
    def _capture_piecewise_graphs(self, stream: Optional[torch.cuda.Stream]) -> None:
        """Capture every configured mixed-forward bucket during startup.

        Unlike decode, a piecewise graph's eager Attention/GDN breaks need real
        metadata, so each capture uses one temporary prefill request of exactly
        the bucket size. The graph-resident regions are independent of that
        request type; replay calls the eager breaks against the current mixed
        batch and its freshly prepared metadata.
        """
        runner = self._piecewise_runner
        if runner is None or not runner.capture_sizes:
            return
        runner.mixed_graph = self._mixed_graph_layout(runner.capture_sizes[-1])

        sizes = list(reversed(runner.capture_sizes))
        iterator = sizes
        if get_local_rank() == 0:
            logger.info(
                "Capturing piecewise CUDA graphs for token bucket sizes: %s",
                list(reversed(sizes)),
            )
            iterator = tqdm(
                sizes,
                desc="Capturing Piecewise Graphs",
                ncols=100,
            )

        # Do allocator cleanup once. Per-bucket empty_cache/gc defeats graph
        # pool reuse and makes startup scale linearly with Python GC work.
        gc.collect()
        torch.cuda.empty_cache()
        drafter = getattr(self, "_drafter", None)
        follower = None
        stream_ctx = torch.cuda.stream(stream) if stream is not None else _nullcontext()
        with stream_ctx:
            for bucket in iterator:
                seq = Request(1_000_000 + bucket, [1] * bucket, [], output_len=1)
                # Dynamic Attention/SSM boundaries are not executed while
                # capturing, so graph-resident regions only need a correctly
                # shaped activation. Skip token embedding, multimodal prep,
                # and backend metadata construction for the synthetic row.
                self.input_data.stage_and_set_input([seq], ([0], [[1] * bucket]))
                inputs = self._stage_inputs(bucket)
                for value in inputs:
                    value.zero_()
                runner.capture_bucket(self.input_data, *inputs)
                if follower is None and drafter is not None:
                    follower = drafter.follow_piecewise(runner) or False
                if follower:
                    # The draft head's KV refresh, replayed right after.
                    follower.capture_bucket(
                        self.input_data, runner.static_outputs[0][:bucket]
                    )

        if stream is not None:
            stream.synchronize()
        else:
            torch.cuda.synchronize()

        # Bucket capture creates short-lived warmup activations and temporary
        # allocator blocks.  The graph-owned blocks remain pinned by the
        # shared graph pool, but returning unrelated cached blocks here avoids
        # charging one-time capture scratch to the steady-state server.  Do
        # this once after the whole family (never per bucket), so startup time
        # and graph-pool reuse are unaffected in the hot capture loop.
        gc.collect()
        torch.cuda.empty_cache()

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

    def _run_piecewise_forward(self, num_tokens: int) -> bool:
        """:meth:`_run_generic_piecewise_forward`, whatever batches the
        configuration sends there."""
        runner = self._piecewise_runner
        if runner is None or num_tokens <= 0 or not runner.can_run(num_tokens):
            return False
        # Media runs on the graphs too: visual embeddings are merged into the
        # input before them, and deepstack residuals sit in a fixed buffer
        # the forward reads in place (zero on rows without media).
        self._prepare_attention_metadata(self.input_data)
        if is_first_pp_rank():
            inputs = (self._piecewise_input_embeddings(num_tokens),)
            if inputs[0] is None:
                return False
        else:
            inputs = self._stage_inputs(num_tokens)
        with torch.profiler.record_function("gllm::generic_piecewise_forward"):
            output = runner.run(self.input_data, *inputs)
        if output is None:
            return False
        self._store_output(output, num_tokens)
        return True

    def dp_select_bucket(self, max_tokens: int) -> Optional[int]:
        """Pick the CUDA-graph bucket for a DP decode step, or ``None``.

        In DP+EP the graph bucket must be the *same* on every DP group (the
        global MoE batch is a static ``dp_size * bucket``), so the driver feeds
        the group-wide ``max_tokens`` here. Returns the smallest captured bucket
        ``>= max_tokens``, or ``None`` when graphs are disabled / the batch is
        larger than any captured bucket (caller then runs eager).
        """
        if not self._full_cuda_graph_on:
            return None
        padded_size = None
        for bucket in self.capture_sizes:
            if bucket >= max_tokens:
                padded_size = bucket
        if padded_size is not None and padded_size in self.size_to_graph:
            return padded_size
        return None

