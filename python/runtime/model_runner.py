import gc
from contextlib import nullcontext as _nullcontext
from functools import cached_property
from typing import Dict, Optional, Tuple

import torch
from logger import logger

from gllm.distributed.parallel_state import (
    get_tp_rank,
    get_tp_size,
    init_dp_lockstep,
    is_first_pp_rank,
    is_last_pp_rank,
)
from gllm.layers.attention.qkv_backends import (
    bind_qkv_attention_backend,
    find_qkv_attention_layers,
)
from gllm.layers.fused_allreduce_norm import prepare_fused_allreduce_norm
from gllm.layers.sampler import Sampler
from gllm.multimodal.common import image_pixel_limit
from gllm.multimodal.mixin import MmMixin
from gllm.models.settings import ModelSettings
from gllm.runtime.attention_backends import (
    check_vision_backend, select_mla_decode_backend, select_qkv_backend, select_vision_backend,
)
from gllm.runtime.sleep_mode import WEIGHTS_TAG, SleepAllocator
from gllm.runtime.sleep_mode import memory_pool as sleep_memory_pool
from gllm.runtime.config import EngineConfig
from gllm.runtime.cuda_graph import CudaGraphMixin
from gllm.runtime.dp_step import DpStepMixin
from gllm.runtime.graph_capture import GraphBuckets
from gllm.runtime.input_data import InputData
from gllm.runtime.flashinfer_autotune import flashinfer_autotune
from gllm.runtime.memory_manager import MemoryManager
from gllm.runtime.model_loader import ModelLoader, load_dspark_draft
from gllm.speculative.dspark_drafter import DSparkDrafter
from gllm.speculative.mtp import MtpMixin
from gllm.structured_output import Grammars

# Upper bound on the float32 logprob matrix materialized per LM-head call when
# computing prompt logprobs (rows x vocab x 4 bytes).
_PROMPT_LOGPROBS_STEP_BYTES = 256 << 20


class ModelRunner(
    MtpMixin, MmMixin, DpStepMixin, CudaGraphMixin,
):
    def __init__(self, config: EngineConfig):
        self.config = config
        self.model_path = config.model_path
        self.model_loader = loader = ModelLoader(config.load_format, config.model_path)
        self.use_mm = loader.use_mm
        self.hidden_size = loader.hidden_size
        # Kimi-K2.5 is multimodal, but its DeepSeek-V3 language model keeps
        # plain 1-D positions, and its images are not bounded by pixels.
        kimi = loader.architecture == "KimiK25ForConditionalGeneration"
        self.uses_mrope = self.use_mm and not kimi
        # The largest image the front end sends, to profile the encoder with.
        self.mm_max_pixels: Optional[int] = None
        if self.use_mm and not kimi:
            self.mm_max_pixels = config.mm_processor_max_pixels or image_pixel_limit(self.model_path)

        # Concurrent decode slots (SSM arena entries, input buffers, CUDA
        # graph capture), whatever the schedule method.
        self.max_running_seqs = config.maxd
        # Tokens per cache page; an MLA decode kernel may ask for another.
        self.page_size = config.page_size
        self.model_max_length = self.resolve_model_max_length(config.model_max_length)
        self.max_num_batched_tokens = self._step_token_budget()
        self.disable_cuda_graph = config.disable_cuda_graph
        self.decode_graphs = GraphBuckets()
        self.capture_sizes = self._build_capture_sizes(self._largest_decode_graph())

        # The process groups do not exist yet: only the config knows the stages.
        backend, self.speculative_num_draft_tokens, self.mtp_ahead = config.speculation(
            loader.has_mtp_head)
        self.mtp_enabled = backend != "none"
        self.dspark_enabled = backend == "dspark"
        config.validate_speculative_token_budget(
            self.max_num_batched_tokens, self.speculative_num_draft_tokens)

        eos = loader.generation_config.eos_token_id
        self.grammars = Grammars(
            lambda: self.tokenizer,
            # As wide as the logits.
            getattr(loader.config, "padded_vocab_size", loader.vocab_size),
            eos if isinstance(eos, (list, tuple)) else () if eos is None else (eos,),
        )
        self.sampler = Sampler(self.grammars)
        # Prompt logprobs per request slot: lists still filling across
        # prefill chunks, and completed lists not yet claimed (by the first
        # stage's collect, or the PP output rank's report). The plan asks
        # for a prompt's logprobs only until the engine core received them,
        # so a prompt recomputed after a preemption computes none. Both
        # dropped in ``free_follower_state``.
        self._prompt_logprobs: Dict[int, list] = {}
        self._prompt_logprobs_ready: Dict[int, list] = {}

        # Set by ``init``.
        self.model: torch.nn.Module = None
        self.dspark = None
        self.memory_manager: MemoryManager = None
        self.input_data: InputData = None
        self.input_hidden_states: torch.Tensor = None
        self.input_residual: torch.Tensor = None
        self.output_hidden_states: torch.Tensor = None
        self.output_residual: torch.Tensor = None

    def _step_token_budget(self) -> int:
        """Most tokens in one forward. The input buffers hold one sequence of
        the longest length, and a prefill batch never needs more: chunked
        prefill splits longer prompts."""
        budget = self.config.step_token_budget
        if budget > self.model_max_length:
            logger.warning(
                f"The step token budget ({budget}, from --maxp) exceeds the model max length; "
                f"using {self.model_max_length}. Raise --model-max-length for larger prefill batches.")
        return min(budget, self.model_max_length)

    def _largest_decode_graph(self) -> int:
        """Rows of the largest decode graph worth capturing: a decode batch
        has at most ``maxd`` rows, which size the per-row buffers, and its
        tokens fit the step budget, which sizes the activation buffers."""
        asked = self.config.max_cuda_graph_bs
        bound = min(self.max_running_seqs, self.max_num_batched_tokens)
        if asked > bound and not self.disable_cuda_graph:
            logger.warning(f"max_cuda_graph_bs={asked} exceeds the largest decode batch; using {bound}.")
        return min(asked, bound)

    @cached_property
    def tokenizer(self):
        """The front end tokenizes; only grammars, and a model length nobody
        set, need the tokenizer here."""
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)

    def resolve_model_max_length(self, model_max_length):
        if model_max_length is None:
            from transformers.tokenization_utils_base import VERY_LARGE_INTEGER

            if self.tokenizer.model_max_length != VERY_LARGE_INTEGER:
                model_max_length = self.tokenizer.model_max_length
            if self.model_loader.generation_config.max_length != 20:
                model_max_length = self.model_loader.generation_config.max_length
            if model_max_length is None:
                model_max_length = 8192
        logger.info(f"Model max length: {model_max_length}")
        return model_max_length

    def _select_backends(self) -> ModelSettings:
        """Choose the kernels that run on this worker's GPU; with them,
        everything the model is built for is settled."""
        config, loader = self.config, self.model_loader
        mla = config.mla_decode_backend
        if loader.use_mla:
            mla, self.page_size = select_mla_decode_backend(mla, self.page_size)
        # Bound to the model's paged-KV attention layers once it is loaded.
        self.qkv_attention_backend = select_qkv_backend(
            config.attention_backend, self.model_max_length, self.max_running_seqs, self.page_size)
        vision = config.vision_attention_backend
        if self.use_mm and not config.skip_visual:
            vision = select_vision_backend(loader.config.vision_config, vision, loader.dtype)
        return ModelSettings(
            max_seq_len=self.model_max_length,
            max_num_batched_tokens=self.max_num_batched_tokens,
            page_size=self.page_size,
            attention_backend=self.qkv_attention_backend.name,
            mla_decode_backend=mla,
            vision_attention_backend=vision,
            kv_cache_dtype=config.kv_cache_dtype,
            mamba_ssm_cache_dtype=config.mamba_ssm_cache_dtype,
            ple_cpu_offload=config.ple_cpu_offload,
            mtp=self.mtp_enabled and not self.dspark_enabled,
            draft_embeds=self.dspark_enabled,
            skip_visual=config.skip_visual,
        )

    # Read-only facades over private runner state. Workers / the scheduler
    # consume these; the underscored attributes remain the writer-side
    # representation. All are populated in ``init`` (or ``__init__`` where
    # noted) and read only afterwards.

    def take_prompt_logprobs(self, req: Optional[int] = None):
        """Claim the completed prompt logprobs of request slot ``req``
        (``None`` while incomplete), or every completed list as
        ``{req: list}``."""
        if req is not None:
            return self._prompt_logprobs_ready.pop(req, None)
        ready, self._prompt_logprobs_ready = self._prompt_logprobs_ready, {}
        return ready

    def init(self):
        settings = self._select_backends()
        # ``gpu_memory_util`` is a share of the memory free before the weights.
        free_before_load = torch.cuda.mem_get_info()[0]
        self._load_model(settings)
        init_dp_lockstep(self.model)
        self._init_drafter()
        self._init_caches(free_before_load)
        self._bind_attention()
        self._init_activations()
        self._init_graphs()
        self._init_speculation()
        self._warm_up()
        self._size_arena()

    def _load_model(self, settings: ModelSettings) -> None:
        sleep_mode = self.config.sleep_mode
        if sleep_mode:
            SleepAllocator.get()  # turns the releasable pools on
        # Everything allocated while loading (parameters, buffers, derived
        # weight layouts) lands in the releasable ``weights`` pool when sleep
        # mode is on; a no-op context otherwise.
        with sleep_memory_pool(WEIGHTS_TAG):
            self.model = self.model_loader.load_model(settings)
            check_vision_backend(self.model, settings.vision_attention_backend)
            if self.dspark_enabled:
                self.dspark = load_dspark_draft(
                    self.config.dspark_model_path, self.model, self.model_max_length,
                    speculative_num_draft_tokens=self.speculative_num_draft_tokens,
                    load_format=self.model_loader.load_format,
                )
        if sleep_mode:
            # Release load-time temporaries so they are neither kept resident
            # nor copied to host memory on every sleep.
            allocator = SleepAllocator.get()
            trimmed = allocator.close_and_trim(WEIGHTS_TAG)
            logger.info(
                "Sleep mode: %.2f GiB of weights in the releasable pool "
                "(%.2f GiB of load-time temporaries released)",
                allocator.tag_bytes(WEIGHTS_TAG) / (1 << 30),
                trimmed / (1 << 30),
            )

    def _init_caches(self, free_before_load: int) -> None:
        """The caches the model needs, sized later, and the step's input."""
        # Hybrid models (Qwen3.5 GDN) advertise a ready-to-use SSM cache
        # config via ``model.ssm_cache_config``. ``num_layers`` for the KV
        # path must then be the count of *full-attention* layers only.
        ssm_cache_config = getattr(self.model, "ssm_cache_config", None)
        dsv4_state_cache_config = getattr(
            self.model, "dsv4_state_cache_config", None
        )
        dsv4_kv_cache_config = getattr(
            self.model, "dsv4_kv_cache_config", None
        )
        kv_num_layers = getattr(self.model, "num_kv_layers", self.model.num_layers)
        if isinstance(self._drafter, DSparkDrafter):
            kv_num_layers += self._drafter.num_kv_layers
        self.memory_manager = MemoryManager(
            gpu_memory_util=self.config.gpu_memory_util,
            num_layers=kv_num_layers,
            dtype=self.model_loader.dtype,
            page_size=self.page_size,
            # ``num_kv_heads / tp_size`` rounded *up* to 1: when the model
            # has fewer kv heads than TP ranks (Qwen3.5-MoE has 2 kv heads
            # with TP=4) each kv head is broadcast across multiple ranks,
            # and every rank still owns one effective slot of KV cache per
            # token. Integer division would zero out the page size and the
            # KV budget computation downstream.
            kv_head_num=max(1, self.model.num_kv_heads // get_tp_size()),
            kv_head_dim=self.model.head_dim,
            kv_dtype=self._kv_cache_torch_dtype(),
            vocab_size=self.model_loader.vocab_size,
            use_mla=self.model_loader.use_mla,
            ssm_cache_config=ssm_cache_config,
            dsv4_state_cache_config=dsv4_state_cache_config,
            dsv4_kv_cache_config=dsv4_kv_cache_config,
            max_running_seqs=self.max_running_seqs,
            # Indexer key cache width (DSA, Qwen4 QSA): non-zero => allocate a
            # parallel paged indexer key cache. 0 for every other model.
            index_head_dim=getattr(self.model, "index_head_dim", 0),
            # DSA's packed FP8 copy of the indexer key cache, on request only.
            index_key_fp8=getattr(self.model, "index_key_fp8", False),
            # MLA rope head dim (needed to size the native FP8 MLA cache for DSA).
            qk_rope_head_dim=getattr(self.model, "qk_rope_head_dim", 0),
            # Sparse attention kernels that bind one K/V view for every layer.
            kv_layer_rows_aligned=getattr(self.model, "kv_layer_rows_aligned", False),
            # DSA MLA latent cache precision: FP8-packed only when explicitly
            # requested (drives SM90 sparse decode); default bf16 + dense decode.
            mla_cache_fp8=self.config.mla_cache_dtype == "fp8",
            # Recurrent-state prefix-cache granularity (tokens), rounded to
            # whole pages for the engine core.
            ssm_snapshot_stride_tokens=self.config.ssm_snapshot_stride_tokens,
            # Extra GDN checkpoint entries beyond rolling state. DSpark uses
            # the shared proposal count without enabling an MTP head.
            speculative_num_draft_tokens=(
                self.speculative_num_draft_tokens
                if self.dspark_enabled or ssm_cache_config is not None else 0
            ),
        )
        # A model without media may still read its rotary positions there.
        self.memory_manager.uses_mrope = (
            self.uses_mrope or getattr(self.model, "requires_mrope_buffer", False))
        if self.config.gpu_memory_util is not None:
            # Default (None): no share is set aside; the measured runtime
            # headroom alone bounds the cache.
            self.memory_manager.keep_free = int(free_before_load * (1 - self.config.gpu_memory_util))
        self.input_data = InputData(
            max_running_seqs=self.max_running_seqs,
            max_seq_length=self.model_max_length,
            memory_manager=self.memory_manager,
        )

    def _bind_attention(self) -> None:
        # Detect actual QKV MHA/GQA layers instead of treating MLA and QKV
        # attention as model-wide mutually-exclusive modes. The runner owns the
        # shared backend; each QKV attention layer gets an
        # explicit reference, while InputData carries only per-forward metadata.
        qkv_attention_layers = find_qkv_attention_layers(self.model)
        if not qkv_attention_layers:
            self.qkv_attention_backend = None
        else:
            num_bound_attention_layers = bind_qkv_attention_backend(
                qkv_attention_layers, self.qkv_attention_backend
            )
            logger.info(
                "Bound QKV attention backend %s to %d MHA/GQA/MQA layers",
                self.qkv_attention_backend.name,
                num_bound_attention_layers,
            )

    def _init_activations(self) -> None:
        """What a forward reads from the stage before it and leaves behind."""
        device = torch.device("cuda", torch.cuda.current_device())
        self.input_hidden_states = torch.zeros(
            (self.max_num_batched_tokens, self.hidden_size), device=device
        )
        self.input_residual = torch.zeros(
            (self.max_num_batched_tokens, self.hidden_size), device=device
        )
        self.output_hidden_states = torch.zeros(
            (self.max_num_batched_tokens, getattr(self.model, "output_hidden_size", self.hidden_size)), device=device
        )
        self.output_residual = torch.zeros(
            (self.max_num_batched_tokens, self.hidden_size), device=device
        )

    def _warm_up(self) -> None:
        """Run and capture every kind of forward on a small part of the arena."""
        # The arena reserves its whole address range but maps only the pages
        # the warmup forwards touch; the rest is mapped once their peak is
        # known (``finalize_auto_capacity``).
        warmup_pages = 1 + sum(-(-n // self.page_size) for n in self._peak_prefills())
        if self._full_cuda_graph_on:
            warmup_pages = max(warmup_pages, max(self.capture_sizes, default=0))
        self.memory_manager.init(warmup_kv_pages=warmup_pages)
        if isinstance(self._drafter, DSparkDrafter):
            self._drafter.bind_kv(self.memory_manager.segment)

        # Graph capture cannot create the fused all-reduce workspace.
        prepare_fused_allreduce_norm(
            self.hidden_size, self.output_hidden_states.dtype
        )
        if self._full_cuda_graph_on or self._piecewise_runner is not None:
            self.capture_graph()
        else:
            with self.flashinfer_autotune():
                self.profile_run()
        if is_last_pp_rank():
            self.sampler.warm_up(self.memory_manager.vocab_size, self.model_loader.dtype,
                                 self.output_hidden_states.device)

    def _size_arena(self) -> None:
        """Give the caches the memory that serving will not need."""
        # The runtime headroom the rest of the arena must leave: one eager
        # forward at the peak shape (a batch the graphs cannot take falls back
        # to it) with a speculative step's tensors, measured on its own. The
        # peaks of the startup runs above also hold autotuning scratch and
        # graph-capture blocks, which stay in the graph pools (already out of
        # the free memory) or are never needed again.
        transient_peak, reserve_growth = self._measure_peak(self.profile_run)
        logger.info(
            "Forward profile: %.2f GiB transient peak, %.2f GiB allocator growth",
            transient_peak / (1 << 30), reserve_growth / (1 << 30),
        )
        if self.use_mm and is_first_pp_rank() and not self.config.skip_visual:
            # A step encodes its media before its forward, so the larger of
            # the two peaks bounds it.
            rows = []
            encoder_peak, encoder_growth = self._measure_peak(
                lambda: rows.append(self.mm_profile_encoder()))
            if rows[0] is not None:
                logger.info(
                    "Encoder profile: %d rows, %.2f GiB transient peak, %.2f GiB allocator growth",
                    rows[0], encoder_peak / (1 << 30), encoder_growth / (1 << 30),
                )
                transient_peak = max(transient_peak, encoder_peak)
                reserve_growth = max(reserve_growth, encoder_growth)
        self.memory_manager.finalize_auto_capacity(transient_peak, reserve_growth)
        self.memory_manager.validate_model_max_length(
            self.model_max_length, mtp_lookahead=self.speculative_num_draft_tokens)

    def _kv_cache_torch_dtype(self) -> Optional[torch.dtype]:
        """The K/V bank dtype ``--kv-cache-dtype`` asks for (``None``: the
        activation dtype)."""
        if self.config.kv_cache_dtype == "auto":
            return None
        if not getattr(self.model, "supports_fp8_kv_cache", False):
            raise ValueError(
                f"--kv-cache-dtype fp8 is not supported by {type(self.model).__name__}"
            )
        return torch.float8_e4m3fn

    @staticmethod
    def _measure_peak(run) -> Tuple[int, int]:
        """Live and allocator-footprint growth of ``run`` over an emptied
        allocator."""
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
        run()
        return (torch.cuda.max_memory_allocated() - allocated,
                torch.cuda.max_memory_reserved() - reserved)

    def prepare_input(self) -> None:
        """Write the step staged in ``input_data`` to its device buffers and
        encode its media, all in the current stream's order.

        The buffers are shared with the previous step, whose forward must
        precede this on the stream; no other synchronization is needed, and
        nothing here waits for the device.
        """
        self.input_data.copy_to_input_buffer()
        if self.use_mm and is_first_pp_rank():
            # Verify rows embed and position like decode rows.
            mrope_positions = self.mm_prepare(
                self.input_data.seqs, num_decodes=self.input_data.num_decode_rows(),
                rows=self.input_data.staged_rows(),
            )
            # Kimi keeps the plain 1-D positions already in the buffer; only
            # the Qwen-VL family overrides them with 3-D mrope.
            if self.uses_mrope:
                self.input_data.set_mrope_position(mrope_positions)
        elif self.uses_mrope:
            # A later pipeline stage embeds nothing, but its layers rotate by
            # the same positions, and its graphs read them from the buffer.
            self.input_data.set_mrope_position(self.input_data.staged_rows().positions)

    def _peak_prefills(self) -> list:
        """Prompt lengths of the largest single forward the engine can issue,
        ``max_num_batched_tokens`` tokens of prefill (the input buffers are
        sized to exactly this).

        This is the batch shape that drives peak activation memory, most of
        all under DP attention, where the MoE runs the experts over every
        replica's tokens: rows of one token would under-measure it, and the
        first real prefill would run out of memory. Each prompt stays within
        the context window, so rotary positions are valid; the peak depends on
        the total token count, not on its split.
        """
        total = max(1, int(self.max_num_batched_tokens))
        longest = max(1, min(total, self.model_max_length))
        whole, rest = divmod(total, longest)
        return [longest] * whole + ([rest] if rest else [])

    def flashinfer_autotune(self):
        """Context that tunes FlashInfer kernels on the forwards run inside.

        Used around the full-size dummy prefill after the KV cache exists, so
        each tuned operation covers every token bucket the engine can issue.
        """
        from gllm.distributed.parallel_state import get_tp_group

        return flashinfer_autotune(
            self.model_path,
            tp_rank=get_tp_rank(),
            tp_size=get_tp_size(),
            max_tokens=self.max_num_batched_tokens,
            group=get_tp_group(),
        )

    @torch.inference_mode()
    def profile_run(self, stream: Optional[torch.cuda.Stream] = None):
        """Run one dummy forward at the peak batch shape.

        The dummy is a full prefill of ``max_num_batched_tokens`` tokens (see
        :meth:`_peak_prefills`) -- the largest single forward the
        engine can issue -- so the memory profile captures true peak activation
        (including the DP+EP ``dp_gather`` amplification) before the KV cache is
        sized from the remainder.

        Used both for startup memory profiling (``stream=None``, runs on the
        current stream) and as the pre-capture warmup in :meth:`capture_graph`
        (``stream`` set to the capture stream so cuBLAS allocates its per-stream
        workspace there *before* graph capture begins; the run is synchronized
        on return so all that lazy init has completed).
        """
        self.input_data.stage_padding(prefills=self._peak_prefills())
        self.input_data.copy_to_input_buffer()
        num_cal_tokens = self.input_data.tokens_cpu.shape[0]
        stream_ctx = torch.cuda.stream(stream) if stream is not None else _nullcontext()
        # The startup profile also covers a speculative step's own tensors.
        step_ctx = self.mtp_profile_step() if stream is None else _nullcontext()
        # It also holds the selection scratch of a step with the longest
        # history, which a dummy prefill from an empty prefix never reaches.
        self.input_data.full_width_selection = stream is None
        with stream_ctx, step_ctx:
            self._prepare_attention_metadata(self.input_data)
            if is_first_pp_rank():
                self.model(self.input_data)
            else:
                self.model(self.input_data, *self._stage_inputs(num_cal_tokens))
        self.input_data.full_width_selection = False
        # Wait for the dummy forward to finish before returning so all lazy
        # init has completed (required by the capture-stream warmup) and the
        # startup memory profile reflects the real peak.
        if stream is not None:
            stream.synchronize()
        else:
            torch.cuda.synchronize()

    @torch.inference_mode()
    def forward(self):
        self._prepare_attention_metadata(self.input_data)
        num_cal_tokens = self.input_data.tokens_cpu.shape[0]
        if is_first_pp_rank() and self.use_mm:
            output = self.model(self.input_data, self.mm_embeddings())
        elif is_first_pp_rank():
            output = self.model(self.input_data)
        else:
            output = self.model(self.input_data, *self._stage_inputs(num_cal_tokens))
        self._store_output(output, num_cal_tokens)

    def _store_output(self, output, num_tokens: int) -> None:
        """Keep a forward's output: the final hidden states, or the pair the
        next pipeline stage continues from."""
        if isinstance(output, tuple):
            hidden_states, residual = output
            self.output_residual[:num_tokens] = residual
        else:
            hidden_states = output
        self.output_hidden_states[:num_tokens] = hidden_states

    def _prepare_attention_metadata(self, input_data: InputData) -> None:
        """Prepare backend metadata through the current forward-level plan."""
        backend = self.qkv_attention_backend
        sparse_backend = getattr(self.model, "sparse_attention_backend", None)
        if (
            backend is not None or sparse_backend is not None
        ) and getattr(self.memory_manager, "segment", None) is not None:
            plan = input_data.forward_metadata_plan
            if backend is not None:
                if plan is None:
                    raise RuntimeError("model forward has no ForwardMetadataPlan")
                plan.prepare_attention(backend, input_data)
            if sparse_backend is not None and plan is not None:
                # Sparse layers fall back to unshared per-layer work when a
                # forward has no plan.
                plan.prepare_sparse_attention(sparse_backend, input_data)

    def check_decode_batch(self):
        return self.input_data.num_prefills == 0

    def _compute_prompt_logprobs(self, seqs, hidden_states):
        """Accumulate prompt-token logprobs for prefilling seqs (pp_size==1).

        For each seq requesting ``prompt_logprobs`` that is still in prefill,
        run the LM head over this chunk's positions, then record the logprob of
        the *actual* next prompt token at each position (plus top-k). Handles
        chunked prefill by filling only the positions this chunk covers;
        prefix-cache-skipped positions stay ``None``. The targets come from
        the staged rows: a chunk's own input ids, then the plan's next prompt
        token after a chunk that stops short; a record supplies only its
        ``prompt_len`` and settings.

        Runs on both PP=1 and the PP>1 output-rank follower. A completed list
        waits in ``self._prompt_logprobs_ready`` until claimed through
        :meth:`take_prompt_logprobs`: by the collect of the step under PP=1,
        or by the output rank to the first stage under PP>1.

        TP>1: ``logits_from_hidden`` -> ``ParallelLMHead`` issues a
        ``tensor_model_parallel_all_gather``, so this MUST be invoked on *every*
        TP rank of the (last-PP) stage, not just the output rank, or it
        deadlocks. That is safe because every TP rank of the stage holds
        identical requests, identical ``hidden_states`` and ``query_start_loc``:
        the per-seq ``project`` calls (count + shapes) match bit-for-bit across
        ranks, so the collective is balanced. Each rank computes the same
        result; only the output rank's copy is actually shipped (others drop).
        """
        tops = self.input_data.row_prompt_logprobs_cpu
        if not (tops >= 0).any():
            return
        # Models expose ``logits_from_hidden`` to project arbitrary positions to
        # full-vocab logits (LM-head placement stays a model-internal detail).
        # A model lacking it simply doesn't support prompt logprobs (no-op).
        project = getattr(self.model, "logits_from_hidden", None)
        if project is None:
            return
        rows = self.input_data.staged_rows()
        vocab_size = getattr(getattr(self, "model_loader", None), "vocab_size", None)
        rows_per_step = max(
            1, _PROMPT_LOGPROBS_STEP_BYTES // (4 * (vocab_size or (1 << 18)))
        )
        reqs = self.input_data.row_req_cpu
        for i, seq in enumerate(seqs):
            k = int(tops[i])
            if k < 0:
                continue
            req = int(reqs[i])
            c0, end, ids = rows.span(i)
            prompt_len = seq.prompt_len
            start = int(rows.qsl[i])
            n = end - c0
            # positions p=c0+j predict prompt token p+1; only p+1 <= prompt_len-1
            # is a prompt token (the last position predicts the first generated
            # token, handled by the generation-logprobs path).
            jmax = min(n, prompt_len - 1 - c0)
            if jmax <= 0:
                continue
            # The chunk's later inputs, then (when every position predicts a
            # prompt token) the next prompt token, which the plan names.
            target_ids = ids[1:1 + jmax].tolist()
            if jmax == n:
                target_ids.append(int(rows.next[i]))
            target = torch.tensor(
                target_ids, device=hidden_states.device, dtype=torch.long
            ).view(-1, 1)
            sampled, top_vals, top_ids = [], [], []
            # Full-vocab logprobs for a whole prefill chunk would need
            # rows x vocab floats (GiBs for a long prompt); project a bounded
            # number of rows at a time. Every TP rank uses the same split, so
            # the LM head's collectives stay balanced.
            for r0 in range(0, jmax, rows_per_step):
                r1 = min(jmax, r0 + rows_per_step)
                logits = project(hidden_states[start + r0 : start + r1])
                logprobs = torch.log_softmax(logits.float(), dim=-1)
                del logits
                sampled += logprobs.gather(1, target[r0:r1]).squeeze(1).cpu().tolist()
                if k > 0:
                    vals, ids = torch.topk(logprobs, min(k, logprobs.shape[-1]), dim=-1)
                    top_vals += vals.cpu().tolist()
                    top_ids += ids.cpu().tolist()
                del logprobs
            if k == 0:
                top_vals = [[] for _ in range(jmax)]
                top_ids = [[] for _ in range(jmax)]
            data = self._prompt_logprobs.get(req)
            if data is None:
                data = self._prompt_logprobs[req] = [None] * prompt_len
            for j in range(jmax):
                pos = c0 + 1 + j
                data[pos] = (
                    target_ids[j],
                    sampled[j],
                    top_ids[j],
                    top_vals[j],
                )
            # The prompt finishes prefill this step once the chunk reaches the
            # end of the prompt (c0 + n >= prompt_len). At that point every
            # position 1..prompt_len-1 is filled, so the list is complete.
            if c0 + n >= prompt_len:
                del self._prompt_logprobs[req]
                self._prompt_logprobs_ready[req] = data

    def free_follower_state(self, seq_id: int, req: Optional[int] = None) -> None:
        """Drop a released request's per-seq runner state; pages and state
        blocks belong to the engine core.

        Drops the prompt logprobs and draft seed of the request's slot
        ``req`` (when it held one).
        """
        if req is not None:
            self.sampler.release(req)
            self._prompt_logprobs.pop(req, None)
            self._prompt_logprobs_ready.pop(req, None)
            if self.mtp_ahead:
                self.release_ahead(req)
            elif self.mtp_enabled:
                self._mtp_seeds.release(req)
