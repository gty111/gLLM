import gc
import time
from contextlib import nullcontext as _nullcontext
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.distributed as dist
from logger import logger
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)
from transformers.tokenization_utils_base import VERY_LARGE_INTEGER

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
from gllm.layers.attention.base import AttentionLayerBase
from gllm.layers.attention.qkv_backends import (
    MLA_DECODE_BACKENDS,
    QKV_ATTENTION_BACKENDS,
    bind_qkv_attention_backend,
    create_qkv_attention_backend,
    find_qkv_attention_layers,
)
from gllm.disagg.runner_mixin import DisaggMixin
from gllm.layers.fused_allreduce_norm import prepare_fused_allreduce_norm
from gllm.layers.sampler import Sampler
from gllm.multimodal.mixin import MmMixin
# Re-exported from its historical location for callers and tests.
from gllm.disagg.runner_mixin import DisaggSeqState as DisaggSeqState  # noqa: F401
from gllm.runtime.async_runtime import FutureMap, OverlapRuntime
from gllm.runtime.sleep_mode import WEIGHTS_TAG, SleepAllocator
from gllm.runtime.sleep_mode import memory_pool as sleep_memory_pool
from gllm.runtime.config import EngineConfig
from gllm.runtime.cuda_graph import CudaGraphMixin
from gllm.runtime.input_data import InputData
from gllm.runtime.flashinfer_autotune import flashinfer_autotune
from gllm.runtime.forward_metadata import ForwardMetadataPlan
from gllm.runtime.memory_manager import MemoryManager
from gllm.runtime.model_loader import (
    ModelLoader, check_vision_attention_backend, load_dspark_draft,
    propagate_serving_config, resolve_vision_attention_backend,
)
from gllm.runtime.piecewise_cuda_graph import PiecewiseGraphRunner
from gllm.runtime.sequence import GenerationSequence
from gllm.speculative.async_state import MtpAsyncBatchState
from gllm.speculative.dspark_drafter import DSparkDrafter
from gllm.speculative.mtp_head import MtpHeadDrafter
from gllm.speculative.gpu_prep import MtpGpuPrep
from gllm.speculative.backend import select_speculative_backend
from gllm.speculative.mtp import MtpMixin, MtpQDist, MtpVerifyResult
from gllm.speculative.staging import MtpStagingBuffers
from gllm.speculative.relay import DraftSeeds
from gllm.tokenizers.mixin import TokenizerMixin

# Upper bound on the float32 logprob matrix materialized per LM-head call when
# computing prompt logprobs (rows x vocab x 4 bytes).
_PROMPT_LOGPROBS_STEP_BYTES = 256 << 20


def apply_mm_processor_pixels(
    image_processor,
    video_processor,
    *,
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
) -> None:
    """Apply mm processor min/max pixel bounds to the image/video processors.

    Sets both the ``*_pixels`` attributes and the ``size`` edge entries the
    HF processors actually consult.
    """
    if min_pixels is not None:
        image_processor.min_pixels = min_pixels
        video_processor.min_pixels = min_pixels
        image_processor.size["shortest_edge"] = min_pixels
        video_processor.size["shortest_edge"] = min_pixels
        logger.info(f"Min pixels: {min_pixels}")
    if max_pixels is not None:
        image_processor.max_pixels = max_pixels
        video_processor.max_pixels = max_pixels
        image_processor.size["longest_edge"] = max_pixels
        video_processor.size["longest_edge"] = max_pixels
        logger.info(f"Max pixels: {max_pixels}")


class ModelRunner(
    MtpMixin, MmMixin, DisaggMixin, TokenizerMixin, CudaGraphMixin,
):
    def __init__(self, config: EngineConfig):
        self.config = config
        self.dspark_enabled = config.speculative_backend == "dspark"
        self.dspark = None

        self.max_num_batched_tokens = (
            config.maxp
            if config.schedule_method in ["chunked_prefill", "split_pd"]
            else config.maxp + config.maxd
        )

        # Concurrent decode slots (SSM arena entries, input buffers, CUDA
        # graph capture). Bounded by ``maxd`` for all schedule methods.
        self.max_running_seqs = config.maxd

        self.model_path = config.model_path
        # Encoder-disaggregation role flags ride in on the config's
        # ``DisaggConfig`` (None for the monolith).
        disagg_config = config.disagg_config
        skip_visual = disagg_config.skip_visual if disagg_config is not None else False
        skip_language = (
            disagg_config.skip_language if disagg_config is not None else False
        )
        self.model_loader = ModelLoader(
            config.load_format,
            config.model_path,
            self.max_num_batched_tokens,
            skip_visual=skip_visual,
            skip_language=skip_language,
        )
        self.enable_prefix_caching = config.enable_prefix_caching
        self.gpu_memory_util = config.gpu_memory_util
        self.page_size = config.page_size
        self._piecewise_cuda_graph_cfg = config.piecewise_cuda_graph
        self._max_piecewise_cuda_graph_tokens_cfg = config.max_piecewise_cuda_graph_tokens
        # Recurrent-state (GDN/Mamba) prefix-cache granularity, in tokens.
        # Only meaningful for hybrid models with prefix caching on.
        self.ssm_snapshot_stride_tokens = config.ssm_snapshot_stride_tokens
        self.tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast] = (
            AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        )
        # DeepSeek-V3.2 ships no usable chat_template; it bundles the official
        # message encoder at ``<model_path>/encoding/encoding_dsv32.py``. Flag it
        # so ``encode`` renders the reference DSML prompt (thinking gating, tool
        # calls) instead of a hand-written Jinja template. We only store a bool
        # (the loaded encoder is a module object and is NOT picklable -- the
        # runner is pickled to spawn TP workers); the encoder itself is
        # lazy-loaded per process inside ``encode`` via a module-level cache.
        architecture = getattr(self.model_loader, "architecture", None)
        self._deepseek_encoder_variant = {
            "DeepseekV32ForCausalLM": "dsv32",
            "DeepseekV4ForCausalLM": "dsv4",
        }.get(architecture)
        self._use_dsv32_encoder = self._deepseek_encoder_variant == "dsv32"
        self.maxp = config.maxp
        self.maxd = config.maxd
        self.minp = config.minp
        self.iterp = config.iterp
        # Adaptive KV-cache admission control (see Scheduler). ``init`` is the
        # starting/relaxed-ceiling fraction of remaining output we reserve for
        # running decodes; ``min`` is the floor the ratio decays toward when
        # the system is stable.
        self.init_new_token_ratio = config.init_new_token_ratio
        self.min_new_token_ratio = config.min_new_token_ratio
        self.schedule_method = config.schedule_method
        self.sampler = Sampler(self.tokenizer)
        # Per-batch-row generation logprobs from the most recent ``step_once``
        # (non-overlap path); consumed by the worker and carried alongside the
        # sampled tokens (incl. over the token socket under PP>1). ``None`` when
        # the last batch requested no logprobs.
        self._last_logprobs = None
        # Prompt logprobs per request slot: lists still filling across
        # prefill chunks, and completed lists not yet claimed (by the first
        # stage's collect, or the PP output rank's sidecar). The plan asks
        # for a prompt's logprobs only until the engine core received them,
        # so a prompt recomputed after a preemption computes none. Both
        # dropped in ``free_follower_state``.
        self._prompt_logprobs: Dict[int, list] = {}
        self._prompt_logprobs_ready: Dict[int, list] = {}

        self.use_mm = self.model_loader.use_mm
        self.use_mla = self.model_loader.use_mla
        self.attention_backend = (config.attention_backend or "flashinfer").lower()
        self.vision_attention_backend = (config.vision_attention_backend or "auto").lower()
        if self.attention_backend not in ("auto",) + QKV_ATTENTION_BACKENDS:
            raise ValueError(
                f"attention_backend must be one of {('auto',) + QKV_ATTENTION_BACKENDS}, "
                f"got {self.attention_backend!r}."
            )
        self.hidden_size = self.model_loader.hidden_size
        # Kimi-K2.5 is multimodal but its DeepSeek-V3 language backbone uses
        # ordinary 1-D RoPE, NOT the 3-D mrope that the Qwen-VL family uses.
        # ``uses_mrope`` gates the 3-row position machinery so Kimi flows
        # through the multimodal *embedding-merge* path while keeping plain
        # 1-D positions.
        self.is_kimi_mm = (
            self.model_loader.architecture == "KimiK25ForConditionalGeneration"
        )
        self.uses_mrope = self.use_mm and not self.is_kimi_mm

        # Backend names are syntax-checked here in the parent process. Their
        # hardware/import compatibility is resolved once per worker by
        # ``verify_config`` after that worker selects its CUDA device.
        self.mla_decode_backend = (config.mla_decode_backend or "fa4").lower()
        if self.mla_decode_backend not in MLA_DECODE_BACKENDS:
            raise ValueError(
                "mla_decode_backend must be 'fa4', 'flashmla', or 'triton', "
                f"got {self.mla_decode_backend!r}."
            )
        # MLA latent KV cache precision (DeepSeek Sparse Attention). "bf16"
        # (default) = full-precision latent cache + dense decode; "fp8" = native
        # FP8-packed cache driving FlashMLA sparse decode on SM90.
        self.mla_cache_dtype = (config.mla_cache_dtype or "bf16").lower()
        if self.mla_cache_dtype not in ("bf16", "fp8"):
            raise ValueError(
                f"mla_cache_dtype must be 'bf16' or 'fp8', got {self.mla_cache_dtype!r}."
            )
        # Recurrent-state cache precision for hybrid linear-attention models.
        # "auto" honours the checkpoint's ``mamba_ssm_dtype`` recommendation
        # when present (Qwen3.5 requires float32), otherwise it falls back to
        # the activation dtype. Explicit CLI values override that recommendation.
        self.mamba_ssm_cache_dtype = (config.mamba_ssm_cache_dtype or "auto").lower()
        if self.mamba_ssm_cache_dtype not in ("auto", "bfloat16", "float16", "float32"):
            raise ValueError(
                "mamba_ssm_cache_dtype must be 'auto', 'bfloat16', 'float16' or "
                f"'float32', got {self.mamba_ssm_cache_dtype!r}."
            )
        self.model_loader.config.mamba_ssm_cache_dtype = self.mamba_ssm_cache_dtype
        self.model_loader.config.ple_cpu_offload = bool(config.ple_cpu_offload)
        self.kv_cache_dtype = (config.kv_cache_dtype or "auto").lower()
        if self.kv_cache_dtype not in ("auto", "fp8"):
            raise ValueError(
                f"kv_cache_dtype must be 'auto' or 'fp8', got {self.kv_cache_dtype!r}."
            )
        self.model_loader.config.kv_cache_dtype = self.kv_cache_dtype
        # Stamp the resolved preference + final page size onto the model config
        # so ``MLAAttention`` can pick them up at construction time.
        self.model_loader.config.mla_decode_backend = (
            self.mla_decode_backend if self.use_mla else None
        )
        self.model_loader.config.attention_backend = self.attention_backend
        self.model_loader.config.page_size = self.page_size
        # MTP (multi-token prediction) config. ``mtp_enabled=None`` auto-detects:
        # enable iff the checkpoint declares nextn-predict layers. Stamped onto
        # the model config so the model builder (e.g. DeepseekV32ForCausalLM,
        # Qwen3_5ForCausalLM) constructs the MTP head from config instead of an
        # env var. ``speculative_num_draft_tokens`` is the draft-chain length.
        #
        # Two config conventions are supported:
        #   * DeepSeek V3/V3.2, GLM-MoE-DSA: top-level ``num_nextn_predict_layers``.
        #   * Qwen3.5 (hybrid GDN): ``text_config.mtp_num_hidden_layers`` (the
        #     multimodal wrapper nests the text config; the MTP head is a single
        #     full-attention block shipped under ``mtp.*``).
        _cfg = self.model_loader.config
        _text_cfg = getattr(_cfg, "text_config", None) or _cfg
        _num_nextn = (
            getattr(_cfg, "num_nextn_predict_layers", 0)
            or getattr(_text_cfg, "mtp_num_hidden_layers", 0)
            or 0
        )
        resolved_mtp_enabled = config.resolve_mtp_enabled(
            self.model_loader.architecture, _num_nextn
        )
        self.speculative_num_draft_tokens = config.resolve_num_draft_tokens(
            "dspark" if self.dspark_enabled else "mtp" if resolved_mtp_enabled else "none"
        )
        self._mtp_max_batch_cfg = config.mtp_max_batch
        self.model_loader.config.mtp_enabled = resolved_mtp_enabled
        # Nested text config (Qwen3.5-VL wrapper) reads ``mtp_enabled`` off its
        # own config object, so mirror the flag there too.
        if _text_cfg is not _cfg:
            _text_cfg.mtp_enabled = resolved_mtp_enabled
        propagate_serving_config(self.model_loader.config)

        # Kimi-K2.5 ships a bespoke processor (``KimiK25Processor``) whose API
        # and outputs diverge from the Qwen-VL ``AutoProcessor`` contract:
        # output keys are ``pixel_values``/``grid_thws`` (not
        # ``image_grid_thw``), no separate ``image_processor``/
        # ``video_processor`` split, and the chat template emits a single
        # ``<|media_pad|>`` per image that must be expanded downstream.
        if self.use_mm and self.is_kimi_mm:
            self.processor = AutoProcessor.from_pretrained(
                self.model_path, trust_remote_code=True, use_fast=True
            )
            self.image_processor = None
            self.video_processor = None
        elif self.use_mm:
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                use_fast=True,
                trust_remote_code=self.model_loader.remote_processor,
            )
            self.image_processor = self.processor.image_processor
            self.video_processor = self.processor.video_processor
            apply_mm_processor_pixels(
                self.image_processor,
                self.video_processor,
                min_pixels=config.mm_processor_min_pixels,
                max_pixels=config.mm_processor_max_pixels,
            )

        # lazy init
        self.model: torch.nn.Module = None
        self.memory_manager: MemoryManager = None
        self.input_data: InputData = None
        self.input_hidden_states: torch.Tensor = None
        self.input_residual: torch.Tensor = None
        self.output_hidden_states: torch.Tensor = None
        self.output_residual: torch.Tensor = None

        # ``(seq_id, mrope delta)`` learned since the worker last handed them
        # to the engine core, which stages each request's delta in its rows.

        self._init_disagg_state()


        # cuda graph
        self.disable_cuda_graph = config.disable_cuda_graph
        # ``max_cuda_graph_bs`` cannot exceed *either* of two runtime bounds:
        #
        #   * ``maxd`` — the decode batch is hard-capped at ``maxd`` (scheduler)
        #     and several device buffers (``InputData.block_table``,
        #     ``slot_mapping``, SSM metadata, ...) are sized at ``maxd``
        #     rows.
        #   * ``max_num_batched_tokens`` — a captured decode graph of ``B``
        #     sequences writes ``B`` token-rows into the shared activation
        #     buffers (``input_hidden_states`` / ``residual`` / PP recv), which
        #     are sized to ``max_num_batched_tokens``. Under ``chunked_prefill``
        #     / ``split_pd`` that equals ``maxp``, so a small ``--maxp`` would
        #     overflow those buffers *during capture*.
        #
        # A real forward never batches more than ``max_num_batched_tokens``
        # tokens (decode eats into the same per-tick budget as prefill), so
        # buckets above that bound are never replayed anyway. Clamp to the
        # tighter of the two so users can keep the ``--max-cuda-graph-bs``
        # default without manually matching ``maxd`` / ``maxp``.
        cuda_graph_cap = min(config.maxd, self.max_num_batched_tokens)
        max_cuda_graph_bs = config.max_cuda_graph_bs
        if not self.disable_cuda_graph and max_cuda_graph_bs > cuda_graph_cap:
            logger.warning(
                f"max_cuda_graph_bs={max_cuda_graph_bs} exceeds the runtime "
                f"decode-batch bound min(maxd={config.maxd}, "
                f"max_num_batched_tokens={self.max_num_batched_tokens})="
                f"{cuda_graph_cap}; clamping to {cuda_graph_cap}."
            )
            max_cuda_graph_bs = cuda_graph_cap
        self.max_cuda_graph_bs = max_cuda_graph_bs
        self.size_to_graph: Dict[int, torch.cuda.CUDAGraph] = dict()
        # Use power-of-two bucket sizes to reduce the number of captured graphs.
        # At runtime the actual batch is padded up to the nearest bucket.
        self.capture_sizes = self._build_capture_sizes(self.max_cuda_graph_bs)

        self.model_max_length = self.resolve_model_max_length(config.model_max_length)
        # Models size static tables and CUDA-graph-safe static bounds from the
        # config (RoPE tables, worst-case candidate counts). The serving length
        # is the *resolved* runtime limit, which is routinely orders of
        # magnitude below the checkpoint's advertised
        # ``max_position_embeddings`` -- DeepSeek-V4 advertises 1M. Publish it
        # on the config so a model never has to guess.
        self.model_loader.config.model_max_length = self.model_max_length
        _text_config = getattr(self.model_loader.config, "text_config", None)
        if _text_config is not None:
            _text_config.model_max_length = self.model_max_length

        # ``InputData``'s per-token buffers are sized ``model_max_length`` (the
        # longest single sequence), but a prefill batch may carry
        # ``max_num_batched_tokens`` (= ``maxp``) tokens. With ``maxp >
        # model_max_length`` the profile run's full-size dummy prefill would
        # overflow those buffers and die deep inside ``copy_to_input_buffer``
        # with a bare shape mismatch. Clamp + say so instead: a prefill batch
        # can never usefully exceed one sequence's max length, since chunked
        # prefill already splits longer prompts.
        if self.max_num_batched_tokens > self.model_max_length:
            logger.warning(
                f"maxp/max_num_batched_tokens={self.max_num_batched_tokens} "
                f"exceeds model_max_length={self.model_max_length}; clamping to "
                f"{self.model_max_length} (the input buffers are sized to one "
                f"sequence's max length). Raise --model-max-length if you want a "
                f"larger prefill batch."
            )
            self.max_num_batched_tokens = self.model_max_length
            # Keep the loader + the config it already stamped in sync: models
            # size workspaces from ``config.max_num_batched_tokens``.
            self.model_loader.max_num_batched_tokens = self.max_num_batched_tokens
            if getattr(self.model_loader, "config", None) is not None:
                self.model_loader.config.max_num_batched_tokens = (
                    self.max_num_batched_tokens
                )

        self.config.validate_speculative_token_budget(
            self.max_num_batched_tokens, self.max_running_seqs,
            backend="dspark" if self.dspark_enabled else "mtp" if resolved_mtp_enabled else "none",
        )

    def resolve_model_max_length(self, model_max_length):
        if model_max_length is None:
            if self.tokenizer.model_max_length != VERY_LARGE_INTEGER:
                model_max_length = self.tokenizer.model_max_length
            if self.model_loader.generation_config.max_length != 20:
                model_max_length = self.model_loader.generation_config.max_length
            if model_max_length is None:
                model_max_length = 8192
        logger.info(f"Model max length: {model_max_length}")
        return model_max_length

    def _probe_aiter_attention(self):
        if self.page_size % 16 != 0:
            raise ValueError("AITER attention requires a page size divisible by 16")
        dtype = self.model_loader.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("AITER attention requires FP16 or BF16 activations and KV cache")
        config = self.model_loader.config
        geometry = AttentionLayerBase(
            config.num_attention_heads,
            getattr(config, "num_key_value_heads", None) or config.num_attention_heads,
            config.hidden_size,
            getattr(config, "head_dim", None),
        )
        backend = create_qkv_attention_backend(
            "aiter", self.model_max_length, self.max_running_seqs,
        )
        backend.smoke_test(
            self.page_size, dtype=dtype, num_heads=geometry.num_heads,
            num_kv_heads=geometry.num_kv_heads, head_dim=geometry.head_dim,
        )
        return backend

    def verify_config(self) -> None:
        """Resolve hardware-dependent backend preferences once per worker."""
        requested = self.attention_backend
        if torch.version.hip is not None:
            if requested not in ("auto", "flashinfer", "sdpa", "aiter"):
                raise ValueError("ROCm paged attention requires --attention-backend aiter, sdpa, or auto")
            if self.config.nnodes != 1:
                raise ValueError("ROCm attention currently requires a single node")
            if (
                self.use_mm or self.use_mla or self.model_loader.use_hybrid_state
                or self.speculative_num_draft_tokens or self.dspark_enabled
                or self.model_loader.quantization_config is not None
                or self.kv_cache_dtype != "auto" or self.config.disagg_config is not None
            ):
                raise ValueError("ROCm attention requires non-speculative dense text inference without quantization")
            backend = None
            if requested in ("auto", "aiter"):
                try:
                    backend = self._probe_aiter_attention()
                except Exception as exc:  # startup probe boundary
                    if requested == "aiter":
                        raise
                    logger.warning("AITER attention unavailable (%s), falling back to SDPA", exc)
            if backend is None:
                backend = create_qkv_attention_backend(
                    "sdpa", self.model_max_length, self.max_running_seqs,
                )
            self._validated_qkv_attention_backend = backend
            self.attention_backend = backend.name
            self.model_loader.config.attention_backend = self.attention_backend
            self.model_loader.config.page_size = self.page_size
            propagate_serving_config(self.model_loader.config)
            logger.info("Verified attention backend: %s (ROCm, requested %s)", self.attention_backend, requested)
            return
        if requested in ("aiter", "sdpa"):
            raise ValueError(f"--attention-backend {requested} is currently supported only on ROCm")
        capability = torch.cuda.get_device_capability()

        # Instantiate candidates and launch the FlashInfer/FA3 kernels.
        # Some wheels import successfully but contain no cubin for the current
        # GPU; only a real launch detects that condition.
        preference = {
            "auto": (
                ("fa3", "fa4", "flashinfer")
                if capability[0] == 8
                else ("fa4", "flashinfer", "fa3")
            ),
            "fa4": ("fa4", "flashinfer", "fa3"),
            "flashinfer": ("flashinfer", "fa4", "fa3"),
            "fa3": ("fa3", "fa4", "flashinfer"),
        }[requested]
        backend_errors = {}
        validated_backend = None
        resolved = None
        for candidate in preference:
            if candidate == "flashinfer" and capability[0] == 8:
                backend_errors[candidate] = "TRT-LLM/XQA paged KV is unsupported on SM8x"
                continue
            if candidate == "fa3" and capability[0] not in (8, 9):
                backend_errors[candidate] = "SGL kernel FlashAttention-3 requires SM8x or SM90"
                continue
            if candidate == "fa4" and capability[0] not in (9, 10, 11):
                backend_errors[candidate] = (
                    f"paged KV is unsupported on SM{capability[0]}{capability[1]}"
                )
                continue
            candidate_backend = None
            try:
                candidate_backend = create_qkv_attention_backend(
                    candidate,
                    self.model_max_length,
                    self.max_running_seqs,
                )
                if candidate in ("flashinfer", "fa3"):
                    candidate_backend.smoke_test(self.page_size)
            except Exception as exc:  # noqa: BLE001 - backend probe boundary
                backend_errors[candidate] = str(exc)
                del candidate_backend
                gc.collect()
                torch.cuda.empty_cache()
                continue
            validated_backend = candidate_backend
            resolved = candidate
            break

        if validated_backend is None or resolved is None:
            details = "; ".join(
                f"{name}: {backend_errors.get(name, 'not attempted')}"
                for name in preference
            )
            raise RuntimeError(
                "No runnable paged-QKV attention backend was found "
                f"(requested {requested!r}; {details})"
            )

        self._validated_qkv_attention_backend = validated_backend
        if requested == "auto":
            logger.info(
                "Attention backend 'auto' resolved to %r during startup "
                "kernel validation.",
                resolved,
            )
        elif resolved != requested:
            logger.warning(
                "Attention backend %r failed startup kernel validation (%s); "
                "falling back to %r.",
                requested,
                backend_errors.get(requested),
                resolved,
            )

        self.attention_backend = resolved
        self.model_loader.config.attention_backend = resolved
        if self.use_mm and not self.model_loader.skip_visual:
            self.vision_attention_backend = resolve_vision_attention_backend(
                self.model_loader.config, self.vision_attention_backend,
                self.model_loader.dtype,
            )

        if self.use_mla:
            requested_mla = self.mla_decode_backend
            resolved_mla = requested_mla
            mla_error = None
            if requested_mla == "fa4":
                if capability[0] not in (10, 11):
                    mla_error = (
                        "absorbed MLA is unsupported on "
                        f"SM{capability[0]}{capability[1]}"
                    )
                else:
                    try:
                        from flash_attn.cute import flash_attn_varlen_func  # noqa: F401
                    except Exception as exc:
                        mla_error = str(exc)
                if mla_error is not None:
                    resolved_mla = "triton"
            elif requested_mla == "flashmla":
                try:
                    from sgl_kernel.flash_mla import (  # noqa: F401
                        flash_mla_with_kvcache,
                        get_mla_metadata,
                    )
                except Exception as exc:
                    mla_error = str(exc)
                    resolved_mla = "triton"
                else:
                    flashmla_page_size = 64
                    if self.page_size != flashmla_page_size:
                        logger.info(
                            "MLA FlashMLA decode backend requires page_size=%d; "
                            "overriding page_size %d -> %d.",
                            flashmla_page_size,
                            self.page_size,
                            flashmla_page_size,
                        )
                        self.page_size = flashmla_page_size

            if resolved_mla != requested_mla:
                logger.warning(
                    "MLA decode backend %r is unavailable (%s); resolved "
                    "startup configuration to %r.",
                    requested_mla,
                    mla_error,
                    resolved_mla,
                )
            self.mla_decode_backend = resolved_mla
            self.model_loader.config.mla_decode_backend = resolved_mla

        self.model_loader.config.page_size = self.page_size
        propagate_serving_config(self.model_loader.config)
        logger.info(
            "Verified attention backend: %s (requested %s, compute capability "
            "SM%d%d)",
            resolved,
            requested,
            capability[0],
            capability[1],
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

    @property
    def mtp_max_batch(self) -> int:
        """Batch-size performance gate for MTP; 0 disables the gate."""
        return self._mtp_max_batch

    def init(self, mp_load_progress=None):
        # verify_config rewrites attention_backend when it falls back.
        requested_backend = getattr(self, "attention_backend", None)
        self.verify_config()
        if self.dspark_enabled and (
            self._validated_qkv_attention_backend.name != requested_backend
        ):
            # DSpark runs only on the backend it was configured (and
            # validated) for; a silent fallback would change verify numerics.
            raise RuntimeError(
                f"DSpark requested the {requested_backend} attention backend "
                f"but {self._validated_qkv_attention_backend.name} was bound"
            )
        sleep_mode = getattr(self.config, "sleep_mode", False)
        if sleep_mode:
            SleepAllocator.get(enable_sleep=True)
        # ``gpu_memory_util`` is a share of the memory free before the weights.
        free_before_load = torch.cuda.mem_get_info()[0]
        # Everything allocated while loading (parameters, buffers, derived
        # weight layouts) lands in the releasable ``weights`` pool when sleep
        # mode is on; a no-op context otherwise.
        with sleep_memory_pool(WEIGHTS_TAG):
            self.model = self.model_loader.load_model(mp_load_progress)
            check_vision_attention_backend(self.model, self.vision_attention_backend)
            if self.dspark_enabled:
                self.dspark = load_dspark_draft(
                    self.config.dspark_model_path, self.model, self.model_max_length,
                    speculative_num_draft_tokens=self.speculative_num_draft_tokens,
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
        # MTP speculative decoding: number of draft tokens per step (k). Active
        # only when the model built an MTP head (mtp_enabled + nextn layers).
        if not self.dspark_enabled and getattr(self.model, "mtp", None) is None:
            self.speculative_num_draft_tokens = 0
        # The one authoritative runtime capability flag. The earlier resolved
        # preference only controls whether the loader constructs the MTP head;
        # after loading, availability additionally requires a positive k.
        self.mtp_enabled = bool(
            self.speculative_num_draft_tokens > 0 and getattr(self.model, "mtp", None) is not None
        )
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
        elif self.mtp_enabled:
            self._drafter = MtpHeadDrafter(self)
        if self.config.speculative_backend == "mtp" and not self.mtp_enabled:
            raise ValueError("mtp requires a loaded compatible MTP head")
        if (
            getattr(self.config, "speculative_num_draft_tokens", None) is not None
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
            getattr(self.config, "speculative_num_draft_tokens", None), count, count + 1,
        )
        # Models may opt out of monolithic decode graphs while individual
        # components are still being made graph-safe.  Keep this capability on
        # the model rather than architecture-switching in the runner: new model
        # adapters get the common graph path by default, and an adapter can
        # remove the opt-out once capture *and real-data replay* are verified.
        # ``--disable-cuda-graph`` remains the user-facing global override.
        backend = self._validated_qkv_attention_backend
        attention_supports_decode_graph = backend is None or backend.supports_decode_graph
        if not self.disable_cuda_graph and not attention_supports_decode_graph:
            logger.info(
                "Attention backend %s uses eager decode", backend.name,
            )
        self._full_cuda_graph_on = bool(
            attention_supports_decode_graph
            and self.speculative_backend.capabilities.cuda_graph
            and not self.disable_cuda_graph
            and getattr(self.model, "supports_full_cuda_graph", True)
        )
        if not self.disable_cuda_graph and attention_supports_decode_graph and not self._full_cuda_graph_on:
            logger.warning(
                "%s does not yet support decode FULL CUDA graph replay; "
                "FULL graphs are disabled (piecewise graphs remain available).",
                type(self.model).__name__,
            )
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
            gpu_memory_util=self.gpu_memory_util,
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
            mla_cache_fp8=(self.mla_cache_dtype == "fp8"),
            # Recurrent-state prefix-cache granularity (tokens), rounded to
            # whole pages for the engine core.
            ssm_snapshot_stride_tokens=self.ssm_snapshot_stride_tokens,
            # Extra GDN checkpoint entries beyond rolling state. DSpark uses
            # the shared proposal count without enabling an MTP head.
            speculative_num_draft_tokens=(
                self.speculative_num_draft_tokens if (self.dspark_enabled or (ssm_cache_config is not None and self.mtp_enabled))
                else 0
            ),
        )
        self.memory_manager.requires_mrope_buffer = getattr(self.model, "requires_mrope_buffer", False)
        if self.gpu_memory_util is not None:
            # Default (None): no share is set aside; the measured runtime
            # headroom alone bounds the cache.
            self.memory_manager.keep_free = int(free_before_load * (1 - self.gpu_memory_util))
        self.input_data = InputData(
            max_running_seqs=self.max_running_seqs,
            max_seq_length=self.model_max_length,
            memory_manager=self.memory_manager,
            use_buffer=True,
        )
        # Detect actual QKV MHA/GQA layers instead of treating MLA and QKV
        # attention as model-wide mutually-exclusive modes. The runner owns the
        # shared backend; each QKV attention layer gets an
        # explicit reference, while InputData carries only per-forward metadata.
        self.qkv_attention_backend = None
        qkv_attention_layers = find_qkv_attention_layers(self.model)
        if qkv_attention_layers:
            self.qkv_attention_backend = getattr(
                self, "_validated_qkv_attention_backend", None
            )
            if self.qkv_attention_backend is None:
                self.qkv_attention_backend = create_qkv_attention_backend(
                    self.attention_backend,
                    self.model_max_length,
                    self.max_running_seqs,
                )
            num_bound_attention_layers = bind_qkv_attention_backend(
                qkv_attention_layers, self.qkv_attention_backend
            )
            logger.info(
                "Bound QKV attention backend %s to %d MHA/GQA/MQA layers",
                self.qkv_attention_backend.name,
                num_bound_attention_layers,
            )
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
        # MTP-head draft CUDA graphs (``MtpHeadDrafter.capture_graphs``). Gated
        # on MTP active + graphs enabled; DP-attention is excluded until its
        # phase counts are coordinated. Works for both MLA (DeepSeek) and
        # non-MLA (Qwen3.5 GDN): the draft step captures ``mtp.forward`` (a
        # single decoder layer, no dynamic ops / host sync).
        self._mtp_draft_graph = (
            self.speculative_backend.capabilities.cuda_graph
            and isinstance(self._drafter, MtpHeadDrafter)
            and not is_dp_attn()
            and not self.disable_cuda_graph
        )
        self._mtp_penalties = None
        # MTP verify CUDA graph: capture the full target verify forward (over the
        # uniform 1+k query per decode seq) per bucket at init and replay it. The
        # verify forward is 99% of MTP step time and is pure eager per-layer launch
        # overhead (~250ms, ~constant vs batch size), so graphing it is the main
        # speedup lever. Requires the fp8 decode-sparse verify kernel (graph-safe).
        self._mtp_verify_graph = (
            self.speculative_backend.capabilities.cuda_graph
            and self.mtp_enabled
            and not is_dp_attn()
            and not self.disable_cuda_graph
            and getattr(self.model, "supports_mtp_verify_cuda_graph", True)
            # Works for MLA (DeepSeek fp8 decode-sparse kernel) and non-MLA
            # (Qwen3.5 GDN): the verify forward reads only static input buffers
            # (incl. the 2D SSM block table + num_accepted static buffers filled
            # by copy_to_input_buffer), so it is graph-capturable for both.
        )
        self._verify_size_to_graph: Dict[int, torch.cuda.CUDAGraph] = {}
        self._verify_prefix_size_to_graph: Dict[int, torch.cuda.CUDAGraph] = {}
        self._verify_prefix_budget = 0
        # Fused MTP is the only MTP execution mode: one target forward (verify)
        # per step. Every target forward that samples a seq's next token also
        # keeps the hidden state that predicted it; that hidden seeds the next
        # draft. ``_mtp_seeds`` keeps it per engine-core request slot, with the
        # context ``ctx`` whose single uncached token it predicts.
        # Piecewise graphs split a dynamic forward at model-declared
        # Attention/SSM boundaries. ``auto`` (None) preserves the historical
        # behavior by enabling them only for MTP mixed forwards; explicit True
        # promotes the same runner to ordinary prefill and mixed batches.
        # PP and DP need a coordinated cross-rank segment protocol, so they
        # remain eager until that protocol exists.
        piecewise_requested = (
            self.mtp_enabled
            if self._piecewise_cuda_graph_cfg is None
            else bool(self._piecewise_cuda_graph_cfg)
        )
        piecewise_model_supported = any(
            getattr(module, "supports_piecewise_cuda_graph", False)
            for module in self.model.modules()
        ) and getattr(self.model, "supports_piecewise_cuda_graph", True)
        self._piecewise_cuda_graph_on = (
            piecewise_requested
            and piecewise_model_supported
            and not self.disable_cuda_graph
            and not is_dp_attn()
            and is_first_pp_rank()
            and is_last_pp_rank()
        )
        self._piecewise_generic_on = (
            self._piecewise_cuda_graph_on and self._piecewise_cuda_graph_cfg is True
        )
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
        from gllm.layers.ops.fla._sgl_compat import set_piecewise_cuda_graph_enabled

        set_piecewise_cuda_graph_enabled(self._piecewise_cuda_graph_on)
        self._piecewise_runner = None
        if self._piecewise_cuda_graph_on:
            piecewise_capture_limit = self.max_num_batched_tokens
            if self._max_piecewise_cuda_graph_tokens_cfg is not None:
                configured_limit = int(self._max_piecewise_cuda_graph_tokens_cfg)
                if configured_limit <= 0:
                    raise ValueError(
                        "max_piecewise_cuda_graph_tokens must be positive, got "
                        f"{configured_limit}"
                    )
                piecewise_capture_limit = min(piecewise_capture_limit, configured_limit)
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
                ("auto-mtp" if self._piecewise_cuda_graph_cfg is None else "generic"),
                piecewise_capture_limit,
                piecewise_capture_sizes,
            )
        self._mtp_seeds = DraftSeeds(
            self.max_running_seqs, self.output_hidden_states.device,
            self.output_hidden_states.shape[-1] if self.mtp_enabled else 0,
            self.output_hidden_states.dtype,
        )
        # Set only while the worker launches a greedy MTP step.  The accept
        # path publishes its fixed-width result into this GPU/pinned-host ring
        # instead of synchronizing on ``Tensor.cpu()`` in the launch call.
        self._mtp_async_state: Optional[MtpAsyncBatchState] = None
        self._mtp_async_publish = False
        # One-shot warning for unsupported visual KV refresh (e.g. a last PP
        # stage without the encoder's features). Qwen's local encoder supplies
        # shifted visual rows, including prefill chunk-boundary lookahead.
        self._mtp_kv_sync_mm_warned = False
        # Batch-adaptive MTP gate. Speculating multiplies the per-step target
        # work by ``1+k``; it wins only
        # while the decode batch leaves the GPU under-utilized. Past the crossover
        # a plain 1-token step is strictly faster, so skip MTP for that step.
        # The plain step records fresh draft seeds, so MTP resumes directly.
        # ``0`` disables the performance gate (always speculate when capacity and
        # execution mode permit it).
        self._mtp_max_batch = int(getattr(self, "_mtp_max_batch_cfg", 0) or 0)
        self._mtp_spec_decision = None
        if self.mtp_enabled and is_dp_attn() and get_local_rank() == 0:
            logger.warning(
                "MTP speculative decoding is disabled under DP-attention: "
                "draft/verify collective shapes are not yet "
                "coordinated across DP replicas; using plain decode."
            )
        if self.mtp_enabled and self._mtp_max_batch > 0:
            logger.info(
                f"MTP batch gate: speculating only while the decode batch is "
                f"<= {self._mtp_max_batch} seqs; larger batches take a plain "
                f"decode step."
            )
        # GPU-native MTP input prep (see ``python/speculative/gpu_prep.py``). It replaces
        # the per-step Python rebuild of the
        # draft / verify input arrays with persistent pinned staging + a few
        # vectorized CUDA ops writing straight into the static graph buffers.
        self._mtp_gpu_prep = None
        if self.mtp_enabled:
            self._mtp_gpu_prep = MtpGpuPrep(
                max_bs=max(self.max_running_seqs, 1),
                page_tables=self.input_data.page_tables,
                bt_width=(1 + self.speculative_num_draft_tokens if self.memory_manager.use_ssm_cache else 0),
                page_size=self.page_size,
                uses_mrope=self.uses_mrope,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
        # MTP rejection sampling: make MTP distribution-lossless under
        # temperature/top-p instead of greedy-only. Activated per-batch by
        # RUNTIME DETECTION of any non-greedy seq -- NOT an env flag: a greedy
        # batch takes the argmax fast path, a batch with any sampling seq takes
        # the lossless rejection path. ``_mtp_can_sample`` just means "MTP is
        # active" and gates allocating/capturing the sampled-draft buffers +
        # graphs at init (any request may sample, so they must always be ready).
        # TP consistency of the stochastic draws is handled by ``_mtp_rng``
        # (TP-synced per-step
        # seed) + broadcasting drawn tokens, since independent per-rank sampling
        # would otherwise diverge the KV caches.
        self._mtp_can_sample = self.mtp_enabled
        self._mtp_rng = None  # lazily built on the compute device
        self._mtp_step = 0
        # Device-side counter of sparse-top-k tie overflows (see
        # ``_mtp_sparse_probs``); read + reported at the 1 Hz metrics log so the
        # hot path never syncs on it.
        self._mtp_tie_overflow = torch.zeros((), dtype=torch.int64, device="cuda")
        # The overflow counter is relevant only to rejection sampling. Greedy
        # MTP must never read this CUDA scalar from the periodic metrics path:
        # ``int(cuda_tensor)`` synchronizes the whole producer stream.
        self._mtp_sampling_seen = False
        # Persistent staging for the ragged prefill suffix of a mixed MTP
        # target. These replace per-forward ``torch.as_tensor(list,
        # device="cuda")`` calls, whose pageable H2D copies introduce a hidden
        # cudaStreamSynchronize even for one-element lists.
        mixed_cap = max(self.max_running_seqs, 1)
        mixed_device = torch.device("cuda", torch.cuda.current_device())
        # Persistent pinned/device staging avoids per-step allocation and
        # pageable transfers across draft, verify, and head-KV maintenance.
        self._mtp_staging = MtpStagingBuffers(
            capacity=mixed_cap,
            max_tokens=self.max_num_batched_tokens,
            hidden_size=self.output_hidden_states.shape[-1],
            hidden_dtype=self.output_hidden_states.dtype,
            device=mixed_device,
        )
        # Bumped once per ``_mtp_decode`` so the GPU prep can memoize its
        # per-step staging across the draft and verify phases.
        self._mtp_prep_epoch = 0
        # The arena reserves its whole address range but maps only the pages
        # the warmup forwards touch; the rest is mapped once their peak is
        # known (``finalize_auto_capacity``).
        _, (_, prefill_ids) = self.create_dummy_prefill_seqs(self.max_num_batched_tokens)
        warmup_pages = 1 + sum(-(-len(ids) // self.page_size) for ids in prefill_ids)
        if self._full_cuda_graph_on:
            warmup_pages = max(warmup_pages, max(self.capture_sizes, default=0))
        self.memory_manager.init(reserve_dummy_page=True, warmup_kv_pages=warmup_pages)
        lookahead = self.speculative_num_draft_tokens if self.mtp_enabled else 0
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
        if self.use_mm and is_first_pp_rank() and self.config.disagg_config is None:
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
        self.memory_manager.validate_model_max_length(self.model_max_length, mtp_lookahead=lookahead)

    def _kv_cache_torch_dtype(self) -> Optional[torch.dtype]:
        """The K/V bank dtype ``--kv-cache-dtype`` asks for (``None``: the
        activation dtype)."""
        if self.kv_cache_dtype == "auto":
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

    def prepare_input_embeddings(self, hidden_states=None):
        if hidden_states is not None:
            assert is_first_pp_rank()
            self.input_hidden_states[: hidden_states.shape[0]] = hidden_states
            self.input_data.embedding_size = hidden_states.shape[0]

    def prepare_input(
        self, seqs: List[GenerationSequence] = None, input_data: InputData = None,
        *, rows=None, num_decodes: Optional[int] = None, num_mtp_verify_rows: int = 0,
        layout=None,
    ):
        """Stage ``seqs`` over ``rows`` (see :meth:`InputData.stage_sequences`
        for the rows, partition and row ``layout``) or install a prebuilt
        input."""
        # Prebuilt inputs already carry their own rows and partition.
        if input_data is not None and (
            rows is not None or num_decodes is not None or num_mtp_verify_rows
            or layout is not None
        ):
            raise ValueError("prebuilt input already owns its decode partition")
        if input_data is not None:
            self.input_data.set_input_from_prebuilt(input_data)
        else:
            assert seqs is not None
            self.input_data.stage_and_set_input(
                seqs, rows, num_decodes=num_decodes or 0,
                num_mtp_verify_rows=num_mtp_verify_rows, layout=layout,
            )
        if self.use_mm and is_first_pp_rank():
            # Verify rows embed and position like decode rows.
            input_embeddings, mrope_positions = self.mm_prepare_inputs(
                self.input_data.seqs, num_decodes=self.input_data.num_decode_rows(),
                rows=self.input_data.staged_rows(),
            )
            # Kimi keeps the plain 1-D positions set by ``stage_and_set_input``
            # above; only the Qwen-VL family overrides with 3-D mrope.
            if self.uses_mrope:
                self.input_data.set_mrope_position(mrope_positions)
            self.prepare_input_embeddings(input_embeddings)

    def create_dummy_seqs(self, size):
        """``(seqs, rows)`` of ``size`` dummy 1-token decode rows (graph
        capture / bucket padding): one cached token, token id 2.

        Host staging puts every row on the page table's dummy row, so its
        dummy KV goes to the reserved ``dummy_page``, as ``pad_for_cuda_graph``
        does for the decode-graph padding. Any other page is unsafe: at
        runtime it belongs to a live sequence, and at init it is an
        unallocated page of the shared cache arena, whose frames other caches
        (such as SSM state) may own.
        """
        seqs = [
            GenerationSequence(idx, [1, 2], [], output_len=1) for idx in range(size)
        ]
        return seqs, ([1] * size, [[2]] * size)

    def create_dummy_prefill_seqs(self, total_tokens):
        """``(seqs, rows)`` of a dummy *prefill* batch totalling
        ``total_tokens`` tokens.

        The largest single forward the engine can issue is a full prefill of
        ``max_num_batched_tokens`` tokens (the input buffers are sized to
        exactly this), so this is the batch shape that drives peak activation
        memory. Profiling with it lets :meth:`profile_run` size the KV cache
        from what is *actually* left after the worst-case forward.

        This matters most under DP-attention + EP: the MoE ``dp_gather`` runs
        the experts over ``dp_size x local_tokens``, so a decode-shaped dummy
        (1 token/seq, ``max_running_seqs`` seqs) under-measures the MoE
        activation by roughly ``max_num_batched_tokens / max_running_seqs``.
        The profiler then over-reserves KV and the first real prefill OOMs.

        Attention is skipped during profiling (the KV segment is only built in
        ``MemoryManager.init`` afterwards -- see ``QKVAttention.forward`` /
        ``MLAAttention.forward``), so the rows' page-table and slot indices
        never dereference a real cache.
        """
        total_tokens = max(1, int(total_tokens))
        # Cap each dummy sequence at the context window so RoPE positions stay
        # valid; tile as many as needed (peak activation depends on the *total*
        # token count, not how it is split across sequences).
        per_seq = max(1, min(total_tokens, self.model_max_length))
        seqs, ids = [], []
        remaining = total_tokens
        while remaining > 0:
            length = min(per_seq, remaining)
            seqs.append(GenerationSequence(len(seqs), [1] * length, [], output_len=1))
            ids.append([1] * length)
            remaining -= length
        return seqs, ([0] * len(seqs), ids)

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
        :meth:`create_dummy_prefill_seqs`) -- the largest single forward the
        engine can issue -- so the memory profile captures true peak activation
        (including the DP+EP ``dp_gather`` amplification) before the KV cache is
        sized from the remainder.

        Used both for startup memory profiling (``stream=None``, runs on the
        current stream) and as the pre-capture warmup in :meth:`capture_graph`
        (``stream`` set to the capture stream so cuBLAS allocates its per-stream
        workspace there *before* graph capture begins; the run is synchronized
        on return so all that lazy init has completed).
        """
        self.input_data.stage_and_set_input(
            *self.create_dummy_prefill_seqs(self.max_num_batched_tokens))
        num_cal_tokens = self.input_data.tokens_cpu.shape[0]
        if self.uses_mrope:
            self.input_data.set_mrope_position(
                torch.zeros((3, num_cal_tokens), device="cpu")
            )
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
                self.model(
                    self.input_data,
                    self.input_hidden_states[:num_cal_tokens],
                    self.input_residual[:num_cal_tokens],
                )
        self.input_data.full_width_selection = False
        # Wait for the dummy forward to finish before returning so all lazy
        # init has completed (required by the capture-stream warmup) and the
        # startup memory profile reflects the real peak.
        if stream is not None:
            stream.synchronize()
        else:
            torch.cuda.synchronize()

    @torch.inference_mode()
    def forward(self, *, for_decode_graph: bool = False):
        self._prepare_attention_metadata(self.input_data, for_decode_graph=for_decode_graph)
        num_cal_tokens = self.input_data.tokens_cpu.shape[0]
        if is_first_pp_rank() and self.use_mm:
            # See ``_fixup_vl_decode_embeddings`` for why this is required
            # without overlap scheduling.
            self._fixup_vl_decode_embeddings()
            output = self.model(
                self.input_data,
                (
                    self.input_hidden_states[: self.input_data.embedding_size]
                    if self.input_data.embedding_size > 0
                    else None
                ),
            )
        elif is_first_pp_rank():
            output = self.model(self.input_data)
        else:
            output = self.model(
                self.input_data,
                self.input_hidden_states[:num_cal_tokens],
                self.input_residual[:num_cal_tokens],
            )
        if isinstance(output, tuple):
            assert len(output) == 2
            (
                self.output_hidden_states[:num_cal_tokens],
                self.output_residual[:num_cal_tokens],
            ) = output
        else:
            assert isinstance(output, torch.Tensor)
            self.output_hidden_states[:num_cal_tokens] = output

    def _prepare_attention_metadata(
        self, input_data: InputData, *, for_decode_graph: bool = False
    ) -> None:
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
                plan.prepare_attention(backend, input_data, for_decode_graph=for_decode_graph)
            if sparse_backend is not None and plan is not None:
                # Sparse layers fall back to unshared per-layer work when a
                # forward has no plan or its device inputs are still deferred.
                if plan.device_buffers_ready:
                    plan.prepare_sparse_attention(sparse_backend, input_data)
                else:
                    plan.sparse_attention_metadata = None

    def check_decode_batch(self):
        return self.input_data.num_prefills == 0

    @staticmethod
    def _build_logprob_rows(tops, logprobs):
        """Materialize per-batch-row generation logprobs as a Python list.

        ``logprobs`` is the GPU tuple from ``Sampler.compute_logprobs``
        (``sampled`` ``[B]``, ``top_vals`` ``[B, k]``, ``top_ids`` ``[B, k]``)
        and ``tops`` each row's top-token count from the plan (-1: none).
        Returns a list in batch order: ``None`` for rows without logprobs,
        else ``(sampled, top_ids, top_vals)`` sliced to the row's own count.
        """
        sampled, top_vals, top_ids = logprobs
        sampled = sampled.cpu().tolist()
        top_vals = top_vals.cpu().tolist()
        top_ids = top_ids.cpu().tolist()
        rows = []
        for i, k in enumerate(tops):
            if k < 0:
                rows.append(None)
                continue
            rows.append((sampled[i], top_ids[i][:k], top_vals[i][:k]))
        return rows

    def _compute_prompt_logprobs(self, seqs, hidden_states):
        """Accumulate prompt-token logprobs for prefilling seqs (pp_size==1).

        For each seq requesting ``prompt_logprobs`` that is still in prefill,
        run the LM head over this chunk's positions, then record the logprob of
        the *actual* next prompt token at each position (plus top-k). Handles
        chunked prefill by filling only the positions this chunk covers;
        prefix-cache-skipped positions stay ``None``. The targets come from
        the staged rows: a chunk's own input ids, then the plan's next prompt
        token after a chunk that stops short; a record supplies only its
        ``raw_prompt_len`` and settings.

        Runs on both PP=1 and the PP>1 output-rank follower. A completed list
        waits in ``self._prompt_logprobs_ready`` until claimed through
        :meth:`take_prompt_logprobs`: by the collect of the step under PP=1,
        or by the output rank's sidecar to the first stage under PP>1.

        TP>1: ``logits_from_hidden`` -> ``ParallelLMHead`` issues a
        ``tensor_model_parallel_all_gather``, so this MUST be invoked on *every*
        TP rank of the (last-PP) stage, not just the output rank, or it
        deadlocks. That is safe because every TP rank of the stage holds
        identical seqs (real ``GenerationSequence`` for PP=1, identical ``FollowerSeq``
        mirrors for PP>1), identical ``hidden_states`` and ``query_start_loc``:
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
            prompt_len = seq.raw_prompt_len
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

    @torch.inference_mode()
    def step_once(self, dp_padded_size: Optional[int] = None):
        num_cal_tokens = self.input_data.tokens_cpu.shape[0]
        # Fused MTP path: every seq's uncached token already has a draft seed
        # (recorded by whichever target forward sampled it), so the step goes
        # straight to draft/verify. Anything else runs the ordinary forward
        # below, which records the seeds for the next step. The engine core
        # never speculates a step that reports logprobs.
        if (
            self.mtp_enabled
            and dp_padded_size is None
            and not is_dp_attn()
            and is_last_pp_rank()
            and self.input_data.num_prefills == 0
            and self.input_data.num_decodes > 0
            and self.mtp_speculate_batch(self.input_data.num_decodes)
            and self.check_decode_batch()
        ):
            seqs = self.input_data.seqs[: self.input_data.num_decodes]
            if seqs:
                x1, hidden = self._mtp_step_inputs(seqs, self._mtp_async_publish)
                # Fused bypasses the sampler/logprobs block below. x1 is the
                # already-emitted uncached token; ``_mtp_decode`` emits the
                # accepted drafts plus the new bonus.
                self._last_logprobs = None
                return self._mtp_decode(hidden, x1)
        if dp_padded_size is not None:
            # DP+EP CUDA-graph decode: every group pads to the *same*
            # group-wide bucket (chosen by the driver via ``dp_select_bucket``)
            # so the captured global ``dp_size * bucket`` MoE batch matches.
            num_real_tokens = self.input_data.pad_for_cuda_graph(dp_padded_size)
            self.size_to_graph[dp_padded_size].replay()
            num_cal_tokens = num_real_tokens
        elif is_dp_attn():
            # DP+EP eager path (prefill / mixed, or bucket miss): plain forward.
            # The per-group bucket decision was already made by the driver, so
            # never fall into the local-only bucket selection below.
            self.forward()
        # Only pure decode batches use CUDA graph.
        elif self.check_decode_batch():
            # Find the smallest captured bucket >= actual batch size.
            padded_size = None
            for bucket in self.capture_sizes:
                if bucket >= num_cal_tokens:
                    padded_size = bucket
            if padded_size is not None and padded_size in self.size_to_graph:
                # Pad input buffers to the bucket size with dummy values, then
                # replay the pre-captured graph.
                num_real_tokens = self.input_data.pad_for_cuda_graph(padded_size)
                self.size_to_graph[padded_size].replay()
                # After replay, use only the real-token slice for logits.
                num_cal_tokens = num_real_tokens
            else:
                if not self._run_generic_piecewise_forward(num_cal_tokens):
                    self.forward()
        else:
            if not self._run_generic_piecewise_forward(num_cal_tokens):
                self.forward()
        if is_last_pp_rank():
            hidden = self.output_hidden_states[:num_cal_tokens]
            logits = self.model.compute_logits(self.input_data, hidden)
            self.input_data.prepare_sample()
            # Logprobs are only computable on the output rank (only it holds the
            # gathered full-vocab logits) and only worth the extra full-vocab
            # log_softmax + top-k when some seq in the batch asked for them.
            # ``_last_logprobs`` (per-batch-row list) is picked up by the worker
            # and travels with ``next_tokens`` -- including back to rank 0 over
            # the token socket under PP>1, where the sampling rank is a follower.
            seqs = self.input_data.seqs
            structured = self.sampler.structured_step(self.input_data)
            self._last_logprobs = None
            tops = self.input_data.row_logprobs_cpu
            if is_output_rank() and (tops >= 0).any():
                next_tokens_gpu, logprobs = self.sampler.forward_gpu(
                    logits, self.input_data, True, int(tops.max())
                )
                self._last_logprobs = self._build_logprob_rows(tops.tolist(), logprobs)
                next_tokens = next_tokens_gpu.cpu().tolist()
            elif structured:
                next_tokens_gpu = self.sampler.forward_gpu(logits, self.input_data)
                next_tokens = None
            else:
                next_tokens = self.sampler.forward(logits, self.input_data)
            if structured:
                # Matchers on all sampling ranks must consume the same token.
                # Preserve the tensor identity retained by StructuredSampler.
                if get_tp_size() > 1:
                    src = get_rank() - get_tp_rank() if is_dp_attn() else get_output_rank()
                    dist.broadcast(next_tokens_gpu, src=src, group=get_tp_group())
                self.sampler.stage_structured_feedback(next_tokens_gpu)
                next_tokens = next_tokens_gpu.cpu().tolist()
            # Prompt logprobs re-enter the LM head (a TP all-gather), so this
            # runs on ALL last-PP TP ranks (not just the output rank) to keep
            # the collective balanced; every rank has the same real seqs, so
            # they compute identical data and only tp0's copy is shipped.
            self._compute_prompt_logprobs(seqs, hidden)
            # Keep the MTP head's KV layer in lockstep with the target for
            # every batch that does NOT go through the speculative path
            # (prefill, chunked prefill, mixed, and plain decode).  Without
            # this the head attends over recycled pages it never wrote.
            self._mtp_sync_kv(
                self.input_data,
                hidden,
                tail_seqs=self.input_data.seqs,
                tail_next_tokens=next_tokens,
            )
            # Seed the next MTP step from the rows that sampled a token.
            self._mtp_record_relay(self.input_data, hidden)
            return next_tokens
        return (
            self.output_hidden_states[:num_cal_tokens],
            self.output_residual[:num_cal_tokens],
        )

    def free_follower_state(self, seq_id: int, req: Optional[int] = None) -> None:
        """Drop a released request's per-seq runner state; pages and state
        blocks belong to the engine core.

        Drops the prompt logprobs and draft seed of the request's slot
        ``req`` (when it held one) and, for VL on the first PP rank, its
        encoder-disaggregation state.
        """
        if req is not None:
            self.sampler.release(req)
            self._prompt_logprobs.pop(req, None)
            self._prompt_logprobs_ready.pop(req, None)
            if self.mtp_enabled:
                self._mtp_seeds.release(req)
        if self.use_mm and is_first_pp_rank():
            self._disagg_free(seq_id)


class OverlapModelRunner(ModelRunner):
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
        self._overlap_depth = (
            get_pp_size() + 2 if get_pp_size() > 1 else 1
        )
        # One pinned staging slot per batch that can be live at once: ``depth``
        # un-retired, the one just launched, and the one being written.
        self._num_output_bufs = max(2, self._overlap_depth + 2)
        self._next_tokens_bufs = [
            torch.zeros(
                self.max_running_seqs,
                dtype=torch.long,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self._num_output_bufs)
        ]
        self._next_tokens_buf_idx = 0
        # Pinned staging for per-token logprobs, mirroring ``_next_tokens_bufs``
        # (keyed by the same ``buf_idx``). Only written on the output rank and
        # only when a batch requested logprobs; sized to the OpenAI
        # ``top_logprobs`` ceiling so the top-k columns never overflow.
        self._max_top_logprobs = 20
        self._lp_sampled_bufs = [
            torch.zeros(
                self.max_running_seqs,
                dtype=torch.float32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self._num_output_bufs)
        ]
        self._lp_topval_bufs = [
            torch.zeros(
                (self.max_running_seqs, self._max_top_logprobs),
                dtype=torch.float32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self._num_output_bufs)
        ]
        self._lp_topid_bufs = [
            torch.zeros(
                (self.max_running_seqs, self._max_top_logprobs),
                dtype=torch.long,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self._num_output_bufs)
        ]
        # Holds the context produced by ``_mm_prepare_cpu`` between the CPU
        # and GPU phases of input prep when the overlap worker drives us.
        self._pending_mm_ctx: Optional[Dict] = None
        logger.info(
            "Overlap scheduling enabled: future_limit=%s tp_size=%s",
            self.future_map.future_limit,
            get_tp_size(),
        )

    def prepare_input_cpu(self, input_data: InputData) -> None:
        """CPU-only portion of input prep.

        Safe to invoke while the previous batch's forward is still consuming
        the shared GPU input buffers — this only touches Python attributes
        and CPU tensors. The companion :meth:`prepare_input_gpu` issues the
        actual H2D and embed work on ``forward_stream`` behind the previous
        batch's GPU work.
        """
        self.input_data.set_input_from_prebuilt_cpu(input_data)
        if self.use_mm and is_first_pp_rank():
            assert self._pending_mm_ctx is None, (
                "prepare_input_cpu called twice without an intervening "
                "prepare_input_gpu"
            )
            self._pending_mm_ctx = self._mm_prepare_cpu(
                self.input_data.seqs, num_decodes=self.input_data.num_decode_rows(),
                rows=self.input_data.staged_rows(),
            )
        else:
            self._pending_mm_ctx = None

    def prepare_input_gpu(self) -> None:
        """GPU/H2D portion of input prep, fully async.

        All work (H2D copies into the shared input buffers, deferred multimodal
        embed for prefill seqs, and decode-embedding scatter) is enqueued on
        ``forward_stream``. Because the buffers are shared, prep must follow
        the previous forward anyway; stream FIFO provides that ordering without
        consumed/ready events. Enqueueing remains host-asynchronous.
        """
        with torch.cuda.stream(self.forward_stream):
            self.input_data.copy_to_input_buffer()
            if self._pending_mm_ctx is not None:
                ctx = self._pending_mm_ctx
                self._pending_mm_ctx = None
                input_embeddings = self._mm_prepare_gpu(ctx)
                # Kimi uses plain 1-D positions (already copied into the input
                # buffer above); only Qwen-VL overrides with 3-D mrope.
                if self.uses_mrope:
                    self.input_data.set_mrope_position(ctx["mrope_positions"])
                self.prepare_input_embeddings(input_embeddings)

    def _run_forward_on_stream(
        self, num_cal_tokens: int, dp_padded_size: Optional[int] = None
    ) -> int:
        if dp_padded_size is not None:
            # DP+EP graph decode: replay the driver-agreed group-wide bucket so
            # the captured global ``dp_size * bucket`` MoE batch matches.
            num_cal_tokens = self.input_data.pad_for_cuda_graph(dp_padded_size)
            self.size_to_graph[dp_padded_size].replay()
        elif is_dp_attn():
            # DP+EP eager path (prefill / mixed / bucket miss): the driver
            # already made the per-group decision, so never fall into the
            # local-only bucket selection below.
            self.forward()
        elif self.check_decode_batch():
            padded_size = None
            for bucket in self.capture_sizes:
                if bucket >= num_cal_tokens:
                    padded_size = bucket
            if padded_size is not None and padded_size in self.size_to_graph:
                num_cal_tokens = self.input_data.pad_for_cuda_graph(padded_size)
                self.size_to_graph[padded_size].replay()
            else:
                if not self._run_generic_piecewise_forward(num_cal_tokens):
                    self.forward()
        else:
            if not self._run_generic_piecewise_forward(num_cal_tokens):
                self.forward()
        return num_cal_tokens

    @torch.inference_mode()
    def run_batch_async(
        self, dp_padded_size: Optional[int] = None
    ) -> Tuple[Optional[torch.cuda.Event], int, List[int], int, Optional[int]]:
        """Launch one pipeline stage on ``forward_stream`` without host waits.

        ``dp_padded_size`` (DP+EP only) forces the graph bucket agreed on by the
        driver across all DP groups, keeping the captured MoE collectives'
        shapes identical world-wide; ``None`` runs eager (prefill/mixed) or the
        normal local bucket selection (non-DP).
        """
        num_cal_tokens = self.input_data.tokens_cpu.shape[0]
        batch_size = len(self.input_data.seqs)
        buf_idx = self._next_tokens_buf_idx
        self._next_tokens_buf_idx = (buf_idx + 1) % self._num_output_bufs
        next_tokens_cpu = self._next_tokens_bufs[buf_idx]

        # ``future_slot_ids`` is purely a CPU concept (used by the scheduler
        # for deferred output finalize). Derive it from the allocator's CPU
        # state instead of materializing a GPU tensor and yanking it back
        # via ``.cpu().tolist()`` -- that round-trip used to insert a hidden
        # ``cudaStreamSynchronize`` on every batch.
        future_indices = self.future_map.alloc_future_indices(batch_size)
        future_slot_ids = self.future_map.slot_ids(future_indices)

        # ``prepare_input_gpu`` enqueued all H2D + (VL) embed work immediately
        # before this call on ``forward_stream``. FIFO ordering protects the
        # shared input buffers without cross-stream events.
        # DP+EP metadata collectives are issued on the worker's default stream
        # before dispatch and must precede the forward.  The ordinary TP/PP
        # path has no such producer: input H2D and recurrent-state reset/restore
        # are already FIFO-ordered on ``forward_stream``. Recording a
        # default-stream event on
        # every non-DP batch was therefore pure host/API overhead.
        default_stream = torch.cuda.current_stream()
        with torch.cuda.stream(self.forward_stream):
            if is_dp_attn():
                self.forward_stream.wait_stream(default_stream)
            if is_last_pp_rank():
                has_futures = self.future_map.has_futures(
                    self.input_data.tokens_cpu
                )
            else:
                has_futures = self.future_map.wait_for_inputs(
                    self.input_data.tokens_cpu,
                    self.forward_stream,
                )
            if has_futures:
                self.future_map.resolve_future(
                    self.input_data.tokens[:num_cal_tokens]
                )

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
                    num_cal_tokens,
                    self.input_hidden_states,
                    self.input_residual,
                    self.model.ret_residual,
                )

            # The VL re-embed of the leading text tokens.
            if self.use_mm:
                self._fixup_vl_decode_embeddings()

            num_cal_tokens = self._run_forward_on_stream(
                num_cal_tokens, dp_padded_size=dp_padded_size
            )

            if not is_last_pp_rank():
                # The input metadata may be overwritten as soon as this stage's
                # forward completes; activation/token P2P below touches only the
                # output and FutureMap buffers.
                output = (
                    self.output_hidden_states[:num_cal_tokens],
                    self.output_residual[:num_cal_tokens],
                )
                if not self.model.ret_residual:
                    output = output[0]
                send_pp_data_async(output, get_next_pp_rank())
            if not is_last_pp_rank():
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
                copy_done = self.complete_pp_token_feedback(
                    future_slot_ids, batch_size, buf_idx
                )
                return copy_done, batch_size, future_slot_ids, buf_idx, None

            hidden = self.output_hidden_states[:num_cal_tokens]
            logits = self.model.compute_logits(self.input_data, hidden)
            self.input_data.prepare_sample()
            self.memory_manager.apply_resolved_repetition_tokens(self.input_data)
            next_tokens_gpu = None
            # ``lp_k`` doubles as the "logprobs requested this batch" flag for
            # the collect side: ``None`` => none requested (skip staging),
            # >= 0 => number of top alternatives staged. Only the output rank
            # holds full logits, so only it computes/stages logprobs.
            lp_k = None
            lp_gpu = None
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
            _sample_here = (is_output_rank() or not self.input_data.sample_flags.all_greedy
                            or self.sampler.structured_step(self.input_data))
            if _sample_here:
                # The current forward is already enqueued. Advance grammar
                # from the previous authoritative D2H result while it runs;
                # only mask application and sampling follow on the GPU stream.
                structured = self.sampler.prepare_structured(logits, self.input_data)
                tops = self.input_data.row_logprobs_cpu
                if is_output_rank() and (tops >= 0).any():
                    lp_k = min(self._max_top_logprobs, int(tops.max()))
                    next_tokens_gpu, lp_gpu = self.sampler.forward_gpu(
                        logits, self.input_data, True, lp_k, structured=structured
                    )
                else:
                    _nt = self.sampler.forward_gpu(logits, self.input_data, structured=structured)
                    # Non-output ranks discard their own draw (only run it for
                    # timing symmetry); the broadcast overwrites it anyway.
                    next_tokens_gpu = _nt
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
                if next_tokens_gpu is None:
                    next_tokens_gpu = torch.empty(
                        batch_size,
                        dtype=torch.long,
                        device=self.input_data.tokens.device,
                    )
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
                tp_src = (
                    get_rank() - get_tp_rank() if is_dp_attn() else get_output_rank()
                )
                dist.broadcast(
                    next_tokens_gpu,
                    src=tp_src,
                    group=get_tp_group(),
                )
            if next_tokens_gpu is not None:
                self.sampler.stage_structured_feedback(next_tokens_gpu, stream=self.copy_stream)
            # Same MTP head KV maintenance as the synchronous ``step_once``:
            # this is the non-speculative overlap step (pure prefill, an MTP
            # batch-size crossover, ...), and without it those tokens leave a
            # gap the draft would later read off a recycled page.  It must run
            # AFTER the broadcast -- a rank that wrote different head KV would
            # propose different drafts and diverge -- and BEFORE
            # the next batch's FIFO-ordered input writes. ``next_tokens_gpu``
            # stays on the device; ``_mtp_sync_kv``
            # scatters it without a host round-trip.
            if next_tokens_gpu is not None:
                with torch.profiler.record_function("gllm::mtp_head_kv_sync"):
                    self._mtp_sync_kv(
                        self.input_data,
                        hidden,
                        tail_seqs=self.input_data.seqs,
                        tail_next_tokens=next_tokens_gpu,
                    )
            self._mtp_record_relay(self.input_data, hidden)
            self.future_map.store_to_map(future_indices, next_tokens_gpu)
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
                next_tokens_gpu.record_stream(self.feedback_stream)
                with torch.cuda.stream(self.feedback_stream):
                    send_pp_tokens_to_previous_stages(next_tokens_gpu)
            # The last stage keeps sampled tokens on GPU and broadcasts them
            # back through the PP group. Only PP0 stages D2H-copy those tokens
            # into their scheduler's pinned output slot; optional logprobs are
            # staged separately on the output rank.
            copy_on_this_rank = (
                is_first_pp_rank() and (get_tp_size() > 1 or is_output_rank())
            ) or lp_gpu is not None
            if copy_on_this_rank:
                with torch.cuda.stream(self.copy_stream):
                    self.copy_stream.wait_stream(self.forward_stream)
                    # These sources were allocated on ``forward_stream`` and
                    # die with this call. Without ``record_stream`` the caching
                    # allocator hands their blocks to the next batch's
                    # forward-stream allocations while this D2H is still
                    # queued, and the copy reads that batch's int32 metadata
                    # as "tokens".
                    if is_first_pp_rank():
                        next_tokens_gpu.record_stream(self.copy_stream)
                        next_tokens_cpu[:batch_size].copy_(
                            next_tokens_gpu, non_blocking=True
                        )
                    # Stage this batch's logprobs into the same buf_idx slot so
                    # ``_collect_batch`` can read them once ``copy_done`` fires.
                    if lp_gpu is not None:
                        sampled, top_vals, top_ids = lp_gpu
                        for t in lp_gpu:
                            t.record_stream(self.copy_stream)
                        self._lp_sampled_bufs[buf_idx][:batch_size].copy_(
                            sampled, non_blocking=True
                        )
                        if lp_k > 0:
                            self._lp_topval_bufs[buf_idx][:batch_size, :lp_k].copy_(
                                top_vals, non_blocking=True
                            )
                            self._lp_topid_bufs[buf_idx][:batch_size, :lp_k].copy_(
                                top_ids, non_blocking=True
                            )


        copy_done = torch.cuda.Event()
        if (
            is_first_pp_rank() and (get_tp_size() > 1 or is_output_rank())
        ) or lp_gpu is not None:
            copy_done.record(self.copy_stream)
        else:
            copy_done.record(self.forward_stream)
        return copy_done, batch_size, future_slot_ids, buf_idx, lp_k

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
