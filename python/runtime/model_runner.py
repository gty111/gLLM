import gc
from contextlib import nullcontext as _nullcontext
from functools import cached_property
from typing import Dict, Optional, Tuple

import torch
from logger import logger

from gllm.distributed.parallel_state import (
    get_tp_rank,
    get_tp_size,
    is_first_pp_rank,
    is_last_pp_rank,
)
from gllm.layers.attention.qkv_backends import (
    MLA_DECODE_BACKENDS,
    QKV_ATTENTION_BACKENDS,
    bind_qkv_attention_backend,
    create_qkv_attention_backend,
    find_qkv_attention_layers,
)
from gllm.layers.fused_allreduce_norm import prepare_fused_allreduce_norm
from gllm.layers.sampler import Sampler
from gllm.multimodal.common import image_pixel_limit
from gllm.multimodal.mixin import MmMixin
from gllm.runtime.sleep_mode import WEIGHTS_TAG, SleepAllocator
from gllm.runtime.sleep_mode import memory_pool as sleep_memory_pool
from gllm.runtime.config import EngineConfig
from gllm.runtime.cuda_graph import CudaGraphMixin
from gllm.runtime.dp_step import DpStepMixin
from gllm.runtime.graph_capture import GraphBuckets
from gllm.runtime.input_data import InputData
from gllm.runtime.flashinfer_autotune import flashinfer_autotune
from gllm.runtime.memory_manager import MemoryManager
from gllm.runtime.model_loader import (
    ModelLoader, check_vision_attention_backend, load_dspark_draft,
    propagate_serving_config, resolve_vision_attention_backend,
)
from gllm._worker import Request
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
        # Recurrent-state (GDN/Mamba) prefix-cache granularity, in tokens.
        # Only meaningful for hybrid models with prefix caching on.
        self.ssm_snapshot_stride_tokens = config.ssm_snapshot_stride_tokens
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
        loader = self.model_loader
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

        self.use_mm = self.model_loader.use_mm
        self.use_mla = self.model_loader.use_mla
        self.attention_backend = (config.attention_backend or "flashinfer").lower()
        self.vision_attention_backend = (config.vision_attention_backend or "auto").lower()
        if self.attention_backend not in ("auto",) + QKV_ATTENTION_BACKENDS:
            raise ValueError(
                "attention_backend must be 'auto', 'fa4', 'flashinfer', or 'fa3', "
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
        # Several pipeline stages speculate too: see ``gllm.speculative.pipeline``.
        # The process groups do not exist yet: only the config knows the stages.
        self.mtp_ahead = bool(resolved_mtp_enabled and config.pp_size > 1)
        if (resolved_mtp_enabled and config.disable_cuda_graph
                and (config.pp_size > 1 or config.dp_size > 1)):
            logger.info("MTP across pipeline stages or DP replicas needs CUDA graphs: "
                        "decoding without it.")
            self.mtp_ahead = False
            resolved_mtp_enabled, self.speculative_num_draft_tokens = False, 0
        self.model_loader.config.mtp_enabled = resolved_mtp_enabled
        # Nested text config (Qwen3.5-VL wrapper) reads ``mtp_enabled`` off its
        # own config object, so mirror the flag there too.
        if _text_cfg is not _cfg:
            _text_cfg.mtp_enabled = resolved_mtp_enabled
        propagate_serving_config(self.model_loader.config)

        # Media arrive preprocessed by the front end; the worker only needs the
        # largest image one can hold, to profile the encoder. Kimi-K2.5's
        # images are not bounded by pixels.
        self.mm_max_pixels: Optional[int] = None
        if self.use_mm and not self.is_kimi_mm:
            self.mm_max_pixels = config.mm_processor_max_pixels or image_pixel_limit(self.model_path)

        # lazy init
        self.model: torch.nn.Module = None
        self.memory_manager: MemoryManager = None
        self.input_data: InputData = None
        self.input_hidden_states: torch.Tensor = None
        self.input_residual: torch.Tensor = None
        self.output_hidden_states: torch.Tensor = None
        self.output_residual: torch.Tensor = None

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
        self.decode_graphs = GraphBuckets()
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
            self.max_num_batched_tokens,
            "dspark" if self.dspark_enabled else "mtp" if resolved_mtp_enabled else "none",
        )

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

    def verify_config(self) -> None:
        """Resolve hardware-dependent backend preferences once per worker."""
        requested = self.attention_backend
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
        requested_backend = self.attention_backend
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
        # ``gpu_memory_util`` is a share of the memory free before the weights.
        free_before_load = torch.cuda.mem_get_info()[0]
        self._load_model(mp_load_progress)
        self._init_drafter()
        self._init_caches(free_before_load)
        self._bind_attention()
        self._init_activations()
        self._init_graphs()
        self._init_speculation()
        self._warm_up()
        self._size_arena()

    def _load_model(self, mp_load_progress) -> None:
        sleep_mode = self.config.sleep_mode
        if sleep_mode:
            SleepAllocator.get()  # turns the releasable pools on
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
        )

    def _bind_attention(self) -> None:
        # Detect actual QKV MHA/GQA layers instead of treating MLA and QKV
        # attention as model-wide mutually-exclusive modes. The runner owns the
        # shared backend; each QKV attention layer gets an
        # explicit reference, while InputData carries only per-forward metadata.
        self.qkv_attention_backend = None
        qkv_attention_layers = find_qkv_attention_layers(self.model)
        if qkv_attention_layers:
            self.qkv_attention_backend = self._validated_qkv_attention_backend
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
        _, (_, prefill_ids) = self.create_dummy_prefill_seqs(self.max_num_batched_tokens)
        warmup_pages = 1 + sum(-(-len(ids) // self.page_size) for ids in prefill_ids)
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
        lookahead = self.speculative_num_draft_tokens if self.mtp_enabled else 0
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

    def prepare_input(self) -> None:
        """Write the step staged in ``input_data`` to its device buffers and
        embed its media, all in the current stream's order.

        The buffers are shared with the previous step, whose forward must
        precede this on the stream; no other synchronization is needed, and
        nothing here waits for the device.
        """
        self.input_data.copy_to_input_buffer()
        if self.use_mm and is_first_pp_rank():
            # Verify rows embed and position like decode rows.
            input_embeddings, mrope_positions = self.mm_prepare_inputs(
                self.input_data.seqs, num_decodes=self.input_data.num_decode_rows(),
                rows=self.input_data.staged_rows(),
            )
            # Kimi keeps the plain 1-D positions already in the buffer; only
            # the Qwen-VL family overrides them with 3-D mrope.
            if self.uses_mrope:
                self.input_data.set_mrope_position(mrope_positions)
            self.prepare_input_embeddings(input_embeddings)
        elif self.uses_mrope:
            # A later pipeline stage embeds nothing, but its layers rotate by
            # the same positions, and its graphs read them from the buffer.
            self.input_data.set_mrope_position(self.input_data.staged_rows().positions)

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
            Request(idx, [1, 2], [], output_len=1) for idx in range(size)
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
            seqs.append(Request(len(seqs), [1] * length, [], output_len=1))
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
