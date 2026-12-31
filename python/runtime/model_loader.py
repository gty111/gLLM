import glob
import logging
import os
from typing import Dict, Tuple

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.utils import disable_progress_bars
from logger import logger
from transformers import AutoConfig, GenerationConfig

from gllm.distributed.parallel_state import is_last_pp_rank
from gllm.models import MODEL_ARCH_REGISTRY
from gllm.runtime.checkpoint import LazySafetensors, open_checkpoint
from gllm.utils import get_lock


def quiet_hub_logging() -> None:
    """Silence HTTP-transport/cache-discovery chatter from the hub client.

    The repository's root logger is intentionally INFO, but which shard came
    from which cache is implementation detail rather than serving telemetry.
    Call this from a process entrypoint before the first ``AutoConfig`` /
    ``AutoTokenizer`` call. It is deliberately a function: importing a module
    must not reconfigure logging for whatever process happens to import it.
    """
    for name in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.WARNING)
    disable_progress_bars()


@torch.no_grad()
def load_dspark_draft(
    path: str, target, model_max_length: int, *,
    speculative_num_draft_tokens: int | None = None, load_format: str = "auto",
):
    """Load what this pipeline stage holds of a local standalone drafter.

    The last stage gets the draft model, borrowing the target's vocabulary;
    the others only the ``fc`` columns that project their taps
    (``DSparkTapProjection``). Target FP8 weights are independent of
    activation/cache precision. Only the BF16 embedding/head and FP32
    temporal/BF16 conv configuration are required here; no second tokenizer,
    embedding, or LM head is constructed.
    """
    from gllm.models.qwen3_5 import Qwen3_5ForCausalLM
    from gllm.models.dspark import (
        DSparkDraftModel, DSparkConfig, DSparkTapProjection,
    )

    text = getattr(target, "language_model", target)
    if not isinstance(text, Qwen3_5ForCausalLM):
        raise ValueError("DSpark requires a Qwen3.5 text target")
    config = DSparkConfig.load(path)
    backbone = text.model
    layer_ids = config.target_layer_ids
    if (
        config.block_size < 1 or config.hidden_size != text.config.hidden_size
        or config.vocab_size != text.config.vocab_size
        or not 0 <= config.mask_token_id < config.vocab_size
        or not layer_ids or len(set(layer_ids)) != len(layer_ids)
        or any(not 0 <= i < text.config.num_hidden_layers for i in layer_ids)
    ):
        raise ValueError("DSpark checkpoint has incompatible width, vocabulary or target taps")
    count = config.block_size if speculative_num_draft_tokens is None else speculative_num_draft_tokens
    if type(count) is not int or not 1 <= count <= config.block_size:
        raise ValueError("speculative_num_draft_tokens must fit the checkpoint proposal range")
    # A nonempty context plus one complete anchor/candidate verify window is
    # required by startup profiling. This does not set request prompt lengths.
    if not count + 2 <= model_max_length <= min(text.max_model_len, config.max_position_embeddings):
        raise ValueError("DSpark serving length must fit the target and draft context windows")
    if is_last_pp_rank():
        embed, head = backbone.embed_tokens, text.lm_head
        if (
            embed.weight.shape[1] != config.hidden_size or head.weight.shape != embed.weight.shape
            or embed.weight.dtype != torch.bfloat16 or head.weight.dtype != torch.bfloat16
            or embed.weight.device.type != "cuda" or head.weight.device != embed.weight.device
        ):
            raise ValueError("DSpark requires compatible BF16 target embedding/head on CUDA")
    state = text.ssm_cache_config
    if state.dtype != torch.float32 or state.conv_state_dtype != torch.bfloat16:
        raise ValueError("DSpark requires FP32 temporal and BF16 conv state")
    weights = None
    if load_format == "auto":
        weights = open_checkpoint(path)
        if weights is None:
            raise FileNotFoundError("DSpark directory contains no safetensors weights")
        own = [k for k in ("embed_tokens.weight", "lm_head.weight") if k in weights]
        if own:
            weights.close()
            raise ValueError(f"DSpark drafts share the target's vocabulary, not their own {own}")
    taps = tuple(i for i in layer_ids if backbone.start_layer <= i < backbone.end_layer)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        if not is_last_pp_rank():
            fc = DSparkTapProjection(config, taps)
            if weights is not None:
                fc.load_columns(weights["fc.weight"])
            return fc
        draft = DSparkDraftModel(
            config, embed=embed, lm_head=head, speculative_num_draft_tokens=count,
            tap_layer_ids=taps,
        ).eval()
        if model_max_length > draft.rotary_emb.cos_sin_cache.shape[0]:
            raise ValueError("DSpark serving length exceeds the draft RoPE cache")
        if weights is not None:
            draft.load_weights(weights)
        if any(p.dtype != torch.bfloat16 or p.device != embed.weight.device
               for p in draft.parameters()):
            raise ValueError("DSpark parameters must share the target BF16 device")
        return draft
    finally:
        if weights is not None:
            weights.close()
        torch.set_default_dtype(previous_dtype)


def _is_quantized_param(param: torch.Tensor) -> bool:
    """True for the per-tensor weight of a FP8 / INT8 quantized linear.

    Identified by dtype rather than by name: gllm Linear classes register
    the FP8 weight as ``self.weight`` and the per-block scale as
    ``self.weight_scale_inv``. We key on the low-precision dtype directly
    so the check is also robust to future int8 / int4 layouts that may
    not carry a sibling ``_scale_inv``.
    """
    return param.dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.int8)


def _validate_ignored_layers(model, quantization_config) -> None:
    """Warn if any parameter in ``ignored_layers`` ended up quantized.

    Naming is intentionally a best-effort suffix match: the checkpoint
    typically writes entries like ``model.language_model.layers.0.mlp.gate``
    while gllm's ``named_parameters()`` may emit
    ``language_model.model.layers.0.mlp.gate.weight`` (PP / VL wrapping
    can re-arrange the common ancestor). Stripping the trailing
    ``.weight`` / ``.weight_scale_inv`` and doing an ``endswith`` against
    each ignored entry catches every reasonable layout we ship without
    requiring per-model prefix bookkeeping. False positives here are
    cheap (a warning); false negatives would degrade accuracy silently,
    which is exactly what we want to avoid.
    """
    ignored = quantization_config.get("ignored_layers") if isinstance(
        quantization_config, dict
    ) else getattr(quantization_config, "ignored_layers", None)
    if not ignored:
        return
    # Strip the ``model.`` / ``model.language_model.`` style root prefixes
    # so suffix-matching is robust to gllm's PP/VL parameter naming. Keep
    # both the original and stripped variants — different checkpoints use
    # different leading prefixes.
    ignored_suffixes = []
    for entry in ignored:
        ignored_suffixes.append(entry)
        for stripped_prefix in ("model.language_model.", "model.", "language_model."):
            if entry.startswith(stripped_prefix):
                ignored_suffixes.append(entry[len(stripped_prefix):])
    ignored_suffixes = tuple(set(ignored_suffixes))

    violations = []
    for name, param in model.named_parameters():
        if not _is_quantized_param(param):
            continue
        # Param names end in ``.weight`` (and sometimes ``.weight_scale_inv``
        # for FP8 scales — but those have float32 dtype so the dtype filter
        # above already excludes them). Strip the trailing dot-suffix once.
        module_name = name.rsplit(".", 1)[0] if "." in name else name
        if module_name.endswith(ignored_suffixes):
            violations.append((name, str(param.dtype)))

    if violations:
        sample = ", ".join(f"{n} ({d})" for n, d in violations[:5])
        more = f" (and {len(violations) - 5} more)" if len(violations) > 5 else ""
        logger.warning(
            f"quantization_config['ignored_layers'] contains {len(ignored)} "
            f"entries but {len(violations)} matching parameters are still "
            f"quantized: {sample}{more}. The model definition needs to "
            "construct these layers without a ``quant_config`` (e.g. via "
            "``ParallelLMHead`` or plain ``nn.Linear``) or route them to "
            "a sub-config whose ``quantization_config`` is None."
        )


def get_attr_from_config(config, attr_name):
    if hasattr(config, attr_name):
        return getattr(config, attr_name)
    elif hasattr(config, 'text_config') and hasattr(getattr(config, 'text_config'), attr_name):
        return getattr(getattr(config, 'text_config'), attr_name)
    elif hasattr(config, 'vision_config') and hasattr(getattr(config, 'vision_config'), attr_name):
        return getattr(getattr(config, 'vision_config'), attr_name)
    else:
        raise KeyError(f"Failed to get attribute '{attr_name}' from config.")


def propagate_tie_word_embeddings(
    config,
    propagate_to: Tuple[str, ...] = ("text_config",),
) -> None:
    """Align ``tie_word_embeddings`` between the top-level config and listed
    nested sub-configs (default: ``text_config``).

    Why this is necessary: HuggingFace's ``PretrainedConfig`` defaults
    ``tie_word_embeddings`` to ``True``. For multimodal/VL configs the
    top-level config carries the authoritative value (which matches the
    checkpoint's actual ``lm_head.weight`` layout), but ``text_config`` is
    instantiated separately and silently keeps the HF default ``True``.
    VL wrappers (``Qwen2_5_VL``, ``Qwen3VL``, ``Qwen3VLMoe``, …) construct
    their language sub-model from ``config.text_config``, so without this
    propagation the LM ties ``lm_head`` to ``embed_tokens`` even when the
    checkpoint ships a *separate* ``lm_head.weight`` (i.e. top-level
    ``tie_word_embeddings: false``). The model loader then loads
    ``embed_tokens`` into the tied weight and the real ``lm_head.weight``
    in the checkpoint is silently ignored — predictions become garbage
    (often deterministic-looking nonsense like ``.fetchone``) even though
    every transformer layer is computed correctly.

    Top-level wins: if the top-level has an explicit value (``True`` or
    ``False``) it overwrites the sub-config's HF-default value. This is
    safe because checkpoints store the LM-head layout decision exactly
    once at the top level.

    Mutates ``config`` in place. Safe to call repeatedly.
    """
    top = getattr(config, "tie_word_embeddings", None)
    if top is None:
        return
    for name in propagate_to:
        sub = getattr(config, name, None)
        if sub is None:
            continue
        sub_val = getattr(sub, "tie_word_embeddings", None)
        if sub_val != top:
            sub.tie_word_embeddings = top


def propagate_quantization_config(
    config,
    propagate_to: Tuple[str, ...] = ("text_config",),
) -> None:
    """Mirror ``quantization_config`` between the top-level :class:`PretrainedConfig`
    and the listed nested sub-configs (default: only ``text_config``).

    Why this is necessary: every VL wrapper in this repo (``Qwen2_5_VL``,
    ``Qwen3VL``, ``Qwen3_5``, ``Qwen3VLMoe``, ``Qwen3_5MoeForConditionalGeneration``)
    constructs its language sub-model from ``config.text_config``. But some
    checkpoints (notably Qwen3.5-MoE-FP8) store the FP8 ``quantization_config``
    only on the top-level config — the LM would then never observe the quant
    field and would silently fall back to bf16 weights, doubling memory and
    corrupting every FP8 matmul. The mirror also handles the reverse case
    (checkpoint puts the field on a nested sub-config only) so the bare
    ``getattr(config, 'quantization_config', None)`` further below in
    :meth:`ModelLoader.load_config` always sees a non-None value when any
    listed sub-config has one.

    The default ``propagate_to=("text_config",)`` is intentionally
    conservative: in the Qwen3.5-MoE-FP8 layout the vision tower stays in
    bf16 and would not understand the FP8 ``weight_block_size`` directives,
    so we must not silently force FP8 on it. A future fully-quantized VL
    checkpoint (vision + language both quantized) should opt-in explicitly
    via ``propagate_to=("text_config", "vision_config")`` — typically from
    an architecture-specific branch in :meth:`ModelLoader.load_config`.

    Explicit per-sub-config settings always win: this helper only fills
    sub-configs whose ``quantization_config`` is currently ``None``. A
    checkpoint that deliberately sets *different* quant configs on
    different sub-configs (mixed-precision) is therefore preserved.

    Mutates ``config`` in place. Safe to call repeatedly. No-op when
    neither the top-level config nor any listed sub-config carries a
    ``quantization_config``.
    """
    # Resolve "the" quant config: prefer the top-level field, else the first
    # non-None field on a listed sub-config (reverse propagation so callers
    # can read it back off the top-level config uniformly).
    resolved = getattr(config, "quantization_config", None)
    if resolved is None:
        for name in propagate_to:
            sub = getattr(config, name, None)
            sub_quant = (
                getattr(sub, "quantization_config", None) if sub is not None else None
            )
            if sub_quant is not None:
                resolved = sub_quant
                break
    if resolved is None:
        return

    # Forward propagate: top-level -> each listed sub-config, but only when
    # the sub-config doesn't already carry its own (explicit wins).
    if getattr(config, "quantization_config", None) is None:
        config.quantization_config = resolved
    for name in propagate_to:
        sub = getattr(config, name, None)
        if sub is None:
            continue
        if getattr(sub, "quantization_config", None) is None:
            sub.quantization_config = resolved


# Runtime serving flags written by :class:`ModelLoader.load_config` and
# :class:`ModelRunner` onto the top-level HF config. VL wrappers construct
# their language backbone from ``text_config``, so each field here must be
# propagated explicitly (see :func:`propagate_serving_config`).
SERVING_CONFIG_FIELDS: Tuple[str, ...] = (
    "attention_backend",
    "mla_decode_backend",
    "page_size",
    "use_mla",
    "use_hybrid_state",
    "max_num_batched_tokens",
    # Recurrent-state cache precision for hybrid linear-attention models; the
    # nested text config is what builds the SSMCacheConfig.
    "mamba_ssm_cache_dtype",
    # Where n-gram embedding (PLE) tables live; read when loading weights.
    "ple_cpu_offload",
    # Attention K/V cache precision; models build their kernels for it.
    "kv_cache_dtype",
)


def resolve_vision_attention_backend(config, requested: str, dtype) -> str:
    """The vision tower's attention kernel for ``requested``, validated on the
    current GPU for the tower's head shape, stamped on ``config`` as
    ``vision_attention_backend``. Vision attention has no KV cache, so the
    choice is independent of the language model's ``attention_backend``."""
    from gllm.layers.ops.flash_attn_compat import resolve_varlen_backend

    vc = config.vision_config
    hidden = getattr(vc, "hidden_size", None) or getattr(vc, "vt_hidden_size")
    heads = getattr(vc, "num_heads", None) or getattr(vc, "vt_num_attention_heads")
    resolved, skipped = resolve_varlen_backend(
        requested, heads, hidden // heads, dtype,
        torch.device("cuda", torch.cuda.current_device()),
    )
    for name, why in skipped.items():
        logger.warning(f"Vision attention backend {name} skipped: {why}")
    logger.info(f"Vision attention backend: {resolved} (requested {requested})")
    config.vision_attention_backend = resolved
    return resolved


def check_vision_attention_backend(model, backend: str) -> None:
    """Fail when a vision tower's attention layers were not built with the
    resolved ``backend`` (a constructor that drops the argument silently
    falls back to its default kernel)."""
    visual = getattr(model, "visual", None)
    if visual is None:
        return
    built = {
        m.attention_backend for m in visual.modules()
        if isinstance(getattr(m, "attention_backend", None), str)
    }
    if built and built != {backend}:
        raise RuntimeError(
            f"vision tower built with attention backends {sorted(built)}, "
            f"resolved {backend!r}"
        )


def propagate_serving_config(
    config,
    propagate_to: Tuple[str, ...] = ("text_config",),
    fields: Tuple[str, ...] = SERVING_CONFIG_FIELDS,
) -> None:
    """Mirror gLLM runtime serving flags from the top-level config to nested
    sub-configs (default: ``text_config``).

    Multimodal wrappers (``KimiK25ForConditionalGeneration``, Qwen-VL, …)
    build their language sub-model from ``config.text_config``. Serving
    decisions such as ``mla_decode_backend``, ``page_size``, and
    ``max_num_batched_tokens`` are stamped on the top-level config by
    :class:`ModelRunner` / :meth:`ModelLoader.load_config`; without this
    helper the LM silently keeps HF defaults (e.g. MLA decode falls back to
    Triton).

    Top-level wins: every listed field that exists on the top-level config
    overwrites the corresponding sub-config attribute.

    Mutates ``config`` in place. Safe to call repeatedly. No-op when a listed
    sub-config is absent.
    """
    for name in propagate_to:
        sub = getattr(config, name, None)
        if sub is None:
            continue
        for field in fields:
            if hasattr(config, field):
                setattr(sub, field, getattr(config, field))


def _fill_dummy_weights(model: torch.nn.Module) -> None:
    """Small random values, the same in every run. Memory as it was allocated
    holds anything, and the packed FP8 kernels fault on a scale that is not a
    power of two."""
    generator = torch.Generator("cuda").manual_seed(0)
    for name, param in model.named_parameters():
        data = param.data
        if "scale" in name and data.is_floating_point():
            data.fill_(2.0**-7)
        elif not data.is_floating_point():
            data.random_(2, generator=generator)  # expert ids among them
        elif data.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            # By rows: a stack of experts takes twice its size as BF16.
            for rows in data.split(max(1, len(data) // 64)):
                rows.copy_(torch.empty(rows.shape, dtype=torch.bfloat16, device=rows.device)
                           .normal_(std=0.02 * 2**7, generator=generator))
        else:
            data.normal_(std=0.02, generator=generator)


def _arch_capabilities(architecture: str) -> Dict[str, bool]:
    """Capability flags for an architecture; all-False for unknown names.

    Unknown architectures must not raise here: ``load_config`` reads the
    capability properties before ``get_model_type`` runs, and the old
    membership tests silently returned False. The "unsupported model" error
    is raised exactly once, in ``get_model_type``.
    """
    entry = MODEL_ARCH_REGISTRY.get(architecture)
    return entry[1] if entry is not None else {}


class ModelLoader:
    def __init__(
        self,
        load_format,
        model_path,
        max_num_batched_tokens,
        skip_visual: bool = False,
        skip_language: bool = False,
    ):
        self.model_path = model_path
        self.max_num_batched_tokens = max_num_batched_tokens
        # Encoder-disaggregation role flags. Set before ``load_config`` stamps
        # them onto ``self.config``.
        self.skip_visual = skip_visual
        self.skip_language = skip_language
        self.load_config()
        self.load_format = load_format

    def _share(self) -> dict:
        """This rank's decoder layers and experts, for packing its reads."""
        from gllm.distributed.parallel_state import (
            get_ep_rank, get_ep_size, get_pp_layers, get_pp_size, is_use_ep,
        )

        share = {}
        if get_pp_size() > 1:
            share["layers"] = get_pp_layers(get_attr_from_config(self.config, "num_hidden_layers"))
        if is_use_ep():
            share["experts"] = (get_ep_rank(), get_ep_size())
        return share

    def load_safetensors(self, path):
        weights = open_checkpoint(path, **self._share())
        if weights is None:
            return False
        self.weights = weights
        if os.path.isfile(os.path.join(path, "model.safetensors.index.json")):
            if hasattr(self, "config"):
                self.config.checkpoint_path = path
        return True

    def load_bin(self, path):
        weights_path = glob.glob(f"{path}/*.bin")
        for weight_path in weights_path:
            self.weights.update(torch.load(weight_path, weights_only=True))
        return len(self.weights) != 0

    def load_weights_from_local(self, path):
        if self.load_safetensors(path):
            return True

        if self.load_bin(path):
            return True

        return False

    def load_weights_from_huggingface(self, path):
        try:
            with get_lock(path, None):
                cached_path = snapshot_download(
                    path,
                    allow_patterns=["*.safetensors", "*.bin"],
                    ignore_patterns=["original/**/*"],
                )
                return self.load_weights_from_local(cached_path)
        except Exception as e:
            raise Exception(f"Failed to load {self.model_path} because of {e}!")

    def load_weights(self):
        self.weights = {}

        if self.load_weights_from_local(self.model_path):
            return

        if os.path.isdir(self.model_path):
            # A local directory is never a Hub repo id; asking the Hub would
            # only fail with an unrelated "Repo id must be in the form" error.
            raise FileNotFoundError(
                f"No *.safetensors or *.bin weights in {self.model_path}; "
                "the checkpoint looks incomplete (only config/tokenizer files?)."
            )

        if self.load_weights_from_huggingface(self.model_path):
            return

        raise Exception(f"Failed to load {self.model_path} from local or huggingface!")

    def load_config(self):
        # Some environments mount the default HF cache path as read-only.
        # Remote-code loading needs a writable module cache.
        if os.getenv("HF_HOME") is None and os.getenv("TRANSFORMERS_CACHE") is None:
            fallback_hf_home = "/tmp/gllm_hf_cache"
            try:
                os.makedirs(fallback_hf_home, exist_ok=True)
                os.environ.setdefault("HF_HOME", fallback_hf_home)
            except Exception:
                pass

        self.config = AutoConfig.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        try:
            self.generation_config = GenerationConfig.from_pretrained(self.model_path)
        except Exception:
            self.generation_config = GenerationConfig.from_model_config(self.config)
        if self.config.dtype is not None:
            self.dtype = self.config.dtype
        else:
            assert hasattr(self.config, "text_config")
            self.dtype = self.config.text_config.dtype
        if self.dtype == torch.float32:
            # The attention and rotary kernels take half precision only.
            self.dtype = torch.bfloat16
        self.architecture = self.config.architectures[0]
        self.vocab_size = get_attr_from_config(self.config, "vocab_size")
        self.hidden_size = get_attr_from_config(self.config, "hidden_size")
        # Mirror ``quantization_config`` across the top-level config and
        # ``config.text_config`` so that VL wrappers — which pass
        # ``text_config`` into the language sub-model — always observe the
        # quant field. See :func:`propagate_quantization_config`.
        propagate_quantization_config(self.config)
        # Same problem for ``tie_word_embeddings``: VL configs often have
        # top-level ``tie_word_embeddings: false`` (separate ``lm_head.weight``
        # in the checkpoint) while ``text_config`` keeps HF's default ``True``,
        # which would cause VL LMs to silently tie ``lm_head`` to ``embed_tokens``
        # and ignore the real ``lm_head.weight``. See
        # :func:`propagate_tie_word_embeddings`.
        propagate_tie_word_embeddings(self.config)
        if _arch_capabilities(self.architecture).get("normalize_kimi_quant", False):
            self._normalize_kimi_quant_config()
        self.quantization_config = getattr(self.config, "quantization_config", None)
        self.config.use_mla = self.use_mla
        self.config.use_hybrid_state = self.use_hybrid_state
        self.config.max_num_batched_tokens = self.max_num_batched_tokens
        # Encoder-disaggregation role flags. The LM node passes
        # ``skip_visual=True`` so the VL wrapper does not construct / load the
        # vision tower; the visual embeddings instead arrive over NIXL from the
        # encoder process. The encoder passes ``skip_language=True`` to build
        # ONLY the vision tower (no language model, KV cache, scheduler, or
        # sampler). Both default to False so the monolith path is unaffected.
        self.config.skip_visual = self.skip_visual
        self.config.skip_language = self.skip_language

    @property
    def use_mla(self):
        return _arch_capabilities(self.architecture).get("mla", False)

    @property
    def use_mm(self):
        return _arch_capabilities(self.architecture).get("mm", False)

    @property
    def remote_processor(self):
        """Whether the checkpoint's own processor code must be loaded: its
        chat rendering lives there rather than in a Jinja template."""
        return _arch_capabilities(self.architecture).get("remote_processor", False)

    @property
    def use_hybrid_state(self):
        """Whether the model has linear-attention (Mamba/GDN) layers that need
        a recurrent-state cache *in addition to* the regular KV cache.
        """
        return _arch_capabilities(self.architecture).get("hybrid", False)

    def get_model_type(self):
        entry = MODEL_ARCH_REGISTRY.get(self.architecture)
        if entry is None:
            raise Exception(f"Unsupported model: {self.architecture}")
        return entry[0]

    def _normalize_kimi_quant_config(self):
        """Translate Kimi's compressed-tensors config into gLLM's int4-MoE hint.

        Kimi-K2.5 checkpoints quantize routed experts with compressed-tensors
        ``pack-quantized`` int4, while dense/shared layers remain bf16.
        gLLM does not consume compressed-tensors metadata directly, so we
        normalize it to ``text_config.moe_quantization_config`` and clear the
        dense-layer ``quantization_config``.
        """
        text_cfg = getattr(self.config, "text_config", None)
        if text_cfg is None:
            return

        raw_qcfg = getattr(text_cfg, "quantization_config", None)
        if not isinstance(raw_qcfg, dict):
            return
        if raw_qcfg.get("quant_method") != "compressed-tensors":
            return

        num_bits = 4
        group_size = 32
        cfg_groups = raw_qcfg.get("config_groups") or {}
        for _, group in cfg_groups.items():
            w_cfg = (group or {}).get("weights") or {}
            if "num_bits" in w_cfg:
                num_bits = int(w_cfg["num_bits"])
            if "group_size" in w_cfg:
                group_size = int(w_cfg["group_size"])
            break

        if num_bits != 4:
            raise ValueError(
                f"Kimi int4 path only supports num_bits=4, got {num_bits}."
            )

        text_cfg.moe_quantization_config = {
            "quant_method": "int4_moe",
            "num_bits": 4,
            "group_size": group_size,
            "symmetric": True,
        }
        # Dense + shared layers stay bf16.
        text_cfg.quantization_config = None
        # Prevent global quant checks from treating the whole model as dense-quantized.
        self.config.quantization_config = None

        # ``self.quantization_config`` is cleared above, so the model summary
        # log in ``load_model`` would otherwise report this checkpoint as
        # unquantized. Stash a human-readable descriptor of what was actually
        # normalized so that log can surface it.
        self.moe_quant_method_log = (
            f"routed-expert int{num_bits} (group_size={group_size}), "
            "dense/shared bf16"
        )

    def load_model(self):
        model_type = self.get_model_type()

        torch.set_default_dtype(self.dtype)

        if self.load_format == "auto":
            self.load_weights()

        free_gpu_memory_before, _ = torch.cuda.mem_get_info()
        model = model_type(self.config)
        non_cuda_parameters = [
            name
            for name, parameter in model.named_parameters()
            if parameter.device.type != "cuda"
        ]
        non_cuda_buffers = [
            name
            for name, buffer in model.named_buffers()
            if buffer.device.type != "cuda"
        ]
        if non_cuda_parameters or non_cuda_buffers:
            samples = (non_cuda_parameters + non_cuda_buffers)[:8]
            raise RuntimeError(
                "Model construction created tensors outside CUDA after removing "
                "the process-wide default device. Add an explicit device to "
                f"their allocation; examples: {samples}"
            )
        free_gpu_memory_after, _ = torch.cuda.mem_get_info()
        model_size_gb = round(
            (free_gpu_memory_before - free_gpu_memory_after) / (2**30), 2
        )

        quant_method_log = (
            f", Quant method: {self.quantization_config['quant_method']}"
            if self.quantization_config
            else ""
        )
        # Checkpoints whose compressed-tensors config was normalized into a
        # MoE-only quant hint (e.g. Kimi-K2.5) have ``self.quantization_config``
        # cleared, so surface the stashed descriptor here instead.
        moe_quant_log = getattr(self, "moe_quant_method_log", None)
        if not quant_method_log and moe_quant_log:
            quant_method_log = f", Quant method: {moe_quant_log}"
        logger.info(
            f"Model architecture: {self.architecture}, "
            f"Default dtype: {self.dtype}{quant_method_log}, "
            f"Model weights {model_size_gb} GB"
        )

        if self.load_format == "auto":
            model.load_weights(self.weights)
            # Every parameter has its values: drop the blocks they came from.
            if isinstance(self.weights, LazySafetensors):
                self.weights.close()
        else:
            _fill_dummy_weights(model)

        # Backend-specific weight layouts are materialized only after every
        # checkpoint tensor has reached its final parameter. Unsupported
        # layers keep their native layout and continue through their existing
        # backend.
        moe_backends: dict[str, int] = {}
        for module in model.modules():
            quant_method = getattr(module, "quant_method", None)
            process = getattr(quant_method, "process_weights_after_loading", None)
            if process is not None:
                process(module)
            backend = getattr(quant_method, "backend", None)
            if backend is not None:
                moe_backends[backend] = moe_backends.get(backend, 0) + 1
        # Tensors derived from a layer's final weights.
        for module in model.modules():
            derive = getattr(module, "derive_weights", None)
            if derive is not None:
                derive()
        if moe_backends:
            summary = ", ".join(
                f"{backend}={count}" for backend, count in sorted(moe_backends.items())
            )
            logger.info("MoE backend selection: %s", summary)

        # Best-effort validation that ``quantization_config["ignored_layers"]``
        # is honored. gllm does not consume the field directly (no per-layer
        # ``prefix`` plumbing through the Linear/MoE classes); instead every
        # model is expected to either route ignored layers to a sub-config
        # without ``quantization_config`` (e.g. the vision tower) or
        # construct them as non-quantizable classes (``ParallelLMHead``,
        # plain ``nn.Linear`` for MoE routers). This check catches future
        # checkpoints whose ``ignored_layers`` list does not match the
        # conventions baked into the model definitions, so a silent FP8 of
        # an "ignored" layer surfaces as a clear warning at load time
        # rather than mysterious downstream NaNs / garbage tokens.
        if self.quantization_config is not None:
            _validate_ignored_layers(model, self.quantization_config)

        return model
