import glob
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Tuple

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.utils import disable_progress_bars
from logger import logger
from safetensors import safe_open
from transformers import AutoConfig, GenerationConfig

from gllm.models import MODEL_ARCH_REGISTRY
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


# Weight loading reads tensors in ``named_parameters()`` order, which bears no
# relation to how they are laid out inside the shards, so every read is a
# seek. On a cold page cache that made the same 156 GB checkpoint take 207 s
# where a warm cache took 32 s -- a 6.5x spread decided purely by what the OS
# happened to still hold. Streaming the shards sequentially first turns those
# seeks into page-cache hits. The read runs in the background so it overlaps
# with config parsing and model construction, and each rank takes a disjoint
# slice so a TP group reads the checkpoint once between them, not once each.
_PREFETCH_BLOCK_BYTES = 32 << 20
_PREFETCH_THREADS = 4


def _prefetch_shards(paths, rank: int = 0, world_size: int = 1) -> None:
    """Warm the page cache for this rank's slice of the checkpoint."""
    mine = sorted(set(paths))[rank::max(1, world_size)]
    if not mine:
        return

    def read_one(path: str) -> None:
        try:
            with open(path, "rb") as f:
                while f.read(_PREFETCH_BLOCK_BYTES):
                    pass
        except OSError as error:  # a missing/unreadable shard fails later, loudly
            logger.warning("Checkpoint prefetch skipped %s: %s", path, error)

    def run() -> None:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=_PREFETCH_THREADS) as pool:
            list(pool.map(read_one, mine))
        logger.info(
            "Prefetched %d checkpoint shards into the page cache in %.1fs",
            len(mine),
            time.perf_counter() - start,
        )

    threading.Thread(target=run, daemon=True, name="ckpt-prefetch").start()


class _SafeOpenPool:
    """Thread-safe cache of ``safe_open`` handles, one per (thread, file).

    The MoE expert loader (:func:`moe_expert_load_pool`) fetches tensors
    concurrently, and a single ``safe_open`` handle is not safe to call
    ``get_tensor`` on from multiple threads. Handing each thread its own handle
    per file keeps concurrent reads independent (safetensors releases the GIL
    during the copy) while opening every file at most once per worker thread.
    """

    def __init__(self):
        self._local = threading.local()

    def get(self, path: str):
        cache = getattr(self._local, "handles", None)
        if cache is None:
            cache = {}
            self._local.handles = cache
        f = cache.get(path)
        if f is None:
            f = safe_open(path, framework="pt", device="cpu")
            cache[path] = f
        return f

    def close(self) -> None:
        cache = getattr(self._local, "handles", None)
        if cache:
            cache.clear()


class LazySafetensors:
    """On-demand, dict-compatible view over a set of ``.safetensors`` shards.

    Instead of materializing the whole checkpoint into a ``{key: tensor}`` dict
    up front (which, without EP, means every TP rank holds the full model in
    CPU memory before the GPU copy even starts), this builds only a
    ``exposed_key -> (file, checkpoint_key)`` index from the shard *headers* and
    reads each tensor lazily on first ``__getitem__``. The weight-loading path
    only ever touches ``weights`` via ``weights[k]`` / ``k in weights`` /
    iteration, so this is a drop-in replacement for the eager dict.

    Peak CPU memory drops from the full checkpoint to roughly the handful of
    tensors in flight; with EP the per-rank index is already pruned to the
    experts this rank owns, so those shards are never even read.
    """

    def __init__(self, index: Dict[str, Tuple[str, str]], pool: _SafeOpenPool = None):
        # index: exposed_key -> (shard_path, checkpoint_key).
        self._index = index
        self._pool = pool or _SafeOpenPool()

    def __contains__(self, k: str) -> bool:
        return k in self._index

    def __iter__(self):
        return iter(self._index)

    def __len__(self) -> int:
        return len(self._index)

    def keys(self):
        return self._index.keys()

    def __getitem__(self, k: str) -> torch.Tensor:
        try:
            path, ckpt_key = self._index[k]
        except KeyError:
            raise KeyError(k)
        return self._pool.get(path).get_tensor(ckpt_key)

    def items(self):
        # Lazy: materializes one tensor at a time as the caller iterates. Kept
        # for dict-compatibility; hot paths must not iterate all values.
        for k in self._index:
            yield k, self[k]

    def close(self) -> None:
        self._pool.close()


def _safetensors_index(path: str) -> Dict[str, Tuple[str, str]]:
    """Read only the indexed shard set, or reject ambiguous unindexed keys."""
    index_path = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as stream:
            weight_map = json.load(stream).get("weight_map", {})
        if not weight_map:
            raise ValueError(f"Safetensors index {index_path} has no non-empty weight_map")
        index = {}
        for key, shard_name in weight_map.items():
            shard_path = os.path.join(path, shard_name)
            if not os.path.isfile(shard_path):
                raise FileNotFoundError(
                    f"Safetensors index maps {key!r} to missing shard {shard_path!r}"
                )
            index[key] = (shard_path, key)
        return index

    index = {}
    for weight_path in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(weight_path, framework="pt", device="cpu") as stream:
            for key in stream.keys():
                if key in index:
                    previous = index[key][0]
                    raise ValueError(
                        f"Duplicate tensor key {key!r} in unindexed safetensors files "
                        f"{previous!r} and {weight_path!r}; add a "
                        "model.safetensors.index.json to select the intended shard set"
                    )
                index[key] = (weight_path, key)
    return index


@torch.no_grad()
def load_dspark_draft(
    path: str, target, model_max_length: int, *, speculative_num_draft_tokens: int | None = None,
):
    """Load a local standalone drafter, borrowing the target's vocabulary.

    Target FP8 weights are independent of activation/cache precision. Only the
    BF16 embedding/head and FP32 temporal/BF16 conv configuration are required
    here; no second tokenizer, embedding, or LM head is constructed.
    """
    from gllm.distributed.parallel_state import get_dp_size, get_pp_size, get_tp_size
    from gllm.models.qwen3_5 import Qwen3_5ForCausalLM
    from gllm.models.qwen38_dspark import Qwen38DSpark, Qwen38DSparkConfig

    if (get_tp_size(), get_pp_size(), get_dp_size()) != (1, 1, 1):
        raise ValueError("DSpark requires TP=PP=DP=1")
    text = getattr(target, "language_model", target)
    if not isinstance(text, Qwen3_5ForCausalLM) or getattr(text, "mtp", None) is not None:
        raise ValueError("DSpark requires a Qwen3.5 text target without an MTP head")
    with open(os.path.join(path, "config.json"), encoding="utf-8") as stream:
        config = Qwen38DSparkConfig.from_dict(json.load(stream))
    backbone = text.model
    layer_ids = config.target_layer_ids
    if (
        config.block_size != 7 or config.hidden_size != text.config.hidden_size
        or config.vocab_size != text.config.vocab_size
        or not 0 <= config.mask_token_id < config.vocab_size
        or not layer_ids or len(set(layer_ids)) != len(layer_ids)
        or any(not backbone.start_layer <= i < backbone.end_layer for i in layer_ids)
    ):
        raise ValueError("DSpark checkpoint has incompatible width, vocabulary or target taps")
    count = config.block_size if speculative_num_draft_tokens is None else speculative_num_draft_tokens
    if type(count) is not int or not 1 <= count <= config.block_size:
        raise ValueError("speculative_num_draft_tokens must fit the checkpoint proposal range")
    # A nonempty context plus one complete anchor/candidate verify window is
    # required by startup profiling. This does not set request prompt lengths.
    if not count + 2 <= model_max_length <= min(text.max_model_len, config.max_position_embeddings):
        raise ValueError("DSpark serving length must fit the target and draft context windows")
    embed, head = backbone.embed_tokens, text.lm_head
    if (
        embed.weight.shape != (config.vocab_size, config.hidden_size)
        or head.weight.shape != embed.weight.shape
        or embed.weight.dtype != torch.bfloat16 or head.weight.dtype != torch.bfloat16
        or embed.weight.device.type != "cuda" or head.weight.device != embed.weight.device
    ):
        raise ValueError("DSpark requires compatible BF16 target embedding/head on CUDA")
    state = text.ssm_cache_config
    if state.dtype != torch.float32 or state.conv_state_dtype != torch.bfloat16:
        raise ValueError("DSpark requires FP32 temporal and BF16 conv state")
    index = _safetensors_index(path)
    if not index:
        raise FileNotFoundError("DSpark directory contains no safetensors weights")
    weights = LazySafetensors(index)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        draft = Qwen38DSpark(
            config, embed=embed, lm_head=head, speculative_num_draft_tokens=count
        ).eval()
        if model_max_length > draft.rotary_emb.cos_sin_cache.shape[0]:
            raise ValueError("DSpark serving length exceeds the draft RoPE cache")
        draft.load_weights(weights)
        if any(p.dtype != torch.bfloat16 or p.device != embed.weight.device
               for p in draft.parameters()):
            raise ValueError("DSpark parameters must share the target BF16 device")
        return draft
    finally:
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
        # Encoder-disaggregation role flags, threaded explicitly from the
        # entrypoint (gllm.disagg.config.DisaggConfig) rather than read from the
        # environment. Set before ``load_config`` stamps them onto ``self.config``.
        self.skip_visual = skip_visual
        self.skip_language = skip_language
        self.load_config()
        self.load_format = load_format

    def _start_prefetch(self, shard_paths) -> None:
        """Warm the page cache for the shards this rank will read."""
        try:
            from gllm.distributed.parallel_state import get_local_rank, get_tp_size

            rank, world = get_local_rank(), get_tp_size()
        except Exception:
            rank, world = 0, 1
        _prefetch_shards(list(shard_paths), rank=rank, world_size=world)

    def load_safetensors(self, path):
        index = _safetensors_index(path)
        if not index:
            return False
        self._start_prefetch(shard for shard, _ in index.values())
        self.weights = LazySafetensors(index)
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
        # See ``gllm.disagg.config.DisaggConfig``.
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

    def load_model(self, mp_load_progress=None):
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
            model.load_weights(self.weights, mp_load_progress)
            # Release lazily-opened safetensors handles / mmaps now that every
            # parameter has been copied to the GPU.
            if isinstance(self.weights, LazySafetensors):
                self.weights.close()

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
