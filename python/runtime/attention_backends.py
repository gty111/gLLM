"""Choose the attention kernels that run on this worker's GPU.

A wheel may import and still hold no kernel for the GPU, so the choice of a
paged-KV backend rests on launching it once.
"""

import gc
from typing import Tuple

import torch
from logger import logger

from gllm.layers.attention.qkv_backends import QKVAttentionBackend, create_qkv_attention_backend

# FlashMLA's kernels read pages of this many tokens.
_FLASHMLA_PAGE_SIZE = 64


def _unsupported(name: str, capability: Tuple[int, int]) -> str:
    """Why ``name`` has no paged-KV kernel for ``capability``, or ``""``."""
    major = capability[0]
    if name == "flashinfer" and major == 8:
        return "TRT-LLM/XQA paged KV is unsupported on SM8x"
    if name == "fa3" and major not in (8, 9):
        return "SGL kernel FlashAttention-3 requires SM8x or SM90"
    if name == "fa4" and major not in (9, 10, 11):
        return f"paged KV is unsupported on SM{capability[0]}{capability[1]}"
    return ""


def select_qkv_backend(
    requested: str, model_max_length: int, max_running_seqs: int, page_size: int
) -> QKVAttentionBackend:
    """The first paged-KV backend that runs here: ``requested``, then the
    others."""
    capability = torch.cuda.get_device_capability()
    order = ("fa3", "fa4", "flashinfer") if capability[0] == 8 else ("fa4", "flashinfer", "fa3")
    if requested != "auto":
        order = (requested, *(name for name in order if name != requested))
    errors = {}
    for name in order:
        errors[name] = _unsupported(name, capability)
        if errors[name]:
            continue
        try:
            backend = create_qkv_attention_backend(name, model_max_length, max_running_seqs)
            if name in ("flashinfer", "fa3"):
                backend.smoke_test(page_size)
        except Exception as exc:  # noqa: BLE001 - backend probe boundary
            errors[name] = str(exc)
            backend = None
            gc.collect()
            torch.cuda.empty_cache()
            continue
        if requested not in ("auto", name):
            logger.warning(f"Attention backend {requested} does not run here "
                           f"({errors[requested]}); using {name}")
        logger.info(f"Attention backend: {name} (requested {requested}, compute capability "
                    f"SM{capability[0]}{capability[1]})")
        return backend
    details = "; ".join(f"{name}: {why}" for name, why in errors.items())
    raise RuntimeError(f"No runnable paged-QKV attention backend was found "
                       f"(requested {requested!r}; {details})")


def select_mla_decode_backend(requested: str, page_size: int) -> Tuple[str, int]:
    """The MLA decode kernel, ``requested`` or Triton's when that one does not
    run here, and the page size it needs."""
    capability = torch.cuda.get_device_capability()
    error = None
    if requested == "fa4" and capability[0] not in (10, 11):
        error = f"absorbed MLA is unsupported on SM{capability[0]}{capability[1]}"
    elif requested == "flashmla" and capability != (9, 0):
        error = "its dense decode runs on SM90 only"
    else:
        try:
            if requested == "fa4":
                from flash_attn.cute import flash_attn_varlen_func  # noqa: F401
            elif requested == "flashmla":
                from sgl_kernel.flash_mla import (  # noqa: F401
                    flash_mla_with_kvcache,
                    get_mla_metadata,
                )
        except Exception as exc:  # noqa: BLE001 - backend probe boundary
            error = str(exc)
    if error is not None:
        logger.warning(f"MLA decode backend {requested} does not run here ({error}); using triton")
        return "triton", page_size
    if requested == "flashmla" and page_size != _FLASHMLA_PAGE_SIZE:
        logger.info(f"MLA decode backend flashmla: page size {page_size} -> {_FLASHMLA_PAGE_SIZE}")
        page_size = _FLASHMLA_PAGE_SIZE
    return requested, page_size


def select_vision_backend(vision_config, requested: str, dtype: torch.dtype) -> str:
    """The vision tower's attention kernel, validated for the tower's head
    shape. Vision attention has no KV cache, so the choice is independent of
    the language model's."""
    from gllm.layers.ops.flash_attn_compat import resolve_varlen_backend

    hidden = getattr(vision_config, "hidden_size", None) or getattr(vision_config, "vt_hidden_size")
    heads = getattr(vision_config, "num_heads", None) or getattr(vision_config, "vt_num_attention_heads")
    resolved, skipped = resolve_varlen_backend(
        requested, heads, hidden // heads, dtype,
        torch.device("cuda", torch.cuda.current_device()),
    )
    for name, why in skipped.items():
        logger.warning(f"Vision attention backend {name} skipped: {why}")
    logger.info(f"Vision attention backend: {resolved} (requested {requested})")
    return resolved


def check_vision_backend(model, backend: str) -> None:
    """Fail when a vision tower's attention layers were not built with
    ``backend`` (a constructor that drops the argument silently falls back to
    its default kernel)."""
    visual = getattr(model, "visual", None)
    if visual is None:
        return
    built = {
        m.attention_backend for m in visual.modules()
        if isinstance(getattr(m, "attention_backend", None), str)
    }
    if built and built != {backend}:
        raise RuntimeError(f"vision tower built with attention backends {sorted(built)}, "
                           f"resolved {backend!r}")
