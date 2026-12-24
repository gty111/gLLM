"""Startup autotuning of FlashInfer kernels.

Several FlashInfer operations (TRT-LLM MoE, dense FP8 GEMMs) ship many
implementations per shape and otherwise pick one by heuristic. Running a
forward inside ``flashinfer.autotune`` benchmarks the candidates for every
token bucket up to that forward's size and keeps the fastest; later calls
outside the context reuse the choice. Results are cached per model,
parallel layout and environment (device, FlashInfer and the CUDA libraries),
so only the first start pays for tuning.
"""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from logger import logger


def _environment() -> dict:
    """What FlashInfer records in a cache file and compares on load. It
    ignores a file from another environment and never overwrites it, so a
    path that did not change along would mean tuning again on every start."""
    import flashinfer

    try:
        from flashinfer.autotuner.autotuner import _collect_metadata
    except ImportError:
        try:
            from flashinfer.autotuner import _collect_metadata
        except ImportError:
            return {
                "flashinfer_version": getattr(flashinfer, "__version__", "unknown"),
                "gpu": torch.cuda.get_device_name(),
            }
    return _collect_metadata()


def _cache_path(model_path: str, tp_rank: int, tp_size: int, max_tokens: int) -> Path:
    config = Path(model_path, "config.json")
    try:
        model_id = config.read_text()
    except OSError:
        model_id = os.path.abspath(model_path)
    key = json.dumps(
        [
            hashlib.sha256(model_id.encode()).hexdigest(),
            _environment(),
            tp_size,
            max_tokens,
        ],
        sort_keys=True,
    )
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    root = Path(os.path.expanduser("~/.cache/gllm/flashinfer_autotune"))
    return root / f"{digest}_tp{tp_rank}.json"


@contextmanager
def flashinfer_autotune(model_path: str, *, tp_rank: int, tp_size: int, max_tokens: int, group=None):
    """Tune FlashInfer kernels used by the forwards run inside this context.

    ``group``, when given, averages timings across tensor-parallel ranks so
    every rank selects the same implementation.
    """
    try:
        from flashinfer.autotuner import autotune, set_autotune_process_group
    except ImportError:
        yield
        return
    path = _cache_path(model_path, tp_rank, tp_size, max_tokens)
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = path.exists()
    logger.info(
        "%s FlashInfer kernel choices (%s)", "Loading" if cached else "Tuning", path
    )
    set_autotune_process_group(group if tp_size > 1 else None)
    try:
        with autotune(True, cache=str(path)):
            yield
    finally:
        set_autotune_process_group(None)
