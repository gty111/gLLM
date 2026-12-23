"""Multimodal helpers shared by the model worker and the disaggregated
encoder, so both sides agree on what an encoded item looks like."""

from __future__ import annotations

import hashlib
import json
import math
import os


def processor_config_hash(model_path: str) -> str:
    """Deterministic hash of a model's multimodal-processor config (§5.4.4).

    The Encoder runs the full image processor while the LM only keeps config
    scalars; both must agree on pixel preprocessing for the per-item content
    hashes (and thus prefix-cache keys) to match the monolith. We hash the
    on-disk processor/config JSON, which is byte-identical wherever the same
    checkpoint is loaded, and compare it during the discovery handshake;
    a mismatch rejects the connection instead of silently diverging.
    """
    candidates = (
        "preprocessor_config.json",
        "processor_config.json",
        "config.json",
    )
    h = hashlib.sha256()
    found = False
    for fn in candidates:
        p = os.path.join(model_path, fn)
        if not os.path.exists(p):
            continue
        try:
            with open(p, "rb") as f:
                data = f.read()
        except OSError:
            continue
        h.update(fn.encode())
        h.update(b"\0")
        h.update(data)
        found = True
    if not found:
        # No config on disk (e.g. dummy load) -- fall back to the path so two
        # processes pointed at the same checkpoint still agree.
        h.update(os.path.abspath(model_path).encode())
    return h.hexdigest()


def media_row_width(config, hidden_size=None) -> int:
    """Width of one encoded media row, as the model worker stores it and
    the encoder writes it: the vision output with any deepstack levels
    concatenated, or ``hidden_size`` for a vision tower without its own
    output width."""
    vision = getattr(config, "vision_config", None)
    out = getattr(vision, "out_hidden_size", None)
    if out is None:
        if hidden_size is None:
            raise ValueError("the vision config has no out_hidden_size")
        return int(hidden_size)
    return int(out * (1 + len(getattr(vision, "deepstack_visual_indexes", None) or [])))


def image_pixel_limit(model_path: str) -> int:
    """The most pixels the checkpoint's image processor keeps of an image."""
    from transformers.utils import cached_file

    for name in ("preprocessor_config.json", "processor_config.json"):
        path = cached_file(
            model_path, name,
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
        if path is None:
            continue
        with open(path, encoding="utf-8") as stream:
            config = json.load(stream)
        config = config.get("image_processor", config)
        size = config.get("size")
        limit = config.get("max_pixels") or (size.get("longest_edge") if isinstance(size, dict) else None)
        if limit:
            return int(limit)
    return 28 * 28 * 1280  # the Qwen2-VL processor's default


def profile_images(vision_config, max_pixels: int, count: int) -> dict:
    """Encoder input of ``count`` blank square images at the pixel limit,
    shaped as the Qwen-VL image processors produce it."""
    import torch

    patch, merge = vision_config.patch_size, vision_config.spatial_merge_size
    side = max(1, math.isqrt(max_pixels) // (patch * merge)) * merge
    channels = getattr(vision_config, "in_channels", None) or getattr(vision_config, "in_chans", 3)
    width = channels * vision_config.temporal_patch_size * patch * patch
    return {
        "pixel_values": torch.zeros(count * side * side, width),
        "image_grid_thw": torch.tensor([[1, side, side]] * count),
    }
