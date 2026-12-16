"""The encoder's Rust image preprocessing matches the Python processor bit for
bit: same ``pixel_values`` (dtype included), same ``image_grid_thw``, and the
content hash it sends equals the one the Python path computes, so prefix-cache
keys do not depend on which side preprocessed an image."""

import glob
import io

import numpy as np
import pytest
import torch
from PIL import Image

from gllm.multimodal.mixin import _build_item_content_hash
from gllm.runtime.model_runner import apply_mm_processor_pixels

HUB = "/mnt/lustre/hf-models/hub"


def _snapshot(repo):
    snaps = sorted(glob.glob(f"{HUB}/models--{repo}/snapshots/*"))
    return snaps[0] if snaps else None


MODEL = _snapshot("Qwen--Qwen3.5-0.8B")
pytestmark = pytest.mark.skipif(MODEL is None, reason="no Qwen3.5 checkpoint")


def _encode(array, fmt, mode=None, **kw):
    buf = io.BytesIO()
    Image.fromarray(array, mode).save(buf, fmt, **kw)
    return buf.getvalue()


def _images():
    rng = np.random.default_rng(0)
    rgba = rng.integers(0, 256, (97, 131, 4), dtype=np.uint8)
    rgba[..., 3] = rng.choice([0, 128, 255], (97, 131))
    exif = Image.fromarray(rng.integers(0, 256, (60, 200, 3), dtype=np.uint8))
    tags = exif.getexif()
    tags[0x0112] = 6  # rotate 90 on display
    buf = io.BytesIO()
    exif.save(buf, "JPEG", exif=tags, quality=90)
    return {
        "rgb.png": _encode(rng.integers(0, 256, (300, 420, 3), dtype=np.uint8), "PNG"),
        "gray.png": _encode(rng.integers(0, 256, (64, 90), dtype=np.uint8), "PNG"),
        "rgba.png": _encode(rgba, "PNG", "RGBA"),
        "big.webp": _encode(rng.integers(0, 256, (1000, 1500, 3), dtype=np.uint8), "WEBP"),
        "plain.jpg": _encode(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8), "JPEG"),
        "exif.jpg": buf.getvalue(),
    }


@pytest.mark.parametrize(
    "min_pixels,max_pixels",
    [(None, None), (None, 256 * 28 * 28), (64 * 28 * 28, 512 * 32 * 32)],
)
def test_rust_preprocess_matches_python(tmp_path, min_pixels, max_pixels):
    from transformers import AutoProcessor
    from transformers.image_utils import load_images

    from gllm._offline_tokenizer import ImagePreprocessor

    proc = AutoProcessor.from_pretrained(MODEL, use_fast=True)
    apply_mm_processor_pixels(
        proc.image_processor, proc.video_processor,
        min_pixels=min_pixels, max_pixels=max_pixels,
    )
    prep = ImagePreprocessor(MODEL, min_pixels=min_pixels, max_pixels=max_pixels)
    for name, data in _images().items():
        path = tmp_path / name
        path.write_bytes(data)
        ref = proc.image_processor(images=load_images([str(path)]))
        got = prep.preprocess(data)
        if name.endswith(".jpg") and not prep.turbojpeg:
            # The pure-Rust JPEG decoder is off by a few levels: the encoder
            # leaves such an image to the worker's Python processor.
            assert got is None, name
            continue
        pixels, shape, grid, chash = got
        pixels = torch.frombuffer(pixels, dtype=torch.float32).view(shape)
        ref_grid = ref["image_grid_thw"]
        assert grid == ref_grid.flatten().tolist(), name
        assert ref["pixel_values"].dtype == torch.float32, name
        assert torch.equal(pixels, ref["pixel_values"]), name
        assert chash == _build_item_content_hash(ref["pixel_values"], ref_grid), name
