"""The encoder's Rust image preprocessing matches the Python processor bit for
bit: same ``pixel_values`` (dtype included), same ``image_grid_thw``, so the
content hash an encoder reports does not depend on which path ran."""

import base64
import glob
import io
import os

import numpy as np
import pytest
import torch
from PIL import Image

from gllm.multimodal.mixin import _build_item_content_hash
from gllm.runtime.model_runner import apply_mm_processor_pixels
from gllm.runtime.vision_encoder_runner import (
    VisionEncoderRunner,
    _reference_bytes,
    _rust_image_preprocessor,
)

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


def _python_runner(min_pixels, max_pixels):
    """A runner without the vision tower, holding both processors."""
    from transformers import AutoProcessor

    runner = VisionEncoderRunner.__new__(VisionEncoderRunner)
    proc = AutoProcessor.from_pretrained(MODEL, use_fast=True)
    runner.image_processor = proc.image_processor
    apply_mm_processor_pixels(
        proc.image_processor, proc.video_processor,
        min_pixels=min_pixels, max_pixels=max_pixels,
    )
    return runner


@pytest.mark.parametrize(
    "min_pixels,max_pixels",
    [(None, None), (None, 256 * 28 * 28), (64 * 28 * 28, 512 * 32 * 32)],
)
def test_rust_preprocess_matches_python(tmp_path, min_pixels, max_pixels):
    runner = _python_runner(min_pixels, max_pixels)
    prep = _rust_image_preprocessor(MODEL, min_pixels, max_pixels)
    assert prep is not None
    for name, data in _images().items():
        path = tmp_path / name
        path.write_bytes(data)
        runner.image_prep = None
        ref, ref_grid = runner.run_processor(str(path), "image")
        runner.image_prep = prep
        got = runner._rust_image(data)
        if name.endswith(".jpg") and not prep.turbojpeg:
            # The pure-Rust JPEG decoder is off by a few levels: such an
            # image must stay on the Python path, and read the same bytes.
            assert got is None, name
            mm, grid = runner.run_processor(str(path), "image")
            assert torch.equal(mm["pixel_values"], ref["pixel_values"]), name
            continue
        mm, grid = got
        # The reference path through run_processor takes the Rust result.
        assert torch.equal(runner.run_processor(str(path), "image")[0]["pixel_values"],
                           mm["pixel_values"]), name
        assert torch.equal(grid, ref_grid.to(torch.int64)), name
        assert mm["pixel_values"].dtype == ref["pixel_values"].dtype, name
        assert torch.equal(mm["pixel_values"], ref["pixel_values"]), name
        assert _build_item_content_hash(mm["pixel_values"], grid) == \
            _build_item_content_hash(ref["pixel_values"], ref_grid), name


def test_reference_forms_read_the_same_bytes(tmp_path):
    data = _images()["rgb.png"]
    path = tmp_path / "a.png"
    path.write_bytes(data)
    b64 = base64.b64encode(data).decode()
    assert _reference_bytes(str(path)) == data
    assert _reference_bytes(b64) == data
    assert _reference_bytes(f"data:image/png;base64,{b64}") == data
    with pytest.raises(ValueError):
        _reference_bytes("not an image §")


def test_non_string_items_stay_in_python():
    runner = _python_runner(None, None)
    runner.image_prep = _rust_image_preprocessor(MODEL, None, None)
    image = Image.new("RGB", (32, 32))
    mm, grid = runner.run_processor(image, "image")
    assert grid.shape == (1, 3) and mm["pixel_values"].shape[0] == int(grid.prod())


def test_hub_ids_stay_in_python():
    assert not os.path.isdir("Qwen/Qwen3.5-0.8B")
    assert _rust_image_preprocessor("Qwen/Qwen3.5-0.8B", None, None) is None
