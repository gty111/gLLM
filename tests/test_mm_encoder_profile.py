"""The startup encoder profile packs images at the pixel bound up to one
encoder call's row budget."""
import json
from types import SimpleNamespace

import pytest
import torch

from gllm.multimodal.batching import MediaLayout
from gllm.multimodal.common import image_pixel_limit, profile_images
from gllm.multimodal.mixin import MmMixin

VISION = SimpleNamespace(patch_size=14, spatial_merge_size=2, temporal_patch_size=2, in_channels=3)
MAX_PIXELS = (28 * 10) ** 2
ROWS_PER_IMAGE = 100


class _Model:
    def multimodal_batch_layout(self, mm_input):
        n = len(mm_input["image_grid_thw"])
        return [MediaLayout("image", (ROWS_PER_IMAGE,) * n, {})]

    def embed_multimodal(self, pixel_values, image_grid_thw):
        assert pixel_values.shape[0] == int(image_grid_thw.prod(-1).sum())
        return tuple(torch.zeros(ROWS_PER_IMAGE, 8) for _ in image_grid_thw)


def _profile(budget, monkeypatch, max_pixels=MAX_PIXELS):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    return MmMixin.mm_profile_encoder(SimpleNamespace(
        mm_max_pixels=max_pixels, model=_Model(), max_num_batched_tokens=budget,
        model_loader=SimpleNamespace(config=SimpleNamespace(vision_config=VISION))))


def test_packs_images_up_to_the_row_budget(monkeypatch):
    assert _profile(350, monkeypatch) == 3 * ROWS_PER_IMAGE


def test_one_image_larger_than_the_budget(monkeypatch):
    assert _profile(50, monkeypatch) == ROWS_PER_IMAGE


def test_nothing_without_a_pixel_bound(monkeypatch):
    assert _profile(350, monkeypatch, max_pixels=None) is None


@pytest.mark.parametrize("patch, max_pixels", [(14, 12845056), (16, 16777216), (14, 1003520), (16, 1234567)])
def test_images_are_shaped_like_the_processors_output(patch, max_pixels):
    image_processing = pytest.importorskip("transformers.models.qwen2_vl.image_processing_qwen2_vl")
    from PIL import Image

    processor = image_processing.Qwen2VLImageProcessor(
        patch_size=patch, size={"shortest_edge": 3136, "longest_edge": max_pixels})
    side = int(max_pixels ** 0.5)
    want = processor(images=[Image.new("RGB", (side, side))] * 2, return_tensors="pt")
    vision = SimpleNamespace(**{**vars(VISION), "patch_size": patch})
    got = profile_images(vision, max_pixels, 2)
    assert got["pixel_values"].shape == want["pixel_values"].shape
    assert got["pixel_values"].dtype == want["pixel_values"].dtype
    assert torch.equal(got["image_grid_thw"], want["image_grid_thw"])


@pytest.mark.parametrize("name, config, want", [
    ("preprocessor_config.json", {"max_pixels": 5000, "size": {"longest_edge": 7}}, 5000),
    ("preprocessor_config.json", {"size": {"longest_edge": 6000}}, 6000),
    ("processor_config.json", {"image_processor": {"size": {"longest_edge": 7000}}}, 7000),
    ("preprocessor_config.json", {}, 28 * 28 * 1280),
])
def test_pixel_limit_comes_from_the_processor_config(tmp_path, name, config, want):
    (tmp_path / name).write_text(json.dumps(config))
    assert image_pixel_limit(str(tmp_path)) == want
