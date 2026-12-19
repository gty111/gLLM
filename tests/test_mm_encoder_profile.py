"""The startup encoder profile packs images at the pixel bound up to one
encoder call's row budget."""
from types import SimpleNamespace

import torch

from gllm.multimodal.batching import MediaLayout
from gllm.multimodal.mixin import MmMixin

ROWS_PER_IMAGE = 300


class _Processor:
    max_pixels = 1 << 20
    size = {}

    def __init__(self):
        self.calls = []

    def __call__(self, images, return_tensors):
        self.calls.append(len(images))
        return {"pixel_values": torch.zeros(len(images) * 4, 2)}


class _Model:
    def multimodal_batch_layout(self, mm_input):
        n = mm_input["pixel_values"].shape[0] // 4
        return [MediaLayout("image", (ROWS_PER_IMAGE,) * n, {})]

    def embed_multimodal(self, pixel_values):
        return tuple(torch.zeros(ROWS_PER_IMAGE, 8) for _ in range(pixel_values.shape[0] // 4))


def _runner(budget, processor):
    return SimpleNamespace(image_processor=processor, model=_Model(), max_num_batched_tokens=budget)


def _profile(runner, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    return MmMixin.mm_profile_encoder(runner)


def test_packs_images_up_to_the_row_budget(monkeypatch):
    processor = _Processor()
    assert _profile(_runner(1000, processor), monkeypatch) == 3 * ROWS_PER_IMAGE
    assert processor.calls == [1, 3]


def test_one_image_larger_than_the_budget(monkeypatch):
    assert _profile(_runner(100, _Processor()), monkeypatch) == ROWS_PER_IMAGE


def test_nothing_without_an_image_processor(monkeypatch):
    assert _profile(_runner(1000, None), monkeypatch) is None
