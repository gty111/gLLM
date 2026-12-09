from types import SimpleNamespace

import torch

from gllm.models.qwen3_vl import Qwen3VLForConditionalGeneration
from gllm.multimodal.batching import MediaField, MediaLayout
from gllm.multimodal.mixin import MmMixin, MultiModalEmbeddingCache


def image_work(key, *image_sizes):
    return dict(
        kind="uncached",
        mm_bundle_key=key,
        mm_input=dict(
            pixel_values=torch.arange(sum(image_sizes)).view(-1, 1),
            image_grid_thw=torch.tensor([[1, 1, size] for size in image_sizes]),
        ),
    )


def runner(budget, encode):
    instance = MmMixin()
    instance.model = Qwen3VLForConditionalGeneration.__new__(Qwen3VLForConditionalGeneration)
    torch.nn.Module.__init__(instance.model)
    instance.model.visual = SimpleNamespace(spatial_merge_size=1)
    instance.model.embed_multimodal = encode
    instance.mm_embed_cache = MultiModalEmbeddingCache()
    instance.max_num_batched_tokens = budget
    return instance


def test_batch_preserves_request_and_image_order_and_reuses_cached_embeddings():
    calls = []

    def encode(pixel_values, image_grid_thw):
        sizes = image_grid_thw.prod(-1).tolist()
        calls.append(sizes)
        return pixel_values.clone().split(sizes)

    instance = runner(16, encode)
    first = image_work(b"first", 2, 3)
    second = image_work(b"second", 4)
    disaggregated = dict(image_work(b"disagg", 1), visual_rows=torch.ones(1, 1))
    cached = (torch.ones(1, 1),)
    instance.mm_embed_cache.put(b"cached", cached)
    result = instance._mm_batch_prefill_media(
        [first, image_work(b"cached", 1), disaggregated, second, first]
    )
    assert calls == [[2, 3, 4]]
    assert result[1] is cached
    assert 2 not in result
    assert result[0] is result[4]
    assert [item.flatten().tolist() for item in result[0]] == [[0, 1], [2, 3, 4]]
    assert result[3][0].flatten().tolist() == [0, 1, 2, 3]
    first_image = result[0][0]
    assert first_image.untyped_storage().nbytes() == first_image.nbytes
    assert instance.mm_embed_cache.get(b"second") is result[3]


def test_patch_budget_and_oom_leave_requests_for_individual_encoding():
    calls = []

    def encode(pixel_values, image_grid_thw):
        calls.append(pixel_values.shape[0])
        raise torch.OutOfMemoryError("test encoder allocation failure")

    instance = runner(6, encode)
    works = [image_work(b"large", 10), image_work(b"first", 3), image_work(b"second", 2)]
    assert instance._mm_batch_prefill_media(works) == {0: None, 1: None, 2: None}
    assert calls == [5]
    assert len(instance.mm_embed_cache._cache) == 0


def test_mixed_requests_reassemble_embeddings_in_model_order():
    calls = []

    def encode(**inputs):
        video = "video_grid_thw" in inputs
        grids = inputs["video_grid_thw" if video else "image_grid_thw"]
        pixels = inputs["pixel_values_videos" if video else "pixel_values"]
        sizes = grids.prod(-1).tolist()
        calls.append((video, sizes))
        return pixels.split(sizes)

    instance = runner(16, encode)
    mixed = image_work(b"mixed", 2)
    mixed["mm_input"] = {
        "pixel_values_videos": torch.full((3, 1), 9),
        "video_grid_thw": torch.tensor([[1, 1, 3]]),
        **mixed["mm_input"],
    }
    result = instance._mm_batch_prefill_media([mixed, image_work(b"image", 4)])
    assert calls == [(False, [2, 4]), (True, [3])]
    assert [item.flatten().tolist() for item in result[0]] == [[9, 9, 9], [0, 1]]
    assert result[1][0].flatten().tolist() == [0, 1, 2, 3]


def test_shared_fields_partition_incompatible_media():
    calls = []

    def describe(inputs):
        return [MediaLayout("custom", (1,), {
            "features": MediaField("stack"),
            "scale": MediaField("shared"),
        })]

    def encode(features, scale):
        calls.append((features.shape[0], scale.item()))
        return tuple(features * scale)

    instance = runner(16, encode)
    instance.model.multimodal_batch_layout = describe
    works = [
        dict(kind="uncached", mm_input={"features": torch.ones(1, 1), "scale": torch.tensor(scale)})
        for scale in (2, 2, 3)
    ]
    result = instance._mm_batch_prefill_media(works)
    assert calls == [(2, 2)]
    assert result[0][0].item() == result[1][0].item() == 2
    assert result[2] is None
