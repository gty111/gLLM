"""A prompt's media split into items the engine core caches by content, and
the items a plan names encoded together across requests."""
from types import SimpleNamespace

import torch

from gllm.models.qwen3_vl import Qwen3VLForConditionalGeneration
from gllm.multimodal.batching import MediaField, MediaLayout
from gllm.multimodal.media import media_key
from gllm.multimodal.mixin import MmMixin
from mm_reference import paged

IMAGE, VIDEO = 126, 127


def runner(budget, encode, tokens=None):
    instance = MmMixin()
    instance.model = Qwen3VLForConditionalGeneration.__new__(Qwen3VLForConditionalGeneration)
    torch.nn.Module.__init__(instance.model)
    instance.model.visual = SimpleNamespace(spatial_merge_size=1)
    instance.model.embed_multimodal = encode
    instance.model.config = SimpleNamespace(image_token_id=IMAGE, video_token_id=VIDEO, **(tokens or {}))
    instance.max_num_batched_tokens = budget
    instance._mm_pool = torch.zeros((32, 2, 1), dtype=torch.long)
    instance._mm_rows_per_slot = 2
    return instance


def request(instance, seq_id, ids, mm_input, hashes=None, prompt_order=False):
    """A request as admitted: its media laid out in items."""
    ids = torch.tensor(ids)
    seq = SimpleNamespace(seq_id=seq_id, _mm_precomputed=dict(
        mm_input=mm_input, input_ids_cpu=ids, is_multimodal_cpu=ids >= 125,
        mm_bundle_key=b"bundle%d" % seq_id))
    instance._mm_layout(seq, hashes, prompt_order)
    return seq


def images(*sizes, start=0):
    return dict(
        pixel_values=torch.arange(start, start + sum(sizes)).view(-1, 1),
        image_grid_thw=torch.tensor([[1, 1, size] for size in sizes]),
    )


def encodes_for(*seqs, first=0):
    """Every item of ``seqs`` named for encoding, in fresh slots."""
    out, slot = [], first
    for seq in seqs:
        for idx, rows in enumerate(seq._media.rows):
            n = -(-rows // 2)
            out.append((seq, idx, list(range(slot, slot + n))))
            slot += n
    return out


def rows_of(instance, slots, rows):
    pool = instance._mm_pool
    return [int(pool[slots[j // 2], j % 2, 0]) for j in range(rows)]


def test_items_from_several_requests_share_one_encoder_call():
    calls = []

    def encode(pixel_values, image_grid_thw):
        sizes = image_grid_thw.prod(-1).tolist()
        calls.append(sizes)
        return pixel_values.clone().split(sizes)

    instance = runner(16, encode)
    first = request(instance, 1, [1, IMAGE, IMAGE, 2, IMAGE, IMAGE, IMAGE], images(2, 3),
                    hashes=[b"a" * 8, b"b" * 8])
    second = request(instance, 2, [IMAGE] * 4 + [5], images(4, start=10), hashes=[b"c" * 8])
    assert first._media.rows == [2, 3] and first._media.spans == [(1, 3), (4, 7)]
    assert first._media.keys == [media_key(b"a" * 8), media_key(b"b" * 8)]
    encodes = encodes_for(first, second)
    instance._mm_run_encodes(encodes)
    assert calls == [[2, 3, 4]]
    got = [rows_of(instance, slots, seq._media.rows[idx]) for seq, idx, slots in encodes]
    assert got == [[0, 1], [2, 3, 4], [10, 11, 12, 13]]


def test_patch_budget_and_oom_fall_back_to_single_items():
    calls = []

    def encode(pixel_values, image_grid_thw):
        calls.append(pixel_values.shape[0])
        if image_grid_thw.shape[0] > 1:
            raise torch.OutOfMemoryError("test encoder allocation failure")
        return (pixel_values.clone(),)

    instance = runner(6, encode)
    seqs = [request(instance, i + 1, [IMAGE] * n, images(n, start=10 * i), hashes=[bytes([i]) * 8])
            for i, n in enumerate((10, 3, 2))]
    encodes = encodes_for(*seqs)
    instance._mm_run_encodes(encodes)
    # The large item alone (over budget), then the rest together, retried
    # one by one after the encoder ran out of memory.
    assert calls == [10, 5, 3, 2]
    assert rows_of(instance, encodes[2][2], 2) == [20, 21]


def test_items_follow_the_prompt_across_modalities():
    calls = []

    def encode(**inputs):
        video = "video_grid_thw" in inputs
        grids = inputs["video_grid_thw" if video else "image_grid_thw"]
        pixels = inputs["pixel_values_videos" if video else "pixel_values"]
        sizes = grids.prod(-1).tolist()
        calls.append((video, sizes))
        return pixels.split(sizes)

    instance = runner(16, encode)
    mm_input = {
        "pixel_values_videos": torch.full((3, 1), 9),
        "video_grid_thw": torch.tensor([[1, 1, 3]]),
        **images(2),
    }
    # The video comes first in the prompt; digests are in prompt order.
    seq = request(instance, 1, [VIDEO] * 3 + [5] + [IMAGE] * 2, mm_input,
                  hashes=[b"v" * 8, b"i" * 8], prompt_order=True)
    media = seq._media
    assert media.spans == [(0, 3), (4, 6)] and media.rows == [3, 2]
    assert media.keys == [media_key(b"v" * 8), media_key(b"i" * 8)]
    encodes = encodes_for(seq)
    instance._mm_run_encodes(encodes)
    assert sorted(calls) == [(False, [2]), (True, [3])]
    reads = [slots for _, _, slots in encodes]
    page, off = paged(media, reads, 0, 5, 2)
    assert instance._mm_pool[page, off, 0].tolist() == [9, 9, 9, 0, 1]


def test_shared_fields_partition_incompatible_media():
    calls = []

    def describe(inputs):
        return [MediaLayout("custom", (1,), {
            "features": MediaField("stack"),
            "scale": MediaField("shared"),
        })]

    def encode(features, scale):
        calls.append((features.shape[0], scale.item()))
        return tuple((features * scale).unsqueeze(1))

    instance = runner(16, encode, tokens={"custom_token_id": 125})
    instance.model.multimodal_batch_layout = describe
    seqs = [
        request(instance, i + 1, [125], {"features": torch.ones(1, 1, dtype=torch.long),
                                         "scale": torch.tensor(scale)}, hashes=[bytes([i + 1]) * 8])
        for i, scale in enumerate((2, 2, 3))
    ]
    encodes = encodes_for(*seqs)
    instance._mm_run_encodes(encodes)
    assert sorted(calls) == [(1, 3), (2, 2)]
    assert [rows_of(instance, slots, 1) for _, _, slots in encodes] == [[2], [2], [3]]


def test_prompt_without_a_per_item_split_is_one_item():
    instance = runner(16, None)
    instance.model.multimodal_batch_layout = lambda inputs: []
    seq = request(instance, 1, [1, IMAGE, IMAGE, 2, VIDEO], images(2), hashes=[b"a" * 8])
    assert seq._media.rows == [3] and seq._media.encode == [None] and seq._mm_parts is None
    assert seq._media.keys == [media_key(b"bundle1")]
