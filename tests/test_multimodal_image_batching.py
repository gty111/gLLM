"""The media items a plan names, grouped into encoder calls across requests
and written to their slots."""
from types import SimpleNamespace

import pytest
import torch

import frontend_wire
from gllm._worker import EngineCore
from gllm.multimodal.mixin import MmMixin
from mm_slots import media_key

IMAGE, VIDEO = 126, 127


def runner(encode):
    instance = MmMixin()
    instance.model = SimpleNamespace(embed_multimodal=encode)
    instance._mm_pool = torch.zeros((64, 2, 1))
    instance._mm_rows_per_slot = 2
    return instance


def item(kind, size, first):
    """An image or video of ``size`` patches valued ``first``, ``first + 1``..."""
    pixels = torch.arange(first, first + size, dtype=torch.float32).view(-1, 1)
    names = ("pixel_values", "image_grid_thw") if kind == IMAGE else ("pixel_values_videos", "video_grid_thw")
    return dict(zip(names, (pixels, torch.tensor([[1, 1, size]]))))


def encoder(calls, limit=None):
    def encode(**inputs):
        video = "video_grid_thw" in inputs
        sizes = inputs["video_grid_thw" if video else "image_grid_thw"].prod(-1).tolist()
        calls.append((video, sizes))
        if limit is not None and len(sizes) > limit:
            raise torch.OutOfMemoryError("test encoder allocation failure")
        return inputs["pixel_values_videos" if video else "pixel_values"].split(sizes)
    return encode


def rows_of(instance, slots, rows):
    pool = instance._mm_pool
    return [int(pool[slots[j // 2], j % 2, 0]) for j in range(rows)]


def test_a_calls_items_land_in_their_slots():
    calls = []
    instance = runner(encoder(calls))
    first = SimpleNamespace(mm_contents=[item(IMAGE, 2, 0), item(IMAGE, 3, 2)])
    second = SimpleNamespace(mm_contents=[item(IMAGE, 4, 10)])
    instance._mm_encode([(first, 0, 2, [5]), (first, 1, 3, [0, 3]), (second, 0, 4, [2, 1])])
    assert calls == [(False, [2, 3, 4])]
    assert rows_of(instance, [5], 2) == [0, 1]
    assert rows_of(instance, [0, 3], 3) == [2, 3, 4]
    assert rows_of(instance, [2, 1], 4) == [10, 11, 12, 13]


def test_out_of_memory_retries_the_items_alone(monkeypatch):
    calls = []
    instance = runner(encoder(calls, limit=1))
    seq = SimpleNamespace(mm_contents=[item(IMAGE, 3, 0), item(IMAGE, 2, 20)])
    call = [(seq, 0, 3, [0, 1]), (seq, 1, 2, [2])]
    instance._mm_encode(call)
    assert calls == [(False, [3, 2]), (False, [3]), (False, [2])]
    assert rows_of(instance, [2], 2) == [20, 21]
    # The other ranks of a TP group would not follow.
    monkeypatch.setattr("gllm.multimodal.mixin.get_tp_size", lambda: 2)
    with pytest.raises(torch.OutOfMemoryError):
        instance._mm_encode(call)


def test_an_encoder_that_disagrees_with_the_prompt_is_an_error():
    instance = runner(encoder([]))
    seq = SimpleNamespace(mm_contents=[item(IMAGE, 3, 0)])
    with pytest.raises(ValueError, match="visual embedding rows"):
        instance._mm_encode([(seq, 0, 4, [0, 1])])


def _record(seq_id, tokens, items):
    """A request as the front end sends it, ``items`` as ``(kind, first
    position, inputs)``; and where its media go."""
    media, layout, pos, of, row = [], [], [], [], []
    for i, (kind, at, inputs) in enumerate(items):
        tensors = [
            frontend_wire.Tensor(name, str(t.dtype).removeprefix("torch."), list(t.shape), t.numpy().tobytes())
            for name, t in inputs.items()
        ]
        n = len(next(iter(inputs.values())))
        digest = bytes([seq_id, i + 1]) * 16
        media.append(frontend_wire.MediaItem("image" if kind == IMAGE else "video", None, tensors, digest, [(at, n)]))
        layout.append((media_key(digest), n, at, at + n))
        pos += range(at, at + n)
        of += [i] * n
        row += range(n)
    record = frontend_wire.received(frontend_wire.Request(
        seq_id, tokens, [2], 4, None, 0, False, 0.0, 1.0, 0, 1.0, media=media, hash_token_ids=tokens))
    return record, dict(media=layout, placeholders=(pos, of, row))


def test_the_core_groups_a_steps_items_across_requests():
    """One call per modality, up to the step's token budget."""
    core = EngineCore(
        page_size=4, num_pages=64, prefix_cache=False, maxd=4, maxp=24, max_num_batched_tokens=24,
        minp=1, iterp=1, init_new_token_ratio=0.7, min_new_token_ratio=0.1,
        schedule_method="chunked_prefill", table_rows=4,
    )
    core.register_mm(1, 2)
    core.set_mm_rows([IMAGE, VIDEO], False, 1.0, False)
    for args in (
        (1, [VIDEO] * 3 + [5] + [IMAGE] * 2, [(VIDEO, 0, item(VIDEO, 3, 0)), (IMAGE, 4, item(IMAGE, 2, 10))]),
        (2, [4] + [IMAGE] * 5, [(IMAGE, 1, item(IMAGE, 5, 20))]),
    ):
        record, layout = _record(*args)
        core.add_request(record, **layout)
    calls = []
    instance = runner(encoder(calls))
    seen = []

    class Runner:
        def launch(self, data, released, admitted, rows, encodes):
            seen.extend(encodes)
            self.rows = len(rows)

        def collect(self, step):
            return [[7]] * self.rows

    core.tick(Runner())
    for call in seen:
        instance._mm_encode(call)
    assert calls == [(False, [2, 5]), (True, [3])]
    got = {(seq.seq_id, at): rows_of(instance, slots, rows) for call in seen for seq, at, rows, slots in call}
    assert got == {(1, 0): [0, 1, 2], (1, 1): [10, 11], (2, 0): [20, 21, 22, 23, 24]}
