"""Rotary segment tables reproduce the full-prompt Qwen-VL positions."""
import random
from types import SimpleNamespace

import numpy as np
import pytest

from gllm.layers.rotary_embedding import MRotaryEmbedding
from gllm.multimodal import mrope

IMG, VID = 151655, 151656


def _prompt(rng):
    """Random text runs interleaved with images and videos (merge size 2)."""
    tokens, images, videos = [], [], []
    for _ in range(rng.randint(0, 4)):
        tokens += [rng.randint(0, 1000) for _ in range(rng.randint(0, 6))]
        t = 1 if rng.random() < .5 else rng.randint(1, 4)
        h, w = 2 * rng.randint(1, 4), 2 * rng.randint(1, 4)
        if t == 1 and rng.random() < .6:
            images.append([1, h, w])
            tokens += [IMG] * (h * w // 4)
        else:
            videos.append([t, h, w])
            tokens += [VID] * (t * h * w // 4)
    tokens += [rng.randint(0, 1000) for _ in range(rng.randint(0, 6))]
    return tokens or [5], images, videos


@pytest.mark.parametrize("tps", [1.0, 2.0, 0.5])
def test_segments_match_full_prompt_positions(tps):
    config = SimpleNamespace(
        image_token_id=IMG, video_token_id=VID,
        vision_config=SimpleNamespace(spatial_merge_size=2, tokens_per_second=tps))
    rng = random.Random(int(tps * 10))
    for _ in range(300):
        tokens, images, videos = _prompt(rng)
        ref, delta = MRotaryEmbedding.get_input_positions(
            tokens, config, images or None, videos or None, None)
        table, got_delta = mrope.segments(
            tokens, images, videos, image_token_id=IMG, video_token_id=VID,
            spatial_merge_size=2, tokens_per_second=tps)
        assert got_delta == delta
        n = len(tokens)
        full = mrope.span_positions(table, 0, n + 5, tokens_per_second=tps)
        assert np.array_equal(full[:, :n], ref.numpy())
        # Past the prompt (outputs prefilled again) text keeps the offset.
        assert (full[:, n:] == np.arange(n, n + 5) + delta).all()
        start = rng.randint(0, n)
        end = rng.randint(start, n + 5)
        assert np.array_equal(
            mrope.span_positions(table, start, end, tokens_per_second=tps), full[:, start:end])


def test_missing_placeholder_is_an_error():
    with pytest.raises(ValueError):
        mrope.segments([1, 2], [[1, 2, 2]], [], image_token_id=IMG, video_token_id=VID,
                       spatial_merge_size=2)


def test_front_end_table_matches_the_worker():
    """The Rust front end computes the same table and offset the worker would."""
    native = pytest.importorskip("gllm._offline_tokenizer")
    for tps in (1.0, 2.0, 0.5):
        rng = random.Random(100 + int(tps * 10))
        for _ in range(200):
            tokens, images, videos = _prompt(rng)
            kw = dict(image_token_id=IMG, video_token_id=VID, spatial_merge_size=2,
                      tokens_per_second=tps)
            table, delta = mrope.segments(tokens, images, videos, **kw)
            got_table, got_delta = native.mrope_segments(tokens, images, videos, **kw)
            assert got_table == table.reshape(-1).tolist() and got_delta == delta


def test_request_carries_the_front_end_table():
    import msgspec

    from gllm.distributed.wire import Mrope, Request, seq_from_request

    req = Request(7, [1, 9, 9, 9, 9, 2], [0], 4, 4, 64, False, 1.0, 1.0, 1, 1.0,
                  mrope=Mrope([1, 1, 2, 2, 0], -2))
    req = msgspec.msgpack.decode(msgspec.msgpack.encode(req), type=Request)
    seq = seq_from_request(req)
    assert seq.mrope_table.tolist() == [[1, 1, 2, 2, 0]] and seq.mrope_delta == -2
    plain = seq_from_request(Request(8, [1, 2], [0], 4, 4, 64, False, 1.0, 1.0, 1, 1.0))
    assert getattr(plain, "mrope_table", None) is None
