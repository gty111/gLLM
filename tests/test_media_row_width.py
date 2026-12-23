"""The model worker and the encoder agree on an encoded media row's width."""
from types import SimpleNamespace

import pytest

from gllm.multimodal.common import media_row_width


def test_deepstack_levels_widen_the_row():
    config = SimpleNamespace(vision_config=SimpleNamespace(
        out_hidden_size=8, deepstack_visual_indexes=[3, 6, 9]))
    assert media_row_width(config) == media_row_width(config, 99) == 32


def test_without_an_output_width_the_row_is_the_hidden_size():
    config = SimpleNamespace(vision_config=SimpleNamespace())
    assert media_row_width(config, 16) == 16
    with pytest.raises(ValueError):
        media_row_width(config)
