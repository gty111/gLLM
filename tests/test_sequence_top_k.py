import pytest

from gllm._worker import Request

pytestmark = pytest.mark.core


def _seq(**kw):
    return Request(0, [1, 2, 3], [], output_len=4, **kw)


@pytest.mark.parametrize("top_k", [0, -5, -1])
def test_unrestricted_top_k_is_minus_one(top_k):
    # The front end encodes "no top-k limit" as 0; the samplers and the MTP
    # draft distribution only recognize -1.
    assert _seq(temperature=0.8, top_k=top_k).top_k == -1


def test_restricted_top_k_is_kept():
    assert _seq(temperature=0.8, top_k=20).top_k == 20


def test_greedy_overrides_unrestricted_top_k():
    assert _seq(temperature=0.0, top_k=0).top_k == 1
