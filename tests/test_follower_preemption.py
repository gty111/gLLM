"""A later pipeline stage's records of requests."""
import numpy as np
import pytest

from frontend_wire import encode_registers
from gllm._worker import Followers, Request

pytestmark = pytest.mark.core


def _words(*xs):
    return np.asarray(xs, dtype=np.int64).tobytes()


def _register(*seqs):
    return encode_registers(seqs)


def test_follower_keeps_the_prompt_only_for_the_penalty():
    """The plans move nothing on a later stage's record: it keeps the
    prompt for the repetition-penalty mask, whose outputs arrive on the
    device."""
    request = Request(1, list(range(10, 74)), [], output_len=3,
                                 repetition_penalty=1.2)
    (mirror,) = Followers().register(_register(request))
    assert mirror.token_ids == list(range(10, 74))
    assert mirror.prompt_len == 64
    assert mirror.repetition_penalty == pytest.approx(1.2)


def test_follower_without_history():
    request = Request(2, [5] * 16, [], output_len=3)
    store = Followers()
    (mirror,) = store.register(_register(request))
    assert mirror.token_ids is None and mirror.prompt_len == 16
    # Evicted before a plan gave it a slot.
    assert store.evict(2) is None and len(store) == 0
    assert store.evict(2) is None


def test_follow_applies_a_plans_slots():
    """Releases free their slots before the admissions take them; each row
    names its record by slot; a release between plans frees the slot too."""
    store = Followers()
    regs = _register(*(Request(i, [1, 2, 3], [], output_len=4) for i in (7, 8)))
    released, admitted, rows = store.follow(
        b"", regs, _words(0, 7, 3, 8), _words(3, 0, 3))
    assert released == []
    assert [(r, s.seq_id) for r, s in admitted] == [(0, 7), (3, 8)]
    assert [s.seq_id for s in rows] == [8, 7, 8]
    assert rows[1].slot == 0
    # Slot 0 retires and request 9 takes it in the same plan.
    reg9 = _register(Request(9, [4], [], output_len=1))
    released, admitted, rows = store.follow(_words(0), reg9, _words(0, 9), _words(0, 3))
    assert released == [(7, 0)]
    assert [s.seq_id for s in rows] == [9, 8]
    assert len(store) == 2
    # Released between plans.
    assert store.evict(8) == 3
    with pytest.raises(ValueError, match="empty slot 3"):
        store.follow(b"", b"", b"", _words(3))
    with pytest.raises(ValueError, match="unknown request 5"):
        store.follow(b"", b"", _words(1, 5), b"")
