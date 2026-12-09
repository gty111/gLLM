"""Speculative backends keep the target's schedule method and reservation."""
import pytest


@pytest.mark.parametrize("mtp,method", [
    (False, "chunked_prefill"), (False, "split_pd"), (False, "token_throttling"),
    (True, "chunked_prefill"), (True, "split_pd"), (True, "token_throttling"),
])
def test_speculative_backend_preserves_target_schedule_method(mtp, method):
    from types import SimpleNamespace
    from gllm.speculative.backend import select_speculative_backend

    chunked, throttled = object(), object()
    scheduler = SimpleNamespace(
        schedule_method=method, chunked_prefill=chunked, token_throttling=throttled,
    )
    backend = select_speculative_backend(dspark_enabled=False, mtp_enabled=mtp)
    assert backend.schedule_method(scheduler) is (
        throttled if method == "token_throttling" else chunked
    )


def test_speculative_reservation_can_exceed_actual_mtp_execution(monkeypatch):
    from types import SimpleNamespace
    from gllm.speculative.backend import select_speculative_backend
    from gllm.speculative.mtp import MtpMixin

    runner = SimpleNamespace(
        speculative_num_draft_tokens=3, mtp_max_batch=0, _mtp_max_batch=0,
        max_num_batched_tokens=7, model=SimpleNamespace(mtp=object()), _drafter=object(),
    )
    backend = select_speculative_backend(dspark_enabled=False, mtp_enabled=True)
    assert backend.reservation_width(runner, 2) == 4
    monkeypatch.setattr("gllm.speculative.mtp.is_dp_attn", lambda: False)
    assert MtpMixin._mtp_decide(runner, 2) is False
    assert runner._mtp_spec_decision == (2, False)


