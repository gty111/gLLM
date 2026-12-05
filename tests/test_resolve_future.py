"""The fused FutureMap resolve must match the expression it replaced.

``resolve_future`` used to be a ``torch.where`` over a ``clamp``/gather; it is
now a single Triton kernel, so that expression lives here as the reference.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a GPU"
)


def _reference(ids: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
    return torch.where(ids < 0, buf[torch.clamp(-ids, min=0)], ids)


@pytest.mark.parametrize("n", [1, 7, 16, 33, 256, 257, 1024, 4096])
def test_fused_resolve_matches_reference(n):
    from gllm.runtime.async_runtime import resolve_future_inplace

    torch.manual_seed(n)
    buf = torch.randint(0, 150_000, (4096,), dtype=torch.int64, device="cuda")
    ids = torch.randint(0, 150_000, (n,), dtype=torch.int64, device="cuda")
    slots = torch.randint(0, buf.numel(), (n,), device="cuda")
    ids = torch.where(torch.rand(n, device="cuda") < 0.6, -slots, ids)
    if n >= 2:
        # Slot 0 encodes as 0, which is *not* a placeholder, and the last slot
        # is the only index that can run off the end of the buffer.
        ids[0] = 0
        ids[1] = -(buf.numel() - 1)
    want = _reference(ids, buf)
    got = ids.clone()
    resolve_future_inplace(got, buf)
    assert torch.equal(got, want)


def test_empty_batch_is_a_noop():
    from gllm.runtime.async_runtime import resolve_future_inplace

    buf = torch.zeros(8, dtype=torch.int64, device="cuda")
    ids = torch.zeros(0, dtype=torch.int64, device="cuda")
    resolve_future_inplace(ids, buf)
    assert ids.numel() == 0


def test_last_tokens_pipeline_feedback():
    """An earlier PP stage receives a step's tokens in row order, scatters
    them by request and makes a dependent step wait for exactly that."""
    from gllm.runtime.async_runtime import LastTokens

    forward = torch.cuda.Stream()
    feedback = torch.cuda.Stream()
    lt = LastTokens(4, "cuda", feedback)
    lt.set_rows([3, 1, 6], forward)
    slots = lt.slot_ids(lt.alloc_future_indices(3))
    assert slots == [4, 2, 7]
    with torch.cuda.stream(feedback):
        # The tokens arrive late: without the wait, the resolve reads zeros.
        torch.cuda._sleep(200_000_000)
        buf = lt.feedback_buffer(slots)
        buf.copy_(torch.tensor([11, 22, 33], device="cuda"))
        lt.commit_feedback(slots, buf)
        done = torch.cuda.Event()
        done.record(feedback)
    lt.mark_ready(slots, done)
    ids_cpu = torch.tensor([-4, 5, -7, -2], dtype=torch.int64)
    with torch.cuda.stream(forward):
        ids = ids_cpu.to("cuda", non_blocking=True)
        assert lt.wait_for_inputs(ids_cpu, forward)
        lt.resolve_future(ids)
    torch.cuda.synchronize()
    assert ids.tolist() == [11, 5, 33, 22]
    with pytest.raises(RuntimeError, match="never received"):
        lt.wait_for_inputs(torch.tensor([-1]), forward)


def test_last_tokens_grow_keeps_pending_feedback():
    """Growing the array while a scatter is pending on the feedback stream
    keeps that token."""
    from gllm.runtime.async_runtime import LastTokens

    forward = torch.cuda.Stream()
    feedback = torch.cuda.Stream()
    lt = LastTokens(4, "cuda", feedback)
    n = lt.token_ids_buf.numel()
    with torch.cuda.stream(feedback):
        torch.cuda._sleep(200_000_000)
        buf = lt.feedback_buffer([3])
        buf.fill_(42)
        lt.commit_feedback([3], buf)
    # A request past the capacity arrives while that scatter is in flight.
    lt.set_rows([n + 5], forward)
    with torch.cuda.stream(feedback):
        buf = lt.feedback_buffer([n + 6])
        buf.fill_(7)
        lt.commit_feedback([n + 6], buf)
    torch.cuda.synchronize()
    assert lt.token_ids_buf.numel() > n
    assert lt.token_ids_buf[3].item() == 42
    assert lt.token_ids_buf[n + 6].item() == 7
