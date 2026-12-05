import pytest
import torch

import gllm.distributed.parallel_state as parallel_state
from gllm.scheduling.distributed import FollowerSeq, SeqRegister
from gllm.runtime.async_runtime import FutureMap


@pytest.mark.parametrize("sending", [False, True])
def test_pp_feedback_rejects_mismatched_wire_dtype(monkeypatch, sending):
    _set_pp_rank(monkeypatch, rank=5 if sending else 3, pp_rank=2 if sending else 1)
    monkeypatch.setattr(parallel_state.dist, "broadcast", lambda *a, **k: pytest.fail("invalid collective launched"))
    fn = (parallel_state.send_pp_tokens_to_previous_stages if sending
          else parallel_state.recv_pp_tokens_from_last_stage)
    with pytest.raises(TypeError, match="int64"):
        fn(torch.tensor([3, 7], dtype=torch.int32))


def test_random_sampler_matches_greedy_and_future_map_wire_dtype(monkeypatch):
    import gllm.layers.sampler as sampling

    monkeypatch.setattr(sampling, "top_k_top_p_sampling_from_probs",
                        lambda *a, **k: torch.tensor([3, 7], dtype=torch.int32))
    tokens = sampling._fused_top_k_top_p_sample(torch.ones(2, 8), torch.ones(2), torch.ones(2))
    assert tokens.dtype == torch.int64
    assert tokens.tolist() == [3, 7]


class _Work:
    def __init__(self):
        self.waited = False

    def wait(self):
        self.waited = True


def _set_pp_rank(monkeypatch, *, rank, pp_rank, pp_size=3, tp_size=2):
    monkeypatch.setattr(parallel_state, "_RANK", rank)
    monkeypatch.setattr(parallel_state, "_PP_RANK", pp_rank)
    monkeypatch.setattr(parallel_state, "_PP_SIZE", pp_size)
    monkeypatch.setattr(parallel_state, "_TP_SIZE", tp_size)
    monkeypatch.setattr(parallel_state, "_DP_SIZE", 1)


def test_pp_token_feedback_uses_same_column_and_waits(monkeypatch):
    _set_pp_rank(monkeypatch, rank=5, pp_rank=2)
    broadcasts = []

    def fake_broadcast(tensor, src, group, async_op):
        work = _Work()
        broadcasts.append((tensor, src, group, async_op, work))
        return work

    monkeypatch.setattr(parallel_state.dist, "broadcast", fake_broadcast)
    monkeypatch.setattr(parallel_state, "_PP_GROUP", "pp-column")
    tokens = torch.tensor([3, 7])
    parallel_state.send_pp_tokens_to_previous_stages(tokens)

    assert len(broadcasts) == 1
    tensor, src, group, async_op, work = broadcasts[0]
    assert tensor is tokens
    assert src == 5
    assert group == "pp-column"
    assert async_op
    assert work.waited


def test_pp_token_feedback_recv_comes_from_last_stage(monkeypatch):
    _set_pp_rank(monkeypatch, rank=3, pp_rank=1)
    received = []

    def fake_broadcast(tensor, src, group, async_op):
        work = _Work()
        received.append((tensor, src, group, async_op, work))
        return work

    monkeypatch.setattr(parallel_state.dist, "broadcast", fake_broadcast)
    monkeypatch.setattr(parallel_state, "_PP_GROUP", "pp-column")
    target = torch.empty(2, dtype=torch.long)
    parallel_state.recv_pp_tokens_from_last_stage(target)

    assert received[0][0] is target
    assert received[0][1] == 5
    assert received[0][2] == "pp-column"
    assert received[0][3]
    assert received[0][4].waited


def test_pp_follower_has_local_repetition_penalty_state():
    seq = FollowerSeq(
        SeqRegister(
            seq_id=1,
            prompt_token_ids=[1, 2],
            prompt_len=2,
            finish_tokens=[0],
            ignore_eos=False,
            output_len=8,
            temperature=1.0,
            top_p=1.0,
            top_k=1,
            repetition_penalty=1.1,
        )
    )
    assert seq.rep_slot is None
    assert seq.rep_filled == 0


def test_future_map_fast_path_detects_only_negative_placeholders():
    assert not FutureMap.has_futures(torch.tensor([0, 1, 7], dtype=torch.long))
    assert FutureMap.has_futures(torch.tensor([0, -3, 7], dtype=torch.long))


