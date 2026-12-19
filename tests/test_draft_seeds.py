import torch

from gllm.speculative.relay import DraftSeeds


def test_slots_past_the_initial_table_keep_earlier_seeds():
    seeds = DraftSeeds(2, "cpu", 3)
    seeds.admit(1)
    seeds.record([1], [7], torch.ones(1, 3))
    # A queued request's slot can exceed the running-request bound.
    seeds.admit(5)
    seeds.record([5], [9], torch.full((1, 3), 2.0))
    assert seeds.ready([1, 5], [7, 9]).all()
    assert torch.equal(seeds.gather([1, 5]), torch.tensor([[1.0] * 3, [2.0] * 3]))
    seeds.release(5)
    assert not seeds.ready([5], [9]).any()
