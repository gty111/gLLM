"""Run with torchrun --standalone --nproc-per-node=4 tests/check_ragged_collectives.py.

Pass --pp 2 to exercise two disjoint EP groups on four GPUs.
"""

import argparse
import os

import torch
import torch.distributed as dist

from gllm.distributed import parallel_state as ps


def check_batch(counts):
    rank = ps.get_ep_rank()
    # Make both the rank and the stage observable. Integer sums are exact
    # in BF16 for the tested 2/4/8-rank layouts.
    width = 128
    rows = torch.arange(sum(counts), device="cuda") % 11 + ps.get_pp_rank()
    expected = rows[:, None].expand(-1, width).to(torch.bfloat16)
    local = expected.split(counts)[rank].clone()
    gathered = ps.dp_gather_hidden(local, counts)
    torch.testing.assert_close(gathered, expected, atol=0, rtol=0)
    result = ps.dp_reduce_routed(gathered + rank, counts)
    reference = local * len(counts) + sum(range(len(counts)))
    torch.testing.assert_close(result, reference, atol=0, rtol=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pp", type=int, default=1)
    pp = parser.parse_args().pp
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dp, remainder = divmod(int(os.environ["WORLD_SIZE"]), pp)
    assert dp > 1 and not remainder
    rank = int(os.environ["RANK"])
    ps.init_dp_ep(
        pp, dp, 1, rank // dp, rank % dp, 0, True, device,
        os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]),
    )
    ops = ps.init_ragged_collectives()
    assert ops is not None
    with torch.cuda.stream(torch.cuda.Stream()):
        for counts in (
            [3] * dp, list(range(dp)), [2] * dp, list(range(dp, 0, -1)),
            [512] + [0] * (dp - 1), [512] + [448] * (dp - 1),
        ):
            check_batch(counts)
    torch.cuda.synchronize()
    ops.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
