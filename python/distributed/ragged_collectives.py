"""Variable-length MoE collectives on one stage-local NCCL communicator."""

import torch
import torch.distributed as dist


class RaggedCollectives:
    def __init__(self, ep_group):
        from nccl.core import Communicator, UniqueId, get_unique_id

        self.rank = dist.get_rank(ep_group)
        # Exchange the ID once, on the existing stage-local NCCL group.
        # Its first rank need not be global rank zero under pipeline parallelism.
        uid = [bytes(get_unique_id()) if self.rank == 0 else None]
        dist.broadcast_object_list(uid, group=ep_group, group_src=0)
        self.comm = Communicator.init(
            dist.get_world_size(ep_group), self.rank, UniqueId.from_bytes(uid[0])
        )

    def all_gatherv(self, x, counts):
        from nccl.core import group

        out = x.new_empty((sum(counts), x.shape[1]))
        stream = torch.cuda.current_stream(x.device).cuda_stream
        local = x.contiguous()
        chunks = out.split(counts)
        with group():
            for root, chunk in enumerate(chunks):
                # The receive slice determines the count. Only root reads local.
                if chunk.shape[0]:
                    self.comm.broadcast(local, chunk, root=root, stream=stream)
        return out

    def reduce_scatterv(self, x, counts):
        from nccl.core import SUM, group

        out = x.new_empty((counts[self.rank], x.shape[1]))
        stream = torch.cuda.current_stream(x.device).cuda_stream
        chunks = x.contiguous().split(counts)
        with group():
            for root, chunk in enumerate(chunks):
                # All ranks skip the same empty shards. Only the root writes out.
                if chunk.shape[0]:
                    self.comm.reduce(chunk, out, SUM, root=root, stream=stream)
        return out

    def close(self):
        self.comm.destroy()
