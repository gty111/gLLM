"""Draft inputs of the speculative decoder, by engine-core request slot."""

import numpy as np
import torch

from gllm.utils import async_tensor_h2d


class DraftSeeds:
    """Each request's draft seed: the target hidden state that predicted the
    token at position ``ctx[req]``.

    The seed starts the next draft only while that token is the request's
    single uncached input. Seeds live in one device table indexed by the
    engine core's request slot, so a step gathers its rows' seeds in one
    ``index_select``; the contexts stay on the host for the readiness gate.
    """

    def __init__(self, num_slots: int, device, hidden_size: int = 0, dtype=torch.float32):
        self.device = torch.device(device)
        self.ctx = np.full(num_slots, -1, dtype=np.int64)
        self.hidden = torch.zeros((num_slots, hidden_size), dtype=dtype, device=self.device)

    def record(self, reqs, ctxs, hidden: torch.Tensor) -> None:
        """Set the seeds of ``reqs`` (host ints) to ``hidden`` rows."""
        if not len(reqs):
            return
        index = self._index(reqs)
        self.hidden.index_copy_(0, index, hidden[: len(reqs)].to(self.hidden.dtype))
        self.ctx[np.asarray(reqs, dtype=np.int64)] = np.asarray(ctxs, dtype=np.int64)

    def ready(self, reqs, ctxs) -> np.ndarray:
        """Per row: whether the request's seed is for context ``ctxs``."""
        return self.ctx[np.asarray(reqs, dtype=np.int64)] == np.asarray(ctxs, dtype=np.int64)

    def gather(self, reqs) -> torch.Tensor:
        return self.hidden.index_select(0, self._index(reqs))

    def _index(self, reqs) -> torch.Tensor:
        if self.device.type != "cuda":
            return torch.tensor(list(reqs), dtype=torch.int64)
        return async_tensor_h2d(list(reqs), torch.int64, self.device, True)

    def admit(self, req: int) -> None:
        # Slots number every live request, queued ones included, so they can
        # pass the running-request bound the table was sized for.
        if req >= len(self.ctx):
            self._grow(max(req + 1, 2 * len(self.ctx)))
        self.ctx[req] = -1

    def _grow(self, num_slots: int) -> None:
        n = len(self.ctx)
        self.ctx = np.concatenate([self.ctx, np.full(num_slots - n, -1, dtype=np.int64)])
        hidden = self.hidden.new_zeros((num_slots, self.hidden.shape[1]))
        hidden[:n].copy_(self.hidden)
        self.hidden = hidden

    def release(self, req: int) -> None:
        self.ctx[req] = -1
