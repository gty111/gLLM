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
    ``last`` holds each request's last committed token, the first input of
    a speculative step that does not continue one on the device, and
    ``penalty`` its repetition penalty (1 for none).
    """

    def __init__(self, num_slots: int, device):
        self.device = torch.device(device)
        self.ctx = np.full(num_slots, -1, dtype=np.int64)
        self.last = np.zeros(num_slots, dtype=np.int64)
        self.penalty = np.ones(num_slots, dtype=np.float32)
        self.hidden = None

    def commit(self, reqs, tokens) -> None:
        """The last committed token of each of ``reqs``."""
        if len(reqs):
            self.last[np.asarray(reqs, dtype=np.int64)] = np.asarray(tokens, dtype=np.int64)

    def record(self, reqs, ctxs, hidden: torch.Tensor) -> None:
        """Set the seeds of ``reqs`` (host ints) to ``hidden`` rows."""
        if not len(reqs):
            return
        if self.hidden is None:
            # A normal tensor even when first written under inference mode:
            # a drain writes it outside.
            with torch.inference_mode(False):
                self.hidden = torch.zeros(
                    (self.ctx.shape[0], hidden.shape[-1]), dtype=hidden.dtype,
                    device=self.device)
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

    def admit(self, req: int, penalty: float) -> None:
        self.ctx[req] = -1
        self.penalty[req] = penalty

    def release(self, req: int) -> None:
        self.ctx[req] = -1
        self.penalty[req] = 1.0
