"""Fixed-shape GDN metadata, so a piecewise graph can contain the GDN core.

A forward is a prefix of ``R`` fixed-width rows followed by ``P`` prefill
rows: MTP verify rows of ``1 + k`` tokens (``width > 1``), or one-token decode
rows (``width == 1``). The captured kernels launch a bucket's upper bounds
instead of host-sized grids and read the step's real layout from the device
buffers built here once per step:

* the verify/decode kernels stop at the device row count ``R``;
* the prefill rows are a fixed number of sequences at absolute token
  offsets, padded with empty sequences that read the dummy state slot 0 and
  store no final state (output row ``-1``);
* the conv forward runs from a ``(sequence, chunk)`` program table;
* in-chunk checkpoints use the fixed FlashInfer interval instead of the gcd of
  the step's offsets;
* snapshot copies are padded with target ``-1`` (skipped).

An empty sequence that stores no final state costs FlashInfer nothing
measurable up to a few hundred of them per call, so the bound only excludes
batches with more prefill rows than any realistic step.
"""

from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch

from gllm.layers.ops.fla.prefill import (
    FLASHINFER_CHECKPOINT_ALIGNMENT, supports_flashinfer_checkpoints,
)
from gllm.layers.ops.mamba.causal_conv1d_triton import CONV_BLOCK_M

# Prefill rows per bucket: padding to 256 measured free, 2048 cost ~2x.
GDN_GRAPH_MAX_PREFILLS = 256


class GdnGraphMetadata:
    def __init__(self, *, max_tokens: int, max_rows: int, width: int, device,
                 max_prefills: Optional[int] = None):
        self.width = int(width)
        self.max_rows = int(max_rows)
        self.max_prefills = min(
            self.max_rows,
            GDN_GRAPH_MAX_PREFILLS if max_prefills is None else int(max_prefills),
        )
        self.interval = FLASHINFER_CHECKPOINT_ALIGNMENT
        self.use_checkpoints = supports_flashinfer_checkpoints()
        P = self.max_prefills
        # Packed int32 layout; every bucket views a prefix of each field.
        sizes = dict(
            count=1, cu=P + 1, slots=P, out_slots=P, has_init=P, history=2 * P,
            snap_src=P, snap_dst=P, ckpt_starts=P + 1,
            ckpt_idx=max_tokens // self.interval + P,
            conv_table=2 * (max_tokens // CONV_BLOCK_M + P),
        )
        self._offsets = {}
        offset = 0
        for name, size in sizes.items():
            self._offsets[name] = (offset, size)
            offset += size
        self._size = offset
        self.buffer = torch.zeros(offset, dtype=torch.int32, device=device)
        self.verify_count = self._field(self.buffer, "count")
        self._views = {}

    def _field(self, buffer, name, length=None):
        offset, size = self._offsets[name]
        return buffer[offset: offset + (size if length is None else length)]

    def bounds(self, bucket: int):
        """``(fixed-width rows, prefill rows)`` launched for ``bucket`` tokens."""
        return min(bucket // self.width, self.max_rows), min(self.max_prefills, bucket)

    def view(self, bucket: int):
        """Device views a bucket's kernels are captured with."""
        view = self._views.get(bucket)
        if view is None:
            verify, P = self.bounds(bucket)
            f = lambda name, length: self._field(self.buffer, name, length)
            view = SimpleNamespace(
                verify_rows=verify,
                cu=f("cu", P + 1),
                slots=f("slots", P),
                out_slots=f("out_slots", P),
                has_init=f("has_init", P),
                history=f("history", 2 * P).view(P, 2),
                snap_src=f("snap_src", P),
                snap_dst=f("snap_dst", P),
                conv_table=f("conv_table", 2 * (bucket // CONV_BLOCK_M + P)).view(-1, 2),
                checkpoint_plan=None,
            )
            if self.use_checkpoints:
                view.checkpoint_plan = {
                    "checkpoint_every_n_tokens": self.interval,
                    "checkpoint_cu_starts": f("ckpt_starts", P + 1),
                    "checkpoint_state_indices": f("ckpt_idx", bucket // self.interval + P),
                }
            self._views[bucket] = view
        return view

    def prepare(self, input_data, bucket: int, *, capture: bool = False) -> bool:
        """Fill the device metadata for this step; False if it does not fit.

        ``capture`` accepts the synthetic capture request, which the eager
        path would classify by its length alone.
        """
        qsl = input_data.query_start_loc_cpu.numpy()
        n = qsl.shape[0] - 1
        verify_rows = int(getattr(input_data, "num_mtp_verify_rows", 0) or 0)
        decodes = int(getattr(input_data, "num_decodes", 0) or 0)
        R = verify_rows if self.width > 1 else decodes
        verify_bound, P_bound = self.bounds(bucket)
        if not capture:
            # The eager core runs one-token batches as decode; other plain
            # decode rows are not this graph's prefix shape.
            if self.width == 1 and verify_rows:
                return False
            if R == 0 and (decodes or getattr(input_data, "max_query_len", 0) <= 1):
                return False
            if R > verify_bound or (R and int(qsl[R]) != R * self.width):
                return False
        P = n - R
        if P > P_bound or int(qsl[n]) > bucket:
            return False

        host = torch.empty(self._size, dtype=torch.int32, pin_memory=True)
        h = host.numpy()
        field = lambda name: self._field(h, name)
        field("count")[0] = R
        cu = field("cu")[: P_bound + 1]
        cu[: P + 1] = qsl[R:]
        cu[P + 1:] = qsl[n]
        slots = field("slots")[:P_bound]
        slots[:P] = input_data.recurrent_state_slot_per_seq_cpu.numpy()[R:n]
        slots[P:] = 0
        out_slots = field("out_slots")[:P_bound]
        out_slots[:P] = slots[:P]
        out_slots[P:] = -1
        has_init = field("has_init")[:P_bound]
        has_init[:P] = input_data.has_initial_state_per_seq_cpu.numpy()[R:n]
        has_init[P:] = 0

        lengths = np.diff(qsl[R:])
        chunks = (lengths + CONV_BLOCK_M - 1) // CONV_BLOCK_M
        programs = int(chunks.sum())
        table = field("conv_table")[: 2 * (bucket // CONV_BLOCK_M + P_bound)].reshape(-1, 2)
        table[:programs, 0] = np.repeat(np.arange(P, dtype=np.int32), chunks)
        table[:programs, 1] = np.arange(programs) - np.repeat(np.cumsum(chunks) - chunks, chunks)
        table[programs:] = -1

        history = field("history")[: 2 * P_bound].reshape(-1, 2)
        history[:] = -1
        checkpoint_starts = field("ckpt_starts")[: P_bound + 1]
        checkpoint_idx = field("ckpt_idx")[: bucket // self.interval + P_bound]
        checkpoint_idx[:] = -1
        np.cumsum(lengths // self.interval, out=checkpoint_starts[1: P + 1])
        checkpoint_starts[0] = 0
        checkpoint_starts[P + 1:] = checkpoint_starts[P]
        checkpoints = getattr(input_data, "ssm_chunk_checkpoints", None)
        if checkpoints is not None:
            if not self.use_checkpoints:
                return False
            rows = checkpoints._cpu_view.numpy()[R:n]
            for j, (offset, slot) in enumerate(rows):
                if slot < 0:
                    continue
                if offset % self.interval:
                    return False
                history[j] = offset, slot
                checkpoint_idx[checkpoint_starts[j] + offset // self.interval - 1] = slot

        src = field("snap_src")[:P_bound]
        dst = field("snap_dst")[:P_bound]
        src[:] = -1
        dst[:] = -1
        targets = getattr(input_data, "ssm_snapshot_write_slot_per_seq_cpu", None)
        if targets is not None:
            targets = targets.numpy()[R:n]
            rows = np.nonzero(targets >= 0)[0]
            src[: rows.size] = slots[rows]
            dst[: rows.size] = targets[rows]

        self.buffer.copy_(host, non_blocking=True)
        return True
