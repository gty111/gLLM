"""Fixed-shape step layout, so piecewise graphs can contain GDN and attention.

A forward is a prefix of ``R`` fixed-width rows followed by ``P`` prefill
rows: MTP verify rows of ``1 + k`` tokens (``width > 1``), or one-token decode
rows (``width == 1``). The captured kernels launch a bucket's upper bounds
instead of host-sized grids and read the step's real layout from the device
buffers built here once per step, before the replay.

GDN (``gdn``):

* the verify/decode kernels stop at the device row count ``R``;
* the prefill rows are a fixed number of sequences at absolute token
  offsets, padded with empty sequences that read the dummy state slot 0 and
  store no final state (output row ``-1``);
* the conv forward runs from a ``(sequence, chunk)`` program table;
* in-chunk checkpoints use the fixed FlashInfer interval instead of the gcd of
  the step's offsets;
* snapshot copies are padded with target ``-1`` (skipped).

Paged attention (``attention``):

* the uniform prefix runs the decode kernel over the bucket's row bound,
  padded rows having no KV;
* the prefill rows run the context kernel over the whole bucket with
  absolute query offsets, padded with empty rows.

An empty GDN sequence that stores no final state costs nothing measurable up
to a few hundred per call. Empty context-attention rows cost in proportion to
the bucket, so with attention captured the prefill rows are bounded per
bucket (16 up to 512 tokens, 64 from 2048).
"""

from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch

from gllm.layers.ops.fla.prefill import (
    FLASHINFER_CHECKPOINT_ALIGNMENT, supports_flashinfer_checkpoints,
)
from gllm.layers.ops.mamba.causal_conv1d_triton import CONV_BLOCK_M

# Prefill rows per bucket: GDN padding to 256 measured free (2048 cost ~2x).
# Empty context-attention rows cost in proportion to rows x bucket tokens:
# nothing measurable to 16, ~30 us per call at 64 rows of a 2048 bucket. The
# bound grows with the bucket, where the step itself is longer.
GDN_MAX_PREFILLS = 256
ATTENTION_MAX_PREFILLS = 64
ATTENTION_TOKENS_PER_PREFILL = 32


class MixedGraphLayout:
    def __init__(self, *, max_tokens: int, max_rows: int, width: int, device,
                 gdn: bool = True, attention: bool = False, page_size: int = 0,
                 block_table: Optional[torch.Tensor] = None, mrope: bool = False,
                 max_prefills: Optional[int] = None):
        self.width = int(width)
        self.max_rows = int(max_rows)
        self.gdn = bool(gdn)
        self.attention = bool(attention)
        self.mrope = bool(mrope)
        limit = ATTENTION_MAX_PREFILLS if self.attention else GDN_MAX_PREFILLS
        self._scaled = self.attention and max_prefills is None
        self.max_prefills = min(self.max_rows, limit if max_prefills is None else int(max_prefills))
        self.interval = FLASHINFER_CHECKPOINT_ALIGNMENT
        self.use_checkpoints = self.gdn and supports_flashinfer_checkpoints()
        P = self.max_prefills
        # Packed int32 layout; every bucket views a prefix of each field.
        sizes = dict(count=1, cu=P + 1)
        if self.gdn:
            sizes.update(
                slots=P, out_slots=P, has_init=P, history=2 * P,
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
        if self.attention:
            self.page_size = int(page_size)
            self.block_table = block_table
            self.decode_seq_lens = torch.zeros(self.max_rows, dtype=torch.int32, device=device)
            self.context_seq_lens = torch.zeros(P, dtype=torch.int32, device=device)
            self.context_pages = torch.zeros(P + 1, dtype=torch.int32, device=device)
            self.context_block_table = torch.zeros(
                (P, block_table.shape[1]), dtype=torch.int32, device=device
            )
        self._views = {}

    def _field(self, buffer, name, length=None):
        offset, size = self._offsets[name]
        return buffer[offset: offset + (size if length is None else length)]

    def bounds(self, bucket: int):
        """``(fixed-width rows, prefill rows)`` launched for ``bucket`` tokens."""
        prefills = self.max_prefills
        if self._scaled:
            prefills = min(prefills, max(16, bucket // ATTENTION_TOKENS_PER_PREFILL))
        return min(bucket // self.width, self.max_rows), min(prefills, bucket)

    def positions(self, input_data, rows: int) -> torch.Tensor:
        """The RoPE positions a captured layer reads (both buffers are filled
        before every step; multimodal models fill the 3-D one)."""
        if self.mrope:
            return input_data.mrope_positions[:, :rows]
        return input_data.positions[:rows]

    def view(self, bucket: int):
        """Device views a bucket's kernels are captured with."""
        view = self._views.get(bucket)
        if view is None:
            rows, P = self.bounds(bucket)
            f = lambda name, length: self._field(self.buffer, name, length)
            view = SimpleNamespace(verify_rows=rows, cu=f("cu", P + 1))
            if self.gdn:
                view.slots = f("slots", P)
                view.out_slots = f("out_slots", P)
                view.has_init = f("has_init", P)
                view.history = f("history", 2 * P).view(P, 2)
                view.snap_src = f("snap_src", P)
                view.snap_dst = f("snap_dst", P)
                view.conv_table = f("conv_table", 2 * (bucket // CONV_BLOCK_M + P)).view(-1, 2)
                view.checkpoint_plan = None
                if self.use_checkpoints:
                    view.checkpoint_plan = {
                        "checkpoint_every_n_tokens": self.interval,
                        "checkpoint_cu_starts": f("ckpt_starts", P + 1),
                        "checkpoint_state_indices": f("ckpt_idx", bucket // self.interval + P),
                    }
            if self.attention:
                view.attention = SimpleNamespace(
                    rows=rows,
                    width=self.width,
                    block_table=self.block_table[:rows],
                    decode_seq_lens=self.decode_seq_lens[:rows],
                    context_rows=P,
                    max_query_len=bucket,
                    context_query_start=view.cu,
                    context_seq_lens=self.context_seq_lens[:P],
                    context_pages=self.context_pages[: P + 1],
                    context_block_table=self.context_block_table[:P],
                )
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
        R_bound, P_bound = self.bounds(bucket)
        if not capture:
            # The eager core runs one-token batches as decode; other plain
            # decode rows are not this graph's prefix shape.
            if self.width == 1 and verify_rows:
                return False
            if R == 0 and (decodes or getattr(input_data, "max_query_len", 0) <= 1):
                return False
            if R > R_bound or (R and int(qsl[R]) != R * self.width):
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
        if self.gdn and not self._prepare_gdn(input_data, field, qsl, R, n, P, P_bound, bucket):
            return False
        self.buffer.copy_(host, non_blocking=True)

        if self.attention:
            # Device-side like the eager metadata: the KV lengths and block
            # table rows are on the device already (an MTP step patches them).
            seq_lens = input_data.seq_lens
            self.decode_seq_lens[:R_bound].zero_()
            self.decode_seq_lens[:R].copy_(seq_lens[:R])
            self.context_seq_lens[:P_bound].zero_()
            self.context_seq_lens[:P].copy_(seq_lens[R:n])
            self.context_block_table[:P].copy_(self.block_table[R:n])
            pages = torch.div(
                self.context_seq_lens[:P_bound] + (self.page_size - 1),
                self.page_size, rounding_mode="floor",
            )
            self.context_pages[0].zero_()
            torch.cumsum(pages, dim=0, out=self.context_pages[1: P_bound + 1])
        return True

    def _prepare_gdn(self, input_data, field, qsl, R, n, P, P_bound, bucket) -> bool:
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
        return True
