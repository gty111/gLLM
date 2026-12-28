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

Per-sequence state (``sequences``), for layers that index the step by
request (Qwen4 PLE and QSA): a padded copy of the step's sequence arrays with
a fixed row count. Prefix rows are padded to the bucket's bound, then the
prefill rows, empty padding rows, and one tail row owning the padding tokens.
Padding rows have no KV, read and write the dummy state slot 0, and snapshot
nowhere. QSA attention also gets fixed-capacity query routes (groups of a
request's rows), padded with empty routes.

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
import triton
import triton.language as tl

from gllm.layers.ops.fla.prefill import (
    FLASHINFER_CHECKPOINT_ALIGNMENT, supports_flashinfer_checkpoints,
)
from gllm.layers.ops.mamba.causal_conv1d_triton import CONV_BLOCK_M
from gllm.layers.ops.triton_launch import launcher

# Prefill rows per bucket: GDN padding to 256 measured free (2048 cost ~2x).
# Empty context-attention rows cost in proportion to rows x bucket tokens:
# nothing measurable to 16, ~30 us per call at 64 rows of a 2048 bucket. The
# bound grows with the bucket, where the step itself is longer.
GDN_MAX_PREFILLS = 256
ATTENTION_MAX_PREFILLS = 64
ATTENTION_TOKENS_PER_PREFILL = 32
# Host staging buffers in flight: a buffer is refilled only after its copy
# of an earlier step has completed.
HOST_BUFFERS = 2


@triton.jit(do_not_specialize=["R_bound", "P_bound"])
def _gather_rows_kernel(
    counts, R_bound, P_bound,
    seq_lens, block_table, table_stride, table_cols,
    # per-sequence rows
    out_lens, out_table, out_table_stride, has_init_src, out_has_init,
    verify_src, verify_stride, accepted_src, verify_out, accepted_out,
    # attention rows
    decode_lens, context_lens, context_table, context_table_stride,
    context_pages, page_size,
    SEQUENCES: tl.constexpr, VERIFY: tl.constexpr, WIDTH: tl.constexpr, BLOCK_W: tl.constexpr,
    ATTENTION: tl.constexpr, BLOCK_COLS: tl.constexpr, BLOCK_P: tl.constexpr,
):
    """One program per padded row ``i`` of ``R_bound + P_bound + 1``: the
    prefix rows, the prefill rows, then the tail row. ``src`` is the step's
    row it copies, or -1 for padding."""
    i = tl.program_id(0)
    # The step's prefix and prefill row counts, written with the host fields.
    R = tl.load(counts)
    P = tl.load(counts + 1)
    is_prefix = i < R_bound
    j = i - R_bound
    src = tl.where(is_prefix, tl.where(i < R, i, -1),
                   tl.where((j >= 0) & (j < P), R + j, -1))
    live = src >= 0
    length = tl.load(seq_lens + tl.maximum(src, 0), mask=live, other=0)
    cols = tl.arange(0, BLOCK_COLS)
    if SEQUENCES:
        tl.store(out_lens + i, length)
        tl.store(out_has_init + i, tl.load(has_init_src + i) != 0)
        if live:
            for c in range(0, table_cols, BLOCK_COLS):
                m = c + cols < table_cols
                row = tl.load(block_table + src * table_stride + c + cols, mask=m)
                tl.store(out_table + i * out_table_stride + c + cols, row, mask=m)
        if VERIFY:
            if is_prefix:
                w = tl.arange(0, BLOCK_W)
                v = tl.load(verify_src + tl.maximum(src, 0) * verify_stride + w,
                            mask=live & (w < WIDTH), other=0)
                tl.store(verify_out + i * WIDTH + w, v, mask=w < WIDTH)
                a = tl.load(accepted_src + tl.maximum(src, 0), mask=live, other=1)
                tl.store(accepted_out + i, a)
    if ATTENTION:
        if is_prefix:
            tl.store(decode_lens + i, length)
        elif j < P_bound:
            tl.store(context_lens + j, length)
            if live:
                for c in range(0, table_cols, BLOCK_COLS):
                    m = c + cols < table_cols
                    row = tl.load(block_table + src * table_stride + c + cols, mask=m)
                    tl.store(context_table + j * context_table_stride + c + cols, row, mask=m)
        else:
            # The tail program: page prefix sums of the context rows.
            k = tl.arange(0, BLOCK_P)
            lens = tl.load(seq_lens + R + k, mask=k < P, other=0)
            pages = tl.cumsum((lens + page_size - 1) // page_size, axis=0)
            tl.store(context_pages, 0)
            tl.store(context_pages + 1 + k, pages, mask=k < P_bound)


_gather_rows = launcher(_gather_rows_kernel)


class MixedGraphLayout:
    def __init__(self, *, max_tokens: int, max_rows: int, width: int, device,
                 gdn: bool = True, attention: bool = False, page_size: int = 0,
                 block_table: Optional[torch.Tensor] = None, mrope: bool = False,
                 max_prefills: Optional[int] = None, sequences: bool = False,
                 route_group: int = 8):
        self.width = int(width)
        self.max_rows = int(max_rows)
        self.gdn = bool(gdn)
        self.attention = bool(attention)
        self.mrope = bool(mrope)
        self.sequences = bool(sequences)
        self.route_group = int(route_group)
        limit = (
            ATTENTION_MAX_PREFILLS if self.attention or sequences else GDN_MAX_PREFILLS
        )
        # Empty rows of request-tiled kernels (context attention, QSA
        # scoring) cost with the bucket; scale their bound with it.
        self._scaled = (self.attention or self.sequences) and max_prefills is None
        self.max_prefills = min(self.max_rows, limit if max_prefills is None else int(max_prefills))
        self.interval = FLASHINFER_CHECKPOINT_ALIGNMENT
        self.use_checkpoints = self.gdn and supports_flashinfer_checkpoints()
        P = self.max_prefills
        # Packed int32 layout; every bucket views a prefix of each field.
        # The gather kernel reads count and prefills as adjacent int32 values.
        sizes = dict(count=1, prefills=1, cu=P + 1)
        if self.gdn:
            sizes.update(
                slots=P, out_slots=P, has_init=P, history=2 * P,
                snap_src=P, snap_dst=P, ckpt_starts=P + 1,
                ckpt_idx=max_tokens // self.interval + P,
                conv_table=2 * (max_tokens // CONV_BLOCK_M + P),
            )
        if self.sequences:
            S = self.max_rows + P + 1
            sizes.update(
                seq_cu=S + 1, seq_slots=S, seq_has_init=S, seq_snap_dst=S,
                seq_ckpt=2 * S, routes=max_tokens // self.route_group + S + 1,
            )
        self._offsets = {}
        offset = 0
        for name, size in sizes.items():
            # FlashInfer requires two-int32 alignment for its cumulative arrays.
            if name in {"cu", "ckpt_starts"}:
                offset = (offset + 1) & ~1
            self._offsets[name] = (offset, size)
            offset += size
        self.buffer = torch.zeros(offset, dtype=torch.int32, device=device)
        self._hosts = [
            torch.zeros(offset, dtype=torch.int32, pin_memory=True)
            for _ in range(HOST_BUFFERS)
        ]
        self._host_fields = [
            {name: self._field(host.numpy(), name) for name in self._offsets}
            for host in self._hosts
        ]
        self._host_done = [None] * HOST_BUFFERS
        self._host_next = 0
        # (plan, bucket) the device metadata was last filled for: the next
        # forward over the same step (the draft head's KV refresh) reuses it.
        # Plans are fresh objects per step, so identity names the step.
        self._prepared = None
        self.verify_count = self._field(self.buffer, "count")
        self.page_size = int(page_size)
        self.block_table = block_table
        if self.sequences:
            S = self.max_rows + P + 1
            self.seq_lens = torch.zeros(S, dtype=torch.int32, device=device)
            self.seq_table = torch.zeros(
                (S, block_table.shape[1]), dtype=torch.int32, device=device
            )
            self.seq_has_init = torch.zeros(S, dtype=torch.bool, device=device)
            if self.width > 1:
                self.verify_table = torch.zeros(
                    (self.max_rows, self.width), dtype=torch.int32, device=device
                )
                self.verify_accepted = torch.ones(self.max_rows, dtype=torch.int32, device=device)
        if self.attention:
            self.decode_seq_lens = torch.zeros(self.max_rows, dtype=torch.int32, device=device)
            self.context_seq_lens = torch.zeros(P, dtype=torch.int32, device=device)
            self.context_pages = torch.zeros(P + 1, dtype=torch.int32, device=device)
            self.context_block_table = torch.zeros(
                (P, block_table.shape[1]), dtype=torch.int32, device=device
            )
        self._views = {}
        self._gathers = {}

    def _field(self, buffer, name, length=None):
        offset, size = self._offsets[name]
        return buffer[offset: offset + (size if length is None else length)]

    def sequence_rows(self, bucket: int) -> int:
        R, P = self.bounds(bucket)
        return R + P + 1

    def route_capacity(self, bucket: int) -> int:
        """Query routes planned for a bucket: each row's tokens in groups of
        ``route_group``, so at most one partial group per row, and never more
        routes than tokens."""
        return min(bucket // self.route_group + self.sequence_rows(bucket), bucket)

    def bounds(self, bucket: int):
        """``(fixed-width rows, prefill rows)`` launched for ``bucket`` tokens."""
        prefills = self.max_prefills
        if self._scaled:
            prefills = min(prefills, max(16, bucket // ATTENTION_TOKENS_PER_PREFILL))
        return min(bucket // self.width, self.max_rows), min(prefills, bucket)

    def fits(self, bucket: int, tokens: int, prefixes: int, prefills: int) -> bool:
        """Whether ``bucket`` holds a step of ``prefixes`` fixed-width rows and
        ``prefills`` prefill rows with ``tokens`` tokens in all."""
        R_bound, P_bound = self.bounds(bucket)
        return tokens <= bucket and prefixes <= R_bound and prefills <= P_bound

    def takes(self, bucket: int, step) -> bool:
        """Whether :meth:`prepare` will accept a step known by its row counts
        (a :class:`~gllm.runtime.dp_step.ReplicaStep`)."""
        prefixes, others = step.decodes, step.verifies
        if self.width > 1:
            prefixes, others = others, prefixes
        # It leaves a batch of one-token prompts to the eager path.
        return not others and bool(prefixes or step.tokens > step.prefills) and (
            self.fits(bucket, step.tokens, prefixes, step.prefills))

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
            if self.sequences:
                S = rows + P + 1
                routes = self.route_capacity(bucket)
                view.sequences = SimpleNamespace(
                    rows=S,
                    prefix_rows=rows,
                    cu=f("seq_cu", S + 1),
                    slots=f("seq_slots", S),
                    has_init=self.seq_has_init[:S],
                    snapshot_targets=f("seq_snap_dst", S),
                    checkpoints=f("seq_ckpt", 2 * S).view(S, 2),
                    routes=f("routes", routes + 1),
                    seq_lens=self.seq_lens[:S],
                    block_table=self.seq_table[:S],
                    verify_table=self.verify_table[:rows] if self.width > 1 else None,
                    verify_accepted=self.verify_accepted[:rows] if self.width > 1 else None,
                )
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
        plan = getattr(input_data, "forward_metadata_plan", None)
        prepared, self._prepared = self._prepared, None
        if (
            not capture and plan is not None and prepared is not None
            and prepared[0] is plan and prepared[1] == bucket
        ):
            # Reused once: every later forward prepares again.
            return True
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
            if R and int(qsl[R]) != R * self.width:
                return False
        P = n - R
        if not self.fits(bucket, int(qsl[n]), R, P):
            return False

        slot = self._host_next
        done = self._host_done[slot]
        if done is not None:
            done.synchronize()
        host = self._hosts[slot]
        field = self._host_fields[slot].__getitem__
        field("count")[0] = R
        field("prefills")[0] = P
        cu = field("cu")[: P_bound + 1]
        cu[: P + 1] = qsl[R:]
        cu[P + 1:] = qsl[n]
        if self.gdn and not self._prepare_gdn(input_data, field, qsl, R, n, P, P_bound, bucket):
            return False
        if self.sequences:
            self._prepare_sequences(input_data, field, qsl, R, n, R_bound, P_bound, bucket)
        self.buffer.copy_(host, non_blocking=True)
        if done is None:
            done = self._host_done[slot] = torch.cuda.Event()
        done.record()
        self._host_next = (slot + 1) % HOST_BUFFERS
        if self.sequences or self.attention:
            self._gather(input_data, R_bound, P_bound)
        if not capture and plan is not None:
            self._prepared = (plan, bucket)
        return True

    def _gather(self, input_data, R_bound, P_bound):
        """Device-side rows, like the eager metadata: the KV lengths and
        block table rows are on the device already (an MTP step patches
        them). One launch fills the per-sequence and attention rows; its
        arguments are fixed per bucket (the row counts are in the buffer)."""
        seq = self.sequences
        verify = seq and self.width > 1
        sources = (input_data.seq_lens,)
        if verify:
            sources += (input_data.ssm_block_table_2d, input_data.ssm_num_accepted)
        key = (R_bound, P_bound) + tuple(t.data_ptr() for t in sources)
        launch = self._gathers.get(key)
        if launch is not None:
            launch()
            return
        table = self.block_table
        attn = self.attention
        S = R_bound + P_bound + 1
        if seq:
            # Padding rows keep stale table rows; their length 0 reads none.
            has_init = self._field(self.buffer, "seq_has_init", S)
        dummy = self.buffer
        if verify:
            verify_src, accepted_src = sources[1:]
        self._gathers[key] = _gather_rows.bound(
            (S,),
            self._field(self.buffer, "count"), R_bound, P_bound,
            sources[0], table, table.stride(0), table.shape[1],
            self.seq_lens if seq else dummy,
            self.seq_table if seq else dummy,
            self.seq_table.stride(0) if seq else 0,
            has_init if seq else dummy,
            self.seq_has_init if seq else dummy,
            verify_src if verify else dummy,
            verify_src.stride(0) if verify else 0,
            accepted_src if verify else dummy,
            self.verify_table if verify else dummy,
            self.verify_accepted if verify else dummy,
            self.decode_seq_lens if attn else dummy,
            self.context_seq_lens if attn else dummy,
            self.context_block_table if attn else dummy,
            self.context_block_table.stride(0) if attn else 0,
            self.context_pages if attn else dummy,
            self.page_size if attn else 1,
            SEQUENCES=seq, VERIFY=verify, WIDTH=self.width if verify else 1,
            BLOCK_W=triton.next_power_of_2(self.width) if verify else 1,
            ATTENTION=attn, BLOCK_COLS=256,
            BLOCK_P=triton.next_power_of_2(self.max_prefills),
        )

    def _sequence_rows(self, R, n, R_bound):
        """Padded positions of the step's rows: the prefix, then the prefills."""
        return np.concatenate((np.arange(R), R_bound + np.arange(n - R)))

    def _prepare_sequences(self, input_data, field, qsl, R, n, R_bound, P_bound, bucket):
        S = R_bound + P_bound + 1
        rows = self._sequence_rows(R, n, R_bound)
        cu = field("seq_cu")[: S + 1]
        cu[: R + 1] = qsl[: R + 1]
        cu[R + 1: R_bound + 1] = qsl[R]
        cu[R_bound: R_bound + n - R + 1] = qsl[R:]
        cu[R_bound + n - R + 1: S] = qsl[n]
        cu[S] = bucket

        def per_row(name, values, pad):
            out = field(name)[:S]
            out[:] = pad
            out[rows] = values
            return out

        per_row("seq_slots", input_data.recurrent_state_slot_per_seq_cpu.numpy()[:n], 0)
        per_row("seq_has_init", input_data.has_initial_state_per_seq_cpu.numpy()[:n], 0)
        targets = getattr(input_data, "ssm_snapshot_write_slot_per_seq_cpu", None)
        per_row("seq_snap_dst", -1 if targets is None else targets.numpy()[:n], -1)
        checkpoints = field("seq_ckpt")[: 2 * S].reshape(S, 2)
        checkpoints[:] = -1
        chunk = getattr(input_data, "ssm_chunk_checkpoints", None)
        if chunk is not None:
            checkpoints[rows] = chunk._cpu_view.numpy()[:n]

        # Query routes: up to ``route_group`` rows of one request each.
        lengths = np.diff(qsl)
        per = (lengths + self.route_group - 1) // self.route_group
        total = int(per.sum())
        starts = np.repeat(qsl[:-1], per) + self.route_group * (
            np.arange(total) - np.repeat(np.cumsum(per) - per, per)
        )
        routes = field("routes")[: self.route_capacity(bucket) + 1]
        routes[:total] = starts
        routes[total:] = qsl[n]

    def sequence_input(self, input_data, bucket: int):
        """``input_data`` as the captured per-sequence layers read it."""
        return SequenceInput(input_data, self, bucket)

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
            live = np.nonzero(rows[:, 1] >= 0)[0]
            if live.size:
                offsets, targets = rows[live, 0], rows[live, 1]
                if (offsets % self.interval).any():
                    return False
                history[live] = rows[live]
                checkpoint_idx[checkpoint_starts[live] + offsets // self.interval - 1] = targets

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


class SequenceInput:
    """A step's inputs with the padded per-sequence rows of a bucket.

    Exposes the accessors the per-sequence layers use; anything else falls
    through to the real ``input_data``. The step reads as a mixed one: the
    snapshot copies take the per-row (source, target) pairs, padded with
    target ``-1``.
    """

    max_query_len = 2

    def __init__(self, input_data, layout: MixedGraphLayout, bucket: int):
        self._data = input_data
        self._bucket = bucket
        self._view = layout.view(bucket).sequences
        self._mrope = layout.mrope
        self.num_mtp_verify_rows = self._view.prefix_rows if layout.width > 1 else 0
        self.ssm_chunk_checkpoints = self._view.checkpoints
        self.seq_lens = self._view.seq_lens
        self.block_table = self._view.block_table

    def __getattr__(self, name):
        return getattr(self._data, name)

    def get_tokens(self):
        return self._data.tokens[: self._bucket]

    def get_position(self):
        if self._mrope:
            return self._data.mrope_positions[:, : self._bucket]
        return self._data.positions[: self._bucket]

    def get_slot_mapping(self):
        return self._data.slot_mapping[: self._bucket]

    def get_query_start_loc(self):
        return self._view.cu

    def get_seq_lens(self):
        return self._view.seq_lens

    def get_block_table(self):
        return self._view.block_table

    def get_recurrent_state_slot_per_seq(self):
        return self._view.slots

    def get_has_initial_state_per_seq(self):
        return self._view.has_init

    def get_ssm_block_table_2d(self):
        return self._view.verify_table

    def get_ssm_num_accepted(self):
        return self._view.verify_accepted

    def get_ssm_snapshot_write_slot_per_seq(self):
        return self._view.snapshot_targets

    def get_ssm_snapshot_copy_indices(self, row_start: int = 0):
        if row_start:
            raise NotImplementedError("captured snapshot copies start at row 0")
        return self._view.slots, self._view.snapshot_targets
