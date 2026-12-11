"""GPU-native input preparation for the MTP draft / verify forwards.

Motivation (measured on Qwen3.5-0.8B, 1×H200, 64 concurrent greedy decodes with
host-side phase profiling): one fused MTP step cost ~12.4 ms, of which ~4.3 ms was
**host** time spent rebuilding input arrays in Python -- ``cal_input`` for the
draft batch (0.5 ms) and for the verify batch (1.5 ms), the per-seq GPU
context-length bookkeeping (2.1 ms) and the dummy pad-``GenerationSequence`` objects the
padded buckets needed. All of that is pure overhead: the arrays are simple
affine functions of *per-sequence* facts the engine already knows, and the
verify batch's token ids already live on the GPU (they are the draft chain's
output). Only the sequences' page tables genuinely have to cross the PCIe bus.

This module removes that host work by keeping a persistent batch representation:

* keeps the per-sequence facts in **persistent pinned staging buffers** (no
  per-step allocation, no ``pin_memory()`` call, no ``torch.tensor(list)``),
* ships them to the GPU in **three small H2D copies** (metadata, page tables,
  SSM block tables),
* derives every **per-token** array (positions, slot_mapping, seq_lens,
  query_start_loc, token ids, mrope positions) with vectorized CUDA ops written
  **directly into the static input buffers** that the captured draft / verify
  CUDA graphs read, and
* pads a bucket by writing dummy rows on the GPU instead of building throwaway
  ``GenerationSequence`` objects on the host.

The formulas mirror ``InputData._cal_*`` exactly for the shapes MTP uses (one
token per seq for a draft step, a uniform ``1+k`` query over a cached context
for a verify step).
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

from gllm.runtime.device_page_table import DevicePageTables
from gllm.runtime.forward_metadata import ForwardMetadataPlan, MetadataMaterialization
from gllm.runtime.input_kernels import ROW_W, RowField, derive_token_metadata
from gllm.runtime.sequence import GenerationSequence

# Per-row facts use the ordinary input row layout (``input_kernels.ROW_*``):
# context length, page-table row and page count, plus the speculative anchor
# token (``RowField.X1``), mrope delta and SSM resume column. A draft or verify
# batch is uniform, so its query length and token offsets are passed to the
# derivation kernel instead of staged. One ``[bucket, ROW_W]`` int64 H2D per
# prepared batch.

# A draft step's query sits at the position of the TARGET HIDDEN STATE it
# consumes, not at the context length.  The MTP/EAGLE head stores the entry at
# position ``p`` as ``(target_hidden[p], embed(token[p+1]))``, so a context of
# ``ctx`` committed tokens drafts from ``ctx - 1`` while feeding ``token[ctx]``.
# ``model_runner``'s CPU builders must agree with this exactly.
MTP_DRAFT_POS_OFFSET = -1

# A CUDA-graph padding row holds what ``ModelRunner.create_dummy_seqs``'s
# 1-token dummy sequence holds -- one cached token, token id 1, SSM resume
# column 1 -- and reads one page from the page table's dummy-page row, so its
# writes land in the reserved dummy page.
PAD_ROW = {
    RowField.CTX: 1,
    RowField.X1: 1,
    RowField.NUM_ACCEPTED: 1,
    RowField.PAGES: 1,
}


@dataclass(frozen=True)
class MtpDraftMaterializer:
    """Per-forward binding for a uniform GPU-native MTP draft batch."""

    prep: "MtpGpuPrep"
    seqs: List[GenerationSequence]
    materialization = MetadataMaterialization.GPU_UNIFORM

    def materialize_buffers(
        self, input_data, plan: ForwardMetadataPlan
    ) -> None:
        if plan.num_decodes != plan.batch_size or plan.max_query_len != 1:
            raise ValueError("MTP draft materializer requires one-token decode rows")
        self.prep._write_draft_buffers(input_data)
        input_data.mark_gpu_buffer_shapes(seqs=self.seqs, plan=plan)


@dataclass(frozen=True)
class MtpVerifyMaterializer:
    """Per-forward binding for a uniform GPU-native MTP verify batch."""

    prep: "MtpGpuPrep"
    seqs: List[GenerationSequence]
    drafts_gpu: torch.Tensor
    materialization = MetadataMaterialization.GPU_UNIFORM

    def materialize_buffers(
        self, input_data, plan: ForwardMetadataPlan
    ) -> None:
        if plan.num_mtp_verify_rows != plan.batch_size:
            raise ValueError("uniform MTP materializer requires all rows to verify")
        qlen = plan.fast_q_len_per_req
        self.prep._write_verify_buffers(input_data, qlen, self.drafts_gpu)
        input_data.mark_gpu_buffer_shapes(seqs=self.seqs, plan=plan)


@dataclass(frozen=True)
class MtpMixedPatchMaterializer:
    """Per-forward binding for GPU patching of mixed MTP rows."""

    prep: "MtpGpuPrep"
    drafts_gpu: torch.Tensor
    materialization = MetadataMaterialization.CPU_WITH_GPU_PATCH

    def materialize_buffers(
        self, input_data, plan: ForwardMetadataPlan
    ) -> None:
        self.prep._write_mixed_patch_buffers(
            input_data,
            plan.fast_q_len_per_req,
            self.drafts_gpu,
        )


class MtpGpuPrep:
    """Persistent staging buffers + GPU builders for MTP input preparation.

    One instance per :class:`ModelRunner`. ``max_bs`` is the largest captured
    graph bucket (batch rows), ``max_blocks`` the page-table width of the
    engine's static ``block_table`` buffer.
    """

    def __init__(
        self,
        *,
        max_bs: int,
        page_tables: DevicePageTables,
        bt_width: int,
        page_size: int,
        uses_mrope: bool,
        device: torch.device,
    ):
        self.max_bs = max_bs
        self.page_tables = page_tables
        self.bt_width = bt_width
        self.page_size = page_size
        self.uses_mrope = uses_mrope
        self.device = device

        # --- persistent host staging (pinned; filled through numpy views) ---
        self._h_rows = torch.zeros((max_bs, ROW_W), dtype=torch.int64, device="cpu", pin_memory=True)
        self._h_bt = torch.zeros((max_bs, max(bt_width, 1)), dtype=torch.int32, device="cpu", pin_memory=True)

        # The overlap worker launches N+1 before collecting N. Pinned H2D
        # sources must remain immutable until their copies finish, even when
        # the Python launch has returned. Alternate slots and guard reuse by
        # an event recorded immediately after staging, rather than waiting for
        # the entire model forward.
        self._host_slots = [
            (self._h_rows, self._h_bt),
            tuple(torch.zeros_like(t, pin_memory=True) for t in (self._h_rows, self._h_bt)),
        ]
        self._host_copy_done = [torch.cuda.Event(), torch.cuda.Event()]
        self._host_copy_pending = [False, False]

        # --- persistent device mirrors ---
        self._d_rows = torch.zeros((max_bs, ROW_W), dtype=torch.int64, device=device)
        self._d_bt = torch.zeros(
            (max_bs, max(bt_width, 1)), dtype=torch.int32, device=device
        )
        # Per-row block table for consumers that read one directly (DSpark
        # drafting); allocated by ``enable_block_table``.
        self._d_pt: Optional[torch.Tensor] = None

        # Cached ``arange`` helpers (avoid re-allocating them every step).
        self._ar_cache = {}
        # Widest page table among the staged rows: the block-table columns the
        # kernels may read (later columns are stale padding no kernel reads).
        self.pt_cols = 1
        # Batch geometry of the last ``push_meta`` + the (epoch, bucket) it was
        # staged for, so the draft and verify phases of one MTP step share a
        # single staging pass (their per-seq facts are identical: the page
        # tables are pre-allocated for the whole speculative window up front).
        self.nd = 0
        self.bucket = 0
        self._staged = (-1, -1)

    # host -> device: per-sequence facts
    def _arange(self, n: int, dtype=torch.int64) -> torch.Tensor:
        key = (n, dtype)
        ar = self._ar_cache.get(key)
        if ar is None:
            ar = torch.arange(n, dtype=dtype, device=self.device)
            self._ar_cache[key] = ar
        return ar

    def enable_block_table(self) -> torch.Tensor:
        """Keep a per-row ``[max_bs, max_blocks]`` block table up to date."""
        if self._d_pt is None:
            self._d_pt = torch.zeros(
                (self.max_bs, self.page_tables.table.shape[1]),
                dtype=torch.int32, device=self.device,
            )
        return self._d_pt

    def push_meta(
        self,
        seqs: List[GenerationSequence],
        bucket: int,
        *,
        epoch: int,
        ctx_lens: List[int],
        x1: List[int],
        dummy_page: int,
        row_meta: Optional[np.ndarray] = None,
        mrope_deltas: Optional[List[int]] = None,
        ctx_lens_gpu: Optional[torch.Tensor] = None,
        x1_gpu: Optional[torch.Tensor] = None,
        num_accepted_gpu: Optional[torch.Tensor] = None,
    ) -> None:
        """Stage + H2D this step's per-sequence facts for rows ``[0, bucket)``.

        ``ctx_lens[i]`` is the number of already-cached tokens of ``seqs[i]``
        (the position its first new token lands on) and ``x1[i]`` its first new
        token id. Rows ``[len(seqs), bucket)`` are the CUDA-graph padding: they
        get context length 1 and the page table's dummy-page row, so every
        derived index lands in the reserved dummy page.

        ``epoch`` identifies the MTP step; re-staging the same (epoch, bucket) is
        a no-op so the draft and verify phases only pay for it once.

        ``row_meta`` is the engine core's staged row meta of ``seqs``
        (``[nd, ROW_W]``): its context lengths, device page-table rows and
        page counts stand in for the ones read off ``seqs``.
        """
        nd = len(seqs)
        assert bucket <= self.max_bs, (bucket, self.max_bs)
        if self._staged == (epoch, bucket):
            return
        self._staged = (epoch, bucket)
        self.nd = nd
        self.bucket = bucket

        slot = epoch % len(self._host_slots)
        if self._host_copy_pending[slot]:
            self._host_copy_done[slot].synchronize()
        h_rows, h_bt = self._host_slots[slot]

        # Page-table rows (only their growth is uploaded) and the SSM resume
        # column / block table per row.
        tables = self.page_tables
        tables.set_dummy_page(dummy_page)
        if row_meta is None:
            rows_np, counts_np = tables.sync(seqs)
        else:
            tables.flush()
            rows_np, counts_np = row_meta[:, RowField.TABLE], row_meta[:, RowField.PAGES]
        self.pt_cols = max(int(counts_np.max()) if nd else 1, 1)
        w = self.bt_width
        bt = h_bt.numpy() if w else None
        if w and nd:
            ssm_rows = [seq.ssm_block_table for seq in seqs]
            if None in ssm_rows:
                ssm_rows = [
                    row if row is not None
                    else [seq.recurrent_state_slot or 0] + [0] * (w - 1)
                    for seq, row in zip(seqs, ssm_rows)
                ]
            bt[:nd, :w] = ssm_rows

        meta = h_rows.numpy()
        meta[:bucket] = 0
        meta[:nd, RowField.CTX] = ctx_lens if row_meta is None else row_meta[:, RowField.CTX]
        meta[:nd, RowField.TABLE] = rows_np
        meta[:nd, RowField.PAGES] = counts_np
        meta[:nd, RowField.X1] = x1
        # The host commits each accepted column to column 0 (see
        # ``_mtp_decode``), so a host-staged row always resumes from it; a
        # chained step overwrites this from the device state below.
        meta[:nd, RowField.NUM_ACCEPTED] = 1
        if mrope_deltas is not None:
            meta[:nd, RowField.DELTA] = mrope_deltas
        if bucket > nd:
            meta[nd:bucket] = self.pad_row()
            if w:
                bt[nd:bucket, :w] = 0

        self._d_rows[:bucket].copy_(h_rows[:bucket], non_blocking=True)
        if w:
            self._d_bt[:bucket].copy_(h_bt[:bucket], non_blocking=True)

        self._host_copy_done[slot].record(torch.cuda.current_stream(self.device))
        self._host_copy_pending[slot] = True

        # A chained overlap-MTP step is launched before the predecessor's CPU
        # completion is finalized.  In that case the host values above are
        # intentionally optimistic placeholders; overwrite the authoritative
        # fields from the predecessor's GPU-resident state on the same stream.
        # Page/block tables still come from the CPU allocator, whose optimistic
        # reservation is a safe upper bound for the real accepted length.
        if ctx_lens_gpu is not None:
            self._d_rows[:nd, RowField.CTX].copy_(ctx_lens_gpu[:nd])
        if x1_gpu is not None:
            self._d_rows[:nd, RowField.X1].copy_(x1_gpu[:nd])
        if num_accepted_gpu is not None:
            self._d_rows[:nd, RowField.NUM_ACCEPTED].copy_(num_accepted_gpu[:nd])
        if self._d_pt is not None:
            rows = self._d_rows[:bucket]
            tables.gather_block_table(
                rows[:, RowField.TABLE], rows[:, RowField.PAGES], self._d_pt[:bucket]
            )

    def pad_row(self) -> np.ndarray:
        """A full padding row (:data:`PAD_ROW`, dummy page-table row)."""
        row = np.zeros(ROW_W, dtype=np.int64)
        for field, value in PAD_ROW.items():
            row[field] = value
        row[RowField.TABLE] = self.page_tables.dummy_row
        return row

    def fill_padding(self) -> None:
        """Make every device row a padding row (graph capture warm-up)."""
        self._d_rows.copy_(torch.from_numpy(self.pad_row()).expand_as(self._d_rows))

    def x1_gpu(self, nd: int) -> torch.Tensor:
        """The staged ``x1`` token ids, already on the device (int64 ``[nd]``)."""
        return self._d_rows[:nd, RowField.X1]

    def ctx_gpu(self, n: int) -> torch.Tensor:
        """The staged context lengths on the device (int64 ``[n]``)."""
        return self._d_rows[:n, RowField.CTX]

    def verify_materializer(
        self,
        *,
        seqs: List[GenerationSequence],
        drafts_gpu: torch.Tensor,
    ) -> MtpVerifyMaterializer:
        """Bind this persistent writer to one uniform verify forward."""
        return MtpVerifyMaterializer(self, seqs, drafts_gpu)

    def draft_materializer(
        self, *, seqs: List[GenerationSequence]
    ) -> MtpDraftMaterializer:
        """Bind this persistent writer to one uniform draft forward."""
        return MtpDraftMaterializer(self, seqs)

    def mixed_patch_materializer(
        self, *, drafts_gpu: torch.Tensor
    ) -> MtpMixedPatchMaterializer:
        """Bind this persistent writer to one mixed-forward GPU patch."""
        return MtpMixedPatchMaterializer(self, drafts_gpu)

    # device: per-token arrays straight into the static input buffers
    def _derive_rows(self, input_data, rows: int, qlen: int, ctx_offset: int) -> None:
        """Positions, KV slots, seq lens and block table for the first ``rows``.

        Row ``i`` holds ``qlen`` tokens at positions ``ctx_i + ctx_offset ..``
        packed at ``i * qlen``; the same kernel derives ordinary inputs.
        """
        derive_token_metadata(
            self._d_rows,
            self.page_tables.table,
            input_data.positions,
            input_data.slot_mapping,
            input_data.seq_lens,
            input_data.block_table,
            num_rows=rows,
            max_query_len=qlen,
            cols=self.pt_cols,
            page_size=self.page_size,
            ctx_offset=ctx_offset,
            uniform_qlen=qlen,
        )
        if self.uses_mrope:
            # Decode-side mrope positions are the plain position plus the
            # prefill-time delta, identical on all three rows (see
            # ``MRotaryEmbedding.get_next_input_positions``).
            ntok = rows * qlen
            mp = (
                input_data.positions[:ntok].view(rows, qlen)
                + self._d_rows[:rows, RowField.DELTA].unsqueeze(1)
            ).reshape(1, -1)
            input_data.mrope_positions[:, :ntok].copy_(mp.expand(3, ntok))

    def _fill_common(self, input_data, qlen: int, ctx_offset: int = 0):
        """Shared writes for a uniform ``qlen``-per-row batch of ``bucket`` rows."""
        bucket = self.bucket
        self._derive_rows(input_data, bucket, qlen, ctx_offset)
        input_data.query_start_loc[: bucket + 1].copy_(
            self._arange(bucket + 1, torch.int32) * qlen
        )

    def _fill_ssm(self, input_data):
        """SSM (hybrid GDN) per-row metadata: block table + resume column."""
        if not input_data.use_ssm_cache:
            return
        bucket = self.bucket
        bt = self._d_bt[:bucket]
        input_data.recurrent_state_slot_per_seq[:bucket].copy_(bt[:, 0])
        input_data.has_initial_state_per_seq[:bucket].fill_(True)
        input_data.ssm_snapshot_write_slot_per_seq[:bucket].fill_(-1)
        if self.bt_width and hasattr(input_data, "ssm_block_table_2d"):
            w = self.bt_width
            input_data.ssm_block_table_2d[:bucket, :w].copy_(bt[:, :w])
            input_data.ssm_num_accepted[:bucket].copy_(
                self._d_rows[:bucket, RowField.NUM_ACCEPTED].to(torch.int32)
            )

    def _write_draft_buffers(self, input_data) -> None:
        """Prepare a draft-chain step: one query token per row.

        The query lands at ``ctx + MTP_DRAFT_POS_OFFSET`` -- the position of the
        target hidden state the head consumes -- and carries ``token[ctx]``.
        The token ids themselves are not written here: the captured draft graph
        feeds the MTP head from ``MtpHeadDrafter._d_tok`` instead. The SSM
        metadata is also skipped: the MTP head is a single *full-attention*
        block (Qwen3.5) or an MLA block (DeepSeek), so no GDN layer reads it
        during a draft.
        """
        self._fill_common(input_data, 1, MTP_DRAFT_POS_OFFSET)

    def _write_verify_buffers(
        self,
        input_data,
        qlen: int,
        drafts_gpu: torch.Tensor,
    ) -> None:
        """Prepare the uniform ``1+k`` verify batch.

        Row ``i`` gets query tokens ``[x1_i, d_i1 .. d_ik]`` at absolute
        positions ``ctx_i .. ctx_i + qlen - 1`` over its cached context.
        ``drafts_gpu`` is the ``[nd, qlen-1]`` GPU draft matrix produced by the
        draft chain -- the token ids never round-trip through the host.
        """
        bucket, nd = self.bucket, self.nd
        ntok = bucket * qlen
        self._fill_common(input_data, qlen)
        self._fill_ssm(input_data)

        tok = input_data.tokens[:ntok].view(bucket, qlen)
        tok[:nd, 0] = self._d_rows[:nd, RowField.X1]
        if qlen > 1:
            tok[:nd, 1:].copy_(drafts_gpu[:nd, : qlen - 1])
        if bucket > nd:
            # Same filler the dummy pad seqs used (``[1] * (ctx + qlen)``).
            tok[nd:].fill_(1)

    def _write_mixed_patch_buffers(
        self,
        input_data,
        qlen: int,
        drafts_gpu: torch.Tensor,
    ) -> None:
        """Patch the MTP verify rows of a ragged mixed target batch on the GPU.

        ``InputData.cal_input`` deliberately builds the successor from the
        scheduler's optimistic fixed-width placeholders.  Query widths and
        page reservations are already valid, but the predecessor's *accepted*
        context length, relay x1, GDN resume column and derived per-token
        metadata only become authoritative on the GPU.  Rewrite just the
        leading uniform verify rows after the ordinary mixed H2D preparation;
        the following ragged prefill rows remain untouched.
        """
        nd = self.nd
        if nd == 0:
            return
        ntok = nd * qlen
        self._derive_rows(input_data, nd, qlen, 0)

        tok = input_data.tokens[:ntok].view(nd, qlen)
        tok[:, 0].copy_(self._d_rows[:nd, RowField.X1])
        if qlen > 1:
            tok[:, 1:].copy_(drafts_gpu[:nd, : qlen - 1])

        if input_data.use_ssm_cache:
            input_data.recurrent_state_slot_per_seq[:nd].copy_(self._d_bt[:nd, 0])
            input_data.has_initial_state_per_seq[:nd].fill_(True)
            input_data.ssm_snapshot_write_slot_per_seq[:nd].fill_(-1)
            if self.bt_width and hasattr(input_data, "ssm_block_table_2d"):
                input_data.ssm_block_table_2d[:nd, : self.bt_width].copy_(
                    self._d_bt[:nd, : self.bt_width]
                )
                input_data.ssm_num_accepted[:nd].copy_(
                    self._d_rows[:nd, RowField.NUM_ACCEPTED].to(torch.int32)
                )
