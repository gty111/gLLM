from bisect import bisect_left
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

from gllm.distributed.parallel_state import get_pp_size
from gllm.runtime.forward_metadata import ForwardMetadataPlan, MetadataMaterialization
from gllm.runtime.input_kernels import ROW_W, RowField, derive_token_metadata
from gllm.runtime.device_page_table import REC_ATTR, shared_device_page_tables
from gllm.runtime.memory_manager import MemoryManager
from gllm.runtime.sequence import GenerationSequence
from gllm.utils import async_tensor_h2d, cdiv, round_down


@dataclass(frozen=True)
class CpuInputMetadataMaterializer:
    """Build ordinary pinned-CPU metadata for one forward."""

    seqs: List[GenerationSequence]
    materialization = MetadataMaterialization.CPU

    def materialize_buffers(
        self, input_data: "InputData", plan: ForwardMetadataPlan
    ) -> None:
        input_data._materialize_cpu_metadata(self.seqs, plan)


@dataclass(frozen=True)
class StagedInputMaterializer:
    """Install a step the engine core already packed (see ``cal_input_staged``)."""

    seqs: List[GenerationSequence]
    step: object
    device: object
    materialization = MetadataMaterialization.CPU

    def materialize_buffers(
        self, input_data: "InputData", plan: ForwardMetadataPlan
    ) -> None:
        input_data._materialize_staged(self.seqs, self.step, self.device, plan)


@dataclass(frozen=True)
class PrebuiltCpuMetadataMaterializer:
    """Install scheduler-prebuilt CPU metadata without touching GPU buffers."""

    source: "InputData"
    materialization = MetadataMaterialization.CPU

    def materialize_buffers(
        self, input_data: "InputData", plan: ForwardMetadataPlan
    ) -> None:
        input_data._copy_prebuilt_cpu_metadata(self.source)


class InputData:
    def __init__(
        self,
        use_buffer: bool,
        memory_manager: MemoryManager,
        max_seq_length,
        max_running_seqs=None,
    ):

        self.page_size = memory_manager.page_size
        self.max_num_block = (max_seq_length + self.page_size - 1) // self.page_size
        self.use_mla = memory_manager.use_mla
        # Some models carry a per-request recurrent state alongside their KV
        # pages: a hybrid (Qwen3.5 GDN / Mamba) conv+temporal state, or
        # DeepSeek-V4's learned KV-compressor windows. ``use_recurrent_state``
        # gates the per-seq slot buffer both families need; ``use_ssm_cache``
        # additionally gates the GDN-only snapshot / MTP-block-table buffers.
        # Both mirror how ``use_mla`` gates the alternate KV layout above.
        self.use_recurrent_state = memory_manager.use_recurrent_state
        self.use_ssm_cache = memory_manager.use_ssm_cache
        self.memory_manager: MemoryManager = memory_manager
        self.use_buffer = use_buffer
        self.requires_mrope_buffer = getattr(memory_manager, "requires_mrope_buffer", False)
        # One canonical description of the current forward's batch geometry.
        # CPU input builders, MTP GPU prep and attention backends all consume
        # this plan instead of independently inferring decode/verify/prefill
        # splits from their own staging buffers.
        self.forward_metadata_plan: Optional[ForwardMetadataPlan] = None

        if self.use_mla:
            self.chunked_prefill_workspace_size = 128 * 1024

        if use_buffer:
            assert max_running_seqs is not None and max_seq_length is not None
            device = torch.device("cuda", torch.cuda.current_device())
            self.tokens = torch.zeros(
                max_seq_length, dtype=torch.long, device=device
            )
            self.positions = torch.zeros(
                max_seq_length, dtype=torch.long, device=device
            )
            self.mrope_positions = torch.zeros(
                (3, max_seq_length), dtype=torch.long, device=device
            )
            self.slot_mapping = torch.zeros(
                max_seq_length * max_running_seqs,
                dtype=torch.int64,
                device=device,
            )
            self.block_table = torch.zeros(
                (max_running_seqs, self.max_num_block),
                dtype=torch.int32,
                device=device,
            )
            self.seq_lens = torch.zeros(
                max_running_seqs, dtype=torch.int32, device=device
            )
            self.query_start_loc = torch.zeros(
                max_running_seqs + 1, dtype=torch.int32, device=device
            )
            # Live requests' page tables stay resident on the device and are
            # shared with every other InputData on this memory manager (MTP
            # draft/verify inputs); a step uploads only new pages.
            self.page_tables = shared_device_page_tables(
                memory_manager, max_running_seqs, self.max_num_block, device
            )
            self._row_meta_dev = torch.zeros(
                (max_running_seqs, ROW_W), dtype=torch.int64, device=device
            )

            if self.use_recurrent_state:
                # Per-seq recurrent working-slot id, indexed by the row in the
                # batch. The GDN kernels read it as their ``cache_indices``
                # argument; DeepSeek-V4 gathers/stores its compressor windows
                # with it. Slot 0 is the CUDA-graph dummy slot, so padded
                # decode rows go there harmlessly.
                self.recurrent_state_slot_per_seq = torch.zeros(
                    max_running_seqs, dtype=torch.int32, device=device
                )

            if self.use_ssm_cache:
                # 1 for sequences whose prefix-state already lives in
                # ``ssm_state[recurrent_state_slot_per_seq[i]]`` (either chunked-
                # prefill continuation or prefix-cache hit). Passed to the
                # conv1d / chunk-GDN kernels as ``has_initial_state``.
                self.has_initial_state_per_seq = torch.zeros(
                    max_running_seqs, dtype=torch.bool, device=device
                )
                # Snapshot arena slot the GDN layer should write into AT
                # END OF THIS FORWARD for each seq, or -1 to skip. Populated
                # by ``_cal_ssm_metadata`` from the snapshot blocks the
                # engine core's plan named, for prefill rows that end
                # exactly on a page boundary. Decode steps never snapshot — they would only
                # produce duplicate states with the working slot.
                self.ssm_snapshot_write_slot_per_seq = torch.full(
                    (max_running_seqs,), -1, dtype=torch.int32, device=device
                )
                self._ssm_checkpoint_buffer = torch.empty(
                    (max_running_seqs, 2), dtype=torch.int32, device=device
                )
                # Snapshot source/destination slots are derived once on the
                # host and reused by every GDN layer.  Keeping stable device
                # buffers avoids a synchronizing ``nonzero`` plus repeated
                # index/cast kernels in each layer.
                self.ssm_snapshot_src_idx = torch.empty(
                    max_running_seqs, dtype=torch.long, device=device
                )
                self.ssm_snapshot_dst_idx = torch.empty(
                    max_running_seqs, dtype=torch.long, device=device
                )
                # MTP verify 2D block table: static GPU buffers let the verify
                # forward run inside a CUDA graph (the values are
                # refilled via ``copy_to_input_buffer`` before each replay; the
                # buffer address stays fixed across capture/replay). Width is
                # ``1 + speculative_num_draft_tokens`` (rolling col + k checkpoint cols); 0 when MTP off.
                speculative_num_draft_tokens = getattr(memory_manager, "speculative_num_draft_tokens", 0) or 0
                self._mtp_bt_width = 1 + speculative_num_draft_tokens
                if speculative_num_draft_tokens > 0:
                    self.ssm_block_table_2d = torch.zeros(
                        (max_running_seqs, self._mtp_bt_width),
                        dtype=torch.int32,
                        device=device,
                    )
                    self.ssm_num_accepted = torch.ones(
                        max_running_seqs, dtype=torch.int32, device=device
                    )

            if self.use_mla:
                self.workspace = torch.empty(
                    (self.chunked_prefill_workspace_size, memory_manager.kv_head_dim),
                    device=device,
                )
                self.decode_seq_lens = torch.zeros(
                    max_running_seqs, dtype=torch.int32, device=device
                )
                self.prefill_query_start_loc = torch.zeros(
                    max_running_seqs + 1, dtype=torch.int32, device=device
                )

    def prepare_sample(self):
        staged = getattr(self, "staged_dev", None)
        if staged is not None:
            self._prepare_staged_sample(staged.sampling)
            return
        self.temperature = async_tensor_h2d(
            [seq.temperature if seq.temperature > 1e-5 else 1 for seq in self.seqs],
            self.memory_manager.dtype,
            "cuda",
            True,
        )
        self.top_p = async_tensor_h2d(
            [seq.top_p for seq in self.seqs], self.memory_manager.dtype, "cuda", True
        )
        self.top_k = async_tensor_h2d(
            [
                1 if seq.temperature == 0 else (
                    seq.top_k if seq.top_k != -1 else self.memory_manager.vocab_size
                )
                for seq in self.seqs
            ],
            torch.int32,
            "cuda",
            True,
        )
        # Build the per-seq ``[batch, vocab]`` repetition-penalty mask via the
        # persistent, incrementally-updated pool on the memory manager (see
        # ``MemoryManager.build_repetition_penalty_mask`` -- O(batch) per step
        # instead of rebuilding each seq's whole token history every step).
        self.repetition_penalty = self.memory_manager.build_repetition_penalty_mask(
            self.seqs
        )
        self.needs_repetition_penalty = self.repetition_penalty is not None

    def _prepare_staged_sample(self, sampling: torch.Tensor) -> None:
        """Sampling inputs the engine core packed per row, already on the
        device: temperature and top-p (f32 bits), then top-k (i32), each a
        run of ``batch``."""
        n = len(self.seqs)
        self.temperature = sampling[:n].view(torch.float32).to(self.memory_manager.dtype)
        self.top_p = sampling[n:2 * n].view(torch.float32).to(self.memory_manager.dtype)
        self.top_k = sampling[2 * n:3 * n]
        self.repetition_penalty = self.memory_manager.build_repetition_penalty_mask(self.seqs)
        self.needs_repetition_penalty = self.repetition_penalty is not None

    def cal_input(
        self, seqs: List[GenerationSequence], *, num_decodes: Optional[int] = None
    ):
        """Plan and materialize the ordinary pinned-CPU metadata phase."""
        plan = ForwardMetadataPlan.from_sequences(seqs, num_decodes=num_decodes)
        plan.materialize(self, CpuInputMetadataMaterializer(seqs))

    def cal_input_staged(
        self, seqs: List[GenerationSequence], step, device, *, num_decodes: int,
        num_mtp_verify_rows: int = 0,
    ):
        """Materialize a step from the engine core's packed input
        (:class:`~gllm.runtime.core_plan.Plan`), whose device section is
        already uploaded (``device``, a ``DeviceStep``) and whose table
        writes are already applied.

        A verify step's leading ``num_mtp_verify_rows`` rows hold the
        predecessor's upper-bound context and placeholder ids; the caller
        patches them on the device before the forward."""
        plan = ForwardMetadataPlan(
            materialization=MetadataMaterialization.CPU,
            query_lens=step.meta[:, RowField.QLEN].tolist(),
            num_decodes=num_decodes,
            num_mtp_verify_rows=num_mtp_verify_rows,
        )
        plan.materialize(self, StagedInputMaterializer(seqs, step, device))

    def _materialize_staged(self, seqs, step, device, plan) -> None:
        n = len(seqs)
        meta = step.meta
        self.seqs = seqs
        self.embedding_size = 0
        self.num_mtp_verify_rows = plan.num_mtp_verify_rows
        self.is_mtp_verify = 0 < plan.num_mtp_verify_rows == n
        self.num_decodes = plan.num_decodes
        self.num_decode_tokens = plan.num_decodes
        self.num_prefills = n - plan.num_decodes
        # Views of the pinned plan; the device section is on its way.
        self.staged_dev = device
        self.row_meta_cpu = meta
        self.tokens_cpu = torch.from_numpy(step.ids)
        self.mrope_positions_cpu = None
        ctx = meta[:, RowField.CTX].astype(np.int32)
        qlen = meta[:, RowField.QLEN].astype(np.int32)
        seq_lens_np = ctx + qlen
        qsl_np = np.empty(n + 1, dtype=np.int32)
        qsl_np[0] = 0
        np.cumsum(qlen, out=qsl_np[1:])
        self.seq_lens_cpu = torch.from_numpy(seq_lens_np)
        self.max_seq_len = int(seq_lens_np.max())
        self.query_start_loc_cpu = torch.from_numpy(qsl_np)
        self.max_query_len = int(qlen.max())
        self.row_ctx_cpu = ctx
        self.row_qlen_cpu = qlen
        self.row_table_cpu = meta[:, RowField.TABLE].astype(np.int32)
        # The core owns the rows: no epoch to revalidate against.
        self.row_table_epoch = None
        pages = meta[:, RowField.PAGES].astype(np.int32)
        self.row_pages_cpu = pages
        self.block_table_cols = max(1, int(pages.max()))
        if self.use_recurrent_state:
            self._cal_recurrent_state_metadata(seqs)
        if self.use_ssm_cache:
            self._cal_ssm_metadata(seqs, num_decodes=plan.num_decodes)
        if self.use_mla:
            self._cal_mla_metadata(seqs)

    def _materialize_cpu_metadata(
        self,
        seqs: List[GenerationSequence],
        plan: ForwardMetadataPlan,
    ):
        assert len(seqs) != 0
        self.seqs = seqs
        self.embedding_size = 0
        self.row_meta_cpu = None
        self.staged_dev = None
        # Keep legacy model/scheduler accessors as a projection of the plan;
        # they must never independently re-classify the same rows.
        self.num_mtp_verify_rows = plan.num_mtp_verify_rows
        self.is_mtp_verify = (
            plan.num_mtp_verify_rows == plan.batch_size
            and plan.num_mtp_verify_rows > 0
        )
        self.num_decodes = plan.num_decodes
        self.num_decode_tokens = plan.num_decodes
        self.num_prefills = plan.batch_size - plan.num_decodes

        # One pass over the rows; per-token positions / KV slots and the
        # block table are derived on the device from these per-row facts
        # (``_derive_device_metadata``). The same pass finds each row's
        # device page-table row and queues the pages it gained: an inline
        # ``DevicePageTables.sync`` (same fast path, ``row_for`` otherwise),
        # kept inline so the batch is walked once.
        n = len(seqs)
        tokens: List[int] = []
        ctx_l: List[int] = []
        seq_len_l: List[int] = []
        qlen_l: List[int] = []
        table_rows: List[int] = []
        page_counts: List[int] = []
        tables = getattr(self.memory_manager, "_device_page_tables", None)
        if tables is not None:
            tables.begin()
            owner = tables.owner
            row_for = tables.row_for
        for seq in seqs:
            computed = seq.computed_token_num
            seq_len = seq.seq_len
            ctx_l.append(computed)
            seq_len_l.append(seq_len)
            qlen_l.append(seq.to_compute_token_num)
            tokens.extend(
                seq[computed:seq_len]
                if seq.to_compute_tokens is None
                else seq.to_compute_tokens
            )
            pt = seq.page_table
            pages = len(pt)
            page_counts.append(pages)
            if tables is not None:
                rec = getattr(seq, REC_ATTR, None)
                if (
                    rec is not None and rec[1] is pt and rec[2] == pages
                    and owner[rec[0]] is rec
                ):
                    table_rows.append(rec[0])
                else:
                    table_rows.append(row_for(seq, pt, pages, table_rows))
        # Pinned so the H2D in ``copy_to_input_buffer`` stays asynchronous.
        self.tokens_cpu = torch.tensor(tokens, dtype=torch.long, device="cpu", pin_memory=True)
        self.mrope_positions_cpu = None
        ctx = np.array(ctx_l, dtype=np.int32)
        seq_lens_np = np.array(seq_len_l, dtype=np.int32)
        qlen = np.array(qlen_l, dtype=np.int32)
        qsl = torch.empty(n + 1, dtype=torch.int32, device="cpu", pin_memory=True)
        qsl_np = qsl.numpy()
        qsl_np[0] = 0
        np.cumsum(qlen, out=qsl_np[1:])
        self.seq_lens_cpu = torch.from_numpy(seq_lens_np)
        self.max_seq_len = int(seq_lens_np.max())
        self.query_start_loc_cpu = qsl
        self.max_query_len = int(qlen.max())
        self.row_ctx_cpu = ctx
        self.row_qlen_cpu = qlen
        self.block_table_cols = max(1, max(page_counts))
        if tables is not None:
            rows_np = np.array(table_rows, dtype=np.int32)
            tables.end(rows_np)
            self.row_table_cpu = rows_np
            self.row_table_epoch = tables.epoch
        else:
            self.row_table_cpu = None
        self.row_pages_cpu = np.array(page_counts, dtype=np.int32)
        num_positions = int(seq_lens_np.sum(dtype=np.int64) - ctx.sum(dtype=np.int64))
        if self.tokens_cpu.shape[0] != num_positions or (
            int(qsl_np[-1]) != num_positions
        ):
            rows = [
                {
                    "seq_id": s.seq_id,
                    "tokens": len(s.token_ids),
                    "computed": s.computed_token_num,
                    "to_compute": s.to_compute_token_num,
                    "seq_len": s.seq_len,
                    "prompt_len": s.prompt_len,
                    "computed_prompt": s.computed_prompt,
                    "mtp_pending": getattr(s, "_mtp_async_pending", False),
                    "tail": s.token_ids[-6:],
                }
                for s in seqs
            ]
            raise RuntimeError(
                "input token/position shape mismatch: "
                f"tokens={tuple(self.tokens_cpu.shape)} "
                f"positions={num_positions} rows={rows}"
            )

        if self.use_recurrent_state:
            self._cal_recurrent_state_metadata(seqs)

        if self.use_ssm_cache:
            self._cal_ssm_metadata(seqs, num_decodes=plan.num_decodes)

        if self.use_mla:
            self._cal_mla_metadata(seqs)

    def _cal_recurrent_state_metadata(self, seqs: List[GenerationSequence]):
        """Build the per-seq recurrent working-slot ids for this batch.

        ``recurrent_state_slot_per_seq[i]`` = ``seqs[i].recurrent_state_slot``,
        or 0 (the dummy slot) if the seq somehow has none, which should never
        happen because the scheduler allocates one before this method is
        called. Shared by GDN/Mamba and DeepSeek-V4.
        """
        slots = np.asarray(
            [seq.recurrent_state_slot or 0 for seq in seqs], dtype=np.int32
        )
        self.recurrent_state_slot_per_seq_cpu = torch.as_tensor(
            slots, device="cpu"
        ).pin_memory()

    def _cal_ssm_metadata(
        self, seqs: List[GenerationSequence], *, num_decodes: Optional[int] = None
    ):
        """Build the GDN-only initial-state flag + snapshot target.

        * ``has_initial_state_per_seq[i]`` = True when ``computed_token_num >
          0``. This covers both chunked-prefill continuation and prefix-cache
          hits whose snapshot the plan's state ops already copied into the
          working slot.
        * ``ssm_snapshot_write_slot_per_seq[i]`` = snapshot arena slot id to
          which the GDN layer should copy this seq's working state at the
          end of this forward, or -1 if no snapshot is wanted. Populated
          only for prefill rows whose chunk ends exactly on a page boundary
          and for which the segment's ``reserve_ssm_snapshot`` hook (the
          engine core's plan, with prefix caching on) returns a block.
        """
        bs = len(seqs)
        has_init = np.empty(bs, dtype=np.bool_)
        snap_targets = np.full(bs, -1, dtype=np.int32)
        snapshot_candidates = []
        snapshot_pending = []
        checkpoint_rows = []
        self.ssm_chunk_checkpoints = None

        # The engine core installs ``reserve_ssm_snapshot`` on the segment
        # when prefix caching is on. The segment itself is created lazily by
        # :meth:`MemoryManager.init`, so during the pre-init profile run
        # there may be none yet — fall back to ``None`` (no snapshots).
        segment = getattr(self.memory_manager, "segment", None)
        reserve = getattr(segment, "reserve_ssm_snapshot", None)
        page_size = self.memory_manager.page_size

        for i, seq in enumerate(seqs):
            has_init[i] = seq.computed_token_num > 0
            # Snapshot timing: prefill chunk landing on a page boundary. The
            # state block is reserved HERE, lazily, and only for boundaries on
            # the coarse ``ssm_snapshot_stride`` grid. Entries are borrowed
            # dynamically from the shared arena and can later be reclaimed
            # under KV/working-state pressure. Decode rows
            # skip this branch since ``computed_prompt`` flips True before any
            # decode token is emitted (see GenerationSequence), and ``reserve`` is None for
            # non-prefix-cache runs.
            # Honor the same partition as attention/MM when eager MTP
            # temporarily shifts a completed request inside its prompt.
            is_decode = seq.computed_prompt if num_decodes is None else i < num_decodes
            if reserve is None or is_decode:
                continue
            end_tokens = seq.computed_token_num + seq.to_compute_token_num
            snapshot_end = getattr(seq, "_ssm_snapshot_end", None) or end_tokens
            if snapshot_end == 0 or snapshot_end % page_size != 0:
                continue
            page_idx = (snapshot_end // page_size) - 1
            if page_idx < 0 or page_idx >= len(seq.page_table):
                continue
            page_num = seq.page_table[page_idx]
            offset = snapshot_end - seq.computed_token_num if snapshot_end < end_tokens else 0
            if get_pp_size() == 1:
                # Overlap scheduling prebuilds CPU metadata for a future batch.
                # That batch may subsequently be compacted or discarded after
                # the preceding async completion retires some rows. Reserving a
                # snapshot here would therefore publish storage for a forward
                # that might never launch. Keep only the allocation-free intent;
                # ``copy_to_input_buffer`` materializes it immediately before
                # H2D, after the prefetched batch is known to be executable.
                snapshot_candidates.append((i, page_num, snapshot_end, offset))
            else:
                # PP followers need the driver's slot assignment in the
                # scheduling payload, so retain the synchronous preparation
                # protocol until PP supports overlap scheduling.
                snap_slot = reserve(page_num, snapshot_end)
                if snap_slot is not None:
                    if offset:
                        checkpoint_rows.append((i, offset, snap_slot))
                    else:
                        snap_targets[i] = snap_slot
                    snapshot_pending.append((page_num, snap_slot))

        self.has_initial_state_per_seq_cpu = torch.as_tensor(
            has_init, device="cpu"
        ).pin_memory()
        self.ssm_snapshot_write_slot_per_seq_cpu = (
            torch.as_tensor(snap_targets, device="cpu").pin_memory()
        )
        self.ssm_snapshot_src_idx_cpu = torch.empty(
            0, dtype=torch.long, device="cpu", pin_memory=True
        )
        self.ssm_snapshot_dst_idx_cpu = torch.empty(
            0, dtype=torch.long, device="cpu", pin_memory=True
        )
        self._ssm_snapshot_valid_rows = ()
        self._ssm_snapshot_candidates = tuple(snapshot_candidates)
        self._ssm_snapshot_writes_pending = tuple(snapshot_pending)
        self._ssm_checkpoint_rows = tuple(checkpoint_rows)

        # Spec-decode 2D block table plus accepted count for hybrid MTP.
        # Built only when at least one seq carries a ``ssm_block_table`` (MTP on).
        # ``ssm_block_table_2d[i]`` = the seq's ``1+k`` state block ids; the GDN
        # verify kernel writes each verify token's post-state to its column and
        # reads the resume state from column ``num_accepted-1``. Non-MTP runs
        # leave these ``None`` and keep the scalar ``recurrent_state_slot_per_seq``.
        bt0 = next((s.ssm_block_table for s in seqs if s.ssm_block_table), None)
        if bt0 is not None:
            width = len(bt0)
            bt2d = np.zeros((len(seqs), width), dtype=np.int32)
            nacc = np.ones(len(seqs), dtype=np.int32)
            for i, seq in enumerate(seqs):
                if seq.ssm_block_table is not None:
                    bt2d[i, :] = seq.ssm_block_table
                    nacc[i] = seq.ssm_num_accepted
                else:
                    # Shouldn't happen in a homogeneous MTP batch; fall back to
                    # the scalar slot in column 0 so the kernel still resolves.
                    bt2d[i, 0] = seq.recurrent_state_slot or 0
            self.ssm_block_table_2d_cpu = torch.as_tensor(
                bt2d, device="cpu"
            ).pin_memory()
            self.ssm_num_accepted_cpu = torch.as_tensor(
                nacc, device="cpu"
            ).pin_memory()
        else:
            self.ssm_block_table_2d_cpu = None
            self.ssm_num_accepted_cpu = None

    def copy_to_input_buffer(self):
        self._query_start_loc_view = None
        assert self.use_buffer
        self._materialize_ssm_snapshot_targets()
        staged = getattr(self, "staged_dev", None)
        if staged is not None:
            self.tokens[: staged.ids.shape[0]].copy_(staged.ids)
        else:
            self.tokens[: self.tokens_cpu.shape[0]].copy_(
                self.tokens_cpu, non_blocking=True
            )
        self._derive_device_metadata()
        num_tokens = self.tokens_cpu.shape[0]
        if (
            hasattr(self, "mrope_positions_cpu")
            and self.mrope_positions_cpu is not None
        ):
            self.mrope_positions[:, : self.mrope_positions_cpu.shape[1]].copy_(
                self.mrope_positions_cpu, non_blocking=True
            )
        elif getattr(self, "requires_mrope_buffer", False):
            self.mrope_positions[:, :num_tokens].copy_(
                self.positions[:num_tokens].expand(3, -1)
            )
        if staged is not None:
            self.query_start_loc[: staged.query_start.shape[0]].copy_(staged.query_start)
        else:
            self.query_start_loc[: self.query_start_loc_cpu.shape[0]].copy_(
                self.query_start_loc_cpu, non_blocking=True
            )

        if self.use_recurrent_state:
            n_seqs = self.recurrent_state_slot_per_seq_cpu.shape[0]
            self.recurrent_state_slot_per_seq[:n_seqs].copy_(
                self.recurrent_state_slot_per_seq_cpu, non_blocking=True
            )

        if self.use_ssm_cache:
            n_seqs = self.has_initial_state_per_seq_cpu.shape[0]
            self.has_initial_state_per_seq[:n_seqs].copy_(
                self.has_initial_state_per_seq_cpu, non_blocking=True
            )
            self.ssm_snapshot_write_slot_per_seq[:n_seqs].copy_(
                self.ssm_snapshot_write_slot_per_seq_cpu, non_blocking=True
            )
            n_snapshot = self.ssm_snapshot_src_idx_cpu.shape[0]
            if n_snapshot:
                self.ssm_snapshot_src_idx[:n_snapshot].copy_(
                    self.ssm_snapshot_src_idx_cpu, non_blocking=True
                )
                self.ssm_snapshot_dst_idx[:n_snapshot].copy_(
                    self.ssm_snapshot_dst_idx_cpu, non_blocking=True
                )
            # MTP verify 2D block table + accepted-count into the static GPU
            # buffers (present only when MTP is on). Refilled every step so a
            # captured verify graph replays against the same buffer address.
            bt2d_cpu = getattr(self, "ssm_block_table_2d_cpu", None)
            if bt2d_cpu is not None and hasattr(self, "ssm_block_table_2d"):
                r, w = bt2d_cpu.shape
                self.ssm_block_table_2d[:r, :w].copy_(bt2d_cpu, non_blocking=True)
                self.ssm_num_accepted[: bt2d_cpu.shape[0]].copy_(
                    self.ssm_num_accepted_cpu, non_blocking=True
                )

        if self.use_mla:
            self._set_mla_metadata()

    def cal_and_set_input(
        self, seqs: List[GenerationSequence], *, num_decodes: Optional[int] = None
    ):
        if num_decodes is None:
            self.cal_input(seqs)
        else:
            self.cal_input(seqs, num_decodes=num_decodes)
        self.copy_to_input_buffer()

    def _derive_device_metadata(self) -> None:
        """Positions, KV slots, seq lens and block table from per-row facts."""
        num_rows = len(self.seqs)
        tables = self.page_tables
        staged = getattr(self, "staged_dev", None)
        if staged is not None:
            # Staged by the engine core, which owns the table rows; its
            # writes are applied already.
            tables.flush()
            meta_dev = staged.meta
        else:
            table_rows = self.row_table_cpu
            if table_rows is None or self.row_table_epoch != tables.epoch:
                # No rows yet, or a row was recycled since ``cal_input``.
                table_rows, _ = tables.sync(self.seqs)
            else:
                tables.flush()
            meta = torch.zeros((num_rows, ROW_W), dtype=torch.int64, device="cpu", pin_memory=True)
            meta_np = meta.numpy()
            meta_np[:, RowField.CTX] = self.row_ctx_cpu
            meta_np[:, RowField.QLEN] = self.row_qlen_cpu
            meta_np[:, RowField.START] = self.query_start_loc_cpu.numpy()[:-1]
            meta_np[:, RowField.TABLE] = table_rows
            meta_np[:, RowField.PAGES] = self.row_pages_cpu
            meta_dev = self._row_meta_dev[:num_rows]
            meta_dev.copy_(meta, non_blocking=True)
        derive_token_metadata(
            meta_dev,
            self.page_tables.table,
            self.positions,
            self.slot_mapping,
            self.seq_lens,
            self.block_table,
            num_rows=num_rows,
            max_query_len=int(self.max_query_len),
            cols=self.block_table_cols,
            page_size=self.page_size,
        )

    def _materialize_ssm_snapshot_targets(self) -> None:
        """Reserve snapshot slots only for a batch that will really launch.

        CPU metadata may live speculatively in the overlap worker. Allocation
        and cache-validity are stateful, so they cannot happen during that
        speculative phase. This method runs at the H2D boundary: no scheduler
        allocation can interleave before the model forward is enqueued.
        """
        candidates = getattr(self, "_ssm_snapshot_candidates", ())
        self.ssm_chunk_checkpoints = None
        if not self.use_ssm_cache:
            return
        inside = list(getattr(self, "_ssm_checkpoint_rows", ()))
        targets = self.ssm_snapshot_write_slot_per_seq_cpu
        if candidates:
            segment = getattr(self.memory_manager, "segment", None)
            reserve = getattr(segment, "reserve_ssm_snapshot", None)
            if reserve is not None:
                pending = []
                for row, page_num, end_tokens, offset in candidates:
                    slot = reserve(page_num, end_tokens)
                    if slot is None:
                        continue
                    if offset:
                        inside.append((row, offset, slot))
                    else:
                        targets[row] = slot
                    pending.append((page_num, slot))
                self._ssm_snapshot_writes_pending = tuple(pending)
            self._ssm_snapshot_candidates = ()

        if inside:
            metadata = torch.full(
                (targets.numel(), 2), -1, dtype=torch.int32,
                device="cpu", pin_memory=True,
            )
            for row, offset, slot in inside:
                metadata[row, 0] = offset
                metadata[row, 1] = slot
            view = self._ssm_checkpoint_buffer[:targets.numel()]
            view.copy_(metadata, non_blocking=True)
            view._cpu_view = metadata
            self.ssm_chunk_checkpoints = view

        self._materialize_ssm_snapshot_copy_indices()

    def _materialize_ssm_snapshot_copy_indices(self) -> None:
        """Build layer-independent snapshot source/destination slot lists."""
        targets = self.ssm_snapshot_write_slot_per_seq_cpu
        valid_rows = torch.nonzero(targets >= 0, as_tuple=False).flatten()
        self._ssm_snapshot_valid_rows = tuple(valid_rows.tolist())
        count = valid_rows.numel()
        src_idx = torch.empty(
            count, dtype=torch.long, device="cpu", pin_memory=True
        )
        dst_idx = torch.empty_like(src_idx, pin_memory=True)
        if count:
            src_idx.copy_(
                self.recurrent_state_slot_per_seq_cpu.index_select(0, valid_rows)
            )
            dst_idx.copy_(targets.index_select(0, valid_rows))
        self.ssm_snapshot_src_idx_cpu = src_idx
        self.ssm_snapshot_dst_idx_cpu = dst_idx

    def mark_ssm_snapshot_writes_enqueued(self) -> None:
        """Publish snapshot validity after the GDN copy has been enqueued."""
        pending = getattr(self, "_ssm_snapshot_writes_pending", ())
        if not pending:
            return
        segment = getattr(self.memory_manager, "segment", None)
        if segment is None:
            self._ssm_snapshot_writes_pending = ()
            return
        for page_num, slot in pending:
            # A mapping mismatch means arena pressure reclaimed the intent
            # before launch. Never publish a different tenant as this page's
            # recurrent state.
            segment.publish_ssm_snapshot(page_num, slot)
        self._ssm_snapshot_writes_pending = ()

    def mark_gpu_buffer_shapes(
        self,
        *,
        seqs: List[GenerationSequence],
        plan: ForwardMetadataPlan,
    ):
        """Declare that the GPU buffers were filled without the CPU builders.

        ``MtpGpuPrep`` writes the device buffers directly (see
        ``python/speculative/gpu_prep.py``), so the ``*_cpu`` staging tensors this class
        normally derives its *shapes* from are never built. The ``get_*``
        accessors slice by those shapes, so point them at cached, correctly
        shaped placeholders: the values are not read by the captured graph (it
        reads the device buffers), but keeping the shapes truthful means every
        accessor still returns the right view. Cached per (num_rows, qlen); no
        per-step alloc.
        """
        self._query_start_loc_view = None
        if plan.materialization is not MetadataMaterialization.GPU_UNIFORM:
            raise ValueError("GPU shape projection requires a uniform GPU plan")
        num_rows = plan.batch_size
        qlen = plan.query_lens[0]
        if any(width != qlen for width in plan.query_lens[1:]):
            raise ValueError("GPU shape projection requires uniform query lengths")
        key = (
            num_rows,
            qlen,
            self.use_recurrent_state,
            self.use_ssm_cache,
        )
        cache = getattr(self, "_gpu_shape_cache", None)
        if cache is None:
            cache = self._gpu_shape_cache = {}
        shapes = cache.get(key)
        if shapes is None:
            ntok = num_rows * qlen

            def _e(*shape, dtype):
                return torch.empty(shape, dtype=dtype, device="cpu")

            shapes = {
                "tokens_cpu": _e(ntok, dtype=torch.long),
                "seq_lens_cpu": _e(num_rows, dtype=torch.int32),
                "query_start_loc_cpu": _e(num_rows + 1, dtype=torch.int32),
            }
            if self.use_recurrent_state:
                shapes["recurrent_state_slot_per_seq_cpu"] = _e(
                    num_rows, dtype=torch.int32
                )
            if self.use_ssm_cache:
                shapes["has_initial_state_per_seq_cpu"] = _e(num_rows, dtype=torch.bool)
                # GPU-uniform preparation never creates prefix-cache
                # snapshots: gpu_prep fills the matching device buffer with
                # -1.  This CPU tensor is normally only a shape placeholder,
                # but Qwen's snapshot fast path also uses it as an exact
                # host-side "any writes?" mirror.  Leaving it uninitialized
                # can therefore spuriously enter torch.nonzero on the device,
                # synchronizing once per GDN layer, even though every device
                # target is -1.  Keep both sides semantically identical.
                shapes["ssm_snapshot_write_slot_per_seq_cpu"] = torch.full(
                    (num_rows,), -1, dtype=torch.int32, device="cpu"
                )
                shapes["ssm_snapshot_src_idx_cpu"] = _e(
                    0, dtype=torch.long
                )
                shapes["ssm_snapshot_dst_idx_cpu"] = _e(
                    0, dtype=torch.long
                )
                if hasattr(self, "ssm_block_table_2d"):
                    shapes["ssm_block_table_2d_cpu"] = _e(
                        num_rows, self._mtp_bt_width, dtype=torch.int32
                    )
                    shapes["ssm_num_accepted_cpu"] = _e(num_rows, dtype=torch.int32)
            cache[key] = shapes
        for name, tensor in shapes.items():
            setattr(self, name, tensor)
        self.block_table_cols = self.max_num_block
        self._ssm_snapshot_candidates = ()
        self._ssm_checkpoint_rows = ()
        self._ssm_snapshot_writes_pending = ()
        self._ssm_snapshot_valid_rows = ()
        self.ssm_chunk_checkpoints = None
        self.seqs = seqs
        self.embedding_size = 0
        # mrope buffer is filled by the prep, but the captured graphs read the
        # 1-D ``positions`` buffer (``mrope_positions_cpu`` was ``None`` at
        # capture time), so keep ``get_position`` on the same branch.
        self.mrope_positions_cpu = None
        self.is_mtp_verify = (
            plan.num_mtp_verify_rows == num_rows
            and plan.num_mtp_verify_rows > 0
        )
        self.num_mtp_verify_rows = plan.num_mtp_verify_rows
        self.max_query_len = plan.max_query_len
        self.num_decodes = plan.num_decodes
        self.num_decode_tokens = self.num_decodes
        self.num_prefills = num_rows - self.num_decodes

    def install_forward_metadata_plan(self, plan: ForwardMetadataPlan) -> None:
        """Install the sole semantic description of the current buffers."""
        if plan.device_buffers_ready:
            self._validate_plan_geometry(plan)
        self.forward_metadata_plan = plan

    def _validate_plan_geometry(self, plan: ForwardMetadataPlan) -> None:
        tokens_cpu = getattr(self, "tokens_cpu", None)
        seq_lens_cpu = getattr(self, "seq_lens_cpu", None)
        if tokens_cpu is not None and tokens_cpu.shape[0] != plan.num_tokens:
            raise RuntimeError(
                "metadata plan/token shape mismatch: "
                f"plan={plan.num_tokens}, staging={tokens_cpu.shape[0]}"
            )
        if seq_lens_cpu is not None and seq_lens_cpu.shape[0] != plan.batch_size:
            raise RuntimeError(
                "metadata plan/row shape mismatch: "
                f"plan={plan.batch_size}, staging={seq_lens_cpu.shape[0]}"
            )
        if getattr(self, "num_decodes", plan.num_decodes) != plan.num_decodes:
            raise RuntimeError(
                "metadata plan/decode split mismatch: "
                f"plan={plan.num_decodes}, input={self.num_decodes}"
            )
        if (
            getattr(self, "num_mtp_verify_rows", plan.num_mtp_verify_rows)
            != plan.num_mtp_verify_rows
        ):
            raise RuntimeError(
                "metadata plan/MTP split mismatch: "
                f"plan={plan.num_mtp_verify_rows}, "
                f"input={self.num_mtp_verify_rows}"
            )

    # Attributes copied verbatim from a prebuilt InputData.
    _PREBUILT_COMMON_ATTRS = (
        "seqs",
        "row_meta_cpu",
        "staged_dev",
        "tokens_cpu",
        "mrope_positions_cpu",
        "row_ctx_cpu",
        "row_qlen_cpu",
        "row_table_cpu",
        "row_table_epoch",
        "row_pages_cpu",
        "block_table_cols",
        "max_seq_len",
        "seq_lens_cpu",
        "max_query_len",
        "query_start_loc_cpu",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "needs_repetition_penalty",
        "is_mtp_verify",
        "num_mtp_verify_rows",
        # Compatibility projection of ``ForwardMetadataPlan``; model and
        # scheduler paths still read these fields directly.
        "num_decodes",
        "num_decode_tokens",
        "num_prefills",
    )
    _PREBUILT_RECURRENT_ATTRS = ("recurrent_state_slot_per_seq_cpu",)
    _PREBUILT_SSM_ATTRS = (
        "has_initial_state_per_seq_cpu",
        "ssm_snapshot_write_slot_per_seq_cpu",
        "ssm_snapshot_src_idx_cpu",
        "ssm_snapshot_dst_idx_cpu",
        "_ssm_snapshot_valid_rows",
        "_ssm_snapshot_candidates",
        "_ssm_checkpoint_rows",
        "_ssm_snapshot_writes_pending",
        "ssm_block_table_2d_cpu",
        "ssm_num_accepted_cpu",
    )
    _PREBUILT_MLA_ATTRS = (
        "num_actual_tokens",
        "max_context_len",
        "decode_seq_lens_cpu",
        "decode_max_query_len",
        "prefill_max_query_len",
        "prefill_query_start_loc_cpu",
        "chunk_starts_cpu",
        "chunk_seq_lens_cpu",
        "cu_seq_lens_cpu",
    )

    def set_input_from_prebuilt_cpu(self, input_data):
        """CPU-only portion of ``set_input_from_prebuilt``.

        Copies the prebuilt CPU attributes onto ``self`` without touching the
        shared GPU input buffers. Callers that want to overlap CPU prep with
        an in-flight GPU forward should pair this with a later
        :meth:`copy_to_input_buffer` call once the previous forward has
        released the input buffers (see ``OverlapModelRunner``).
        """
        source_plan = input_data.forward_metadata_plan
        if source_plan is None:
            raise RuntimeError("prebuilt InputData has no ForwardMetadataPlan")
        source_plan.clone_for_runtime().materialize(
            self, PrebuiltCpuMetadataMaterializer(input_data)
        )

    def _copy_prebuilt_cpu_metadata(self, input_data):
        for attr in self._PREBUILT_COMMON_ATTRS:
            setattr(self, attr, getattr(input_data, attr, None))

        if self.use_recurrent_state:
            for attr in self._PREBUILT_RECURRENT_ATTRS:
                setattr(self, attr, getattr(input_data, attr, None))

        if self.use_ssm_cache:
            for attr in self._PREBUILT_SSM_ATTRS:
                setattr(self, attr, getattr(input_data, attr, None))

        if self.use_mla:
            for attr in self._PREBUILT_MLA_ATTRS:
                setattr(self, attr, getattr(input_data, attr, None))

    def set_input_from_prebuilt(self, input_data):
        self.set_input_from_prebuilt_cpu(input_data)
        self.copy_to_input_buffer()

    def get_tokens(self):
        return self.tokens[: self.tokens_cpu.shape[0]]

    def get_position(self):
        if self.mrope_positions_cpu is not None:
            return self.mrope_positions[:, : self.mrope_positions_cpu.shape[1]]
        else:
            return self.positions[: self.tokens_cpu.shape[0]]

    def set_mrope_position(self, mrope_positions: torch.Tensor):
        self.mrope_positions_cpu = mrope_positions
        if self.use_buffer:
            self.mrope_positions[:, : self.mrope_positions_cpu.shape[1]].copy_(
                self.mrope_positions_cpu, non_blocking=True
            )

    def _cal_seq_lens(self, seqs: List[GenerationSequence]):
        seq_lens = [seq.seq_len for seq in seqs]
        return max(seq_lens), torch.tensor(
            seq_lens, dtype=torch.int32, device="cpu", pin_memory=True
        )

    def get_seq_lens(self):
        return self.seq_lens[: self.seq_lens_cpu.shape[0]]

    def _cal_query_start_loc(self, seqs: List[GenerationSequence]):
        query_lens = [0] + [seq.to_compute_token_num for seq in seqs]
        # Materialize directly into a pinned tensor so downstream non_blocking
        # H2D doesn't have to fall back to a synchronous staging copy. We
        # write the cumulative sum straight into the pinned buffer's numpy
        # view to avoid the prior intermediate ``np.cumsum`` allocation +
        # ``torch.from_numpy`` + ``copy_`` round-trip. ``device="cpu"`` is
        # required because ``ModelLoader`` sets the default torch device to
        # CUDA, and ``pin_memory=True`` is only legal on dense CPU tensors.
        out = torch.empty(
            len(query_lens), dtype=torch.int32, device="cpu", pin_memory=True
        )
        np.cumsum(query_lens, dtype=np.int32, out=out.numpy())
        return max(query_lens), out

    def get_query_start_loc(self):
        cached = getattr(self, "_query_start_loc_view", None)
        if cached is not None and cached._cpu_view is self.query_start_loc_cpu:
            return cached
        view = self.query_start_loc[: self.query_start_loc_cpu.shape[0]]
        # Attach a pinned-CPU mirror so downstream kernels (e.g. fla's
        # ``prepare_chunk_indices``) can do the integer index math on the host
        # without a ``cudaStreamSynchronize``. The mirror always lags the GPU
        # tensor by 0 steps because they were filled in the same prepare-input
        # phase from the same source values.
        view._cpu_view = self.query_start_loc_cpu
        # Immutable for this forward only; copy_to_input_buffer invalidates it.
        view._fla_metadata = {}
        view._partitions = {}
        self._query_start_loc_view = view
        return view

    def get_recurrent_state_slot_per_seq(self):
        """Per-seq recurrent working-slot ids (int32).

        The conv1d/GDN kernels take this as ``cache_indices``; DeepSeek-V4
        gathers and stores its compressor windows with it. Raises
        ``AttributeError`` if the model has no per-request recurrent state
        (programmer error: a layer should not call this on such a model).
        """
        return self.recurrent_state_slot_per_seq[
            : self.recurrent_state_slot_per_seq_cpu.shape[0]
        ]

    def get_has_initial_state_per_seq(self):
        return self.has_initial_state_per_seq[: self.has_initial_state_per_seq_cpu.shape[0]]

    def get_ssm_block_table_2d(self):
        """Per-seq ``[nseq, 1+k]`` SSM state block table (int32 GPU), or None
        when the batch has no MTP block-table seqs. Returns a slice of the
        STATIC GPU buffer (filled by ``copy_to_input_buffer``) so the verify
        forward is CUDA-graph-capturable -- the address is fixed across replays.
        """
        cpu = getattr(self, "ssm_block_table_2d_cpu", None)
        if cpu is None or not hasattr(self, "ssm_block_table_2d"):
            return None
        r, w = cpu.shape
        return self.ssm_block_table_2d[:r, :w]

    def get_ssm_num_accepted(self):
        """Per-seq accepted-token count (int32 GPU) selecting the resume column
        (``num_accepted-1``), or None when no MTP block-table seqs. Slice of the
        static GPU buffer (graph-capturable)."""
        cpu = getattr(self, "ssm_num_accepted_cpu", None)
        if cpu is None or not hasattr(self, "ssm_num_accepted"):
            return None
        return self.ssm_num_accepted[: cpu.shape[0]]

    def get_ssm_snapshot_write_slot_per_seq(self):
        """Per-seq snapshot arena slot to write at end of forward (-1=skip).

        Returns ``None`` when SSM cache is disabled or when there are no
        rows to write (no enable_prefix_caching, no hybrid model). Layers
        treat ``None`` as "no snapshotting to do".
        """
        if not self.use_ssm_cache:
            return None
        if not hasattr(self, "ssm_snapshot_write_slot_per_seq_cpu"):
            return None
        n = self.ssm_snapshot_write_slot_per_seq_cpu.shape[0]
        return self.ssm_snapshot_write_slot_per_seq[:n]

    def get_ssm_snapshot_copy_indices(self, row_start: int = 0):
        """Return reusable GPU source/destination slot ids for snapshots."""
        valid_rows = getattr(self, "_ssm_snapshot_valid_rows", ())
        if not valid_rows:
            return None
        first = bisect_left(valid_rows, row_start)
        count = len(valid_rows) - first
        if count <= 0:
            return None
        return (
            self.ssm_snapshot_src_idx[first : first + count],
            self.ssm_snapshot_dst_idx[first : first + count],
        )

    def get_block_table(self):
        return self.block_table[: self.seq_lens_cpu.shape[0]]

    def get_slot_mapping(self):
        return self.slot_mapping[: self.tokens_cpu.shape[0]]

    def _cal_mla_metadata(self, seqs: List[GenerationSequence]):
        self.num_actual_tokens = self.tokens_cpu.shape[0]

        query_seq_lens = self.query_start_loc_cpu[1:] - self.query_start_loc_cpu[:-1]
        num_computed_tokens = self.seq_lens_cpu - query_seq_lens

        if self.num_decodes > 0:
            decode_seqs = seqs[: self.num_decode_tokens]
            _, self.decode_seq_lens_cpu = self._cal_seq_lens(decode_seqs)
            decode_query_lens = (
                self.query_start_loc_cpu[1 : self.num_decodes + 1]
                - self.query_start_loc_cpu[: self.num_decodes]
            )
            self.decode_max_query_len = int(decode_query_lens.max().item())

        if self.num_prefills > 0:
            prefill_seqs = seqs[self.num_decode_tokens :]
            self.prefill_max_query_len, self.prefill_query_start_loc_cpu = (
                self._cal_query_start_loc(prefill_seqs)
            )

            context_lens = num_computed_tokens[self.num_decode_tokens :]
            self.max_context_len = max(context_lens)
            if self.max_context_len > 0:
                num_prefills_with_context = (context_lens > 0).sum().item()

                max_context_chunk = (
                    self.chunked_prefill_workspace_size // num_prefills_with_context
                )
                max_context_chunk = round_down(max_context_chunk, self.page_size)

                num_chunks = cdiv(self.max_context_len, max_context_chunk)

                self.chunk_starts_cpu = (
                    torch.arange(
                        num_chunks, dtype=torch.int32, device="cpu", pin_memory=True
                    )
                    .unsqueeze(1)
                    .expand(-1, self.num_prefills)
                    * max_context_chunk
                )
                chunk_ends = torch.min(
                    context_lens.unsqueeze(0), self.chunk_starts_cpu + max_context_chunk
                )
                self.chunk_seq_lens_cpu = (chunk_ends - self.chunk_starts_cpu).clamp(
                    min=0
                )

                self.cu_seq_lens_cpu = torch.zeros(
                    num_chunks,
                    self.num_prefills + 1,
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                )
                torch.cumsum(
                    self.chunk_seq_lens_cpu,
                    dim=1,
                    out=self.cu_seq_lens_cpu[:, 1:],
                    dtype=torch.int32,
                )

    def pad_for_cuda_graph(self, padded_size: int):
        """Pad input buffers to padded_size using dummy values.

        This enables CUDA graph replay for a fixed batch size (a power-of-two
        bucket) even when the actual number of decode tokens is smaller.

        The dummy tokens write their KV entries to memory_manager.dummy_page,
        which is permanently reserved and never used by real sequences.

        Returns:
            num_real_tokens (int): the actual (unpadded) token count, so that
            the caller can slice output_hidden_states[:num_real_tokens] when
            computing logits after graph replay.
        """
        assert self.use_buffer, "pad_for_cuda_graph requires use_buffer=True"
        num_real_tokens = self.tokens_cpu.shape[0]
        if num_real_tokens >= padded_size:
            return num_real_tokens

        dummy_page = self.memory_manager.dummy_page
        dummy_slot = dummy_page * self.page_size  # slot index within dummy page

        num_pad = padded_size - num_real_tokens

        # tokens / positions / mrope_positions: pad with 0
        self.tokens[num_real_tokens:padded_size].zero_()
        self.positions[num_real_tokens:padded_size].zero_()
        self.mrope_positions[:, num_real_tokens:padded_size].zero_()
        # slot_mapping: pad with dummy slot so writes go to the reserved page
        self.slot_mapping[num_real_tokens:padded_size].fill_(dummy_slot)
        # seq_lens: pad with 1 (avoid division-by-zero in attention kernels)
        self.seq_lens[len(self.seqs):len(self.seqs) + num_pad].fill_(1)
        # block_table: pad rows with dummy_page
        self.block_table[len(self.seqs):len(self.seqs) + num_pad].fill_(dummy_page)
        # query_start_loc: continue the cumulative sum — each dummy token counts
        # as 1 query token, so the padded entries are last_loc+1, last_loc+2, ...
        last_loc = self.query_start_loc[len(self.seqs)]
        self.query_start_loc[len(self.seqs) + 1:len(self.seqs) + num_pad + 1].copy_(
            last_loc
            + torch.arange(
                1,
                num_pad + 1,
                dtype=torch.int32,
                device=self.query_start_loc.device,
            )
        )

        if self.use_mla:
            # Pad decode_seq_lens for the dummy sequences so that MLA decode
            # kernels see a valid (non-zero) sequence length for every row.
            self.decode_seq_lens[len(self.seqs):len(self.seqs) + num_pad].fill_(1)

        if self.use_recurrent_state:
            # Padded rows point at the dummy slot (slot 0), which no live
            # request owns, so whatever scratch they write is never read.
            self.recurrent_state_slot_per_seq[
                len(self.seqs) : len(self.seqs) + num_pad
            ].fill_(0)

        if self.use_ssm_cache:
            # Padded rows also report ``has_initial_state=False`` so the GDN
            # kernels treat them as a fresh prefill.
            self.has_initial_state_per_seq[len(self.seqs):len(self.seqs) + num_pad].fill_(False)
            # Padded rows must never trigger a snapshot copy: -1 = skip.
            self.ssm_snapshot_write_slot_per_seq[
                len(self.seqs) : len(self.seqs) + num_pad
            ].fill_(-1)

        return num_real_tokens

    def _set_mla_metadata(self):
        if self.num_prefills > 0:
            self.prefill_query_start_loc[
                : self.prefill_query_start_loc_cpu.shape[0]
            ].copy_(self.prefill_query_start_loc_cpu, non_blocking=True)
        if self.num_decodes > 0:
            self.decode_seq_lens[: self.decode_seq_lens_cpu.shape[0]].copy_(
                self.decode_seq_lens_cpu, non_blocking=True
            )

        decode_metadata = (
            MLACommonDecodeMetadata(
                block_table=self.get_block_table()[: self.num_decode_tokens],
                seq_lens=self.decode_seq_lens[: self.decode_seq_lens_cpu.shape[0]],
                query_start_loc=self.query_start_loc[: self.num_decodes + 1],
                max_query_len=self.decode_max_query_len,
            )
            if self.num_decodes > 0
            else None
        )

        chunked_context_metadata = (
            MLACommonPrefillMetadata.ChunkedContextMetadata(
                cu_seq_lens=self.cu_seq_lens_cpu.to("cuda", non_blocking=True),
                starts=self.chunk_starts_cpu.to("cuda", non_blocking=True),
                seq_tot=self.chunk_seq_lens_cpu.sum(dim=1).tolist(),
                max_seq_lens=self.chunk_seq_lens_cpu.max(dim=1).values.tolist(),
                workspace=self.workspace,
            )
            if self.num_prefills > 0 and self.max_context_len > 0
            else None
        )

        prefill_metadata = None
        if self.num_prefills > 0:
            prefill_qsl = self.prefill_query_start_loc[
                : self.prefill_query_start_loc_cpu.shape[0]
            ]
            prefill_seq_lens = self.get_seq_lens()[self.num_decode_tokens :]
            # query_lens[i] = qsl[i+1] - qsl[i]; context = seq_len - query_len.
            prefill_query_lens = prefill_qsl[1:] - prefill_qsl[:-1]
            prefill_metadata = MLACommonPrefillMetadata(
                block_table=self.get_block_table()[self.num_decode_tokens :],
                query_start_loc=prefill_qsl,
                max_query_len=self.prefill_max_query_len,
                chunked_context=chunked_context_metadata,
                seq_lens=prefill_seq_lens,
                context_lens=prefill_seq_lens - prefill_query_lens,
            )
        self.metadata = MLACommonMetadata(
            self.num_actual_tokens,
            self.get_slot_mapping(),
            self.num_decodes,
            self.num_decode_tokens,
            self.num_prefills,
            decode_metadata,
            prefill_metadata,
            is_mtp_verify=self.is_mtp_verify,
        )


@dataclass
class MLACommonDecodeMetadata:
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    # Cumulative query lengths for decode tokens (length num_decodes + 1).
    query_start_loc: torch.Tensor
    # Max decode query length (computed on CPU; safe for CUDA graph capture).
    max_query_len: int
    # Lazily populated by the FlashMLA decode backend with the tuple
    # (tile_scheduler_metadata, num_splits) returned by ``get_mla_metadata``.
    # It only depends on ``seq_lens`` + head count, so it is computed once per
    # step and shared across all MLA layers. ``None`` for the Triton backend.
    flashmla_meta: Optional[tuple] = None


@dataclass
class MLACommonPrefillMetadata:
    """Prefill Specific Metadata"""

    @dataclass
    class ChunkedContextMetadata:
        cu_seq_lens: torch.Tensor
        starts: torch.Tensor
        seq_tot: list[int]
        max_seq_lens: list[int]
        workspace: torch.Tensor

    block_table: torch.Tensor
    query_start_loc: torch.Tensor
    max_query_len: int
    chunked_context: Optional[ChunkedContextMetadata] = None
    # Per-prefill-seq total sequence length (context + this step's new tokens) and
    # cached-context length, both on GPU, int32, length ``num_prefills``. Used by
    # DeepSeek-V3.2 DSA to build each prefill query's causal horizon
    # (abs_pos(q) = context_len + intra-seq query offset). ``None`` for models
    # that don't need them.
    seq_lens: Optional[torch.Tensor] = None
    context_lens: Optional[torch.Tensor] = None


@dataclass
class MLACommonMetadata:
    """Metadata for MLACommon."""

    # Definition of context_len, query_len, and seq_len:
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    slot_mapping: torch.Tensor

    num_decodes: int
    num_decode_tokens: int
    num_prefills: int

    decode: Optional[MLACommonDecodeMetadata] = None
    prefill: Optional[MLACommonPrefillMetadata] = None
    # True when this batch is an MTP-verify batch (every prefill seq is a
    # re-expanded decode seq with a uniform 1+k query over its cached context).
    # Routes the DSA attention to the fp8 decode-sparse kernel (graph-safe,
    # q_len=1+k) instead of the bf16 prefill-sparse kernel.
    is_mtp_verify: bool = False
