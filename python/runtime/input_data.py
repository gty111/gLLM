from bisect import bisect_left
from dataclasses import dataclass
from typing import List, NamedTuple, Optional

import numpy as np
import torch

from gllm.runtime.forward_metadata import ForwardMetadataPlan, MetadataMaterialization
from gllm.runtime.input_kernels import ROW_W, RowField, derive_token_metadata
from gllm.runtime.core_plan import DeviceStep, encode_rows, shared_host_plan_staging
from gllm.runtime.device_page_table import shared_device_page_tables
from gllm.runtime.memory_manager import MemoryManager
from gllm.runtime.sequence import GenerationSequence
from gllm.utils import cdiv, round_down


def sampling_params(seq, vocab_size: int):
    """``(temperature, top_p, top_k)`` of ``seq`` as ordinary sampling reads
    them: temperature 1 when at most 1e-5, top-k 1 for temperature 0 and
    the vocabulary size for -1."""
    temperature = seq.temperature
    return (
        float(temperature) if temperature > 1e-5 else 1.0,
        float(seq.top_p),
        1 if temperature == 0 else (seq.top_k if seq.top_k != -1 else vocab_size),
    )


def pack_sampling(seqs, vocab_size: int) -> np.ndarray:
    """``int32 [5, n]`` as a staged step packs it: temperature and top-p
    (``f32`` bits), top-k, the repetition penalty (``f32`` bits) and its
    penalty-pool row (0: rows built on the host hold none)."""
    n = len(seqs)
    sampling = np.zeros((5, n), dtype=np.int32)
    values = [sampling_params(seq, vocab_size) for seq in seqs]
    sampling[0].view(np.float32)[:] = [v[0] for v in values]
    sampling[1].view(np.float32)[:] = [v[1] for v in values]
    sampling[2] = [v[2] for v in values]
    sampling[3].view(np.float32)[:] = [getattr(seq, "repetition_penalty", 1.0) for seq in seqs]
    return sampling


class SampleFlags(NamedTuple):
    """What a step's sampling rows need, read off their packed settings."""

    all_greedy: bool
    has_greedy: bool
    temperature: bool


def sample_flags(sampling: np.ndarray, lo: int, hi: int) -> SampleFlags:
    """The flags of rows ``lo..hi`` of a packed ``int32 [5 * rows]``
    sampling section (see :func:`pack_sampling`): a row is greedy when its
    resolved top-k is 1 (temperature 0 resolves to it), and scales its
    logits when its resolved temperature is not 1."""
    rows = sampling.shape[0] // 5
    greedy = sampling[2 * rows + lo:2 * rows + hi] == 1
    temperature = sampling[lo:hi].view(np.float32)
    return SampleFlags(bool(greedy.all()), bool(greedy.any()),
                       bool((np.abs(temperature - 1.0) > 1e-5).any()))


class RowLayout(NamedTuple):
    """Where a host-built step's rows live: each row's device page-table
    row and page count, and its recurrent-state blocks (``[n, w]``, or
    ``None`` without recurrent state)."""

    table: np.ndarray
    pages: np.ndarray
    state: Optional[np.ndarray] = None

    @classmethod
    def of_plan(cls, plan, n: Optional[int] = None) -> "RowLayout":
        """The first ``n`` rows (all by default) of an engine-core plan."""
        meta = plan.meta[:n]
        state = plan.state
        return cls(meta[:, RowField.TABLE], meta[:, RowField.PAGES],
                   None if state is None else state[:n])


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


class StagedRows(NamedTuple):
    """Per row of a staged step: cached context, query length, input ids
    (``ids[qsl[i]:qsl[i + 1]]``), whether it samples, the token after a
    prefill chunk that stops short of its prompt end (else -1), and the
    request's multimodal rotary offset; for a multimodal step whose
    prefill rows the engine core described, what they embed
    (:class:`~gllm.runtime.core_plan.MmRows`) and, with mrope, every row's
    ``[3, tokens]`` positions; for a staged step, the input ids on the
    device."""

    ctx: np.ndarray
    qlen: np.ndarray
    ids: torch.Tensor
    qsl: torch.Tensor
    samples: np.ndarray
    next: np.ndarray
    delta: np.ndarray
    mm: Optional[object] = None
    positions: Optional[torch.Tensor] = None
    dev_ids: Optional[torch.Tensor] = None

    def span(self, i: int):
        """Row ``i``'s ``(start, end, ids)``."""
        start = int(self.ctx[i])
        return start, start + int(self.qlen[i]), self.ids[int(self.qsl[i]):int(self.qsl[i + 1])]

    def finishes_prompt(self, i: int) -> bool:
        """Whether prefill row ``i`` reaches its prompt end: it samples, or
        no next prompt token follows it (a step built on the host covers
        whole prompts and carries neither flag)."""
        return bool(self.samples[i]) or self.next[i] < 0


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
        self.qsa_verify_direct_prefix = False
        # Set by the startup profile: sparse selection scores the whole
        # context window, as a step with the longest history does.
        self.full_width_selection = False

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

    def prepare_sample(self, first_row: int = 0):
        """Sampling inputs of ``seqs``, the staged rows from ``first_row``
        on (a mixed speculative step samples only its prefill rows): the
        step packed temperature and top-p (f32 bits), top-k (i32), the
        repetition penalty (f32 bits) and its pool row, each a run of its
        rows."""
        lo, hi = self.prepare_sample_flags(first_row)
        sampling = self.staged_dev.sampling
        rows = sampling.shape[0] // 5
        dtype = self.memory_manager.dtype
        self.temperature = sampling[lo:hi].view(torch.float32).to(dtype)
        self.top_p = sampling[rows + lo:rows + hi].view(torch.float32).to(dtype)
        self.top_k = sampling[2 * rows + lo:2 * rows + hi]
        # The per-seq ``[batch, vocab]`` repetition-penalty mask, gathered
        # from the memory manager's pool rows, which the engine core hands
        # out per request.
        self.rep_rows = self.row_penalty_row_cpu[lo:hi]
        self.rep_penalties = self.row_penalty_cpu[lo:hi]
        self.repetition_penalty = self.memory_manager.build_repetition_penalty_mask(
            self.seqs, self.row_seq_cpu[lo:hi], self.rep_rows, self.rep_penalties)
        self.needs_repetition_penalty = self.repetition_penalty is not None

    def prepare_sample_flags(self, first_row: int = 0):
        """The host half of :meth:`prepare_sample`: the sampling rows' span
        ``(lo, hi)`` and their :class:`SampleFlags`, from the plan's packed
        settings."""
        sampling = self.row_sampling_cpu
        rows = sampling.shape[0] // 5
        lo, hi = first_row, first_row + len(self.seqs)
        if hi > rows:
            raise RuntimeError(f"sampling rows {lo}..{hi} of a {rows}-row step")
        self.sample_first_row = first_row
        self.sample_flags = sample_flags(sampling, lo, hi)
        return lo, hi

    def stage_sequences(
        self, seqs: List[GenerationSequence], rows, *, num_decodes: int = 0,
        num_mtp_verify_rows: int = 0, layout: Optional[RowLayout] = None,
        stream: Optional[torch.cuda.Stream] = None,
    ):
        """Materialize a staged step built on the host, for the forwards the
        engine core does not plan: warmup and graph capture, eager
        speculative forwards and DP fillers.

        ``rows = (ctx, ids)`` gives each row's cached context and the token
        ids it computes; ``seqs`` give only the rows' sampling settings. The
        leading ``num_decodes`` rows are decode rows, or the leading
        ``num_mtp_verify_rows`` rows verify rows. The step's input and
        page-table growth are uploaded on ``stream`` (the current stream by
        default), which must order them before the forward."""
        n = len(seqs)
        if num_mtp_verify_rows and (num_decodes or not 0 < num_mtp_verify_rows <= n):
            raise ValueError("verify rows lead a batch without decode rows")
        if not 0 <= num_decodes <= n:
            raise ValueError("decode rows outside the batch")
        row_ctx, row_ids = rows
        if len(row_ctx) != n or len(row_ids) != n:
            raise ValueError(f"{len(row_ctx)} staged rows for a batch of {n}")
        mm = self.memory_manager
        meta = np.zeros((n, ROW_W), dtype=np.int64)
        meta[:, RowField.CTX] = row_ctx
        meta[:, RowField.QLEN] = [len(row) for row in row_ids]
        ids = [token for row in row_ids for token in row]
        stream = torch.cuda.current_stream() if stream is None else stream
        tables = mm._device_page_tables
        if layout is None:
            layout = self._dummy_layout(meta)
        if len(layout.table) != n:
            raise ValueError(f"row layout of {len(layout.table)} rows, batch of {n}")
        meta[:, RowField.TABLE] = layout.table
        meta[:, RowField.PAGES] = layout.pages
        staging = shared_host_plan_staging(mm, tables.table.device)
        plan = staging.load(encode_rows(
            meta, np.asarray(ids, dtype=np.int64), pack_sampling(seqs, mm.vocab_size),
            state=layout.state))
        step = staging.upload(plan, stream)
        self.cal_input_staged(
            seqs, plan, step, num_decodes=num_decodes,
            num_mtp_verify_rows=num_mtp_verify_rows,
        )

    def _dummy_layout(self, meta) -> RowLayout:
        """Rows of a step no request owns (warmup, graph capture, padding):
        every row reads and writes KV through the page table's dummy row,
        which maps the reserved dummy page, and keeps its state on the
        padding block 0."""
        tables = self.memory_manager._device_page_tables
        dummy_page = self.memory_manager.dummy_page
        if dummy_page is not None:
            tables.set_dummy_page(dummy_page)
        n = meta.shape[0]
        end = meta[:, RowField.CTX] + meta[:, RowField.QLEN]
        page_size = self.memory_manager.page_size
        pages = np.minimum(np.maximum(-(-end // page_size), 1), tables.table.shape[1])
        return RowLayout(np.full(n, tables.dummy_row, dtype=np.int64), pages,
                         self._host_state(n))

    def state_width(self) -> int:
        """Recurrent-state blocks per row: the committed block, plus one per
        draft token with speculative decoding; 0 without recurrent state."""
        if self.use_ssm_cache:
            return 1 + (getattr(self.memory_manager, "speculative_num_draft_tokens", 0) or 0)
        return 1 if self.use_recurrent_state else 0

    def _host_state(self, n: int) -> Optional[np.ndarray]:
        """State blocks of a step built on the host (warmup, graph capture,
        padding): every row on the padding block 0, which no request owns.
        ``None`` without recurrent state."""
        width = self.state_width()
        return np.zeros((n, width), dtype=np.int64) if width else None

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

    def staged_rows(self) -> "StagedRows":
        """The staged rows, which describe a step without its records."""
        return StagedRows(self.row_ctx_cpu, self.row_qlen_cpu, self.tokens_cpu,
                          self.query_start_loc_cpu, self.row_samples_cpu, self.row_next_cpu,
                          self.row_meta_cpu[:, RowField.DELTA], self.row_mm,
                          getattr(self.staged_dev, "mrope", None),
                          getattr(self.staged_dev, "ids", None))

    def num_decode_rows(self) -> int:
        """Leading rows whose prompt is computed (decode or verify rows)."""
        return max(self.num_decodes, self.num_mtp_verify_rows)

    def row_span(self, i: int):
        """Row ``i``'s ``(start, end)`` token positions."""
        start = int(self.row_ctx_cpu[i])
        return start, start + int(self.row_qlen_cpu[i])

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
        self.sample_first_row = 0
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
        # Each row's request slot and whether it samples (a host-built step
        # names no requests and samples no row).
        self.row_req_cpu = step.view("req")
        self.row_seq_cpu = step.view("seq")
        # What a multimodal step's prefill rows embed (``None``: every
        # token from its id).
        # Rows whose request's prompt shows media, decode rows included.
        self.media_rows = step.media_rows
        self.row_mm = step.mm_rows(device if isinstance(device, DeviceStep) else None)
        # Each row's packed sampling settings (see ``pack_sampling``).
        self.row_sampling_cpu = step.sampling
        # Each row's repetition penalty and penalty-pool row.
        self.row_penalty_cpu = step.penalty
        self.row_penalty_row_cpu = step.penalty_row
        self.row_samples_cpu = step.view("samples")
        # Top tokens each row reports with its sampled token's logprob, and
        # with its prompt tokens' logprobs while the core still expects
        # them (-1: none).
        self.row_logprobs_cpu = step.view("logprobs")
        self.row_prompt_logprobs_cpu = step.view("prompt_logprobs")
        # The token after a row that runs short of its prompt end, else -1.
        self.row_next_cpu = step.view("next")
        pages = meta[:, RowField.PAGES].astype(np.int32)
        self.row_pages_cpu = pages
        self.block_table_cols = max(1, int(pages.max()))
        state = step.state
        if self.use_recurrent_state:
            if state is None:
                raise RuntimeError("a staged step of a recurrent model carries no state blocks")
            # Each row's committed state block, which the engine core names.
            self.recurrent_state_slot_per_seq_cpu = torch.from_numpy(
                state[:, 0].astype(np.int32))
        if self.use_ssm_cache:
            self._cal_ssm_metadata(
                ctx, qlen, step.ssm, state, step.view("snapshot"),
                step.view("snapshot_end"))
        if self.use_mla:
            self._cal_mla_metadata()

    def _cal_ssm_metadata(self, ctx, qlen, ssm, state=None, snapshots=None, snapshot_ends=None):
        """The GDN-only rows of a staged step, which the engine core packs in
        ``ssm`` (``[2, rows]``, also on the device), and with speculative
        decoding the rows' ``state`` blocks as the verify block table.

        * ``has_initial_state_per_seq[i]``: the row has cached context. This
          covers both chunked-prefill continuation and prefix-cache hits
          whose snapshot the plan's state ops already copied into the
          working slot.
        * ``ssm_snapshot_write_slot_per_seq[i]``: the snapshot block that
          receives the row's working state at the end of this forward, or
          -1.
        * A snapshot inside a row (a chunk checkpoint, from ``snapshots``
          and ``snapshot_ends``) is staged separately.
        """
        if ssm is None:
            raise RuntimeError("a staged step of a recurrent model carries no SSM rows")
        has_init, snap_targets = ssm[0], ssm[1]
        checkpoint_rows = []
        self.ssm_chunk_checkpoints = None
        if snapshots is not None and len(snapshots):
            for i in np.flatnonzero(np.asarray(snapshots) >= 0).tolist():
                end = int(ctx[i] + qlen[i])
                point = int(snapshot_ends[i])
                if not ctx[i] < point <= end:
                    raise RuntimeError(
                        f"row {i} snapshots at {point}, outside ({ctx[i]}, {end}]")
                if point < end:
                    checkpoint_rows.append((i, point - int(ctx[i]), int(snapshots[i])))

        self.has_initial_state_per_seq_cpu = torch.from_numpy(has_init > 0)
        self.ssm_snapshot_write_slot_per_seq_cpu = torch.from_numpy(snap_targets.astype(np.int32))
        self.ssm_snapshot_src_idx_cpu = torch.empty(
            0, dtype=torch.long, device="cpu", pin_memory=True
        )
        self.ssm_snapshot_dst_idx_cpu = torch.empty(
            0, dtype=torch.long, device="cpu", pin_memory=True
        )
        self._ssm_snapshot_valid_rows = ()
        self._ssm_checkpoint_rows = tuple(checkpoint_rows)

        # Spec-decode 2D block table for hybrid MTP: each row's ``1+k`` state
        # blocks, which the engine core keeps with the committed state first.
        # The GDN verify kernel writes each verify token's post-state to its
        # column and reads the resume state from column ``num_accepted-1``
        # (1 for a staged row). Without speculation the scalar
        # ``recurrent_state_slot_per_seq`` is all there is.
        if state is not None and state.shape[1] > 1:
            self.ssm_block_table_2d_cpu = torch.from_numpy(state.astype(np.int32))
            self.ssm_num_accepted_cpu = torch.ones(len(ctx), dtype=torch.int32)
        else:
            self.ssm_block_table_2d_cpu = None
            self.ssm_num_accepted_cpu = None

    def copy_to_input_buffer(self):
        self._query_start_loc_view = None
        assert self.use_buffer
        self._materialize_ssm_snapshot_targets()
        staged = self.staged_dev
        self.tokens[: staged.ids.shape[0]].copy_(staged.ids)
        self._derive_device_metadata()
        num_tokens = self.tokens_cpu.shape[0]
        if (
            getattr(self, "mrope_positions_cpu", None) is not None
            and not self.mrope_positions_cpu.is_meta
        ):
            self.mrope_positions[:, : self.mrope_positions_cpu.shape[1]].copy_(
                self.mrope_positions_cpu, non_blocking=True
            )
        elif getattr(self, "requires_mrope_buffer", False):
            self.mrope_positions[:, :num_tokens].copy_(
                self.positions[:num_tokens].expand(3, -1)
            )
        self.query_start_loc[: staged.query_start.shape[0]].copy_(staged.query_start)

        if self.use_recurrent_state:
            n_seqs = staged.state.shape[0]
            self.recurrent_state_slot_per_seq[:n_seqs].copy_(staged.state[:, 0])

        if self.use_ssm_cache:
            # The core's rows, already on the device.
            n_seqs = staged.ssm.shape[1]
            self.has_initial_state_per_seq[:n_seqs].copy_(staged.ssm[0])
            self.ssm_snapshot_write_slot_per_seq[:n_seqs].copy_(staged.ssm[1])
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
                self.ssm_block_table_2d[:r, :w].copy_(staged.state)
                self.ssm_num_accepted[:r].fill_(1)

        if self.use_mla:
            self._set_mla_metadata()

    def stage_and_set_input(
        self, seqs: List[GenerationSequence], rows, *, num_decodes: int = 0,
        num_mtp_verify_rows: int = 0, layout: Optional[RowLayout] = None,
    ):
        """:meth:`stage_sequences` into this input's buffers."""
        self.stage_sequences(
            seqs, rows, num_decodes=num_decodes,
            num_mtp_verify_rows=num_mtp_verify_rows, layout=layout,
        )
        self.copy_to_input_buffer()

    def _derive_device_metadata(self) -> None:
        """Positions, KV slots, seq lens and block table from per-row facts."""
        num_rows = len(self.seqs)
        # The step's table writes were applied when it was uploaded.
        meta_dev = self.staged_dev.meta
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
        """Upload the step's chunk checkpoints and snapshot copy indices."""
        self.ssm_chunk_checkpoints = None
        if not self.use_ssm_cache:
            return
        inside = getattr(self, "_ssm_checkpoint_rows", ())
        targets = self.ssm_snapshot_write_slot_per_seq_cpu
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
        self._ssm_checkpoint_rows = ()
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
        "row_req_cpu",
        "row_seq_cpu",
        "row_mm",
        "media_rows",
        "row_sampling_cpu",
        "row_penalty_cpu",
        "row_penalty_row_cpu",
        "row_samples_cpu",
        "row_logprobs_cpu",
        "row_prompt_logprobs_cpu",
        "row_next_cpu",
        "sample_first_row",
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
        "rep_rows",
        "rep_penalties",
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
        "_ssm_checkpoint_rows",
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

    def set_mrope_position(self, mrope_positions: Optional[torch.Tensor]):
        """Install the step's ``[3, n]`` mrope positions; ``None`` derives
        them on the device for a step without media rows."""
        if mrope_positions is None:
            self.derive_text_mrope_positions()
            return
        self.mrope_positions_cpu = mrope_positions
        if self.use_buffer:
            self.mrope_positions[:, : self.mrope_positions_cpu.shape[1]].copy_(
                self.mrope_positions_cpu, non_blocking=True
            )

    def derive_text_mrope_positions(self) -> None:
        """mrope positions of a step whose rows carry no media, written on
        the device: each token's position plus its row's rotary offset (the
        plan's ``DELTA``, non-zero only for a media request's later rows) on
        all three axes."""
        n = int(self.tokens_cpu.shape[0])
        positions = self.mrope_positions[:, :n]
        positions.copy_(self.positions[:n].expand(3, -1))
        delta = self.row_meta_cpu[:, RowField.DELTA]
        if delta.any():
            per_token = np.repeat(delta, self.row_qlen_cpu.astype(np.int64))
            positions += torch.from_numpy(per_token).to(positions.device)
        # ``get_position`` reads the buffer through this shape.
        self.mrope_positions_cpu = torch.empty((3, n), device="meta")

    def get_seq_lens(self):
        return self.seq_lens[: self.seq_lens_cpu.shape[0]]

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

    def _cal_mla_metadata(self):
        self.num_actual_tokens = self.tokens_cpu.shape[0]

        query_seq_lens = self.query_start_loc_cpu[1:] - self.query_start_loc_cpu[:-1]
        num_computed_tokens = self.seq_lens_cpu - query_seq_lens

        if self.num_decodes > 0:
            self.decode_seq_lens_cpu = self.seq_lens_cpu[: self.num_decodes].pin_memory()
            decode_query_lens = (
                self.query_start_loc_cpu[1 : self.num_decodes + 1]
                - self.query_start_loc_cpu[: self.num_decodes]
            )
            self.decode_max_query_len = int(decode_query_lens.max().item())

        if self.num_prefills > 0:
            prefill_qsl = self.query_start_loc_cpu[self.num_decode_tokens :]
            self.prefill_query_start_loc_cpu = (prefill_qsl - prefill_qsl[0]).pin_memory()
            self.prefill_max_query_len = int(
                self.row_qlen_cpu[self.num_decode_tokens :].max()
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
