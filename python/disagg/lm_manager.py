"""LM-side encoder disaggregation: per-rank receiver + TP0 coordinator.

Native LM tensor parallelism (``tp_size >= 1``, ``pp_size == 1``) is supported by
splitting the manager into two roles ("control centralized,
data multi-write"):

* :class:`DisaggReceiver` -- one per **every PP0 TP rank**. Registers an
  ``mm_embed`` page type in that rank's model cache arena and the arena with
  NIXL. The encoder multi-writes the *full* (un-sharded) visual embedding into
  the same pages of every rank's arena; prefill reads the rows in place.

* :class:`DisaggCoordinator` -- **TP0 only**. The control plane runs in Rust
  (``DisaggControl``): encoder discovery, the job and meta channels, per-item
  dispatch, page requests, readiness and the re-dispatch watchdog. This class
  does what needs Python: the NIXL agents (connecting the encoders it
  reports and handing it TP0's notifications), the CUDA events that tell when
  claimed pages may be written, and building the admitted requests. It emits
  the decisions as a :class:`DisaggEvents` stream once per iteration.

Determinism (column-driver model): the coordinator runs only on TP0 (== rank
0), and its per-iteration :class:`DisaggEvents` are fanned out to every PP0 TP
rank alongside the normal ``send_input_to_tp`` input. Each rank applies the
*same* events in the *same* iteration -- ``ADMIT`` adds the expanded
request record to the scheduler, ``ALLOC`` / ``UNPIN`` change every
rank's engine core identically -- so every column's scheduler / model runner /
arena stays in lockstep. The encoder writes all N ranks then sends a *single*
notification to TP0, so TP0's embedding-ready gate implies "every rank's write
landed".

Output stays byte-identical to the monolith: the only change vs. the monolith
is *when* prefill is allowed to advance, not *what* is computed.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from logger import logger

from gllm.disagg.runner_mixin import DisaggSeqState
from gllm.multimodal.media import remote_media
from gllm.runtime.model_runner import ModelRunner
from gllm.runtime.sequence import resolve_output_len
from gllm.transfer.nixl_transfer import NixlEndpoint, RemoteRegion


# Largest share of the cache arena that embedding pages may hold.
MM_PAGE_FRACTION = 0.25


@dataclass
class DisaggEvents:
    """Per-iteration disagg control decisions, generated authoritatively on TP0.

    Fanned out to every PP0 TP rank (riding the normal ``send_input_to_tp``
    input) so each column applies the identical decisions in the identical
    iteration -- the basis of column-driver determinism under TP>1.
    """

    # (expanded request record, freshly-built :class:`DisaggSeqState`):
    # register the state + add the seq to the scheduler.
    admits: List[Tuple[object, DisaggSeqState]] = field(default_factory=list)
    # (seq_id, item_idx, key, num_pages): claim media slots for an item
    # (prompt order, content ``key``) from the engine core, in order; once
    # one fails the rest fail too (identically on every rank). A cached
    # item comes back without a write.
    allocs: List[Tuple[int, int, int, int]] = field(default_factory=list)
    # (seq_id, item_idx): an admitted seq's item is encoded again; its rows
    # land anew.
    refetch: List[Tuple[int, int]] = field(default_factory=list)
    # (seq_id, item_idx, row_start, row_end, final): rows
    # ``[row_start, row_end)`` of the item have landed in its pages. Whole
    # items arrive as one ``(0, num_tokens, True)`` event; segment-streamed
    # items as several.
    emb_ready: List[Tuple[int, int, int, int, bool]] = field(default_factory=list)
    # (seq_id, item_idx, complete): items whose pages no encoder writes any
    # more; the core caches a complete one for other prompts, and drops the
    # claims of a seq never admitted.
    unpins: List[Tuple[int, int, bool]] = field(default_factory=list)
    # seq_ids to abort: an *already-admitted* seq whose encode failed
    # unrecoverably (watchdog gave up). Fanned out so every column drops it from
    # its scheduler in the same iteration (model_runner.free reclaims the page /
    # SSM slot + disagg state); its pages follow a later ``unpins`` entry.
    # Pre-admission give-ups never reach a scheduler, so they are not listed
    # here.
    aborts: List[int] = field(default_factory=list)
    # The control plane's admissions ``(seq_id, expanded, spans, modalities,
    # grids, hashes)`` behind ``admits``: what the other TP ranks rebuild
    # their own records from.
    admitted: List[tuple] = field(default_factory=list)
    # seq_ids dropped before admission (refused, failed): the other TP ranks
    # forget the records they hold for them.
    dropped: List[int] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(
            self.admits or self.allocs or self.refetch or self.emb_ready or self.unpins
            or self.aborts or self.dropped
        )

    def to_wire(self) -> list:
        """The events as plain values, for the msgpack TP fan-out."""
        return [self.allocs, self.refetch, self.emb_ready, self.unpins, self.aborts,
                self.admitted, self.dropped]

    @classmethod
    def from_wire(cls, raw, mr: ModelRunner, pending: Dict[int, object]) -> "DisaggEvents":
        """A TP peer's events: admissions are rebuilt from the request records
        the peer decoded from the same front-end input (``pending``)."""
        allocs, refetch, emb_ready, unpins, aborts, admitted, dropped = raw
        for seq_id in dropped:
            pending.pop(seq_id, None)
        return cls(
            admits=[admit_seq(mr, pending.pop(a[0]), *a[1:]) for a in admitted],
            allocs=[tuple(a) for a in allocs],
            refetch=[tuple(r) for r in refetch],
            emb_ready=[tuple(e) for e in emb_ready],
            unpins=[tuple(u) for u in unpins],
            aborts=aborts,
        )


class DisaggReceiver:
    """Per-PP0-TP-rank NIXL receive endpoint over the model cache arena.

    One per LM TP rank. Registers an ``mm_embed`` page type in this rank's
    cache arena and the whole arena with NIXL (once); the encoder multi-writes
    each item's rows straight into the pages the coordinator allocated, at the
    same page ids on every rank. Only TP0 receives the completion notification
    (handled by :class:`DisaggCoordinator`). Prefill reads the rows in place.
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        *,
        lm_id: str,
        tp_rank: int,
        nixl_backend: str = "UCX",
    ):
        self.mr = model_runner
        self.lm_id = lm_id
        self.tp_rank = tp_rank
        self.nixl_backend = nixl_backend

        self.feat_dim = self.mr.mm_row_width()
        self.dtype = self.mr.model_loader.dtype

        self.nixl: Optional[NixlEndpoint] = None
        self.arena_reg = None
        self.arena_region: Optional[RemoteRegion] = None
        self.rows_per_page = 0
        self.page_stride = 0
        self.num_pages = 0

    # ------------------------------------------------------------------
    def setup(self) -> None:
        # One NIXL agent per LM TP rank (distinct names so the encoder can add
        # all of them as remote agents and write each independently).
        self.nixl = NixlEndpoint(
            name=f"lm-{self.lm_id}-tp{self.tp_rank}", backends=(self.nixl_backend,)
        )
        arena = self.mr.memory_manager.cache_arena
        cache = self.mr.mm_attach_arena()
        self.rows_per_page = self.mr._mm_rows_per_slot
        self.page_stride = cache.cache_type.pages_per_slot * arena.physical_page_bytes
        self.num_pages = cache.num_slots
        # Only the mapped prefix: the arena reserves more address range than
        # it backs with memory.
        self.arena_reg = self.nixl.register(arena.mapped)
        self.arena_region = self.nixl.region(
            self.arena_reg, feat_dim=self.feat_dim, dtype=str(self.dtype)
        )
        logger.info(
            f"[lm-disagg {self.lm_id} tp{self.tp_rank}] receiver up: embeddings "
            f"in cache-arena pages ({self.rows_per_page} rows x {self.feat_dim} "
            f"{self.dtype} per page, {self.num_pages} pages) agent={self.nixl.name}"
        )

    def release_arena(self) -> None:
        """Deregister the arena before sleep mode unmaps its physical memory.

        A late encoder write then fails on the encoder side (which reconnects
        and retries) instead of landing in released memory.
        """
        if self.arena_reg is not None:
            self.nixl.deregister(self.arena_reg)
            self.arena_reg = None

    def restore_arena(self) -> dict:
        """Re-register the remapped arena; returns the new handshake.

        Sleep mode keeps the arena's virtual address, so the region is
        unchanged; only the NIXL registration (and with it this agent's
        metadata) is new and must be republished.
        """
        if self.arena_reg is None:
            self.arena_reg = self.nixl.register(self.mr.memory_manager.cache_arena.mapped)
            self.arena_region = self.nixl.region(
                self.arena_reg, feat_dim=self.feat_dim, dtype=str(self.dtype)
            )
        return self.handshake()

    def handshake(self) -> dict:
        """Per-rank NIXL handshake info gathered to TP0 during setup."""
        return {
            "agent_name": self.nixl.name,
            "nixl_meta": self.nixl.local_meta(),
            "region": self.arena_region,
        }


@torch.inference_mode()
def admit_seq(mr: ModelRunner, seq, expanded, spans, modalities, grids, hashes):
    """The expanded seq (one placeholder per visual row, item ``i`` over
    ``spans[i]``) and its gate state, as the monolith would build them.

    Every PP0 TP rank builds its own from the same control-plane admission,
    so the records stay identical across the column."""
    spans = [tuple(span) for span in spans]
    # The frontend only knew the skeleton length. Re-resolve omitted
    # budgets, and reject explicit budgets that no longer fit.
    seq.output_len = resolve_output_len(
        len(expanded), seq.requested_output_len, seq.model_max_length
    )

    # Grids (CPU long tensors) for m-rope, in image-then-video order
    # (== embed_multimodal order).
    def _group(kind, values):
        return [v for v, m in zip(values, modalities) if m == kind]

    def _grid_tensor(kind) -> Optional[torch.Tensor]:
        rows = _group(kind, grids)
        return torch.tensor(rows, dtype=torch.long, device="cpu") if rows else None

    image_grid_thw = _grid_tensor("image")
    video_grid_thw = _grid_tensor("video")
    input_ids_cpu = torch.tensor(expanded, device="cpu")
    placeholder = torch.tensor(mr.model.get_mm_placeholder_token_ids(), device="cpu")
    is_multimodal_cpu = torch.isin(input_ids_cpu, placeholder)
    seq.hash_token_ids = ModelRunner._splice_mm_item_ids(
        expanded, is_multimodal_cpu, spans, hashes)
    seq.token_ids = expanded
    # VL placeholder expansion redefines the *original* prompt, so reset
    # both the raw length and the dynamic prefill boundary together.
    seq.raw_prompt_len = len(expanded)
    seq.prompt_len = len(expanded)
    # The core caches each item's rows by content.
    seq._media = remote_media(is_multimodal_cpu, spans, hashes)
    # The rotary segment table, now that every grid is known; the core
    # receives its offset at admission.
    if mr.uses_mrope:
        mr._mm_set_mrope(seq, image_grid_thw, video_grid_thw)
    state = DisaggSeqState(
        num_items=len(spans),
        item_span=list(spans),
        item_modality=list(modalities),
        item_ready=[False] * len(spans),
        item_rows=[0] * len(spans),
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        input_ids_cpu=input_ids_cpu,
        is_multimodal_cpu=is_multimodal_cpu,
        prompt_len=len(expanded),
    )
    return seq, state


class DisaggCoordinator:
    """TP0-only control plane for encoder disaggregation.

    Drives the Rust ``DisaggControl`` once per iteration and turns its
    decisions into a :class:`DisaggEvents` stream; it never mutates the model
    runner directly -- the events are applied uniformly by every column
    (including TP0) so all ranks stay deterministic.

    The NIXL endpoint used to connect to encoders and to receive completion
    notifications is **TP0's own** :class:`DisaggReceiver` endpoint (the encoder
    only notifies TP0). The arena regions of *all* ranks (``rank_handshakes``)
    go into every encoder job.
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        recv: DisaggReceiver,
        *,
        rank_handshakes: List[dict],
        lm_id: str,
        discovery_endpoint: str,
        processor_config_hash: str = "",
        advertise_host: str = "127.0.0.1",
        meta_bind: str = "tcp://0.0.0.0:0",
        nixl_backend: str = "UCX",
        encoder_dp: int = 1,
    ):
        self.mr = model_runner
        self.recv = recv  # TP0 receiver: owns the NIXL endpoint + notifs
        self.lm_id = lm_id
        self.discovery_endpoint = discovery_endpoint
        self.processor_config_hash = processor_config_hash
        self.advertise_host = advertise_host
        self.meta_bind = meta_bind
        self.rank_handshakes = rank_handshakes
        # Embedding pages may take at most this share of the arena, so seqs
        # waiting on their encoders cannot starve running seqs' KV cache.
        self.max_mm_pages = max(1, int(recv.num_pages * MM_PAGE_FRACTION))
        # Media slots the engine core uses now, cached items no request holds
        # aside (set by the worker).
        self.media_slots = lambda: 0
        # When on, a seq is admitted as soon as all metas arrive and prefill
        # advances item by item as rows land; off (default), admission waits
        # for every embedding -> single-chunk prefill, byte-identical to the
        # unchunked monolith.
        self.overlap = os.environ.get("GLLM_DISAGG_OVERLAP", "0") != "0"
        # An in-flight item whose encoder went silent or left is dispatched
        # again, at most this many times.
        self.redispatch_timeout_s = float(os.environ.get("GLLM_DISAGG_REDISPATCH_TIMEOUT_S", "20.0"))
        self.max_redispatch_attempts = int(os.environ.get("GLLM_DISAGG_MAX_REDISPATCH", "5"))
        cfg = self.mr.model.config
        # Models with one placeholder for every medium (Kimi-K2.5) name it
        # ``media_placeholder_token_id``.
        shared = getattr(cfg, "media_placeholder_token_id", None)
        self.image_token_id = int(getattr(cfg, "image_token_id", None) or shared)
        self.video_token_id = int(getattr(cfg, "video_token_id", None) or shared)
        self.ctl = None  # DisaggControl, built in setup()
        self._polls = 0
        # Submitted seqs until admitted (or dropped).
        self._seqs: Dict[int, object] = {}
        # Requests dropped before admission, for their clients' error replies.
        self._errors: Dict[int, Tuple[str, str]] = {}
        # (seq_id, item_idx) -> [claim, poll of the claim, CUDA event]: a
        # claim's pages may have been read by the step in flight, or zeroed by
        # an earlier plan. The event is recorded on the next poll, behind the
        # step every rank queued after applying the claim; once it passed,
        # the encoder may write.
        self._gates: Dict[Tuple[int, int], list] = {}

    @property
    def nixl(self) -> NixlEndpoint:
        return self.recv.nixl

    @staticmethod
    def _ranks(rank_handshakes: List[dict]) -> dict:
        regions: List[RemoteRegion] = [h["region"] for h in rank_handshakes]
        return dict(
            agent_names=[h["agent_name"] for h in rank_handshakes],
            metas=[bytes(h["nixl_meta"]) for h in rank_handshakes],
            regions=[(r.agent_name, r.base_addr, r.length, r.dev_id) for r in regions],
        )

    def setup(self) -> None:
        from gllm._offline_tokenizer import DisaggControl

        # Publishes this LM and watches the encoders in the background: text
        # requests serve at once, mm requests queue until an encoder connects.
        self.ctl = DisaggControl(
            lm_id=self.lm_id,
            discovery_endpoint=self.discovery_endpoint,
            advertise_host=self.advertise_host,
            meta_bind=self.meta_bind,
            processor_config_hash=self.processor_config_hash,
            feat_dim=self.recv.feat_dim,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            max_mm_pages=self.max_mm_pages,
            rows_per_page=self.recv.rows_per_page,
            page_stride=self.recv.page_stride,
            overlap=self.overlap,
            redispatch_timeout_s=self.redispatch_timeout_s,
            max_attempts=self.max_redispatch_attempts,
            log_level="debug" if logger.isEnabledFor(logging.DEBUG) else "info",
            **self._ranks(self.rank_handshakes),
        )
        logger.info(
            f"[lm-disagg {self.lm_id}] coordinator up: meta intake at "
            f"{self.ctl.meta_addr}; {len(self.rank_handshakes)} TP rank arena(s), <= "
            f"{self.max_mm_pages} embedding pages; watching encoders via "
            f"{self.discovery_endpoint}"
        )

    def republish(self, rank_handshakes: List[dict]) -> None:
        """Advertise new per-rank NIXL metadata (arena re-registered on wake).

        Encoders see an UPDATE and reconnect; one that writes before that
        fails, reconnects from discovery and retries.
        """
        self.rank_handshakes = rank_handshakes
        self.ctl.republish(**self._ranks(rank_handshakes))

    def submit(self, seq) -> None:
        """Queue a disaggregated mm seq (``seq.mm_items`` set) for dispatch.

        The raw media references go to the control plane; the LM/KV path
        never holds them."""
        self._seqs[seq.seq_id] = seq
        # The control plane refuses a prompt the context window cannot hold
        # as soon as its expansion is known, before any item is encoded.
        requested = seq.requested_output_len
        self.ctl.submit(
            seq.seq_id, list(seq.token_ids), [(m, c) for m, c in seq.mm_items],
            seq.model_max_length, requested if requested is not None and requested > 0 else None,
        )
        seq.mm_items = None
        seq.mm_contents = None

    def _sync_encoders(self) -> None:
        """NIXL-connect encoders discovery found; disconnect departed ones."""
        for kind, identity, nixl_meta, job_addr, reconnect in self.ctl.discovery():
            if kind == "remove" or reconnect:
                agent = self.ctl.remove_encoder(identity, quiet=reconnect)
                if agent is not None:
                    self.nixl.disconnect(agent)
            if kind == "add":
                self.ctl.add_encoder(identity, self.nixl.connect(nixl_meta), job_addr)

    def _open_gates(self) -> List[Tuple[int, int, int]]:
        opened = []
        for key, gate in list(self._gates.items()):
            claim, claim_poll, event = gate
            if event is None:
                if claim_poll == self._polls:
                    continue
                event = gate[2] = torch.cuda.Event()
                event.record(self.mr.forward_stream)
            if event.query():
                del self._gates[key]
                opened.append((key[0], key[1], claim))
        return opened

    def on_pages(self, requests, results) -> None:
        """TP0, after every rank's core claimed this iteration's slots
        (``(cached, pages)`` per request, ``None`` to retry later)."""
        for seq_id, item_idx, claim in self.ctl.on_pages(requests, results):
            self._gates[(seq_id, item_idx)] = [claim, self._polls, None]

    def refetch(self, wants) -> None:
        """Encode items again that a recompute needs and the core no longer
        caches: ``(seq_id, item_idx)`` of admitted seqs."""
        self.ctl.refetch(list(wants))

    def forget(self, seq_id: int) -> None:
        """A seq left the engine core: drop what was kept for it."""
        self.ctl.forget(seq_id)

    def abort(self, seq_ids) -> None:
        """Client aborts: release what seqs not admitted yet hold (the
        worker's own abort path tears down admitted ones)."""
        seq_ids = list(seq_ids)
        for seq_id in seq_ids:
            self._seqs.pop(seq_id, None)
        self.ctl.abort(seq_ids)

    def poll(self) -> DisaggEvents:
        """Drive the control plane one step; return this iteration's events."""
        self._polls += 1
        self._sync_encoders()
        opened = self._open_gates()
        notifs = [msg for msgs in self.nixl.poll_notifs().values() for msg in msgs]
        admits, allocs, refetch, emb_ready, unpins, aborts, dropped = self.ctl.poll(
            self.media_slots(), notifs, opened)
        events = DisaggEvents(allocs=allocs, refetch=refetch, unpins=unpins, aborts=aborts)
        failed = set()
        for seq_id, *admit in admits:
            seq = self._seqs.pop(seq_id)
            try:
                events.admits.append(admit_seq(self.mr, seq, *admit))
                events.admitted.append((seq_id, *admit))
            except ValueError as exc:
                # The expanded prompt is a bad request (e.g. longer than the
                # context window), as the server would have said up front.
                logger.warning(f"[lm-disagg {self.lm_id}] seq={seq_id} refused at admission: {exc}")
                self._admit_failed(seq_id, "invalid_request", str(exc))
                failed.add(seq_id)
            except Exception as exc:
                # One malformed seq must never take down the poll loop (and
                # with it every other request): drop it.
                logger.exception(f"[lm-disagg {self.lm_id}] admit failed for seq={seq_id}; aborting seq")
                self._admit_failed(seq_id, "internal_error", f"multimodal admission failed: {exc}")
                failed.add(seq_id)
        events.emb_ready = [e for e in emb_ready if e[0] not in failed]
        for seq_id, code, message in dropped:
            if self._seqs.pop(seq_id, None) is not None:
                self._errors[seq_id] = (code, message)
                failed.add(seq_id)
        events.dropped = sorted(failed)
        return events

    def _admit_failed(self, seq_id: int, code: str, message: str) -> None:
        self.ctl.admit_failed(seq_id)
        self._errors[seq_id] = (code, message)

    def take_errors(self) -> Dict[int, Tuple[str, str]]:
        """``seq_id -> (code, message)`` of requests dropped before reaching
        a scheduler since the last call; the caller answers their clients."""
        errors, self._errors = self._errors, {}
        return errors
