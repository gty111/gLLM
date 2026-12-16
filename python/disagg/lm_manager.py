"""LM-side encoder disaggregation: per-rank receiver + TP0 coordinator.

Native LM tensor parallelism (``tp_size >= 1``, ``pp_size == 1``) is supported by
splitting the manager into two roles ("control centralized,
data multi-write"):

* :class:`DisaggReceiver` -- one per **every PP0 TP rank**. Registers an
  ``mm_embed`` page type in that rank's model cache arena and the arena with
  NIXL. The encoder multi-writes the *full* (un-sharded) visual embedding into
  the same pages of every rank's arena; prefill reads the rows in place.
  No ZMQ / discovery / dispatch logic.

* :class:`DisaggCoordinator` -- **TP0 only**. Owns the control plane: the
  :class:`MmItemMeta` ZMQ intake, encoder discovery + NIXL handshake, per-item
  :class:`EncoderJob` dispatch, page requests and :class:`EmbTarget` replies,
  meta/notification aggregation and the re-dispatch watchdog. It is the single
  authority that decides *when* pages are allocated and freed, *when* a seq is
  admitted and *when* each embedding is ready, emitting those decisions as a
  :class:`DisaggEvents` stream once per iteration.

Determinism (column-driver model): the coordinator runs only on TP0 (== rank
0), and its per-iteration :class:`DisaggEvents` are fanned out to every PP0 TP
rank alongside the normal ``send_input_to_tp`` input. Each rank applies the
*same* events in the *same* iteration -- ``ADMIT`` rebuilds the expanded
``GenerationSequence`` into the scheduler, ``ALLOC`` / ``UNPIN`` change every
rank's engine core identically -- so every column's scheduler / model runner /
arena stays in lockstep. The encoder writes all N ranks then sends a *single*
notification to TP0, so TP0's embedding-ready gate implies "every rank's write
landed".

Output stays byte-identical to the monolith (and to the original ``tp_size==1``
disagg): the only change vs. the monolith is *when* prefill is allowed to
advance, not *what* is computed.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
from logger import logger

from gllm.disagg.discovery import make_discovery, make_payload, payload_nixl_meta
from gllm.disagg.paging import num_pages
from gllm.disagg import protocol
from gllm.disagg.protocol import (
    EmbCancel,
    EmbTarget,
    EncoderJob,
    MmItemMeta,
    parse_emb_fail_notif,
    parse_emb_notif,
    parse_emb_partial_notif,
)
from gllm.disagg.runner_mixin import DisaggSeqState
from gllm.multimodal.media import media_key, remote_media
from gllm.runtime.model_runner import ModelRunner
from gllm.runtime.sequence import resolve_output_len
from gllm.transfer.nixl_transfer import NixlEndpoint, RemoteRegion


# Encoder jobs dispatched but not finished (bounds the encoders' queues).
MAX_INFLIGHT_ITEMS = 32
# Largest share of the cache arena that embedding pages may hold.
MM_PAGE_FRACTION = 0.25


def _job_regions(regions: List[RemoteRegion]) -> List[protocol.Region]:
    """The rank regions as an :class:`EncoderJob` carries them."""
    return [protocol.Region(r.agent_name, r.base_addr, r.length, r.dev_id) for r in regions]


@dataclass
class _PendingItem:
    item_idx: int
    modality: str
    meta: Optional[MmItemMeta] = None
    embedding_ready: bool = False
    # Segment-streamed items (video): rows ``[0, ready_rows)`` have landed
    # (partial notifs); ``emitted_rows`` have been turned into EMB_READY events.
    ready_rows: int = 0
    emitted_rows: int = 0
    # Set once the final EMB_READY event for this item has been emitted.
    emitted_final: bool = False

    def reset(self) -> None:
        """Encode the item again, into newly claimed pages."""
        self.embedding_ready = False
        self.ready_rows = self.emitted_rows = 0
        self.emitted_final = False
        self.pages = None
        self.page_requested = self.pinned = False
        self.claim_poll = 0
        self.gate = None
        self.gate_open = self.target_sent = False
        self.attempts = 0
        self.gave_up = self.encoder_failed = False
    # Arena pages for the item's rows (identical on every rank) once the
    # ALLOC event was applied; ``page_requested`` while that is in flight.
    # ``pinned`` while the core keeps them for an encoder's write (until
    # unpinned); a cached item's pages need no write.
    pages: Optional[List[int]] = None
    page_requested: bool = False
    pinned: bool = False
    # The pages may have been read or zeroed by work queued before the claim:
    # the encoder gets them once ``gate`` (recorded a poll after the claim,
    # behind every rank's next step) has passed.
    claim_poll: int = 0
    gate: Optional[torch.cuda.Event] = None
    gate_open: bool = False
    target_sent: bool = False  # an encoder may be writing the pages
    # Phase 8 failure handling: the raw item content is retained
    # so the watchdog can RE-DISPATCH the EncoderJob to another replica if the
    # original encoder crashes / goes silent, and to encode it again when a
    # recompute needs rows the core no longer caches. Kept until release.
    content: object = None
    encoder_identity: Optional[str] = None  # replica it was last sent to
    dispatched_at: float = 0.0              # monotonic time of last (re)dispatch
    attempts: int = 0                       # (re)dispatch count
    gave_up: bool = False                   # exceeded max attempts (logged once)
    encoder_failed: bool = False            # the encoder reported giving up

    @property
    def done(self) -> bool:
        """Both control plane (meta) and data plane (embedding) have landed."""
        return self.meta is not None and self.embedding_ready


@dataclass
class _EncoderConn:
    """A live encoder replica discovered + NIXL-connected at runtime."""

    identity: str
    agent_name: str
    zmq_addr: str
    job_sock: object


@dataclass
class _PendingSeq:
    seq: object
    items: List[_PendingItem]
    dispatched: bool = False
    # A seq is *admitted* once all per-item meta arrive (positions/hashes
    # determined; gate A); its embeddings then stream in progressively (gate B).
    admitted: bool = False
    # Number of image/video sentinels in the skeleton ``seq.token_ids``. The
    # i-th sentinel pairs with ``items[i]``; admission expands each sentinel to
    # its item's ``num_tokens``. Recorded at dispatch so admission can verify
    # the item list matches the skeleton (guards against a sentinel/item count
    # skew, which would otherwise IndexError in ``_admit_meta_complete``).
    n_sentinels: int = 0

    @property
    def num_items(self) -> int:
        return len(self.items)

    @property
    def meta_complete(self) -> bool:
        # Gate A is met only when every skeleton sentinel has a paired item AND
        # every item carries its meta. The count guard prevents admitting (and
        # then crashing in ``_admit_meta_complete``) on a sentinel/item skew.
        return (
            len(self.items) == self.n_sentinels
            and all(it.meta is not None for it in self.items)
        )

    @property
    def all_embeddings_ready(self) -> bool:
        return all(it.embedding_ready for it in self.items)

    @property
    def pages_complete(self) -> bool:
        return all(it.pages is not None for it in self.items)


@dataclass
class DisaggEvents:
    """Per-iteration disagg control decisions, generated authoritatively on TP0.

    Fanned out to every PP0 TP rank (riding the normal ``send_input_to_tp``
    input) so each column applies the identical decisions in the identical
    iteration -- the basis of column-driver determinism under TP>1.
    """

    # (expanded ``GenerationSequence``, freshly-built :class:`DisaggSeqState`):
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

    def __bool__(self) -> bool:
        return bool(
            self.admits or self.allocs or self.refetch or self.emb_ready or self.unpins
            or self.aborts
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


class DisaggCoordinator:
    """TP0-only control plane for encoder disaggregation.

    Owns ZMQ meta intake, encoder discovery + NIXL handshake, per-item
    :class:`EncoderJob` dispatch, embedding-page allocation / free, aggregation
    and the re-dispatch watchdog. Produces a per-iteration
    :class:`DisaggEvents` stream; it never mutates the model runner directly --
    the events are applied uniformly by every column (including TP0) so all
    ranks stay deterministic.

    The NIXL endpoint used to connect to encoders and to receive completion
    notifications is **TP0's own** :class:`DisaggReceiver` endpoint (the encoder
    only notifies TP0). The arena regions of *all* ranks are gathered into
    ``rank_handshakes`` at setup and packed into each :class:`EncoderJob`.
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
        self.nixl_backend = nixl_backend
        self.encoder_dp = max(1, int(encoder_dp))

        # Per-rank registered arena regions (rank order; index 0 == TP0)
        # gathered at setup; every EncoderJob carries all of them.
        self.rank_regions: List[RemoteRegion] = [h["region"] for h in rank_handshakes]
        self.job_regions = _job_regions(self.rank_regions)
        self.rank_agent_names: List[str] = [h["agent_name"] for h in rank_handshakes]
        self.rank_metas: List[bytes] = [h["nixl_meta"] for h in rank_handshakes]
        self.num_ranks = len(rank_handshakes)
        # Embedding pages may take at most this share of the arena, so seqs
        # waiting on their encoders cannot starve running seqs' KV cache.
        self.max_mm_pages = max(1, int(recv.num_pages * MM_PAGE_FRACTION))
        # Media slots the engine core uses now, cached items no request holds
        # aside (set by the worker).
        self.media_slots: Callable[[], int] = lambda: 0
        self._polls = 0

        # Phase 6 intra-request encode/prefill overlap. When on,
        # a seq is admitted as soon as all meta arrive and prefill advances
        # per-item under the two-layer gate. When off (default), admission waits
        # for *all* embeddings (Phase 3b timing) -> single-chunk prefill, which
        # is byte-identical to the unchunked monolith (used as a determinism
        # baseline). Set GLLM_DISAGG_OVERLAP=1 to enable overlap.
        self.overlap = os.environ.get("GLLM_DISAGG_OVERLAP", "0") != "0"
        # Phase 8 watchdog: an in-flight item whose encoder has
        # gone silent or left the pool is re-dispatched to a live replica,
        # reusing the same pages (idempotent overwrite). After
        # ``max_redispatch_attempts`` we stop retrying that item.
        self.redispatch_timeout_s = float(
            os.environ.get("GLLM_DISAGG_REDISPATCH_TIMEOUT_S", "20.0")
        )
        self.max_redispatch_attempts = int(
            os.environ.get("GLLM_DISAGG_MAX_REDISPATCH", "5")
        )

        cfg = self.mr.model.config
        self.image_token_id = int(cfg.image_token_id)
        self.video_token_id = int(cfg.video_token_id)
        self.feat_dim = recv.feat_dim

        # ZMQ state (built in setup()).
        import zmq

        self._zmq = zmq
        self.zmq_ctx = None
        self.meta_sock = None  # PULL: MmItemMeta in
        self.meta_addr: str = ""

        # Discovery + dynamic encoder registry (identity -> _EncoderConn).
        self.disc = None
        self._encoders: Dict[str, _EncoderConn] = {}
        self._rr_encoder_idx = 0
        # The PP0 overlap loop spins at full rate when idle; throttle the
        # (networked) discovery poll so it doesn't flood the registry.
        self._disc_poll_interval_s = 0.2
        self._last_disc_poll = 0.0

        # Bookkeeping.
        self._pending: Dict[int, _PendingSeq] = {}  # seq_id -> _PendingSeq
        self._admission_q: List[object] = []  # seqs waiting to dispatch
        # Items with meta waiting for pages, FIFO: (seq_id, item_idx).
        self._page_q: List[Tuple[int, int]] = []
        self._requested: Dict[Tuple[int, int], _PendingSeq] = {}  # ALLOC in flight
        # Seqs with items whose pages the core keeps pinned, until no encoder
        # writes them; and the aborted ones among them.
        self._writing: Dict[int, _PendingSeq] = {}
        self._aborted: set = set()
        # Admitted seqs whose embeddings all landed, until released: a
        # recompute may need an item encoded again.
        self._done: Dict[int, _PendingSeq] = {}
        self._refetched: List[Tuple[int, int]] = []
        # meta/notif that arrived before the seq was registered (rare race).
        self._orphan_meta: List[MmItemMeta] = []
        # Hard cap on the orphan buffer so stale metas (e.g. for aborted seqs
        # that never dispatch) can't accumulate without bound; oldest is
        # evicted FIFO past this.
        self._max_orphan_meta = 256
        self._too_large: List[int] = []  # seqs with an item over the page cap

    @property
    def nixl(self) -> NixlEndpoint:
        return self.recv.nixl

    # ------------------------------------------------------------------
    def setup(self) -> None:
        self.zmq_ctx = self._zmq.Context.instance()
        self.meta_sock = self.zmq_ctx.socket(self._zmq.PULL)
        self.meta_sock.bind(self.meta_bind)
        bound = self.meta_sock.getsockopt(self._zmq.LAST_ENDPOINT).decode()
        port = bound.rsplit(":", 1)[-1]
        self.meta_addr = f"tcp://{self.advertise_host}:{port}"

        # Publish self (all rank agent metas + the single TP0 meta intake) +
        # watch encoders. We do NOT block on encoders: text-only requests serve
        # immediately, and mm requests queue in the admission queue until a
        # replica connects (any start order).
        self.disc = make_discovery(self.discovery_endpoint)
        self._publish()
        logger.info(
            f"[lm-disagg {self.lm_id}] coordinator up: meta intake at "
            f"{self.meta_addr}; {self.num_ranks} TP rank arena(s), <= "
            f"{self.max_mm_pages} embedding pages "
            f"(agents={self.rank_agent_names}); watching encoders via "
            f"{self.discovery_endpoint}"
        )
        self._drain_discovery(force=True)

    def _publish(self) -> None:
        self.disc.publish(
            "lm",
            self.lm_id,
            make_payload(
                role="lm",
                agent_names=self.rank_agent_names,
                nixl_metas=self.rank_metas,
                zmq_addr=self.meta_addr,
                feat_dim=self.feat_dim,
                processor_config_hash=self.processor_config_hash,
            ),
        )

    def republish(self, rank_handshakes: List[dict]) -> None:
        """Advertise new per-rank NIXL metadata (arena re-registered on wake).

        Encoders see an UPDATE and reconnect; one that writes before that
        fails, reconnects from discovery and retries.
        """
        self.rank_regions = [h["region"] for h in rank_handshakes]
        self.job_regions = _job_regions(self.rank_regions)
        self.rank_agent_names = [h["agent_name"] for h in rank_handshakes]
        self.rank_metas = [h["nixl_meta"] for h in rank_handshakes]
        self._publish()

    # ------------------------------------------------------------------
    # Discovery: dynamic encoder connect/disconnect
    # ------------------------------------------------------------------
    def _drain_discovery(self, force: bool = False) -> None:
        if self.disc is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_disc_poll) < self._disc_poll_interval_s:
            return
        self._last_disc_poll = now
        try:
            evs = self.disc.poll_events("encoder")
        except Exception as e:
            # A transient registry stall (RPC timeout) must not tear down the
            # shared PP0 disagg loop; skip this poll and retry next iteration.
            logger.warning(
                f"[lm-disagg {self.lm_id}] discovery poll failed "
                f"({type(e).__name__}: {e}); retrying next iteration"
            )
            return
        for ev in evs:
            if ev.kind in ("ADD", "UPDATE"):
                self._connect_encoder(
                    ev.identity, ev.payload, reconnect=ev.kind == "UPDATE"
                )
            elif ev.kind == "REMOVE":
                self._disconnect_encoder(ev.identity)

    def _connect_encoder(self, identity: str, payload: dict, *, reconnect: bool) -> None:
        peer_hash = payload.get("processor_config_hash", "")
        if (
            self.processor_config_hash
            and peer_hash
            and peer_hash != self.processor_config_hash
        ):
            logger.error(
                f"[lm-disagg {self.lm_id}] REJECT encoder {identity}: "
                f"processor_config_hash mismatch ({peer_hash[:12]} != "
                f"{self.processor_config_hash[:12]})"
            )
            return
        if reconnect and identity in self._encoders:
            self._disconnect_encoder(identity, keep_quiet=True)
        # TP0 connects to the encoder so it can receive the single completion
        # notification (the other ranks are write-only targets and never add the
        # encoder as a remote agent).
        agent = self.nixl.connect(payload_nixl_meta(payload))
        sock = self.zmq_ctx.socket(self._zmq.PUSH)
        sock.connect(payload["zmq_addr"])
        self._encoders[identity] = _EncoderConn(
            identity=identity,
            agent_name=agent,
            zmq_addr=payload["zmq_addr"],
            job_sock=sock,
        )
        logger.info(
            f"[lm-disagg {self.lm_id}] encoder {identity} connected "
            f"(agent={agent} job={payload['zmq_addr']}); "
            f"live encoders={len(self._encoders)}"
        )

    def _disconnect_encoder(self, identity: str, *, keep_quiet: bool = False) -> None:
        conn = self._encoders.pop(identity, None)
        if conn is None:
            return
        try:
            conn.job_sock.close(0)
        except Exception:
            pass
        self.nixl.disconnect(conn.agent_name)
        # Phase 8: orphan any in-flight item routed to the
        # departed replica so the watchdog re-dispatches it immediately.
        orphaned = 0
        for ps in self._pending.values():
            for item in ps.items:
                if not item.done and item.encoder_identity == identity:
                    item.encoder_identity = None
                    orphaned += 1
        if not keep_quiet:
            logger.info(
                f"[lm-disagg {self.lm_id}] encoder {identity} left; "
                f"live encoders={len(self._encoders)}"
                + (f"; orphaned {orphaned} in-flight item(s)" if orphaned else "")
            )

    # ------------------------------------------------------------------
    # Admission
    # ------------------------------------------------------------------
    def submit(self, seq) -> None:
        """Queue a disaggregated mm seq (``seq.mm_items`` set) for dispatch."""
        self._admission_q.append(seq)
        logger.debug(
            f"[lm-disagg {self.lm_id}] submit seq={seq.seq_id} "
            f"items={len(seq.mm_items)} (live encoders={len(self._encoders)}, "
            f"embedding pages={self.media_slots()}/{self.max_mm_pages})"
        )

    def _pick_encoder(self, avoid: Optional[str] = None) -> Optional[_EncoderConn]:
        """Round-robin a live encoder, preferring one other than ``avoid``."""
        if not self._encoders:
            return None
        encs = list(self._encoders.values())
        if avoid is not None and len(encs) > 1:
            preferred = [e for e in encs if e.identity != avoid]
            if preferred:
                encs = preferred
        conn = encs[self._rr_encoder_idx % len(encs)]
        self._rr_encoder_idx += 1
        return conn

    def _send_job(
        self, seq_id: int, item: _PendingItem, *, avoid: Optional[str] = None
    ) -> bool:
        """Send (or re-send) the EncoderJob for ``item`` to a live encoder.

        Re-dispatch keeps the item's pages (sent right behind the job): the
        new encoder overwrites them idempotently. Returns False
        if no encoder is currently live (caller retries on a later poll)."""
        conn = self._pick_encoder(avoid=avoid)
        if conn is None:
            return False
        job = EncoderJob(
            seq_id=seq_id,
            item_idx=item.item_idx,
            modality=item.modality,
            content=item.content,
            dst_regions=self.job_regions,
            dst_page_stride=self.recv.page_stride,
            dst_rows_per_page=self.recv.rows_per_page,
            lm_meta_addr=self.meta_addr,
            lm_agent_names=list(self.rank_agent_names),
        )
        conn.job_sock.send(protocol.encode(job))
        if item.gate_open:
            conn.job_sock.send(protocol.encode(EmbTarget(seq_id, item.item_idx, item.pages)))
            item.target_sent = True
        item.encoder_identity = conn.identity
        item.dispatched_at = time.monotonic()
        item.attempts += 1
        return True

    def _try_dispatch(self) -> None:
        """Send EncoderJobs for queued seqs (FIFO, best-effort)."""
        while self._admission_q:
            # Backpressure: no encoder connected yet -> hold the request in the
            # queue (it will dispatch once discovery surfaces a replica).
            if not self._encoders:
                break
            seq = self._admission_q[0]
            items = seq.mm_items  # list[(modality, content)] in token order
            k = len(items)
            inflight = sum(ps.num_items for ps in self._pending.values())
            if inflight and inflight + k > MAX_INFLIGHT_ITEMS:
                break  # backpressure: bound the encoders' queues
            self._admission_q.pop(0)
            pend_items: List[_PendingItem] = []
            for item_idx, (modality, content) in enumerate(items):
                # Retain ``content`` for possible Phase 8 re-dispatch.
                item = _PendingItem(
                    item_idx=item_idx,
                    modality=modality,
                    content=content,
                )
                self._send_job(seq.seq_id, item)  # per-item round-robin
                pend_items.append(item)
            n_sentinels = sum(
                1
                for tid in seq.token_ids
                if tid == self.image_token_id or tid == self.video_token_id
            )
            if n_sentinels != k:
                # Skeleton sentinels must equal the mm-item count (they come
                # from the same messages). A skew means encode_skeleton and
                # extract_mm_items_ordered disagreed -- admission would later
                # IndexError; ``meta_complete`` stays False so the seq stalls
                # out via the watchdog into a client retry instead.
                logger.error(
                    f"[lm-disagg {self.lm_id}] seq={seq.seq_id} sentinel/item "
                    f"skew: skeleton has {n_sentinels} image/video sentinels "
                    f"but {k} mm items; seq will not be admitted (client retry)"
                )
            ps = _PendingSeq(
                seq=seq, items=pend_items, dispatched=True, n_sentinels=n_sentinels
            )
            self._pending[seq.seq_id] = ps
            routing = ", ".join(
                f"item{it.item_idx}->{it.encoder_identity}" for it in pend_items
            )
            logger.debug(
                f"[lm-disagg {self.lm_id}] dispatched seq={seq.seq_id} K={k} "
                f"routing=[{routing}] across {len(self._encoders)} encoder(s)"
            )
            # Drop the raw mm payload off the *sequence* now that it's on its way:
            # the LM/KV path never holds pixels. The
            # coordinator keeps a transient per-item copy only for re-dispatch.
            seq.mm_items = None
            seq.mm_contents = None
            self._apply_orphans(ps)

    def _apply_orphans(self, ps: _PendingSeq) -> None:
        if not self._orphan_meta:
            return
        still: List[MmItemMeta] = []
        for m in self._orphan_meta:
            if m.seq_id == ps.seq.seq_id:
                self._apply_meta(m)
            else:
                still.append(m)
        self._orphan_meta = still

    # ------------------------------------------------------------------
    # Control-plane drains
    # ------------------------------------------------------------------
    def _drain_meta(self) -> None:
        while True:
            try:
                raw = self.meta_sock.recv(flags=self._zmq.NOBLOCK)
            except self._zmq.Again:
                break
            self._apply_meta(protocol.decode_meta(raw))

    def _apply_meta(self, meta: MmItemMeta) -> None:
        ps = self._pending.get(meta.seq_id)
        if ps is None:
            # Meta that arrived before its seq was registered (rare race) -- or
            # for a seq that was aborted/never dispatched. Keep a bounded FIFO so
            # a steady trickle of stale metas can't grow unbounded over a long
            # uptime; the matching seq (if any) is dispatched within a few polls.
            self._orphan_meta.append(meta)
            if len(self._orphan_meta) > self._max_orphan_meta:
                dropped = self._orphan_meta.pop(0)
                logger.warning(
                    f"[lm-disagg {self.lm_id}] orphan-meta buffer full "
                    f"({self._max_orphan_meta}); dropping oldest "
                    f"(seq={dropped.seq_id} item={dropped.item_idx})"
                )
            return
        # Defensive bounds check: a buggy/corrupted encoder peer could send an
        # item_idx outside this seq's skeleton-ordered items. Drop it rather
        # than let an IndexError tear down the shared PP0 disagg loop.
        if not 0 <= meta.item_idx < len(ps.items):
            logger.error(
                f"[lm-disagg {self.lm_id}] dropping meta with out-of-range "
                f"item_idx={meta.item_idx} for seq={meta.seq_id} "
                f"(have {len(ps.items)} items)"
            )
            return
        item = ps.items[meta.item_idx]
        if item.meta is not None:
            # Idempotent: a re-dispatched (or duplicated) job
            # re-sends meta. The processor_config_hash gate (§5.4.4) guarantees
            # any replica yields the same content_hash/num_tokens; verify and
            # drop the duplicate. A mismatch means inconsistent processor config
            # across replicas -- fatal, since token positions are already fixed.
            if (
                item.meta.content_hash != meta.content_hash
                or item.meta.num_tokens != meta.num_tokens
            ):
                logger.error(
                    f"[lm-disagg {self.lm_id}] FATAL inconsistent duplicate meta "
                    f"seq={meta.seq_id} item={meta.item_idx}: "
                    f"hash {item.meta.content_hash}!={meta.content_hash} or "
                    f"num_tokens {item.meta.num_tokens}!={meta.num_tokens} "
                    f"(processor config mismatch across encoder replicas)"
                )
            return
        item.meta = meta
        n = num_pages(meta.num_tokens, self.recv.rows_per_page)
        if n > self.max_mm_pages:
            logger.error(
                f"[lm-disagg {self.lm_id}] seq={meta.seq_id} item={meta.item_idx} "
                f"needs {n} embedding pages > limit {self.max_mm_pages}; aborting seq"
            )
            self._too_large.append(meta.seq_id)
            return
        self._page_q.append((meta.seq_id, meta.item_idx))

    # ------------------------------------------------------------------
    # Embedding pages
    # ------------------------------------------------------------------
    def _request_pages(self, events: DisaggEvents) -> None:
        """Ask every rank to allocate pages for queued items (FIFO, within the
        embedding share of the arena)."""
        budget = self.max_mm_pages - self.media_slots()
        still: List[Tuple[int, int]] = []
        blocked = False
        for seq_id, item_idx in self._page_q:
            ps = self._pending.get(seq_id)
            if ps is None:
                continue  # aborted
            item = ps.items[item_idx]
            if item.page_requested or item.pages is not None:
                continue
            n = num_pages(item.meta.num_tokens, self.recv.rows_per_page)
            if blocked or n > budget:
                blocked = True
                still.append((seq_id, item_idx))
                continue
            budget -= n
            item.page_requested = True
            self._requested[(seq_id, item_idx)] = ps
            events.allocs.append((seq_id, item_idx, media_key(item.meta.content_hash), n))
            still.append((seq_id, item_idx))
        self._page_q = still

    def on_pages(self, requests, results) -> None:
        """TP0, after every rank's core claimed this iteration's slots
        (``(cached, pages)`` per request); failed requests are retried on a
        later poll. A cached item is ready at once; others' pages go to the
        encoder in :meth:`_send_targets`."""
        for (seq_id, item_idx, _, _), got in zip(requests, results):
            ps = self._requested.pop((seq_id, item_idx))
            item = ps.items[item_idx]
            item.page_requested = False
            live = seq_id in self._pending
            if got is None:
                if not live and seq_id not in self._writing:
                    self._aborted.discard(seq_id)
                continue
            cached, pages = got
            item.pages = pages
            if live:
                self._page_q.remove((seq_id, item_idx))
            if cached:
                # Another prompt's encode of the same content: no write.
                item.embedding_ready = True
                conn = self._encoders.get(item.encoder_identity or "")
                if conn is not None:
                    conn.job_sock.send(protocol.encode(EmbCancel(seq_id, item_idx)))
                if not ps.admitted:
                    # Held for the seq until it is admitted (or dropped by
                    # an unpin once it is aborted).
                    item.pinned = True
                    self._writing[seq_id] = ps
                continue
            item.pinned = True
            item.claim_poll = self._polls
            self._writing[seq_id] = ps

    def _send_targets(self) -> None:
        """Send claimed pages to their encoders. A claim's slots may have been
        read by the step in flight, or zeroed by an earlier plan; the gate is
        recorded on the next poll, behind the step every rank queued after
        applying the claim, so all of that has run once it passes."""
        now = time.monotonic()
        for seq_id, ps in self._pending.items():
            for item in ps.items:
                if item.pages is None or item.target_sent or item.embedding_ready:
                    continue
                if not item.gate_open:
                    if item.gate is None:
                        if item.claim_poll == self._polls:
                            continue
                        item.gate = torch.cuda.Event()
                        item.gate.record(self.mr.forward_stream)
                    if not item.gate.query():
                        continue
                    item.gate, item.gate_open = None, True
                conn = self._encoders.get(item.encoder_identity or "")
                if conn is None:
                    continue
                conn.job_sock.send(protocol.encode(EmbTarget(seq_id, item.item_idx, item.pages)))
                item.target_sent = True
                # Waiting for pages is not encoder silence.
                item.dispatched_at = now

    def _unpin_settled(self, events: DisaggEvents) -> None:
        """Unpin the items of admitted seqs once all their rows landed, and
        of aborted ones once no encoder can still be writing them (final
        notif seen, or the writer timed out)."""
        now = time.monotonic()
        for seq_id, ps in list(self._writing.items()):
            aborted = seq_id in self._aborted
            if not (aborted or ps.admitted):
                continue  # pinned until the core admits it
            for item in ps.items:
                if not item.pinned:
                    continue
                if aborted:
                    writing = item.target_sent and not item.embedding_ready and (
                        now - item.dispatched_at < self.redispatch_timeout_s)
                else:
                    writing = not item.embedding_ready
                if writing:
                    continue
                item.pinned = False
                events.unpins.append((seq_id, item.item_idx, item.embedding_ready))
            if not any(it.pinned or it.page_requested for it in ps.items):
                del self._writing[seq_id]
                self._aborted.discard(seq_id)

    def refetch(self, wants) -> None:
        """Encode items again that a recompute needs and the core no longer
        caches: ``(seq_id, item_idx)`` of admitted seqs."""
        for seq_id, item_idx in wants:
            ps = self._done.pop(seq_id, None) or self._pending.get(seq_id)
            if ps is None or not ps.admitted:
                logger.error(f"[lm-disagg {self.lm_id}] refetch for unknown seq={seq_id}")
                continue
            self._pending[seq_id] = ps
            item = ps.items[item_idx]
            if not item.embedding_ready and (item.pages is None or item.pinned):
                continue  # already on its way
            item.reset()
            old = self._encoders.get(item.encoder_identity or "")
            if old is not None:
                # Lets that replica take the job again.
                old.job_sock.send(protocol.encode(EmbCancel(seq_id, item_idx)))
            self._send_job(seq_id, item)
            self._page_q.append((seq_id, item_idx))
            self._refetched.append((seq_id, item_idx))
            logger.debug(f"[lm-disagg {self.lm_id}] refetch seq={seq_id} item={item_idx}")

    def forget(self, seq_id: int) -> None:
        """A seq left the engine core: drop what was kept for it."""
        self._done.pop(seq_id, None)
        if seq_id in self._pending:
            self._abort_pending(seq_id)

    def _drain_notifs(self) -> None:
        """Mark items whose (single, TP0) completion notification has arrived.

        The encoder multi-writes every rank's pages and then sends ONE notif
        to TP0, so receipt here implies *all* ranks' writes have landed; the
        resulting ``EMB_READY`` events advance every rank's readiness.
        """
        notifs = self.nixl.poll_notifs()
        for _agent, msgs in notifs.items():
            for msg in msgs:
                partial = parse_emb_partial_notif(msg)
                if partial is not None:
                    self._apply_partial_notif(*partial)
                    continue
                failed = parse_emb_fail_notif(msg)
                if failed is not None:
                    ps = self._pending.get(failed[0])
                    if ps is not None and 0 <= failed[1] < len(ps.items):
                        ps.items[failed[1]].encoder_failed = True
                    continue
                parsed = parse_emb_notif(msg)
                if parsed is None:
                    continue
                seq_id, item_idx = parsed
                # A seq aborted mid-write still holds its pages until the
                # writer finishes: track the notif there too.
                ps = self._pending.get(seq_id) or self._writing.get(seq_id)
                if ps is None:
                    continue
                # Ignore stray/malformed notifs whose item_idx is out of range.
                if not 0 <= item_idx < len(ps.items):
                    continue
                item = ps.items[item_idx]
                if item.embedding_ready:
                    # Idempotent: duplicate notification from a re-dispatched (or
                    # zombie) write. The emit guard (``emitted_final``)
                    # prevents a second EMB_READY event.
                    continue
                item.embedding_ready = True

    # ------------------------------------------------------------------
    # Poll: admit meta-complete seqs; emit ready embeddings; reap done ones
    # ------------------------------------------------------------------
    def _check_watchdog(self, events: DisaggEvents) -> None:
        """Re-dispatch in-flight items whose encoder failed, left or stalled.

        Triggers: the item's encoder left the pool (orphaned,
        ``encoder_identity is None``), reported a failure, or no progress
        landed within ``redispatch_timeout_s``. A timeout only moves the item
        to *another* replica: with no alternative the encoder is merely busy
        (its discovery lease says it is alive), so the timer restarts and no
        attempt is counted. Re-dispatch keeps the item's pages and avoids
        the suspect replica when another is available. Time spent waiting for
        pages does not count.

        An item that exhausts ``max_redispatch_attempts`` is *unrecoverable*: its
        whole seq is aborted so its embedding pages (and, if admitted, the
        scheduler page / SSM slot) are reclaimed instead of being leaked forever.
        The client request fails (-> retry)."""
        if not self._encoders:
            return  # nowhere to re-dispatch to; hold until a replica appears
        now = time.monotonic()
        give_up_seqs: List[int] = []
        for seq_id, ps in self._pending.items():
            for item in ps.items:
                if item.done:
                    continue
                orphaned = item.encoder_identity is None
                waiting_pages = item.meta is not None and not item.target_sent
                timed_out = (
                    not waiting_pages
                    and (now - item.dispatched_at) > self.redispatch_timeout_s
                )
                if not (orphaned or item.encoder_failed or timed_out):
                    continue
                if not (orphaned or item.encoder_failed) and not any(
                    e != item.encoder_identity for e in self._encoders
                ):
                    item.dispatched_at = now
                    continue
                if item.attempts >= self.max_redispatch_attempts:
                    if not item.gave_up:
                        item.gave_up = True
                        logger.error(
                            f"[lm-disagg {self.lm_id}] seq={seq_id} "
                            f"item={item.item_idx} unrecoverable after "
                            f"{item.attempts} dispatch attempts; aborting seq "
                            f"(reclaiming pages; request -> client retry)"
                        )
                        give_up_seqs.append(seq_id)
                    continue
                reason = (
                    "orphaned" if orphaned
                    else "encoder failed" if item.encoder_failed else "timeout"
                )
                item.encoder_failed = False
                previous = self._encoders.get(item.encoder_identity or "")
                if self._send_job(seq_id, item, avoid=item.encoder_identity):
                    if previous is not None and previous.identity != item.encoder_identity:
                        # A slow (not dead) replica must not keep writing
                        # pages the new one now owns.
                        previous.job_sock.send(
                            protocol.encode(EmbCancel(seq_id, item.item_idx))
                        )
                    logger.warning(
                        f"[lm-disagg {self.lm_id}] re-dispatched seq={seq_id} "
                        f"item={item.item_idx} ({reason}, attempt "
                        f"{item.attempts}) -> {item.encoder_identity} "
                        f"(pages kept)"
                    )
        # Reclaim outside the iteration (``_abort_pending`` mutates ``_pending``).
        # ``give_up_seqs`` is de-duped: multiple failed items in one seq abort it
        # once (the second pop is a no-op).
        for seq_id in dict.fromkeys(give_up_seqs):
            self._abort_pending(seq_id, events)

    def _abort_pending(
        self, seq_id: int, events: Optional[DisaggEvents] = None
    ) -> None:
        """Drop a pending seq, release its embedding pages, and (if it was
        already admitted) fan out a scheduler abort.

        Used by three paths: admission failure (never admitted), the watchdog
        give-up (may be admitted -> also abort in every column's scheduler), and
        an external client abort (:meth:`abort`). An *admitted* seq lives in
        every column's scheduler, so its page / SSM slot / disagg state are
        reclaimed by the fanned-out ``events.aborts`` (each rank's
        ``add_abort_ids`` -> ``model_runner.free``). Its embedding pages are
        unpinned by a later event once no encoder is writing them.
        Idempotent.
        """
        ps = self._pending.pop(seq_id, None)
        if ps is None:
            return
        if any(it.pinned or it.page_requested for it in ps.items):
            self._aborted.add(seq_id)
        if ps.admitted and events is not None:
            events.aborts.append(seq_id)
        self._try_dispatch()

    def abort(self, seq_ids) -> None:
        """Drop coordinator tracking for externally aborted seqs.

        Called on TP0 from the worker when client aborts arrive (e.g. request
        cancelled / disconnected). The scheduler-side teardown for *admitted*
        seqs is already handled by the worker's own ``add_abort_ids`` fan-out;
        this releases the embedding pages of seqs still pending here. No-op
        for unknown ids.
        """
        for seq_id in seq_ids:
            if seq_id in self._pending:
                # No events: admitted seqs are torn down in the scheduler by the
                # worker's existing abort_ids path.
                self._abort_pending(seq_id)

    def _apply_partial_notif(self, seq_id: int, item_idx: int, rows: int) -> None:
        """Rows ``[0, rows)`` of a segment-streamed item have landed."""
        ps = self._pending.get(seq_id) or self._writing.get(seq_id)
        if ps is None or not 0 <= item_idx < len(ps.items):
            return
        item = ps.items[item_idx]
        if item.embedding_ready or rows <= item.ready_rows:
            return
        item.ready_rows = rows
        # Progress counts as liveness for the re-dispatch watchdog: a long
        # video streams for longer than ``redispatch_timeout_s`` in total.
        item.dispatched_at = time.monotonic()

    def poll(self) -> DisaggEvents:
        """Drive the control plane one step; return this iteration's events."""
        events = DisaggEvents()
        self._polls += 1
        self._drain_discovery()
        self._try_dispatch()
        self._drain_meta()
        self._drain_notifs()
        self._check_watchdog(events)
        for seq_id in dict.fromkeys(self._too_large):
            self._abort_pending(seq_id, events)
        self._too_large = []
        self._unpin_settled(events)
        events.refetch, self._refetched = self._refetched, []
        self._request_pages(events)
        self._send_targets()

        freed_any = False
        for seq_id, ps in list(self._pending.items()):
            admit_ready = ps.meta_complete and ps.pages_complete and (
                self.overlap or ps.all_embeddings_ready
            )
            if not ps.admitted and admit_ready:
                _arrived = sum(1 for it in ps.items if it.embedding_ready)
                logger.debug(
                    f"[lm-disagg {self.lm_id}] admit seq={seq_id} "
                    f"(meta complete for {ps.num_items} items; "
                    f"embeddings arrived {_arrived}/{ps.num_items} at admit; "
                    f"overlap={'on' if self.overlap else 'off'})"
                )
                try:
                    self._admit_meta_complete(ps, events)  # sets ps.admitted
                except Exception:
                    # A single malformed seq must never take down the PP0 poll
                    # loop (and with it every other in-flight request). Log,
                    # reclaim its resources, and let the client time out/retry.
                    logger.exception(
                        f"[lm-disagg {self.lm_id}] admit failed for seq={seq_id} "
                        f"(n_sentinels={ps.n_sentinels}, items={len(ps.items)}, "
                        f"skeleton_len={len(ps.seq.token_ids)}); aborting seq"
                    )
                    self._abort_pending(seq_id, events)
                    continue
            if ps.admitted:
                # Emit EMB_READY for items whose write has landed but whose event
                # hasn't been generated yet (covers both notif-arrival and the
                # overlap-off case where all embeddings landed before admit).
                self._emit_ready(ps, events)
            if ps.admitted and all(it.emitted_final for it in ps.items):
                # All embeddings landed; the seq now lives in the scheduler /
                # model runner of every column (its pages in ``_writing``
                # until unpinned).
                logger.debug(
                    f"[lm-disagg {self.lm_id}] seq={seq_id} all {ps.num_items} "
                    f"embeddings emitted"
                )
                self._done[seq_id] = self._pending.pop(seq_id)
                freed_any = True
        if events.admits or freed_any:
            # Finished items may unblock queued dispatches.
            self._try_dispatch()
        return events

    def _emit_ready(self, ps: _PendingSeq, events: DisaggEvents) -> None:
        """Emit EMB_READY events for newly-landed item embeddings (gate B)."""
        for it in ps.items:
            if it.emitted_final:
                continue
            n = it.meta.num_tokens
            upto = n if it.embedding_ready else min(it.ready_rows, n)
            if upto <= it.emitted_rows:
                continue
            final = it.embedding_ready
            events.emb_ready.append((ps.seq.seq_id, it.item_idx, it.emitted_rows, upto, final))
            it.emitted_rows = upto
            if final:
                it.emitted_final = True

    # ------------------------------------------------------------------
    # Admit: build expanded token-ids + grids + DisaggSeqState (== monolith)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def _admit_meta_complete(self, ps: _PendingSeq, events: DisaggEvents) -> None:
        seq = ps.seq
        items = ps.items  # token order

        # 1) Expand skeleton sentinels -> num_tokens placeholder ids, recording
        #    each item's [start, end) span in the expanded sequence.
        skeleton = seq.token_ids
        expanded: List[int] = []
        token_span: Dict[int, tuple] = {}
        item_cursor = 0
        for tid in skeleton:
            if tid == self.image_token_id or tid == self.video_token_id:
                n = items[item_cursor].meta.num_tokens
                start = len(expanded)
                expanded.extend([tid] * n)
                token_span[item_cursor] = (start, start + n)
                item_cursor += 1
            else:
                expanded.append(tid)
        assert item_cursor == len(items), (
            f"skeleton had {item_cursor} sentinels != {len(items)} items"
        )
        # The frontend only knew the skeleton length. Re-resolve omitted
        # budgets, and reject explicit budgets that no longer fit, before
        # admitting the expanded vision prompt to the scheduler.
        seq.output_len = resolve_output_len(
            len(expanded), seq.requested_output_len, seq.model_max_length
        )

        # 2) Group items into (image-then-video) order = embed_multimodal order.
        img = [it for it in items if it.modality == "image"]
        vid = [it for it in items if it.modality == "video"]
        ordered = img + vid

        # 3) Grids (CPU long tensors) for m-rope, in image/video groups.
        def _grid_tensor(group: List[_PendingItem]) -> Optional[torch.Tensor]:
            if not group:
                return None
            return torch.tensor(
                [list(it.meta.grid_thw) for it in group],
                dtype=torch.long,
                device="cpu",
            )

        image_grid_thw = _grid_tensor(img)
        video_grid_thw = _grid_tensor(vid)

        # 4) is_multimodal mask + content-hash splice (== monolith hash_token_ids).
        input_ids_cpu = torch.tensor(expanded, device="cpu")
        placeholder = torch.tensor(
            self.mr.model.get_mm_placeholder_token_ids(), device="cpu"
        )
        is_multimodal_cpu = torch.isin(input_ids_cpu, placeholder)
        item_hashes = [it.meta.content_hash for it in ordered]
        seq.hash_token_ids = ModelRunner._splice_mm_pad_ids(
            expanded, is_multimodal_cpu, item_hashes
        )

        # 6) Rewrite the seq into a fully-formed prefill request (positions
        #    fixed); embeddings are NOT on the seq -- they live in the model
        #    runner's disagg_embeds (immune to chunked-prefill deepcopy).
        seq.token_ids = expanded
        # VL placeholder expansion redefines the *original* prompt, so reset
        # both the raw length and the dynamic prefill boundary together.
        seq.raw_prompt_len = len(expanded)
        seq.prompt_len = len(expanded)
        # The core caches each item's rows by content.
        seq._media = remote_media(
            is_multimodal_cpu, [token_span[i] for i in range(len(items))],
            [it.meta.content_hash for it in items])
        # 7) The rotary segment table, now that every grid is known; the core
        #    receives its offset at admission.
        if self.mr.uses_mrope:
            self.mr._mm_set_mrope(seq, image_grid_thw, video_grid_thw)

        # 7) Build the gate state (prompt order). Emit an ADMIT event; every
        #    column registers its own copy + adds the seq to its scheduler (the
        #    broadcast pickles a fresh state per rank).
        prompt_len = len(expanded)
        state = DisaggSeqState(
            num_items=len(items),
            item_span=[token_span[i] for i in range(len(items))],
            item_modality=[it.modality for it in items],
            item_ready=[False] * len(items),
            item_rows=[0] * len(items),
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            input_ids_cpu=input_ids_cpu,
            is_multimodal_cpu=is_multimodal_cpu,
            prompt_len=prompt_len,
        )

        # 8) Mark admitted *before* emitting ready so the emit path runs for
        #    embeddings that landed before admission -- critical when admission
        #    waits for all embeddings (overlap off), where no further notif would
        #    re-trigger the emit.
        ps.admitted = True
        events.admits.append((seq, state))
