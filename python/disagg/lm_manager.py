"""LM-side encoder disaggregation: a rank's receiver and the control plane.

The control plane (``gllm._worker.DisaggControl``, rust/disagg) runs on the
driver of the first pipeline stage only: encoder discovery, the job and meta
channels, dispatch, slot claims, readiness and the re-dispatch watchdog. The
worker loop polls it once per iteration and fans its decisions out with the
input, so every TP rank applies the same ones in the same iteration.

This module does what needs Python: every first-stage TP rank registers its
cache arena with NIXL (:class:`DisaggReceiver`). The encoder writes the full
embedding into the same pages of every rank's arena, then notifies the driver
once, so a notification means every rank's write landed; prefill reads the
rows in place. The only change against serving with a local vision tower is
when prefill may advance, not what is computed.
"""

from __future__ import annotations

import os
from typing import List, Optional

import torch
import torch.distributed as dist
from logger import logger

from gllm.distributed.parallel_state import get_tp_group, get_tp_rank, get_tp_size
from gllm.multimodal.common import processor_config_hash
from gllm.runtime import sleep_mode
from gllm.runtime.model_runner import ModelRunner
from gllm.transfer.nixl_transfer import NixlEndpoint, RemoteRegion


# Largest share of the cache arena that embedding pages may hold.
MM_PAGE_FRACTION = 0.25


class DisaggReceiver:
    """Per-PP0-TP-rank NIXL receive endpoint over the model cache arena.

    One per LM TP rank. Registers an ``mm_embed`` page type in this rank's
    cache arena and the whole arena with NIXL (once); the encoder multi-writes
    each item's rows straight into the pages the control plane claimed, at the
    same page ids on every rank. Only TP0 receives the completion notification
    (for the control plane). Prefill reads the rows in place.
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

        self.feat_dim = self.mr.media.row_width()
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
        cache = self.mr.media.attach_arena()
        self.rows_per_page = self.mr.media.rows_per_slot
        self.page_stride = cache.slot_bytes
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

    # What the control plane needs of the driver's agent.

    def connect(self, nixl_meta: bytes) -> str:
        return self.nixl.connect(nixl_meta)

    def disconnect(self, agent: str) -> None:
        self.nixl.disconnect(agent)

    def notifications(self) -> List[bytes]:
        return [msg for msgs in self.nixl.poll_notifs().values() for msg in msgs]

    def fence(self) -> torch.cuda.Event:
        """An event behind the forward stream's work so far."""
        event = torch.cuda.Event()
        event.record(self.mr.forward_stream)
        return event

    def handshake(self) -> dict:
        """Per-rank NIXL handshake info gathered to TP0 during setup."""
        return {
            "agent_name": self.nixl.name,
            "nixl_meta": self.nixl.local_meta(),
            "region": self.arena_region,
        }


def _ranks(rank_handshakes: List[dict]) -> dict:
    regions: List[RemoteRegion] = [h["region"] for h in rank_handshakes]
    return dict(
        agent_names=[h["agent_name"] for h in rank_handshakes],
        metas=[bytes(h["nixl_meta"]) for h in rank_handshakes],
        regions=[(r.agent_name, r.base_addr, r.length, r.dev_id) for r in regions],
    )


def start_control_plane(mr: ModelRunner, recv: DisaggReceiver, rank_handshakes: List[dict],
                        lm_id: str):
    """Publish this LM, whose TP ranks sent ``rank_handshakes``, and watch
    the encoders in the background: text requests serve at once, requests
    with media queue until an encoder connects."""
    from gllm._worker import DisaggControl, resolve_advertise_host

    engine, config = mr.config, mr.model.config
    # Models with one placeholder for every medium (Kimi-K2.5) name it
    # ``media_placeholder_token_id``.
    shared = getattr(config, "media_placeholder_token_id", None)
    # Embedding pages may take at most this share of the arena, so requests
    # waiting on their encoders cannot starve running ones' KV cache.
    max_mm_pages = max(1, int(recv.num_pages * MM_PAGE_FRACTION))
    ctl = DisaggControl(
        recv,
        lm_id=lm_id,
        discovery_endpoint=engine.discovery_endpoint,
        advertise_host=resolve_advertise_host(engine.nixl_advertise_host, engine.discovery_endpoint),
        meta_bind=f"tcp://0.0.0.0:{engine.meta_port}",
        processor_config_hash=processor_config_hash(engine.model_path),
        feat_dim=recv.feat_dim,
        image_token_id=int(getattr(config, "image_token_id", None) or shared),
        video_token_id=int(getattr(config, "video_token_id", None) or shared),
        max_mm_pages=max_mm_pages,
        rows_per_page=recv.rows_per_page,
        page_stride=recv.page_stride,
        # When on, a request is admitted once all its metas arrived and
        # prefill advances item by item as rows land; off (default),
        # admission waits for every embedding, so the prompt prefills in one
        # chunk as with a local vision tower.
        overlap=os.environ.get("GLLM_DISAGG_OVERLAP", "0") != "0",
        # An in-flight item whose encoder went silent or left is dispatched
        # again, at most this many times.
        redispatch_timeout_s=float(os.environ.get("GLLM_DISAGG_REDISPATCH_TIMEOUT_S", "20.0")),
        max_attempts=int(os.environ.get("GLLM_DISAGG_MAX_REDISPATCH", "5")),
        mrope=mr.media.mrope_spec(),
        **_ranks(rank_handshakes),
    )
    logger.info(
        f"[lm-disagg {lm_id}] control plane up: meta intake at {ctl.meta_addr}; "
        f"{len(rank_handshakes)} TP rank arena(s), <= {max_mm_pages} embedding pages; "
        f"watching encoders via {engine.discovery_endpoint}"
    )
    return ctl


def republish(ctl, rank_handshakes: List[dict]) -> None:
    """Advertise new per-rank NIXL metadata (the arena was registered again on
    wake). Encoders see an update and reconnect; one that writes before that
    fails, reconnects from discovery and retries."""
    ctl.republish(**_ranks(rank_handshakes))


class EmbeddingReceiver:
    """Encoder disaggregation on one TP rank of the first stage: its receiver
    and, on TP rank 0, the control plane.

    TP>1 is supported natively: the encoder multi-writes the full embedding
    into every rank's arena, and the worker loop fans the control plane's
    decisions out with the input.
    """

    LM_ID = "lm0"

    def __init__(self, mr: ModelRunner, nixl_backend: str):
        if sleep_mode.sleep_mode_enabled():
            # UCX's registration cache keeps GPU-direct RDMA registrations --
            # and the GPU pages they pin -- alive after NIXL deregisters the
            # arena, so sleeping could not return the arena to the device.
            # The LM registers the arena once, explicitly, and is only ever a
            # write target, so the cache buys nothing here. Read at UCX init.
            os.environ.setdefault("UCX_RCACHE_ENABLE", "n")
            if os.environ["UCX_RCACHE_ENABLE"].lower() not in ("n", "no", "0", "off"):
                logger.warning(
                    "UCX_RCACHE_ENABLE=%s: sleeping kv_cache may not free the "
                    "arena's GPU memory under encoder disaggregation",
                    os.environ["UCX_RCACHE_ENABLE"],
                )
        self._recv = DisaggReceiver(
            mr, lm_id=self.LM_ID, tp_rank=get_tp_rank(), nixl_backend=nixl_backend)
        self._recv.setup()
        # The control plane packs every rank's arena region into each encoder
        # job and publishes all agents' metadata to discovery.
        handshakes = self._gather(self._recv.handshake())
        self.control_plane = None
        if get_tp_rank() == 0:
            self.control_plane = start_control_plane(mr, self._recv, handshakes, self.LM_ID)

    @staticmethod
    def _gather(handshake) -> List[Optional[dict]]:
        """Every TP rank's ``handshake``, in rank order."""
        if get_tp_size() == 1:
            return [handshake]
        gathered: List[Optional[dict]] = [None] * get_tp_size()
        dist.all_gather_object(gathered, handshake, group=get_tp_group())
        return gathered

    def release_arena(self) -> None:
        self._recv.release_arena()

    def restore(self) -> None:
        """Re-register the woken arena with NIXL and republish.

        Collective over the TP group, like the setup handshake: every rank
        joins the gather, also when its own wake or registration failed.
        """
        handshake = None
        if not sleep_mode.SleepAllocator.get().is_sleeping(sleep_mode.KV_CACHE_TAG):
            try:
                handshake = self._recv.restore_arena()
            except Exception:
                logger.exception("Re-registering the cache arena with NIXL failed")
        gathered = self._gather(handshake)
        if any(h is None for h in gathered):
            raise RuntimeError(
                "cache arena not restored on every TP rank; see worker logs"
            )
        if self.control_plane is not None:
            republish(self.control_plane, gathered)
