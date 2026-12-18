"""GPU worker of the encoder service: vision tower -> NIXL writes.

The control plane (discovery, the LM job channel, media preprocessing,
duplicate jobs) runs in the Rust ``gllm-encoder`` process, which starts this
worker and drives it over two local ZMQ sockets (msgpack arrays, tag first;
mirrored in ``rust/frontend/src/encoder/wire.rs``):

    commands  connect(identity, metas) | disconnect(identity)
              encode(job, num_tokens, grid, hash, tensors, token)
              fail(job) | target(seq, item, pages) | cancel(seq, item)
    events    ready(agent, nixl_meta, feat_dim, processor_hash, staging_rows, dtype)
              consumed(token) | done(seq, item) | failed(seq, item)

An ``encode`` command carries the vision tower's inputs as the front end
hands them to a model worker (``gllm.distributed.wire`` tensors); large ones
sit in the encoder's shared-memory arena, and ``consumed`` hands their range
back. Items then flow through :class:`gllm.engine.encoder_pipeline.EncoderPipeline`
one segment (a run of a video's temporal groups, or a whole image) at a time:

    encode:  ViT(segment) -> staging pages of send_buf (GPU thread)
    send:    nixl.write(staging pages -> LM pages) for every LM TP rank,
             then nixl.notify(TP0, "embp:seq:item:rows" ... "emb:seq:item")

All ZMQ and NIXL calls stay on the main (serve) thread.
"""

from __future__ import annotations

import os
import queue
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import msgspec
import torch
import zmq
from logger import logger

from gllm.disagg import protocol
from gllm.disagg.paging import copy_runs, num_pages, rows_per_page
from gllm.disagg.protocol import emb_fail_notif, emb_notif, emb_partial_notif
from gllm.distributed.wire import MODEL_INPUTS, decode_tensor
from gllm.engine.encoder_pipeline import (
    EncoderPipeline,
    PagedStaging,
    WorkItem,
    split_segments,
)
from gllm.runtime.vision_encoder_runner import VisionEncoderRunner
from gllm.transfer.nixl_transfer import NixlEndpoint


class EncoderWorker:
    """Runs the vision tower and the NIXL writes for one encoder replica."""

    def __init__(
        self,
        runner: VisionEncoderRunner,
        encoder_id: str,
        *,
        command_addr: str,
        event_addr: str,
        media_arena,
        processor_config_hash: str = "",
        max_vis_tokens: int = 16384,
        video_segments: int = 1,
        nixl_backend: str = "UCX",
    ):
        self.runner = runner
        self.encoder_id = encoder_id
        self.command_addr = command_addr
        self.event_addr = event_addr
        self.media_arena = media_arena
        self.processor_config_hash = processor_config_hash
        self.max_vis_tokens = max_vis_tokens
        self.video_segments = video_segments
        self.nixl_backend = nixl_backend

        vc = runner.model_loader.config.vision_config
        self.feat_dim = int(
            vc.out_hidden_size * (1 + len(getattr(vc, "deepstack_visual_indexes", [])))
        )

        self.cmd_sock: Optional[zmq.Socket] = None  # PULL: commands in
        self.evt_sock: Optional[zmq.Socket] = None  # PUSH: events out
        self.nixl: Optional[NixlEndpoint] = None
        self.staging: Optional[PagedStaging] = None
        self.send_reg = None
        # LM arena pages per (seq_id, item_idx), from target commands.
        self._targets: "OrderedDict[Tuple[int, int], List[int]]" = OrderedDict()
        # Items in progress.
        self._active: Dict[Tuple[int, int], object] = {}
        # Arena tokens whose pixels the GPU thread has read.
        self._consumed: "queue.Queue[int]" = queue.Queue()
        # The LM's NIXL agents, rank order (index 0 == TP0), and their metas
        # for a re-handshake.
        self.lm_identity: Optional[str] = None
        self.lm_agent_names: List[str] = []
        self.lm_metas: List[bytes] = []
        # NIXL write resilience: retry a failed write with a re-handshake
        # before giving up, so a transient transport hiccup (e.g. mid-wireup
        # REMOTE_DISCONNECT) does not kill the whole replica.
        self.write_max_attempts = 3
        # Staged rows wait this long for the LM's page target.
        self.target_timeout_s = 120.0
        # Posting a write returns at once when the transport writes GPU memory
        # directly; a slow post means UCX copies the rows itself (e.g. RMA
        # emulated over tcp), which costs ~0.5 s per 150 MB.
        self.slow_post_s = 0.05
        self.warned_slow_post = False

    # ------------------------------------------------------------------
    def setup(self) -> None:
        ctx = zmq.Context.instance()
        self.cmd_sock = ctx.socket(zmq.PULL)
        self.cmd_sock.connect(self.command_addr)
        self.evt_sock = ctx.socket(zmq.PUSH)
        self.evt_sock.connect(self.event_addr)

        # NIXL endpoint: persistent registered send buffer (encoder GPU),
        # paged into ~1 MiB staging pages.
        self.nixl = NixlEndpoint(
            name=f"encoder-{self.encoder_id}", backends=(self.nixl_backend,)
        )
        dtype = self.runner.dtype
        per_page = rows_per_page(1 << 20, self.feat_dim, dtype)
        pages = num_pages(self.max_vis_tokens, per_page)
        row_bytes = self.feat_dim * torch.empty((), dtype=dtype).element_size()
        send_buf = torch.empty(pages * per_page * row_bytes, dtype=torch.uint8, device="cuda")
        self.staging = PagedStaging(send_buf, dtype, self.feat_dim, per_page)
        self.send_reg = self.nixl.register(send_buf)
        self._event(
            "ready", self.nixl.name, self.nixl.local_meta(), self.feat_dim,
            self.processor_config_hash, self.staging.capacity,
            str(dtype).removeprefix("torch."),
        )

    def _event(self, *fields) -> None:
        self.evt_sock.send(msgspec.msgpack.encode(list(fields)))

    # ------------------------------------------------------------------
    def _connect_lm(self, identity: str, metas: List[bytes]) -> None:
        if self.lm_identity is not None:
            self._disconnect_lm(self.lm_identity, keep_quiet=True)
        self.lm_identity = identity
        self.lm_metas = list(metas)
        # Connect to every LM TP rank's NIXL agent (rank order); the embedding
        # is multi-written into all of them, in the region order of each job.
        self.lm_agent_names = [self.nixl.connect(meta) for meta in self.lm_metas]
        logger.info(
            f"[encoder {self.encoder_id}] connected to LM {identity} "
            f"agents={self.lm_agent_names} (tp={len(self.lm_agent_names)})"
        )

    def _disconnect_lm(self, identity: str, *, keep_quiet: bool = False) -> None:
        if self.lm_identity != identity:
            return
        for name in self.lm_agent_names:
            self.nixl.disconnect(name)
        if not keep_quiet:
            logger.info(f"[encoder {self.encoder_id}] LM {identity} left; idle")
        self.lm_identity = None
        self.lm_agent_names = []

    def _reconnect_lm(self) -> None:
        """Drop + re-add the LM remote agents to rebuild a stale UCX endpoint."""
        if self.lm_identity is None:
            return
        ident, metas = self.lm_identity, self.lm_metas
        try:
            self._disconnect_lm(ident, keep_quiet=True)
        except Exception:
            pass
        self._connect_lm(ident, metas)

    # ------------------------------------------------------------------
    def _encode_item(self, cmd: list) -> WorkItem:
        """A work item for an item the encoder preprocessed."""
        _, raw, num_tokens, _grid, chash, tensors, token = cmd
        job = protocol.decode_job(raw)
        w = WorkItem(order=0, job=job, num_tokens=num_tokens, chash=chash,
                     t_arrive=time.monotonic())
        cached = self.runner.mm_embed_cache.get(chash)
        if cached is not None:
            w.cached = cached[0]
            w.seg_rows = [(0, num_tokens)]
            self._consumed.put(token)
        else:
            w.on_consumed = lambda: self._consumed.put(token)
            mm_input = {
                t[0]: decode_tensor(t, self.media_arena)
                for t in tensors if t[0] in MODEL_INPUTS
            }
            w.segments, w.seg_rows = split_segments(
                mm_input, self.runner.spatial_merge_size,
                self.video_segments if job.modality == "video" else 1,
                self.staging.capacity,
            )
            if w.seg_rows[-1][1] != num_tokens:
                raise ValueError(f"{w.seg_rows[-1][1]} rows for {num_tokens} tokens")
        w.seg_done = [False] * w.num_segments
        return w

    def _recv_commands(self, pipe: EncoderPipeline) -> None:
        """Apply every queued command."""
        while True:
            try:
                raw = self.cmd_sock.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                return
            cmd = msgspec.msgpack.decode(raw)
            kind = cmd[0]
            if kind == "target":
                _, seq_id, item_idx, pages = cmd
                self._targets[(seq_id, item_idx)] = pages
                # Targets of items this replica never finishes (dropped jobs,
                # re-dispatch elsewhere) must not accumulate.
                while len(self._targets) > 4096:
                    self._targets.popitem(last=False)
            elif kind == "cancel":
                key = (cmd[1], cmd[2])
                self._targets.pop(key, None)
                w = self._active.pop(key, None)
                if w is not None:
                    w.failed = True  # drops its staged / queued segments
            elif kind == "encode":
                try:
                    w = self._encode_item(cmd)
                except Exception as e:
                    job = protocol.decode_job(cmd[1])
                    logger.error(
                        f"[encoder {self.encoder_id}] job seq={job.seq_id} "
                        f"item={job.item_idx} dropped: {type(e).__name__}: {e}"
                    )
                    self._consumed.put(cmd[6])
                    self._report_failure(job)
                    continue
                w.order = pipe.next_order()
                self._active[(w.job.seq_id, w.job.item_idx)] = w
                pipe.start(w)
            elif kind == "fail":
                self._report_failure(protocol.decode_job(cmd[1]), tell_encoder=False)
            elif kind == "connect":
                self._connect_lm(cmd[1], cmd[2])
            elif kind == "disconnect":
                self._disconnect_lm(cmd[1])
            else:
                logger.error(f"[encoder {self.encoder_id}] unknown command {kind!r}")

    def serve_forever(self) -> None:
        """Main loop of the pipelined worker: commands, events and every NIXL
        operation stay on this thread; the ViT runs on the
        :class:`EncoderPipeline` thread, overlapped with the transfers."""
        pipe = EncoderPipeline(self.runner, self.staging)
        poller = zmq.Poller()
        poller.register(self.cmd_sock, zmq.POLLIN)
        waiting: List[dict] = []  # staged, LM pages not known yet
        inflight: List[dict] = []
        logger.info(f"[encoder {self.encoder_id}] serving jobs")
        while True:
            timeout_ms = 1 if (inflight or waiting or pipe.busy) else 50
            socks = dict(poller.poll(timeout=timeout_ms))
            if self.cmd_sock in socks:
                self._recv_commands(pipe)
            while not self._consumed.empty():
                self._event("consumed", self._consumed.get_nowait())

            while not pipe.failed.empty():
                w = pipe.failed.get_nowait()
                if self._active.get((w.job.seq_id, w.job.item_idx)) is w:
                    self._forget(w)
                    self._report_failure(w.job)

            for w, seg, pages, rows in pipe.poll_staged():
                waiting.append({"w": w, "seg": seg, "pages": pages, "rows": rows,
                                "attempt": 0, "since": time.monotonic()})
            still_waiting: List[dict] = []
            for t in waiting:
                w = t["w"]
                if w.failed:
                    self.staging.free(t["pages"])
                    continue
                t["dst"] = self._targets.get((w.job.seq_id, w.job.item_idx))
                if t["dst"] is None:
                    if time.monotonic() - t["since"] > self.target_timeout_s:
                        # The LM dropped the request (or is starved for pages):
                        # free the staging pages; its watchdog re-dispatches.
                        logger.warning(
                            f"[encoder {self.encoder_id}] job seq={w.job.seq_id} "
                            f"item={w.job.item_idx}: no LM pages after "
                            f"{self.target_timeout_s:.0f}s; dropped"
                        )
                        w.failed = True
                        self.staging.free(t["pages"])
                        self._forget(w)
                        self._report_failure(w.job)
                        continue
                    still_waiting.append(t)
                elif self._post_segment(t):
                    inflight.append(t)
                else:
                    self._abandon(t)
            waiting = still_waiting

            still: List[dict] = []
            for t in inflight:
                try:
                    done = all(self.nixl.is_done(h) for h in t["handles"])
                except Exception as e:
                    self._release_handles(t)
                    logger.warning(
                        f"[encoder {self.encoder_id}] NIXL write seq="
                        f"{t['w'].job.seq_id} seg={t['seg']} failed: {e}"
                    )
                    self._reconnect_lm()
                    if self._post_segment(t):
                        still.append(t)
                    else:
                        self._abandon(t)
                    continue
                if not done:
                    still.append(t)
                    continue
                self._release_handles(t)
                w = t["w"]
                pipe.segment_written(w, t["seg"], t["pages"])
                self._notify_progress(w)
            inflight = still

    def _write_descs(self, t: dict) -> Tuple[list, Dict[str, list]]:
        """Paired (addr, nbytes, dev) pieces from the segment's staging pages
        to its rows in every LM TP rank's arena pages, merged where both sides
        are contiguous."""
        w, seg = t["w"], t["seg"]
        job = w.job
        lo, hi = w.seg_rows[seg]
        st = self.staging
        rb = st.row_bytes
        runs = copy_runs(
            t["pages"], st.rows_per_page, 0, t["dst"], job.dst_rows_per_page, lo, hi - lo
        )
        src_base, src_dev = self.send_reg.base_addr, self.send_reg.dev_id
        local: list = []
        remote: Dict[str, list] = {r.agent_name: [] for r in job.dst_regions}

        for sp, so, dp, do, n in runs:
            src = src_base + (sp * st.rows_per_page + so) * rb
            dst = {
                r.agent_name: r.base_addr + dp * job.dst_page_stride + do * rb
                for r in job.dst_regions
            }
            # Merge with the previous run when adjacent on every side.
            if local and local[-1][0] + local[-1][1] == src and all(
                remote[a][-1][0] + remote[a][-1][1] == dst[a] for a in remote
            ):
                local[-1] = (local[-1][0], local[-1][1] + n * rb, src_dev)
                for r in job.dst_regions:
                    last = remote[r.agent_name][-1]
                    remote[r.agent_name][-1] = (last[0], last[1] + n * rb, last[2])
            else:
                local.append((src, n * rb, src_dev))
                for r in job.dst_regions:
                    remote[r.agent_name].append((dst[r.agent_name], n * rb, r.dev_id))
        return local, remote

    def _post_segment(self, t: dict) -> bool:
        """Post the NIXL writes of one staged segment into every LM TP rank's
        pages for rows ``seg_rows[seg]``. False after ``write_max_attempts``."""
        w, seg = t["w"], t["seg"]
        local, remote = self._write_descs(t)
        while t["attempt"] < self.write_max_attempts:
            t["attempt"] += 1
            try:
                start = time.monotonic()
                t["handles"] = [
                    self.nixl.write_descs(local, pieces, agent)
                    for agent, pieces in remote.items()
                ]
                self._check_post_time(time.monotonic() - start, sum(p[1] for p in local))
                return True
            except Exception as e:
                logger.warning(
                    f"[encoder {self.encoder_id}] NIXL post seq={w.job.seq_id} "
                    f"seg={seg} attempt {t['attempt']}/{self.write_max_attempts}: {e}"
                )
                time.sleep(0.1 * t["attempt"])
                self._reconnect_lm()
        return False

    def _check_post_time(self, seconds: float, nbytes: int) -> None:
        if seconds < self.slow_post_s or self.warned_slow_post:
            return
        self.warned_slow_post = True
        logger.warning(
            f"[encoder {self.encoder_id}] posting a {nbytes / 2**20:.0f} MiB NIXL "
            f"write took {seconds * 1000:.0f} ms: UCX is copying the rows instead "
            "of writing GPU memory directly. Include rc (or another GPU-direct "
            f"transport) in UCX_TLS (now {os.environ.get('UCX_TLS', 'unset')!r})."
        )

    def _release_handles(self, t: dict) -> None:
        for h in t.get("handles", []):
            self.nixl.release(h)
        t["handles"] = []

    def _report_failure(self, job, *, tell_encoder: bool = True) -> None:
        """Tell LM TP0 to re-dispatch now instead of waiting for a timeout,
        and (unless it asked) the encoder that the item is over."""
        if tell_encoder:
            self._event("failed", job.seq_id, job.item_idx)
        target = job.lm_agent_names[0] if job.lm_agent_names else job.dst_regions[0].agent_name
        try:
            self.nixl.notify(target, emb_fail_notif(job.seq_id, job.item_idx))
        except Exception as e:
            logger.warning(f"[encoder {self.encoder_id}] failure notif lost: {e}")

    def _forget(self, w) -> None:
        """Stop tracking a failed item so a re-dispatched job runs again."""
        key = (w.job.seq_id, w.job.item_idx)
        if self._active.get(key) is w:
            del self._active[key]
            self._targets.pop(key, None)

    def _abandon(self, t: dict) -> None:
        w = t["w"]
        self.staging.free(t["pages"])
        if not w.failed:
            w.failed = True
            self._forget(w)
            self._report_failure(w.job)
            logger.error(
                f"[encoder {self.encoder_id}] job seq={w.job.seq_id} "
                f"item={w.job.item_idx} dropped: NIXL write failed; LM will "
                "re-dispatch"
            )

    def _notify_progress(self, w) -> None:
        """Announce the item's landed rows to LM TP0 as a growing prefix."""
        rows = w.done_prefix_rows()
        if rows <= w.notified_rows or w.failed:
            return
        job = w.job
        target = job.lm_agent_names[0] if job.lm_agent_names else job.dst_regions[0].agent_name
        if rows == w.num_tokens:
            msg = emb_notif(job.seq_id, job.item_idx)
            key = (job.seq_id, job.item_idx)
            self._targets.pop(key, None)
            self._active.pop(key, None)
        else:
            msg = emb_partial_notif(job.seq_id, job.item_idx, rows)
        self.nixl.notify(target, msg)
        w.notified_rows = rows
        if rows == w.num_tokens:
            self._event("done", job.seq_id, job.item_idx)
