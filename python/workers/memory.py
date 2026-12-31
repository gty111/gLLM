"""Sleep mode's commands on a worker: release and restore its GPU memory."""

import json
import time

import torch
import torch.distributed as dist
from logger import logger

from gllm.distributed.parallel_state import (
    get_pp_group,
    get_pp_size,
    get_tp_group,
    get_tp_size,
    is_first_pp_rank,
)
from gllm.runtime import sleep_mode


class MemoryCommands:
    """``core`` is the first stage's engine core (``None`` on later ones),
    ``receiver`` the rank's encoder receiver
    (:class:`~gllm.disagg.lm_manager.EmbeddingReceiver`), if it has one."""

    def __init__(self, core, receiver):
        self._core = core
        self._receiver = receiver

    def run(self, name: str, tags) -> str:
        """Run ``sleep`` or ``wake_up`` for ``tags`` on every rank of the
        replica, with nothing in flight; returns the acknowledgement as
        JSON."""
        ack = self._run(name, tuple(tags))
        self._sync(ack)
        return json.dumps(ack)

    def _run(self, name: str, tags) -> dict:
        """Release (sleep) or restore (wake) this rank's tagged GPU memory."""
        ack = {"cmd": name, "ok": True}
        if not sleep_mode.sleep_mode_enabled():
            return {"cmd": name, "ok": False, "error": "sleep mode is disabled (--no-sleep-mode)"}
        allocator = sleep_mode.SleepAllocator.get()
        start = time.perf_counter()
        free_before = torch.cuda.mem_get_info()[0]
        nbytes = {}
        try:
            if name == "sleep":
                nbytes = self._release(allocator, tags)
            else:
                nbytes = allocator.wake_up(tags)
        except Exception as e:  # reported to the HTTP caller
            logger.exception("Sleep mode %s failed", name)
            ack.update(ok=False, error=f"{type(e).__name__}: {e}")
        # Outside the try: a collective every PP0 rank must join, whether or
        # not its own wake succeeded. Keyed on the requested tags (the same on
        # every rank) and idempotent, so a retried wake also repairs a
        # registration that failed last time.
        if name == "wake_up" and sleep_mode.KV_CACHE_TAG in tags and self._receiver is not None:
            try:
                self._receiver.restore()
            except Exception as e:
                logger.exception("Sleep mode wake_up: NIXL re-registration failed")
                if ack["ok"]:
                    ack.update(ok=False, error=f"{type(e).__name__}: {e}")
        if ack["ok"]:
            elapsed = time.perf_counter() - start
            free, total = torch.cuda.mem_get_info()
            released = sum(nbytes.values())
            if name == "sleep" and free - free_before < 0.9 * released:
                logger.warning(
                    "Sleep mode released %.2f GiB but device free memory rose by "
                    "only %.2f GiB: something else still references it",
                    released / (1 << 30),
                    (free - free_before) / (1 << 30),
                )
            logger.info(
                "Sleep mode %s %s: %.2f GiB in %.2fs (device free %.2f / %.2f GiB)",
                name,
                ",".join(sorted(nbytes)) or "-",
                sum(nbytes.values()) / (1 << 30),
                elapsed,
                free / (1 << 30),
                total / (1 << 30),
            )
            ack.update(bytes=nbytes, seconds=elapsed)
        return ack

    def _release(self, allocator, tags) -> dict:
        """Release this rank's memory for ``tags``; returns bytes per tag."""
        kv = sleep_mode.KV_CACHE_TAG
        drops_cache = kv in tags and not allocator.is_sleeping(kv)
        # The first stage's core owns the prefix index for every stage.
        if drops_cache and self._core is not None:
            # The arena contents are discarded: no prefix or media may hit them.
            dropped = self._core.drop_cached_contents()
            if dropped:
                logger.info("Sleep mode: dropped %d cached prefix/media slots", dropped)
        # Fail on host memory before anything below changes state.
        allocator.prepare_sleep(tags)
        if drops_cache and self._receiver is not None:
            self._receiver.release_arena()
        # The default pool's cached blocks (activations) stay reserved, so a
        # forward after wake cannot fail on memory taken while asleep.
        return allocator.sleep(tags)

    def _sync(self, ack: dict) -> None:
        """Wait until every rank of this replica finished; fold into ``ack``.

        Each rank releases its own memory, but only the column driver acks,
        so the ack must not go out before PP followers and TP peers are done.
        PP ranks reduce over their PP column first, then the PP=0 ranks over
        their TP group; the driver then holds the replica-wide failure count
        and byte totals. No cross-replica collective: DP replicas ack
        independently.
        """
        nbytes = ack.get("bytes", {})
        stats = torch.tensor(
            [0 if ack["ok"] else 1] + [nbytes.get(t, 0) for t in sleep_mode.ALL_TAGS],
            dtype=torch.int64,
            device="cuda",
        )
        if get_pp_size() > 1:
            dist.all_reduce(stats, group=get_pp_group())
        if is_first_pp_rank() and get_tp_size() > 1:
            dist.all_reduce(stats, group=get_tp_group())
        failures, *totals = stats.tolist()
        if failures and ack["ok"]:
            ack.update(ok=False, error=f"{failures} worker rank(s) failed; see worker logs")
        if ack["ok"]:
            ack["bytes"] = {
                t: b for t, b in zip(sleep_mode.ALL_TAGS, totals) if t in nbytes
            }
