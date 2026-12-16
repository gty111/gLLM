"""One engine-core step as the runner reads it.

The core hands each step over as the little-endian ``int64`` words of
``BatchPlan::encode`` (``rust/engine_core/src/plan.rs``): a header, a device
section the runner uploads in one copy, and a host section. :class:`Plan`
wraps those words without copying; indexing it by a field name returns that
field as a Python list.
"""

from typing import NamedTuple, Optional

import numpy as np
import torch

HEADER = 22
VERSION = 16
ROW_W = 8

# Header word of each count.
(_VERSION, _STEP, _NUM_DECODE, _WIDTH, _CHAIN, _ROWS, _TOKENS, _STAGED, _IDS,
 _WRITES, _ADMITTED, _STATE_OPS, _SNAPSHOT, _RELEASED, _TABLE_ROWS, _STATE_WIDTH,
 _MM_ALLOC, _MM_ROWS, _MM_ZERO, _MM_POS, _MM_DEV, _MEDIA_ROWS) = range(HEADER)


# Media-row flags and mask bytes (``BatchPlan::mm``).
MM_WAITING, MM_MISSING, MM_STRAY, MM_MTP = 1, 2, 4, 8
MASK_MEDIA, MASK_STRAY = 1, 2


class MmRows(NamedTuple):
    """What a multimodal step's prefill rows embed (``BatchPlan::mm``).

    ``mask`` holds a byte per prefill token: ``MASK_MEDIA`` for a
    placeholder that takes a media row, ``MASK_STRAY`` for a placeholder id
    in a prompt without media (embedded as id 0). Per placeholder, in batch
    order, ``slot`` (-1 when its item holds no slots) and ``off`` locate
    its encoded row; per MTP placeholder, ``mtp_idx`` is its batch position
    in the MTP input (each row's tokens one on). These are host arrays or,
    for a staged step, device tensors. Per prefill row (host), ``visual``
    counts its placeholders and ``mtp`` those of its MTP input (-1: none,
    -2: waiting for an encoder); ``flags`` are ``MM_*`` bits.
    """

    mask: object
    slot: object
    off: object
    mtp_idx: object
    mtp_slot: object
    mtp_off: object
    visual: np.ndarray
    mtp: np.ndarray
    flags: int

    @classmethod
    def parse(cls, host: np.ndarray, dev, num_tokens: int) -> "MmRows":
        """From the plan's host media-row words and its media-input words
        (``dev``, host or device) for ``num_tokens`` prefill tokens."""
        v, m, flags = (int(x) for x in host[:3])
        rows = (host.shape[0] - 3) // 2
        at = -(-num_tokens // 8)
        packed = dev[:at]
        if isinstance(packed, np.ndarray):
            mask = packed.view(np.uint8)[:num_tokens]
        else:
            mask = packed.view(torch.uint8)[:num_tokens]
        runs = []
        for size in (v, v, m, m, m):
            runs.append(dev[at:at + size])
            at += size
        if at != dev.shape[0]:
            raise RuntimeError(f"media inputs of {dev.shape[0]} words, layout needs {at}")
        return cls(mask, *runs, host[3:3 + rows], host[3 + rows:3 + 2 * rows], flags)


class Plan:
    """Views over one encoded plan.

    ``words`` is the whole plan; ``device`` its device section, whose views
    ``table_writes`` (``[3, m]``: rows, cols, pages), ``slots``
    (``last_token`` slot of each row) and, for a staged step, ``meta``
    (``[rows, ROW_W]``), ``ids``, ``query_start``, ``sampling``
    (``int32``: temperature and top-p bits, top-k, the repetition penalty
    bits and its penalty-pool row, each ``rows`` long)
    and ``state`` (``[rows, state_width]`` recurrent-state blocks, the
    first holding the committed state) have fixed offsets within it
    (``*_at`` attributes).
    """

    def __init__(self, data, words: Optional[np.ndarray] = None):
        w = np.frombuffer(data, dtype=np.int64) if words is None else words
        h = w[:HEADER].tolist()
        if h[_VERSION] != VERSION:
            raise RuntimeError(f"engine-core plan layout {h[_VERSION]}, runner reads {VERSION}")
        self.words = w
        self.step = h[_STEP]
        self.num_decode = h[_NUM_DECODE]
        self.decode_width = h[_WIDTH]
        self.chain = bool(h[_CHAIN])
        n = self.num_rows = h[_ROWS]
        self.staged = bool(h[_STAGED])
        self.state_width = h[_STATE_WIDTH]
        # Rows whose request's prompt shows media, decode rows included.
        self.media_rows = h[_MEDIA_ROWS]
        m = h[_WRITES]
        at = HEADER
        self.device_start = at
        self.writes_at = (at, at + 3 * m)
        at += 3 * m
        self.slots_at = (at, at + n)
        at += n
        if self.staged:
            self.meta_at = (at, at + n * ROW_W)
            at += n * ROW_W
            self.ids_at = (at, at + h[_IDS])
            at += h[_IDS]
            self.query_start_at = (at, at + n + 1)
            at += n + 1
            self.sampling_at = (at, at + (5 * n + 1) // 2)
            at += (5 * n + 1) // 2
            self.state_at = (at, at + n * self.state_width)
            at += n * self.state_width
            # With recurrent state: per row, whether it starts from cached
            # context, then its row-end snapshot block (-1 for none).
            ssm = 2 * n if self.state_width else 0
            self.ssm_at = (at, at + ssm)
            at += ssm
        # Every row's ``[3, tokens]`` rotary positions, with media rows.
        self.mrope_at = (at, at + h[_MM_POS])
        at += h[_MM_POS]
        # What the prefill rows embed (see :class:`MmRows`).
        self.mm_at = (at, at + h[_MM_DEV])
        at += h[_MM_DEV]
        self.device_end = at
        self._host = {}
        for name, size in (
            ("req", n), ("row", h[_TABLE_ROWS]), ("ctx", n), ("qlen", n),
            ("device_input", n), ("samples", n), ("next", n),
            ("logprobs", n), ("prompt_logprobs", n), ("prev_row", n), ("seq", n),
            ("tokens", h[_TOKENS]),
            ("admitted", 2 * h[_ADMITTED]),
            ("state_ops", 2 * h[_STATE_OPS]), ("snapshot", h[_SNAPSHOT]),
            ("snapshot_end", h[_SNAPSHOT]),
            ("released", h[_RELEASED]),
            ("mm_alloc", h[_MM_ALLOC]), ("mm_rows", h[_MM_ROWS]),
            ("mm_zero", h[_MM_ZERO]),
        ):
            self._host[name] = (at, at + size)
            at += size
        if at != w.shape[0]:
            raise RuntimeError(f"engine-core plan of {w.shape[0]} words, layout needs {at}")

    # ---- views -----------------------------------------------------------

    def view(self, name: str) -> np.ndarray:
        """A host-section field as an ``int64`` array view."""
        lo, hi = self._host[name]
        return self.words[lo:hi]

    @property
    def device(self) -> np.ndarray:
        return self.words[self.device_start:self.device_end]

    def _dev(self, span) -> np.ndarray:
        return self.words[span[0]:span[1]]

    @property
    def table_writes(self) -> Optional[np.ndarray]:
        lo, hi = self.writes_at
        return None if lo == hi else self.words[lo:hi].reshape(3, -1)

    @property
    def meta(self) -> np.ndarray:
        return self._dev(self.meta_at).reshape(self.num_rows, ROW_W)

    @property
    def ids(self) -> np.ndarray:
        return self._dev(self.ids_at)

    @property
    def sampling(self) -> np.ndarray:
        return self._dev(self.sampling_at).view(np.int32)[: 5 * self.num_rows]

    @property
    def penalty(self) -> np.ndarray:
        """Each row's repetition penalty (``float32``, 1 for none)."""
        n = self.num_rows
        return self.sampling[3 * n:4 * n].view(np.float32)

    @property
    def penalty_row(self) -> np.ndarray:
        """Each row's repetition-penalty pool row (0 for none)."""
        n = self.num_rows
        return self.sampling[4 * n:5 * n]

    @property
    def state(self) -> Optional[np.ndarray]:
        if not self.state_width:
            return None
        return self._dev(self.state_at).reshape(self.num_rows, self.state_width)

    @property
    def ssm(self) -> Optional[np.ndarray]:
        """``[2, rows]``: has cached context, row-end snapshot block."""
        if not self.state_width:
            return None
        return self._dev(self.ssm_at).reshape(2, self.num_rows)

    def mm_alloc(self) -> list:
        """Media items this step encodes: ``[(req, item, slots)]``, item
        ``item`` of the request's prompt, its row ``j`` at row
        ``j % rows_per_slot`` of ``slots[j // rows_per_slot]``."""
        flat = self.view("mm_alloc").tolist()
        out, i = [], 0
        while i < len(flat):
            req, item, n = flat[i:i + 3]
            out.append((req, item, flat[i + 3:i + 3 + n]))
            i += 3 + n
        return out

    def mm_rows(self, dev=None) -> Optional[MmRows]:
        """The media rows of the step's prefill rows, their inputs viewed
        in ``dev`` (a :class:`DeviceStep`) or else in the host words;
        ``None`` when the runner embeds every token from its id."""
        host = self.view("mm_rows")
        if not host.shape[0]:
            return None
        nd = self.num_decode
        num_tokens = int(self.view("qlen")[nd:].sum())
        lo, hi = self.mm_at
        words = self.words[lo:hi] if dev is None else dev.mm
        return MmRows.parse(host, words, num_tokens)

    # ---- the field names, as lists ----------------------------------------

    def __getitem__(self, name: str):
        if name == "step":
            return self.step
        if name == "num_decode":
            return self.num_decode
        if name == "decode_width":
            return self.decode_width
        if name == "chain":
            return self.chain
        if name in ("device_input", "samples"):
            return [bool(x) for x in self.view(name).tolist()]
        if name in ("admitted", "state_ops"):
            flat = self.view(name).tolist()
            return list(zip(flat[0::2], flat[1::2]))
        if name == "table_writes":
            writes = self.table_writes
            return None if writes is None else writes.tobytes()
        if name == "staged":
            if not self.staged:
                return None
            return (self.meta.tobytes(), self.ids.tobytes(), self.sampling.tobytes())
        return self.view(name).tolist()

    def get(self, name: str, default=None):
        value = self[name]
        return default if value is None else value


class DeviceStep:
    """A staged step's device-section views (see :class:`Plan`)."""

    __slots__ = ("writes", "slots", "meta", "ids", "query_start", "sampling", "state", "ssm",
                 "mrope", "mm")

    def __init__(self, plan: Plan, dev):
        def span(at):
            return dev[at[0]:at[1]]

        lo, hi = plan.writes_at
        self.writes = span(plan.writes_at).view(3, -1) if hi > lo else None
        self.slots = span(plan.slots_at)
        self.meta = span(plan.meta_at).view(plan.num_rows, ROW_W)
        self.ids = span(plan.ids_at)
        self.query_start = span(plan.query_start_at)
        self.sampling = span(plan.sampling_at).view(torch.int32)[: 5 * plan.num_rows]
        self.state = (span(plan.state_at).view(plan.num_rows, plan.state_width)
                      if plan.state_width else None)
        self.ssm = span(plan.ssm_at).view(2, plan.num_rows) if plan.state_width else None
        lo, hi = plan.mrope_at
        self.mrope = span(plan.mrope_at).view(3, -1) if hi > lo else None
        self.mm = span(plan.mm_at)


class PlanStaging:
    """Pinned host and device copies of recent plans, used round robin.

    A plan is copied into pinned memory as it arrives, so its views stay
    valid and its device section can be uploaded asynchronously in one
    copy. A slot is reused only once its upload finished; every device
    consumer runs on the forward stream within the step, well before the
    ring comes around.
    """

    def __init__(self, device, depth: int = 8):
        self.device = torch.device(device)
        self._host = [None] * depth
        self._dev = [None] * depth
        self._done = [None] * depth
        self._next = 0

    def load(self, data) -> Plan:
        i = self._next
        self._next = (i + 1) % len(self._host)
        done = self._done[i]
        if done is not None:
            done.synchronize()
            self._done[i] = None
        n = len(data) // 8
        host = self._host[i]
        if host is None or host.numel() < n:
            size = max(n, 4096, 0 if host is None else 2 * host.numel())
            # Normal tensors even when first used under inference mode
            # (warmup), since later steps write them outside it.
            with torch.inference_mode(False):
                host = self._host[i] = torch.empty(size, dtype=torch.int64, pin_memory=True)
        words = host.numpy()[:n]
        words[:] = np.frombuffer(data, dtype=np.int64)
        plan = Plan(None, words=words)
        plan.staging_slot = i
        return plan

    def upload(self, plan: Plan, stream) -> DeviceStep:
        """Copy ``plan``'s device section on ``stream``."""
        i = plan.staging_slot
        lo, hi = plan.device_start, plan.device_end
        dev = self._dev[i]
        if dev is None or dev.numel() < hi:
            size = max(hi, 4096, 0 if dev is None else 2 * dev.numel())
            with torch.inference_mode(False):
                dev = self._dev[i] = torch.empty(size, dtype=torch.int64, device=self.device)
        with torch.cuda.stream(stream):
            dev[lo:hi].copy_(self._host[i][lo:hi], non_blocking=True)
            done = torch.cuda.Event()
            done.record(stream)
        self._done[i] = done
        return DeviceStep(plan, dev)


def encode_rows(meta: np.ndarray, ids: np.ndarray, sampling: np.ndarray, *,
                num_decode: int = 0, decode_width: int = 1,
                state: Optional[np.ndarray] = None) -> bytes:
    """A staged plan of rows built on the host, for forwards the engine
    core does not plan (warmup and graph capture, eager speculative
    forwards, DP fillers).

    ``meta`` is ``[n, ROW_W]`` (``ctx, qlen, table row, pages`` filled; the
    query starts are derived here), ``ids`` every row's input ids in row
    order and ``sampling`` ``int32 [5, n]``: temperature and top-p as
    ``f32`` bits, top-k, the repetition penalty as ``f32`` bits and its
    penalty-pool row; ``state``, when the model keeps recurrent
    state, each row's ``[n, width]`` state blocks. The host section names
    no requests. A verify step's ``num_decode`` leading rows are
    ``decode_width`` wide."""
    n = meta.shape[0]
    header = np.zeros(HEADER, dtype=np.int64)
    header[_VERSION] = VERSION
    header[_ROWS] = n
    header[_NUM_DECODE] = num_decode
    header[_WIDTH] = decode_width
    header[_STAGED] = 1
    header[_IDS] = ids.shape[0]
    state = np.zeros((n, 0), dtype=np.int64) if state is None else np.asarray(state, dtype=np.int64)
    header[_STATE_WIDTH] = state.shape[1]
    # No snapshots: whether each row starts from cached context, then -1s.
    ssm = (np.concatenate(((np.asarray(meta)[:, 0] > 0).astype(np.int64), np.full(n, -1, dtype=np.int64)))
           if state.shape[1] else np.zeros(0, dtype=np.int64))
    rows = np.array(meta, dtype=np.int64)
    query_start = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(rows[:, 1], out=query_start[1:])
    rows[:, 2] = query_start[:-1]
    halves = np.zeros(2 * ((5 * n + 1) // 2), dtype=np.int32)
    halves[:5 * n] = np.asarray(sampling, dtype=np.int32).reshape(-1)
    return np.concatenate((
        header, np.zeros(n, dtype=np.int64), rows.reshape(-1),
        np.asarray(ids, dtype=np.int64), query_start, halves.view(np.int64),
        state.reshape(-1), ssm,
        # req, ctx, qlen, device_input, samples (the row list is empty),
        # next (-1: no row runs short of a prompt end), then no logprobs,
        # no prompt logprobs, no rows of a predecessor's device state and
        # no request ids.
        np.zeros(5 * n, dtype=np.int64), np.full(4 * n, -1, dtype=np.int64),
        np.zeros(n, dtype=np.int64),
    )).tobytes()



def shared_host_plan_staging(memory_manager, device) -> PlanStaging:
    """One :class:`PlanStaging` per memory manager for :func:`encode_rows`
    steps, apart from the engine core's ring."""
    staging = getattr(memory_manager, "_host_plan_staging", None)
    if staging is None:
        staging = PlanStaging(device)
        memory_manager._host_plan_staging = staging
    return staging
