"""Live requests' page tables, resident on the device.

Every forward needs a block table and per-token KV slots, both derived from
the requests' page tables. Rebuilding and uploading those tables each step
costs O(pages) host work; here each request owns a row of a persistent device
table and a step uploads only the pages it gained since the last one.
"""

from typing import List, Tuple

import numpy as np
import torch

REC_ATTR = "_device_page_row"
# With an engine core, the core names each request's row (``bind_core``).
CORE_ROW_ATTR = "_table_row"


class DevicePageTables:
    """Rows recycled least-recently-used; the record lives on the sequence.

    Page tables only ever grow, or are replaced by a new list (preemption, a
    prefill chunk's copy). A sequence's record ``[row, list, uploaded]`` is
    current while ``owner[row]`` is still that record and it was filled from
    the *same* list object -- the record keeps the list alive, so its identity
    cannot be reused -- and only entries past ``uploaded`` need sending. One
    extra row, filled with the reserved dummy page, backs CUDA-graph padding.

    Callers walking a batch check the fast path inline (see ``is_current``)
    and call :meth:`row_for` only for a sequence that grew or has no row.
    New entries queue in :meth:`row_for` and reach the device on
    :meth:`flush`, which every forward runs before it reads the table.
    """

    def __init__(self, capacity: int, max_blocks: int, device: torch.device):
        self.capacity = capacity
        self.table = torch.zeros((capacity + 1, max_blocks), dtype=torch.int32, device=device)
        self.dummy_row = capacity
        self._dummy_page = None
        # ``owner[-1]`` (the dummy row) is never a record, so a detached
        # record (row -1) fails the ownership check without a sign test.
        self.owner: List[object] = [None] * (capacity + 1)
        self._last_used = np.zeros(capacity, dtype=np.int64)
        self._free = list(range(capacity - 1, -1, -1))
        self._step = 0
        # Bumped whenever a row changes owner; rows looked up before a bump
        # may name a recycled row and must be looked up again.
        self.epoch = 0
        self._pending_rows: List[int] = []
        self._pending_cols: List[int] = []
        self._pending_pages: List[int] = []
        # Rows with queued entries; rewriting one from column 0 flushes first,
        # since one scatter must not write the same cell twice.
        self._pending_row_set = set()
        # Rows owned by the engine core: it assigns them and sends each
        # step's writes; ``_core_writes`` holds those not yet flushed.
        self.core_owned = False
        self._core_writes: List[np.ndarray] = []

    def bind_core(self) -> None:
        """Hand every row to the engine core (after warmup). Sequences that
        held a row before keep no claim to it."""
        self.flush()
        for rec in self.owner[: self.capacity]:
            if rec is not None:
                rec[0] = -1
        self.owner = [None] * (self.capacity + 1)
        self.epoch += 1
        self.core_owned = True

    def stage_core_writes(self, writes) -> None:
        """Queue one plan's ``table[row][col] = page`` writes, packed as
        ``[rows..., cols..., pages...]`` int64 (bytes or a ``[3, m]`` array)."""
        if isinstance(writes, (bytes, bytearray, memoryview)):
            writes = np.frombuffer(writes, dtype=np.int64).reshape(3, -1)
        else:
            writes = np.array(writes, dtype=np.int64).reshape(3, -1)
        self._core_writes.append(writes)

    def apply_device_writes(self, writes: torch.Tensor) -> None:
        """Apply one plan's writes already on the device (``[3, m]`` int64),
        in the current stream's order after any still queued."""
        self.flush()
        self.table[writes[0], writes[1]] = writes[2].to(torch.int32)

    def begin(self) -> None:
        """Start a batch: rows used from here on count as recently used."""
        self._step += 1

    def row_for(self, seq, pt, num_pages: int, taken: List[int]) -> int:
        """Return ``seq``'s row, queueing the pages it gained.

        ``taken`` holds the rows already used by this batch; they are never
        recycled for ``seq``.
        """
        if self.core_owned:
            return getattr(seq, CORE_ROW_ATTR)
        rec = getattr(seq, REC_ATTR, None)
        if rec is None or self.owner[rec[0]] is not rec:
            rec = [self._alloc(taken), pt, 0]
            self.owner[rec[0]] = rec
            setattr(seq, REC_ATTR, rec)
        elif rec[1] is not pt or rec[2] > num_pages:
            if rec[0] in self._pending_row_set:
                self.flush()
            rec[1], rec[2] = pt, 0
        row, uploaded = rec[0], rec[2]
        if num_pages > uploaded:
            added = num_pages - uploaded
            self._pending_rows.extend([row] * added)
            self._pending_cols.extend(range(uploaded, num_pages))
            self._pending_pages.extend(pt[uploaded:] if uploaded else pt)
            self._pending_row_set.add(row)
            rec[2] = num_pages
        return row

    def end(self, rows: np.ndarray) -> None:
        # The dummy row (a DP filler's) is never recycled, so it has no age.
        self._last_used[rows[rows < self.capacity]] = self._step

    def flush(self) -> None:
        """Write the queued entries into the device table (stream-ordered)."""
        if self._core_writes:
            writes = self._core_writes
            self._core_writes = []
            packed = writes[0] if len(writes) == 1 else np.concatenate(writes, axis=1)
            host = torch.empty(packed.shape, dtype=torch.int64, pin_memory=True)
            host.numpy()[:] = packed
            delta = host.to(self.table.device, non_blocking=True)
            self.table[delta[0], delta[1]] = delta[2].to(torch.int32)
        if not self._pending_pages:
            return
        delta = torch.tensor(
            [self._pending_rows, self._pending_cols, self._pending_pages],
            dtype=torch.int64, device="cpu", pin_memory=True,
        ).to(self.table.device, non_blocking=True)
        self.table[delta[0], delta[1]] = delta[2].to(torch.int32)
        self._pending_rows = []
        self._pending_cols = []
        self._pending_pages = []
        self._pending_row_set.clear()

    def sync(self, seqs) -> Tuple[np.ndarray, np.ndarray]:
        """Rows and page counts for ``seqs``, with their growth flushed."""
        if self.core_owned:
            rows_np = np.fromiter(
                (getattr(seq, CORE_ROW_ATTR) for seq in seqs), dtype=np.int32, count=len(seqs))
            counts = np.fromiter((len(seq.page_table) for seq in seqs), dtype=np.int32, count=len(seqs))
            self.flush()
            return rows_np, counts
        self.begin()
        owner = self.owner
        rows: List[int] = []
        counts: List[int] = []
        for seq in seqs:
            pt = seq.page_table
            n = len(pt)
            rec = getattr(seq, REC_ATTR, None)
            if rec is not None and rec[1] is pt and rec[2] == n and owner[rec[0]] is rec:
                rows.append(rec[0])
            else:
                rows.append(self.row_for(seq, pt, n, rows))
            counts.append(n)
        rows_np = np.array(rows, dtype=np.int32)
        self.end(rows_np)
        self.flush()
        return rows_np, np.array(counts, dtype=np.int32)

    def gather_block_table(
        self, rows: torch.Tensor, pages: torch.Tensor, out: torch.Tensor
    ) -> None:
        """``out[i] = table[rows[i]]``, zero past ``pages[i]`` (device only).

        For consumers that read a per-row block table directly (DSpark
        drafting) instead of the derived input block table.
        """
        n, cols = out.shape
        torch.index_select(self.table[:, :cols], 0, rows.long(), out=out)
        col = torch.arange(cols, device=out.device)
        out.masked_fill_(col >= pages.view(n, 1), 0)

    def set_dummy_page(self, dummy_page: int) -> None:
        if dummy_page != self._dummy_page:
            self.table[self.dummy_row].fill_(dummy_page)
            self._dummy_page = dummy_page

    def _alloc(self, taken: List[int]) -> int:
        if self._free:
            return self._free.pop()
        # Least-recently-used row not already taken by this batch.
        last = self._last_used.copy()
        if taken:
            last[np.asarray(taken, dtype=np.int64)] = np.iinfo(np.int64).max
        row = int(last.argmin())
        if last[row] == np.iinfo(np.int64).max:
            raise RuntimeError("device page table has no row for this batch")
        if row in self._pending_row_set:
            self.flush()
        owner_rec = self.owner[row]
        self.epoch += 1
        if owner_rec is not None:
            owner_rec[0] = -1  # detach so its sequence re-uploads into a new row
        self.owner[row] = None
        # Mark it now: later sequences of this batch must not take it either.
        self._last_used[row] = np.iinfo(np.int64).max
        return row


def shared_device_page_tables(memory_manager, max_running_seqs: int, max_blocks: int, device):
    """One table per memory manager, shared by every InputData on it."""
    tables = getattr(memory_manager, "_device_page_tables", None)
    if tables is None:
        tables = DevicePageTables(max(2 * max_running_seqs, 64), max_blocks, device)
        setattr(memory_manager, "_device_page_tables", tables)
    return tables
