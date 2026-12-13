"""Live requests' page tables, resident on the device.

Every forward needs a block table and per-token KV slots, both derived from
the requests' page tables. The engine core assigns each request a row of a
persistent device table and each staged step carries the pages its rows
gained (its table writes), so a step uploads only those.
"""

import torch


class DevicePageTables:
    """Rows assigned by the engine core; one extra row, filled with the
    reserved dummy page, backs steps no request owns (warmup, graph capture,
    padding)."""

    def __init__(self, capacity: int, max_blocks: int, device: torch.device):
        self.capacity = capacity
        self.table = torch.zeros((capacity + 1, max_blocks), dtype=torch.int32, device=device)
        self.dummy_row = capacity
        self._dummy_page = None

    def apply_device_writes(self, writes: torch.Tensor) -> None:
        """Apply one plan's writes already on the device (``[3, m]`` int64),
        in the current stream's order."""
        self.table[writes[0], writes[1]] = writes[2].to(torch.int32)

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
        out.masked_fill_(col >= pages.reshape(n, 1), 0)

    def set_dummy_page(self, dummy_page: int) -> None:
        if dummy_page != self._dummy_page:
            self.table[self.dummy_row].fill_(dummy_page)
            self._dummy_page = dummy_page


def shared_device_page_tables(memory_manager, max_running_seqs: int, max_blocks: int, device):
    """One table per memory manager, shared by every InputData on it."""
    tables = getattr(memory_manager, "_device_page_tables", None)
    if tables is None:
        tables = DevicePageTables(max(2 * max_running_seqs, 64), max_blocks, device)
        setattr(memory_manager, "_device_page_tables", tables)
    return tables
