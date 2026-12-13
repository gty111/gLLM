"""DeepSeek V3.2 (DSA) and V4 sparse attention backends.

Both select keys per query with an indexer and attend with fused MLA
kernels. Their per-forward state is built on the device from the batch
metadata: index grids, position-to-slot maps, the indexer and attention
kernel schedules. None of it depends on the layer, so the backends keep it
in a :class:`ForwardMemo` that the first sparse layer of a forward fills.
Graph captures record that build once; replays rebuild it from the static
input buffers.
"""

from typing import TYPE_CHECKING

import torch

from gllm.layers.attention.sparse.base import ForwardMemo, SparseAttentionBackend

if TYPE_CHECKING:
    from gllm.runtime.forward_metadata import ForwardMetadataPlan
    from gllm.runtime.input_data import InputData


class _MemoBackend(SparseAttentionBackend):
    def prepare_metadata(
        self, input_data: "InputData", plan: "ForwardMetadataPlan"
    ) -> ForwardMemo:
        return ForwardMemo(getattr(input_data, "metadata", None))


class DeepseekV4SparseBackend(_MemoBackend):
    """Per-forward decode index memo of DeepSeek V4 attention layers."""

    name = "deepseek_v4"


class DsaSparseBackend(_MemoBackend):
    """Batch layout and kernel schedules shared by DSA layers.

    Selection (``*_selection``) maps every row's addressable positions to
    physical slots and schedules the paged FP8 indexer kernel; the MLA layer
    keeps FlashMLA's sparse tile schedule in the same memo. Values are
    exactly what each layer computed before; only the repetition is gone.
    """

    name = "dsa"

    @classmethod
    def memo(cls, input_data: "InputData") -> ForwardMemo:
        # MTP draft chains advance seq_lens in place between eager forwards,
        # so only a prepared forward may share these values.
        return cls.forward_memo(input_data, share_unprepared=False)

    @staticmethod
    def _paged_selection(block_table, kernel_lens, page_size):
        """Indexer schedule plus ``(slots, valid)`` over the full table width.

        ``kernel_lens`` holds each row's addressable length.
        """
        import deep_gemm

        device = block_table.device
        max_len = block_table.shape[1] * page_size
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        schedule = deep_gemm.get_paged_mqa_logits_metadata(
            kernel_lens.unsqueeze(-1), page_size, sm_count
        )
        pos = torch.arange(max_len, device=device)
        blocks = block_table[:, pos // page_size]
        slots = (blocks * page_size + (pos % page_size)).to(torch.int32)
        valid = pos.unsqueeze(0) < kernel_lens.unsqueeze(1)
        return schedule, slots, valid, max_len

    def decode_selection(self, input_data: "InputData", page_size: int):
        """``(kernel_lens, schedule, slots, valid, max_len)`` for decode rows."""
        decode = input_data.metadata.decode

        def build():
            seq_lens = decode.seq_lens
            return (seq_lens,) + self._paged_selection(
                decode.block_table, seq_lens, page_size
            )

        return self.memo(input_data).get(("decode_selection", page_size), build)

    def verify_selection(self, input_data: "InputData", page_size: int, num_queries: int):
        """Selection layout for a uniform verify batch, one row per query.

        Each query of a request gets its own causal length (``ctx + j + 1``)
        and a copy of its request's block-table row, so the paged kernel's
        length masking is exact per query. Context lengths derive from
        ``seq_lens`` (a static buffer) so captured graphs replay correctly.
        Returns ``(per_query_lens, table, schedule, slots, valid, max_len)``.
        """
        prefill = input_data.metadata.prefill

        def build():
            block_table = prefill.block_table
            seq_lens = prefill.seq_lens
            requests = block_table.shape[0]
            qlen = num_queries // requests
            row = torch.arange(qlen, device=block_table.device)
            per_query = (
                (seq_lens - qlen).unsqueeze(1) + row.unsqueeze(0) + 1
            ).reshape(num_queries).to(torch.int32)
            table = (
                block_table.unsqueeze(1)
                .expand(requests, qlen, block_table.shape[1])
                .reshape(num_queries, block_table.shape[1])
                .contiguous()
            )
            return (per_query, table) + self._paged_selection(
                table, per_query, page_size
            )

        return self.memo(input_data).get(
            ("verify_selection", page_size, num_queries), build
        )

    def prefill_host_layout(self, input_data: "InputData"):
        """Host copies of the prefill ``(query_start_loc, seq_lens, context_lens)``."""
        prefill = input_data.metadata.prefill

        def build():
            return (
                prefill.query_start_loc.cpu().tolist(),
                prefill.seq_lens.cpu().tolist(),
                prefill.context_lens.cpu().tolist(),
            )

        return self.memo(input_data).get("prefill_host_layout", build)


DSA_BACKEND = DsaSparseBackend()
DEEPSEEK_V4_BACKEND = DeepseekV4SparseBackend()

