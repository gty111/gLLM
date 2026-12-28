"""One forward's batch geometry.

A forward's device buffers are filled from a staged step, written directly by
the MTP GPU prep, or staged and then patched from GPU-resident MTP state.
Whichever way, :class:`ForwardMetadataPlan` describes the batch to attention
and recurrent layers. It holds only small host-side facts: the device tensors
belong to :class:`gllm.runtime.input_data.InputData`, and backend-specific
attention metadata is prepared from the plan immediately before an eager
forward (or while a CUDA graph is captured).
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Tuple

if TYPE_CHECKING:
    from gllm.runtime.input_data import InputData
    from gllm.layers.attention.qkv_backends import QKVAttentionBackend


@dataclass
class ForwardMetadataPlan:
    """Canonical batch geometry shared by every metadata producer.

    ``query_lens`` includes CUDA-graph padding rows when present.  Decode or
    MTP-verify rows must form one uniform leading prefix; FlashInfer can then
    send that prefix to its decode kernel and the ragged suffix to its context
    kernel without re-deriving the split from the staging tensors.

    ``attention_metadata`` is populated by :meth:`prepare_attention` for eager
    execution/capture.
    """

    query_lens: Tuple[int, ...]
    num_decodes: int
    num_mtp_verify_rows: int = 0
    device_buffers_ready: bool = True
    attention_metadata: Any = field(default=None, repr=False, compare=False)
    sparse_attention_metadata: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.query_lens = tuple(self.query_lens)
        rows = len(self.query_lens)
        if rows <= 0:
            raise ValueError("forward metadata plan requires at least one row")
        if min(self.query_lens) <= 0:
            raise ValueError(f"query lengths must be positive: {self.query_lens}")
        for name, value in (
            ("num_decodes", self.num_decodes),
            ("num_mtp_verify_rows", self.num_mtp_verify_rows),
        ):
            if not 0 <= value <= rows:
                raise ValueError(f"{name}={value} is outside batch size {rows}")
        if self.num_decodes and self.num_mtp_verify_rows:
            raise ValueError(
                "ordinary decode and MTP verify rows cannot share the fast prefix"
            )
        fast_rows = self.fast_path_rows
        if fast_rows:
            prefix = self.query_lens[:fast_rows]
            if prefix.count(prefix[0]) != fast_rows:
                raise ValueError(
                    "attention fast-path rows must have one uniform query length: "
                    f"{prefix}"
                )

    @classmethod
    def uniform_gpu(
        cls,
        *,
        num_rows: int,
        qlen: int,
        is_mtp_verify: bool,
    ) -> "ForwardMetadataPlan":
        return cls(
            query_lens=(int(qlen),) * int(num_rows),
            num_decodes=0 if is_mtp_verify else int(num_rows),
            num_mtp_verify_rows=int(num_rows) if is_mtp_verify else 0,
        )

    @classmethod
    def deferred_mtp(cls, num_rows: int) -> "ForwardMetadataPlan":
        return cls(
            query_lens=(1,) * int(num_rows),
            num_decodes=int(num_rows),
            device_buffers_ready=False,
        )

    @property
    def batch_size(self) -> int:
        return len(self.query_lens)

    @property
    def num_tokens(self) -> int:
        return sum(self.query_lens)

    @property
    def max_query_len(self) -> int:
        return max(self.query_lens)

    @property
    def fast_path_rows(self) -> int:
        return self.num_mtp_verify_rows or self.num_decodes

    @property
    def fast_path_tokens(self) -> int:
        return sum(self.query_lens[: self.fast_path_rows])

    @property
    def fast_q_len_per_req(self) -> int:
        return self.query_lens[0] if self.fast_path_rows else 1

    @property
    def context_max_query_len(self) -> int:
        suffix = self.query_lens[self.fast_path_rows :]
        return max(suffix, default=0)

    def prepare_attention(
        self,
        backend: Optional["QKVAttentionBackend"],
        input_data: "InputData",
    ) -> Any:
        """Build and retain backend metadata for the current forward."""
        if not self.device_buffers_ready:
            raise RuntimeError(
                "attention metadata requested before deferred MTP input was materialized"
            )
        if backend is None:
            self.attention_metadata = None
        else:
            self.attention_metadata = backend.prepare_metadata(input_data, self)
        return self.attention_metadata

    def prepare_sparse_attention(self, backend, input_data: "InputData") -> Any:
        """Build and retain sparse-attention metadata for the current forward.

        Sparse attention backends (indexer-selected attention) prepare their
        per-step state once here; every sparse layer of the forward reads it.
        """
        if not self.device_buffers_ready:
            raise RuntimeError(
                "attention metadata requested before deferred MTP input was materialized"
            )
        self.sparse_attention_metadata = (
            None if backend is None else backend.prepare_metadata(input_data, self)
        )
        return self.sparse_attention_metadata
