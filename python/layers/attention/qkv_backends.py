"""Paged attention backends for explicit-QKV MHA/GQA/MQA layers.

Each backend owns both its runtime metadata preparation and its kernel call.
This keeps backend-specific construction and graph-captured metadata updates
out of ``InputData`` and the scheduler. ``InputData`` carries the canonical
forward plan, which retains the backend's transient opaque result.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
from logger import logger

if TYPE_CHECKING:
    from gllm.runtime.forward_metadata import ForwardMetadataPlan
    from gllm.runtime.input_data import InputData


# Resolved paged-QKV attention backend names, in canonical preference order.
# Shared validation list: ``gllm.runtime.model_runner`` syntax-checks the
# configured name against this, ``create_qkv_attention_backend`` re-checks
# the resolved one, and ``gllm.layers.attention.mla`` validates against it.
QKV_ATTENTION_BACKENDS = ("fa4", "flashinfer", "fa3", "sdpa", "aiter")

# Resolved absorbed-MLA decode backend names, also validated by
# ``gllm.layers.attention.mla``.
MLA_DECODE_BACKENDS = ("triton", "flashmla", "fa4")


@dataclass
class PagedAttentionMetadata:
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    max_query_len: int
    batch_size: int


@dataclass
class FA4PagedAttentionMetadata(PagedAttentionMetadata):
    """Metadata consumed by upstream FlashAttention-4."""


@dataclass
class FlashInferPagedAttentionMetadata(PagedAttentionMetadata):
    """Metadata consumed by FlashInfer's TRT-LLM generation kernel."""

    cum_seq_lens_q: torch.Tensor
    cum_seq_lens_kv: torch.Tensor
    fast_path_rows: int
    fast_path_tokens: int
    fast_q_len_per_req: int
    context_max_query_len: int


class QKVAttentionBackend(ABC):
    """Interface shared by paged explicit-QKV attention implementations."""

    name: str
    supports_decode_graph = True
    requires_decode_graph_warmup = False

    def __init__(self, model_max_length: int, max_running_seqs: int):
        self.model_max_length = model_max_length
        self.max_running_seqs = max_running_seqs

    @abstractmethod
    def prepare_metadata(
        self,
        input_data: "InputData",
        plan: "ForwardMetadataPlan",
    ) -> PagedAttentionMetadata:
        """Prepare metadata immediately before a model forward.

        GPU operations issued here are intentionally captured as part of CUDA
        graphs, so graph replay refreshes metadata from the current static input
        buffers without any scheduler/backend coupling.
        """

    def prepare_decode_graph_metadata(
        self,
        input_data: "InputData",
        plan: "ForwardMetadataPlan",
    ) -> PagedAttentionMetadata:
        """Prepare metadata for a decode graph's warmup or capture forward."""
        return self.prepare_metadata(input_data, plan)

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        metadata: PagedAttentionMetadata,
        softmax_scale: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run paged causal attention with backend-prepared ``metadata``.

        ``out`` (shaped like ``q``) is a hint: a backend that can write into
        it does and returns it, others return a new tensor.
        """


@dataclass
class SDPAPagedAttentionMetadata:
    block_table: torch.Tensor
    query_starts: list[int]
    context_lengths: list[int]


class SDPAAttentionBackend(QKVAttentionBackend):
    """Eager reference backend for paged attention on ROCm."""

    name = "sdpa"
    supports_decode_graph = False

    def prepare_metadata(self, input_data, plan):
        return SDPAPagedAttentionMetadata(
            input_data.get_block_table(),
            input_data.query_start_loc_cpu[:plan.batch_size + 1].tolist(),
            input_data.row_ctx_cpu[:plan.batch_size].tolist(),
        )

    def forward(self, q, k_cache, v_cache, metadata, softmax_scale, out=None):
        if out is None:
            out = torch.empty_like(q)
        page_size = k_cache.shape[1]
        for row, context in enumerate(metadata.context_lengths):
            start, end = metadata.query_starts[row:row + 2]
            query_len = end - start
            total_len = context + query_len
            pages = (total_len + page_size - 1) // page_size
            page_ids = metadata.block_table[row, :pages].long()
            k = k_cache.index_select(0, page_ids).flatten(0, 1)[:total_len]
            v = v_cache.index_select(0, page_ids).flatten(0, 1)[:total_len]
            mask = None
            if context and query_len > 1:
                keys = torch.arange(total_len, device=q.device)
                queries = torch.arange(context, total_len, device=q.device)
                mask = keys[None, :] <= queries[:, None]
            value = torch.nn.functional.scaled_dot_product_attention(
                q[start:end].transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                attn_mask=mask,
                is_causal=context == 0,
                scale=softmax_scale,
                enable_gqa=q.shape[1] != k.shape[1],
            )
            out[start:end].copy_(value.squeeze(0).transpose(0, 1))
        return out


@dataclass
class AiterPagedAttentionMetadata(PagedAttentionMetadata):
    max_seq_len: int


class AiterAttentionBackend(QKVAttentionBackend):
    """AITER unified attention over the arena's unshuffled K/V pages."""

    name = "aiter"
    requires_decode_graph_warmup = True

    def __init__(self, model_max_length: int, max_running_seqs: int):
        super().__init__(model_max_length, max_running_seqs)
        try:
            from aiter.ops.triton.attention.unified_attention import unified_attention
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "The aiter attention backend requires a compatible AMD AITER installation"
            ) from exc
        self._unified_attention = unified_attention

    def smoke_test(self, page_size, *, dtype, num_heads, num_kv_heads, head_dim):
        # Exercise a mixed batch across a page boundary with the model's
        # actual head geometry before selecting AITER automatically.
        q = torch.zeros((3, num_heads, head_dim), dtype=dtype, device="cuda")
        k = torch.zeros((4, page_size, num_kv_heads, head_dim), dtype=dtype, device=q.device)
        v = torch.ones_like(k)
        metadata = AiterPagedAttentionMetadata(
            block_table=torch.tensor([[2, 0], [3, 1]], dtype=torch.int32, device=q.device),
            seq_lens=torch.full((2,), page_size + 1, dtype=torch.int32, device=q.device),
            query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32, device=q.device),
            max_query_len=2,
            batch_size=2,
            max_seq_len=page_size + 1,
        )
        output = self.forward(q, k, v, metadata, head_dim ** -0.5)
        torch.testing.assert_close(output, torch.ones_like(q))

    def prepare_metadata(self, input_data, plan):
        return AiterPagedAttentionMetadata(
            block_table=input_data.get_block_table(),
            seq_lens=input_data.get_seq_lens(),
            query_start_loc=input_data.get_query_start_loc(),
            max_query_len=plan.max_query_len,
            batch_size=plan.batch_size,
            max_seq_len=input_data.max_seq_len,
        )

    def prepare_decode_graph_metadata(self, input_data, plan):
        metadata = self.prepare_metadata(input_data, plan)
        # AITER sizes its split-KV launch on the host. Replay must cover
        # every live context while reading the actual lengths on the device.
        metadata.max_seq_len = self.model_max_length
        return metadata

    def forward(self, q, k_cache, v_cache, metadata, softmax_scale, out=None):
        if out is None:
            out = torch.empty_like(q)
        self._unified_attention(
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            cu_seqlens_q=metadata.query_start_loc,
            max_seqlen_q=metadata.max_query_len,
            seqused_k=metadata.seq_lens,
            max_seqlen_k=metadata.max_seq_len,
            softmax_scale=softmax_scale,
            causal=True,
            window_size=(-1, -1),
            block_table=metadata.block_table,
            softcap=0.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
        )
        return out


class FA4AttentionBackend(QKVAttentionBackend):
    """Upstream FlashAttention-4 paged-KV backend."""

    name = "fa4"

    def __init__(self, model_max_length: int, max_running_seqs: int):
        super().__init__(model_max_length, max_running_seqs)
        from flash_attn.cute import flash_attn_varlen_func

        self._flash_attn_varlen_func = flash_attn_varlen_func
        capability = torch.cuda.get_device_capability()
        self._num_splits = 0 if capability[0] in (10, 11) else 1

    def prepare_metadata(
        self,
        input_data: "InputData",
        plan: "ForwardMetadataPlan",
    ) -> FA4PagedAttentionMetadata:
        seq_lens = input_data.get_seq_lens()
        return FA4PagedAttentionMetadata(
            block_table=input_data.get_block_table(),
            seq_lens=seq_lens,
            query_start_loc=input_data.get_query_start_loc(),
            max_query_len=plan.max_query_len,
            batch_size=plan.batch_size,
        )

    def forward(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        metadata: FA4PagedAttentionMetadata,
        softmax_scale: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        result = self._flash_attn_varlen_func(
            q,
            k_cache,
            v_cache,
            page_table=metadata.block_table,
            cu_seqlens_q=metadata.query_start_loc,
            seqused_k=metadata.seq_lens,
            max_seqlen_q=metadata.max_query_len,
            max_seqlen_k=self.model_max_length,
            softmax_scale=softmax_scale,
            causal=True,
            return_lse=False,
            num_splits=self._num_splits,
        )
        return result[0] if isinstance(result, tuple) else result


class FA3AttentionBackend(QKVAttentionBackend):
    """SGL kernel's FlashAttention-3 implementation for SM80/SM89/SM90.

    Unlike the TRT-LLM/XQA path, this supports Ampere and Ada. Metadata
    references the runtime's static buffers directly, including during graph
    replay; no CPU planning or sequence-length readback is needed.
    """

    name = "fa3"

    def __init__(self, model_max_length: int, max_running_seqs: int):
        super().__init__(model_max_length, max_running_seqs)
        from sgl_kernel.flash_attn import flash_attn_with_kvcache

        self._flash_attn_with_kvcache = flash_attn_with_kvcache

    def prepare_metadata(
        self, input_data: "InputData", plan: "ForwardMetadataPlan"
    ) -> PagedAttentionMetadata:
        return PagedAttentionMetadata(
            block_table=input_data.get_block_table(),
            seq_lens=input_data.get_seq_lens(),
            query_start_loc=input_data.get_query_start_loc(),
            max_query_len=plan.max_query_len,
            batch_size=plan.batch_size,
        )

    def forward(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        metadata: PagedAttentionMetadata,
        softmax_scale: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=metadata.seq_lens,
            page_table=metadata.block_table,
            cu_seqlens_q=metadata.query_start_loc,
            max_seqlen_q=metadata.max_query_len,
            softmax_scale=softmax_scale,
            causal=True,
            # Let FlashAttention choose SplitKV parallelism for the workload.
            num_splits=0,
        )

    def smoke_test(self, page_size: int) -> None:
        # Exercise decode and multi-token prefill, a page boundary, and GQA.
        # Import success alone does not guarantee that a wheel contains SM8x.
        q = torch.zeros((3, 8, 128), dtype=torch.bfloat16, device="cuda")
        k = torch.zeros((4, page_size, 2, 128), dtype=q.dtype, device=q.device)
        v = torch.ones_like(k)
        metadata = PagedAttentionMetadata(
            block_table=torch.tensor([[2, 0], [3, 1]], dtype=torch.int32, device=q.device),
            seq_lens=torch.tensor(
                [page_size + 1, page_size + 1], dtype=torch.int32, device=q.device
            ),
            query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32, device=q.device),
            max_query_len=2,
            batch_size=2,
        )
        output = self.forward(q, k, v, metadata, 128 ** -0.5)
        torch.cuda.synchronize()
        torch.testing.assert_close(output, torch.ones_like(q))


class FlashInferAttentionBackend(QKVAttentionBackend):
    """FlashInfer TRT-LLM generation backend.

    The cumulative KV lengths and workspace have stable addresses. Ragged
    context graphs capture the cumulative-length refresh, while uniform decode
    and MTP-verify graphs use the decode API and avoid that preparation work.
    """

    name = "flashinfer"
    _WORKSPACE_BYTES = 128 * 1024 * 1024
    # Query heads per rank the preallocated KV counters cover; a layer with
    # more falls back to FlashInfer allocating its own.
    _KV_COUNTER_MAX_HEADS = 256

    def __init__(self, model_max_length: int, max_running_seqs: int):
        super().__init__(model_max_length, max_running_seqs)
        try:
            from flashinfer.decode import trtllm_batch_decode_with_kv_cache
            from flashinfer.prefill import trtllm_batch_context_with_kv_cache
        except Exception as exc:
            raise RuntimeError(
                "FlashInfer attention backend requested, but flashinfer could "
                f"not be imported: {exc}"
            ) from exc

        self._decode_attention = trtllm_batch_decode_with_kv_cache
        self._context_attention = trtllm_batch_context_with_kv_cache
        device = torch.device("cuda", torch.cuda.current_device())
        # FlashInfer requires this workspace to be zero-initialized on first use.
        self.workspace = torch.zeros(
            self._WORKSPACE_BYTES, dtype=torch.uint8, device=device
        )
        self.cum_seq_lens_kv = torch.zeros(
            max_running_seqs + 1, dtype=torch.int32, device=device
        )
        self.cum_seq_lens_q = torch.zeros(
            max_running_seqs + 1, dtype=torch.int32, device=device
        )
        # Multi-CTA KV semaphores (one int32 per row and query head). Left to
        # FlashInfer, every call allocates and zeroes a fresh buffer; the
        # kernel returns them to zero when it ends, so one zeroed buffer
        # serves every layer. All calls are ordered on the forward stream.
        from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

        self._kv_counter = torch.zeros(
            get_trtllm_gen_multi_ctas_kv_counter_bytes(
                max_running_seqs,
                self._KV_COUNTER_MAX_HEADS,
                torch.cuda.get_device_properties(device).multi_processor_count,
            ),
            dtype=torch.uint8,
            device=device,
        )

    @torch.inference_mode()
    def smoke_test(self, page_size: int) -> None:
        """Launch minimal decode and context kernels on the current device.

        Importability is not enough for FlashInfer's TRT-LLM Gen backend: a
        wheel can expose the Python symbols while its embedded cubins do not
        support the host GPU architecture. Exercising both entry points during
        startup catches that mismatch before model loading and CUDA graph
        capture.
        """
        device = self.workspace.device
        dtype = torch.bfloat16
        num_q_heads = 8
        num_kv_heads = 1
        head_dim = 128
        page_size = int(page_size)
        if page_size <= 0:
            raise ValueError(f"page_size must be positive, got {page_size}")

        kv_cache = (
            torch.zeros(
                (1, page_size, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
            ),
            torch.zeros(
                (1, page_size, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
            ),
        )
        block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)

        decode_q = torch.zeros(
            (1, num_q_heads, head_dim), dtype=dtype, device=device
        )
        self._decode_attention(
            query=decode_q,
            kv_cache=kv_cache,
            workspace_buffer=self.workspace,
            block_tables=block_table,
            seq_lens=torch.ones(1, dtype=torch.int32, device=device),
            max_seq_len=max(page_size, self.model_max_length),
            bmm1_scale=head_dim**-0.5,
            bmm2_scale=1.0,
            out=torch.empty_like(decode_q),
            kv_layout="NHD",
            enable_pdl=True,
            backend="auto",
            q_len_per_req=1,
            uses_shared_paged_kv_idx=True,
        )

        context_q = torch.zeros(
            (2, num_q_heads, head_dim), dtype=dtype, device=device
        )
        self._context_attention(
            context_q,
            kv_cache,
            self.workspace,
            block_table,
            torch.tensor([2], dtype=torch.int32, device=device),
            2,
            max(page_size, self.model_max_length),
            head_dim**-0.5,
            1.0,
            1,
            torch.tensor([0, 2], dtype=torch.int32, device=device),
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            out=torch.empty_like(context_q),
            kv_layout="NHD",
            enable_pdl=True,
            uses_shared_paged_kv_idx=True,
            causal=True,
        )
        torch.cuda.synchronize(device)

    def prepare_metadata(
        self,
        input_data: "InputData",
        plan: "ForwardMetadataPlan",
    ) -> FlashInferPagedAttentionMetadata:
        seq_lens = input_data.get_seq_lens()
        batch_size = plan.batch_size
        if seq_lens.shape[0] != batch_size:
            raise RuntimeError(
                "attention plan/device row mismatch: "
                f"plan={batch_size}, device={seq_lens.shape[0]}"
            )
        if batch_size > self.max_running_seqs:
            raise RuntimeError(
                f"attention batch size {batch_size} exceeds metadata capacity "
                f"{self.max_running_seqs}"
            )

        # The scheduler keeps ordinary decode rows at the front. Mixed MTP
        # target forwards use the same layout, with a uniform verify prefix.
        # TRT-LLM Gen exposes separate decode and context kernels. Run the
        # uniform prefix with the decode kernel and send only the ragged
        # prefill suffix to the context kernel. Sending a mixed
        # decode+prefill batch through context can corrupt row metadata.
        fast_path_rows = plan.fast_path_rows
        if not 0 <= fast_path_rows <= batch_size:
            raise RuntimeError(
                f"invalid FlashInfer fast-path prefix {fast_path_rows}/{batch_size}"
            )

        fast_path_tokens = plan.fast_path_tokens
        fast_q_len_per_req = plan.fast_q_len_per_req

        context_rows = batch_size - fast_path_rows
        cumulative_q = self.cum_seq_lens_q[: context_rows + 1]
        cumulative_kv = self.cum_seq_lens_kv[: context_rows + 1]
        if context_rows:
            query_start_loc = input_data.get_query_start_loc()
            torch.sub(
                query_start_loc[fast_path_rows:],
                query_start_loc[fast_path_rows],
                out=cumulative_q,
            )
            context_max_query_len = plan.context_max_query_len

            # TRT-LLM Gen's paged-context API names this argument
            # ``cum_seq_lens_kv``, but for a paged KV cache it is the indptr
            # into the page table: each delta is the number of cache pages
            # owned by that request, not its number of KV tokens.  Passing a
            # token-length prefix sum makes request i index pages belonging to
            # other rows once a ragged/mixed batch contains more than one
            # request. Therefore the required indptr is
            # ``cumsum(ceil(seq_lens / page_size))``.
            page_size = input_data.page_size
            context_seq_lens = seq_lens[fast_path_rows:]
            num_pages = torch.div(
                context_seq_lens + page_size - 1,
                page_size,
                rounding_mode="floor",
            )
            cumulative_kv[0].zero_()
            torch.cumsum(num_pages, dim=0, out=cumulative_kv[1:])
        else:
            cumulative_q.zero_()
            cumulative_kv.zero_()
            context_max_query_len = 0
        return FlashInferPagedAttentionMetadata(
            block_table=input_data.get_block_table(),
            seq_lens=seq_lens,
            query_start_loc=input_data.get_query_start_loc(),
            max_query_len=plan.max_query_len,
            batch_size=batch_size,
            cum_seq_lens_q=cumulative_q,
            cum_seq_lens_kv=cumulative_kv,
            fast_path_rows=fast_path_rows,
            fast_path_tokens=fast_path_tokens,
            fast_q_len_per_req=fast_q_len_per_req,
            context_max_query_len=context_max_query_len,
        )

    def forward(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        metadata: FlashInferPagedAttentionMetadata,
        softmax_scale: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty_like(q)
        counter = self._kv_counter if q.shape[1] <= self._KV_COUNTER_MAX_HEADS else None
        if metadata.fast_path_rows:
            self._decode_attention(
                query=q[: metadata.fast_path_tokens],
                kv_cache=(k_cache, v_cache),
                workspace_buffer=self.workspace,
                block_tables=metadata.block_table[: metadata.fast_path_rows],
                seq_lens=metadata.seq_lens[: metadata.fast_path_rows],
                max_seq_len=self.model_max_length,
                bmm1_scale=softmax_scale,
                bmm2_scale=1.0,
                out=out[: metadata.fast_path_tokens],
                kv_layout="NHD",
                enable_pdl=True,
                backend="auto",
                q_len_per_req=metadata.fast_q_len_per_req,
                uses_shared_paged_kv_idx=True,
                multi_ctas_kv_counter_buffer=counter,
            )
        context_rows = metadata.batch_size - metadata.fast_path_rows
        if context_rows:
            token_start = metadata.fast_path_tokens
            row_start = metadata.fast_path_rows
            self._context_attention(
                q[token_start:],
                (k_cache, v_cache),
                self.workspace,
                metadata.block_table[row_start:],
                metadata.seq_lens[row_start:],
                metadata.context_max_query_len,
                self.model_max_length,
                softmax_scale,
                1.0,
                context_rows,
                metadata.cum_seq_lens_q,
                metadata.cum_seq_lens_kv,
                out=out[token_start:],
                kv_layout="NHD",
                enable_pdl=True,
                uses_shared_paged_kv_idx=True,
                causal=True,
                multi_ctas_kv_counter_buffer=counter,
            )
        return out

    def forward_graph(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        view,
        softmax_scale: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Attention of a captured mixed bucket (``runtime.mixed_graph``).

        The decode kernel runs the bucket's row bound first; its padded rows
        have no KV and write only tokens the context kernel then overwrites.
        The context kernel takes the whole bucket with absolute query offsets
        and writes only the tokens of its (padded) rows.
        """
        if out is None:
            out = torch.empty_like(q)
        counter = self._kv_counter if q.shape[1] <= self._KV_COUNTER_MAX_HEADS else None
        if view.rows:
            tokens = view.rows * view.width
            self._decode_attention(
                query=q[:tokens],
                kv_cache=(k_cache, v_cache),
                workspace_buffer=self.workspace,
                block_tables=view.block_table,
                seq_lens=view.decode_seq_lens,
                max_seq_len=self.model_max_length,
                bmm1_scale=softmax_scale,
                bmm2_scale=1.0,
                out=out[:tokens],
                kv_layout="NHD",
                enable_pdl=True,
                backend="auto",
                q_len_per_req=view.width,
                uses_shared_paged_kv_idx=True,
                multi_ctas_kv_counter_buffer=counter,
            )
        self._context_attention(
            q,
            (k_cache, v_cache),
            self.workspace,
            view.context_block_table,
            view.context_seq_lens,
            view.max_query_len,
            self.model_max_length,
            softmax_scale,
            1.0,
            view.context_rows,
            view.context_query_start,
            view.context_pages,
            out=out,
            kv_layout="NHD",
            enable_pdl=True,
            uses_shared_paged_kv_idx=True,
            causal=True,
            multi_ctas_kv_counter_buffer=counter,
        )
        return out


def create_qkv_attention_backend(
    resolved: str, model_max_length: int, max_running_seqs: int
) -> QKVAttentionBackend:
    """Construct the QKV backend selected by configuration validation."""
    resolved = (resolved or "").lower()
    if resolved not in QKV_ATTENTION_BACKENDS:
        raise ValueError(
            f"attention_backend must be one of {QKV_ATTENTION_BACKENDS}, got {resolved!r}."
        )

    backend_cls = {
        "fa4": FA4AttentionBackend,
        "flashinfer": FlashInferAttentionBackend,
        "fa3": FA3AttentionBackend,
        "sdpa": SDPAAttentionBackend,
        "aiter": AiterAttentionBackend,
    }[resolved]
    backend = backend_cls(model_max_length, max_running_seqs)
    # Construction is also used by startup probing and may be followed by a
    # real-kernel rejection plus fallback. Keep candidate attempts out of the
    # default INFO stream; ModelRunner emits one authoritative "Verified"
    # line after smoke testing has selected the runnable backend.
    logger.debug("Probing QKV attention backend: %s (%s)", resolved, torch.cuda.get_device_name())
    return backend


def find_qkv_attention_layers(model):
    """Return the QKV attention helpers contained in ``model``.

    ``QKVAttention`` is deliberately a lightweight helper rather than an
    ``nn.Module``, so it is stored as a plain attribute of registered model
    modules. Inspect those direct attributes instead of relying on a model-wide
    ``use_mla`` flag.
    """
    from gllm.layers.attention.qkv import QKVAttention

    layers = []
    seen = set()
    for module in model.modules():
        for value in vars(module).values():
            if isinstance(value, QKVAttention) and id(value) not in seen:
                seen.add(id(value))
                layers.append(value)
    return layers


def bind_qkv_attention_backend(
    attention_layers, backend: QKVAttentionBackend
) -> int:
    """Inject one shared backend into discovered QKV attention layers."""
    for layer in attention_layers:
        layer.set_backend(backend)
    return len(attention_layers)
