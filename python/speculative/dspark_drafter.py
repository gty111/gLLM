"""DSpark as a drafter of the shared MTP speculative pipeline.

The pipeline (``speculative/mtp.py``) owns verify, acceptance, GDN checkpoint
promotion, relay/async state, GPU input prep, the verify graphs and overlap
(see :class:`gllm.speculative.drafter.Drafter`). DSpark rests on two model
operations:

* ``kv_sync``: after every target forward, write draft K/V for the rows that
  forward consumed. DSpark projects the target's hidden taps (written to a
  persistent sink by the backbone) into its own layers, which live as extra
  layers of the target KV segment and share its page tables and slot
  mapping. Verify windows are written whole; rows past the accepted prefix
  are overwritten by the next window before any draft attention reads them.
* ``propose``: k draft tokens after each request's uncached last token ``x1``, from
  the draft K/V history ``[0, context_len)``; inputs and outputs stay on the
  device, and shapes depend only on the batch size.
"""

import torch

from gllm.runtime.input_kernels import RowField
from gllm.speculative.drafter import DraftRequest, DraftResult, Drafter, smallest_bucket


class DSparkDrafter(Drafter):
    def __init__(self, draft, *, kv_base_layer: int, taps: torch.Tensor):
        self.draft = draft
        self.kv_base_layer = kv_base_layer
        self.taps = taps
        self.kv_views = None
        self.runner = None
        # ``propose`` per verify bucket over the GPU-prep buffers, greedy and
        # top-k-sparse sampled; built by ``capture_graphs``.
        self.greedy_graphs = {}
        self.sampled_graphs = {}

    @property
    def num_kv_layers(self) -> int:
        return len(self.draft.layers)

    @property
    def num_draft_tokens(self) -> int:
        return self.draft.block_size

    def bind_kv(self, segment) -> None:
        """Bind to the target segment once the cache arena exists."""
        self.kv_views = self.draft.kv_layer_views(segment, self.kv_base_layer)

    def kv_sync(self, input_data, num_tokens: int) -> None:
        """Write draft K/V for the last target forward's first ``num_tokens`` rows."""
        positions = input_data.get_position()
        if positions.ndim == 2:  # MRoPE: text positions are identical per axis
            positions = positions[0]
        self.draft.write_context_kv(
            self.taps[:num_tokens],
            positions[:num_tokens],
            input_data.get_slot_mapping()[:num_tokens],
            self.kv_views,
        )

    def propose(self, anchors, context_lens, block_table) -> torch.Tensor:
        return self.draft.propose(anchors, context_lens, block_table, self.kv_views)

    def propose_with(self, anchors, context_lens, block_table, pick) -> torch.Tensor:
        """Proposals drawn by ``pick`` (see ``Qwen38DSpark.chain_proposals``).

        Used for sampled requests: ``pick`` applies the request's sampling
        transform, records the proposal distribution ``q`` for rejection
        sampling, and draws from it.
        """
        hidden = self.draft.noise_hidden(anchors, context_lens, block_table, self.kv_views)
        return self.draft.chain_proposals(self.draft._lm_head[0](hidden), anchors, pick)

    # Pipeline interface
    def has_graph(self, n, *, sampled, sparse):
        if not sampled:
            graphs = self.greedy_graphs
        elif sparse:
            graphs = self.sampled_graphs
        else:
            return False  # dense q drafts eagerly
        return any(b >= n for b in graphs)

    def sync_kv(self, input_data, target_hidden, num_tokens, *,
                num_verify_rows, tail_seqs, tail_next_tokens):
        # Draft K/V comes from the target's hidden taps, not shifted tokens.
        self.kv_sync(input_data, num_tokens)

    def capture_verify_kv(self, input_data, target_hidden, bucket, qlen):
        self.kv_sync(input_data, bucket * qlen)

    def capture_graphs(self, memory_pool, stream):
        """Capture ``propose`` per verify bucket over GPU-prep buffers.

        Inputs are the staged anchor (``x1``), context length and page table
        of :class:`MtpGpuPrep`, which a chained overlap step overwrites from
        the predecessor's device state, so drafting never touches the host.
        Padding rows (context 1, dummy page) produce discarded proposals.
        """
        r = self.runner
        gp = r._mtp_gpu_prep
        # One draft graph per verify graph: a step drafts and verifies at the
        # same bucket.
        buckets = sorted(r._verify_capture_sizes())
        if not r._mtp_verify_graph or gp is None or not buckets:
            return
        self._drafts = torch.zeros(
            (buckets[-1], self.num_draft_tokens), dtype=torch.int64, device=gp.device
        )
        block_table = gp.enable_block_table()
        gp.fill_padding()
        block_table.fill_(r.memory_manager.dummy_page or 0)
        for bucket in buckets:
            args = (gp.x1_gpu(bucket), gp.ctx_gpu(bucket), block_table[:bucket])
            self._drafts[:bucket].copy_(self.propose(*args))  # warm up
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph=graph, pool=memory_pool, stream=stream):
                self._drafts[:bucket].copy_(self.propose(*args))
            self.greedy_graphs[bucket] = graph
        if r._mtp_can_sample:
            self._capture_sampled_graphs(memory_pool, stream, buckets)

    def _capture_sampled_graphs(self, memory_pool, stream, buckets):
        """Sampled (top-k-sparse) DSpark drafts per bucket, recording ``q``.

        Sampling parameters come from static buffers filled per step; draws
        use Gumbel-max on the default CUDA generator, which graphs replay with
        fresh randomness. Unrestricted ``top_k`` (dense ``q``) runs eagerly.
        """
        r = self.runner
        gp = r._mtp_gpu_prep
        dev = gp.device
        block_table = gp.enable_block_table()
        rows, k = buckets[-1], self.num_draft_tokens
        k_pad = min(r._sparse_kpad_capture, r.memory_manager.vocab_size)
        self._temp = torch.ones((rows, 1), dtype=torch.float32, device=dev)
        self._topk = torch.ones(rows, dtype=torch.int32, device=dev)
        self._topp = torch.ones(rows, dtype=torch.float32, device=dev)
        self._sampled_drafts = torch.zeros((rows, k), dtype=torch.int64, device=dev)
        self._qv = torch.zeros((rows, k, k_pad), dtype=torch.float32, device=dev)
        self._qi = torch.zeros((rows, k, k_pad), dtype=torch.int64, device=dev)
        self._qd = torch.zeros((rows, k), dtype=torch.float32, device=dev)

        def run(bucket):
            record = []
            pick = self._sparse_pick(
                self._temp[:bucket], self._topk[:bucket], self._topp[:bucket],
                k_pad, record,
            )
            drafts = self.propose_with(
                gp.x1_gpu(bucket), gp.ctx_gpu(bucket), block_table[:bucket], pick,
            )
            self._sampled_drafts[:bucket].copy_(drafts)
            vals, idx, drawn = (torch.stack(part, dim=1) for part in zip(*record))
            self._qv[:bucket].copy_(vals)
            self._qi[:bucket].copy_(idx)
            self._qd[:bucket].copy_(drawn)

        for bucket in buckets:
            run(bucket)  # warm up
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph=graph, pool=memory_pool, stream=stream):
                run(bucket)
            self.sampled_graphs[bucket] = graph

    def _sparse_pick(self, temps, top_ks, top_ps, k_pad, record):
        """Sampler over the top-k-sparse proposal distribution; records ``q``."""
        r = self.runner

        def pick(logits):
            vals, idx = r._mtp_sparse_probs(logits, temps, top_ks, top_ps, k_pad)
            column = r._gumbel_argmax(vals).unsqueeze(1)
            record.append((vals, idx, vals.gather(1, column).squeeze(1)))
            return idx.gather(1, column).squeeze(1)
        return pick

    def _dense_pick(self, temps, top_ks, top_ps, q):
        """Sampler over the full-vocabulary proposal distribution.

        Writes position ``j``'s distribution into ``q[:, j]`` (``[nd, k,
        vocab]``, allocated once: stacking per-position copies would hold q
        twice).
        """
        r = self.runner
        positions = iter(range(q.shape[1]))

        def pick(logits):
            dist = q[:, next(positions)]
            dist.copy_(r._mtp_probs_static(logits, temps, top_ks, top_ps))
            return r._gumbel_argmax(dist)
        return pick

    def draft_step(self, request: DraftRequest) -> DraftResult:
        """DSpark drafts ``[nd, k]`` on the device for this verify step.

        Sampled batches return the actual proposal distribution q alongside
        the draws. Target p follows ordinary sampling independently of q.
        """
        r, req = self.runner, request
        decode_seqs, sampled, sparse = req.seqs, req.sampled, req.sparse
        nd = len(decode_seqs)
        dev = req.x1_gpu.device
        if sampled:
            temps, top_ks, top_ps = r._mtp_sample_params(decode_seqs, dev)
            graphs = self.sampled_graphs if sparse else {}
        else:
            graphs = self.greedy_graphs
        bucket = smallest_bucket(graphs, nd)
        if bucket is not None:
            # Stages anchor/context/page tables once; the verify graph of the
            # same bucket reuses this staging (memoized per step and bucket).
            r._mtp_gpu_prep_batch(decode_seqs, req.x1_tokens, bucket)
            if not sampled:
                graphs[bucket].replay()
                return DraftResult(drafts_gpu=self._drafts[:nd])
            self._temp[:nd, 0].copy_(temps.squeeze(1))
            self._topk[:nd].copy_(top_ks)
            self._topp[:nd].copy_(top_ps)
            if bucket > nd:  # padded rows: neutral, discarded parameters
                self._temp[nd:bucket].fill_(1.0)
                self._topk[nd:bucket].fill_(1)
                self._topp[nd:bucket].fill_(1.0)
            graphs[bucket].replay()
            return DraftResult(drafts_gpu=self._sampled_drafts[:nd], q=r._q_sparse(
                self._qv[:nd].clone(), self._qi[:nd].clone(), self._qd[:nd].clone(),
            ))
        async_state = r._mtp_async_state
        if (
            req.x1_is_gpu and async_state is not None
            and async_state.matches([s.seq_id for s in decode_seqs])
        ):
            context_lens = async_state.context_lens[:nd]
        else:
            context_lens = torch.tensor(
                req.ctx_lens, dtype=torch.int32
            ).to(dev, non_blocking=True)
        # Block table straight from the shared device page tables, at the
        # rows and page counts the step's plan names (already on the device).
        plan, step = r._mtp_staged(nd)
        width = int(plan.meta[:nd, RowField.PAGES].max())
        block_table = torch.empty((nd, width), dtype=torch.int32, device=dev)
        r.input_data.page_tables.gather_block_table(
            step.meta[:nd, RowField.TABLE], step.meta[:nd, RowField.PAGES], block_table
        )
        anchors = req.x1_gpu[:nd]
        if not sampled:
            return DraftResult(drafts_gpu=self.propose(anchors, context_lens, block_table))
        if sparse:
            record = []
            pick = self._sparse_pick(temps, top_ks, top_ps, r._mtp_kpad(decode_seqs), record)
            drafts = self.propose_with(anchors, context_lens, block_table, pick)
            return DraftResult(drafts_gpu=drafts, q=r._q_sparse(
                *(torch.stack(part, dim=1) for part in zip(*record))))
        q = torch.empty(
            (nd, self.draft.block_size, r.memory_manager.vocab_size),
            dtype=torch.float32, device=dev,
        )
        pick = self._dense_pick(temps, top_ks, top_ps, q)
        drafts = self.propose_with(anchors, context_lens, block_table, pick)
        return DraftResult(drafts_gpu=drafts, q=r._q_dense(q))
