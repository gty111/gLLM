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

from functools import cached_property
from typing import Optional

import torch

from gllm.runtime.input_kernels import RowField
from gllm.speculative.drafter import DraftRequest, DraftResult, Drafter
from gllm.layers.sampling_kernels import ProposalDist


class TargetTaps:
    """The target hidden states the draft reads, projected on their way.

    Every pipeline stage projects the taps of its own layers and adds what
    the stages before it sent, so one hidden-sized tensor per token travels
    with the activations however many layers are tapped.
    """

    def __init__(self, fc, sink: torch.Tensor, received: Optional[torch.Tensor]):
        self.fc = fc
        # ``[max_tokens, taps * H]``, written by every target forward.
        self.sink = sink
        # The sum of the earlier stages; ``None`` on the first.
        self.received = received

    def context(self, num_tokens: int) -> torch.Tensor:
        """The projections up to this stage (this TP rank's share of them)
        for the last forward's first ``num_tokens`` rows."""
        context = self.fc(self.sink[:num_tokens])
        return context if self.received is None else context + self.received[:num_tokens]


class DSparkDrafter(Drafter):
    def __init__(self, draft, *, kv_base_layer: int, taps: TargetTaps):
        super().__init__()
        self.draft = draft
        self.kv_base_layer = kv_base_layer
        self.taps = taps
        self.kv_views = None
        self.runner = None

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
        self.draft.write_context_kv(
            self.taps.context(num_tokens),
            # The draft counts tokens, also through an image.
            input_data.positions[:num_tokens],
            input_data.get_slot_mapping()[:num_tokens],
            self.kv_views,
        )

    def propose(self, anchors, context_lens, block_table) -> torch.Tensor:
        return self.draft.propose(anchors, context_lens, block_table, self.kv_views)

    def propose_with(self, anchors, context_lens, block_table, pick) -> torch.Tensor:
        """Proposals drawn by ``pick`` (see ``DSparkDraftModel.chain_proposals``).

        Used for sampled requests: ``pick`` applies the request's sampling
        transform, records the proposal distribution ``q`` for rejection
        sampling, and draws from it.
        """
        hidden = self.draft.noise_hidden(anchors, context_lens, block_table, self.kv_views)
        return self.draft.chain_proposals(self.draft._lm_head[0](hidden), anchors, pick)

    # Pipeline interface
    @cached_property
    def penalty_buffers(self):
        """The history masks and penalties an accept graph reads
        (``MtpPipelineMixin``)."""
        mm, rows = self.runner.memory_manager, max(self.runner.capture_sizes)
        device = self.runner.output_hidden_states.device
        return (torch.ones((rows, mm.vocab_size), dtype=mm.dtype, device=device),
                torch.ones(rows, dtype=mm.dtype, device=device))

    def sync_kv(self, input_data, target_hidden, num_tokens, *,
                num_verify_rows, tail_seqs, tail_next_tokens):
        # Draft K/V comes from the target's hidden taps, not shifted tokens.
        self.kv_sync(input_data, num_tokens)

    def capture_verify_kv(self, input_data, target_hidden, bucket, qlen):
        self.kv_sync(input_data, bucket * qlen)

    def capture_graphs(self, pool):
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

        def propose(bucket):
            self._drafts[:bucket].copy_(self.propose(
                gp.x1_gpu(bucket), gp.ctx_gpu(bucket), block_table[:bucket]))

        self._capture_proposals(propose, buckets, pool, sampled=False)
        self._capture_sampled_graphs(pool, buckets)

    def _capture_proposals(self, propose, buckets, pool, *, sampled):
        graphs = self.graphs(sampled=sampled)
        for bucket in buckets:
            propose(bucket)  # warm up
            graphs.capture(bucket, lambda: propose(bucket), pool)

    def _capture_sampled_graphs(self, pool, buckets):
        """Sampled DSpark drafts per bucket, recording ``q``.

        Sampling parameters come from static buffers filled per step; draws
        use the default CUDA generator, which graphs replay with fresh
        randomness.
        """
        r = self.runner
        gp = r._mtp_gpu_prep
        dev = gp.device
        block_table = gp.enable_block_table()
        rows, k = buckets[-1], self.num_draft_tokens
        self._temp = torch.ones(rows, dtype=torch.float32, device=dev)
        self._topk = torch.ones(rows, dtype=torch.int32, device=dev)
        self._topp = torch.ones(rows, dtype=torch.float32, device=dev)
        self._sampled_drafts = torch.zeros((rows, k), dtype=torch.int64, device=dev)
        self._q = ProposalDist.zeros(
            rows, k, r.memory_manager.vocab_size, r.memory_manager.dtype, dev)

        def propose(bucket):
            pick = self._sampled_pick(
                self._q, self._temp[:bucket], self._topk[:bucket], self._topp[:bucket])
            self._sampled_drafts[:bucket].copy_(self.propose_with(
                gp.x1_gpu(bucket), gp.ctx_gpu(bucket), block_table[:bucket], pick,
            ))

        self._capture_proposals(propose, buckets, pool, sampled=True)

    def _sampled_pick(self, q, temps, top_ks, top_ps):
        """Sampler of the chain's successive positions, recorded in ``q``.
        TP ranks take rank 0's draws: their generators may differ."""
        positions = iter(range(q.probs.shape[0]))
        return lambda logits: self.runner._mtp_bcast_tp(
            q.draw(next(positions), logits, temps, top_ks, top_ps))

    def draft_step(self, request: DraftRequest) -> DraftResult:
        """DSpark drafts ``[nd, k]`` on the device for this verify step.

        Sampled batches return the actual proposal distribution q alongside
        the draws. Target p follows ordinary sampling independently of q.
        """
        r, req = self.runner, request
        decode_seqs, sampled = req.seqs, req.sampled
        nd = len(decode_seqs)
        dev = req.x1.device
        if sampled:
            temps, top_ks, top_ps = req.sampling or r._mtp_sample_params(nd)
        graphs = self.graphs(sampled=sampled)
        bucket = graphs.bucket_for(nd)
        if bucket is not None:
            # Stages anchor/context/page tables once; the verify graph of the
            # same bucket reuses this staging (memoized per step and bucket).
            if req.prepare is not None:
                req.prepare(bucket)
            else:
                r._mtp_gpu_prep_batch(decode_seqs, bucket)
            if not sampled:
                graphs[bucket].replay()
                return DraftResult(drafts=self._drafts[:nd])
            self._temp[:nd].copy_(temps)
            self._topk[:nd].copy_(top_ks)
            self._topp[:nd].copy_(top_ps)
            if bucket > nd:  # padded rows: neutral, discarded parameters
                self._temp[nd:bucket].fill_(1.0)
                self._topk[nd:bucket].fill_(1)
                self._topp[nd:bucket].fill_(1.0)
            graphs[bucket].replay()
            # The accept reads these views on this stream, before the next
            # draft overwrites them.
            return DraftResult(drafts=self._sampled_drafts[:nd], q=self._q.rows(0, nd))
        # Block table straight from the shared device page tables, at the
        # rows and page counts the step's plan names (already on the device).
        plan, step = r._mtp_staged(nd)
        width = int(plan.meta[:nd, RowField.PAGES].max())
        block_table = torch.empty((nd, width), dtype=torch.int32, device=dev)
        r.input_data.page_tables.gather_block_table(
            step.meta[:nd, RowField.TABLE], step.meta[:nd, RowField.PAGES], block_table
        )
        if not sampled:
            return DraftResult(drafts=self.propose(req.x1, req.contexts, block_table))
        q = ProposalDist.zeros(nd, self.num_draft_tokens, r.memory_manager.vocab_size,
                               r.memory_manager.dtype, dev)
        drafts = self.propose_with(req.x1, req.contexts, block_table,
                                   self._sampled_pick(q, temps, top_ks, top_ps))
        return DraftResult(drafts=drafts, q=q)
