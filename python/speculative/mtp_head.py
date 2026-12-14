"""The target model's own MTP head as a drafter of the shared pipeline.

The head is one decoder layer that reads the target hidden state and the
embedding of the next token. It drafts autoregressively: ``k`` single-token
steps, each feeding its token and post-block hidden state into the next. It
owns one KV layer of the target segment, which :meth:`MtpHeadDrafter.sync_kv`
refreshes after every target forward from the token stream shifted left by
one.
"""

from typing import Dict

import torch
from logger import logger
from tqdm import tqdm

from gllm.distributed.parallel_state import get_local_rank, is_first_pp_rank
from gllm.runtime.forward_metadata import ForwardMetadataPlan
from gllm.runtime.input_data import InputData, RowLayout
from gllm.runtime.piecewise_cuda_graph import PiecewiseGraphRunner
from gllm.speculative.drafter import DraftRequest, DraftResult, Drafter, smallest_bucket
from gllm.speculative.gpu_prep import MTP_DRAFT_POS_OFFSET
from gllm.speculative.repetition_penalty import apply_speculative_penalties



def _has_media(seq) -> bool:
    """Whether a request's prompt carries media (on a later pipeline stage
    only its media inputs are known)."""
    return (getattr(seq, "_media", None) is not None
            or getattr(seq, "mm_contents", None) is not None)

class MtpHeadDrafter(Drafter):
    def __init__(self, runner):
        self.attach(runner)
        # Draft CUDA graphs per decode bucket; every graph holds the whole
        # k-step chain.
        self.greedy_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.sampled_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        # Top-k-sparse sampled steps; see ``_step_forward_sampled_sparse``.
        self.sampled_sparse_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self.penalty_graphs = {mode: {} for mode in ("greedy", "dense", "sparse")}
        self._capture_penalty = False
        # Slot of ``_d_q*_steps`` the sampled step writes its q into; fixed
        # per chain step at capture time.
        self._q_slot = 0
        # Static buffers + the aliasing ``InputData``, built at capture time.
        self.input = None
        # Piecewise graphs of the KV refresh, following the target's mixed
        # forward bucket for bucket (``follow_piecewise``).
        self.kv_runner = None

    # Pipeline interface
    def has_graph(self, n, *, sampled, sparse):
        if not self.runner._mtp_draft_graph:
            return False
        if not sampled:
            graphs = self.greedy_graphs
        else:
            graphs = self.sampled_sparse_graphs if sparse else self.sampled_graphs
        return any(b >= n for b in graphs)

    def draft_step(self, request: DraftRequest) -> DraftResult:
        r, req = self.runner, request
        if req.sampled:
            # Prefer the captured Gumbel-max graph (all k draft forwards,
            # sampling and TP token broadcasts in-graph); fall back to eager
            # when graphs are off or the batch exceeds the max bucket. Both
            # draw from q and keep the per-step q dist for accept.
            graphs = self.sampled_sparse_graphs if req.sparse else self.sampled_graphs
            if r._mtp_draft_graph and graphs and req.nd <= max(graphs):
                return self._chain_graph(req)
            drafts, q = self._chain_eager(
                req.seqs, req.ctx_lens, req.x1, req.hidden, req.k, req.nd,
                gen=req.gen, sparse=req.sparse,
            )
            return DraftResult(drafts=drafts, q=q)
        if r._mtp_draft_graph and r.capture_sizes and req.nd <= max(r.capture_sizes):
            return self._chain_graph(req)
        return DraftResult(drafts=self._chain_eager(
            req.seqs, req.ctx_lens, req.x1, req.hidden, req.k, req.nd,
        ))

    # The head is a full-attention decoder layer that owns one KV layer
    # (``kv_layer_id == num_kv_layers``) of the SHARED paged arena and attends
    # over the sequence's whole context. The arena is allocated with
    # ``torch.empty`` and its pages are recycled between requests, so any
    # position the head never wrote returns a previous tenant's KV -- a state
    # validity bug, not merely a weak draft. Every target forward therefore
    # replays the head over the tokens it just consumed (vLLM's drafter "first
    # pass"), which also rewrites the entries of accepted draft tokens from the
    # target's hidden states instead of the draft chain's own.
    #
    # Entry convention (EAGLE / vLLM): the entry at position ``p`` is the pair
    # ``(target_hidden[p], embed(token[p+1]))`` and its output predicts
    # ``token[p+2]``. The head therefore consumes the token stream shifted
    # left by one, and a draft step for a context of length ``ctx`` writes at
    # ``ctx-1`` (``MTP_DRAFT_POS_OFFSET``).

    def kv_sync_active(self, input_data):
        r = self.runner
        if getattr(r.model, "mtp", None) is None:
            return False
        mm_seqs = [s for s in input_data.seqs if _has_media(s)]
        first = input_data.num_decode_rows()
        mm_prefills = [first + i for i, s in enumerate(input_data.seqs[first:])
                       if _has_media(s)]
        visual_chunks = getattr(r, "_mtp_prefill_visual", {})
        if mm_seqs and (
            not is_first_pp_rank()
            or not getattr(r.model.mtp, "supports_visual_inputs", False)
            or any(visual_chunks.get(row) is None for row in mm_prefills)
        ):
            # The last PP rank must own the shifted visual rows. Partial
            # encoder delivery may also lack the next chunk's first row.
            if not r._mtp_kv_sync_mm_warned:
                r._mtp_kv_sync_mm_warned = True
                logger.warning(
                    "MTP head KV sync lacks shifted visual embeddings for this "
                    "backend, pipeline stage, or partial encoder result."
                )
            return False
        return True

    def sync_kv(self, input_data, target_hidden, num_tokens, *,
                num_verify_rows, tail_seqs, tail_next_tokens):
        """Refresh the draft head's KV layer from a target batch.

        The head reuses the batch's existing positions / ``slot_mapping`` /
        page tables, so the only thing rebuilt is the token stream it consumes:
        a global left shift, plus a per-row boundary fixup.

        * ``num_verify_rows`` leading rows are uniform MTP verify rows.  Their
          shift is exact inside the row; the value that lands on each row's
          LAST position is a don't-care because that position is at or past the
          step's acceptance point, and the next draft chain overwrites it
          before any attention reads it.
        * ``tail_seqs`` are the ordinary (prefill / decode) rows that follow.
          Their last position takes the next prompt token at a chunk boundary,
          or the token the target just sampled once the prompt is finished.

        The head's forward output is unused; only its cache updates matter.
        """
        r = self.runner
        ntok = num_tokens
        if ntok > r._mtp_staging.refresh_tokens.numel():
            return
        if target_hidden.shape[0] < ntok:
            return
        qsl_cpu = input_data.query_start_loc_cpu
        tail_seqs = list(tail_seqs)
        if tail_seqs:
            if qsl_cpu is None or qsl_cpu.shape[0] < num_verify_rows + len(tail_seqs) + 1:
                return
            if len(tail_seqs) > r._mtp_staging.capacity:
                return

        shifted = r._mtp_staging.refresh_tokens[:ntok]
        tokens = input_data.tokens[:ntok]
        if ntok > 1:
            shifted[:-1].copy_(tokens[1:])
        shifted[-1:].fill_(1)

        if tail_seqs:
            gpu_next = tail_next_tokens if torch.is_tensor(tail_next_tokens) else None
            host_next = None
            if gpu_next is None:
                host_next = (
                    list(tail_next_tokens) if tail_next_tokens is not None else []
                )
            patches = []
            gpu_pairs = []
            # The plan names the token after each row that stops short of
            # its prompt end: a chunk boundary.
            nexts = input_data.row_next_cpu
            for j in range(len(tail_seqs)):
                row = num_verify_rows + j
                last = int(qsl_cpu[row + 1]) - 1
                if not 0 <= last < ntok:
                    return
                if nexts[row] >= 0:
                    patches.append((last, int(nexts[row])))
                elif gpu_next is not None:
                    gpu_pairs.append((last, j))
                else:
                    patches.append((last, int(host_next[j])))
            r._mtp_staging.patch_shifted_tokens(
                shifted, patches, gpu_next, gpu_pairs
            )

        head = r.model.mtp
        write_kv = getattr(head, "write_kv", None)
        visual_inputs = r._mtp_shifted_visual_inputs(input_data)
        r._mtp_prefill_visual = {}
        if visual_inputs is None and self._replay_kv(input_data, target_hidden[:ntok]):
            return
        if write_kv is None:
            # A replayed graph leaves the Python-side attention plan empty.
            r._prepare_attention_metadata(input_data)
            write_kv = head.forward
        if visual_inputs is None:
            write_kv(input_data, target_hidden[:ntok], shifted)
        else:
            write_kv(input_data, target_hidden[:ntok], shifted, visual_inputs=visual_inputs)

    def follow_piecewise(self, target):
        """Capture the KV refresh next to the target's mixed forward.

        The refresh reads the target's output in place and its token stream
        from the fixed ``refresh_tokens`` buffer, so each target bucket gets a
        refresh graph with no copy in between. Heads whose blocks have no
        piecewise boundaries stay eager: their dynamic cores would be baked
        into the graph. The graph runs the head's full forward, whose layers
        know how to run under a step layout; a model's ``write_kv`` shortcut
        may read per-step state, so it stays on the eager path.
        """
        r = self.runner
        head = getattr(r.model, "mtp", None)
        if head is None or not any(
            getattr(m, "supports_piecewise_cuda_graph", False) for m in head.modules()
        ):
            return None
        tokens = r._mtp_staging.refresh_tokens
        if tokens.numel() < target.capture_sizes[-1]:
            return None
        # Capture embeds the whole bucket: every id must be in range.
        tokens.zero_()

        def forward(input_data, hidden):
            return head.forward(input_data, hidden, tokens[: hidden.shape[0]])

        self.kv_runner = PiecewiseGraphRunner.follow(target, forward)
        logger.info("MTP head KV refresh: piecewise graphs follow the mixed buckets")
        return self.kv_runner

    def _replay_kv(self, input_data, hidden) -> bool:
        """Run the refresh on its piecewise graph; ``False`` to stay eager."""
        runner = self.kv_runner
        if runner is None or not runner.can_run(hidden.shape[0]):
            return False
        layout = runner.mixed_graph
        if layout is None or not (layout.attention or layout.sequences):
            # The attention core breaks out of the graph and reads the plan.
            self.runner._prepare_attention_metadata(input_data)
        return runner.run(input_data, hidden) is not None

    def capture_verify_kv(self, input_data, target_hidden, bucket, qlen):
        """Fold the post-verify head KV pass into the verify graph.

        The verify token buffer, target hidden buffer and attention metadata
        are already static. Capture the head's cache update in the same graph
        to avoid launching it separately on every speculative step.

        The shift is exact inside a row; the value landing on each row's last
        column is a don't-care (that position is at or past the acceptance
        point and the next draft chain rewrites it before reading it).
        """
        r = self.runner
        ntok = bucket * qlen
        if ntok > r._mtp_staging.refresh_tokens.numel():
            return
        src = input_data.tokens[:ntok].view(bucket, qlen)
        shifted = r._mtp_staging.refresh_tokens[:ntok].view(bucket, qlen)
        shifted[:, :-1].copy_(src[:, 1:])
        shifted[:, -1].fill_(1)
        head = r.model.mtp
        write_kv = getattr(head, "write_kv", head.forward)
        write_kv(input_data, target_hidden[:ntok], shifted.reshape(-1))

    # Draft chains
    @torch.inference_mode()
    def _chain_eager(
        self, decode_seqs, ctx_lens, x1, hidden, k, nd, gen=None, sparse=False
    ):
        """Eager k-step MTP draft chain (fallback / graph-disabled path).

        One per-step D2H (``.tolist()``) instead of a ``.item()`` per token --
        unavoidable in the eager path since the next step's positions/slots are
        rebuilt from python token_ids each step.

        Two modes, differing only in how each step's draft token is picked (the
        ``sample_step`` closure below; the seq-state advance, ``prepare_input``,
        ``mtp.forward`` and penalty application are shared):

        * **greedy** (``gen=None``): argmax. Returns ``drafts`` = per-seq
          ``[d1..dk]`` (CPU ints).
        * **sampled** (``gen`` given, rejection mode): draws each draft token
          from the per-seq transformed distribution ``q`` and records that ``q``
          so the accept step can compute ``min(1, p/q)`` and the residual
          ``(p-q)+``. Returns ``(drafts, q)`` where ``q`` is an
          :class:`MtpQDist` -- sparse (top-k support) when ``sparse``, dense
          ``[nd, k, vocab]`` otherwise.
        """
        r = self.runner
        mtp = r.model.mtp
        dev = hidden.device
        drafts_cols = [[] for _ in range(nd)]
        tok = torch.tensor(x1, device=dev, dtype=torch.int64)
        cur_hidden = hidden
        sampled = gen is not None
        q_steps, qv_steps, qi_steps, qd_steps = [], [], [], []
        q_all = None
        penalties = getattr(r, "_mtp_penalties", None)
        penalty_history = penalties.history.clone() if penalties is not None else None

        if not sampled:
            def sample_step(logits):
                return logits.argmax(dim=-1).to(torch.int64)
        elif sparse:
            temps, top_ks, top_ps = r._mtp_sample_params(decode_seqs, dev)
            k_pad = r._mtp_kpad(decode_seqs)

            def sample_step(logits):
                qv, qi = r._mtp_sparse_probs(logits, temps, top_ks, top_ps, k_pad)
                col = torch.multinomial(qv, num_samples=1, generator=gen)
                tok = qi.gather(1, col).squeeze(1).to(torch.int64)
                tok = r._mtp_bcast_tp(tok)
                # After the TP broadcast the drawn token may come from rank 0, so
                # look its probability up by id rather than by column.
                qd = (qv * (qi == tok.unsqueeze(1)).to(qv.dtype)).sum(dim=1)
                qv_steps.append(qv)
                qi_steps.append(qi)
                qd_steps.append(qd)
                return tok
        else:
            def sample_step(logits):
                q = r._mtp_probs_from_logits(logits, decode_seqs)  # [nd, vocab]
                tok = (
                    torch.multinomial(q, num_samples=1, generator=gen)
                    .squeeze(1)
                    .to(torch.int64)
                )
                tok = r._mtp_bcast_tp(tok)
                # Written step by step: stacking k per-step copies would hold
                # q twice.
                nonlocal q_all
                if q_all is None:
                    q_all = q.new_empty((nd, k, q.shape[-1]))
                q_all[:, len(q_steps)].copy_(q)
                q_steps.append(tok)
                return tok

        # The draft rows read and write KV through the requests' own rows,
        # which the step's plan names, and cover its verify window.
        layout = RowLayout.of_plan(r._mtp_staged(nd)[0], nd)
        for j in range(k):
            # One query per request at its shifted draft position. That
            # position can lie inside a request's prompt on its first decode,
            # so the decode partition is the caller's, not re-inferred.
            r.prepare_input(decode_seqs, rows=(
                [ctx_lens[i] + j + MTP_DRAFT_POS_OFFSET for i in range(nd)],
                [[x1[i] if j == 0 else drafts_cols[i][-1]] for i in range(nd)],
            ), num_decodes=nd, layout=layout)
            # ``mtp.forward`` reaches the same attention backend as an ordinary
            # model forward.  The graph path prepares its static draft plan in
            # ``_step_forward*``; eager fallback must prepare the dynamic
            # plan after every ``prepare_input`` as well.
            r._prepare_attention_metadata(r.input_data)
            out_hidden = mtp.forward(r.input_data, cur_hidden, tok)
            logits = mtp.logits_from_hidden(out_hidden)
            if penalties is not None:
                apply_speculative_penalties(
                    logits, penalty_history, penalties.values, tok[:, None], update_history=True,
                )
            # Sampled mode: draw one draft token per seq from q (TP-synced
            # generator), then broadcast TP-rank-0's picks so every rank feeds
            # the SAME token into the next draft forward (multinomial isn't
            # TP-deterministic).
            tok = sample_step(logits)
            tok_cpu = tok.tolist()
            for i in range(nd):
                drafts_cols[i].append(tok_cpu[i])
            cur_hidden = out_hidden
        if not sampled:
            return drafts_cols
        if sparse:
            return drafts_cols, r._q_sparse(
                torch.stack(qv_steps, dim=1),
                torch.stack(qi_steps, dim=1),
                torch.stack(qd_steps, dim=1),
            )
        return drafts_cols, r._q_dense(q_all)

    @torch.inference_mode()
    def _chain_graph(self, req: DraftRequest) -> DraftResult:
        """CUDA-graph k-step MTP draft chain.

        The captured graphs (:meth:`capture_graphs`) read static buffers:
        ``mtp.forward`` takes the head's ``prev_hidden``/``input_ids`` from
        ``self._d_hidden``/``self._d_tok`` and writes its token to
        ``self._d_next_tok`` and post-block hidden to ``self._d_out_hidden``.
        Between draft positions tok/hidden/positions/slot_mapping/seq_lens
        advance **in place on the GPU** (``_chain_steps``).

        * **greedy**: one graph holds all k steps and their advances, so the
          chain is a single replay. The drafts stay on the device --
          materializing them here is a blocking D2H (~0.55 ms at nd=64).
        * **sampled** (rejection mode): the Gumbel-max sampled draft
          (top-k-sparse variant when ``sparse``), also one replay. Each step
          writes its ``q`` into its own slot of the static ``_d_q*_steps``
          buffers. Under TP each step broadcasts rank 0's drawn token inside
          the graph, since the captured default-generator RNG is not
          guaranteed identical across ranks. The accept step consumes the
          device drafts and an :class:`MtpQDist` without materializing CPU
          token lists.

        KV pages for the whole speculative window were pre-allocated once by
        ``_mtp_decode``, so the page tables are frozen for this step. Falls
        back to the eager chain when no captured bucket fits.
        """
        r = self.runner
        decode_seqs, ctx_lens, x1, hidden = req.seqs, req.ctx_lens, req.x1_tokens, req.hidden
        k, nd, sampled, sparse = req.k, req.nd, req.sampled, req.sparse
        dev = hidden.device

        # Smallest captured bucket >= nd. ``sparse``: every request restricts
        # top_k, so the batch can use the captured top-k-sparse draft step (one
        # topk instead of a full-vocab softmax + two renorm passes per step).
        penalties = getattr(r, "_mtp_penalties", None)
        if not sampled:
            graphs = self.greedy_graphs
            if penalties is not None:
                graphs = self.penalty_graphs["greedy"]
        else:
            graphs = self.sampled_sparse_graphs if sparse else self.sampled_graphs
            if penalties is not None:
                graphs = self.penalty_graphs["sparse" if sparse else "dense"]
        bucket = smallest_bucket(graphs, nd)
        if bucket is None:
            # Fall back to eager if this batch size wasn't captured at init.
            if not sampled:
                return DraftResult(drafts=self._chain_eager(
                    decode_seqs, ctx_lens, x1, hidden, k, nd
                ))
            gen = r._mtp_rng_step(dev)
            drafts, q = self._chain_eager(
                decode_seqs, ctx_lens, x1, hidden, k, nd, gen=gen, sparse=sparse
            )
            return DraftResult(drafts=drafts, q=q)
        g = graphs[bucket]
        if penalties is not None:
            self._stage_penalties(penalties, nd, bucket)

        # Fill the static draft-input buffers IN PLACE for this step (the captured
        # graph reads these exact buffers). Padded rows [nd:bucket] are written
        # as dummy rows by the GPU prep (no throwaway ``GenerationSequence`` objects).
        gp = r._mtp_gpu_prep_batch(decode_seqs, x1, bucket)
        ForwardMetadataPlan.uniform_gpu(
            num_rows=bucket,
            qlen=1,
            is_mtp_verify=False,
        ).materialize(
            self.input,
            gp.draft_materializer(seqs=decode_seqs),
        )
        self._d_nd = bucket
        # x1 already sits in the staged metadata on the device -> D2D copy
        # instead of another pageable H2D of the host ``x1`` list.
        self._d_tok[:nd].copy_(gp.x1_gpu(nd))
        if bucket > nd:
            self._d_tok[nd:bucket].zero_()
        self._d_hidden[:nd].copy_(hidden)
        if bucket > nd:
            self._d_hidden[nd:bucket].zero_()
        if sampled:
            # Fill per-seq sampling params into the static buffers the graph
            # reads. Via the pinned staging (D2D copies here) -- the previous
            # ``torch.tensor(list, device=cuda)`` form was three pageable H2Ds,
            # i.e. three implicit stream syncs per draft chain.
            _temps, _top_ks, _top_ps = r._mtp_sample_params(decode_seqs, dev)
            self._d_temp[:nd, 0].copy_(_temps.squeeze(1))
            self._d_topk[:nd].copy_(_top_ks)
            self._d_topp[:nd].copy_(_top_ps)
            if bucket > nd:  # padded rows: harmless greedy-ish params
                self._d_temp[nd:bucket].fill_(1.0)
                # ``top_k = 1`` (not ``vocab``): on the sparse path an
                # unrestricted ``top_k`` clamps the tie threshold to the last
                # column of the window, which always trips the tie-overflow
                # counter. Padded rows' output is discarded, so pick the value
                # that keeps the diagnostic meaningful.
                self._d_topk[nd:bucket].fill_(1)
                self._d_topp[nd:bucket].fill_(1.0)

        # The graph holds the whole k-step chain (see ``_chain_steps``): one
        # replay drafts every position. Drafts stay on the device; reading
        # them here would wait for the chain and break launch-current /
        # collect-previous overlap before target verification.
        g.replay()
        drafts_gpu = self._d_drafts[:nd, :k]
        if not sampled:
            return DraftResult(drafts_gpu=drafts_gpu)
        # Step j wrote its q into slot j; accept reads these views later on
        # the same stream, before the next chain overwrites them.
        if sparse:
            q = r._q_sparse(
                self._d_qv_steps[:nd, :k],
                self._d_qi_steps[:nd, :k],
                self._d_qd_steps[:nd, :k],
            )
        else:
            q = r._q_dense(self._d_q_steps[:nd, :k])
        return DraftResult(drafts_gpu=drafts_gpu, q=q)

    def _chain_steps(self, bucket, k, step):
        """Run ``step(j)`` for the k draft positions, advancing the static
        draft inputs on the device between steps.

        Captured as one graph for every draft mode (greedy, sampled, with or
        without penalties).
        """
        r = self.runner
        page_sz = r.memory_manager.page_size
        inp = self.input
        base_pos = self._d_base_pos[:bucket]
        base_pos.copy_(inp.positions[:bucket])
        block_table = inp.block_table[:bucket]
        row_idx = self._d_row_idx[:bucket]
        for j in range(k):
            if j > 0:
                self._d_tok[:bucket].copy_(self._d_next_tok[:bucket])
                self._d_hidden[:bucket].copy_(self._d_out_hidden[:bucket])
                pos = base_pos + j
                inp.positions[:bucket].copy_(pos)
                blk = block_table[row_idx, pos // page_sz]
                inp.slot_mapping[:bucket].copy_(
                    blk.to(torch.int64) * page_sz + pos % page_sz
                )
                # ``decode_seq_lens`` is MLA-only metadata (set in
                # ``_cal_mla_metadata``); non-MLA models advance only
                # ``seq_lens``, which the GDN/full-attn decode kernels read.
                if r.use_mla:
                    inp.decode_seq_lens[:bucket].add_(1)
                inp.seq_lens[:bucket].add_(1)
            step(j)

    def _chain_captured(self, bucket, forward):
        """k-step draft chain over the static buffers (captured as one graph).

        A sampled ``forward`` writes its ``q`` into slot ``_q_slot`` of the
        ``_d_q*_steps`` buffers; the slot is fixed per step at capture time,
        so the replay leaves every step's ``q`` in place for accept.
        """
        def step(j):
            self._q_slot = j
            forward()
            self._d_drafts[:bucket, j].copy_(self._d_next_tok[:bucket])
        try:
            self._chain_steps(bucket, self.runner.speculative_num_draft_tokens, step)
        finally:
            self._q_slot = 0

    # Graph capture
    @torch.inference_mode()
    def _ensure_buffers(self):
        """Allocate the static MTP-draft-step buffers + aliasing InputData once."""
        if self.input is not None:
            return
        r = self.runner
        dev = torch.cuda.current_device()
        B = max(r.capture_sizes)
        H = r.output_hidden_states.shape[-1]
        dt = r.output_hidden_states.dtype
        self._d_tok = torch.zeros(B, dtype=torch.int64, device=dev)
        self._d_hidden = torch.zeros((B, H), dtype=dt, device=dev)
        self._d_next_tok = torch.zeros(B, dtype=torch.int64, device=dev)
        self._d_out_hidden = torch.zeros((B, H), dtype=dt, device=dev)
        # Chain outputs and position helpers are persistent: the captured
        # chain reads fixed addresses.
        self._d_drafts = torch.empty((B, r.speculative_num_draft_tokens), dtype=torch.int64, device=dev)
        self._d_base_pos = torch.empty(B, dtype=torch.long, device=dev)
        self._d_row_idx = torch.arange(B, dtype=torch.int64, device=dev)
        self._d_penalty_history = torch.ones(
            (B, r.memory_manager.vocab_size), dtype=r.memory_manager.dtype, device=dev,
        )
        self._d_penalty_values = torch.ones(B, dtype=r.memory_manager.dtype, device=dev)
        # Sampled-draft (rejection sampling) static buffers: per-seq sampling
        # params + the drawn q distribution the accept step reads. The sampled
        # draft is one k-step graph like greedy, so q gets one slot per step.
        if r._mtp_can_sample:
            V = r.memory_manager.vocab_size
            S = r.speculative_num_draft_tokens
            self._d_temp = torch.ones((B, 1), dtype=torch.float32, device=dev)
            self._d_topk = torch.full((B,), V, dtype=torch.int32, device=dev)
            self._d_topp = torch.ones((B,), dtype=torch.float32, device=dev)
            # Vocab-wide q is the only large buffer (B*k*vocab floats). The
            # per-step loop it replaced allocated an [nd, k, vocab] q per chain.
            self._d_q_steps = torch.zeros((B, S, V), dtype=torch.float32, device=dev)
            # Sparse (top-k) draft distribution: ``k_pad``-wide values + token
            # ids + the probability of the token actually drawn. Replaces the
            # dense ``q`` for top_k-restricted batches; see
            # ``_step_forward_sampled_sparse``. 1.5 MB vs 63 MB per slot.
            kp = r._sparse_kpad_capture
            self._d_qv_steps = torch.zeros((B, S, kp), dtype=torch.float32, device=dev)
            self._d_qi_steps = torch.zeros((B, S, kp), dtype=torch.int64, device=dev)
            self._d_qd_steps = torch.zeros((B, S), dtype=torch.float32, device=dev)
        self.input = InputData(
            max_running_seqs=r.max_running_seqs,
            max_seq_length=r.model_max_length,
            memory_manager=r.memory_manager,
            use_buffer=True,
        )

    @torch.inference_mode()
    def capture_graphs(self, memory_pool, stream):
        """Capture the draft graphs per decode bucket (init-time).

        Mirrors the decode-graph capture: per bucket, set up the draft-input with
        dummy decode seqs (KV -> dummy page), seed the static ``_d_*`` buffers,
        warm up eager once (DeepGEMM/FlashInfer JIT), then capture on the
        shared capture ``stream``/``pool``. Replay (``_chain_graph``) later
        updates the same buffers in place.
        """
        r = self.runner
        if not r._mtp_draft_graph:
            return
        self._ensure_buffers()
        iterator = r.capture_sizes
        if get_local_rank() == 0:
            logger.info(
                f"Capturing MTP draft CUDA graphs for bucket sizes: "
                f"{list(reversed(r.capture_sizes))}"
            )
            iterator = tqdm(
                r.capture_sizes, desc="Capturing MTP Draft Graphs", ncols=100
            )
        vocab = r.memory_manager.vocab_size
        sparse_top_k = r._sparse_kpad_capture - r._SPARSE_TIE_MARGIN
        for bucket in iterator:
            seqs, rows = r.create_dummy_seqs(bucket)
            self._d_nd = bucket

            def reset_inputs():
                # A chain run advances positions / slots / lengths in place;
                # restart every warm-up and capture from the dummy batch.
                self.input.stage_and_set_input(seqs, rows, num_decodes=bucket)
                self._d_tok[:bucket].zero_()
                self._d_hidden[:bucket].zero_()

            def capture_chain(forward):
                reset_inputs()
                # warm up JIT outside capture
                self._chain_captured(bucket, forward)
                torch.cuda.synchronize()
                reset_inputs()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cuda_graph=graph, pool=memory_pool, stream=stream):
                    self._chain_captured(bucket, forward)
                reset_inputs()
                return graph

            # No draft mode needs host work between positions, so each graph
            # holds all k steps. Sampled drafts broadcast the drawn token across
            # TP inside the graph, on the same communicator as the forward's
            # collectives, so every rank seeds the next step identically.
            self.greedy_graphs[bucket] = capture_chain(self._step_forward)

            # Also capture the sampled (rejection) draft when enabled, so
            # sampling requests get a graphed draft too (Gumbel-max, graph-safe).
            if r._mtp_can_sample:
                self._d_temp[:bucket].fill_(1.0)
                self._d_topk[:bucket].fill_(vocab)
                self._d_topp[:bucket].fill_(1.0)
                self.sampled_graphs[bucket] = capture_chain(self._step_forward_sampled)
                # Sparse (top-k) sampled variant, used whenever every request in
                # the batch restricts top_k (the common serving case). Captured
                # separately because ``k_pad`` is baked in; the dense graph above
                # stays as the fallback for unrestricted-top_k batches.
                self._d_topk[:bucket].fill_(sparse_top_k)
                self.sampled_sparse_graphs[bucket] = capture_chain(
                    self._step_forward_sampled_sparse
                )
                self._d_topk[:bucket].fill_(vocab)

            # Separate graphs leave neutral requests on the original fast path.
            # The penalized variants read fixed-address scratch masks, updated
            # entirely on-device between draft steps and reset per chain.
            variants = [("greedy", self._step_forward)]
            if r._mtp_can_sample:
                variants += [("dense", self._step_forward_sampled),
                             ("sparse", self._step_forward_sampled_sparse)]
            self._capture_penalty = True
            try:
                for mode, forward in variants:
                    self._d_penalty_history[:bucket].fill_(1.0)
                    if mode == "sparse":
                        self._d_topk[:bucket].fill_(sparse_top_k)
                    self.penalty_graphs[mode][bucket] = capture_chain(forward)
            finally:
                self._capture_penalty = False

    def _stage_penalties(self, penalties, nd, bucket):
        self._d_penalty_history[:nd].copy_(penalties.history)
        self._d_penalty_values[:nd].copy_(penalties.values)
        if bucket > nd:
            self._d_penalty_history[nd:bucket].fill_(1.0)
            self._d_penalty_values[nd:bucket].fill_(1.0)

    def _apply_penalties(self, logits):
        if self._capture_penalty:
            nd = self._d_nd
            apply_speculative_penalties(
                logits, self._d_penalty_history[:nd], self._d_penalty_values[:nd],
                self._d_tok[:nd, None], update_history=True,
            )

    def _head_step(self):
        """The head over the static draft buffers: post-block hidden + logits."""
        r = self.runner
        nd = self._d_nd
        mtp = r.model.mtp
        r._prepare_attention_metadata(self.input)
        out_hidden = mtp.forward(self.input, self._d_hidden[:nd], self._d_tok[:nd])
        self._d_out_hidden[:nd].copy_(out_hidden)
        logits = mtp.logits_from_hidden(out_hidden)
        self._apply_penalties(logits)
        return logits

    @torch.inference_mode()
    def _step_forward(self):
        """One MTP draft step over the static draft buffers (captured/replayed).

        Reads ``self.input`` (positions/slot/seq_lens/block already set),
        ``self._d_hidden`` (prev hidden), ``self._d_tok`` (input token); writes
        argmax to ``self._d_next_tok`` and post-norm hidden to ``self._d_out_hidden``.
        """
        logits = self._head_step()
        tok = logits.argmax(dim=-1).to(torch.int64)
        self._d_next_tok[:self._d_nd].copy_(tok)

    @torch.inference_mode()
    def _step_forward_sampled(self):
        """Sampled (rejection) MTP draft step over the static buffers.

        Like :meth:`_step_forward` but draws the draft token from the
        temperature/top-k/top-p transformed distribution via Gumbel-max (graph-
        safe) instead of argmax, and stashes that distribution ``q`` into
        slot ``_q_slot`` of ``_d_q_steps`` (the accept step needs it for
        ``min(1,p/q)`` + residual). The per-seq sampling params
        (``_d_temp``/``_d_topk``/``_d_topp``) are static buffers filled before
        each replay. RNG uses the default CUDA generator (advances across
        replays); under TP, rank 0's drawn token is broadcast inside the graph
        before it seeds the next step.
        """
        r = self.runner
        nd = self._d_nd
        logits = self._head_step()
        q = r._mtp_probs_static(
            logits, self._d_temp[:nd], self._d_topk[:nd], self._d_topp[:nd]
        )
        self._d_q_steps[:nd, self._q_slot].copy_(q)
        self._d_next_tok[:nd].copy_(r._gumbel_argmax(q))
        # The Gumbel noise is not guaranteed identical across TP ranks; rank
        # 0's draw wins before it seeds the next step (no-op without TP).
        r._mtp_bcast_tp(self._d_next_tok[:nd])

    @torch.inference_mode()
    def _step_forward_sampled_sparse(self):
        """Sparse (top-k) variant of :meth:`_step_forward_sampled`.

        Same draw, but ``q`` is kept as its top-k support (``_d_qv_steps``
        values / ``_d_qi_steps`` token ids, ``k_pad`` wide) instead of a dense
        ``[B, vocab]`` row. Everything a rejection accept needs is preserved:
        the drawn token's own probability (``_d_qd_steps``) and, for the residual ``(p-q)+``, q's values
        at any token id -- which can only be nonzero inside this support.

        Cost at 64 rows / 248k vocab: one ``topk`` + ``[B, k_pad]`` math (~0.2 ms)
        versus a full-vocab softmax + two renorm passes (~1.5 ms), and the Gumbel
        draw shrinks from ``[B, vocab]`` to ``[B, k_pad]``.
        """
        r = self.runner
        nd = self._d_nd
        logits = self._head_step()
        qv, qi = r._mtp_sparse_probs(
            logits,
            self._d_temp[:nd],
            self._d_topk[:nd],
            self._d_topp[:nd],
            r._sparse_kpad_capture,
        )
        slot = self._q_slot
        self._d_qv_steps[:nd, slot].copy_(qv)
        self._d_qi_steps[:nd, slot].copy_(qi)
        # Gumbel-max over the support, then map the column back to a token id.
        col = r._gumbel_argmax(qv).unsqueeze(1)
        tok = self._d_next_tok[:nd]
        tok.copy_(qi.gather(1, col).squeeze(1))
        # Rank 0's draw wins across TP (no-op without TP). The winning token
        # may not be this rank's column, so look its probability up by id.
        r._mtp_bcast_tp(tok)
        self._d_qd_steps[:nd, slot].copy_((qv * (qi == tok.unsqueeze(1))).sum(dim=1))
