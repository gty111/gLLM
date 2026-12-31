"""Prompt logprobs, gathered chunk by chunk while prompts prefill."""

from typing import Dict, Optional

import torch

# Upper bound on the float32 logprob matrix materialized per LM-head call
# (rows x vocab x 4 bytes).
_STEP_BYTES = 256 << 20


class PromptLogprobs:
    """Per request slot: lists still filling across prefill chunks, and
    completed ones not yet claimed (by the first stage's collect, or the
    output rank's report). The plan asks for a prompt's logprobs only until
    the engine core received them, so a prompt recomputed after a preemption
    computes none."""

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self._filling: Dict[int, list] = {}
        self._ready: Dict[int, list] = {}

    def take(self, req: int) -> Optional[list]:
        """Claim the completed list of request slot ``req``, if there is one."""
        return self._ready.pop(req, None)

    def release(self, req: int) -> None:
        """The request of slot ``req`` ended."""
        self._filling.pop(req, None)
        self._ready.pop(req, None)

    def record(self, model, input_data, seqs, hidden_states) -> None:
        """Run the LM head over the prompt positions of a step whose
        logprobs were asked for, and record the logprob of the *actual* next
        prompt token at each (plus top-k). A chunk fills only the positions
        it covers; prefix-cache-skipped ones stay ``None``. The targets come
        from the staged rows: a chunk's own input ids, then the plan's next
        prompt token after a chunk that stops short; a record supplies only
        its ``prompt_len``.

        TP>1: ``logits_from_hidden`` -> ``ParallelLMHead`` issues a
        ``tensor_model_parallel_all_gather``, so this MUST be invoked on *every*
        TP rank of the last stage, not just the output rank, or it
        deadlocks. That is safe because every TP rank of the stage holds
        identical requests, hidden states and rows: the per-seq ``project``
        calls (count + shapes) match, so the collective is balanced. Each rank
        computes the same result; only the output rank's copy is shipped.
        """
        tops = input_data.row_prompt_logprobs_cpu
        if not (tops >= 0).any():
            return
        # A model that cannot project arbitrary positions has no prompt logprobs.
        project = getattr(model, "logits_from_hidden", None)
        if project is None:
            return
        rows = input_data.staged_rows()
        rows_per_step = max(1, _STEP_BYTES // (4 * self.vocab_size))
        reqs = input_data.row_req_cpu
        for i, seq in enumerate(seqs):
            k = int(tops[i])
            if k < 0:
                continue
            req = int(reqs[i])
            c0, end, ids = rows.span(i)
            prompt_len = seq.prompt_len
            start = int(rows.qsl[i])
            n = end - c0
            # positions p=c0+j predict prompt token p+1; only p+1 <= prompt_len-1
            # is a prompt token (the last position predicts the first generated
            # token, handled by the generation-logprobs path).
            jmax = min(n, prompt_len - 1 - c0)
            if jmax <= 0:
                continue
            # The chunk's later inputs, then (when every position predicts a
            # prompt token) the next prompt token, which the plan names.
            target_ids = ids[1:1 + jmax].tolist()
            if jmax == n:
                target_ids.append(int(rows.next[i]))
            target = torch.tensor(
                target_ids, device=hidden_states.device, dtype=torch.long
            ).view(-1, 1)
            sampled, top_vals, top_ids = [], [], []
            # Full-vocab logprobs for a whole prefill chunk would need
            # rows x vocab floats (GiBs for a long prompt); project a bounded
            # number of rows at a time. Every TP rank uses the same split, so
            # the LM head's collectives stay balanced.
            for r0 in range(0, jmax, rows_per_step):
                r1 = min(jmax, r0 + rows_per_step)
                logits = project(hidden_states[start + r0 : start + r1])
                logprobs = torch.log_softmax(logits.float(), dim=-1)
                del logits
                sampled += logprobs.gather(1, target[r0:r1]).squeeze(1).cpu().tolist()
                if k > 0:
                    vals, ids = torch.topk(logprobs, min(k, logprobs.shape[-1]), dim=-1)
                    top_vals += vals.cpu().tolist()
                    top_ids += ids.cpu().tolist()
                del logprobs
            if k == 0:
                top_vals = [[] for _ in range(jmax)]
                top_ids = [[] for _ in range(jmax)]
            data = self._filling.get(req)
            if data is None:
                data = self._filling[req] = [None] * prompt_len
            for j in range(jmax):
                pos = c0 + 1 + j
                data[pos] = (
                    target_ids[j],
                    sampled[j],
                    top_ids[j],
                    top_vals[j],
                )
            # The prompt finishes prefill this step once the chunk reaches the
            # end of the prompt (c0 + n >= prompt_len). At that point every
            # position 1..prompt_len-1 is filled, so the list is complete.
            if c0 + n >= prompt_len:
                del self._filling[req]
                self._ready[req] = data
