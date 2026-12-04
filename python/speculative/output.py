"""Host-side output rules shared by ordinary and speculative decoding."""


def append_output_row(
    ipc_package, seq, tokens, *, logprobs=None, prompt_logprobs=None
) -> None:
    """Append a finalized output row without changing token or cache progress.

    Preserve scalar/list wire shapes and row-aligned logprobs. A follower's
    explicit prompt entry, including None, takes precedence over local data;
    locally accumulated prompt logprobs are attached only once.
    """
    ipc_package.act_schedule_ids.append(seq.seq_id)
    ipc_package.next_tokens.append(tokens)
    ipc_package.logprobs.append(logprobs)
    if prompt_logprobs and seq.seq_id in prompt_logprobs:
        ipc_package.prompt_logprobs[seq.seq_id] = prompt_logprobs[seq.seq_id]
    elif (
        getattr(seq, "prompt_logprobs_enabled", False)
        and not seq._prompt_logprobs_sent
        and seq.prompt_logprobs_data is not None
    ):
        ipc_package.prompt_logprobs[seq.seq_id] = seq.prompt_logprobs_data
        seq._prompt_logprobs_sent = True
