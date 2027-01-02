"""Dense reference of the DSpark draft, for one request.

The engine keeps the context K/V in the target's paged cache and attends the
noise block with a history pass plus a merge. Here the whole context is
projected afresh and history and noise go through one attention call.
"""

import torch

from gllm.models.dspark import _repeat_kv, _rotate


def _attend(attn, hidden, context, rotary):
    """The noise block ``[1, W, H]``, which follows ``context`` ``[1, S, H]``."""
    start, width = context.shape[1], hidden.shape[1]
    positions = torch.arange(start + width, device=hidden.device)
    q = attn.q_proj(hidden).view(1, width, attn.num_heads, attn.head_dim)
    q = _rotate(attn.q_norm(q).transpose(1, 2), rotary, positions[start:])
    k, v = attn._project_kv(torch.cat([context, hidden], dim=1))
    k = _rotate(k, rotary, positions)
    rows = torch.arange(start, start + width, device=hidden.device)[:, None]
    columns = torch.arange(start + width, device=hidden.device)
    mask = torch.ones(width, start + width, dtype=torch.bool, device=hidden.device)
    if attn.causal:
        mask &= columns <= rows
    if attn.window is not None:
        mask &= columns > rows - attn.window
    out = torch.nn.functional.scaled_dot_product_attention(
        q, _repeat_kv(k, attn.num_key_value_groups), _repeat_kv(v, attn.num_key_value_groups),
        attn_mask=mask, scale=attn.scaling,
    )
    return attn.o_proj(out.transpose(1, 2).reshape(1, width, -1))


@torch.no_grad()
def dense_noise_hidden(draft, taps, anchor):
    """Normed noise hidden ``[k, H]`` after the context rows ``taps``."""
    context = draft.hidden_norm(draft.fc(taps[None]))
    ids = torch.full((1, draft.noise_width), draft.mask_token_id, device=taps.device)
    ids[0, 0] = anchor
    hidden = draft._embed[0](ids)
    for layer in draft.layers:
        hidden = hidden + _attend(
            layer.self_attn, layer.input_layernorm(hidden), context,
            draft.rotary_emb.cos_sin_cache,
        )
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return draft.norm(hidden)[0]


@torch.no_grad()
def greedy_chain(draft, hidden, anchor):
    """Greedy proposals of one request, each biased by the one before it."""
    logits, tokens = draft._lm_head[0](hidden), [int(anchor)]
    for row in logits:
        previous = torch.tensor(tokens[-1:], device=row.device)
        bias = draft.markov_head.markov_w2(draft.markov_head.markov_w1(previous))[0]
        tokens.append(int((row + bias).argmax()))
    return tokens[1:]
