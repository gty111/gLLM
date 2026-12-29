from typing import Optional

import torch

from gllm import _custom_ops as ops


def deepseek_v4_topk(
    router_logits: torch.Tensor,
    topk: int,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    correction_bias: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    hash_indices_table: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V4 ``sqrtsoftplus`` expert routing.

    V4 selects experts from ``sqrt(softplus(router_logits))``.  Its first
    ``num_hash_layers`` do not run score-based top-k selection: the checkpoint
    supplies a token-id-to-expert table (``tid2eid``), but the selected routing
    weights still come from the same ``sqrtsoftplus`` scores.

    Routing is deliberately evaluated in fp32, matching the checkpoint's
    reference implementation.  The returned ids use int32, which is the dtype
    consumed by gLLM's fused-MoE paths.
    """
    if router_logits.ndim != 2:
        raise ValueError(
            "DeepSeek-V4 router logits must be 2D [tokens, experts], got "
            f"shape={tuple(router_logits.shape)}."
        )
    num_tokens, num_experts = router_logits.shape
    if not 0 < topk <= num_experts:
        raise ValueError(
            f"DeepSeek-V4 topk must be in [1, {num_experts}], got {topk}."
        )

    scores = torch.sqrt(torch.nn.functional.softplus(router_logits.float()))

    if hash_indices_table is None:
        selection_scores = scores
        if correction_bias is not None:
            if correction_bias.shape != (num_experts,):
                raise ValueError(
                    "DeepSeek-V4 correction bias must have shape [experts], got "
                    f"{tuple(correction_bias.shape)} for {num_experts} experts."
                )
            selection_scores = selection_scores + correction_bias.float().unsqueeze(0)
        # Keep the reference's default sorted=True ordering.  The expert set is
        # unchanged with sorted=False, but native MoE staging consumes the
        # ordered (id, weight) pairs and must see the exact checkpoint order.
        topk_ids = torch.topk(selection_scores, topk, dim=-1).indices
        topk_weights = scores.gather(1, topk_ids)
    else:
        if input_ids is None:
            raise ValueError("DeepSeek-V4 hash routing requires input_ids.")
        flat_ids = input_ids.reshape(-1)
        if flat_ids.numel() != num_tokens:
            raise ValueError(
                "DeepSeek-V4 hash routing needs one input id per router row: "
                f"got {flat_ids.numel()} ids for {num_tokens} rows."
            )
        if hash_indices_table.ndim != 2 or hash_indices_table.shape[1] != topk:
            raise ValueError(
                "DeepSeek-V4 tid2eid must have shape [vocab_size, topk], got "
                f"{tuple(hash_indices_table.shape)} for topk={topk}."
            )
        topk_ids = hash_indices_table[flat_ids].to(torch.int64)
        topk_weights = scores.gather(1, topk_ids)

    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * routed_scaling_factor

    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


def _flat_topk(
    kernel, router_logits: torch.Tensor, top_k: int, renormalize: bool, **kwargs
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score, select and renormalize in one launch, from bf16 logits as well."""
    rows, device = router_logits.shape[0], router_logits.device
    weights = torch.empty(rows, top_k, dtype=torch.float32, device=device)
    ids = torch.empty(rows, top_k, dtype=torch.int32, device=device)
    kernel(weights, ids, router_logits, renormalize, **kwargs)
    return weights, ids


def grouped_topk(
    router_logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
    num_expert_group: int,
    topk_group: int,
    scoring_func: str = "softmax",
    correction_bias: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek routing: the best ``topk_group`` groups, then the best ``top_k``
    experts in them. A correction bias affects the selection but not the
    returned weights; with one, a group ranks by its two best scores."""
    rows, num_experts = router_logits.shape
    if scoring_func == "sigmoid" and correction_bias is not None:
        bias = correction_bias.float()
        if renormalize and ops.supports_fused_grouped_topk(
            num_experts, num_expert_group, topk_group, top_k
        ):
            return ops.fused_grouped_topk(
                router_logits, bias, num_expert_group, topk_group, top_k
            )
        if num_expert_group == topk_group == 1:
            # Without groups this is a flat top-k over sigmoid + bias.
            return _flat_topk(
                ops.topk_sigmoid, router_logits, top_k, renormalize, correction_bias=bias
            )

    # In fp32 like the reference, so that close scores rank the same.
    if scoring_func == "softmax":
        scores = router_logits.float().softmax(dim=-1)
    elif scoring_func == "sigmoid":
        scores = router_logits.float().sigmoid()
    else:
        raise ValueError(f"Unsupported scoring function: {scoring_func}")
    if correction_bias is None:
        groups = scores.view(rows, num_expert_group, -1)
        group_scores = groups.amax(dim=-1)
    else:
        groups = (scores + correction_bias.float()).view(rows, num_expert_group, -1)
        group_scores = groups.topk(min(2, groups.shape[-1]), dim=-1).values.sum(dim=-1)
    chosen = group_scores.topk(topk_group, dim=-1, sorted=False).indices
    group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, chosen, True)
    candidates = groups.masked_fill(~group_mask.unsqueeze(-1), float("-inf")).view(rows, -1)
    topk_ids = candidates.topk(top_k, dim=-1, sorted=False).indices
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights, topk_ids.to(torch.int32)


def select_experts(layer, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``(weights, ids)`` ``[tokens, top_k]`` of a ``FusedMoE`` layer."""
    if not layer.use_grouped_topk:
        return _flat_topk(ops.topk_softmax, router_logits, layer.top_k, layer.renormalize)
    return grouped_topk(
        router_logits,
        layer.top_k,
        layer.renormalize,
        layer.num_expert_group,
        layer.topk_group,
        layer.scoring_func,
        layer.e_score_correction_bias,
    )
