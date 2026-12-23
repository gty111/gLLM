"""Dense reference of the MTP target accept: filter whole rows by sorting,
then read the drafts and the stopping row. Slow and obvious on purpose."""
import torch

from gllm.layers.sampler import _joint_top_k_top_p_probs
from gllm.speculative.mtp import MtpMixin


def reference_target_probs(logits, temps, top_ks, top_ps, *, need_temperature=True):
    scaled = logits.clone().div_(temps) if need_temperature else logits
    result = _joint_top_k_top_p_probs(torch.softmax(scaled, dim=-1).float(), top_ks, top_ps)
    one_hot = torch.zeros_like(result).scatter_(1, scaled.argmax(1, keepdim=True), 1.)
    return torch.where((top_ks == 1).unsqueeze(1), one_hot, result)


def reference_accept(logits, temps, top_ks, top_ps, drafts, q_d, u, *, need_temperature=True):
    """``(accepted[n], p_row[n, vocab])`` of ``MtpMixin._mtp_target_accept``."""
    n, k = drafts.shape
    p = reference_target_probs(
        logits, temps, top_ks, top_ps, need_temperature=need_temperature).view(n, k + 1, -1)
    p_d = p[:, :k].gather(2, drafts.unsqueeze(-1)).squeeze(-1)
    ratio = torch.where(q_d > 0, (p_d / q_d.clamp_min(1e-30)).clamp_max(1.), 1.)
    accepted = torch.cumprod((u < ratio).to(torch.int32), dim=1).sum(dim=1)
    return accepted, p[torch.arange(n, device=p.device), accepted]


def target_probs(logits, temps, top_ks, top_ps, **routing):
    """The runner's own target p of each row: an accept without drafts."""
    empty = torch.empty((logits.shape[0], 0), device=logits.device)
    return MtpMixin()._mtp_target_accept(
        logits, temps, top_ks, top_ps, empty.long(), empty, empty, **routing)[1]
