"""Shared method boilerplate for the model wrappers.

Two recurring shapes lived as verbatim copies across the model files:

* every text causal LM gathered each seq's last hidden row and projected it
  through ``self.lm_head`` (:class:`StandardCausalLMMixin`);
* every multimodal wrapper re-delegated those two methods to its nested
  ``self.language_model`` (:class:`NestedLanguageModelMixin`).

A class that needs a different variant (ChatGLM's ``embed_input_ids``,
DeepSeek-V4's fp32 ``logits_from_hidden``) just overrides that one method.
"""

import torch

from gllm.runtime.input_data import InputData


class StandardCausalLMMixin:
    """Logits/embedding plumbing for a text LM with ``self.lm_head`` and a
    backbone ``self.model`` that itself exposes ``embed_input_ids``."""

    def compute_logits(self, input_data: InputData, hidden_states: torch.Tensor):
        idx_list = input_data.get_query_start_loc() - 1
        return self.logits_from_hidden(hidden_states[idx_list[1:]])

    def logits_from_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project the given hidden states to full-vocab logits.

        ``compute_logits`` gathers only each seq's last position (for
        sampling); this projects *every* supplied position and is used by the
        prompt-logprobs path. Keeping it here means LM-head placement (tied
        weights, TP gather, multimodal nesting) stays a model-internal detail.
        """
        return self.lm_head(hidden_states)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)


class NestedLanguageModelMixin:
    """What multimodal wrappers that nest the text model as
    ``self.language_model`` share."""

    def _set_language_model(self, model) -> None:
        """Nest ``model`` and take on its K/V geometry; ``None`` in an encoder
        process, which runs the vision tower alone."""
        self.language_model = model
        self.num_layers = getattr(model, "num_layers", 0)
        self.num_kv_heads = getattr(model, "num_kv_heads", 0)
        self.head_dim = getattr(model, "head_dim", 0)
        self.ret_residual = getattr(model, "ret_residual", False)

    def embed_multimodal_single(self, **mm_input) -> torch.Tensor:
        """The rows of the one media item in ``mm_input``."""
        embedding, = self.embed_multimodal(**mm_input)
        return embedding

    def _embed_text(self, input_ids: torch.Tensor, is_multimodal) -> torch.Tensor:
        """Token embeddings; the rows of media placeholders, whose ids may lie
        outside the vocabulary, are left for the caller to overwrite."""
        if is_multimodal is not None:
            input_ids = input_ids.masked_fill(is_multimodal, 0)
        return self.language_model.embed_input_ids(input_ids)

    @property
    def ssm_prefill_checkpoint_alignment(self) -> int:
        return getattr(self.language_model, "ssm_prefill_checkpoint_alignment", 0)

    def compute_logits(
        self,
        input_data: InputData,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(input_data, hidden_states)

    def logits_from_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.logits_from_hidden(hidden_states)
