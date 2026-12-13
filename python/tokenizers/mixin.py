"""Tokenizer encode/decode logic for the model runner.

Method bodies here were moved verbatim out of ``gllm.runtime.model_runner``;
:class:`TokenizerMixin` is mixed into ``ModelRunner`` (and thereby
``OverlapModelRunner``) so every ``self`` reference and call site keeps its
original meaning.
"""

from typing import Dict, Optional

from gllm.tokenizers.chat_messages import normalize_chat_template_messages
from gllm.tokenizers.deepseek_official import (
    apply_deepseek_chat_template,
    load_deepseek_encoder,
)
from gllm.tokenizers.deepseek_rust import (
    encode_prompt,
    native_tokenizer,
    render_known_deepseek,
)
from gllm.utils import unify_decode


class TokenizerMixin:
    def encode(
        self,
        messages,
        chat: bool = False,
        has_mm: bool = False,
        chat_template_kwargs: Optional[Dict] = None,
        tools: Optional[list] = None,
    ):
        # Per-request chat-template variables (e.g. ``{"thinking": False}`` /
        # ``{"enable_thinking": False}``) forwarded straight from the request's
        # ``chat_template_kwargs``. Different chat templates gate "thinking"
        # mode via different variable names (Qwen3/3.5 read ``enable_thinking``,
        # Kimi-K2.5 reads ``thinking``); Jinja silently ignores undefined
        # template variables, so a client can send both. When omitted, the
        # model's own chat-template default applies (there is no server-wide
        # thinking flag anymore).
        #
        # ``tools`` (the request's OpenAI-style function schemas) are forwarded
        # so the chat template renders the model's tool-declaration block (e.g.
        # Kimi's ``<|im_system|>tool_declare<|im_middle|>...``). Without this the
        # model never learns the tools exist and answers as if it had none.
        template_kwargs = dict(chat_template_kwargs or {})
        if tools:
            template_kwargs["tools"] = tools
        variant = self._deepseek_encoder_variant
        native = native_tokenizer(self.model_path, variant, self.tokenizer)
        if chat:
            # Assistant messages that only carry tool calls may have null text.
            for message in messages:
                if isinstance(message, dict) and message.get("content") is None:
                    message["content"] = ""
            if variant is not None and (not self.use_mm or not has_mm):
                # DeepSeek preserves tool arguments as their JSON wire string.
                normalize_chat_template_messages(messages, tool_arguments=False)
                prompt = render_known_deepseek(
                    self.model_path, variant, messages, template_kwargs,
                )
                if prompt is None:
                    encoder = load_deepseek_encoder(self.model_path, variant)
                    if encoder is not None:
                        prompt = apply_deepseek_chat_template(
                            encoder, messages, self.tokenizer, tokenize=False,
                            **template_kwargs,
                        )
                if prompt is not None:
                    return encode_prompt(self.tokenizer, native, prompt, template_kwargs)
            normalize_chat_template_messages(messages)
            if not self.use_mm or not has_mm:
                out = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    **template_kwargs,
                )
            elif self.is_kimi_mm:
                # Kimi's chat template renders one ``<|media_pad|>`` per image
                # and a ``<|kimi_k25_video_placeholder|>`` per video, neither of
                # which its processor expands (unlike Qwen-VL). Render the text,
                # then ``build_kimi_input_ids`` splices video placeholders into
                # per-chunk prompts and expands every ``<|media_pad|>`` to the
                # exact per-item embedding count, so the downstream
                # ``is_multimodal`` mask has one True per produced vision
                # embedding. Counts come from the processor's own calculator,
                # guaranteeing they match the grids the vision tower will emit.
                out = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                    **template_kwargs,
                )
                if isinstance(out, (list, tuple)):
                    out = out[0]
                from gllm.models.kimi_k25 import build_kimi_input_ids

                return build_kimi_input_ids(
                    out,
                    messages,
                    self.processor,
                    self.tokenizer,
                    self.model_loader.config.media_placeholder_token_id,
                )
            elif self.model_loader.remote_processor:
                # Qwen4's processor returns one unexpanded pad per visual
                # unless asked for the processed features; their ids expand
                # each pad to its grid.
                out = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    **template_kwargs,
                )["input_ids"][0]
            else:
                out = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    **template_kwargs,
                )[0]
        else:
            if native is not None and isinstance(messages, str):
                try:
                    return native.encode(messages, True)
                except (TypeError, ValueError, OverflowError):
                    pass
            out = self.tokenizer.encode(messages)
        # transformers >= 5.x ``apply_chat_template`` returns a
        # ``BatchEncoding`` (dict-like) when ``return_dict`` defaults to
        # True; older versions returned a flat ``List[int]``. Normalize
        # here so downstream code can always treat the result as a token
        # id list.
        if hasattr(out, "input_ids"):
            out = out.input_ids
        elif isinstance(out, dict) and "input_ids" in out:
            out = out["input_ids"]
        return out

    def decode(self, token_ids):
        native = native_tokenizer(
            self.model_path, self._deepseek_encoder_variant, self.tokenizer,
        )
        if native is not None:
            try:
                return native.decode(token_ids, True)
            except (TypeError, ValueError, OverflowError):
                pass
        return unify_decode(self.tokenizer, token_ids)
