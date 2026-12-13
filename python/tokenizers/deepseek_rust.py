"""Compatibility dispatch for the offline DeepSeek text path."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from gllm.tokenizers.deepseek_official import _flatten_content, deepseek_encoder_file

# Fingerprints of the official checkpoint assets covered by tokenizer parity.
# Repackaged checkpoints with the same assets can use the same backend.
_TOKENIZER_ASSETS = {
    "dsv32": (
        "cd050be35cae877f8f0aa847f45aa87e23835a56ca32b29b28545597852784e5",
        "b5de6cc1c6758d02c0d3cec0efa062f1161654475458003f6f293f6ef28acdaa",
    ),
    "dsv4": (
        "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
        "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
    ),
}

_ENCODER_DIGESTS = {
    "dsv32": "5e068c2ba2a6e5ebe37a49bb005650c507e7935d77a32f3f7c11ee071498b370",
    "dsv4": "bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0",
}

_MESSAGE_KEYS = {
    "role", "content", "reasoning_content", "tool_calls", "tool_call_id",
}
_MESSAGE_ROLES = {"system", "developer", "user", "assistant", "tool"}


def _digest(file):
    try:
        return hashlib.sha256(Path(file).read_bytes()).hexdigest()
    except OSError:
        return None


@lru_cache(maxsize=16)
def _load_tokenizer(model_path, variant):
    from transformers.utils import cached_file

    try:
        from gllm._offline_tokenizer import OfflineTokenizer

        path = cached_file(model_path, "tokenizer.json", local_files_only=True)
        config = cached_file(model_path, "tokenizer_config.json", local_files_only=True)
        if (
            path and config and Path(path).parent == Path(config).parent
            and (_digest(path), _digest(config)) == _TOKENIZER_ASSETS[variant]
        ):
            return OfflineTokenizer(path)
    except (ImportError, OSError, ValueError):
        pass
    return None


def native_tokenizer(model_path, variant, tokenizer):
    if (
        variant not in _TOKENIZER_ASSETS
        or not getattr(tokenizer, "is_fast", False)
        or not type(tokenizer).__module__.startswith("transformers.")
    ):
        return None
    if any(getattr(tokenizer, option, False) for option in (
        "clean_up_tokenization_spaces", "add_bos_token", "add_eos_token",
    )):
        return None
    native = _load_tokenizer(model_path, variant)
    return native if native is not None and len(native) == len(tokenizer) else None


@lru_cache(maxsize=16)
def _has_known_renderer(model_path, variant):
    return (
        variant in _ENCODER_DIGESTS
        and _digest(deepseek_encoder_file(model_path, variant)) == _ENCODER_DIGESTS[variant]
    )


def render_known_deepseek(model_path, variant, messages, kwargs):
    """Return a native prompt for a known checkpoint and supported request."""
    if not _has_known_renderer(model_path, variant):
        return None
    if any(
        not isinstance(message, dict)
        or not isinstance(message.get("role"), str)
        or message["role"] not in _MESSAGE_ROLES
        or message.keys() - _MESSAGE_KEYS
        for message in messages
    ):
        return None
    roles = [message["role"] for message in messages]
    if variant == "dsv4" and any(
        role == "system" and following in ("assistant", None)
        for role, following in zip(roles, roles[1:] + [None])
    ):
        # This checkpoint does not append an assistant opener after a system turn.
        return None
    try:
        from gllm._offline_tokenizer import render_deepseek
    except ImportError:
        return None

    effort = kwargs.get("reasoning_effort")
    toggle = next(
        (kwargs[k] for k in ("thinking", "enable_thinking") if kwargs.get(k) is not None),
        None,
    )
    if toggle is not None:
        thinking = bool(toggle)
    elif effort is not None:
        thinking = effort != "none"
    else:
        thinking = variant == "dsv4"
    native_kwargs = {"thinking": thinking}
    if variant == "dsv4" and thinking:
        # This encoder revision adds its only effort prefix for "max".
        native_kwargs["reasoning_effort"] = "high" if effort == "max" else "low"
    try:
        normalized = [
            dict(message, content=_flatten_content(message.get("content")))
            for message in messages
        ]
        tools = kwargs.get("tools") or []
        if variant == "dsv4" and tools and "system" in roles:
            # The checkpoint encoder prepends a dedicated system message for tools.
            normalized.insert(0, {"role": "system", "content": ""})
        return render_deepseek(
            variant,
            json.dumps(
                {
                    "messages": normalized,
                    "tools": tools,
                    "template_kwargs": native_kwargs,
                },
            ),
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def encode_prompt(tokenizer, native, prompt, kwargs):
    token_kwargs = {
        key: kwargs[key] for key in ("truncation", "max_length") if key in kwargs
    }
    if native is not None and not token_kwargs:
        try:
            return native.encode(prompt, False)
        except (TypeError, ValueError, OverflowError):
            pass
    return tokenizer.encode(prompt, add_special_tokens=False, **token_kwargs)
