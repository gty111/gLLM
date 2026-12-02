"""Parity checks using the tokenizer assets and encoder from official checkpoints."""

import copy
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from gllm.tokenizers.deepseek_official import (
    apply_deepseek_chat_template,
    load_deepseek_encoder,
)
from gllm.tokenizers.deepseek_rust import native_tokenizer, render_known_deepseek
from gllm.tokenizers.mixin import TokenizerMixin


USER = {"role": "user", "content": "Explain the moon. caf\u00e9 \U0001f680"}
SYSTEM = {"role": "system", "content": "Be concise."}
TOOLS = [{
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Find an item.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
}]
TOOL_CALL = {
    "role": "assistant",
    "content": None,
    "reasoning_content": "Call the tool.",
    "tool_calls": [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup", "arguments": '{"key":"moon"}'},
    }],
}
TOOL_REPLY = {"role": "tool", "tool_call_id": "call_1", "content": "Found it."}


@pytest.fixture(scope="module", params=[
    ("DeepSeek-V3.2", "dsv32"),
    ("DeepSeek-V4-Flash", "dsv4"),
])
def checkpoint(request):
    root = os.environ.get("GLLM_TEST_DEEPSEEK_CHECKPOINTS")
    if not root:
        pytest.skip("Official DeepSeek tokenizer and encoder assets unavailable")
    from transformers import AutoTokenizer

    directory, variant = request.param
    path = str(Path(root) / directory)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    encoder = load_deepseek_encoder(path, variant)
    assert encoder is not None
    runner = TokenizerMixin()
    runner.model_path = path
    runner._deepseek_encoder_variant = variant
    runner.use_mm = False
    runner.tokenizer = tokenizer
    return runner, encoder


def test_native_encode_decode_match_checkpoint(checkpoint):
    runner, _ = checkpoint
    tokenizer = runner.tokenizer
    native = native_tokenizer(runner.model_path, runner._deepseek_encoder_variant, tokenizer)
    assert native is not None
    for text in ("", "hello", "  multi\nspace ", USER["content"],
                 f"{tokenizer.bos_token}hello{tokenizer.eos_token}"):
        assert runner.encode(text) == tokenizer.encode(text)
        for add_special_tokens in (False, True):
            expected = tokenizer.encode(text, add_special_tokens=add_special_tokens)
            assert native.encode(text, add_special_tokens) == expected
            assert runner.decode(expected) == tokenizer.decode(expected, skip_special_tokens=True)
            assert native.decode(expected, False) == tokenizer.decode(expected, skip_special_tokens=False)


@pytest.mark.parametrize("messages, kwargs", [
    ([USER], {}),
    ([SYSTEM, USER], {}),
    ([USER], {"thinking": True}),
    ([USER], {"enable_thinking": False, "reasoning_effort": "max"}),
    ([USER], {"reasoning_effort": "none"}),
    ([USER], {"reasoning_effort": "high"}),
    ([USER], {"reasoning_effort": "max"}),
    ([SYSTEM, USER, {"role": "assistant", "content": "First answer."}, USER], {}),
    ([USER], {"tools": TOOLS, "thinking": True}),
    ([SYSTEM, USER, TOOL_CALL, TOOL_REPLY], {"tools": TOOLS, "thinking": True}),
    ([SYSTEM, USER, TOOL_CALL, TOOL_REPLY, USER], {"tools": TOOLS, "thinking": True}),
    ([{"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "input_text", "text": "b"},
    ]}], {}),
])
def test_native_renderer_matches_official_prompt_and_ids(checkpoint, messages, kwargs):
    runner, encoder = checkpoint
    expected = apply_deepseek_chat_template(
        encoder, copy.deepcopy(messages), runner.tokenizer, tokenize=False, **kwargs,
    )
    actual = render_known_deepseek(
        runner.model_path, runner._deepseek_encoder_variant, copy.deepcopy(messages), kwargs,
    )
    assert actual == expected
    assert runner.encode(copy.deepcopy(messages), chat=True, chat_template_kwargs=kwargs) == (
        runner.tokenizer.encode(expected, add_special_tokens=False)
    )


def test_custom_checkpoint_encoder_still_renders_locally(tmp_path):
    directory = tmp_path / "encoding"
    directory.mkdir()
    (directory / "encoding_dsv4.py").write_text(
        "def encode_messages(messages, thinking_mode, drop_thinking):\n"
        "    return 'Custom: ' + messages[-1]['content']\n"
    )
    runner = TokenizerMixin()
    runner.model_path = str(tmp_path)
    runner._deepseek_encoder_variant = "dsv4"
    runner.use_mm = False

    def encode(text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    runner.tokenizer = SimpleNamespace(encode=encode)
    assert render_known_deepseek(runner.model_path, "dsv4", [USER], {}) is None
    assert runner.encode([USER.copy()], chat=True) == list(
        ("Custom: " + USER["content"]).encode()
    )


def test_system_only_preserves_the_legacy_v4_template(checkpoint):
    runner, encoder = checkpoint
    if runner._deepseek_encoder_variant != "dsv4":
        pytest.skip("System-only rendering differs for the legacy V4 checkpoint")
    assert render_known_deepseek(runner.model_path, "dsv4", [SYSTEM], {}) is None
    expected = apply_deepseek_chat_template(encoder, [SYSTEM], runner.tokenizer)
    assert runner.encode([SYSTEM.copy()], chat=True) == expected


def test_modified_encoder_can_use_the_verified_tokenizer(checkpoint, tmp_path, monkeypatch):
    original, _ = checkpoint
    runner = copy.copy(original)
    runner.model_path = str(tmp_path)
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / filename).symlink_to(Path(original.model_path) / filename)
    directory = tmp_path / "encoding"
    directory.mkdir()
    variant = runner._deepseek_encoder_variant
    (directory / f"encoding_{variant}.py").write_text(
        "def encode_messages(messages, thinking_mode, drop_thinking):\n"
        "    return 'Custom: ' + messages[-1]['content']\n"
    )
    expected = runner.tokenizer.encode("Custom: " + USER["content"], add_special_tokens=False)

    def unexpected_python_encode(*args, **kwargs):
        pytest.fail("The verified tokenizer should still use Rust")

    monkeypatch.setattr(runner.tokenizer, "encode", unexpected_python_encode)
    assert runner.encode([USER.copy()], chat=True) == expected
