"""Offline inference: the Rust front end in-process.

:class:`LLM` starts the same workers and runs requests through the same Rust
code as ``gllm-frontend`` (tokenizer, chat template, media preprocessing,
sampling defaults and output budget), with the routes called directly instead
of over HTTP: :meth:`LLM.generate` is ``/inference/v1/generate`` (token ids in,
token ids out) and :meth:`LLM.chat` is ``/v1/chat/completions``.
"""

import atexit
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import tqdm


@dataclass
class GenerateOutput:
    prompt_token_ids: List[int]
    token_ids: List[int]
    text: str
    finish_reason: Optional[str]


@dataclass
class ChatOutput:
    text: Optional[str]
    finish_reason: Optional[str]
    reasoning_content: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class RequestError(RuntimeError):
    """A request the engine refused (the HTTP server's error body)."""


def _response(body: str) -> dict:
    out = json.loads(body)
    if "error" in out:
        raise RequestError(out["error"].get("message"))
    return out


def _sampling(**kwargs) -> dict:
    return {k: v for k, v in kwargs.items() if v is not None}


class LLM:
    """Offline engine.

    ``engine_kwargs`` are the fields of Rust's ``EngineConfig``: the engine
    arguments of ``gllm-frontend ... --`` with underscores, and ``tp_size``,
    ``pp_size``, ``dp_size`` and ``use_ep`` for ``--tp``, ``--pp``, ``--dp``
    and ``--enable-ep``. Ones left out keep the server's defaults.
    """

    def __init__(
        self,
        model_path: str,
        *,
        tool_call_parser: Optional[str] = None,
        reasoning_parser: Optional[str] = None,
        media_arena_gb: float = 4.0,
        log_level: str = "warn",
        **engine_kwargs,
    ):
        from gllm._frontend import Engine

        self.model_path = model_path
        self._engine = Engine(
            str(model_path),
            json.dumps(engine_kwargs),
            python=sys.executable,
            tool_call_parser=tool_call_parser,
            reasoning_parser=reasoning_parser,
            media_arena_gb=media_arena_gb,
            log_level=log_level,
        )
        self.max_model_len = self._engine.max_model_len
        atexit.register(self.shutdown)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return self._engine.encode(text, add_special_tokens)

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._engine.decode(list(token_ids), skip_special_tokens)

    def _run(self, route, bodies: List[dict], progress_bar: bool) -> List[dict]:
        bar = tqdm.tqdm(total=len(bodies), ncols=100, disable=not progress_bar)
        responses = route([json.dumps(b) for b in bodies], lambda: bar.update(1))
        bar.close()
        return [_response(r) for r in responses]

    def generate(
        self,
        prompts: Optional[List[str]] = None,
        tokens: Optional[List[List[int]]] = None,
        output_lens: Optional[List[Optional[int]]] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        ignore_eos: bool = False,
        stop: Optional[Union[str, List[str]]] = None,
        progress_bar: bool = True,
    ) -> List[GenerateOutput]:
        """Complete raw prompts (text, tokenized without a chat template, or
        token ids). Unset sampling parameters take the model's defaults; an
        unset output length runs to the end of the context."""
        assert (prompts is None) != (tokens is None), "pass prompts or tokens"
        if tokens is None:
            tokens = [self.encode(p) for p in prompts]
        bodies = []
        for i, ids in enumerate(tokens):
            params = _sampling(
                max_tokens=output_lens[i] if output_lens is not None else None,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                stop=stop,
            )
            params["ignore_eos"] = ignore_eos
            bodies.append({"token_ids": list(ids), "sampling_params": params,
                           "return_token_ids": True, "output_mode": "text"})
        outputs = []
        for r in self._run(self._engine.generate, bodies, progress_bar):
            choice = r["choices"][0]
            outputs.append(GenerateOutput(r["prompt_token_ids"], choice["token_ids"],
                                          choice.get("text", ""), choice["finish_reason"]))
        return outputs

    def chat(
        self,
        messages: Union[List[dict], List[List[dict]]],
        max_tokens: Optional[Union[int, List[Optional[int]]]] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        progress_bar: bool = True,
        **request,
    ) -> List[ChatOutput]:
        """Chat completions for one conversation or a list of them, in
        OpenAI message format (images as ``image_url`` parts with http or
        data URLs). ``max_tokens`` may give one cap per conversation. Other
        ``/v1/chat/completions`` fields (``tools``,
        ``chat_template_kwargs``, ``response_format``, ...) pass through."""
        conversations = [messages] if messages and isinstance(messages[0], dict) else messages
        base = {"model": self._engine.model, **request}
        base.update(_sampling(temperature=temperature, top_p=top_p, top_k=top_k,
                              repetition_penalty=repetition_penalty))
        caps = max_tokens if isinstance(max_tokens, list) else [max_tokens] * len(conversations)
        bodies = [{**base, **_sampling(max_tokens=cap), "messages": c}
                  for c, cap in zip(conversations, caps)]
        outputs = []
        for r in self._run(self._engine.chat, bodies, progress_bar):
            choice, usage = r["choices"][0], r["usage"]
            message = choice["message"]
            outputs.append(ChatOutput(
                text=message.get("content"),
                finish_reason=choice["finish_reason"],
                reasoning_content=message.get("reasoning_content"),
                tool_calls=message.get("tool_calls") or [],
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
            ))
        return outputs

    def shutdown(self) -> None:
        engine = self.__dict__.pop("_engine", None)
        if engine is not None:
            engine.shutdown()
