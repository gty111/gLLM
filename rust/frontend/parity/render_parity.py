"""Prompt tokens: the model's own Hugging Face chat template vs `gllm-frontend --render-request`.
usage: render_parity.py <model dir> [--frontend BIN]   (CPU only)
DeepSeek checkpoints that bundle their own message encoder: use encoder_parity.py."""
import copy, json, shutil, subprocess, tempfile
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("model")
_ap.add_argument("--frontend", default=shutil.which("gllm-frontend"),
                 help="gllm-frontend binary (default: the one on PATH)")
_args = _ap.parse_args()
M, BIN = _args.model, _args.frontend

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)


def template_messages(messages):
    """OpenAI messages as chat templates take them: ``developer`` is the
    legacy ``system`` role, and tool-call arguments are a mapping rather
    than their JSON wire string (invalid or non-object JSON stays as is)."""
    messages = copy.deepcopy(messages)
    for m in messages:
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("content") is None:
            m["content"] = ""
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                try:
                    args = json.loads(fn["arguments"])
                except json.JSONDecodeError:
                    continue
                if isinstance(args, dict):
                    fn["arguments"] = args
    return messages


def py_tokens(body):
    kwargs = dict(body.get("chat_template_kwargs") or {})
    effort = body.get("reasoning_effort")
    if effort == "none":
        kwargs.setdefault("enable_thinking", False); kwargs.setdefault("thinking", False)
    elif effort is not None:
        kwargs.setdefault("reasoning_effort", effort)
    if body.get("tools"):
        kwargs["tools"] = body["tools"]
    out = tok.apply_chat_template(template_messages(body["messages"]), add_generation_prompt=True,
                                  tokenize=True, **kwargs)
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict):
        out = out["input_ids"]
    return list(out)


def rs_tokens(body):
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(body, f); f.flush()
        p = subprocess.run([BIN, "--model-path", M, "--render-request", f.name], capture_output=True, text=True)
    if p.returncode != 0:
        return "ERROR: " + (p.stderr.strip().splitlines() or ["?"])[-1][:300]
    return json.loads(p.stdout.strip().splitlines()[-1])["prompt_token_ids"]


tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
user = [{"role": "user", "content": "Name three primary colors."}]
cases = {
    "plain": {"messages": user},
    "system": {"messages": [{"role": "system", "content": "You are terse."}] + user},
    "thinking kwarg": {"messages": user, "chat_template_kwargs": {"thinking": True, "enable_thinking": True}},
    "no thinking kwarg": {"messages": user, "chat_template_kwargs": {"thinking": False, "enable_thinking": False}},
    "effort high": {"messages": user, "reasoning_effort": "high"},
    "effort none": {"messages": user, "reasoning_effort": "none"},
    "thinking + effort low": {"messages": user, "chat_template_kwargs": {"thinking": True}, "reasoning_effort": "low"},
    "thinking + effort high": {"messages": user, "chat_template_kwargs": {"thinking": True}, "reasoning_effort": "high"},
    "thinking + effort max": {"messages": user, "chat_template_kwargs": {"thinking": True}, "reasoning_effort": "max"},
    "thinking tools": {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": tools,
                       "chat_template_kwargs": {"thinking": True}},
    "tools": {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": tools},
    "tool turn": {"messages": [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
         "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}], "tools": tools},
    "developer": {"messages": [{"role": "developer", "content": "You are terse."}] + user},
    "multi-turn": {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."},
                                {"role": "user", "content": "2+2?"}]},
}
for k in ("tools", "tool turn"):
    for on in (False, True):
        cases[f"{k} thinking={on}"] = {**cases[k], "chat_template_kwargs": {"thinking": on}}
bad = []
for name, body in cases.items():
    try:
        a = py_tokens(body)
    except Exception as exc:
        a = f"PYERROR: {type(exc).__name__}: {exc}"
    b = rs_tokens(body)
    if isinstance(a, str):
        print(f"[INFO] {name}: python refuses ({a}); rust -> {'error' if isinstance(b, str) else f'{len(b)} tokens'}")
        continue
    ok = a == b
    if not ok:
        bad.append(name)
        if isinstance(b, str):
            print(f"[FAIL] {name}: {b}")
        else:
            i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"[FAIL] {name}: first diff at {i}\n   py: {tok.decode(a[max(0, i-5):i+40])!r}\n   rs: {tok.decode(b[max(0, i-5):i+40])!r}")
    else:
        print(f"[PASS] {name}")
print("FAILURES:", bad or "none")
