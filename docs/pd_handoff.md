# Offline prefill/decode handoff

A prefill worker (P) computes a prompt and its first token, then writes the
prompt's KV pages into the cache of a decode worker (D) with NIXL, GPU to GPU.
D generates the rest. The two run in separate processes on one node.

This is a building block, driven from Python: there is no server option for it
yet. Each worker handles one request at a time and P waits for the transfer, so
it does not raise throughput.

## Requirements

- NIXL, and two GPUs. `UCX_TLS=rc,cuda_copy,cuda_ipc` is the tested transport.
- One GPU visible to each process (`tp_size = pp_size = dp_size = 1`).
- `enable_prefix_caching=False`, `speculative_backend="none"`, and real weights
  (`load_format="auto"`).
- A text model with plain key/value attention: no MLA, sparse attention or
  recurrent state.
- Greedy requests (`temperature=0`) without a repetition penalty, logprobs,
  media or an output constraint.

Both workers must load the model from the same name or directory, with the same
dtype and page size. D compares a hash of these and refuses a peer that
differs. The weights themselves are not compared: do not replace them in place
between starting P and D.

## Use

Start one process per worker (`spawn` or `forkserver`) and set its
`CUDA_VISIBLE_DEVICES` before importing the engine. Every attempt takes a fresh
`socket.socketpair()`, one end per worker, which carries the control messages.
Close the ends a process does not use, so that a dead peer is noticed.

```python
from gllm._worker import Handoff, Request
from gllm.runtime.config import EngineConfig
from gllm.workers.pd_worker import build_pd_worker

# In both processes. ``emit`` receives the encoded output messages.
worker = build_pd_worker(EngineConfig(model_path=path, enable_prefix_caching=False,
                                      speculative_backend="none"), emit)

# In P, with one end of the pair.
handoff = Handoff(source, timeout=30)
request = Request(seq_id, token_ids, stop_token_ids, max_tokens, temperature=0)
result = worker.prefill(handoff, request)

# In D, with the other one.
result = worker.decode(Handoff(target, timeout=30))
```

`tests/test_pd_handoff_cuda.py` is a complete example, including process
supervision.

## Fixed decode cache

To receive KV directly into a regular CUDA allocation on D, replace the
worker construction in the decode process with:

```python
config = EngineConfig(model_path=path, enable_prefix_caching=False,
                      speculative_backend="none", model_max_length=8192,
                      sleep_mode=False, disable_cuda_graph=True)
worker = build_pd_worker(config, emit, fixed_decode_cache=True)
```

Use it only when UCX is slow at writing into the default VMM allocation, which
it cannot always map over CUDA IPC. Where those writes are already fast, the
fixed cache can be slower, so measure both on your machines.

The worker reserves space for one full context plus the dummy page, or more
if warmup needs it. The allocation stays fixed and must leave enough memory
for the measured forward peak. KV pages are still allocated and released per
request. This mode requires eager execution and cannot run prefill or sleep.
Leave P unchanged. Both workers use automatic sizing by default.

## Outcomes

| `prefill` / `decode` | Meaning | What to do |
|---|---|---|
| `True` | D took over the request and emits its whole output, first token included | Read errors from D's output. Never replay the request |
| `None` | The first token ended the request. P emitted it | Nothing |
| `False` | Refused; no KV was committed. P keeps the prompt's KV | See `handoff.reason`. Retry with a fresh pair and `worker.prefill(handoff)`, or cancel with `worker.core.add_aborts([seq_id])` and a tick |
| raises `HandoffUnknown` | The peer vanished or timed out: the write may still be running | Discard both workers. Do not retry on them |

The timeout bounds P's write, every message and each wait for a reply (D waits
twice as long for the write). It does not bound the model's own steps, so
supervise both processes with a deadline too.
