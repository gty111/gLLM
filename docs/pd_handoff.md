# Offline prefill/decode handoff

A prefill worker (P) computes a prompt and its first token, then writes the
prompt's KV pages into the cache of a decode worker (D) with NIXL, GPU to GPU.
D generates the rest. The two run in separate processes on one node.

This is a building block, driven from Python: there is no server option for it
yet. Each worker handles one request at a time and P waits for the transfer, so
it does not raise throughput.

## Requirements

- NIXL and two GPUs. Leave `UCX_TLS` unset for default UCX transport selection.
  On RDMA systems, the tested `UCX_TLS=rc,cuda_copy,cuda_ipc` keeps VMM.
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

## Cache allocation

The example above keeps the growable VMM arena because sleep mode defaults
to on. For offline workers that do not need sleep, pass `sleep_mode=False`
to `EngineConfig` on both sides to allow a fixed CUDA cache for CUDA IPC.

Each worker independently selects fixed CUDA only when all of these hold:

- Sleep mode is off and `/sys/class/infiniband` is readable and empty.
- `UCX_TLS` is unset or lists exactly `tcp,sm,cuda_copy,cuda_ipc` in any order.
- `UCX_NET_DEVICES`, `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF` and
  `PYTORCH_NO_CUDA_MEMORY_CACHING` are unset.

Otherwise the worker keeps VMM. Device visibility is a heuristic for RDMA
availability. Check the startup log for the chosen allocation and reason.
Workers may use different allocations and page counts with compatible layouts.

For fixed CUDA, the worker profiles a temporary cache, releases it and
allocates the final cache before graph capture. It reserves runtime headroom
plus an estimate for startup and graph recording per layer and bucket.
Piecewise graphs also reserve workspace based on the largest prefill bucket.
Startup fails if a full context cannot fit or measured runtime headroom is
insufficient after capture. The worker does not switch allocations on failure.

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
