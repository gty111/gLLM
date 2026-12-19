# Sleep mode

Sleep mode lets an idle server release GPU memory and reclaim it when requests
return. Level 1 keeps the workers alive for a fast wake-up. Level 2 stops the
workers to release all GPU memory they own while the HTTP frontend stays online.

## Enabling

Sleep mode is on by default:

```sh
gllm-frontend --model-path <model> -- \
    --sleep-idle-timeout 300   # optional; 0 (default) disables idle sleep
```

* `--sleep-mode` / `--no-sleep-mode` is the master switch (default on).
  With `--no-sleep-mode` weights use the ordinary allocator and the sleep
  endpoints answer 400. On CUDA, automatic cache sizing still uses virtual
  memory mappings for the cache arena.
* Omit `--gpu-memory-util` to size the CUDA cache arena after warmup and
  graph capture. Supply a fraction to also cap the arena at that share of
  the free memory measured after model profiling. Non-CUDA workers and
  disaggregated workers that share the arena over RDMA default to the fixed
  fraction of 0.9.
* `--sleep-idle-timeout S` puts the server to sleep after `S` seconds with no
  request in flight. Leave it at `0` to sleep only through the endpoint.
* `--sleep-idle-level 2` uses level 2 for idle sleep. The default is level 1.

A request that arrives while the server is asleep (or falling asleep) is
queued and wakes the server automatically; it runs as soon as the memory is
back. Its first-token latency therefore includes the wake-up time.

## Endpoints

| Endpoint | Description |
| --- | --- |
| `POST /sleep` | Release memory. Query: `level=1` (default) or `level=2`, `mode=wait` (default: let in-flight requests finish) or `mode=abort` (cancel them), and `tags` (repeatable, default all). Level 2 requires all tags. |
| `POST /wake_up` | Restore memory. Query: `tags` (repeatable, default all). Waking from level 2 requires all tags. |
| `GET /is_sleeping` | Reports `is_sleeping`, `sleeping_tags`, `level` (0, 1, or 2), and `checkpointed`. |

```sh
curl -X POST localhost:8000/sleep
curl -X POST 'localhost:8000/sleep?tags=kv_cache'      # KV cache only
curl -X POST 'localhost:8000/sleep?level=2'
curl -X POST localhost:8000/wake_up
curl localhost:8000/is_sleeping
```

`/sleep` and `/wake_up` return once every worker has finished. For level 1
they report GiB per tag (summed over all ranks) and the duration on the slowest
DP replica. For a level 2 transition they report wall-clock duration with an
empty `gib` map. New requests are held while workers are asleep.

## Level 1

| Tag | Memory | While asleep | On wake |
| --- | --- | --- | --- |
| `weights` | everything allocated during model loading | copied to pinned host memory | copied back |
| `kv_cache` | the cache arena (KV pages, recurrent states, prefix snapshots) | discarded; the prefix cache is emptied | zero-filled |

CUDA graph pools, sampler/runtime buffers, NCCL and custom all-reduce buffers,
the CUDA context and the allocator's cached activation blocks stay resident,
so once both tags are back a forward pass cannot run out of memory because of
what another process took while the server was asleep.

### CUDA checkpoint for level 1

On Linux, a frontend with one local CUDA worker automatically uses NVIDIA's
`cuda-checkpoint` executable for full level 1 sleep when it is on `PATH`.
Enable sleep with the usual engine options:

```sh
gllm-frontend --model-path <model> -- --sleep-mode --sleep-idle-timeout 300
```

Without the executable, the frontend uses ordinary level 1 sleep. When both
tags are asleep, checkpointing moves the remaining CUDA state to host memory
and releases the worker's remaining GPU allocations while keeping the process
alive. On wake the frontend restores CUDA before sending a worker memory
command. Level 1 discards the KV and prefix cache contents.

The checkpoint executable uses the same `LD_LIBRARY_PATH` as the worker,
including any CUDA forward-compatibility libraries. The GPU must have enough
free memory to restore the worker. The endpoints report `checkpointed` and,
when the corresponding step succeeds, `checkpoint_seconds` or
`restore_seconds` in addition to the tagged sleep or wake timing.

A failed checkpoint stops the worker and reports an error. The next wake
starts a fresh worker. A failed restore also stops the worker, and a full wake
restarts it. After either error the frontend uses ordinary level 1 sleep
until the frontend restarts.

## Level 2

After in-flight requests have drained or been canceled, `gllm-frontend`
stops its engine process and the workers with it. Their CUDA contexts, graph
pools, communication buffers, weights, KV cache, and any pinned level-1 weight
backups are released. The frontend keeps its tokenizer, HTTP routes and
media arena. Wake-up starts the engine again with the same arguments: new
workers reload weights from the checkpoint, build a fresh KV cache and capture
graphs again. Allow startup time when planning the first request after a
level 2 sleep. `/start_profile` and `/stop_profile` answer 500 while the
workers are stopped.

Level 2 supports a single-node engine (`--nnodes 1`, the default)
without encoder disaggregation. It releases memory owned by those workers.

## Failures

* If waking fails (typically: another process now holds the GPU memory),
  `/wake_up` answers 500 and the server stays asleep. Requests that triggered
  an automatic wake-up get HTTP 503 with code `wake_up_failed`; the next
  request tries again.
* If level 1 sleep fails on some rank, the frontend wakes every rank again (a
  no-op where nothing was released) before answering 500. If even that fails
  the server is treated as asleep, so no request runs on released memory.
* After a failed level 2 worker restart, the frontend stays asleep and
  cleans up the failed worker group so a later request can retry. A restart
  that is not ready within `--wake-timeout-s` seconds (default 1800) counts as
  failed.
* A sleep or wake-up runs to completion even if the HTTP caller disconnects.

The pinned host buffer for weights is allocated on the first sleep and kept
for later cycles, so a server that has slept once holds one copy of its
weight shard in host memory per GPU.

## How it works

With sleep mode on, model loading and the arena backing allocation run inside
PyTorch memory pools whose allocator uses CUDA virtual memory management
(`gllm/runtime/sleep_mode.py`). Each allocation reserves a virtual address
range and maps one physical handle into it. Sleeping unmaps and releases the
physical handles but keeps the reservations, so every tensor and every
captured graph keeps pointing at valid addresses; waking maps new physical
memory at the same addresses.

The frontend serializes sleep/wake, holds new requests, waits until no request
is in flight, then sends the command to every DP replica. Each column driver
runs it once its scheduler and overlap pipeline are empty, forwards it to its
PP followers, and acknowledges to the frontend. Every rank releases its own
memory.

## Encoder disaggregation

The LM registers its cache arena with NIXL so encoders can write embeddings
into it. Sleeping `kv_cache` deregisters the arena before releasing it; waking
re-registers it at the same address, gathers every TP rank's new agent
metadata on TP0 and republishes the LM to discovery before `/wake_up`
returns. Encoders reconnect on the discovery UPDATE; an encoder that writes
with the old metadata first fails, reconnects from discovery and retries.

## Limitations

* Idle sleep runs in the `gllm-frontend` server.
