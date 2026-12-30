# Rust engine core: scheduling boundary

Status: the core schedules every configuration; the Python scheduler it
replaced is gone. Its steps live on as recorded replay traces (see
"Verification").

## Goal

Move request state and cache-page lifetime out of Python objects into a Rust
core that owns admission, chunked prefill, decode queueing, cancellation,
preemption and retirement. The existing Python/PyTorch runner keeps executing
the model. Each tick the core emits one `BatchPlan`; the runner executes it and
returns one `Completion`. The core turns completions into client-visible
output events.

```
frontend events ──► EngineCore.tick(runner) ──► BatchPlan ──► runner (Python)
                         ▲                                        │
                         └──────────── Completion ◄───────────────┘
                         │
                         └──► OutputEvents ──► frontend
```

What this stage buys is measured, not assumed: scheduling is about 12% of the
driver loop on a small model at high concurrency, and overlap already hides
CPU work behind the GPU. The saving shows up only where CPU time bounds the
step (small models, speculative decoding, low-concurrency latency). The second
stage runs the core on its own thread so the next plan is ready before the
runner asks for it.

## Ownership

| State | Owner after this stage |
| --- | --- |
| Request queues (waiting, decoding, in flight) | Rust core |
| Token history used for stop rules and prefix hashing | Rust core |
| `computed`, `prompt_len`, output budget, finish tokens | Rust core |
| KV page tables, prefix retention, page hash chains | Rust core (its `arena` module; the runner's tensor views share its slot grid, `ArenaGrid`) |
| Device page tables, sampling buffers, CUDA graphs | Python runner |
| Logprobs, prompt logprobs, structured-output grammar state | Python runner (sidecars keyed by `req`) |

Python never mutates request progress. It reads plans, executes them and
reports completions.

## Identifiers

- `seq_id: u64`: frontend request id, unchanged.
- `req: u32`: dense request slot, assigned at admission and stable until the
  request is released. The runner uses it to index persistent per-request
  device state (sampling parameters, page-table row). Slots are reused only
  after the release boundary below.
- `step: u64`: monotonically increasing plan id. Completions name the step
  they finish.

## Inputs to the core

The core runs the whole worker iteration (`Core::tick`): apply aborts, decide
whether the prefetched step speculates, launch it, collect the steps beyond
the collect lag, and schedule the next step. Everything that touches the
device goes through one trait, called from the ticking thread:

```rust
trait Runner {
    fn launch(&mut self, plan: &BatchPlan) -> Result<()>;
    fn collect(&mut self, step: u64) -> Result<Vec<Vec<i32>>>; // per row: committed tokens
    fn speculate(&mut self, seq_ids: &[u64]) -> Result<bool>;  // runner policy (draft seeds, batch crossover)
    fn can_chain(&mut self, seq_ids: &[u64]) -> Result<bool>;  // device state covers these rows
}
```

The core asks `speculate` only for decode rows whose verify window it
reserved in the page tables; the runner never allocates pages. Admissions and
aborts are queued between ticks (`add_request`, `add_aborts`).

`Request` carries what the scheduler needs (prompt tokens, `output_len`,
`finish_tokens`, `ignore_eos`) plus an opaque sampling-parameter blob that is
forwarded once in the plan that first schedules the request.

Two optional properties change scheduling:

- `hash_prompt`: one id per prompt token for prefix hashing. The runner
  computes it for a multimodal prompt before admission, replacing each
  item's placeholder run by an id derived from the item's content, so
  prompts that differ only in their images never share pages.
- `prompt_logprobs`: the request computes its whole prompt and never starts
  from a cached prefix; its pages are still indexed for later requests.

With encoder disaggregation an item's embedding arrives after admission.
`set_prefill_limit(seq_id, limit)` bounds how far the request's prefill may
advance (the start of the first item that has not fully arrived) and `None`
lifts the bound. The bound is checked after the prefix lookup, so a hit
cannot jump past a missing item. A request at its bound is set aside for the
round without counting as blocked on cache; if it was admitted in that round
it first gives back what it claimed.

## BatchPlan

Rows keep today's order: the decode prefix, then the prefill suffix.

```rust
struct BatchPlan {
    step: u64,
    num_decode: u32,               // rows [0, num_decode) are decode rows
    decode_width: u32,             // query tokens per decode row: 1, or 1 + k for MTP
    chain: bool,                   // decode rows continue the in-flight speculative step
    rows: RowColumns,
    tokens: Vec<i32>,              // host-known input tokens, packed by row
    waits_on: Vec<u64>,            // earlier steps whose sampled tokens this step reads
    admitted: Vec<Admitted>,       // first appearance of a req in any plan
    page_updates: PageUpdates,
    state: StateUpdates,           // hybrid models only; see "Recurrent state"
    released: Vec<u32>,            // reqs whose slots and pages are now free
}

struct RowColumns {                // one entry per row, struct of arrays
    req: Vec<u32>,
    ctx: Vec<u32>,                 // tokens already in the KV cache
    qlen: Vec<u32>,                // query tokens this step
    device_input: Vec<bool>,       // first input token is `last_token[req]` on the device
    samples: Vec<bool>,            // row produces an output token this step
}

struct Admitted { req: u32, seq_id: u64, sampling: Bytes }

struct PageUpdates {               // applied before the step reads page tables
    reset: Vec<u32>,               // reqs whose page table restarts (preemption)
    req: Vec<u32>,                 // appended pages, grouped by req
    offset: Vec<u32>,              // first page index written for that req
    pages: Vec<u32>,
}
```

`ctx` and `qlen` match the per-row facts the device derive kernel already
consumes (`RowField.CTX`, `RowField.QLEN`), so the runner stages them without
touching per-token data.

A row contributes `qlen` entries to `tokens`, minus one when `device_input`
is set: that row's first input token is read on the device from
`last_token[req]`, the persistent per-request array the sampler writes. No
token value, negative or otherwise, stands in for an unknown sample; see
"Pending tokens".

struct StateUpdates {
    req: Vec<u32>,                 // reqs whose working blocks changed
    blocks: Vec<u32>,              // one equal-length run per req
    ops: Vec<StateOp>,             // applied in order before the forward
    snapshot: Vec<i32>,            // per row: block receiving its final state, or -1
}

enum StateOp {
    Reset(u32), ResetWindow(u32), Restore { src: u32, dst: u32 },
    Commit { state: u32, window: u32, accepted: u32 },
}
```

## Recurrent state

Hybrid models keep a recurrent state per request next to the KV pages of
their attention layers. State blocks live in the same arena as KV pages, in
two groups on one slot grid: working blocks owned by requests and prefix
snapshots owned by cached pages. Block 0 is the padding target of
graph-captured rows and is never handed out.

- **Working blocks.** A request claims its block when it is first
  scheduled, before the prefix lookup pins pages (pinned pages could leave no
  room for it), and with speculative decoding a window slot from a group of
  its own. Both are released with the request's pages. A request deferred in
  the same pass gives them back at once.
- **Windows.** A verify step cannot know how many of its tokens a request
  keeps, so it leaves them in the window and the state block behind (see
  `python/layers/ops/fla/gdn_window.py`). The next step must be told how many
  count: a chained verify takes the number from the device, any other finds it
  in its row's `accepted`, and a step that does not verify the request gets a
  `Commit` first, which brings the state block up to date. Slot 0 of the
  blocks and the first window slot clear of it back the padding rows.
- **Snapshots.** A prefill row whose chunk ends on a page boundary on the
  snapshot grid (`snapshot_stride` pages) copies its final state into a
  snapshot block attached to that page. The block is reserved when the step
  launches, not when it is scheduled, and the snapshot becomes valid once the
  step is enqueued. Chunks are cut down to the grid so their ends can be
  cached. Snapshots are the arena's reclaimable entries: any allocation that
  finds no free slot frees the least recently used one, and the KV capacity
  the core schedules against counts them as free.
- **Restore.** On a prefix hit the cached prefix is cut back to the deepest
  page whose snapshot is valid, and a `Restore` copies that snapshot into the
  request's running block. A full hit gives back its last page rather than
  one token, because recomputing one token would apply its recurrence twice.
- **Shared prefixes.** With prefix caching enabled, the scheduler remembers
  how far the KV pages matched before recurrent-state fallback. When replay
  crosses a shared grid point and a later private checkpoint, it can split
  once to save both if this could save at least 256 tokens of replay and the
  shared snapshot has not been published yet. Preemption discards the hint
  with the page table.
- **Ops.** Resets of newly claimed blocks and restores are recorded while a
  step is scheduled and run, in that order, before the next launched step's
  forward. A block deferred and freed in the same pass may still appear in
  them; any later user of that block comes after them in the list or in the
  forward.

## Completion

```rust
struct Completion {
    step: u64,
    offsets: Vec<u32>,             // len = rows + 1; empty range for rows that do not sample
    tokens: Vec<i32>,              // committed candidates per row (MTP: accepted drafts + bonus)
}
```

`Runner::collect` returns this per row (today as nested vectors; the packed
form is for the shared-memory path). Completions arrive in step order. A
completion may name a row whose request was aborted or finished after the
plan was built; the core drops those rows.

A verify row's `ctx` in the plan is an upper bound: it counts the whole
window reserved by a speculative step still in flight. The device holds the
accepted length, and `chain` in the plan says the decode rows continue that
step without a host round trip. A step whose rows the device cannot chain
waits for the previous one to be collected, and its `ctx` is then exact.

## Output events

```rust
struct StepOutput {
    seq_id: Vec<u64>,
    offsets: Vec<u32>,
    tokens: Vec<i32>,              // tokens kept after stop and budget rules
    finished: Vec<u64>,
    errors: Vec<(u64, String)>,    // terminal capacity errors
}
```

The worker loop attaches logprobs by row and sends each step's output to the
front end as one msgpack `Output` (`rust/protocol/src/output.rs`).

## Pending tokens

Overlap launches step N+1 before step N's tokens reach the host. Today the
scheduler appends a negative placeholder (or `-1` × width for MTP) to
`token_ids` and patches it at finalize. That placeholder does three jobs:
it advances the length used for `ctx` and page demand, it carries the future
slot into the next step's input ids, and it marks the position finalize
overwrites. The core splits them. Per request it keeps:

- `committed`: the token history, only ever holding real tokens;
- `pending`: the number of in-flight output tokens reserved but not yet known
  (1 for an ordinary decode, `1 + k` for an MTP verify row, 1 for the final
  prefill chunk);
- `producer`: the step whose sample is the newest pending token.

The token itself never visits the host before it is consumed. The sampler of
step N scatters each sampled row into `last_token[req]`; step N+1 gathers its
decode inputs from the same array. With one pipeline stage both run on the
forward stream, so stream order is the only synchronization. MTP verify rows
already read their first input from the speculative GPU state and do not
change. This replaces the future map, its negative token ids and
`resolve_future`.

Each sample is consumed by exactly one later step, the request's next one, and
that step's own sample is produced only after its input was read. A scatter
therefore never overwrites a value an unlaunched reader still needs.

Scheduling uses `len = committed + pending` for page demand and context
length. Prefix hashes are registered only over `committed`, so a speculative
token can never enter the prefix index.

A page enters the prefix index only once a launched step has written its last
slot. A prefill chunk registers the pages it fills completely, including an
earlier page it completes; a page that a later chunk would finish waits for
that chunk, which may never run. A sampled token reaches the KV cache only as
the input of the request's next step, so the page it closes is registered when
that step is launched. If the request finishes first, that page is never
registered. At completion the reservation is
replaced by the kept tokens and `pending` drops by the reserved width; the
difference between reserved and kept tokens (rejected drafts) is subtracted
from `ctx`.

As today, a successor may launch before its predecessor's EOS is known. If the
completion retires the request, the successor's row is dropped when its own
completion arrives, and the release boundary keeps its pages valid until then.

## Release boundary

A request that finishes or aborts may still be read by steps already handed to
the runner. Retirement is logical at once (no further rows, output emitted),
but its pages and `req` slot are released only when every step that contains
it has completed. The core tracks, per request, the last step that includes
it; the request appears in `BatchPlan.released` of the first plan built after
that step's completion. This replaces `_pending_frees` / `release_after` in
the overlap worker.

A scheduled step is not shrunk to drop a cancelled prefill row. Its prompt
pages entered the prefix index when they were allocated, and later rows,
possibly in the same step, may already have hit them. Dropping the row would
leave indexed pages that nothing writes. The row launches, its output is
discarded, and its pages are released after that step. Decode rows of retired
requests are dropped, because their verify window is never indexed.

## Multi-rank consistency

Every TP rank of a pipeline stage runs its own scheduler today and stays in
lockstep because the scheduler is deterministic and sees identical inputs. The
core keeps that contract:

- no hash-map iteration order, wall-clock time or randomness affects a
  decision (the decode-budget jitter stays a counter);
- inputs (admits, aborts, completions) are applied in the order the driver
  broadcasts them.

With DP attention every replica runs its own core on its own requests. The
barrier the MoE collectives need stays in the worker: each tick joins it once,
from `launch` when the core launches a step, else after the tick, when a
replica without a step runs a one-row filler on the dummy page if any other
replica has work. From the rows it gathers, every rank picks the same CUDA
graphs (`python/runtime/dp_step.py`). Each replica's core decides on its own
whether to speculate.

## Pipeline parallelism

The core schedules for `pp_size` stages: at most
`pp_size` steps scheduled ahead, decode requests rotating through `pp_size`
cohorts, and a step collected `pp_size + 2` launches after it.

Stage 0 forwards each plan to the same TP rank of every later stage as a
msgpack `StageMessage` (`rust/protocol/src/stage.rs`), with a `Register` for
each request the plan admits, from which a later stage keeps its own
`Request` record.
The message's row inputs are the plan's (`-(req + 1)` for a device row), and
it also carries the plan's `req` column, its state commands and its snapshot
blocks: every stage runs the state commands on its own layers and writes the
snapshots the plan chose.

Every stage keeps `last_token[req]`. The last stage samples into it and sends
the step's tokens back in row order as today. An earlier stage receives them
on the feedback stream, scatters them by the step's `req` column and records
an event for each slot. A step that reads `last_token[req]` waits on the event
of that slot, which is the request's newest producer: a request's steps form
a chain, so a newer scatter cannot land before an older reader ran.

## Scope

The core schedules every model family the engine serves.

- Attention-only models, with and without prefix caching.
- `chunked_prefill`, `split_pd` and `token_throttling`, including the adaptive
  decode reserve, preemption and stalled-prefill recovery.
- Abort, completion, budget and stop rules.
- Overlap pending tokens, MTP / DSpark reservation width and the asynchronous
  speculative chain.
- Hybrid recurrent state: working slots and speculative windows in the shared
  arena, snapshot borrowing and LRU reclaim, chunk alignment to the snapshot
  stride, snapshot restore on prefix hits. Tensor copies and resets stay in
  the runner; the plan carries them as commands (copy snapshot to working
  slot, reset slot).
- DeepSeek-V4 compressor state, handled like recurrent state with one block
  per request and no snapshots: a prefix hit keeps its pages but computes
  the prompt again.
- Multimodal requests: the runner computes content-derived hash ids and the
  prompt's media items before admission and passes them with the request.
  Encoder-disaggregation embedding arrivals are events that bound how far a
  prefill may advance.
- Prompt logprobs (such requests skip prefix hits).
- Pipeline parallelism through the forwarded plan and per-step feedback events.

## Checkpoint loading

`rust/worker/src/weights.rs` reads safetensors shards for the loaders in `python/models`. It
packs the tensors into windows of about 256 MB in file order, this rank's
layers and experts apart from the rest, and fills a buffer with a window using
parallel reads. `python/runtime/checkpoint.py` copies windows to the GPU
through two pinned buffers and keeps recent ones, up to 4 GiB; a tensor lookup
returns a view of one, so slicing and fusing run on the GPU. The windows live
in a memory pool of their own, which goes back to the device after loading.

The front end reads the shards into the page cache as soon as it starts the
workers (`rust/frontend/src/prefetch.rs`), while they import their packages.
It skips a checkpoint larger than 80% of the available memory.

## Running the core

The worker loop is Rust (`rust/worker/src`): `FirstStage` on every PP-0 TP
rank and `LaterStage` on the other stages. `gllm.workers.core_worker.CoreWorker`
is its runner, which it calls back for everything that touches the model.
Each iteration of `FirstStage`:

1. The driver (TP rank 0) takes the front end's messages and decides what
   depends on timing: which requests wait for their grammar to compile, which
   are refused, and what the encoder-disaggregation control plane reports. It
   sends the messages and decisions to its TP peers (`intake.rs`), one message
   per iteration even when empty.
2. Every rank applies them alike and ticks its core, which launches and
   collects steps through the runner. A launched plan also goes to the later
   stages.
3. The driver answers the front end.

An idle driver blocks on its socket, and its peers on the driver. Sleep and
wake wait until nothing is in flight. The front end hands
each worker its place in the grid (`rust/protocol/src/launch.rs`), from which
it opens its sockets (`rust/worker/src/links.rs`).

Forwards that compute no request's token are steps too, encoded like the
core's (`rust/engine_core/src/unplanned.rs`): warm-up and graph capture, the
filler of an idle DP replica, and the eager forwards of a draft chain.

- `launch(plan, released, admitted, rows, encodes, dp)` launches the step
  through the input builder and `run_batch_async`. The core keeps each
  request's `Request` record (`rust/worker/src/record.rs`: sampling
  parameters, prompt, output constraint) and hands the runner the records
  the plan names; they carry no progress.
- `last_token[req]` is `LastTokens`, a device array that takes the place of
  the runner's future map: a `device_input` row stages `-(req + 1)` as its
  first input, the forward resolves it from the array, and the sampler
  scatters every row's sample back by the step's `req` column.
- `collect(step)` waits for the step's D2H copy and returns one token per
  sampling row. Generation logprobs are queued per request and attached to
  the tokens the core keeps.
- Recurrent state: the plan names each row's state block, and its window and
  the tokens it keeps of that with speculation; its state
  commands run on the forward stream before the step, and the runner's
  snapshot reservation hook returns the block the plan chose for that page.
- Speculative decoding: `speculate` and `can_chain` answer with the runner's
  own gates (draft seeds, sampling, graph buckets). A step with
  `decode_width > 1` launches through the MTP entry points, fused with its
  prefill rows; it is collected while its successor runs, and its last
  committed tokens are written back to `last_token[req]` for a plain step
  that may follow. Records keep a placeholder discipline in `token_ids` (the verify window per speculative row, one per
  plain sampling row), because the speculative runner reads the verify
  context and the host relay from it.
- Slots released after the last launch reach the runner through `release`, so
  its per-request state does not wait for another plan. Sleep mode drops the core's
  prefix cache (`drop_cached_contents`) before the arena's memory goes.

- Pipeline parallelism: the loop sends each plan before stage 0 launches it
  (see "Pipeline parallelism"), and takes the logprobs of a step that asked
  for any from the last stage. A later stage's runner launches the plan in
  `follow` and keeps `overlap_depth` steps in flight.

- DP attention: see "Multi-rank consistency". With pipeline stages, a
  filler step travels to the later stages like a plan, carrying the
  replicas' rows, so DP and PP combine with overlap scheduling.
- Media items: a request passes its prompt's media items at admission
  (`media`: content key, rows and token span per image or video, in prompt
  order). Their encoded rows live in arena slots of one group
  (`register_mm`), which compete with KV pages. The core caches items by
  key and shares them across requests by reference count; an item no
  request holds stays cached in an LRU, counted as free and reclaimed under
  pressure. A prefill holds every item it has yet to read. Each plan names
  the items the runner encodes before the forward (`mm_alloc`) and the slots
  of every item each prefill row reads (`mm_read`); the plan that computes
  the prompt is the request's last reader. A preempted request keeps its
  items; a recompute after the prompt finished finds them cached or, missed,
  claims them again. Released slots are zeroed by the next plan (`mm_zero`)
  before anything else lands on their pages.
- Encoder disaggregation: the same runner path reads the rows; only the
  writer differs. The control plane's fanned-out events claim each item before
  admission (`claim_media`), identically on every TP rank: a cached item
  needs no write, otherwise it stays pinned until no encoder writes it
  (`unpin`), and only a complete item is cached for other prompts.
  Admission hands the claims to the request. A claim also hands over the
  next plan's pending zeroes and state commands, which may cover the slots;
  the runner runs them at once, and TP0 sends the encoder its target only
  after an event recorded behind the next step has passed. A recompute that
  misses a reclaimed item asks for it again (`take_media_wants`): the
  coordinator encodes it anew into a fresh claim. Each admission, embedding
  arrival and refetch updates the request's prefill bound
  (`set_prefill_limit`).

## Verification

1. **Replay.** `tests/engine_core_golden.json.gz` holds, per replay
   configuration, the plan of every tick, every output event and every error
   the Python scheduler produced before it was removed. The core must
   reproduce them exactly (rows, `ctx`, `qlen`, page ids, state blocks and
   commands), page ids included: both drove the same arena code in the same
   order. `tests/record_engine_core_golden.py` records them again from the
   core, for an intended change in scheduling only.
2. **Invariants and fuzzing.** The simulator calls `EngineCore.check` after
   every tick: request slots and queues, device page-table row ownership,
   prefix reference counts against the page tables that hold each page, and
   working state blocks against the arena. `tests/test_engine_core_fuzz.py`
   draws a configuration and workload per seed, with no reference trace, and
   requires the oracle outputs and a fully free cache at the end
   (`--fuzz-seeds N` for a longer run).
3. **Live parity.** Greedy outputs with the core matched the Python scheduler
   on the parity configurations, within the run-to-run noise of hybrid and
   speculative models.
4. **Performance.** Scheduling CPU time per step, GPU idle time between steps
   and TPOT at several concurrencies, A/B inside one job.
