# DP Attention (Data-Parallel Attention + Expert Parallelism) — Design & Notes

This document describes how gLLM runs **DP attention** for MLA models (Deepseek-V2/V3,
Kimi/Moonlight): the Multi-head Latent Attention (MLA) KV cache is *sharded* across
data-parallel replicas instead of being *replicated* on every tensor-parallel rank,
while the MoE experts are sharded with Expert Parallelism (`EP = DP × TP`).

It also records the bug fixes made while bringing this up and the validation runs.

---

## 1. Motivation

MLA compresses the KV cache into a small per-token *latent* vector. Under plain
Tensor Parallelism (TP) that latent KV cache is **replicated on every TP rank** —
each rank stores the full latent KV for all sequences. For MLA this is wasteful:
the attention compute is cheap relative to the KV, so TP mostly buys you *duplicated
memory* rather than useful parallelism, and it caps how many sequences fit in the
KV cache.

**DP attention** fixes this by running `dp_size` independent full-model **replicas**.
Each replica:

- owns its **own scheduler + KV cache** and serves a *disjoint shard* of requests
  (round-robined by the frontend), so the MLA latent KV cache is **sharded across
  replicas** instead of replicated;
- runs attention entirely locally (TP *within* the replica, if `tp_size > 1`).

The MoE layers, however, must see the *global* token batch to route to experts that
live on other replicas. So the routed experts are sharded across the whole
**Expert-Parallel (EP)** group with the strict relation

```
EP = DP × TP        (per pipeline stage)
```

i.e. every GPU in a pipeline stage owns `1/EP` of the experts. Each MoE layer
gathers the global batch across the DP dimension, runs its local expert shard, and
sums expert contributions across the EP group (details in §5).

---

## 2. Parallelism layout & process groups

The world is a `pp × dp × tp` grid of `world = pp_size · dp_size · tp_size` ranks:

```
global_rank = pp_rank · S + dp_rank · tp_size + tp_rank,     S = dp_size · tp_size
```

`S` is the **stage size** (ranks per pipeline stage). Group construction lives in
`python/distributed/parallel_state.py::init_dp_ep`. Four group families are formed (every rank calls
`dist.new_group` the same number of times in the same order, so the NCCL groups line
up across ranks):

| Group | Members (fix / vary) | Used for |
|-------|----------------------|----------|
| **TP** subgroup | fix `(pp, dp)`, vary `tp` | attention heads, embedding/lm-head, o_proj/down_proj all-reduce; MLA latent KV replicated here |
| **DP** subgroup (`_DP_GROUP`) | fix `(pp, tp)`, vary `dp` | MoE token all-gather across the DP dimension (`dp_gather_hidden`) + the per-iter barrier (`dp_all_gather_rows`) |
| **EP** group (`_EP_GROUP`) | fix `pp`, all `(dp, tp)` = the `S` ranks of one stage | routed-expert reduction (`dp_reduce_routed`) |
| **PP** | adjacent stages via `rank ± S` | pipeline hidden-state exchange |

Example — `pp1 dp2 tp2` (4 GPUs, `S = 4`):

```
             tp0        tp1
   dp0    rank0      rank1        ← DP group 0 (one MLA KV shard, TP-replicated across rank0/1)
   dp1    rank2      rank3        ← DP group 1 (another MLA KV shard)

   TP groups : {0,1} {2,3}          (attention / dense all-reduce within a replica)
   DP groups : {0,2} {1,3}          (MoE gather + barrier, across replicas at same tp)
   EP group  : {0,1,2,3}            (expert all-reduce over the whole stage)
```

Key accessors in `parallel_state.py`: `is_dp_attn()` (`_DP_SIZE > 1`), `get_dp_size()`,
`get_dp_group()`, `get_ep_group()`, `get_ep_rank()`.

> On the `dp_size == 1` (non-DP) path gLLM keeps its usual TP/PP bookkeeping. On the
> DP path each replica is a self-contained **column driver** (own frontend sockets,
> own scheduler); only the `_DP_*` / `_EP_*` collectives cross replicas.

---

## 3. Request lifecycle & data flow

```
                         ┌──────────────────────── frontend (LLM engine) ───────────────────────┐
   HTTP  ─► add_requests ─► wait_lists ─► send_ipc_package                                        │
                                             │  dp_size>1: round-robin one seq per package        │
                                             ▼                                                    │
                    ┌───────── request_socket_dp0 ─────────┐   ┌──── request_socket_dp1 ────┐     │
                    ▼                                       │   ▼                            │     │
          DP0 driver (tp0)                                  │  DP1 driver (tp0)              │     │
             recv_ipc_package                               │    recv_ipc_package            │     │
             broadcast_input_to_tp ─► DP0 tp1 (follower)    │    broadcast_input_to_tp ─► ...│     │
             schedule_forward (barrier + forward)           │    schedule_forward            │     │
             process_output ─► send_output ─┐               │    ... ─► send_output ─┐       │     │
                                            ▼               │                        ▼       │     │
                                    frontend output PULL  ◄─┴────────────────────────┘  (fan-in)   │
                                            │  recv_ipc_package → running_maps[seq_id] → AsyncStream│
                                            └───────────────────────────────────────────────────► HTTP
```

- **Frontend → replica (round-robin):** `LLM._send_ipc_package_dp` sends each new
  sequence to exactly one DP replica (`request_socket_dp{d}`), advancing `_dp_rr`.
  A client can choose the replica with the `X-data-parallel-rank: d` header, e.g. to
  send a conversation back to the one that caches its prefix; a rank that does not
  exist is refused with a 400.
  That replica owns the seq's KV for its whole lifetime. Aborts are *broadcast* to
  all replicas (a replica that doesn't own the id ignores it).
- **Driver → TP peers:** only each replica's `tp_rank == 0` polls the frontend
  (`rust/worker/src/first_stage.rs`). It fans the input out to its TP peers over
  a CPU-side zmq PUSH/PULL so every column driver in the
  replica adds the same requests/aborts in lockstep — no NVLink contention with the
  model's per-layer all-reduce.
- **Replica → frontend (fan-in):** each driver PUSHes its output package into the
  shared frontend PULL. Packages are self-describing (`act_schedule_ids` aligned with
  `next_tokens`/`free_ids`) and keyed by `seq_id`, so ordering across replicas is
  irrelevant; the engine drains *all* queued packages each tick.

Engine flag: `--dp N` (see `rust/protocol/src/config.rs`). World size is
`pp·dp·tp`; with `--enable-ep` the experts shard across `EP = dp·tp` per stage.

---

## 4. The per-iteration lockstep barrier

Replicas depend on each other only through experts sharded across them, i.e. in a MoE
model with `--enable-ep`. After loading, `init_dp_lockstep` checks the model for such a
layer. Without one (a dense model, or a MoE model whose replicas each hold all experts)
every replica serves on its own: no barrier, no filler steps, graphs chosen per replica,
and an idle one sleeps while the others work. The rest of this section, and what §6
says about agreeing on graphs, is about replicas in lockstep.

Because each replica schedules *independently*, at any step some replicas may have
work and others may be idle. But the MoE runs collectives over the DP/EP group, so
**all replicas must enter — and skip — the forward together**. This is enforced by a
single unconditional all-gather every iteration (`Worker.dp_join`),
joined by the worker loop (`join` in `rust/worker/src/first_stage.rs`). If every replica is
idle, all of them skip the forward in unison. Otherwise an idle replica rides along
with a filler of one row that the others' graphs take (`fill`), staged by
`InputData.stage_padding`.

`dp_all_gather_rows` (in `parallel_state.py`) all-gathers each replica's
`ReplicaStep` (its tokens; its decode, verify and prefill rows; the rows it drafts
for and how), a fixed-size collective that doubles as the barrier. It tells everyone
whether anyone has work and which graphs all of them can replay (§6).

**Correctness invariant.** The barrier is per-DP-group (`{0,2}` and `{1,3}` in the
example). Because the two TP peers of a replica (`rank0`/`rank1`) run an *identical*
column-driver schedule (same requests via `broadcast_input_to_tp`, same tokens via
greedy sampling / `broadcast_tokens_to_tp`), both DP groups gather the same
rows and therefore make the same run/skip decision. If that invariant
were ever violated (TP peers disagreeing on their rows), one DP group would run the
`ep_all_reduce` while the other skipped it and the stage-wide collective would hang —
see the determinism fixes in §7.

---

## 5. MoE forward under DP + EP

The worker publishes the token count for each replica before every forward.
`dp_ep_moe_routed` gathers tokens in DP order, runs the local experts and sums
the partial results for the rows owned by this replica. Shared experts still
run on local tokens.

```python
global_hidden = dp_gather_hidden(hidden_states, counts)
routed = experts(global_hidden, gate(global_hidden))
local_output = dp_reduce_routed(routed, counts)
```

With TP=1 the stage-local DP and EP groups have the same rank order. For
uniform counts, including padded decode graph buckets, the worker uses
fixed-size all-gather and reduce-scatter. For uneven prefill or mixed batches
on NVIDIA GPUs, the worker uses one NCCL4Py communicator per stage.

- All-GatherV groups one broadcast per nonempty replica. Each broadcast writes
  directly to its slice of the compact global tensor.
- Reduce-ScatterV groups one reduce per nonempty replica at every DP size.
  Each rank allocates only its own output. With more than two contributors,
  BF16 summation order can differ from all-reduce and change greedy tokens.
- TP>1 keeps the padded input gather and the EP all-reduce followed by slicing.

Run `torchrun --standalone --nproc-per-node=4 tests/check_ragged_collectives.py`
to check rank ownership and empty shards. Add `--pp 2` to check stage isolation.

---

## 6. CUDA graph & overlap scheduling compatibility

- **CUDA graph.** The MoE collectives are captured inside the graphs, so either
  every replica replays the same graph or all run eagerly. Each rank decides from
  the rows the barrier gathered and nothing else (`plan_dp_step` in
  `python/runtime/dp_step.py`):
  - every replica decodes (or is idle): the decode graph of the smallest captured
    bucket that holds the largest replica;
  - every replica verifies drafts (or is idle): the verify graph, likewise;
  - otherwise, with `--piecewise-cuda-graph on`, the smallest piecewise bucket that
    holds the largest replica, if its fixed-shape layout takes each replica's decode
    and prefill rows;
  - otherwise eager, with the variable-length gather.

  The global MoE batch of a graph is a static `dp_size · bucket`. When one replica
  prefills while another decodes, most rows of the latter are padding. A captured MoE
  layer lowers their router logits for the rank's own experts (`DpPadding`), on every
  rank, so no expert computes them.
- **Speculative decoding.** Each replica decides on its own whether its decode rows
  speculate, so in one step some may verify while others prefill or decode. A step has
  up to two phases with collectives, and the replicas agree on each:
  - *Drafting*, if the drafter runs routed experts (an MTP head of a MoE model). If any
    replica drafts, all of them replay the same draft graph before the target forward: the
    bucket of the largest, sampled or penalized if any replica's rows are. A replica
    without rows to draft for replays it on padding rows. A dense drafter (DSpark) runs
    on its own.
  - *The target forward*, chosen as above. With speculation the mixed graphs take verify
    rows and prompts, so a step in which one replica verifies and another runs plain
    decode rows is eager.

  An idle replica's filler is then one dummy verify row. The refresh of the draft head's
  KV stops after its attention and needs no agreement. With pipeline stages the last one
  drafts after it samples, in as many chains as the replica with the most rows needs.
  Speculation with DP and EP needs CUDA graphs.
- **Overlap (async) scheduling.** The DP path is compatible; the per-iter barrier and
  the gathered rows flow through the same stage message (`DpStep` in
  `rust/protocol/src/stage.rs`). For `pp > 1` they ride the message to the later stages,
  which reach the same decision without a barrier of their own.

---

## 7. Bug fixes made during bring-up

### 7.1 Lost-request race on `wait_lists` (tail-of-run hang) — **primary fix**

**Symptom.** Under high concurrency, MMLU-Pro runs reliably stalled near the tail
(e.g. 294–323/400). All workers were **idle-spinning** the barrier (not deadlocked),
the engine event loop was idle, yet the client waited forever on ~5–20% of requests.
A freshly `curl`ed request was still served correctly. Reproduced under *every* worker
config (overlap+graph, eager+graph, eager+no-graph) → the bug was **engine-side**, not
in the worker collectives.

**Root cause.** The async server runs both request intake (`add_requests`) and the
engine step (`send_ipc_package`) on the event loop's **default `ThreadPoolExecutor`**
(many threads, via `make_async`). They touched `self.wait_lists` with no lock:

```
Thread A (send_ipc_package): for seq in wait_lists: dispatch(seq)
Thread B (add_requests):      wait_lists.extend([new_seq])   # lands in the gap
Thread A:                     self.wait_lists = []           # new_seq silently dropped
```

A request appended in the window between the dispatch loop and the `wait_lists = []`
reset was **discarded** — never sent to any worker, so its `AsyncStream` never
finished and the HTTP request hung. The DP path (`_send_ipc_package_dp`) has a wider
window (per-seq zmq sends before the reset), which is why DP+EP tripped it most often.

**Fix** (`python/engine/llm.py`, `python/engine/async_llm.py`): guard the intake queues
with `self._pending_lock` and **atomically snapshot-and-clear** them:

```python
def send_ipc_package(self, log=True):
    with self._pending_lock:
        if not self.wait_lists and not self.abort_ids:
            return
        wait_lists, abort_ids = self.wait_lists, self.abort_ids
        self.wait_lists, self.abort_ids = [], []      # anything new goes to the next tick
    for seq in wait_lists:
        self.running_maps[seq.seq_id] = seq
    ...
```

`add_requests` appends under the same lock; `check_abort_seqs` iterates a snapshot of
`running_maps` (`list(...)`) and appends aborts under the lock.

### 7.2 Non-deterministic decode-token-budget jitter (TP/PP desync)

`scheduler.get_balanced_decode_token_budget` used `random.randint`, whose RNG diverged
across TP peers, so peers picked different batch sizes and deadlocked the stage-wide
MoE/EP all-reduce (and PP hidden exchange). Replaced with a **deterministic rotating
counter** (`_decode_budget_jitter`) advanced in lockstep by every rank.

### 7.3 Broadcast source rank for a TP subgroup not containing global rank 0

`dist.broadcast(..., src=get_output_rank())` failed with *"Global rank 0 is not part of
group"* when a DP replica's TP subgroup didn't include rank 0. Fixed to use the group's
own tp0 (`get_rank() - get_tp_rank()`) as the source.

### 7.4 `KeyError` on stale post-free token

Under overlap scheduling a worker can emit a trailing token for a sequence it freed one
step earlier (EOS detected after the next step launched). The engine's
`_apply_ipc_package` now uses `running_maps.get(id)` and drops such stale tokens instead
of crashing.

### 7.5 Per-replica scheduler logging

Scheduler stats were gated on `get_rank() == 0`, so only DP0 logged. Changed to
`get_pp_rank() == 0 and get_tp_rank() == 0` so **each** replica's driver logs its own
`#wait/#run/#prefill/#decode/…` line.

---

## 8. Idle replicas

A replica that serves on its own blocks on its input when it has no work. Replicas
in lockstep keep joining the barrier while any of them has work, and block only once a
barrier found all of them idle; the front end then wakes every replica when a request
arrives.

---

## 9. Validation

Model: `Moonlight-16B-A3B-Instruct` (FP8), 4× H20, MMLU-Pro, greedy
(`temperature=0`), `--no-overlap-scheduling --disable-cuda-graph --model-max-length 8192`.

**DP correctness vs non-DP baseline** — same 4 GPUs, same `EP=4`, full 1400-question
MMLU-Pro (14 subjects), concurrency 256:

| Config | TOTAL accuracy | empty/lost |
|--------|----------------|------------|
| **DP**  `--tp 2 --dp 2 --enable-ep` (TP2×DP2×EP4) | **48.79 %** (683/1400) | 0/1400 |
| **non-DP** `--tp 4 --dp 1 --enable-ep` (TP4×EP4)  | **48.43 %** (678/1400) | 0/1400 |

Δ = 0.36 % (5 questions), within floating-point noise (TP reduction-order differences
occasionally flip a greedy argmax). Per-subject deltas are single-digit and mixed-sign
— no systematic bias → **the DP-attention implementation is numerically aligned with
the non-DP path.**

**Stress / stability.** 1400 requests @ concurrency 256 on the DP instance completed
with **0 empty responses and no tail stall**; GPUs stayed 47–80 % utilized. Before the
§7.1 fix the same load reliably hung near the tail.

---

## 10. Usage

```bash
# DP attention: TP2 × DP2, experts sharded EP = DP·TP = 4 (4 GPUs)
gllm-frontend --model-path <MLA-model> -- \
    --tp 2 --dp 2 --enable-ep \
    --model-max-length 8192
```

- `--dp N` — number of DP-attention replicas (MLA KV cache is sharded across them).
- `--enable-ep` — shard MoE experts across `EP = dp·tp` ranks per pipeline stage.
- Works together with `--pp`, CUDA graph, and overlap scheduling (§6).
- Constraint: `EP = DP × TP` (per stage) — enforced by the group layout in `init_dp_ep`.
