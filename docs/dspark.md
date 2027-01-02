# DSpark speculative decoding

DSpark is a block draft model: from the target's hidden states it proposes
`k` tokens in one parallel forward instead of `k` autoregressive steps. gLLM
runs it as a drafter of the shared MTP speculative pipeline, so it gets the
same verify, acceptance, GDN checkpoint promotion, GPU input preparation,
CUDA graphs, overlap scheduling, prefix caching and structured-output
handling as MTP.

## Usage

```sh
gllm-frontend --model-path Qwen/Qwen3.8-27B -- \
    --speculative-backend dspark \
    --dspark-model-path /path/to/Qwen3.8-27B-DSpark \
    [--speculative-num-draft-tokens K]   # at most the checkpoint's block, the default
```

* Works with `--tp`, `--pp` and `--dp`; `--pp` needs CUDA graphs, as MTP does.
* Greedy and sampled requests both speculate. Sampled requests draw each
  draft from the request's temperature/top-k/top-p distribution and are
  verified with lossless rejection sampling, as with MTP. Batches with
  logprobs requests decode without speculation.
* Acceptance is logged as `MTP metrics: Mean acceptance length ...`.

## How it plugs into the MTP pipeline

`speculative/dspark_drafter.py` implements the two drafter operations:

* **`kv_sync`** runs after every target forward (prefill chunks, mixed
  batches, plain decode and verify; inside the verify CUDA graph too). The target backbone writes the hidden states of the draft's tap
  layers to a persistent buffer during every forward
  (`Qwen3_5Model.set_hidden_tap_sink`); the draft projects them into K/V for
  the same slots, at positions that count tokens (its rotary embedding is
  one-dimensional). Verify windows are written whole: rows past
  the accepted prefix are overwritten by the next window before any draft
  attention can read them.
* **`propose`** produces `k` drafts after each request's uncached last token
  `x1` from the
  draft K/V history `[0, context)`: greedy, or sampled from the request's
  transformed distribution `q`, which is kept for the accept test. Its inputs (anchor, context length,
  page table) are the `MtpGpuPrep` staging buffers, which a chained overlap
  step fills from the predecessor's device state, so drafting never touches
  the host. One CUDA graph is captured per verify bucket for greedy drafts
  and one for sampled drafts, whatever their sampling settings.

The projection of the taps is linear, so each rank projects what it holds and
the results are added up. Under TP the ranks reduce one hidden-sized tensor
per token instead of every tap. Across pipeline stages each stage adds its own
taps' projection to the sum it received and passes it on with the activations;
the draft model itself is on the last stage, which drafts ahead as with MTP.

The draft's K/V are extra layers of the target KV segment (the draft's
8 x 128 heads have the target's 4 x 256 bytes per token per layer), sharing
the target's page tables, slot mapping and prefix-cache pages.

## Performance

Qwen3.8-27B BF16 target, all serving defaults (CUDA graphs, overlap,
piecewise graphs, prefix caching), 32 chat prompts with thinking, 512-token
greedy outputs. Both drafters at the same `k`, one job, relative to no
speculation:

| Drafter | `k` | conc 1 | conc 4 | conc 16 | Mean acceptance length |
| --- | --- | --- | --- | --- | --- |
| MTP | 3 | 2.15x | 2.02x | 1.80x | 2.88 |
| DSpark | 3 | 2.27x | 2.20x | 1.78x | 2.93 |
| MTP | 5 | 2.32x | 2.04x | 1.77x | 3.41 |
| DSpark | 5 | 2.71x | 2.30x | 1.80x | 3.50 |
| MTP | 7 | 2.26x | 2.05x | 1.70x | 3.65 |
| DSpark | 7 | 2.91x | 2.33x | 1.92x | 3.84 |

Sampled requests (temperature 0.6, top-p 0.95, top-k 20; lossless rejection
sampling), same setup. The last column is a separate run of 64 such requests
at concurrency 16, started after the server has already handled a few
thousand requests:

| Drafter | `k` | conc 1 | conc 4 | conc 16 | Mean acceptance length | Long conc 16 acceptance |
| --- | --- | --- | --- | --- | --- | --- |
| MTP | 3 | 2.16x | 1.98x | 1.74x | 2.88 | 2.93 |
| DSpark | 3 | 2.27x | 2.06x | 1.81x | 2.83 | 2.92 |
| MTP | 5 | 2.21x | 1.84x | 1.82x | 3.40 | 3.43 |
| DSpark | 5 | 2.56x | 2.28x | 1.79x | 3.49 | 3.56 |
| MTP | 7 | 2.22x | 2.01x | 1.71x | 3.72 | 3.77 |
| DSpark | 7 | 2.71x | 2.43x | 1.85x | 3.85 | 3.90 |

DSpark drafts all `k` tokens in one forward, so a larger `k` costs it less
than MTP's `k` sequential head steps: up to `k = 7` its low-concurrency
speedup keeps growing while concurrency-16 throughput holds, whereas MTP's
speedup flattens at `k = 5` and its concurrency-16 throughput drops at
`k = 7` (the verify window grows with `k`).

## Checkpoints

`models/dspark.py` covers draft models made of Qwen3-style layers and a
vanilla Markov head, in the config layouts of SpecForge
(`RadixArk/Qwen3.8-27B-DSpark`) and speculators
(`RedHatAI/Qwen3.8-27B-speculator.dspark-preview`), with full or sliding-window
attention. Nothing in it depends on the target.

## Limitations

* The target is a Qwen3.5-architecture model (Qwen3.5, Qwen3.8), the only one
  that exports its hidden states, and its K/V must take as many bytes per token
  and layer as the draft's.
* The draft shares the target's vocabulary, embedding and LM head, and proposes
  from the anchor (`sample_from_anchor`).
* Batches with logprobs requests decode without speculation, as with MTP.
