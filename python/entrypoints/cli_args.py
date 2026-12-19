"""Engine CLI arguments of the workers the Rust front end starts
(``gllm.entrypoints.worker``).

Each group owns one part of the surface; :func:`engine_kwargs` builds the
engine's kwargs from the parsed namespace, so an argument and its plumbing to
the engine are declared once.
"""

import argparse
import dataclasses

from gllm.runtime.config import EngineConfig

# Field names of the engine config; ``engine_kwargs`` forwards exactly the
# parsed args that match one of these.
_ENGINE_CONFIG_FIELDS = {f.name for f in dataclasses.fields(EngineConfig)}


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model-path",
        help="Path to the model, either from local disk or from huggingface",
        type=str,
        required=True,
    )
    p.add_argument(
        "--load-format",
        type=str,
        choices=["auto", "dummy"],
        help="auto: actually load model weights; dummy: initialize the model with random values",
        default="auto",
    )
    p.add_argument(
        "--model-max-length",
        type=int,
        help="Maximum sequence length supported by the model (including prompt and generated tokens)",
        default=None,
    )


def add_dist_args(p: argparse.ArgumentParser, *, tp_help: str = None) -> None:
    p.add_argument("--master-addr", type=str, default="0.0.0.0",
                   help="Node 0's address: the NCCL rendezvous of a multi-node engine.")
    p.add_argument(
        "--master-port",
        type=str,
        help="NCCL rendezvous port (auto-selects a free port when unset).",
        default=None,
    )
    p.add_argument(
        "--tp",
        type=int,
        help=tp_help or "Number of tensor parallel degrees",
        default=1,
    )


def add_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--gpu-memory-util",
        type=float,
        help="Share of the GPU memory free before the weights load that the "
             "engine may use in all (weights, activations, CUDA graphs and KV "
             "cache); the rest is left to other processes. Default: the cache "
             "takes whatever the measured runtime headroom leaves.",
        default=None,
    )
    p.add_argument(
        "--sleep-mode",
        dest="sleep_mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Allocate model weights and the KV cache arena from releasable "
            "memory pools so an idle server can free most of its GPU memory "
            "(POST /sleep, /wake_up; requests wake it automatically). Level 1 "
            "backs up weights to host memory. Level 2 shuts down local workers. "
            "Default: on."
        ),
    )
    p.add_argument(
        "--sleep-idle-timeout",
        type=float,
        default=0.0,
        help=(
            "With sleep mode on, put the server to sleep after this many "
            "seconds without any request in flight; 0 (default) disables idle "
            "sleep so only the explicit endpoints trigger it."
        ),
    )
    p.add_argument(
        "--sleep-idle-level",
        type=int,
        choices=(1, 2),
        default=1,
        help="Sleep level used by --sleep-idle-timeout (default: 1).",
    )
    p.add_argument(
        "--enable-prefix-caching",
        dest="enable_prefix_caching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable KV cache reuse across requests (default: on)",
    )
    p.add_argument(
        "--page-size", type=int, help="Number of tokens in a page", default=16
    )
    p.add_argument(
        "--attention-backend",
        type=str,
        choices=["auto", "fa4", "flashinfer", "fa3"],
        default="flashinfer",
        help=(
            "Attention backend for paged-QKV attention and varlen prefill "
            "paths. FlashInfer is used by default; startup config validation "
            "resolves the selected backend before model construction."
        ),
    )
    p.add_argument(
        "--vision-attention-backend",
        type=str,
        choices=["auto", "fa4", "flashinfer", "fa3"],
        default="auto",
        help=(
            "Attention kernel of the vision tower, independent of "
            "--attention-backend. 'auto' takes the first of fa4, flashinfer, "
            "fa3 (fa3 first on SM8x) that runs on the GPU for the tower's "
            "head shape. Give the encoder service the same value."
        ),
    )
    p.add_argument(
        "--mla-decode-backend",
        type=str,
        choices=["fa4", "flashmla", "triton"],
        default="fa4",
        help=(
            "MLA decode attention backend. 'fa4' (default) uses upstream "
            "FlashAttention-4 absorbed MLA; 'flashmla' uses "
            "DeepSeek FlashMLA (auto-bumps page_size to 64); 'triton' uses "
            "the in-tree Triton kernel. Startup config validation resolves "
            "unavailable backends before model construction."
        ),
    )
    p.add_argument(
        "--mamba-ssm-cache-dtype",
        type=str,
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
        help=(
            "Recurrent-state (SSM/GDN) cache precision for hybrid "
            "linear-attention models such as Qwen3.5. 'auto' (default) follows "
            "the checkpoint's mamba_ssm_dtype hint when present and otherwise "
            "uses the activation dtype. An explicit dtype overrides that hint; "
            "float32 uses 2x the state bytes of bf16. The recurrence accumulates "
            "in fp32 inside the kernels either way. No effect on non-hybrid "
            "models."
        ),
    )
    p.add_argument(
        "--ple-cpu-offload",
        action="store_true",
        default=False,
        help=(
            "Keep n-gram embedding (PLE) tables in host memory instead of GPU "
            "memory; each step's kernel reads only the rows it looks up, over "
            "the host link. Frees the tables' GPU memory for the KV cache. No "
            "effect on models without n-gram embeddings."
        ),
    )
    p.add_argument(
        "--ssm-shared-prefix-snapshots",
        action="store_true",
        help=(
            "Experimental: checkpoint a shared prefix when a hybrid model must "
            "replay at least 256 tokens before branching. Requires prefix caching. "
            "May add a prefill step and change floating-point results."
        ),
    )
    p.add_argument(
        "--ssm-snapshot-stride-tokens",
        type=int,
        default=256,
        help=(
            "Token granularity at which a hybrid model's recurrent state is "
            "cached for prefix reuse (default: 256). Rounded down to whole KV "
            "pages, floored at one page. Smaller means finer restore points on "
            "a prefix-cache hit (less tail recompute) but more state blocks "
            "reserved per prompt; those blocks come from the same pool live "
            "sequences borrow their rolling state from, so going too small "
            "starves sequence admission. Also the grid the scheduler aligns "
            "prefill chunk cuts to (a chunk must END on a boundary for its "
            "state to be cacheable). Only affects hybrid linear-attention "
            "models (e.g. Qwen3.5) with prefix caching enabled."
        ),
    )
    p.add_argument(
        "--kv-cache-dtype",
        type=str,
        choices=["auto", "fp8"],
        default="auto",
        help=(
            "Attention K/V cache precision. 'auto' (default) stores the model's "
            "activation dtype; 'fp8' stores float8_e4m3fn, dequantized by the "
            "checkpoint's per-layer k_scale / v_scale (1.0 when absent). "
            "Supported by Qwen4 (QSA) models."
        ),
    )
    p.add_argument(
        "--mla-cache-dtype",
        type=str,
        choices=["bf16", "fp8"],
        default="bf16",
        help=(
            "MLA latent KV cache precision for DeepSeek Sparse Attention "
            "(V3.2). 'bf16' (default) stores a full-precision latent cache and "
            "runs dense decode (exact for prompts <= index_topk). 'fp8' stores "
            "the FlashMLA FP8-packed cache to drive SM90 sparse decode for long "
            "context. No effect on non-DSA models."
        ),
    )
    p.add_argument(
        "--disable-cuda-graph",
        help=(
            "Disable all CUDA graphs, including decode, MTP draft/verify, "
            "and mixed-MTP piecewise graphs."
        ),
        action="store_true",
    )
    p.add_argument(
        "--piecewise-cuda-graph",
        choices=["auto", "on", "off"],
        default="on",
        help=(
            "Piecewise CUDA graphs for prefill and mixed forwards (default: "
            "'on'). 'auto' preserves only the historical MTP mixed-forward "
            "optimization, 'on' enables the "
            "generic path for supported models, and 'off' disables only "
            "piecewise graphs. --disable-cuda-graph still disables all graph "
            "families."
        ),
    )
    p.add_argument(
        "--max-piecewise-cuda-graph-tokens",
        type=int,
        default=None,
        help=(
            "Maximum token bucket captured for piecewise CUDA graphs. The "
            "default uses the runtime max batched-token budget; larger batches "
            "safely fall back to eager execution."
        ),
    )
    p.add_argument(
        "--max-cuda-graph-bs",
        type=int,
        help=(
            "Maximum batch size for CUDA graph capture. "
            "Larger values allow more decode batches to benefit from CUDA graphs "
            "but increase startup time and GPU memory usage during graph capture. "
            "Default: 512."
        ),
        default=512,
    )


def add_scheduler_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--maxd",
        type=int,
        help="Maximum decode token count per batch (Token Throttling)",
        default=512,
    )
    p.add_argument(
        "--maxp",
        type=int,
        help="Maximum prefill token count per batch (Token Throttling) or token budget in Sarathi-Serve",
        default=8192,
    )
    p.add_argument(
        "--minp",
        type=int,
        help="Minimum prefill token count per batch (Token Throttling)",
        default=32,
    )
    p.add_argument(
        "--iterp",
        type=int,
        help="Number of iterations to process waiting prefill tokens (Token Throttling)",
        default=8,
    )
    p.add_argument(
        "--init-new-token-ratio",
        type=float,
        help="Initial/ceiling fraction of remaining output length reserved for "
        "in-flight decodes (adaptive KV admission control)",
        default=0.7,
    )
    p.add_argument(
        "--min-new-token-ratio",
        type=float,
        help="Floor the new-token-ratio decays toward when the system is stable "
        "(adaptive KV admission control)",
        default=0.1,
    )
    p.add_argument(
        "--schedule-method",
        type=str,
        choices=["split_pd", "chunked_prefill", "token_throttling"],
        help="Specify scheduling method",
        default="chunked_prefill",
    )


def add_mtp_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--speculative-backend",
        choices=["none", "mtp", "dspark"],
        default=None,
        help="Explicit speculative backend; omission preserves --mtp-enabled policy.",
    )
    p.add_argument(
        "--speculative-num-draft-tokens",
        type=int,
        default=None,
        help="Fixed proposal count selected at startup. Defaults: MTP=3, DSpark=7; "
        "DSpark supports 1..7.",
    )
    p.add_argument(
        "--dspark-model-path",
        type=str,
        default=None,
        help="Local standalone Qwen3.8 DSpark checkpoint directory.",
    )
    p.add_argument(
        "--mtp-enabled",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help="MTP speculative decoding: 'auto' (default) enables it iff the "
        "checkpoint ships an MTP head; 'on'/'off' force it. Use 'off' for a "
        "non-speculative baseline.",
    )
    p.add_argument(
        "--mtp-max-batch",
        type=int,
        default=0,
        help="Speculate only while the decode batch has at most this many "
        "sequences. Speculation "
        "multiplies per-step target work by 1+k, so it pays off only while the "
        "batch leaves the GPU under-utilized; past the crossover a plain step is "
        "faster. 0 (default) always speculates. Pick the value from a "
        "concurrency sweep -- it depends on the model and GPU.",
    )


def add_mm_processor_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--mm-processor-min-pixels",
        type=int,
        help="Minimum pixels for multimodal processor",
        default=None,
    )
    p.add_argument(
        "--mm-processor-max-pixels",
        type=int,
        help="Maximum pixels for multimodal processor",
        default=None,
    )


def add_topology_args(p: argparse.ArgumentParser) -> None:
    """Parallel layout and multi-node launch."""
    p.add_argument("--pp", dest="pp_size", type=int, help="Number of pipeline stages", default=1)
    p.add_argument(
        "--dp",
        dest="dp_size",
        type=int,
        help=(
            "Number of data-parallel (DP-attention) replicas. World size is "
            "pp*dp*tp; with EP enabled the MoE experts are sharded across "
            "EP = dp*tp ranks per pipeline stage."
        ),
        default=1,
    )
    p.add_argument(
        "--enable-ep",
        dest="use_ep",
        action="store_true",
        default=False,
        help=(
            "Enable expert parallelism. EP is OFF by default because for many "
            "MoE configs (e.g. Qwen3-30B-A3B with num_experts=128, top_k=8 on "
            "TP=4 / a single node) the EP path leaves each rank with only a "
            "small slice of experts, so the per-expert GEMM is too thin to "
            "saturate the SMs. Pass --enable-ep to opt into expert parallelism."
        ),
    )
    p.add_argument(
        "--assigned-layers",
        type=str,
        help="If the model have 64 layers, we can set it to 16,16,16,16 or 16,16,17,15",
        default=None,
    )
    # Multi-node: --tp/--pp/--dp are the global sizes; each node runs an
    # even, contiguous share of the ranks.
    p.add_argument("--nnodes", type=int, default=1, help="Number of nodes.")
    p.add_argument("--node-rank", type=int, default=0,
                   help="This node's rank; node 0 runs the front end and the others only workers.")
    p.add_argument("--node-addr", default=None,
                   help="This node's address other nodes connect to (default: the "
                   "interface that reaches --master-addr).")


def add_engine_args(p: argparse.ArgumentParser, *, tp_help: str = None) -> None:
    """Every engine-facing argument both entrypoints share."""
    add_model_args(p)
    add_dist_args(p, tp_help=tp_help)
    add_runtime_args(p)
    add_scheduler_args(p)
    add_mtp_args(p)
    add_mm_processor_args(p)


# Args whose dest matches an EngineConfig field are forwarded to the engine
# verbatim by ``engine_kwargs`` below; entrypoints never pass engine fields
# explicitly (they mutate the args namespace instead), so kwargs can never collide.


def engine_kwargs(args: argparse.Namespace) -> dict:
    """Engine constructor kwargs for the arguments added by :func:`add_engine_args`.

    Keeps the argument and its plumbing in one place -- an entrypoint that adds
    the group but forgets the kwarg is the failure mode this module exists to
    prevent. Entrypoint-specific kwargs (parallelism topology, disagg config,
    ...) are passed by the caller alongside ``**engine_kwargs(args)``.

    The mapping is derived from :class:`gllm.runtime.config.EngineConfig`:
    every parsed argument whose name is an ``EngineConfig`` field is forwarded
    verbatim, so a new engine knob only needs its argparse definition above.
    Entrypoint-only args (``--host`` / ``--port`` / ...) are not fields and are
    filtered out. The few args whose *value* or *name* differs from the engine
    kwarg (``--tp`` -> ``tp_size``; the ``auto``/``on``/``off`` tri-state
    flags) are converted explicitly below.
    """
    kwargs = {
        name: value
        for name, value in vars(args).items()
        if name in _ENGINE_CONFIG_FIELDS
    }
    kwargs["tp_size"] = args.tp
    kwargs["piecewise_cuda_graph"] = {
        "auto": None,
        "on": True,
        "off": False,
    }[args.piecewise_cuda_graph]
    kwargs["mtp_enabled"] = {"auto": None, "on": True, "off": False}[args.mtp_enabled]
    return kwargs


_TRI_STATE = {None: "auto", True: "on", False: "off"}
# Engine kwargs whose CLI dest has another name.
_KWARG_DEST = {"tp_size": "tp"}


def engine_parser() -> argparse.ArgumentParser:
    """The engine arguments a worker parses, without the per-worker ones."""
    p = argparse.ArgumentParser(add_help=False)
    add_engine_args(p)
    add_topology_args(p)
    return p


def engine_argv(**kwargs) -> list:
    """The worker command line for engine kwargs (the inverse of
    :func:`engine_kwargs`); kwargs left out keep the CLI defaults, so an
    engine started from Python matches one started from the command line.
    ``model_path`` is passed separately."""
    actions = {a.dest: a for a in engine_parser()._actions if a.option_strings}
    argv = []
    for name, value in kwargs.items():
        action = actions.get(_KWARG_DEST.get(name, name))
        if action is None or name == "model_path":
            raise TypeError(f"unknown engine argument {name!r}")
        flag = action.option_strings[0]
        if action.choices == ["auto", "on", "off"] and value in _TRI_STATE:
            value = _TRI_STATE[value]
        if isinstance(action, argparse.BooleanOptionalAction):
            argv.append(flag if value else "--no-" + flag[2:])
        elif isinstance(action, argparse._StoreTrueAction):
            if value:
                argv.append(flag)
        elif value is not None:
            argv += [flag, str(value)]
    return argv
