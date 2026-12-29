"""One engine worker, started by the Rust front end (``gllm-frontend``, or the
offline ``gllm.LLM`` in-process).

The front end starts one process per local rank with the same engine
arguments plus ``--worker-index`` and ``--num-workers``; on a multi-node slave
(``--node-rank`` above 0) it starts only the workers.
Every process builds the engine config and model runner itself, so nothing is
pickled across a supervisor and no Python process sits between the front end
and the workers. Each worker prints one ``GLLM_READY <json>`` line once it is
serving; the front end starts serving after it has read one from every worker.

A worker exits when its front end goes away.
"""

import argparse
import json
import os
import signal

from logger import logger

from gllm.entrypoints import cli_args


def node_addr(config, override=None) -> str:
    """The address other nodes reach this node's sockets at."""
    if override or config.nnodes == 1:
        return override
    from gllm._worker import resolve_advertise_host

    return resolve_advertise_host(None, f"{config.master_addr}:{config.master_port}")


def rank_layout(rank: int, config):
    """``(pp_rank, tp_rank, dp_rank)`` of a global rank.

    With DP the world is a pp x dp x tp grid,
    ``global_rank = pp * S + dp * tp_size + tp`` with ``S = dp_size * tp_size``
    (the per-stage size): attention is TP within each DP group and experts are
    sharded across a stage's S ranks. It reduces to the plain pp x tp layout
    when ``dp_size == 1``.
    """
    stage_size = config.dp_size * config.tp_size
    within = rank % stage_size
    return rank // stage_size, within % config.tp_size, within // config.tp_size


def ipc_paths(prefix: str):
    """Front-end socket paths ``(schedule, output, token)`` under ``prefix``."""
    return tuple(f"ipc:///tmp/{prefix}_gllm_{name}" for name in ("schedule", "output", "token"))


def build_worker(config, model_runner, local_rank: int, rank: int, host,
                 paths, alive, load_progress, media_arena=None):
    """The worker object of one global rank (run it with ``run_worker``)."""
    from gllm.workers.core_worker import CoreWorker

    pp_rank, tp_rank, dp_rank = rank_layout(rank, config)
    worker = CoreWorker(config, model_runner, local_rank, pp_rank, tp_rank, paths, host,
                        alive, load_progress)
    # DP bookkeeping (logging + is_dp_attn); per-replica, set as attributes
    # rather than growing the Worker signature.
    worker.dp_rank = dp_rank
    worker.dp_size = config.dp_size
    worker.media_arena = media_arena
    return worker

def add_disagg_lm_args(p: argparse.ArgumentParser) -> None:
    """Flags of an LM node that receives visual embeddings from encoders."""
    # NIXL transport backend (PP0 receive side). The data-plane endpoint is
    # auto-negotiated via the metadata exchanged over the ZMQ control plane, so
    # there is no fixed listen port to configure here.
    p.add_argument("--nixl-backend", choices=["UCX"], default="UCX")
    p.add_argument(
        "--meta-port",
        type=int,
        default=0,
        help="Fixed TCP port for the PP0 per-item meta intake socket (encoders "
        "PUSH MmItemMeta here). 0 (default) = ephemeral; pin it for a firewalled "
        "cross-machine deploy so a static ingress rule can target it.",
    )
    p.add_argument(
        "--nixl-advertise-host",
        type=str,
        default="auto",
        help="Host the encoder connects back to for ZMQ meta. 'auto' (default) "
        "detects the routable egress IP toward the discovery server; pass an "
        "explicit IP to override, or '127.0.0.1' for single-node loopback.",
    )
    p.add_argument(
        "--encoder-dp",
        type=int,
        default=1,
        help="Number of encoder replicas expected in discovery before LM starts dispatching.",
    )
    # --- Discovery (Phase 4) ---
    p.add_argument("--service-name", type=str, default="gllm-lm-prod")
    p.add_argument(
        "--discovery-endpoint",
        type=str,
        default=None,
        help="discovery registry HOST:PORT (run gllm-discovery there)",
    )


def disagg_config_from_args(args):
    """The engine's encoder-disaggregation config for these flags.

    The LM-side manager (slot pool + per-item aggregator) and the skeleton
    front-end path are enabled when a discovery endpoint is wired and the
    vision tower is skipped; without one this is a plain text-only LM.
    """
    from gllm.disagg.config import DisaggConfig

    config = DisaggConfig(skip_visual=bool(args.skip_visual))
    if args.skip_visual and args.discovery_endpoint:
        from gllm._worker import resolve_advertise_host
        from gllm.multimodal.common import processor_config_hash

        config.is_lm = True
        config.discovery_endpoint = args.discovery_endpoint
        config.processor_config_hash = processor_config_hash(args.model_path)
        config.advertise_host = resolve_advertise_host(
            args.nixl_advertise_host, args.discovery_endpoint
        )
        config.meta_bind = f"tcp://0.0.0.0:{int(args.meta_port)}"
        config.nixl_backend = args.nixl_backend
        config.encoder_dp = max(1, args.encoder_dp)
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="One gLLM engine worker.")
    p.add_argument("--ipc-prefix", default=None,
                   help="IPC socket prefix chosen by the front end.")
    p.add_argument("--media-arena", default=None,
                   help="Shared-memory media arena of the front end (a path the "
                   "workers open and map).")
    cli_args.add_engine_args(p)
    cli_args.add_topology_args(p)
    # Encoder disaggregation: run as the LM node (no vision tower; visual
    # embeddings arrive from encoder servers found through discovery).
    p.add_argument("--skip-visual", action="store_true", default=False,
                   help="Do not load the vision tower (LM node of encoder disaggregation).")
    add_disagg_lm_args(p)
    return p


def _mrope_spec(model_runner):
    spec = model_runner.mm_mrope_spec()
    if spec is None:
        return None
    config = model_runner.model.config
    spatial_merge_size, tokens_per_second, per_frame_video = spec
    return {
        "image_token_id": int(config.image_token_id),
        "video_token_id": int(config.video_token_id),
        "spatial_merge_size": spatial_merge_size,
        "tokens_per_second": tokens_per_second,
        "per_frame_video": per_frame_video,
    }


def ready_info(config, model_runner, ipc_prefix: str) -> dict:
    """The ``GLLM_READY`` payload the front end configures itself from."""
    import torch

    gen = model_runner.model_loader.generation_config
    eos = gen.eos_token_id
    disagg = config.disagg_config
    return {
        "ipc_prefix": ipc_prefix,
        "dp_size": config.dp_size,
        "max_model_len": model_runner.model_max_length,
        "eos_token_ids": [eos] if isinstance(eos, int) else list(eos),
        "use_mm": bool(model_runner.use_mm),
        # Dtype of preprocessed media tensors (the vision encoder's dtype).
        "dtype": str(getattr(model_runner.model_loader, "dtype", "")).removeprefix("torch."),
        "sleep_mode": bool(config.sleep_mode),
        # The front end then sends skeleton prompts plus raw media references.
        "disagg_lm": bool(disagg is not None and disagg.is_lm),
        "sleep_idle_timeout": float(config.sleep_idle_timeout or 0.0),
        "sleep_idle_level": int(config.sleep_idle_level),
        # Sleep level 2 stops and restarts the workers, so the front end must
        # own every one of them.
        "full_sleep": bool(config.supports_full_sleep),
        "cuda": torch.version.cuda is not None,
        # Models with multimodal rotary positions: the front end computes each
        # media prompt's segment table from these.
        "mrope": _mrope_spec(model_runner),
        # Sampling defaults the front end applies when a request leaves them unset.
        "defaults": {
            "temperature": gen.temperature,
            "top_p": gen.top_p,
            "top_k": gen.top_k,
            "repetition_penalty": gen.repetition_penalty,
        },
    }


def _exit_with_parent() -> None:
    """Ask the kernel to SIGTERM us when the front end dies (Linux only)."""
    try:
        import ctypes

        PR_SET_PDEATHSIG = 1
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        pass


class _Ready:
    """Stands in for the launcher's shared alive array: a worker marks itself
    ready by setting its slot to 1, which prints the ready line."""

    def __init__(self, info):
        self._info = info
        self._state = {}

    def __getitem__(self, index):
        return self._state.get(index, 0)

    def __setitem__(self, index, value):
        self._state[index] = value
        if value == 1:
            print("GLLM_READY " + json.dumps(self._info()), flush=True)


class _LoadProgress:
    """Stands in for the shared weight-load progress array; the first worker
    draws the progress bar for its own shard."""

    def __init__(self, show: bool):
        self._show = show
        self._values = {}
        self._bar = None

    def __getitem__(self, index):
        return self._values.get(index, 0)

    def __setitem__(self, index, value):
        self._values[index] = value
        if not self._show:
            return
        if index % 2 == 0:
            from gllm.utils import get_model_load_pbar

            if self._bar is not None:
                self._bar.close()
            self._bar = get_model_load_pbar(value) if value else None
        elif self._bar is not None:
            self._bar.update(value - self._bar.n)
            if self._bar.n >= self._bar.total:
                self._bar.close()
                self._bar = None


def main():
    from gllm.runtime.config import EngineConfig
    from gllm.runtime.model_loader import quiet_hub_logging
    from gllm.runtime.model_runner import OverlapModelRunner
    from gllm.utils import init_logger
    from gllm.workers.worker import run_worker

    parser = build_arg_parser()
    parser.add_argument("--worker-index", type=int, required=True,
                        help="Local rank of this worker on its node.")
    parser.add_argument("--num-workers", type=int, required=True,
                        help="Workers the front end started on this node.")
    parser.add_argument("--master-fd", type=int, default=None,
                        help="Inherited listening socket on --master-port (rank 0 only).")
    args = parser.parse_args()
    _exit_with_parent()
    quiet_hub_logging()
    init_logger()

    if args.ipc_prefix is None:
        raise SystemExit("--ipc-prefix is required")
    disagg_config = disagg_config_from_args(args) if args.skip_visual else None
    config = EngineConfig(disagg_config=disagg_config, **cli_args.engine_kwargs(args))
    if config.master_port is None:
        raise SystemExit("--master-port is required: every worker must use the same one")
    ranks = config.node_ranks()
    if len(ranks) != args.num_workers:
        raise SystemExit(
            f"the front end started {args.num_workers} workers but this layout has {len(ranks)}"
        )
    index = args.worker_index
    model_runner = OverlapModelRunner(config)
    worker = build_worker(
        config,
        model_runner,
        index,
        ranks[index],
        node_addr(config, args.node_addr),
        ipc_paths(args.ipc_prefix),
        _Ready(lambda: ready_info(config, model_runner, args.ipc_prefix)),
        _LoadProgress(show=index == 0),
        args.media_arena,
    )
    if args.master_fd is not None:
        # Processes this worker starts must not keep the port open.
        os.set_inheritable(args.master_fd, False)
        worker.master_fd = args.master_fd
    logger.info(f"Starting worker {index} (rank {ranks[index]}) of {len(ranks)}")
    run_worker(worker)


if __name__ == "__main__":
    main()
