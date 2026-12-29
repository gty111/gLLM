"""One engine worker, started by the Rust front end (``gllm-frontend``, or the
offline ``gllm.LLM`` in-process).

The front end parses and checks the engine arguments and starts one process
per local rank with the resulting configuration; on a multi-node slave
(``--node-rank`` above 0) it starts only the workers.
Nothing is pickled across a supervisor and no Python process sits between the
front end and the workers. Each worker prints one ``GLLM_READY <json>`` line once it is
serving; the front end starts serving after it has read one from every worker.

A worker exits when its front end goes away.
"""

import argparse
import json
import os
import signal

from logger import logger


def node_addr(config) -> str:
    """The address other nodes reach this node's sockets at."""
    if config.node_addr or config.nnodes == 1:
        return config.node_addr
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

def disagg_config_from(config):
    """The LM side of encoder disaggregation: the slot pool, the per-item
    aggregator and the skeleton front-end path need a discovery endpoint;
    without one this is a plain text-only LM. ``None`` with a vision tower."""
    if not config.skip_visual:
        return None
    from gllm.disagg.config import DisaggConfig

    disagg = DisaggConfig(skip_visual=True)
    if config.discovery_endpoint:
        from gllm._worker import resolve_advertise_host
        from gllm.multimodal.common import processor_config_hash

        disagg.is_lm = True
        disagg.discovery_endpoint = config.discovery_endpoint
        disagg.processor_config_hash = processor_config_hash(config.model_path)
        disagg.advertise_host = resolve_advertise_host(
            config.nixl_advertise_host, config.discovery_endpoint
        )
        disagg.meta_bind = f"tcp://0.0.0.0:{config.meta_port}"
        disagg.nixl_backend = config.nixl_backend
        disagg.encoder_dp = max(1, config.encoder_dp)
    return disagg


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
    from gllm.runtime.overlap_runner import OverlapModelRunner
    from gllm.utils import init_logger
    from gllm.workers.worker import run_worker

    parser = argparse.ArgumentParser(description="One gLLM engine worker, started by the front end.")
    parser.add_argument("--engine-config", type=EngineConfig.from_json, required=True,
                        help="The engine configuration, as JSON.")
    parser.add_argument("--rank", type=int, required=True, help="Global rank.")
    parser.add_argument("--local-rank", type=int, required=True, help="Rank on this node: the GPU.")
    parser.add_argument("--ipc-prefix", required=True, help="IPC socket prefix.")
    parser.add_argument("--media-arena", default=None,
                        help="Shared-memory media arena (a path the workers open and map).")
    parser.add_argument("--master-fd", type=int, default=None,
                        help="Inherited listening socket on the rendezvous port (rank 0 only).")
    args = parser.parse_args()
    _exit_with_parent()
    quiet_hub_logging()
    init_logger()

    config = args.engine_config
    config.disagg_config = disagg_config_from(config)
    model_runner = OverlapModelRunner(config)
    worker = build_worker(
        config,
        model_runner,
        args.local_rank,
        args.rank,
        node_addr(config),
        ipc_paths(args.ipc_prefix),
        _Ready(lambda: ready_info(config, model_runner, args.ipc_prefix)),
        _LoadProgress(show=args.local_rank == 0),
        args.media_arena,
    )
    if args.master_fd is not None:
        # Processes this worker starts must not keep the port open.
        os.set_inheritable(args.master_fd, False)
        worker.master_fd = args.master_fd
    logger.info(f"Starting rank {args.rank}")
    run_worker(worker)


if __name__ == "__main__":
    main()
