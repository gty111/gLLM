"""One engine worker (``python -m gllm.workers``), started by the Rust front end (``gllm-frontend``, or the
offline ``gllm.LLM`` in-process).

The front end parses and checks the engine arguments and starts one process
per local rank, whose only argument is a JSON :class:`Launch`; on a multi-node
slave (``--node-rank`` above 0) it starts only the workers.
Nothing is pickled across a supervisor and no Python process sits between the
front end and the workers. Each worker prints one ``GLLM_READY <json>`` line once it is
serving; the front end starts serving after it has read one from every worker.

A worker exits when its front end goes away.
"""

import json
import os
import signal
import sys

from logger import logger


def _mrope_spec(model_runner):
    spec = model_runner.media.mrope_spec()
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
        "disagg_lm": config.receives_embeddings,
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


def main():
    from gllm.runtime.model_loader import quiet_hub_logging
    from gllm.runtime.overlap_runner import OverlapModelRunner
    from gllm.utils import init_logger
    from gllm.workers.launch import Launch, run_worker
    from gllm.workers.worker import Worker

    launch = Launch.from_json(sys.argv[1])
    _exit_with_parent()
    quiet_hub_logging()
    init_logger()
    if launch.master_fd is not None:
        # Processes this worker starts must not keep the port open.
        os.set_inheritable(launch.master_fd, False)

    model_runner = OverlapModelRunner(launch.engine)

    def report_ready():
        info = ready_info(launch.engine, model_runner, launch.ipc_prefix)
        print("GLLM_READY " + json.dumps(info), flush=True)

    logger.info(f"Starting rank {launch.rank}")
    run_worker(Worker(launch, model_runner, report_ready))


if __name__ == "__main__":
    main()
