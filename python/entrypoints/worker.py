"""One engine worker, started directly by the Rust ``gllm-frontend``.

The front end starts one process per local rank with the same engine
arguments plus ``--worker-index`` and ``--num-workers``. Every process builds
the engine config and model runner itself, so nothing is pickled across a
supervisor and no Python process sits between the front end and the workers.
Each worker prints one ``GLLM_READY <json>`` line once it is serving; the front
end starts serving after it has read one from every worker.

A worker exits when its front end goes away. Multi-node slaves keep using
``gllm.entrypoints.engine_server``.
"""

import json

from logger import logger

from gllm.entrypoints import cli_args
from gllm.entrypoints.engine_server import (
    _exit_with_parent,
    build_arg_parser,
    disagg_config_from_args,
    ready_info,
)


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
    from gllm.engine.llm import build_worker, ipc_paths, node_worker_ranks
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
    args = parser.parse_args()
    _exit_with_parent()
    quiet_hub_logging()
    init_logger()

    if args.ipc_prefix is None:
        raise SystemExit("--ipc-prefix is required")
    if args.launch_mode == "slave":
        raise SystemExit("slave nodes run gllm.entrypoints.engine_server")
    disagg_config = disagg_config_from_args(args) if args.skip_visual else None
    config = EngineConfig(disagg_config=disagg_config, **cli_args.engine_kwargs(args))
    if config.master_port is None:
        raise SystemExit("--master-port is required: every worker must use the same one")
    ranks = node_worker_ranks(config)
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
        args.host,
        ipc_paths(args.ipc_prefix),
        _Ready(lambda: ready_info(config, model_runner, args.ipc_prefix)),
        _LoadProgress(show=index == 0),
        args.media_arena,
    )
    logger.info(f"Starting worker {index} (rank {ranks[index]}) of {len(ranks)}")
    run_worker(worker)


if __name__ == "__main__":
    main()
