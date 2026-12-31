"""How a worker process starts and ends."""

import json
import os
import sys
import traceback
from dataclasses import dataclass
from typing import Optional

from logger import logger

from gllm.runtime.config import EngineConfig


@dataclass
class Launch:
    """How the front end starts one worker (``rust/protocol/src/launch.rs``);
    the defaults describe the only rank of an engine without one."""

    engine: EngineConfig
    rank: int = 0
    local_rank: int = 0
    pp_rank: int = 0
    dp_rank: int = 0
    tp_rank: int = 0
    # The address other nodes reach this node's workers at.
    node_addr: Optional[str] = None
    ipc_prefix: str = ""
    # Path of the front end's media arena.
    media_arena: Optional[str] = None
    # Inherited listening socket on the rendezvous port (rank 0 only).
    master_fd: Optional[int] = None

    @classmethod
    def from_json(cls, text: str) -> "Launch":
        fields = json.loads(text)
        return cls(engine=EngineConfig.resolved(fields.pop("engine")), **fields)


def run_worker(worker) -> None:
    """Bring ``worker`` up and run its loop, which returns only by raising;
    then end the process.

    It exits hard, on shutdown as after a crash. ``destroy_process_group`` is
    a collective that every rank must join: ranks get SIGINT at different
    points, and the others of a crashed one are still blocked in the forward's
    collectives, so it could wait forever inside NCCL. ``os._exit`` lets the
    OS reclaim the CUDA context, NCCL's descriptors and the memory at once; the
    front end sees the exit and tears down the rest of the group.
    """
    code = 1
    try:
        worker.init()
        worker.loop.run(worker)
    except KeyboardInterrupt:
        logger.info("Exit")
        code = 0
    except Exception as error:
        logger.error(error)
        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
