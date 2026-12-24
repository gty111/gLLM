"""The sockets between a replica's workers and its front end.

``connect`` sets up a rank's ends (``gllm._worker.Pull`` / ``Push``) for the
worker loop, which does all the sending and receiving
(``rust/worker/src/first_stage.rs`` and ``later_stage.rs``). A receiver binds
and a sender connects:

* front end -> driver: requests, aborts and commands; driver -> front end:
  tokens. The driver is the first stage's TP rank 0, one per DP replica;
* driver -> its TP peers: each iteration's input. It goes over sockets and not
  NCCL, whose broadcasts would share NVLink with the model's all-reduces;
* a first-stage rank -> the same TP rank of every later stage: its plans;
* the last stage's TP rank 0 -> driver: logprobs. Sampled tokens stay on the
  device.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from gllm._worker import Pull, Push
from gllm.distributed.parallel_state import (
    get_pp_rank,
    get_pp_size,
    get_rank,
    get_tp_rank,
    get_tp_size,
    is_output_rank,
    recv_obj_list,
    send_obj_list,
)


@dataclass
class Links:
    """One rank's ends; those it has no part in stay unset."""

    requests: Optional[Pull] = None
    output: Optional[Push] = None
    peers: List[Push] = field(default_factory=list)
    driver: Optional[Pull] = None
    stages: List[Push] = field(default_factory=list)
    # A later stage's messages from the first one.
    plans: Optional[Pull] = None
    # The driver's receiving end, or the last stage's sending one.
    logprobs: object = None


class _Paths:
    """Fixed socket paths: every worker runs on this node."""

    def __init__(self, schedule_path, token_path):
        self.schedule_path, self.token_path = schedule_path, token_path

    def plans(self, rank) -> str:
        return f"{self.schedule_path}_{rank}"

    def peer(self, rank) -> str:
        return f"{self.schedule_path}_tpinput_{rank}"


def _bind(host, dst) -> Pull:
    """Bind a free port and tell ``dst``, which connects to it, the address."""
    link = Pull(f"tcp://{host}:0")
    send_obj_list([f"tcp://{host}:{link.port}"], dst)
    return link


def _connect(src) -> Push:
    """Connect to the address ``src`` sends (:func:`_bind`)."""
    address = [None]
    recv_obj_list(address, src)
    return Push(address[0])


def connect(host_addr, launch_mode, master_addr, schedule_path, output_path, token_path,
            dp_rank=0, dp_size=1) -> Links:
    """This rank's links. Collective: on several nodes the ranks exchange
    their addresses, in the order the code below has."""
    rank, pp_rank, pp_size = get_rank(), get_pp_rank(), get_pp_size()
    tp_rank, tp_size = get_tp_rank(), get_tp_size()
    # A stage is a ``dp x tp`` grid: the same position of stage ``pp`` sits
    # ``pp * stage_size`` ranks above the first stage's.
    stage_size = dp_size * tp_size
    suffix = f"_dp{dp_rank}" if dp_size > 1 else ""
    local = _Paths(schedule_path, token_path + suffix) if launch_mode == "normal" else None
    links = Links()
    if pp_rank > 0:
        links.plans = Pull(local.plans(rank)) if local else _bind(host_addr, rank % stage_size)
        if is_output_rank():
            links.logprobs = Push(local.token_path) if local else _connect(rank % stage_size)
        return links

    if tp_rank == 0:
        links.requests = Pull(schedule_path + suffix)
        links.output = Push(output_path)
    later = [pp * stage_size + rank for pp in range(1, pp_size)]
    links.stages = [Push(local.plans(r)) if local else _connect(r) for r in later]
    if tp_rank > 0:
        links.driver = Pull(local.peer(rank)) if local else _bind(host_addr, rank - tp_rank)
        return links
    peers = range(rank + 1, rank + tp_size)
    links.peers = [Push(local.peer(r)) if local else _connect(r) for r in peers]
    if pp_size > 1:
        links.logprobs = Pull(local.token_path) if local else _bind(master_addr, later[-1])
    return links
