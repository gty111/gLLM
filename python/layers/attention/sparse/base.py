"""Shared runtime structure of indexer-selected sparse attention.

Qwen4 QSA, DeepSeek V3.2 DSA and DeepSeek V4 all score keys with an indexer,
select a causal top-k and attend over the selection in a paged cache. Their
kernels differ (GQA over token blocks, absorbed MLA over tokens, MQA with
sinks), but the system side is common: a forward prepares its batch layout
once, every sparse layer reuses it, and CUDA graphs replay the layout their
capture recorded. A backend owns that side; model layers keep the math.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Dict, Hashable, Optional

if TYPE_CHECKING:
    from gllm.runtime.forward_metadata import ForwardMetadataPlan
    from gllm.runtime.input_data import InputData


class SparseAttentionBackend(ABC):
    """Per-forward metadata and kernel dispatch for sparse attention layers.

    The model runner calls :meth:`prepare_metadata` once per forward through
    ``ForwardMetadataPlan.prepare_sparse_attention`` (also while capturing a
    graph). Layers read the result from
    ``input_data.forward_metadata_plan.sparse_attention_metadata``; ``None``
    means the forward was not prepared and layers take their portable path.
    """

    name = "sparse"

    @abstractmethod
    def prepare_metadata(
        self, input_data: "InputData", plan: "ForwardMetadataPlan"
    ) -> Any:
        """Return this forward's metadata (or ``None``)."""

    @staticmethod
    def forward_metadata(input_data: "InputData") -> Any:
        plan = getattr(input_data, "forward_metadata_plan", None)
        return None if plan is None else plan.sparse_attention_metadata

    @classmethod
    def forward_memo(
        cls, input_data: "InputData", *, share_unprepared: bool = True
    ) -> "ForwardMemo":
        """This forward's :class:`ForwardMemo`.

        Backends whose per-forward state is built on the device return a
        memo from :meth:`prepare_metadata`. A forward that was not prepared
        (direct model calls in tests) gets one tied to the batch metadata
        object, or, with ``share_unprepared=False``, a private one: callers
        that advance a batch in place between forwards without rebuilding
        its metadata (eager draft chains) must not see the previous values.
        """
        token = getattr(input_data, "metadata", None)
        memo = cls.forward_metadata(input_data)
        if isinstance(memo, ForwardMemo) and memo.token is token:
            return memo
        if not share_unprepared:
            return ForwardMemo(token)
        memo = getattr(input_data, "_sparse_forward_memo", None)
        if memo is None or memo.token is not token:
            memo = ForwardMemo(token)
            input_data._sparse_forward_memo = memo
        return memo


class ForwardMemo:
    """Layer-independent tensors of one forward.

    Batch layout derived on the device (index grids, kernel schedules) is
    the same for every sparse layer. The first layer that needs a value
    builds it and the rest reuse it; inside a CUDA graph capture the build
    is recorded once and replays with the batch. ``token`` is the batch
    metadata object the values were derived from: holding the object rather
    than its ``id()`` keeps a reused address from serving a stale batch.
    """

    __slots__ = ("token", "values")

    def __init__(self, token: Any):
        self.token = token
        self.values: Dict[Hashable, Any] = {}

    def get(self, key: Hashable, build: Callable[[], Any]) -> Any:
        if key in self.values:
            return self.values[key]
        value = self.values[key] = build()
        return value


class ShapePlanCache:
    """Kernel plans keyed by a batch shape that fixes their whole layout.

    Decode and speculative-verify batches are uniform, so one plan per shape
    serves every forward of that shape. A captured graph keeps a plan's
    buffer addresses, so plans used while capturing are kept for the process
    lifetime; other plans are recycled beyond ``eager_capacity``. Planning is
    host work that cannot run inside a capture: :meth:`get` returns ``None``
    there unless an eager forward of the same shape already prepared the plan.
    """

    def __init__(
        self,
        factory: Callable[[], Any],
        ready: Callable[[Any], bool],
        eager_capacity: int = 32,
    ):
        self._factory = factory
        self._ready = ready
        self._eager_capacity = eager_capacity
        self._plans: Dict[Hashable, Any] = {}
        self._captured: set = set()

    def get(self, key: Hashable, *, capturing: bool) -> Optional[Any]:
        plan = self._plans.get(key)
        if capturing:
            if plan is None or not self._ready(plan):
                return None
            self._captured.add(key)
            return plan
        if plan is None:
            eager = [k for k in self._plans if k not in self._captured]
            if len(eager) >= self._eager_capacity:
                del self._plans[eager[0]]
            plan = self._plans[key] = self._factory()
        return plan

    def is_captured(self, key: Hashable) -> bool:
        return key in self._captured
