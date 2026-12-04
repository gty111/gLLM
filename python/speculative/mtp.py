"""MTP (Multi-Token Prediction) speculative decoding.

Method bodies here were moved verbatim out of ``gllm.runtime.model_runner``;
:class:`MtpMixin` is mixed into ``ModelRunner`` (and thereby
``OverlapModelRunner``) so every ``self`` reference and call site keeps its
original meaning.
"""

import contextlib
from typing import List, Optional

import torch
import torch.distributed as dist
from attr import dataclass
from logger import logger
from tqdm import tqdm

from gllm.distributed.parallel_state import (
    get_local_rank,
    get_rank,
    get_tp_group,
    get_tp_rank,
    get_tp_size,
    is_dp_attn,
    is_first_pp_rank,
    is_last_pp_rank,
)
from gllm.layers.sampler import _joint_top_k_top_p_probs
from gllm.runtime.forward_metadata import ForwardMetadataPlan
from gllm.runtime.input_data import InputData
from gllm.runtime.sequence import GenerationSequence
from gllm.speculative.async_state import MtpAsyncBatchState, MtpAsyncCompletion
from gllm.speculative.gpu_prep import MTP_DRAFT_POS_OFFSET
from gllm.speculative.repetition_penalty import (
    SpeculativeRepetitionPenalty,
    apply_speculative_penalties,
)
from gllm.utils import async_tensor_h2d


@dataclass
class MtpQDist:
    """The MTP draft chain's proposal distribution ``q``, in one of two forms.

    * **dense** -- ``[nd, k, vocab]`` transformed probabilities (needed when a
      request leaves ``top_k`` unrestricted, so the support isn't bounded).
    * **sparse** -- ``vals``/``idx`` ``[nd, k, k_pad]``: q's top-k support and its
      token ids, plus ``drawn`` ``[nd, k]``, the probability of the token each
      step actually sampled. Anything the rejection accept needs is recoverable
      from this (q is exactly 0 outside the support), at 1/500th the bytes.
    """

    dense: Optional[torch.Tensor] = None
    vals: Optional[torch.Tensor] = None
    idx: Optional[torch.Tensor] = None
    drawn: Optional[torch.Tensor] = None


@dataclass
class MtpVerifyResult:
    """Outputs carried from target verification into draft acceptance."""

    logits: torch.Tensor
    hidden: torch.Tensor
    drafts: object
    prefill_tokens: list
    prefill_tokens_gpu: Optional[torch.Tensor] = None
    new_state_seq_ids: tuple = ()
    new_state_context_lens: Optional[torch.Tensor] = None
    new_state_tokens: Optional[torch.Tensor] = None
    new_state_hidden: Optional[torch.Tensor] = None


class MtpMixin:
    """MTP speculative-decoding methods mixed into ``ModelRunner``."""

    # Private test/research hook, configured before runner initialization.
    # A static factory takes this runner and returns its worker-lifetime sink.
    _dspark_confidence_observer_factory = None

    # Optional research configuration, installed before runner initialization.
    # The factory returns DSparkVerifyEagerConfig, never an implicit predictor.
    _dspark_verify_config_factory = None

    # Separate from the Eager policy: startup shapes alone do not select L.
    _dspark_verify_graph_lengths_factory = None

    # Separate opt-in from shape capture; fixed Graph startup stays unchanged.
    _dspark_verify_graph_config_factory = None

    # Distinct costs/control from synchronous Graph; positive L only.
    _dspark_verify_overlap_config_factory = None

    def _dspark_verify_factory(self, name):
        """Resolve worker-local public configuration without changing class hooks."""
        factories = getattr(self, "_dspark_verify_public_factories", None)
        return factories.get(name) if factories is not None else getattr(type(self), name, None)

    def _dspark_verify_execution_signature(self):
        """Bind a profile to loaded checkpoint metadata and the selected device.

        Config/index hashes identify metadata, not every weight byte. The
        experiment must still freeze checkpoint files and source provenance.
        Called only for an explicit profile, after device/model selection.
        """
        import hashlib
        from importlib import metadata
        from pathlib import Path

        def checkpoint(directory):
            path = Path(directory)
            config = hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
            index = path / "model.safetensors.index.json"
            return config, hashlib.sha256(index.read_bytes()).hexdigest() if index.is_file() else "unindexed"

        target, target_index = checkpoint(self.model_path)
        draft, draft_index = checkpoint(self.config.dspark_model_path)
        state = self.memory_manager.ssm_cache_config
        return {
            "target_config_sha256": target, "target_index_sha256": target_index,
            "draft_config_sha256": draft, "draft_index_sha256": draft_index,
            "torch": str(torch.__version__), "cuda": str(torch.version.cuda),
            "flashinfer": metadata.version("flashinfer-python"), "triton": metadata.version("triton"),
            "device": torch.cuda.get_device_name(),
            "compute_capability": ".".join(map(str, torch.cuda.get_device_capability())),
            "activation_dtype": str(self.output_hidden_states.dtype),
            "kv_dtype": str(self.memory_manager.dtype),
            "ssm_state_dtype": str(state.dtype) if state is not None else "none",
            "conv_state_dtype": str(state.conv_state_dtype) if state is not None else "none",
            "attention_backend": self.attention_backend, "page_size": str(self.memory_manager.page_size),
            "max_running_seqs": str(self.max_running_seqs),
            "token_budget": str(self.max_num_batched_tokens),
            "gpu_memory_util": str(self.config.gpu_memory_util),
            "prefix_caching": str(self.config.enable_prefix_caching),
            "gpu_prep": str(bool(getattr(self, "_mtp_gpu_prep_on", False))),
        }

    def _init_dspark_verify_profile(self) -> None:
        """Load once before observation/profile/arena; absent path is inert.

        EngineConfig crosses spawn with only the path. Profile/predictor/costs
        and bound callbacks are constructed here in the selected worker. The
        caller's existing Graph/Overlap flags select one tested startup path.
        """
        if getattr(self, "_dspark_verify_profile_frozen", False):
            raise RuntimeError("public verify profile startup is already frozen")
        self._dspark_verify_profile_frozen = True
        self._dspark_verify_profile = None
        self._dspark_verify_public_factories = None
        path = getattr(self.config, "dspark_verify_policy_path", None)
        if path is None:
            return
        names = ("_dspark_confidence_observer_factory", "_dspark_verify_config_factory",
                 "_dspark_verify_graph_lengths_factory", "_dspark_verify_graph_config_factory",
                 "_dspark_verify_overlap_config_factory")
        if any(getattr(type(self), name, None) is not None for name in names):
            raise ValueError("public verify profile conflicts with private startup hooks")
        if (not getattr(self, "dspark_enabled", False) or not self.mtp_enabled
                or getattr(self, "_dspark_drafter", None) is None
                or self.config.piecewise_cuda_graph is not False
                or any(getattr(self.config, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))
                or (self.config.overlap_scheduling and self.config.disable_cuda_graph)
                or getattr(self.memory_manager, "segment", None) is not None):
            raise ValueError("dynamic verify profile requires fresh single-rank DSpark startup")
        from uuid import uuid4
        from gllm.speculative.dspark_confidence import DSparkConfidenceObserver
        from gllm.speculative.dspark_verify import (
            DSparkVerifyEagerConfig, DSparkVerifyGraphConfig,
            DSparkVerifyOverlapConfig, load_dspark_verify_profile,
        )
        signature = self._dspark_verify_execution_signature()
        logger.info("DSpark dynamic Verify execution signature: %s", signature)
        profile = load_dspark_verify_profile(
            path, speculative_num_draft_tokens=self.speculative_num_draft_tokens,
            expected_signature=signature,
        )
        if self.config.disable_cuda_graph:
            modes = {"eager"}
            config_name = "_dspark_verify_config_factory"
            config = DSparkVerifyEagerConfig(profile.policy, profile.context_class)
        else:
            temperature, top_k, _, _ = profile.sampling_signature
            sampled = temperature != 0 and top_k != 1
            sparse = 0 < top_k <= self._sparse_kpad_capture - self._SPARSE_TIE_MARGIN
            graph_draft = not sampled or sparse
            if self.config.overlap_scheduling:
                modes = ({"overlap_graph_draft_start", "overlap_graph_draft_chain", "overlap_graph_draft_drain"}
                         if graph_draft else {"overlap_graph_start", "overlap_graph_drain"})
                config_name = "_dspark_verify_overlap_config_factory"
                config = DSparkVerifyOverlapConfig(profile.policy, profile.context_class, allow_zero=True)
            else:
                modes = {"graph_draft" if graph_draft else "graph"}
                config_name = "_dspark_verify_graph_config_factory"
                config = DSparkVerifyGraphConfig(profile.policy, profile.context_class, draft_graph=True)
        if not any(key[1] in modes for key, _ in profile.policy.costs):
            raise ValueError("verify profile has no cost for the selected execution mode")
        factories = {
            "_dspark_confidence_observer_factory": lambda runner: DSparkConfidenceObserver(
                "dspark-verify-" + uuid4().hex, capacity=max(1024, 2 * runner.max_running_seqs)),
            config_name: lambda runner: config,
        }
        if not self.config.disable_cuda_graph:
            factories["_dspark_verify_graph_lengths_factory"] = lambda runner: profile.graph_lengths
        self._dspark_verify_profile = profile
        self._dspark_verify_public_factories = factories

    def _init_dspark_verify_graph_lengths(self) -> None:
        """Freeze optional positive Graph widths before profiling and arena.

        No new graph/storage or CUDA queries are made when disabled. Additional
        graph-pool memory is recorded during capture, after the arena exists;
        this is not a pre-arena estimate or a general capacity guarantee.
        """
        if getattr(self, "_dspark_verify_graph_lengths_frozen", False):
            raise RuntimeError("verify graph startup is already frozen")
        self._dspark_verify_graph_lengths_frozen = True
        self._dspark_verify_startup_lengths = None
        factory = self._dspark_verify_factory("_dspark_verify_graph_lengths_factory")
        if factory is None:
            return
        if not callable(factory):
            raise ValueError("verify graph lengths factory must be callable")
        state = getattr(self, "_mtp_async_state", None)
        if (
            not getattr(self, "dspark_enabled", False) or not self.mtp_enabled
            or getattr(self, "_dspark_drafter", None) is None
            or self.config.disable_cuda_graph
            or (self.config.overlap_scheduling and (
                getattr(self, "_dspark_confidence_observer", None) is None
                or not getattr(self, "_dspark_confidence_startup_frozen", False)
                or getattr(self, "_dspark_confidence_startup_observer", None)
                    is not self._dspark_confidence_observer
                or state is None or state._confidence_device is None
                or getattr(self, "_mtp_gpu_prep", None) is None
                or not getattr(self, "_mtp_gpu_prep_on", False)
            ))
            or self.config.piecewise_cuda_graph is not False
            or any(getattr(self.config, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))
            or not self._mtp_verify_graph
            or getattr(self.memory_manager, "segment", None) is not None
            or getattr(self, "_mtp_async_publish", False)
            or (state is not None and (any(state._busy) or state.seq_ids))
            or self._verify_size_to_graph or getattr(self, "_dspark_verify_graphs", None)
        ):
            raise ValueError("verify graph shapes require fresh single-rank prepared DSpark startup")
        lengths = factory(self)
        k = self.speculative_num_draft_tokens
        if (
            not isinstance(lengths, tuple) or not lengths or k not in lengths
            or any(type(length) is not int or length not in {1, min(3, k), k}
                   for length in lengths)
            or len(set(lengths)) != len(lengths)
        ):
            raise ValueError("verify graph startup needs unique supported positive lengths including K")
        self._dspark_verify_startup_lengths = tuple(sorted(lengths))
        self._dspark_verify_capture_memory = []

    def _dspark_verify_graph_memory(self):
        """Return (allocated, reserved, device-free, device-total) bytes.

        Allocator counts are process-local; driver free/total include shared
        device use. These are observations, not a peak or a per-shape bound.
        """
        free, total = torch.cuda.mem_get_info()
        return (
            int(torch.cuda.memory_allocated()), int(torch.cuda.memory_reserved()),
            int(free), int(total),
        )


    def _init_dspark_verify_eager(self) -> None:
        """Freeze the opt-in policy after observation storage, before arena."""
        if getattr(self, "_dspark_verify_startup_frozen", False):
            raise RuntimeError("verify policy startup is already frozen")
        self._dspark_verify_startup_frozen = True
        self._dspark_verify_eager_config = None
        self._dspark_verify_eager_state = None
        self._dspark_verify_last_decision = None
        factory = self._dspark_verify_factory("_dspark_verify_config_factory")
        if factory is None:
            return
        if not callable(factory):
            raise ValueError("verify configuration factory must be callable")
        observer = getattr(self, "_dspark_confidence_observer", None)
        if (
            not getattr(self, "dspark_enabled", False) or not self.mtp_enabled
            or getattr(self, "_dspark_drafter", None) is None
            or self.config.overlap_scheduling or not self.config.disable_cuda_graph
            or self.config.piecewise_cuda_graph is not False
            or any(getattr(self.config, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))
            or getattr(self, "_mtp_async_publish", False)
            or observer is None
            or not getattr(self, "_dspark_confidence_startup_frozen", False)
            or getattr(self, "_dspark_confidence_startup_observer", None) is not observer
            or getattr(self.memory_manager, "segment", None) is not None
            or getattr(self, "_mtp_verify_graph", False)
            or getattr(self, "_piecewise_runner", None) is not None
            or getattr(self, "_dspark_draft_graphs", None)
            or getattr(self, "_dspark_sampled_graphs", None)
        ):
            raise ValueError("dynamic verify requires startup-owned observation and strict Eager")
        from gllm.speculative.dspark_verify import DSparkVerifyEagerConfig

        config = factory(self)
        if not isinstance(config, DSparkVerifyEagerConfig):
            raise ValueError("verify factory must return DSparkVerifyEagerConfig")
        self._dspark_verify_eager_config = config
        self._dspark_verify_startup_config = config
        self._dspark_verify_startup_observer = observer

    def _dspark_verify_eager_configuration(self):
        """Require the exact configuration and observer frozen at startup."""
        config = getattr(self, "_dspark_verify_eager_config", None)
        observer = getattr(self, "_dspark_verify_startup_observer", None)
        if (
            config is None or not getattr(self, "_dspark_verify_startup_frozen", False)
            or getattr(self, "_dspark_verify_startup_config", None) is not config
            or observer is None or getattr(self, "_dspark_confidence_observer", None) is not observer
        ):
            raise RuntimeError("verify policy and observer must be frozen before startup")
        return config

    def _reset_dspark_verify_eager(self) -> None:
        """Drop only the bounded cohort control, never committed history."""
        if getattr(self, "_dspark_verify_eager_config", None) is not None:
            self._dspark_verify_eager_configuration()
        self._dspark_verify_eager_state = None
        self._dspark_verify_last_decision = None

    def _dspark_run_dynamic_eager(self, seqs):
        """Worker entry: select and execute, then remember the executed shape.

        A single weak-owner cohort controls the minimum-hold counter. Reorder,
        admission, epoch/sampling changes or a different cost class start a
        fresh cohort. This is execution bookkeeping, not Confidence publication:
        the existing Worker commit remains the sole history publisher.
        """
        import weakref

        config = self._dspark_verify_eager_configuration()
        seqs = tuple(seqs)
        self._check_dspark_eager_batch(seqs)
        context = config.context_class(seqs)
        if context is not None and (not isinstance(context, str) or not context):
            raise ValueError("context classifier must return a profile class or None")
        key = (config.policy.cost_profile_version, "eager", len(seqs), context, len(seqs))
        signatures = tuple(
            (seq.seq_id, seq._cache_epoch, seq.temperature, seq.top_k,
             seq.top_p, seq.repetition_penalty) for seq in seqs
        )
        # State: (weak owners, row signatures, cost key, executed L, hold count).
        previous = self._dspark_verify_eager_state
        same = (
            previous is not None and previous[1] == signatures and previous[2] == key
            and len(previous[0]) == len(seqs)
            and all(owner() is seq for owner, seq in zip(previous[0], seqs))
        )
        current, held = previous[3:] if same else (self.speculative_num_draft_tokens, 0)
        # Construct weak refs before executing: invalid fixture owners must not
        # cause an exception after a successful model step.
        owners = tuple(weakref.ref(seq) for seq in seqs)
        tokens, decision = self._dspark_step_dynamic_eager(
            seqs, policy=config.policy, cost_key=key,
            current_length=current, held_steps=held,
        )
        length = decision.verify_length
        self._dspark_verify_eager_state = (
            owners, signatures, key, length, held + 1 if same and length == current else 1,
        )
        self._dspark_verify_last_decision = decision
        return tokens

    def _init_dspark_verify_graph_policy(self) -> None:
        """Freeze optional Graph policy after observation/shapes, before arena."""
        if getattr(self, "_dspark_verify_graph_policy_frozen", False):
            raise RuntimeError("Graph verify policy startup is already frozen")
        self._dspark_verify_graph_policy_frozen = True
        self._dspark_verify_graph_config = None
        self._dspark_verify_graph_state = None
        factory = self._dspark_verify_factory("_dspark_verify_graph_config_factory")
        if factory is None:
            return
        if not callable(factory):
            raise ValueError("Graph verify configuration factory must be callable")
        observer = getattr(self, "_dspark_confidence_observer", None)
        state = getattr(self, "_mtp_async_state", None)
        lengths = getattr(self, "_dspark_verify_startup_lengths", None)
        if (
            not getattr(self, "dspark_enabled", False) or not self.mtp_enabled
            or getattr(self, "_dspark_drafter", None) is None
            or self.config.disable_cuda_graph or self.config.overlap_scheduling
            or self.config.piecewise_cuda_graph is not False
            or any(getattr(self.config, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))
            or not getattr(self, "_mtp_verify_graph", False)
            or getattr(self, "_mtp_draft_graph", False)
            or getattr(self, "_piecewise_runner", None) is not None
            or observer is None
            or not getattr(self, "_dspark_confidence_startup_frozen", False)
            or getattr(self, "_dspark_confidence_startup_observer", None) is not observer
            or not getattr(self, "_dspark_verify_graph_lengths_frozen", False)
            or not isinstance(lengths, tuple) or not lengths
            or self.speculative_num_draft_tokens not in lengths
            or any(type(length) is not int or length not in {
                1, min(3, self.speculative_num_draft_tokens), self.speculative_num_draft_tokens,
            } for length in lengths)
            or len(set(lengths)) != len(lengths)
            or getattr(self, "_dspark_verify_eager_config", None) is not None
            or self._mtp_async_publish
            or (state is not None and (any(state._busy) or state.seq_ids))
            or getattr(self, "_dspark_confidence_sync_pending", None) is not None
            or getattr(self.memory_manager, "segment", None) is not None
            or getattr(self, "_verify_size_to_graph", None)
            or getattr(self, "_dspark_verify_graphs", None)
            or getattr(self, "_dspark_draft_graphs", None)
            or getattr(self, "_dspark_sampled_graphs", None)
        ):
            raise ValueError("Graph policy requires frozen single-rank synchronous startup before capture")
        from gllm.speculative.dspark_verify import DSparkVerifyGraphConfig

        config = factory(self)
        if not isinstance(config, DSparkVerifyGraphConfig):
            raise ValueError("Graph verify factory must return DSparkVerifyGraphConfig")
        if config.draft_graph and (
            getattr(self, "_mtp_gpu_prep", None) is None
            or not getattr(self, "_mtp_gpu_prep_on", False)
        ):
            raise ValueError("Draft Graph policy requires startup GPU preparation")
        self._dspark_verify_graph_config = config
        self._dspark_verify_graph_startup_config = config
        self._dspark_verify_graph_startup_observer = observer
        self._dspark_verify_graph_policy_lengths = lengths

    def _dspark_verify_graph_configuration(self):
        """Require the exact policy, sink and length tuple frozen at startup."""
        config = getattr(self, "_dspark_verify_graph_config", None)
        observer = getattr(self, "_dspark_verify_graph_startup_observer", None)
        if (
            config is None or not getattr(self, "_dspark_verify_graph_policy_frozen", False)
            or getattr(self, "_dspark_verify_graph_startup_config", None) is not config
            or observer is None or getattr(self, "_dspark_confidence_observer", None) is not observer
            or getattr(self, "_dspark_verify_startup_lengths", None)
                is not getattr(self, "_dspark_verify_graph_policy_lengths", None)
            or getattr(self, "_dspark_verify_eager_config", None) is not None
        ):
            raise RuntimeError("Graph policy, observer and lengths must remain startup-frozen")
        return config

    def _reset_dspark_verify_graph(self) -> None:
        """Clear only Graph cohort control; committed Confidence is retained."""
        if getattr(self, "_dspark_verify_graph_config", None) is not None:
            self._dspark_verify_graph_configuration()
        self._dspark_verify_graph_state = None
        self._dspark_verify_last_decision = None

    def _dspark_run_dynamic_graph(self, seqs):
        """Worker route with one weak-owner, successfully-executed cohort state."""
        import weakref

        config = self._dspark_verify_graph_configuration()
        seqs = tuple(seqs)
        self._check_dspark_graph_prefix(seqs, self.speculative_num_draft_tokens, observed=True)
        context = config.context_class(seqs)
        if context is not None and (not isinstance(context, str) or not context):
            raise ValueError("context classifier must return a profile class or None")
        bucket = min(b for b in self._verify_graphs_for_length(self.speculative_num_draft_tokens)
                     if b >= len(seqs))
        key = (config.policy.cost_profile_version, self._dspark_verify_graph_mode(seqs),
               bucket, context, len(seqs))
        signatures = tuple(
            (seq.seq_id, seq._cache_epoch, seq.temperature, seq.top_k,
             seq.top_p, seq.repetition_penalty) for seq in seqs
        )
        previous = self._dspark_verify_graph_state
        same = (
            previous is not None and previous[1] == signatures and previous[2] == key
            and len(previous[0]) == len(seqs)
            and all(owner() is seq for owner, seq in zip(previous[0], seqs))
        )
        current, held = previous[3:] if same else (self.speculative_num_draft_tokens, 0)
        owners = tuple(weakref.ref(seq) for seq in seqs)
        tokens, decision = self._dspark_step_dynamic_graph(
            seqs, policy=config.policy, cost_key=key, current_length=current, held_steps=held,
        )
        length = decision.verify_length
        self._dspark_verify_graph_state = (
            owners, signatures, key, length, held + 1 if same and length == current else 1,
        )
        self._dspark_verify_last_decision = decision
        return tokens

    def _init_dspark_verify_overlap_policy(self) -> None:
        """Freeze optional Overlap policy before arena/capture; disabled is inert."""
        if getattr(self, "_dspark_verify_overlap_frozen", False):
            raise RuntimeError("Overlap verify policy startup is already frozen")
        self._dspark_verify_overlap_frozen = True
        self._dspark_verify_overlap_config = None
        self._dspark_verify_overlap_state = None
        self._dspark_verify_overlap_last_decision = None
        factory = self._dspark_verify_factory("_dspark_verify_overlap_config_factory")
        if factory is None:
            return
        if not callable(factory):
            raise ValueError("Overlap verify factory must be callable")
        observer = getattr(self, "_dspark_confidence_observer", None)
        state = getattr(self, "_mtp_async_state", None)
        lengths = getattr(self, "_dspark_verify_startup_lengths", None)
        if (
            not getattr(self, "dspark_enabled", False) or not self.mtp_enabled
            or getattr(self, "_dspark_drafter", None) is None
            or not self.config.overlap_scheduling or self.config.disable_cuda_graph
            or self.config.piecewise_cuda_graph is not False
            or any(getattr(self.config, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))
            or observer is None or not getattr(self, "_dspark_confidence_startup_frozen", False)
            or getattr(self, "_dspark_confidence_startup_observer", None) is not observer
            or state is None or state._confidence_device is None
            or any(state._busy) or state.seq_ids
            or getattr(self, "_mtp_gpu_prep", None) is None or not self._mtp_gpu_prep_on
            or not getattr(self, "_mtp_verify_graph", False)
            or getattr(self, "_piecewise_runner", None) is not None
            or not getattr(self, "_dspark_verify_graph_lengths_frozen", False)
            or not isinstance(lengths, tuple) or not lengths
            or self.speculative_num_draft_tokens not in lengths
            or any(type(length) is not int or length not in {
                1, min(3, self.speculative_num_draft_tokens), self.speculative_num_draft_tokens,
            } for length in lengths) or len(set(lengths)) != len(lengths)
            or getattr(self, "_dspark_verify_eager_config", None) is not None
            or getattr(self, "_dspark_verify_graph_config", None) is not None
            or self._mtp_async_publish
            or getattr(self, "_dspark_confidence_sync_pending", None) is not None
            or getattr(self.memory_manager, "segment", None) is not None
            or getattr(self, "_verify_size_to_graph", None)
            or getattr(self, "_dspark_verify_graphs", None)
            or getattr(self, "_dspark_draft_graphs", None)
            or getattr(self, "_dspark_sampled_graphs", None)
        ):
            raise ValueError("Overlap policy requires prepared single-rank startup before capture")
        from gllm.speculative.dspark_verify import DSparkVerifyOverlapConfig
        config = factory(self)
        if not isinstance(config, DSparkVerifyOverlapConfig):
            raise ValueError("Overlap factory must return DSparkVerifyOverlapConfig")
        self._dspark_verify_overlap_config = config
        self._dspark_verify_overlap_startup_config = config
        self._dspark_verify_overlap_startup_observer = observer
        self._dspark_verify_overlap_lengths = lengths

    def _dspark_verify_overlap_configuration(self):
        """Reject replacement policy, sink or shapes without reading device values."""
        config = getattr(self, "_dspark_verify_overlap_config", None)
        if (
            config is None or not getattr(self, "_dspark_verify_overlap_frozen", False)
            or getattr(self, "_dspark_verify_overlap_startup_config", None) is not config
            or getattr(self, "_dspark_confidence_observer", None) is None
            or getattr(self, "_dspark_confidence_observer", None)
                is not getattr(self, "_dspark_verify_overlap_startup_observer", None)
            or any(getattr(self.config, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))
            or getattr(self, "_dspark_verify_startup_lengths", None)
                is not getattr(self, "_dspark_verify_overlap_lengths", None)
            or not self.config.overlap_scheduling or self.config.disable_cuda_graph
            or self.config.piecewise_cuda_graph is not False
            or getattr(self, "_dspark_verify_eager_config", None) is not None
            or getattr(self, "_dspark_verify_graph_config", None) is not None
        ):
            raise RuntimeError("Overlap policy, observer and shapes must remain startup-frozen")
        return config

    @staticmethod
    def _dspark_verify_overlap_signatures(seqs):
        return tuple((seq.seq_id, seq._cache_epoch, seq.temperature, seq.top_k,
                      seq.top_p, seq.repetition_penalty) for seq in seqs)

    def _select_dspark_verify_overlap(self, seqs, *, pending):
        """Read committed history before launching or collecting the predecessor.

        Returns a decision plus one weak-owner control snapshot. The Worker
        installs that control only after normal launch/collect/reservation.
        No pending Confidence is read, no acceptance copied, no drain added.
        Full-K Draft remains unchanged for positive L. Optional L=0 must
        have the same existing ordinary Graph bucket; it never drafts or
        refreshes Confidence. Costs distinguish start/chain/drain and actual
        eager/captured Draft. Missing evidence fails closed to fixed K.
        """
        import weakref
        from time import perf_counter_ns
        from gllm.speculative.dspark_verify import choose_dspark_verify_from_history
        config = self._dspark_verify_overlap_configuration()
        seqs = tuple(seqs)
        if (
            not seqs or len({id(seq) for seq in seqs}) != len(seqs)
            or len({seq.seq_id for seq in seqs}) != len(seqs)
            or any(not seq.computed_prompt or getattr(seq, "_overlap_freed", False)
                   or getattr(seq, "structured_output", None) is not None for seq in seqs)
            or not self.mtp_prep_eligible(seqs)
        ):
            raise ValueError("Overlap selection requires eligible live pure Decode rows")
        k, n = self.speculative_num_draft_tokens, len(seqs)
        bucket = min((b for b in self._verify_graphs_for_length(k) if b >= n), default=None)
        if bucket is None:
            raise ValueError("Overlap selection requires a fixed-K Target graph")
        draft = self._dspark_check_draft_graph_buffers(seqs)
        cadence = ("chain" if self._dspark_async_prefix_can_chain(seqs, verify_length=k)
                   else "drain") if pending else "start"
        mode = "overlap_" + draft + "_" + cadence
        context = config.context_class(seqs)
        if context is not None and (not isinstance(context, str) or not context):
            raise ValueError("context classifier must return a profile class or None")
        key = (config.policy.cost_profile_version, mode, bucket, context, n)
        signatures = self._dspark_verify_overlap_signatures(seqs)
        previous = self._dspark_verify_overlap_state
        same = (
            previous is not None and previous[1] == signatures and previous[2] == key
            and len(previous[0]) == n
            and all(owner() is seq for owner, seq in zip(previous[0], seqs))
        )
        current, held = previous[3:] if same else (k, 0)
        owners = tuple(weakref.ref(seq) for seq in seqs)
        allowed = tuple(length for length in sorted({1, min(3, k), k})
            if length in self._dspark_verify_startup_lengths
            and min((b for b in self._verify_graphs_for_length(length) if b >= n),
                    default=None) == bucket)
        if config.allow_zero and self._dspark_plain_graph_bucket(n) == bucket:
            allowed = (0,) + allowed
        sampled = self._mtp_can_sample and any(
            seq.temperature != 0 and seq.top_k != 1 for seq in seqs)
        decision = choose_dspark_verify_from_history(
            self._dspark_confidence_observer, seqs, policy=config.policy,
            k=k, sampled=sampled, sparse=sampled and self._mtp_sparse_eligible(seqs),
            cost_key=key, current_length=current, held_steps=held,
            launch_ns=perf_counter_ns(), execution_mode=mode, allowed_lengths=allowed)
        selection = (owners, signatures, key, decision.verify_length,
                     held + 1 if same and decision.verify_length == current else 1)
        return decision, selection

    def _dspark_verify_overlap_selection_matches(self, selection, seqs):
        """A drain may retire/replace rows after selection but before launch."""
        seqs = tuple(seqs)
        owners, signatures = selection[:2]
        return (
            len(owners) == len(seqs)
            and all(owner() is seq for owner, seq in zip(owners, seqs))
            and signatures == self._dspark_verify_overlap_signatures(seqs)
            and not any(getattr(seq, "_overlap_freed", False) for seq in seqs)
        )

    def _commit_dspark_verify_overlap(self, decision, selection, seqs):
        """Advance only normally executed cohort control, never Confidence history."""
        self._dspark_verify_overlap_configuration()
        if not self._dspark_verify_overlap_selection_matches(selection, seqs):
            self._dspark_verify_overlap_state = None
            self._dspark_verify_overlap_last_decision = None
            return
        self._dspark_verify_overlap_state = selection
        self._dspark_verify_overlap_last_decision = decision

    def _init_dspark_confidence_observation(self) -> None:
        """Freeze optional storage before profile/arena/Graph initialization.

        The same existing two-slot completion state will transport observations.
        No score buffer, copy stream, or observer is created when the hook is
        unset. Changing the factory later cannot retrofit captured graphs.
        Runtime producer and Worker support are separate from this preparation.
        """
        if getattr(self, "_dspark_confidence_startup_frozen", False):
            raise RuntimeError("confidence startup is already frozen")
        self._dspark_confidence_startup_frozen = True
        factory = self._dspark_verify_factory("_dspark_confidence_observer_factory")
        if factory is None:
            return
        if not callable(factory):
            raise ValueError("confidence factory must be callable")
        drafter = getattr(self, "_dspark_drafter", None)
        if (
            not getattr(self, "dspark_enabled", False)
            or not self.mtp_enabled or drafter is None
            or self.speculative_num_draft_tokens != drafter.num_draft_tokens
            or self.speculative_num_draft_tokens < 1
            or getattr(self.memory_manager, "segment", None) is not None
            or self._mtp_async_state is not None
            or getattr(self, "_verify_size_to_graph", None)
            or getattr(self, "_dspark_draft_graphs", None)
            or getattr(self, "_dspark_sampled_graphs", None)
            or getattr(self, "_dspark_confidence_observer", None) is not None
        ):
            raise ValueError("confidence observation must be prepared before arena and capture")
        from gllm.speculative.dspark_confidence import DSparkConfidenceObserver

        observer = factory(self)
        if not isinstance(observer, DSparkConfidenceObserver):
            raise ValueError("confidence factory must return a DSparkConfidenceObserver")
        capacity = max(self.max_running_seqs, 1)
        k = self.speculative_num_draft_tokens
        weight = drafter.draft.confidence_head.proj.weight
        # One scratch output is shared by greedy and sparse graphs on the
        # producer stream. Per-completion snapshots live in the original ring.
        scores = torch.empty((capacity, k), dtype=weight.dtype, device=weight.device)
        positions = torch.empty(capacity, dtype=torch.int64, device=weight.device)
        state = MtpAsyncBatchState(
            max_batch_size=capacity, k=k,
            hidden_size=self.output_hidden_states.shape[-1],
            hidden_dtype=self.output_hidden_states.dtype, device=weight.device,
            confidence_dtype=weight.dtype,
        )
        self._dspark_confidence_scratch = scores
        self._dspark_confidence_positions = positions
        self._mtp_async_state = state
        self._dspark_confidence_observer = observer
        self._dspark_confidence_startup_observer = observer

    @torch.inference_mode()
    def _profile_dspark_confidence(self) -> None:
        """Exercise the extra score head before arena sizing, without a draw.

        Synthetic normed hidden covers the entire storage capacity, including
        padded capture rows. This measures additional head allocations, not a
        full drafter forward or a general arena-capacity guarantee. The existing
        startup profile retains its dense q/target allocation lifetimes.
        """
        scores = getattr(self, "_dspark_confidence_scratch", None)
        if scores is None:
            return
        draft = self._dspark_drafter.draft
        n, k = scores.shape
        hidden = scores.new_zeros((n, k, draft.hidden_size))
        anchors = torch.zeros(n, dtype=torch.int64, device=scores.device)
        proposals = torch.zeros((n, k), dtype=torch.int64, device=scores.device)
        scores.copy_(draft._confidence_from_proposals(hidden, anchors, proposals))

    def mtp_speculate_batch(self, num_decodes: int) -> bool:
        """Should this step speculate, given the decode batch size?

        A pure function of ``num_decodes``, which every rank sees identically, so
        TP/PP ranks always agree without a collective (MTP's sync design requires
        TP-identical tokens). Declining is always safe: the uncached token stays
        in ``token_ids`` and the plain step records a fresh relay.
        """
        if not self.mtp_enabled:
            return False
        # The decision is taken ONCE per iteration (``mtp_begin_iter``) and
        # cached: the four gate sites must agree within a step. If they could
        # disagree, a step whose prep was skipped as "fused MTP" could then take
        # the plain path -- running the plain forward on minimal input prep.
        cached = self._mtp_spec_decision
        if cached is not None and cached[0] == num_decodes:
            return cached[1]
        return self._mtp_decide(num_decodes)

    def _mtp_decide(self, num_decodes: int) -> bool:
        qlen = 1 + self.speculative_num_draft_tokens
        fits_token_budget = (
            qlen > 1 and num_decodes * qlen <= self.max_num_batched_tokens
        )
        fits_perf_gate = self._mtp_max_batch <= 0 or num_decodes <= self._mtp_max_batch
        # DP-attention replicas must agree on the whole multi-forward MTP
        # cadence and publish different row counts for each draft step and
        # verify. That protocol is not wired yet; entering MTP with
        # the ordinary decode counts can mismatch MoE collectives and deadlock.
        dec = not is_dp_attn() and fits_token_budget and fits_perf_gate
        self._mtp_spec_decision = (num_decodes, dec)
        return dec

    def mtp_context_compatible(self, seqs) -> bool:
        """Fit the whole verify window, including optimistic overlap tokens.

        Only the context limit bounds the window: page tables and GPU metadata
        are sized for ``model_max_length``. A row near its output budget still
        verifies; commit keeps only the tokens the budget allows and retires
        it, so one short row does not push the whole cohort to plain decode.
        CPU placeholders bound the in-flight accepted length from above, so
        this check needs no device read. Declining speculation lets the worker
        drain that completion before preparing ordinary one-token decode.
        """
        width = 1 + self.speculative_num_draft_tokens
        return all(len(seq) + width <= self.model_max_length for seq in seqs)

    def mtp_begin_iter(self, num_decodes: Optional[int], *, seqs=None) -> bool:
        """Open an iteration: decide once whether it speculates, and cache it.

        ``num_decodes=None`` marks an iteration without an eligible decode
        partition. When supplied, ``seqs`` also bounds the fixed verify window
        by context and output limits. Both worker loops call this before prep,
        so every later gate site reads the same decision.
        """
        if not num_decodes or not self.mtp_enabled:
            self._mtp_spec_decision = None
            return False
        if seqs is not None and not (
            self.mtp_context_compatible(seqs) and self.mtp_relay_ready(seqs)
        ):
            self._mtp_spec_decision = (num_decodes, False)
            return False
        return self._mtp_decide(num_decodes)

    def mtp_relay_ready(self, seqs) -> bool:
        """Whether every seq has a draft seed for its uncached last token.

        A relay entry ``(ctx, hidden)`` holds the target hidden state that
        predicted the token at position ``ctx``. It seeds the draft for that
        token only while it is still the seq's single uncached input. Rows of
        the live overlap cohort keep the same seed on the device.
        """
        state = self._mtp_async_state
        live = set(state.seq_ids) if state is not None else ()
        return all(
            seq.seq_id in live or self._mtp_host_relay_ready(seq) for seq in seqs
        )

    def _mtp_host_relay_ready(self, seq) -> bool:
        entry = self._mtp_relay.get(seq.seq_id)
        return entry is not None and entry[0] == len(seq.token_ids) - 1

    def _mtp_relay_inputs(self, seqs):
        """Host x1 tokens and stacked draft seeds for a relay-ready batch."""
        missing = [s.seq_id for s in seqs if not self._mtp_host_relay_ready(s)]
        if missing:
            raise RuntimeError(f"MTP step scheduled without draft seeds for {missing}")
        x1 = [seq.token_ids[-1] for seq in seqs]
        hidden = torch.stack([self._mtp_relay[seq.seq_id][1] for seq in seqs], dim=0)
        return x1, hidden

    def _mtp_record_relay(self, input_data, hidden) -> None:
        """Remember each sampled row's final hidden state as its draft seed.

        Every target forward that samples a token for a seq (prefill completion,
        plain decode, a mixed batch) leaves that token uncached at position
        ``computed + to_compute``. The hidden state of the row that sampled it
        is exactly the seed the next MTP step needs, so speculation can resume
        without another target forward.
        """
        if not self.mtp_enabled or not is_last_pp_rank():
            return
        qsl = input_data.query_start_loc_cpu
        seqs = input_data.seqs
        if qsl is None or qsl.shape[0] < len(seqs) + 1:
            return
        rows, ids, ctxs = [], [], []
        for i, seq in enumerate(seqs):
            end = seq.computed_token_num + seq.to_compute_token_num
            if end < seq.prompt_len:
                continue  # an intermediate prompt chunk samples nothing
            rows.append(int(qsl[i + 1]) - 1)
            ids.append(seq.seq_id)
            ctxs.append(end)
        if not rows:
            return
        index = async_tensor_h2d(rows, torch.int64, hidden.device, True)
        seeds = hidden.index_select(0, index)
        for j, seq_id in enumerate(ids):
            self._mtp_relay[seq_id] = (ctxs[j], seeds[j])

    @staticmethod
    def mtp_sampling_compatible(seqs) -> bool:
        # Verify still does not collect generation logprobs. Repetition
        # penalties are applied causally in both draft and target sampling.
        return not any(
            getattr(s, "logprobs_enabled", False)
            for s in seqs
        )

    def mtp_prep_eligible(self, seqs: List[GenerationSequence]) -> bool:
        """True when :meth:`step_once` owns all input prep for an MTP step.

        A speculative step builds its own draft/verify inputs on the GPU, so
        the ordinary scheduler-side one-token decode prep would be thrown away
        and callers can install only the batch bookkeeping via
        :meth:`prepare_input_mtp`. A batch with any seq lacking a draft seed
        runs as plain decode instead, which records the seed.
        """
        if not self.mtp_sampling_compatible(seqs):
            return False
        if not (self.mtp_enabled and not is_dp_attn() and is_last_pp_rank()):
            return False
        if not seqs or not seqs[-1].computed_prompt:
            return False  # prefill / mixed batch
        if not self.mtp_speculate_batch(len(seqs)):
            return False  # batch too large to profit from speculation
        if not self.mtp_context_compatible(seqs):
            return False  # fixed-width verify would overrun a request limit
        if not self.mtp_relay_ready(seqs):
            return False  # plain decode first records the missing draft seed
        return True

    def prepare_input_mtp(self, seqs: List[GenerationSequence]) -> None:
        """Minimal prep for a fused MTP step: batch bookkeeping only.

        Sets just what ``step_once``'s fused gate and ``_mtp_decode`` read
        (``seqs`` + the decode/prefill split). No per-token arrays, no H2D, no
        multimodal pass -- ``_mtp_decode``'s GPU-native prep fills the device
        buffers for the draft and verify forwards from scratch.
        """
        idata = self.input_data
        idata.seqs = seqs
        idata.embedding_size = 0
        idata.is_mtp_verify = False
        idata.num_mtp_verify_rows = 0
        idata.num_decodes = len(seqs)
        idata.num_decode_tokens = len(seqs)
        idata.num_prefills = 0
        idata.max_query_len = 1
        idata.install_forward_metadata_plan(ForwardMetadataPlan.deferred_mtp(len(seqs)))

    def mtp_async_can_chain(self, seqs: List[GenerationSequence]) -> bool:
        """Whether ``seqs`` can consume the predecessor wholly on the GPU.

        Chaining is a graph/GPU-prep optimization, never a correctness
        requirement.  A bucket miss drains and resumes from the host relay so
        eager fallbacks never see placeholder x1 token ids.
        """
        state = self._mtp_async_state
        n = len(seqs)
        sampled = self._mtp_can_sample and any(
            s.temperature != 0 and s.top_k != 1 for s in seqs
        )
        if getattr(self, "_dspark_drafter", None) is not None:
            if not sampled:
                graphs = getattr(self, "_dspark_draft_graphs", None) or {}
            elif self._mtp_sparse_eligible(seqs):
                graphs = getattr(self, "_dspark_sampled_graphs", None) or {}
            else:
                graphs = {}  # dense q drafts eagerly
            draft_graphs = bool(graphs)
        elif sampled:
            graphs = (self._draft_size_to_graph_sampled_sparse
                      if self._mtp_sparse_eligible(seqs)
                      else self._draft_size_to_graph_sampled)
            draft_graphs = self._mtp_draft_graph
        else:
            graphs = self._draft_size_to_graph
            draft_graphs = self._mtp_draft_graph
        return bool(
            n
            and state is not None
            and state.can_remap([s.seq_id for s in seqs])
            and self._mtp_gpu_prep_on
            and draft_graphs
            and self._mtp_verify_graph
            and any(b >= n for b in graphs)
            and any(b >= n for b in self._verify_size_to_graph)
        )

    def mtp_async_remap(self, seqs: List[GenerationSequence]) -> bool:
        """Align persistent MTP state with the successor's scheduler rows."""
        state = self._mtp_async_state
        if state is None:
            raise RuntimeError("MTP async state is not installed")
        return state.remap([s.seq_id for s in seqs])

    def _record_mtp_metrics(self, nd: int, k: int, n_accepted: list) -> None:
        """Accumulate MTP acceptance stats and periodically log them (TP0 only).

        Metric definitions (so the numbers are comparable to common
        spec-decode reporting):

        * **draft acceptance rate** = accepted_draft_tokens / drafted_tokens.
          The denominator sums ``nd * k`` across calls. Here ``k`` is
          the verified prefix length, which can vary between calls; proposals
          generated beyond that prefix are not measured by this statistic.
        * **mean acceptance length** = 1 + accepted/num_drafts (the ``1`` is the
          target's bonus token, always emitted; so a value of
          ``k+1`` means every draft accepted).
        * **per-position acceptance rate**[i] = fraction of drafts whose accepted
          length reached position ``i`` (i in ``0..k-1``), i.e.
          accepted counts divided by the number of requests that verified
          position ``i``. Shorter prefixes do not count as rejections.

        ``num_drafts`` counts one draft *per sequence per step* (nd per call).
        Logging is time-based on a 1s window to match gLLM's scheduler status
        log period (``scheduler.py`` ``time.time() - log_time > 1``), and only on
        TP rank 0 to avoid N duplicate lines. Reset the window after each log.
        """
        import time as _time

        if not hasattr(self, "_mtp_m_drafts"):
            self._mtp_m_drafts = 0  # number of (seq,step) drafts
            self._mtp_m_accepted = 0  # total accepted draft tokens
            self._mtp_m_verified = 0
            self._mtp_m_pos = []  # per-position accept counts
            self._mtp_m_exposure = []  # requests that verified each position
            self._mtp_m_t0 = _time.time()
        # Keep capacity across length switches and log-window resets.
        if k > len(self._mtp_m_pos):
            extra = k - len(self._mtp_m_pos)
            self._mtp_m_pos.extend([0] * extra)
            self._mtp_m_exposure.extend([0] * extra)
        self._mtp_m_drafts += nd
        self._mtp_m_verified += nd * k
        for i in range(k):
            self._mtp_m_exposure[i] += nd
        for na in n_accepted:
            self._mtp_m_accepted += na
            for i in range(na):
                self._mtp_m_pos[i] += 1

        if get_tp_rank() != 0:
            return
        now = _time.time()
        if now - self._mtp_m_t0 < 1.0:
            return
        drafts = self._mtp_m_drafts
        acc = self._mtp_m_accepted
        drafted_tokens = self._mtp_m_verified
        rate = 100.0 * acc / drafted_tokens if drafted_tokens else 0.0
        mean_len = 1.0 + acc / drafts if drafts else 1.0
        per_pos = ", ".join(
            f"{(count / exposure if exposure else 0.0):.3f}"
            for count, exposure in zip(self._mtp_m_pos, self._mtp_m_exposure)
        )
        logger.info(
            "MTP metrics: Mean acceptance length: %.2f, Accepted: %d tokens, "
            "Drafted: %d tokens, Per-position acceptance rate: %s, "
            "Draft acceptance rate: %.1f%%",
            mean_len,
            acc,
            drafted_tokens,
            per_pos,
            rate,
        )
        # A proposal window-edge count is conservative: it can fire even
        # when the whole vocabulary fits. q records the distribution actually
        # sampled; target p is computed independently over the full vocabulary.
        if self._mtp_sampling_seen:
            n_of = int(self._mtp_tie_overflow)
            if n_of:
                logger.warning(
                    "MTP sparse top-k tie overflow on %d rows (margin=%d); "
                    "consider raising ModelRunner._SPARSE_TIE_MARGIN",
                    n_of,
                    self._SPARSE_TIE_MARGIN,
                )
                self._mtp_tie_overflow.zero_()
        self._mtp_sampling_seen = False
        self._mtp_m_drafts = 0
        self._mtp_m_accepted = 0
        self._mtp_m_verified = 0
        self._mtp_m_pos = [0] * len(self._mtp_m_pos)
        self._mtp_m_exposure = [0] * len(self._mtp_m_exposure)
        self._mtp_m_t0 = now

    # MTP rejection sampling (lossless speculative decoding under sampling)
    def _mtp_rng_step(self, device):
        """Return a TP-synchronized ``torch.Generator`` seeded for this step.

        Every column driver runs the same deterministic schedule, so seeding
        from a per-runner step counter makes the seed identical on every TP
        rank -> identical draws -> TP-consistent committed tokens (the sampling
        analog of the greedy-argmax determinism the MTP sync path relies on).
        """
        if self._mtp_rng is None:
            self._mtp_rng = torch.Generator(device=device)
        # A fixed base keeps runs reproducible; the counter advances in lockstep
        # across ranks. 0x9E3779B9 (golden-ratio) spreads consecutive seeds.
        self._mtp_rng.manual_seed(
            0x9E3779B9 * (self._mtp_step + 1) & 0x7FFFFFFFFFFFFFFF
        )
        self._mtp_step += 1
        return self._mtp_rng

    def _mtp_bcast_tp(self, tok: torch.Tensor) -> torch.Tensor:
        """Broadcast an int64 token tensor from TP-rank-0 across the TP group.

        Rejection sampling draws random tokens, so unlike greedy argmax it is NOT
        deterministic across TP ranks (per-rank logits differ by fp all-reduce
        epsilon, and multinomial amplifies that into different token picks). To
        keep every column driver's committed tokens + draft-forward inputs
        identical (the invariant the MTP sync path relies on), TP-rank-0's draws
        win: sample only there, broadcast to peers. No-op for tp_size==1.

        Uses the SAME TP communicator (``get_tp_group``) as the model's
        all-reduces and ``run_batch_async``'s token broadcast, NOT the IPC group:
        NCCL's per-communicator FIFO ordering then implicitly serializes this
        broadcast against the surrounding forward all-reduces on every rank,
        which is exactly what prevents the cross-communicator ordering hazard
        that otherwise deadlocks (broadcast on one communicator racing the
        forward all-reduce on another when ranks reach them in different orders).
        """
        if get_tp_size() <= 1:
            return tok
        dist.broadcast(tok, src=get_rank() - get_tp_rank(), group=get_tp_group())
        return tok

    def _mtp_probs_from_logits(self, logits, seqs):
        """Apply the per-seq sampling transform (temp -> softmax -> top-k/top-p
        renorm) to ``logits`` [n, vocab], returning proposal probabilities q.
        Target p follows the ordinary joint contract independently; q need only
        describe the actual draft draws. ``seqs`` aligns row-for-row with logits.
        """
        from flashinfer.sampling import top_k_renorm_prob, top_p_renorm_prob

        dev = logits.device
        temps = torch.tensor(
            [s.temperature if s.temperature > 1e-5 else 1.0 for s in seqs],
            device=dev,
            dtype=torch.float32,
        ).unsqueeze(1)
        probs = torch.softmax(logits.float() / temps, dim=-1)
        top_ks = torch.tensor(
            [
                s.top_k if s.top_k != -1 else self.memory_manager.vocab_size
                for s in seqs
            ],
            device=dev,
            dtype=torch.int32,
        )
        top_ps = torch.tensor([s.top_p for s in seqs], device=dev, dtype=torch.float32)
        # Only renorm when some seq actually restricts (cheap guard).
        if int(top_ks.min().item()) < self.memory_manager.vocab_size:
            probs = top_k_renorm_prob(probs, top_ks)
        if float(top_ps.min().item()) < 1.0:
            probs = top_p_renorm_prob(probs, top_ps)
        return probs

    def _mtp_sample_params(self, seqs, dev, *, target=False):
        """Per-seq ``(temps[n,1], top_ks[n], top_ps[n])`` on the device.

        Staged through **persistent pinned** buffers with ``non_blocking`` copies.
        The obvious ``torch.tensor(list, device="cuda")`` form copies from
        *pageable* memory, which torch has to serialize with a
        ``cudaStreamSynchronize`` -- and since this runs right after the verify
        graph was enqueued, that sync blocks the host on the whole outstanding
        GPU queue. The torch profiler put 558 ms of a 2 s sampling window in
        exactly these three lines (3 syncs per MTP step, ~28% of the window),
        purely as a serialization bubble in the middle of the step.
        """
        V = self.memory_manager.vocab_size
        n = len(seqs)
        if self._sp_host_f is None:
            b = max(self.max_running_seqs, 1)
            self._sp_host_f = torch.empty(
                (2, 2, b), dtype=torch.float32, device="cpu", pin_memory=True
            )
            self._sp_host_k = torch.empty(
                (2, b), dtype=torch.int32, device="cpu", pin_memory=True
            )
            self._sp_dev_f = torch.empty((2, b), dtype=torch.float32, device=dev)
            self._sp_dev_k = torch.empty(b, dtype=torch.int32, device=dev)
        # At most two MTP steps are in flight. The worker collects N before
        # launching N+2, so alternating host slots cannot overwrite an H2D
        # still consumed by N. Device destinations are reused in stream order.
        slot = self._mtp_prep_epoch % 2
        host_f, host_k = self._sp_host_f[slot], self._sp_host_k[slot]
        hf, hk = host_f.numpy(), host_k.numpy()
        hf[0, :n] = [s.temperature if s.temperature > 1e-5 else 1.0 for s in seqs]
        hf[1, :n] = [s.top_p for s in seqs]
        # Ordinary decoding normalizes temperature=0 to greedy top-k=1.
        # Draft retains its original proposal parameters and recorded q.
        hk[:n] = [
            1 if target and s.temperature == 0 else (s.top_k if s.top_k != -1 else V)
            for s in seqs
        ]
        self._sp_dev_f[:, :n].copy_(host_f[:, :n], non_blocking=True)
        self._sp_dev_k[:n].copy_(host_k[:n], non_blocking=True)
        temps, top_ks, top_ps = (
            self._sp_dev_f[0, :n].unsqueeze(1),
            self._sp_dev_k[:n],
            self._sp_dev_f[1, :n],
        )
        if target:
            # Match InputData.prepare_sample without changing Draft's FP32 q.
            return (temps.to(dtype=self.memory_manager.dtype), top_ks,
                    top_ps.to(dtype=self.memory_manager.dtype))
        return temps, top_ks, top_ps

    def _mtp_probs_static(self, logits, temps, top_ks, top_ps):
        """Graph-safe variant of ``_mtp_probs_from_logits``: all inputs are
        static GPU tensors (no python seq list, no ``.item()`` guards) so the
        whole thing is CUDA-graph capturable. Always applies top-k/top-p renorm
        kernels unconditionally (a seq that doesn't restrict passes top_k=vocab /
        top_p=1, which the kernels treat as no-ops). ``temps`` [n,1], ``top_ks``
        [n] int32, ``top_ps`` [n] float32.
        """
        from flashinfer.sampling import top_k_renorm_prob, top_p_renorm_prob

        probs = torch.softmax(logits.float() / temps, dim=-1)
        probs = top_k_renorm_prob(probs, top_ks)
        probs = top_p_renorm_prob(probs, top_ps)
        return probs

    @contextlib.contextmanager
    def mtp_profile_step(self):
        """Hold a speculative step's largest tensors around the profiled forward.

        The cache arena is sized from what the profiled target forward leaves
        free, but at the largest MTP batch a step also needs the verify logits
        over ``nd * (1 + k)`` rows and, when sampling without a top-k limit,
        the dense draft distributions ``q`` ``[nd, k, vocab]``, which stay
        alive through the verify forward and the accept. Running the same ops
        at that shape keeps their blocks in the caching allocator, so the
        arena is sized from what remains.
        """
        if not (self.mtp_enabled and is_last_pp_rank()):
            yield
            return
        k = self.speculative_num_draft_tokens
        nd = min(self.max_running_seqs, self.max_num_batched_tokens // (1 + k))
        if self._mtp_max_batch > 0:
            nd = min(nd, self._mtp_max_batch)
        # Hybrid models run out of recurrent state slots long before the token
        # budget; the arena will be at most this large.
        utilization = self.memory_manager.gpu_memory_util
        budget = int(torch.cuda.mem_get_info()[0] * (1.0 if utilization is None else utilization))
        by_state = self.memory_manager.max_recurrent_requests(budget)
        if by_state is not None:
            nd = min(nd, by_state)
        if k < 1 or nd < 1:
            yield
            return
        vocab = self.memory_manager.vocab_size
        dev = torch.device("cuda", torch.cuda.current_device())
        dtype = self.model_loader.dtype
        rows = nd * (1 + k)

        def params(n, *, param_dtype=torch.float32):
            # Unrestricted top-k with a top-p cut: the dense path, both renorms.
            return (
                torch.ones((n, 1), dtype=param_dtype, device=dev),
                torch.full((n,), vocab, dtype=torch.int32, device=dev),
                torch.full((n,), 0.95, dtype=param_dtype, device=dev),
            )

        q = None
        if self._mtp_can_sample:
            # Draft: the logits it samples from (DSpark's block forward yields
            # all k positions at once) and one position's transform into q.
            width = k if getattr(self, "dspark_enabled", False) else 1
            q = torch.full((nd, k, vocab), 1.0 / vocab, dtype=torch.float32, device=dev)
            logits = torch.zeros((nd, width, vocab), dtype=dtype, device=dev)
            q[:, 0].copy_(self._mtp_probs_static(logits[:, 0], *params(nd)))
            del logits
        self._profile_dspark_confidence()
        yield
        v_logits = torch.zeros((rows, vocab), dtype=dtype, device=dev)
        if q is not None:
            # Verify accept, then the residual against q.
            drafts = torch.zeros((nd, k), dtype=torch.int64, device=dev)
            u = torch.zeros((nd, k), device=dev)
            q_drawn = q.gather(2, drafts.unsqueeze(-1)).squeeze(-1)
            q_dist = MtpQDist(dense=q)
            # Warm both target transforms and the selected residual before
            # allocating the cache arena.
            capacity = min(self._TARGET_TOP_K_LIMIT + self._SPARSE_TIE_MARGIN, vocab)
            for cap in (None, capacity):
                target_params = params(rows, param_dtype=self.memory_manager.dtype)
                if cap is not None:
                    target_params[1].fill_(min(self._TARGET_TOP_K_LIMIT, vocab))
                na, p_row = self._mtp_target_accept(
                    v_logits, *target_params, drafts, q_drawn, u, capacity=cap,
                    has_greedy=False,
                )
                q_row = self._mtp_q_row(q_dist, na.clamp(max=k-1), vocab)
                resid = self._mtp_target_residual(p_row, q_row, na == k)
                sampled = torch.multinomial(resid, 1)
                del na, p_row, q_row, resid, sampled, target_params
            del q_dist, q_drawn, drafts, u
        torch.cuda.synchronize()
        del q, v_logits

    # Planning allowance for the full-sort target transform, including float
    # buffers and int64 indices. This is not a measured CUDA allocator bound:
    # arena profiling must exercise the same transform and residual lifetimes.
    # One complete request is the minimum block even if it exceeds this budget.
    _DENSE_P_CHUNK_BYTES = 512 << 20
    _TARGET_P_WORK_BYTES_PER_ELEMENT = 128
    _COMPACT_P_WORK_BYTES_PER_ELEMENT = 64

    @staticmethod
    def _mtp_accepted_prefix(p_d, q_d, u):
        """Accepted draft count per row: accept ``d_p`` with prob ``min(1, p/q)``.

        ``q <= 0`` can only happen for a token q never proposes, so it counts
        as certain acceptance (matches the old scalar branch).
        """
        ratio = torch.where(
            q_d > 0,
            (p_d / q_d.clamp_min(1e-30)).clamp_max(1.0),
            torch.ones_like(p_d),
        )
        accept = u < ratio  # [nd,kk] bool
        # Leading all-accept prefix length (same cumprod trick as greedy).
        return torch.cumprod(accept.to(torch.int32), dim=1).sum(dim=1)


    @staticmethod
    def _mtp_q_drawn(q_dist, drafts):
        """Return actual proposal probabilities in candidate order [R, K]."""
        if q_dist.dense is not None:
            return q_dist.dense.gather(2, drafts.unsqueeze(-1)).squeeze(-1)
        return q_dist.drawn

    @staticmethod
    def _mtp_q_row(q_dist, positions, vocab):
        """Materialize only the selected q row [R, V] for a dense residual.

        Sparse columns contain vocabulary IDs, not dense row offsets.
        Entries outside that recorded support are exactly zero. The caller
        selects a draft position only when K > 0; an all-accepted row uses
        target p as its bonus distribution instead of a residual.
        """
        rows = torch.arange(positions.shape[0], device=positions.device)
        if q_dist.dense is not None:
            return q_dist.dense[rows, positions]
        vals = q_dist.vals[rows, positions]
        indices = q_dist.idx[rows, positions]
        result = vals.new_zeros((positions.shape[0], vocab))
        return result.scatter_(1, indices, vals)


    @staticmethod
    def _mtp_target_probs_static(
        logits, temps, top_ks, top_ps, *, need_temperature=True,
    ):
        """Target p uses the ordinary joint contract, including greedy rows.

        Inputs are post-penalty/mask logits and normalized positive temperatures.
        The shared helper retains full probability groups. q remains the
        independently recorded proposal distribution. need_temperature is
        determined once for the logical verify batch, before probability
        chunking; each chunk must retain that same ordinary-sampler gate.
        """
        # Match ordinary sampling's in-place temperature rounding and softmax
        # dtype without modifying verify logits shared by later consumers.
        scaled = logits.clone()
        if need_temperature:
            scaled.div_(temps)
        probs = torch.softmax(scaled, dim=-1).float()
        result = _joint_top_k_top_p_probs(probs, top_ks, top_ps)
        # Ordinary mixed batches take argmax after in-place temperature
        # rounding. A BF16 scaling tie can change the lowest winning token ID.
        greedy = torch.zeros_like(probs).scatter_(1, scaled.argmax(dim=1, keepdim=True), 1.)
        return torch.where((top_ks == 1).unsqueeze(1), greedy, result)

    def _mtp_dense_accept(
        self, logits, temps, top_ks, top_ps, drafts, q_d, u, *,
        need_temperature=True,
    ):
        """Rejection accept against a dense target distribution ``p``.

        ``logits`` holds ``1 + kk`` verify rows per sequence and ``drafts`` is
        ``[nd, kk]``. Each sequence only needs p at its drafts and the full p
        row where it stops (the residual or bonus row), so p is built for a
        chunk of sequences at a time and only those survive. Returns the
        accepted count ``[nd]`` and that row ``[nd, vocab]``.
        """
        nd, kk = drafts.shape
        qlen, vocab = kk + 1, logits.shape[-1]
        per = max(self._DENSE_P_CHUNK_BYTES // (self._TARGET_P_WORK_BYTES_PER_ELEMENT * vocab * qlen), 1)
        na = torch.empty(nd, dtype=torch.int64, device=logits.device)
        p_row = torch.empty((nd, vocab), dtype=torch.float32, device=logits.device)
        for a in range(0, nd, per):
            b = min(a + per, nd)
            rows = slice(a * qlen, b * qlen)
            p = self._mtp_target_probs_static(
                logits[rows], temps[rows], top_ks[rows], top_ps[rows],
                need_temperature=need_temperature,
            ).view(b - a, qlen, vocab)
            p_d = p[:, :kk].gather(2, drafts[a:b].unsqueeze(-1)).squeeze(-1)
            na[a:b] = self._mtp_accepted_prefix(p_d, q_d[a:b], u[a:b])
            p_row[a:b] = p[torch.arange(b - a, device=p.device), na[a:b]]
            del p
        return na, p_row

    _TARGET_TOP_K_LIMIT = 64

    def _mtp_target_capacity(self, seqs):
        """Host-only routing; a GPU spill flag never chooses a Python path."""
        largest = 1
        for seq in seqs:
            # Match Target staging: only exact zero forces greedy top-k.
            # Small positive temperatures skip scaling, not support filtering.
            k = 1 if seq.temperature == 0 else seq.top_k
            if k is None or k <= 0 or k > self._TARGET_TOP_K_LIMIT:
                return None
            largest = max(largest, k)
        return min(largest + self._SPARSE_TIE_MARGIN, self.memory_manager.vocab_size)

    @staticmethod
    def _mtp_candidate_cumsum(values, vocab):
        """Match the dense FP32 scan over candidate ranks."""
        rows, width = values.shape
        scan_width = vocab
        if (rows > 1 and values.is_cuda and torch.version.cuda is not None
                and torch.__version__.split("+", 1)[0] == "2.13.0"):
            # PyTorch 2.13 ScanUtils.cuh uses a Sklansky tree in the innermost
            # multi-row CUDA scan. Prefixes within the first tile have the
            # same addition order at any tile size. Choose the shortest
            # power-of-two row width whose first tile holds every candidate.
            # Tile log2 is 1 + clamp((9 + row_log2 - batch_log2) // 2, 4, 9).
            candidate_log2 = (width - 1).bit_length()
            batch_log2 = (rows - 1).bit_length()
            scan_log2 = max(candidate_log2, 2 * candidate_log2 + batch_log2 - 11)
            scan_width = min(vocab, 1 << scan_log2)
        if scan_width != width:
            values = torch.nn.functional.pad(values, (0, scan_width - width))
        return values.cumsum(1)

    @staticmethod
    def _mtp_compact_target_stats(
        logits, temps, top_ks, top_ps, capacity, *,
        need_temperature=True, has_greedy=True,
    ):
        """Find joint cutoffs and normalizers without materializing filtered rows.

        The original probabilities stay in the softmax dtype until consumed.
        The candidate scan preserves cutoff rounding from the dense helper.
        A full-width normalization preserves ties beyond the candidate window.
        """
        scaled = logits
        if need_temperature:
            scaled = logits.clone().div_(temps)
        probs = scaled.softmax(-1)
        vocab = probs.shape[-1]
        width = min(capacity, vocab)
        values = probs.topk(width, dim=-1, sorted=True).values.float()
        ranks = torch.arange(width, device=probs.device).expand_as(values)
        starts = torch.cat((torch.ones_like(values[:, :1], dtype=torch.bool),
                            values[:, 1:] != values[:, :-1]), dim=1)
        groups = torch.where(starts, ranks, 0).cummax(1).values
        cumulative = MtpMixin._mtp_candidate_cumsum(values, vocab)
        above = cumulative.gather(1, (groups - 1).clamp_min_(0))
        above.masked_fill_(groups == 0, 0.)
        del cumulative
        keep = (groups < top_ks[:, None]) & (values > 0)
        keep &= ((top_ps[:, None] <= 0) | (top_ps[:, None] >= 1)
                 | (above < top_ps[:, None]))
        cutoff = torch.where(keep, values, torch.inf).amin(1, keepdim=True)
        count = (probs >= cutoff).sum(1, keepdim=True, dtype=torch.int32)
        head = torch.where(keep, values, 0.)
        tail_ranks = torch.arange(width, vocab, device=probs.device, dtype=torch.int32)[None, :]
        tail = torch.where(tail_ranks < count, cutoff, 0.)
        mass = torch.cat((head, tail), dim=1).sum(1, keepdim=True)
        greedy_ids = None
        if has_greedy:
            greedy_ids = torch.where(top_ks == 1, scaled.argmax(-1), -1).unsqueeze(1)
        return probs, cutoff, mass, greedy_ids

    def _mtp_target_accept(
        self, logits, temps, top_ks, top_ps, drafts, q_d, u, *,
        capacity=None, need_temperature=True, has_greedy=True,
    ):
        """Gather p(d) for each draft and normalize only the selected rows."""
        if capacity is None:
            return self._mtp_dense_accept(
                logits, temps, top_ks, top_ps, drafts, q_d, u,
                need_temperature=need_temperature,
            )
        nd, k = drafts.shape
        width, vocab = k + 1, logits.shape[-1]
        # The compact path has no full sort or dense filtered verify tensor.
        per = max(self._DENSE_P_CHUNK_BYTES //
                  (self._COMPACT_P_WORK_BYTES_PER_ELEMENT * vocab * width), 1)
        accepted = torch.empty(nd, dtype=torch.int64, device=logits.device)
        p_row = torch.empty((nd, vocab), dtype=torch.float32, device=logits.device)
        token_ids = torch.arange(vocab, device=logits.device) if has_greedy else None
        for a in range(0, nd, per):
            b = min(a + per, nd)
            rows = slice(a * width, b * width)
            probs, cutoff, mass, greedy_ids = self._mtp_compact_target_stats(
                logits[rows], temps[rows], top_ks[rows], top_ps[rows], capacity,
                need_temperature=need_temperature, has_greedy=has_greedy,
            )
            draft_ids = drafts[a:b]
            weights = probs.view(b-a, width, vocab)[:, :k].gather(
                2, draft_ids.unsqueeze(-1)
            ).squeeze(-1).float()
            draft_cutoff = cutoff.view(b-a, width)[:, :k]
            draft_mass = mass.view(b-a, width)[:, :k]
            p_d = torch.where(weights >= draft_cutoff, weights / draft_mass, 0.)
            if greedy_ids is not None:
                draft_greedy_ids = greedy_ids.view(b-a, width)[:, :k]
                p_d = torch.where(draft_greedy_ids >= 0, draft_ids == draft_greedy_ids, p_d)
            na = self._mtp_accepted_prefix(p_d, q_d[a:b], u[a:b])
            index = torch.arange(b-a, device=probs.device) * width + na
            selected = probs[index].float()
            selected_p = torch.where(selected >= cutoff[index], selected / mass[index], 0.)
            if greedy_ids is not None:
                best = greedy_ids[index]
                selected_p = torch.where(best >= 0, token_ids == best, selected_p)
            accepted[a:b] = na
            p_row[a:b] = selected_p
            del probs, cutoff, mass, greedy_ids, selected, selected_p
        return accepted, p_row

    @staticmethod
    def _mtp_target_residual(p_row, q_row, all_accepted):
        if q_row is None:
            return p_row
        residual = torch.where(all_accepted[:, None], p_row, (p_row - q_row).clamp_min(0))
        return torch.where(residual.sum(1, keepdim=True) > 1e-12, residual, p_row)

    # Headroom over the largest per-request ``top_k`` when building the sparse
    # (top-k) distribution: the reference kernel is TIE-INCLUSIVE (it keeps every
    # token whose prob equals the k-th largest), and bf16 logits over a 248k
    # vocab tie often enough to matter -- measured support for ``top_k=20`` was
    # 20..24. ``torch.topk``'s cost is dominated by the vocab scan, so a fat
    # margin is nearly free (k=20 and k=64 both measured 0.16 ms at 64 rows).
    _SPARSE_TIE_MARGIN = 64
    # ``k_pad`` baked into the captured sparse sampled-draft graph. A batch whose
    # largest ``top_k`` needs a wider window falls back to the dense captured
    # graph (still correct, just slower), so this only has to cover the common
    # serving range (``top_k`` up to 64 with the tie margin on top).
    _sparse_kpad_capture = 128

    def _mtp_kpad(self, seqs) -> int:
        """Sparse top-k window width for this batch, computed on the HOST.

        The per-request ``top_k`` values are plain python ints, so taking the max
        here costs nothing -- doing it as ``int(top_ks.max().item())`` on the
        staged device tensor (as the first version did) inserted a
        ``cudaStreamSynchronize`` into every MTP step, which the torch profiler
        duly showed sitting in the critical path.
        """
        mx = 1
        for s in seqs:
            tk = s.top_k
            if tk is not None and tk > mx:
                mx = tk
        return min(mx + self._SPARSE_TIE_MARGIN, self.memory_manager.vocab_size)

    def _mtp_sparse_eligible(self, seqs) -> bool:
        """True when every seq's ``top_k`` fits the captured sparse window.

        The sparse path represents ``q``/``p`` by their top-k support, which is
        only exact when ``top_k`` is restricted -- an unrestricted request
        (``top_k == -1`` / vocab, i.e. top-p only) keeps the dense path.
        """
        cap = self._sparse_kpad_capture - self._SPARSE_TIE_MARGIN
        for s in seqs:
            tk = s.top_k
            if tk is None or tk <= 0 or tk > cap:
                return False
        return True

    def _mtp_sparse_probs(self, logits, temps, top_ks, top_ps, k_pad):
        """Top-k-sparse form of :meth:`_mtp_probs_static`.

        Returns ``(vals, idx)`` -- ``[n, k_pad]`` probabilities (descending, zero
        outside the kept support) and their token ids. Mathematically identical to
        the dense ``softmax -> top_k_renorm -> top_p_renorm`` chain (verified to
        1e-7 on non-tied logits), because
        ``softmax`` restricted to the kept set == the dense renormalization of
        that set, and ``keep`` is a prefix of the descending order.

        Dense costs one full-vocab softmax plus two renorm passes over
        ``[n, vocab]`` (1.5 ms at n=64, 3.1 ms at n=256 for this vocab); this is a
        single ``topk`` plus ``[n, k_pad]`` arithmetic (0.2 / 0.6 ms).

        Ties beyond ``k_pad`` would silently drop tokens the dense kernel keeps,
        so the (sync-free) overflow counter is accumulated on-device and reported
        by ``_record_mtp_metrics``.

        ``topk`` runs on the raw logits and only the selected ``[n, k_pad]`` slice
        is widened to fp32: ``topk`` costs the same for any ``k_pad`` in this range
        but scales with the bytes it scans, so selecting on bf16 halves it (0.31 ->
        0.16 ms at n=64, 1.01 -> 0.55 ms at n=256). Bit-identical to selecting on
        the widened logits -- the cast is lossless and order preserving.
        """
        vals, idx = torch.topk(logits, k_pad, dim=-1)  # descending
        vals = vals.float()
        # Tie-inclusive top-k: keep everything >= the top_k-th largest value.
        kth = vals.gather(1, (top_ks.long() - 1).clamp_(0, k_pad - 1).unsqueeze(1))
        keep = vals >= kth
        probs = torch.softmax(vals.masked_fill(~keep, float("-inf")) / temps, dim=-1)
        # top-p over the descending probs: keep the shortest prefix that reaches
        # ``top_p`` (exclusive cumsum < top_p), then renormalize.
        csum = probs.cumsum(dim=-1)
        probs = torch.where(
            (csum - probs) < top_ps.unsqueeze(1), probs, torch.zeros_like(probs)
        )
        probs = probs / probs.sum(dim=-1, keepdim=True)
        # Ties spilling past the window: ``keep`` reaching the last column means
        # more equal-valued tokens may exist beyond it.
        # Grammar masking can leave fewer than top_k finite logits. The -inf
        # padding then ties at the cutoff but carries no probability mass.
        self._mtp_tie_overflow += (keep[:, -1] & torch.isfinite(vals[:, -1])).sum()
        return probs, idx

    @staticmethod
    def _q_dense(dense):
        """Draft-distribution handle, dense form: ``dense`` is ``[nd, k, vocab]``."""
        return MtpQDist(dense=dense, vals=None, idx=None, drawn=None)

    @staticmethod
    def _q_sparse(vals, idx, drawn):
        """Draft-distribution handle, sparse form.

        ``vals``/``idx``: ``[nd, k, k_pad]`` top-k support of each step's ``q``;
        ``drawn``: ``[nd, k]`` probability of the token that step actually drew.
        """
        return MtpQDist(dense=None, vals=vals, idx=idx, drawn=drawn)

    def _gumbel_argmax(self, q):
        """Draw from ``q`` [n, vocab] via the Gumbel-max trick:
        ``argmax(q / Exp(1))``. Distributionally equal to ``torch.multinomial``
        but graph-safe -- the only randomness is ``exponential_`` (a capturable
        RNG kernel whose Philox offset advances correctly across graph replays),
        and ``multinomial``'s device-side distribution-validity assert (which a
        graph would capture + replay every step) is avoided. Uses the DEFAULT
        CUDA generator (the only one capturable inside ``torch.cuda.graph``).
        """
        noise = torch.empty_like(q, dtype=torch.float32).exponential_(1.0)
        noise.clamp_min_(torch.finfo(torch.float32).tiny)
        return (q.float() / noise).argmax(dim=-1).to(torch.int64)

    @torch.inference_mode()
    def _draft_chain_eager(
        self, decode_seqs, ctx_lens, x1, hidden, k, nd, gen=None, sparse=False
    ):
        """Eager k-step MTP draft chain (fallback / graph-disabled path).

        One per-step D2H (``.tolist()``) instead of a ``.item()`` per token --
        unavoidable in the eager path since the next step's positions/slots are
        rebuilt from python token_ids each step.

        Two modes, differing only in how each step's draft token is picked (the
        ``sample_step`` closure below; the seq-state advance, ``prepare_input``,
        ``mtp.forward`` and penalty application are shared):

        * **greedy** (``gen=None``): argmax. Returns ``drafts`` = per-seq
          ``[d1..dk]`` (CPU ints).
        * **sampled** (``gen`` given, rejection mode): draws each draft token
          from the per-seq transformed distribution ``q`` and records that ``q``
          so the accept step can compute ``min(1, p/q)`` and the residual
          ``(p-q)+``. Returns ``(drafts, q)`` where ``q`` is an
          :class:`MtpQDist` -- sparse (top-k support) when ``sparse``, dense
          ``[nd, k, vocab]`` otherwise.
        """
        mtp = self.model.mtp
        dev = hidden.device
        drafts_cols = [[] for _ in range(nd)]
        tok = torch.tensor(x1, device=dev, dtype=torch.int64)
        cur_hidden = hidden
        sampled = gen is not None
        q_steps, qv_steps, qi_steps, qd_steps = [], [], [], []
        q_all = None
        penalties = getattr(self, "_mtp_penalties", None)
        penalty_history = penalties.history.clone() if penalties is not None else None

        if not sampled:
            def sample_step(logits):
                return logits.argmax(dim=-1).to(torch.int64)
        elif sparse:
            temps, top_ks, top_ps = self._mtp_sample_params(decode_seqs, dev)
            k_pad = self._mtp_kpad(decode_seqs)

            def sample_step(logits):
                qv, qi = self._mtp_sparse_probs(logits, temps, top_ks, top_ps, k_pad)
                col = torch.multinomial(qv, num_samples=1, generator=gen)
                tok = qi.gather(1, col).squeeze(1).to(torch.int64)
                tok = self._mtp_bcast_tp(tok)
                # After the TP broadcast the drawn token may come from rank 0, so
                # look its probability up by id rather than by column.
                qd = (qv * (qi == tok.unsqueeze(1)).to(qv.dtype)).sum(dim=1)
                qv_steps.append(qv)
                qi_steps.append(qi)
                qd_steps.append(qd)
                return tok
        else:
            def sample_step(logits):
                q = self._mtp_probs_from_logits(logits, decode_seqs)  # [nd, vocab]
                tok = (
                    torch.multinomial(q, num_samples=1, generator=gen)
                    .squeeze(1)
                    .to(torch.int64)
                )
                tok = self._mtp_bcast_tp(tok)
                # Written step by step: stacking k per-step copies would hold
                # q twice.
                nonlocal q_all
                if q_all is None:
                    q_all = q.new_empty((nd, k, q.shape[-1]))
                q_all[:, len(q_steps)].copy_(q)
                q_steps.append(tok)
                return tok

        for j in range(k):
            for i, s in enumerate(decode_seqs):
                s.computed_token_num = (
                    ctx_lens[i] + j + MTP_DRAFT_POS_OFFSET
                )
                s.to_compute_token_num = 1
                s.to_compute_tokens = [x1[i] if j == 0 else drafts_cols[i][-1]]
            # Draft positions are shifted left, so a request on its first
            # decode can temporarily lie inside its prompt. Preserve the
            # caller's decode partition instead of re-inferring it from that
            # temporary position in attention and multimodal metadata.
            self.prepare_input(decode_seqs, num_decodes=nd)
            # ``mtp.forward`` reaches the same attention backend as an ordinary
            # model forward.  The graph path prepares its static draft plan in
            # ``_draft_step_forward*``; eager fallback must prepare the dynamic
            # plan after every ``prepare_input`` as well.
            self._prepare_attention_metadata(self.input_data)
            out_hidden = mtp.forward(self.input_data, cur_hidden, tok)
            logits = mtp.logits_from_hidden(out_hidden)
            if penalties is not None:
                apply_speculative_penalties(
                    logits, penalty_history, penalties.values, tok[:, None], update_history=True,
                )
            # Sampled mode: draw one draft token per seq from q (TP-synced
            # generator), then broadcast TP-rank-0's picks so every rank feeds
            # the SAME token into the next draft forward (multinomial isn't
            # TP-deterministic).
            tok = sample_step(logits)
            tok_cpu = tok.tolist()
            for i in range(nd):
                drafts_cols[i].append(tok_cpu[i])
            cur_hidden = out_hidden
        if not sampled:
            return drafts_cols
        if sparse:
            return drafts_cols, self._q_sparse(
                torch.stack(qv_steps, dim=1),
                torch.stack(qi_steps, dim=1),
                torch.stack(qd_steps, dim=1),
            )
        return drafts_cols, self._q_dense(q_all)

    def _draft_chain_eager_sampled(
        self, decode_seqs, ctx_lens, x1, hidden, k, nd, gen, sparse=False
    ):
        """Sampled-mode shorthand for :meth:`_draft_chain_eager` (kept for
        callers/tests)."""
        # Dispatch through the mixin class (not ``self._draft_chain_eager``):
        # tests drive this with a duck-typed ``SimpleNamespace`` runner.
        return MtpMixin._draft_chain_eager(
            self, decode_seqs, ctx_lens, x1, hidden, k, nd, gen=gen, sparse=sparse
        )

    @torch.inference_mode()
    def _draft_chain_graph(
        self, decode_seqs, ctx_lens, x1, hidden, k, nd, sampled=False, sparse=False
    ):
        """CUDA-graph k-step MTP draft chain.

        Replays the per-bucket draft-step graph (captured lazily by
        ``_capture_draft_graphs``) k times. Between replays, tok/hidden/
        positions/slot_mapping/seq_lens are advanced **in place on the GPU**
        (no Python/H2D/.item()), so the whole chain has zero per-step host
        overhead. The captured graph runs ``mtp.forward`` with the MTP head's
        ``prev_hidden``/``input_ids`` aliased to the static buffers
        ``self._d_hidden``/``self._d_tok``; its output token lands in
        ``self._d_next_tok`` and post-block hidden in ``self._d_out_hidden``.

        Two modes, sharing the bucket pick, the static-buffer fill and the
        replay-advance loop (all host-side code; the captured graph content
        was fixed at capture time):

        * **greedy** (``sampled=False``): replays the argmax draft step.
          Returns ``None`` and stashes the GPU draft tensor in
          ``self._drafts_gpu`` -- materializing it here is a blocking D2H
          (~0.55 ms at nd=64); host-side readers go through
          :meth:`_drafts_host`.
        * **sampled** (rejection mode): replays the Gumbel-max sampled draft
          step (top-k-sparse variant when ``sparse``). Between replays the
          drawn token is broadcast across TP (host side, OUTSIDE the graph):
          the captured default-generator RNG is not guaranteed identical
          across ranks. Returns ``(None, q)`` and stashes the GPU draft
          tensor just like greedy mode. The accept step consumes that tensor
          and an :class:`MtpQDist` without materializing CPU token lists.

        KV pages for the whole speculative window were pre-allocated once by
        ``_mtp_decode``, so the page tables are frozen for this step. Falls
        back to the eager chain when no captured bucket fits.
        """
        dev = hidden.device
        page_sz = self.memory_manager.page_size

        # Smallest captured bucket >= nd (sorted() ascending, take the first
        # match). ``sparse``: every request restricts top_k, so the batch can
        # use the captured top-k-sparse draft step (one topk instead of a
        # full-vocab softmax + two renorm passes per step).
        penalties = getattr(self, "_mtp_penalties", None)
        if not sampled:
            graphs = self._draft_size_to_graph
            if penalties is not None:
                graphs = self._draft_penalty_graphs["greedy"]
        else:
            graphs = (
                self._draft_size_to_graph_sampled_sparse
                if sparse
                else self._draft_size_to_graph_sampled
            )
            if penalties is not None:
                graphs = self._draft_penalty_graphs["sparse" if sparse else "dense"]
        bucket = None
        for b in sorted(graphs):
            if b >= nd:
                bucket = b
                break
        if bucket is None:
            # Fall back to eager if this batch size wasn't captured at init.
            if not sampled:
                return self._draft_chain_eager(
                    decode_seqs, ctx_lens, x1, hidden, k, nd
                )
            gen = self._mtp_rng_step(dev)
            return self._draft_chain_eager(
                decode_seqs, ctx_lens, x1, hidden, k, nd, gen=gen, sparse=sparse
            )
        g = graphs[bucket]
        if penalties is not None:
            self._stage_draft_penalties(penalties, nd, bucket)

        # Fill the static draft-input buffers IN PLACE for this step (the captured
        # graph reads these exact buffers). Padded rows [nd:bucket] are written
        # as dummy rows by the GPU prep (no throwaway ``GenerationSequence`` objects); the
        # CPU fallback still builds dummy decode seqs.
        gp = self._mtp_gpu_prep_batch(decode_seqs, ctx_lens, x1, bucket)
        if gp is not None:
            ForwardMetadataPlan.uniform_gpu(
                num_rows=bucket,
                qlen=1,
                is_mtp_verify=False,
            ).materialize(
                self._draft_input,
                gp.draft_materializer(seqs=decode_seqs),
            )
        else:
            # CPU fallback: the builders read the seq state, so put it in the
            # draft shape first (one new token at ``ctx``). ``_mtp_decode`` left
            # the seqs in the *verify* shape (1+k speculative tokens) for the
            # one-shot page allocation.
            for i, s in enumerate(decode_seqs):
                s.computed_token_num = ctx_lens[i] + MTP_DRAFT_POS_OFFSET
                s.to_compute_token_num = 1
                s.to_compute_tokens = [x1[i]]
            pad_seqs = (
                self.create_dummy_seqs(bucket - nd, runtime=True) if bucket > nd else []
            )
            graph_seqs = list(decode_seqs) + pad_seqs
            self._draft_input.cal_and_set_input(graph_seqs)
        self._d_nd = bucket
        if gp is not None:
            # x1 already sits in the staged metadata on the device -> D2D copy
            # instead of another pageable H2D of the host ``x1`` list.
            self._d_tok[:nd].copy_(gp.x1_gpu(nd))
        else:
            self._d_tok[:nd].copy_(torch.tensor(x1, device=dev, dtype=torch.int64))
        if bucket > nd:
            self._d_tok[nd:bucket].zero_()
        self._d_hidden[:nd].copy_(hidden)
        if bucket > nd:
            self._d_hidden[nd:bucket].zero_()
        if sampled:
            # Fill per-seq sampling params into the static buffers the graph
            # reads. Via the pinned staging (D2D copies here) -- the previous
            # ``torch.tensor(list, device=cuda)`` form was three pageable H2Ds,
            # i.e. three implicit stream syncs per draft chain.
            _temps, _top_ks, _top_ps = self._mtp_sample_params(decode_seqs, dev)
            self._d_temp[:nd, 0].copy_(_temps.squeeze(1))
            self._d_topk[:nd].copy_(_top_ks)
            self._d_topp[:nd].copy_(_top_ps)
            if bucket > nd:  # padded rows: harmless greedy-ish params
                self._d_temp[nd:bucket].fill_(1.0)
                # ``top_k = 1`` (not ``vocab``): on the sparse path an
                # unrestricted ``top_k`` clamps the tie threshold to the last
                # column of the window, which always trips the tie-overflow
                # counter. Padded rows' output is discarded, so pick the value
                # that keeps the diagnostic meaningful.
                self._d_topk[nd:bucket].fill_(1)
                self._d_topp[nd:bucket].fill_(1.0)

        base_pos = self._d_base_pos[:bucket]
        base_pos.copy_(self._draft_input.positions[:bucket])
        block_table = self._draft_input.block_table[:bucket]
        row_idx = self._d_row_idx[:bucket]

        def _slot_for(pos):
            blk = block_table[row_idx, (pos // page_sz)]
            return blk.to(torch.int64) * page_sz + (pos % page_sz)

        step_qv, step_qi, step_qd = [], [], []
        if sampled and not sparse:
            # Written step by step: stacking k per-step copies would hold q twice.
            q_all = torch.empty(
                (nd, k, self.memory_manager.vocab_size), dtype=torch.float32, device=dev
            )
        for j in range(k):
            if j > 0:
                self._d_tok[:bucket].copy_(self._d_next_tok[:bucket])
                self._d_hidden[:bucket].copy_(self._d_out_hidden[:bucket])
                new_pos = base_pos + j
                self._draft_input.positions[:bucket].copy_(new_pos)
                self._draft_input.slot_mapping[:bucket].copy_(_slot_for(new_pos))
                # ``decode_seq_lens`` is MLA-only metadata (set in
                # ``_cal_mla_metadata``); non-MLA models advance only
                # ``seq_lens``, which the GDN/full-attn decode kernels read.
                if self.use_mla:
                    self._draft_input.decode_seq_lens[:bucket].add_(1)
                self._draft_input.seq_lens[:bucket].add_(1)
            g.replay()
            if sampled:
                # TP-sync the drawn token (Gumbel RNG isn't guaranteed identical
                # across ranks); broadcast BEFORE it seeds the next step's
                # forward.
                self._mtp_bcast_tp(self._d_next_tok[:bucket])
            self._d_drafts[:nd, j].copy_(self._d_next_tok[:nd])
            if sampled:
                if sparse:
                    step_qv.append(self._d_qv[:nd].clone())
                    step_qi.append(self._d_qi[:nd].clone())
                    # The broadcast above can replace this rank's drawn token
                    # with rank 0's, so re-derive the drawn probability by token
                    # id rather than trusting the in-graph ``_d_qd`` column
                    # lookup.
                    step_qd.append(
                        (
                            self._d_qv[:nd]
                            * (self._d_qi[:nd] == self._d_next_tok[:nd].unsqueeze(1))
                        ).sum(dim=1)
                    )
                else:
                    q_all[:, j].copy_(self._d_q[:nd])

        # Stash the GPU draft tensor so the verify prep / accept step can take
        # the tokens straight from the device.
        self._drafts_gpu = self._d_drafts[:nd, :k]
        if not sampled:
            return None
        if sparse:
            q = self._q_sparse(
                torch.stack(step_qv, dim=1),  # [nd, k, k_pad]
                torch.stack(step_qi, dim=1),
                torch.stack(step_qd, dim=1),  # [nd, k]
            )
        else:
            q = self._q_dense(q_all)  # [nd, k, vocab]
        # Both sampling modes pass drafts directly to verify/accept on device.
        # Reading them here would wait for the entire draft chain and break
        # launch-current/collect-previous overlap before target verification.
        return None, q

    @torch.inference_mode()
    def _ensure_draft_buffers(self):
        """Allocate the static MTP-draft-step buffers + aliasing InputData once."""
        if self._draft_input is not None:
            return
        dev = torch.cuda.current_device()
        B = max(self.capture_sizes)
        H = self.output_hidden_states.shape[-1]
        dt = self.output_hidden_states.dtype
        self._d_tok = torch.zeros(B, dtype=torch.int64, device=dev)
        self._d_hidden = torch.zeros((B, H), dtype=dt, device=dev)
        self._d_next_tok = torch.zeros(B, dtype=torch.int64, device=dev)
        self._d_out_hidden = torch.zeros((B, H), dtype=dt, device=dev)
        # Host orchestration replays one captured draft step ``k`` times. Keep
        # the chain outputs and position helpers persistent so the hot path does
        # not allocate k clones, a stack output, a base-position clone, or a new
        # arange tensor on every speculative step.
        self._d_drafts = torch.empty((B, self.speculative_num_draft_tokens), dtype=torch.int64, device=dev)
        self._d_base_pos = torch.empty(B, dtype=torch.long, device=dev)
        self._d_row_idx = torch.arange(B, dtype=torch.int64, device=dev)
        self._d_penalty_history = torch.ones(
            (B, self.memory_manager.vocab_size), dtype=self.memory_manager.dtype, device=dev,
        )
        self._d_penalty_values = torch.ones(B, dtype=self.memory_manager.dtype, device=dev)
        # Sampled-draft (rejection sampling) static buffers: per-seq sampling
        # params + the drawn q distribution the accept step reads. Vocab-wide q
        # is the only large one (B*vocab); allocated once, reused across replays.
        if self._mtp_can_sample:
            V = self.memory_manager.vocab_size
            self._d_temp = torch.ones((B, 1), dtype=torch.float32, device=dev)
            self._d_topk = torch.full((B,), V, dtype=torch.int32, device=dev)
            self._d_topp = torch.ones((B,), dtype=torch.float32, device=dev)
            self._d_q = torch.zeros((B, V), dtype=torch.float32, device=dev)
            # Sparse (top-k) draft distribution: ``[B, k_pad]`` values + token ids
            # + the probability of the token actually drawn. Replaces the
            # ``[B, vocab]`` dense ``q`` for top_k-restricted batches; see
            # ``_draft_step_forward_sampled_sparse``. 1.5 MB vs 63 MB.
            kp = self._sparse_kpad_capture
            self._d_qv = torch.zeros((B, kp), dtype=torch.float32, device=dev)
            self._d_qi = torch.zeros((B, kp), dtype=torch.int64, device=dev)
            self._d_qd = torch.zeros(B, dtype=torch.float32, device=dev)
        self._draft_input = InputData(
            max_running_seqs=self.max_running_seqs,
            max_seq_length=self.model_max_length,
            memory_manager=self.memory_manager,
            use_buffer=True,
        )

    @torch.inference_mode()
    def _capture_draft_graphs(self, memory_pool, stream):
        """Capture one MTP draft-step graph per decode bucket (init-time).

        Mirrors the decode-graph capture: per bucket, set up the draft-input with
        dummy decode seqs (KV -> dummy page), seed the static ``_d_*`` buffers,
        warm up eager once (DeepGEMM/FlashInfer JIT), then capture
        ``_draft_step_forward`` on the shared capture ``stream``/``pool``. Replay
        (``_draft_chain_graph``) later updates the same buffers in place.
        """
        self._ensure_draft_buffers()
        iterator = self.capture_sizes
        if get_local_rank() == 0:
            logger.info(
                f"Capturing MTP draft CUDA graphs for bucket sizes: "
                f"{list(reversed(self.capture_sizes))}"
            )
            iterator = tqdm(
                self.capture_sizes, desc="Capturing MTP Draft Graphs", ncols=100
            )
        for bucket in iterator:
            seqs = self.create_dummy_seqs(bucket)
            self._draft_input.cal_and_set_input(seqs)
            self._d_nd = bucket
            self._d_tok[:bucket].zero_()
            self._d_hidden[:bucket].zero_()
            # warm up JIT outside capture
            self._draft_step_forward()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph=g, pool=memory_pool, stream=stream):
                self._draft_step_forward()
            self._draft_size_to_graph[bucket] = g

            # Also capture the sampled (rejection) draft step when enabled, so
            # sampling requests get a graphed draft too (Gumbel-max, graph-safe).
            if self._mtp_can_sample:
                self._d_temp[:bucket].fill_(1.0)
                self._d_topk[:bucket].fill_(self.memory_manager.vocab_size)
                self._d_topp[:bucket].fill_(1.0)
                self._draft_step_forward_sampled()
                torch.cuda.synchronize()
                gs = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cuda_graph=gs, pool=memory_pool, stream=stream):
                    self._draft_step_forward_sampled()
                self._draft_size_to_graph_sampled[bucket] = gs
                # Sparse (top-k) sampled variant, used whenever every request in
                # the batch restricts top_k (the common serving case). Captured
                # separately because ``k_pad`` is baked in; the dense graph above
                # stays as the fallback for unrestricted-top_k batches.
                self._d_topk[:bucket].fill_(
                    self._sparse_kpad_capture - self._SPARSE_TIE_MARGIN
                )
                self._draft_step_forward_sampled_sparse()
                torch.cuda.synchronize()
                gsp = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cuda_graph=gsp, pool=memory_pool, stream=stream):
                    self._draft_step_forward_sampled_sparse()
                self._draft_size_to_graph_sampled_sparse[bucket] = gsp
                self._d_topk[:bucket].fill_(self.memory_manager.vocab_size)

            # Separate graphs leave neutral requests on the original fast path.
            # The penalized variants read fixed-address scratch masks, updated
            # entirely on-device between draft steps and reset per chain.
            variants = [("greedy", self._draft_step_forward)]
            if self._mtp_can_sample:
                variants += [("dense", self._draft_step_forward_sampled),
                             ("sparse", self._draft_step_forward_sampled_sparse)]
            self._capture_draft_penalty = True
            try:
                for mode, forward in variants:
                    self._d_penalty_history[:bucket].fill_(1.0)
                    if mode == "sparse":
                        self._d_topk[:bucket].fill_(self._sparse_kpad_capture - self._SPARSE_TIE_MARGIN)
                    forward()
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cuda_graph=graph, pool=memory_pool, stream=stream):
                        forward()
                    self._draft_penalty_graphs[mode][bucket] = graph
            finally:
                self._capture_draft_penalty = False

    def _stage_draft_penalties(self, penalties, nd, bucket):
        self._d_penalty_history[:nd].copy_(penalties.history)
        self._d_penalty_values[:nd].copy_(penalties.values)
        if bucket > nd:
            self._d_penalty_history[nd:bucket].fill_(1.0)
            self._d_penalty_values[nd:bucket].fill_(1.0)

    def _apply_draft_penalties(self, logits):
        if self._capture_draft_penalty:
            nd = self._d_nd
            apply_speculative_penalties(
                logits, self._d_penalty_history[:nd], self._d_penalty_values[:nd],
                self._d_tok[:nd, None], update_history=True,
            )

    @torch.inference_mode()
    def _draft_step_forward(self):
        """One MTP draft step over the static draft buffers (captured/replayed).

        Reads ``self._draft_input`` (positions/slot/seq_lens/block already set),
        ``self._d_hidden`` (prev hidden), ``self._d_tok`` (input token); writes
        argmax to ``self._d_next_tok`` and post-norm hidden to ``self._d_out_hidden``.
        """
        nd = self._d_nd
        mtp = self.model.mtp
        self._prepare_attention_metadata(self._draft_input)
        out_hidden = mtp.forward(
            self._draft_input, self._d_hidden[:nd], self._d_tok[:nd]
        )
        self._d_out_hidden[:nd].copy_(out_hidden)
        logits = mtp.logits_from_hidden(out_hidden)
        self._apply_draft_penalties(logits)
        tok = logits.argmax(dim=-1).to(torch.int64)
        self._d_next_tok[:nd].copy_(tok)

    @torch.inference_mode()
    def _draft_step_forward_sampled(self):
        """Sampled (rejection) MTP draft step over the static buffers.

        Like :meth:`_draft_step_forward` but draws the draft token from the
        temperature/top-k/top-p transformed distribution via Gumbel-max (graph-
        safe) instead of argmax, and stashes that distribution ``q`` into
        ``_d_q`` (the accept step needs it for ``min(1,p/q)`` + residual). The
        per-seq sampling params (``_d_temp``/``_d_topk``/``_d_topp``) are static
        buffers filled before each replay. RNG uses the default CUDA generator
        (advances across replays); TP consistency is enforced by broadcasting the
        drawn token between replays in :meth:`_draft_chain_graph` (host
        side, outside the graph).
        """
        nd = self._d_nd
        mtp = self.model.mtp
        self._prepare_attention_metadata(self._draft_input)
        out_hidden = mtp.forward(
            self._draft_input, self._d_hidden[:nd], self._d_tok[:nd]
        )
        self._d_out_hidden[:nd].copy_(out_hidden)
        logits = mtp.logits_from_hidden(out_hidden)
        self._apply_draft_penalties(logits)
        q = self._mtp_probs_static(
            logits, self._d_temp[:nd], self._d_topk[:nd], self._d_topp[:nd]
        )
        self._d_q[:nd].copy_(q)
        self._d_next_tok[:nd].copy_(self._gumbel_argmax(q))

    @torch.inference_mode()
    def _draft_step_forward_sampled_sparse(self):
        """Sparse (top-k) variant of :meth:`_draft_step_forward_sampled`.

        Same draw, but ``q`` is kept as its top-k support (``_d_qv`` values /
        ``_d_qi`` token ids, ``k_pad`` wide) instead of a dense ``[B, vocab]``
        row. Everything a rejection accept needs is preserved: the drawn token's
        own probability (``_d_qd``) and, for the residual ``(p-q)+``, q's values
        at any token id -- which can only be nonzero inside this support.

        Cost at 64 rows / 248k vocab: one ``topk`` + ``[B, k_pad]`` math (~0.2 ms)
        versus a full-vocab softmax + two renorm passes (~1.5 ms), and the Gumbel
        draw shrinks from ``[B, vocab]`` to ``[B, k_pad]``.
        """
        nd = self._d_nd
        mtp = self.model.mtp
        self._prepare_attention_metadata(self._draft_input)
        out_hidden = mtp.forward(
            self._draft_input, self._d_hidden[:nd], self._d_tok[:nd]
        )
        self._d_out_hidden[:nd].copy_(out_hidden)
        logits = mtp.logits_from_hidden(out_hidden)
        self._apply_draft_penalties(logits)
        qv, qi = self._mtp_sparse_probs(
            logits,
            self._d_temp[:nd],
            self._d_topk[:nd],
            self._d_topp[:nd],
            self._sparse_kpad_capture,
        )
        self._d_qv[:nd].copy_(qv)
        self._d_qi[:nd].copy_(qi)
        # Gumbel-max over the support, then map the column back to a token id.
        col = self._gumbel_argmax(qv).unsqueeze(1)
        self._d_qd[:nd].copy_(qv.gather(1, col).squeeze(1))
        self._d_next_tok[:nd].copy_(qi.gather(1, col).squeeze(1))

    def _create_dummy_verify_seqs(self, nd: int, qlen: int, ctx: int = 1):
        """Build ``nd`` dummy MTP-verify seqs (each: ``ctx`` cached + ``qlen`` new).

        Each seq references the memory manager's dummy page (all KV reads/writes
        land there harmlessly), is flagged ``_mtp_verify`` so ``cal_input``
        classifies the batch as verify (prefill-with-context, fp8 decode-sparse
        selector + kernel), and has ``computed_token_num=ctx`` /
        ``to_compute_token_num=qlen`` so ``prepare_input`` builds the exact
        uniform 1+k shape the captured graph expects.
        """
        dummy_page = self.memory_manager.dummy_page
        # Dummy SSM block table (all point at the dummy block 0) so the verify
        # metadata (2D block table) is built during graph capture with the same
        # shape as a real verify batch. num_accepted stays 1 (resume col 0).
        k1 = 1 + self.speculative_num_draft_tokens
        # Dummy seq ids are offset high to avoid the common case of colliding
        # with a live request id, but correctness does NOT rely on that: we only
        # seed an embedding-cache stub when the id is currently ABSENT, remember
        # exactly which ids we inserted (``self._dummy_verify_cache_ids``), and
        # ``_drop_dummy_verify_cache`` removes only those after the forward. So a
        # dummy id can safely overlap a real one -- we never clobber or delete a
        # genuine entry.
        base_id = 1_000_000
        seeded_ids = []
        seqs = []
        for i in range(nd):
            sid = base_id + i
            s = GenerationSequence(sid, [1] * (ctx + qlen), [], output_len=1)
            # ``prompt_len = ctx`` => computed_prompt True => the seq is
            # decode-classified in the VL mm-prep path (reads a position-delta
            # stub from embedding_cache instead of trying to build image
            # embeddings for a text-only dummy). ``_mtp_verify`` still forces the
            # verify (prefill-with-context) ATTENTION shape independently.
            s.prompt_len = ctx
            npages = (ctx + qlen + self.page_size - 1) // self.page_size
            s.page_table = [dummy_page] * npages
            s.computed_token_num = ctx
            s.to_compute_token_num = qlen
            s._mtp_verify = True
            if self.memory_manager.ssm_segment is not None and self.speculative_num_draft_tokens > 0:
                s.ssm_block_table = [0] * k1
                s.ssm_num_accepted = 1
            if self.memory_manager.recurrent_segment is not None:
                # The dummy row borrows the padding slot, which no live request
                # owns.
                s.recurrent_state_slot = 0
            # Seed a minimal embedding-cache stub so the VL mrope decode branch
            # (``mm_prepare_inputs``) finds a position delta for this dummy --
            # but ONLY if this id isn't already a live entry (never clobber).
            if self.use_mm and self.uses_mrope and sid not in self.embedding_cache:
                from gllm.multimodal.mixin import EmbeddingInfo

                self.embedding_cache[sid] = EmbeddingInfo(
                    mrope_position_delta=torch.zeros(1, dtype=torch.long, device="cuda"),
                )
                seeded_ids.append(sid)
            seqs.append(s)
        self._dummy_verify_cache_ids = seeded_ids
        return seqs

    def _drop_dummy_verify_cache(self) -> None:
        """Remove the embedding-cache stubs seeded by the last
        ``_create_dummy_verify_seqs`` so they never leak / shadow a real seq id
        allocated later."""
        for sid in getattr(self, "_dummy_verify_cache_ids", ()):
            self.embedding_cache.pop(sid, None)
        self._dummy_verify_cache_ids = []

    @torch.inference_mode()
    def _capture_verify_graphs(self, memory_pool, stream, *, verify_lengths=None):
        """Capture fixed-K graphs, or explicit positive DSpark query widths.

        verify_lengths is an internal startup/test hook. It does not enable
        dynamic dispatch, change Draft K, or relax Graph/Overlap prefix gates.
        Additional shapes use existing buffers and the supplied graph pool;
        their startup memory and real-kernel replay still require validation.

        The verify forward (target model over the uniform 1+k query per decode
        seq) is 99% of MTP step time and pure eager per-layer launch overhead.
        Capture ``self.forward()`` at each bucket into a graph keyed by bucket
        size; ``_mtp_decode`` pads the real verify batch up to a bucket and
        replays. Uses the fp8 decode-sparse verify kernel + batched selector,
        both graph-safe (the selector reads only static-buffer views; the kernel
        + ``get_mla_metadata`` already run inside the captured decode graph).
        """
        k = self.speculative_num_draft_tokens
        frozen = getattr(self, "_dspark_verify_startup_lengths", None)
        if (getattr(self, "_dspark_verify_graph_lengths_frozen", False)
                and frozen is None and verify_lengths is not None):
            raise ValueError("cannot enable variable graphs after fixed startup")
        if frozen is not None:
            if verify_lengths is not None and tuple(verify_lengths) != frozen:
                raise ValueError("verify capture cannot replace frozen startup lengths")
            verify_lengths = frozen
        lengths = (k,) if verify_lengths is None else tuple(verify_lengths)
        if verify_lengths is not None:
            if (
                not getattr(self, "dspark_enabled", False)
                or getattr(self, "_dspark_drafter", None) is None
                or not lengths or k not in lengths
                or any(type(length) is not int or length not in {1, min(3, k), k}
                       for length in lengths)
                or len(set(lengths)) != len(lengths)
                or self._verify_size_to_graph
                or getattr(self, "_dspark_verify_graphs", None)
            ):
                raise ValueError("explicit DSpark graph lengths require fresh supported positive shapes")
            self._dspark_verify_graphs = {}
        for length in lengths:
            qlen = 1 + length
            # ``capture_sizes`` is expressed in decode requests, while the verify
            # forward consumes ``bucket * (1+k)`` token rows. Keep verify graphs
            # within the same hard token capacity used by the scheduler and the
            # persistent activation buffers. Plain decode/draft graphs can still
            # retain the larger request buckets because their query length is one.
            verify_capture_sizes = [
                bucket
                for bucket in self.capture_sizes
                if bucket * qlen <= self.max_num_batched_tokens
            ]
            iterator = verify_capture_sizes
            if get_local_rank() == 0:
                logger.info(
                    f"Capturing MTP verify CUDA graphs (qlen={qlen}) for bucket sizes: "
                    f"{list(reversed(verify_capture_sizes))}"
                )
                iterator = tqdm(
                    verify_capture_sizes,
                    desc="Capturing MTP Verify Graphs",
                    ncols=100,
                )
            for bucket in iterator:
                before = self._dspark_verify_graph_memory() if frozen is not None else None
                seqs = self._create_dummy_verify_seqs(bucket, qlen)
                self.input_data.cal_and_set_input(seqs=seqs)
                # warm up JIT (DeepGEMM/FlashInfer per-M-bucket) outside capture
                self.forward()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cuda_graph=g, pool=memory_pool, stream=stream):
                    self.forward()
                    self._capture_verify_head_kv(bucket, qlen)
                if length == self.speculative_num_draft_tokens:
                    self._verify_size_to_graph[bucket] = g
                if verify_lengths is not None:
                    self._dspark_verify_graphs[(bucket, length)] = g
                self._drop_dummy_verify_cache()
                if frozen is not None:
                    # Startup only: synchronize before observing driver memory.
                    # This never adds a wait to runtime replay or chaining.
                    torch.cuda.synchronize()
                    self._dspark_verify_capture_memory.append((
                        bucket, length, before, self._dspark_verify_graph_memory(),
                    ))

    def _capture_dspark_draft_graphs(self, memory_pool, stream, *, confidence_out=None):
        """Capture DSpark ``propose`` per verify bucket over GPU-prep buffers.

        Inputs are the staged anchor (``x1``), context length and page table
        of :class:`MtpGpuPrep`, which a chained overlap step overwrites from
        the predecessor's device state, so drafting never touches the host.
        Padding rows (context 1, dummy page) produce discarded proposals.
        Optional confidence storage is caller-owned [largest bucket, k] and
        must be allocated/accounted before capture; no runtime enable/recapture.
        """
        if getattr(self, "_dspark_verify_graph_config", None) is not None:
            # Width selection never changes Draft's physical K or its capture
            # buckets. Default research policy keeps eager Draft explicitly.
            if not self._dspark_verify_graph_configuration().draft_graph:
                return
        gp = self._mtp_gpu_prep
        drafter = self._dspark_drafter
        buckets = sorted(self._verify_size_to_graph)
        if gp is None or drafter is None or not buckets:
            return
        prepared = getattr(self, "_dspark_confidence_scratch", None)
        if prepared is not None:
            if confidence_out is not None and confidence_out is not prepared:
                raise ValueError("confidence capture must use the startup-owned scratch")
            confidence_out = prepared[:buckets[-1]]
        if confidence_out is not None:
            drafter.draft._validate_confidence_out(
                gp.x1_gpu(buckets[-1]), confidence_out
            )
        self._dspark_draft_confidence_out = confidence_out
        self._dspark_drafts = torch.zeros(
            (buckets[-1], drafter.num_draft_tokens), dtype=torch.int64, device=gp.device
        )
        self._dspark_draft_graphs = {}
        block_table = gp.enable_block_table()
        gp.fill_padding()
        block_table.fill_(self.memory_manager.dummy_page or 0)
        for bucket in buckets:
            args = (gp.x1_gpu(bucket), gp.ctx_gpu(bucket), block_table[:bucket])
            confidence_args = (
                {} if confidence_out is None else {"confidence_out": confidence_out[:bucket]}
            )
            self._dspark_drafts[:bucket].copy_(drafter.propose(*args, **confidence_args))  # warm up
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph=graph, pool=memory_pool, stream=stream):
                self._dspark_drafts[:bucket].copy_(drafter.propose(*args, **confidence_args))
            self._dspark_draft_graphs[bucket] = graph
        if self._mtp_can_sample:
            self._capture_dspark_sampled_graphs(
                memory_pool, stream, buckets,
                **({} if confidence_out is None else {"confidence_out": confidence_out}),
            )

    def _capture_dspark_sampled_graphs(self, memory_pool, stream, buckets, *, confidence_out=None):
        """Sampled (top-k-sparse) DSpark drafts per bucket, recording ``q``.

        Sampling parameters come from static buffers filled per step; draws
        use Gumbel-max on the default CUDA generator, which graphs replay with
        fresh randomness. Unrestricted ``top_k`` (dense ``q``) runs eagerly.
        """
        gp = self._mtp_gpu_prep
        drafter = self._dspark_drafter
        dev = gp.device
        block_table = gp.enable_block_table()
        rows, k = buckets[-1], drafter.num_draft_tokens
        if confidence_out is not None:
            drafter.draft._validate_confidence_out(
                gp.x1_gpu(rows), confidence_out
            )
        self._dspark_sampled_confidence_out = confidence_out
        k_pad = min(self._sparse_kpad_capture, self.memory_manager.vocab_size)
        self._dspark_temp = torch.ones((rows, 1), dtype=torch.float32, device=dev)
        self._dspark_topk = torch.ones(rows, dtype=torch.int32, device=dev)
        self._dspark_topp = torch.ones(rows, dtype=torch.float32, device=dev)
        self._dspark_sampled_drafts = torch.zeros((rows, k), dtype=torch.int64, device=dev)
        self._dspark_qv = torch.zeros((rows, k, k_pad), dtype=torch.float32, device=dev)
        self._dspark_qi = torch.zeros((rows, k, k_pad), dtype=torch.int64, device=dev)
        self._dspark_qd = torch.zeros((rows, k), dtype=torch.float32, device=dev)
        self._dspark_sampled_graphs = {}

        def run(bucket):
            record = []
            pick = self._dspark_sparse_pick(
                self._dspark_temp[:bucket], self._dspark_topk[:bucket],
                self._dspark_topp[:bucket], k_pad, record,
            )
            drafts = drafter.propose_with(
                gp.x1_gpu(bucket), gp.ctx_gpu(bucket), block_table[:bucket], pick,
                **({} if confidence_out is None else {"confidence_out": confidence_out[:bucket]}),
            )
            self._dspark_sampled_drafts[:bucket].copy_(drafts)
            vals, idx, drawn = (torch.stack(part, dim=1) for part in zip(*record))
            self._dspark_qv[:bucket].copy_(vals)
            self._dspark_qi[:bucket].copy_(idx)
            self._dspark_qd[:bucket].copy_(drawn)

        for bucket in buckets:
            run(bucket)  # warm up
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph=graph, pool=memory_pool, stream=stream):
                run(bucket)
            self._dspark_sampled_graphs[bucket] = graph

    def _capture_verify_head_kv(self, bucket: int, qlen: int) -> None:
        """Fold the post-verify MTP head KV pass into the verify graph.

        Running it eagerly costs a full extra decoder-layer launch sequence
        plus an attention re-plan on every speculative step -- measurably more
        than the acceptance it buys.  Everything it needs is already static:
        the verify token buffer, the target hidden buffer ``self.forward()``
        just wrote, and the batch's own attention metadata.  So capture it as
        part of the same graph and pay only its arithmetic.

        The shift is exact inside a row; the value landing on each row's last
        column is a don't-care (that position is at or past the acceptance
        point and the next draft chain rewrites it before reading it).
        """
        if qlen < 2:
            return
        ntok = bucket * qlen
        drafter = getattr(self, "_dspark_drafter", None)
        if drafter is not None:
            drafter.kv_sync(self.input_data, ntok)
            return
        if ntok > self._mtp_staging.refresh_tokens.numel():
            return
        src = self.input_data.tokens[:ntok].view(bucket, qlen)
        shifted = self._mtp_staging.refresh_tokens[:ntok].view(bucket, qlen)
        shifted[:, :-1].copy_(src[:, 1:])
        shifted[:, -1].fill_(1)
        self.model.mtp.forward(
            self.input_data,
            self.output_hidden_states[:ntok],
            shifted.reshape(-1),
        )

    def _verify_graphs_for_length(self, length):
        """Return only graphs with the requested query width.

        The legacy dictionary remains K-only, including the buckets consumed
        by Draft capture. Short Verify shapes must never be replayed as K.
        """
        if type(length) is not int or not 1 <= length <= self.speculative_num_draft_tokens:
            return {}
        if length == self.speculative_num_draft_tokens:
            return self._verify_size_to_graph
        if not getattr(self, "dspark_enabled", False):
            return {}
        return {bucket: graph for (bucket, count), graph in
                getattr(self, "_dspark_verify_graphs", {}).items() if count == length}

    @torch.inference_mode()
    def _verify_forward_graph(self, decode_seqs, ctx_lens, x1, drafts, nd, kk):
        """Run the verify forward via a captured graph if the batch fits a bucket.

        Sets up ``decode_seqs`` as the uniform ``1+kk`` verify batch, selects the
        smallest captured bucket >= nd, fills the static ``input_data`` buffers,
        replays, and returns ``(v_logits, query_start_loc, v_hidden)`` for the
        REAL rows -- matching the eager path's contract. Returns ``None`` when no
        bucket fits (caller falls back to eager).
        """
        qlen = 1 + kk
        graphs = self._verify_graphs_for_length(kk)
        bucket = None
        for b in sorted(graphs):
            if b >= nd:
                bucket = b
                break
        if bucket is None:
            return None

        # GPU-native prep (default): write the verify batch's per-token arrays
        # straight into the static graph buffers from the staged per-seq facts +
        # the GPU draft tensor -- no Python array rebuild, no dummy pad seqs, no
        # H2D of the token ids. ``drafts_gpu`` is threaded from the draft chain;
        # the eager draft path leaves it unset, so fall back to a one-shot H2D.
        gp = self._mtp_gpu_prep_batch(decode_seqs, ctx_lens, x1, bucket)
        if gp is not None:
            dg = getattr(self, "_drafts_gpu", None)
            if dg is None or tuple(dg.shape) != (nd, kk):
                dg = (
                    torch.tensor(
                        drafts, device=self.input_data.tokens.device, dtype=torch.int64
                    )
                    if kk
                    else self.input_data.tokens.new_zeros((nd, 0))
                )
            plan = ForwardMetadataPlan.uniform_gpu(
                num_rows=bucket,
                qlen=qlen,
                is_mtp_verify=True,
            )
            plan.materialize(
                self.input_data,
                gp.verify_materializer(
                    seqs=decode_seqs,
                    drafts_gpu=dg,
                ),
            )
        else:
            drafts = self._drafts_host(drafts, nd, kk)
            for i, s in enumerate(decode_seqs):
                s.computed_token_num = ctx_lens[i]
                s.to_compute_token_num = qlen
                s.to_compute_tokens = [x1[i]] + drafts[i]
                s._mtp_verify = True
            pad_seqs = (
                self._create_dummy_verify_seqs(bucket - nd, qlen) if bucket > nd else []
            )
            graph_seqs = list(decode_seqs) + pad_seqs
            self.prepare_input(graph_seqs)
        graphs[bucket].replay()
        # Drop the pad dummies' embedding-cache stubs immediately so they can
        # never shadow a real seq id allocated on a later step.
        self._drop_dummy_verify_cache()
        num_real = nd * qlen
        v_hidden = self.output_hidden_states[:num_real]
        # Return the raw verify LOGITS, not the argmax: the greedy accept wants
        # ``argmax`` while the rejection accept wants the transformed prob dist,
        # and computing them from one lm-head pass avoids a second full
        # ``[nd*qlen, vocab]`` GEMM + write (the rejection path used to call
        # ``logits_from_hidden`` again on the same hidden). Everything downstream
        # stays on the GPU; only a tiny ``[nd]``-shaped result is ever D2H'd.
        v_logits = self.model.logits_from_hidden(v_hidden)
        # query_start_loc over the REAL seqs only (uniform qlen).
        qsl = [i * qlen for i in range(nd + 1)]
        return v_logits, qsl, v_hidden

    def _mtp_mrope_deltas(self, seqs) -> Optional[List[int]]:
        """Per-seq mrope position delta (Qwen-VL family), or ``None``.

        Mirrors the decode branch of ``_mm_prepare_cpu``: a decode token's mrope
        position is ``computed_token_num + delta`` on all three rows, with
        ``delta`` stashed in the embedding cache at prefill time. A text-only
        prompt has ``delta == 0``, so a missing entry is not fatal here.
        """
        if not self.uses_mrope:
            return None
        out = []
        for s in seqs:
            info = self.embedding_cache.get(s.seq_id)
            delta = getattr(info, "mrope_position_delta", None) if info else None
            out.append(int(delta) if delta is not None else 0)
        return out

    def _dspark_sparse_pick(self, temps, top_ks, top_ps, k_pad, record):
        """Sampler over the top-k-sparse proposal distribution; records ``q``."""
        def pick(logits):
            vals, idx = self._mtp_sparse_probs(logits, temps, top_ks, top_ps, k_pad)
            column = self._gumbel_argmax(vals).unsqueeze(1)
            record.append((vals, idx, vals.gather(1, column).squeeze(1)))
            return idx.gather(1, column).squeeze(1)
        return pick

    def _dspark_dense_pick(self, temps, top_ks, top_ps, q):
        """Sampler over the full-vocabulary proposal distribution.

        Writes position ``j``'s distribution into ``q[:, j]`` (``[nd, k,
        vocab]``, allocated once: stacking per-position copies would hold q
        twice).
        """
        positions = iter(range(q.shape[1]))

        def pick(logits):
            dist = q[:, next(positions)]
            dist.copy_(self._mtp_probs_static(logits, temps, top_ks, top_ps))
            return self._gumbel_argmax(dist)
        return pick

    def _dspark_propose(
        self, decode_seqs, ctx_lens, x1_tokens, x1_gpu, x1_is_gpu,
        *, sampled=False, sparse=False, confidence_out=None,
        confidence_positions=None, confidence_rows=(),
    ):
        """DSpark drafts ``[nd, k]`` on the device for this verify step.

        Sampled batches return the actual proposal distribution q alongside
        the draws. Target p follows ordinary sampling independently of q.
        """
        nd = len(decode_seqs)
        dev = x1_gpu.device
        if confidence_rows and (
            len(confidence_rows) != nd or confidence_out is None
            or confidence_positions is None or confidence_positions.shape != (nd,)
        ):
            raise ValueError("confidence proposal metadata does not match decode rows")
        if sampled:
            temps, top_ks, top_ps = self._mtp_sample_params(decode_seqs, dev)
            graphs = getattr(self, "_dspark_sampled_graphs", None) if sparse else None
        else:
            graphs = getattr(self, "_dspark_draft_graphs", None)
        bucket = min((b for b in graphs or () if b >= nd), default=None)
        if confidence_out is not None and bucket is not None:
            self._dspark_drafter.draft._validate_confidence_out(x1_gpu[:nd], confidence_out)
            captured_confidence = getattr(
                self, "_dspark_sampled_confidence_out" if sampled
                else "_dspark_draft_confidence_out", None,
            )
            if captured_confidence is None:
                raise ValueError("Draft graph did not capture confidence output")
        if bucket is not None:
            # Stages anchor/context/page tables once; the verify graph of the
            # same bucket reuses this staging (memoized per step and bucket).
            gp = self._mtp_gpu_prep_batch(decode_seqs, ctx_lens, x1_tokens, bucket)
            if gp is not None:
                if confidence_rows:
                    # Snapshot real positions before verify or the next replay
                    # overwrites the shared GPU-prep inputs.
                    confidence_positions.copy_(gp.ctx_gpu(nd))
                    for row in confidence_rows:
                        row.execution_signature = (
                            "draft_graph", "sparse" if sampled else "greedy",
                            bucket, nd, self._dspark_drafter.num_draft_tokens,
                        )
                if not sampled:
                    graphs[bucket].replay()
                    if confidence_out is not None:
                        confidence_out.copy_(captured_confidence[:nd])
                    return self._dspark_drafts[:nd]
                self._dspark_temp[:nd, 0].copy_(temps.squeeze(1))
                self._dspark_topk[:nd].copy_(top_ks)
                self._dspark_topp[:nd].copy_(top_ps)
                if bucket > nd:  # padded rows: neutral, discarded parameters
                    self._dspark_temp[nd:bucket].fill_(1.0)
                    self._dspark_topk[nd:bucket].fill_(1)
                    self._dspark_topp[nd:bucket].fill_(1.0)
                graphs[bucket].replay()
                if confidence_out is not None:
                    confidence_out.copy_(captured_confidence[:nd])
                return self._dspark_sampled_drafts[:nd], self._q_sparse(
                    self._dspark_qv[:nd].clone(), self._dspark_qi[:nd].clone(),
                    self._dspark_qd[:nd].clone(),
                )
        async_state = self._mtp_async_state
        if (
            x1_is_gpu and async_state is not None
            and async_state.matches([s.seq_id for s in decode_seqs])
        ):
            context_lens = async_state.context_lens[:nd]
        else:
            context_lens = torch.tensor(
                ctx_lens, dtype=torch.int32
            ).to(dev, non_blocking=True)
        if confidence_rows:
            confidence_positions.copy_(context_lens)
            for row in confidence_rows:
                row.execution_signature = (
                    "draft_eager", ("sparse" if sparse else "dense") if sampled else "greedy",
                    None, nd, self._dspark_drafter.num_draft_tokens,
                )
        # Block table straight from the shared device page tables.
        tables = self.input_data.page_tables
        rows, counts = tables.sync(decode_seqs)
        block_table = torch.empty((nd, int(counts.max())), dtype=torch.int32, device=dev)
        tables.gather_block_table(
            torch.from_numpy(rows).to(dev), torch.from_numpy(counts).to(dev), block_table
        )
        drafter = self._dspark_drafter
        confidence_args = {} if confidence_out is None else {"confidence_out": confidence_out}
        if not sampled:
            return drafter.propose(x1_gpu[:nd], context_lens, block_table, **confidence_args)
        if sparse:
            record = []
            pick = self._dspark_sparse_pick(temps, top_ks, top_ps, self._mtp_kpad(decode_seqs), record)
            drafts = drafter.propose_with(x1_gpu[:nd], context_lens, block_table, pick, **confidence_args)
            return drafts, self._q_sparse(*(torch.stack(part, dim=1) for part in zip(*record)))
        q = torch.empty(
            (nd, drafter.draft.block_size, self.memory_manager.vocab_size),
            dtype=torch.float32, device=dev,
        )
        pick = self._dspark_dense_pick(temps, top_ks, top_ps, q)
        drafts = drafter.propose_with(x1_gpu[:nd], context_lens, block_table, pick, **confidence_args)
        return drafts, self._q_dense(q)

    def _mtp_gpu_prep_batch(self, decode_seqs, ctx_lens, x1, bucket):
        """Stage this MTP step's per-seq facts, returning the prep helper.

        Returns ``None`` when GPU-native prep is disabled (``GLLM_MTP_GPUPREP=0``)
        so callers fall back to the CPU ``cal_input`` builders. Staging is
        memoized per (step, bucket), so calling this from both the draft and the
        verify phase costs one pass.
        """
        gp = self._mtp_gpu_prep
        if gp is None or not self._mtp_gpu_prep_on:
            return None
        async_state = None
        if torch.is_tensor(x1):
            candidate = self._mtp_async_state
            if candidate is not None and candidate.matches(
                [s.seq_id for s in decode_seqs]
            ):
                async_state = candidate
        gp.push_meta(
            decode_seqs,
            bucket,
            epoch=self._mtp_prep_epoch,
            ctx_lens=list(ctx_lens),
            # Host values are only staging fallbacks for a chained step; the
            # authoritative context/x1/resume column is overwritten D2D below.
            x1=([0] * len(decode_seqs) if torch.is_tensor(x1) else x1),
            dummy_page=self.memory_manager.dummy_page,
            mrope_deltas=self._mtp_mrope_deltas(decode_seqs),
            ctx_lens_gpu=(async_state.context_lens if async_state else None),
            x1_gpu=(
                async_state.relay_tokens
                if async_state
                else (x1 if torch.is_tensor(x1) else None)
            ),
            num_accepted_gpu=(async_state.resume_num_accepted if async_state else None),
        )
        return gp

    # The Qwen3.5 MTP head is a full-attention decoder layer that owns one KV
    # layer (``kv_layer_id == num_kv_layers``) of the SHARED paged arena and
    # attends over the sequence's whole context.  The arena is allocated with
    # ``torch.empty`` and its pages are recycled between requests, so any
    # position the head never wrote returns a previous tenant's KV -- a state
    # validity bug, not merely a weak draft.  Every target forward therefore
    # replays the head over the tokens it just consumed (vLLM's drafter "first
    # pass"), which also rewrites the entries of accepted draft tokens from the
    # target's hidden states instead of the draft chain's own.
    #
    # Entry convention (EAGLE / vLLM): the entry at position ``p`` is the pair
    # ``(target_hidden[p], embed(token[p+1]))`` and its output predicts
    # ``token[p+2]``.  The head therefore consumes the token stream shifted
    # left by one, and a draft step for a context of length ``ctx`` writes at
    # ``ctx-1`` (``MTP_DRAFT_POS_OFFSET``).

    def _mtp_kv_sync_active(self, input_data) -> bool:
        """Whether a head KV pass may run over ``input_data`` this forward."""
        if not self.mtp_enabled or not is_last_pp_rank():
            return False
        if is_dp_attn():
            # DP-attention never enters the speculative path, so nothing ever
            # reads the head's KV -- and the idle-group dummy rows here are not
            # real requests.
            return False
        if getattr(self, "_dspark_drafter", None) is not None:
            return True  # draft K/V comes from target taps, not shifted tokens
        if getattr(self.model, "mtp", None) is None:
            return False
        mm_seqs = [s for s in input_data.seqs
                   if getattr(s, "mm_contents", None) is not None]
        mm_prefills = [s for s in mm_seqs if not s.computed_prompt]
        visual_chunks = getattr(self, "_mtp_prefill_visual", {})
        if mm_seqs and (
            not is_first_pp_rank()
            or not getattr(self.model.mtp, "supports_visual_inputs", False)
            or any(visual_chunks.get(s.seq_id) is None for s in mm_prefills)
        ):
            # The last PP rank must own the shifted visual rows. Partial
            # encoder delivery may also lack the next chunk's first row.
            if not self._mtp_kv_sync_mm_warned:
                self._mtp_kv_sync_mm_warned = True
                logger.warning(
                    "MTP head KV sync lacks shifted visual embeddings for this "
                    "backend, pipeline stage, or partial encoder result."
                )
            return False
        return True

    @torch.inference_mode()
    def _mtp_sync_kv(
        self,
        input_data,
        target_hidden,
        *,
        tail_seqs=(),
        tail_next_tokens=None,
        num_verify_rows: int = 0,
    ) -> None:
        """Replay the MTP head over a target batch to refresh its KV layer.

        The head reuses the batch's existing positions / ``slot_mapping`` /
        page tables, so the only thing rebuilt is the token stream it consumes:
        a global left shift, plus a per-row boundary fixup.

        * ``num_verify_rows`` leading rows are uniform MTP verify rows.  Their
          shift is exact inside the row; the value that lands on each row's
          LAST position is a don't-care because that position is at or past the
          step's acceptance point, and the next draft chain overwrites it
          before any attention reads it.
        * ``tail_seqs`` are the ordinary (prefill / decode) rows that follow.
          Their last position takes the next prompt token at a chunk boundary,
          or the token the target just sampled once the prompt is finished.
          ``tail_next_tokens`` may be a host list or a device tensor.

        The head's logits are discarded; the sole effect is its KV write.
        """
        if not self._mtp_kv_sync_active(input_data):
            return
        plan = input_data.forward_metadata_plan
        if plan is None:
            return
        ntok = int(plan.num_tokens)
        drafter = getattr(self, "_dspark_drafter", None)
        if drafter is not None:
            if ntok > 0:
                drafter.kv_sync(input_data, ntok)
            return
        if ntok <= 0 or ntok > self._mtp_staging.refresh_tokens.numel():
            return
        if target_hidden.shape[0] < ntok:
            return
        qsl_cpu = input_data.query_start_loc_cpu
        tail_seqs = list(tail_seqs)
        if tail_seqs:
            if qsl_cpu is None or qsl_cpu.shape[0] < num_verify_rows + len(tail_seqs) + 1:
                return
            if len(tail_seqs) > self._mtp_staging.capacity:
                return

        shifted = self._mtp_staging.refresh_tokens[:ntok]
        tokens = input_data.tokens[:ntok]
        if ntok > 1:
            shifted[:-1].copy_(tokens[1:])
        shifted[-1:].fill_(1)

        if tail_seqs:
            gpu_next = tail_next_tokens if torch.is_tensor(tail_next_tokens) else None
            host_next = None
            if gpu_next is None:
                host_next = (
                    list(tail_next_tokens) if tail_next_tokens is not None else []
                )
            patches = []
            gpu_pairs = []
            for j, seq in enumerate(tail_seqs):
                row = num_verify_rows + j
                last = int(qsl_cpu[row + 1]) - 1
                if not 0 <= last < ntok:
                    return
                end = seq.computed_token_num + seq.to_compute_token_num
                if end < seq.prompt_len:
                    # Chunk boundary: the next token is a known prompt token.
                    patches.append((last, int(seq.token_ids[end])))
                elif gpu_next is not None:
                    gpu_pairs.append((last, j))
                else:
                    patches.append((last, int(host_next[j])))
            self._mtp_staging.patch_shifted_tokens(
                shifted, patches, gpu_next, gpu_pairs
            )

        # A replayed CUDA graph leaves the plan's python-side attention object
        # empty; re-prepare it before this eager single-layer pass.
        self._prepare_attention_metadata(input_data)
        visual_inputs = self._mtp_shifted_visual_inputs(input_data)
        if visual_inputs is None:
            self.model.mtp.forward(input_data, target_hidden[:ntok], shifted)
        else:
            self.model.mtp.forward(
                input_data, target_hidden[:ntok], shifted, visual_inputs=visual_inputs
            )
        self._mtp_prefill_visual = {}

    def _mtp_shifted_visual_inputs(self, input_data):
        """Pack per-request visual patches into this batch's shifted layout."""
        chunks = getattr(self, "_mtp_prefill_visual", {})
        if not chunks:
            return None
        offsets, values = [], []
        for row, seq in enumerate(input_data.seqs):
            if seq.computed_prompt or getattr(seq, "mm_contents", None) is None:
                continue
            chunk = chunks.get(seq.seq_id)
            if chunk is None:
                continue
            start, end, indices, visual = chunk
            if (start, end) != (seq.computed_token_num, seq.seq_len):
                raise RuntimeError("MTP visual inputs do not match the scheduled prefill span")
            if indices.numel():
                offsets.append(indices + int(input_data.query_start_loc_cpu[row]))
                values.append(visual)
        if not offsets:
            return None
        indices = torch.cat(offsets)
        if input_data.tokens.is_cuda:
            indices = indices.pin_memory()
        return (indices.to(input_data.tokens.device, non_blocking=True),
                torch.cat(values))

    def _drafts_host(self, drafts, nd: int, kk: int):
        """Host-side ``[nd][kk]`` draft token ids, materializing on demand.

        The graph draft chain returns ``None`` and leaves its output on the GPU
        (``self._drafts_gpu``) so the hot path never syncs mid-step. Only the
        CPU-side fallbacks (eager verify) need the host copy; they pay the D2H
        here.
        """
        if drafts is not None:
            return drafts
        dg = getattr(self, "_drafts_gpu", None)
        if dg is None or nd == 0 or kk == 0:
            return [[] for _ in range(nd)]
        return dg[:nd, :kk].tolist()

    @torch.inference_mode()
    def _mtp_verify_target(
        self,
        decode_seqs,
        ctx_lens,
        x1_tokens,
        x1,
        drafts,
        nd: int,
        kk: int,
        extra_prefill_seqs,
        async_accept: bool,
        confidence_rows=(),
    ) -> MtpVerifyResult:
        """Verify a draft batch, optionally fused with a ragged prefill suffix."""
        graphs = self._verify_graphs_for_length(kk) if self._mtp_verify_graph else {}
        if (
            not extra_prefill_seqs
            and self._mtp_verify_graph
            and graphs
            and nd <= max(graphs)
        ):
            with torch.profiler.record_function("gllm::mtp_target_verify_graph"):
                graph_result = self._verify_forward_graph(
                    decode_seqs, ctx_lens, x1_tokens, drafts, nd, kk
                )
            if graph_result is not None:
                logits, _, hidden = graph_result
                # Verify capture includes ``_capture_verify_head_kv``.
                if confidence_rows:
                    bucket = min(b for b in graphs if b >= nd)
                    for row in confidence_rows:
                        row.execution_signature += ("verify_graph", bucket, nd * (1 + kk), 0)
                return MtpVerifyResult(logits, hidden, drafts, [])

        # A chained mixed batch keeps graph-produced drafts on the GPU. CPU
        # sequence mutations below establish shapes only; the materializer
        # overwrites their token/position/KV metadata from device state.
        mixed_gpu_prep = None
        drafts_gpu_for_mixed = getattr(self, "_drafts_gpu", None)
        if (
            extra_prefill_seqs
            and drafts is None
            and drafts_gpu_for_mixed is not None
            and self._mtp_gpu_prep is not None
            and self._mtp_gpu_prep._staged[0] == self._mtp_prep_epoch
        ):
            mixed_gpu_prep = self._mtp_gpu_prep
            drafts = [[0] * kk for _ in range(nd)]
        else:
            drafts = self._drafts_host(drafts, nd, kk)

        for i, seq in enumerate(decode_seqs):
            seq.computed_token_num = ctx_lens[i]
            seq.to_compute_token_num = 1 + kk
            seq.to_compute_tokens = [x1[i]] + drafts[i]
            seq._mtp_verify = True

        self.memory_manager.pre_allocate_page(decode_seqs, cacheable=False)
        verify_and_prefill = list(decode_seqs) + extra_prefill_seqs
        self.prepare_input(verify_and_prefill)
        if mixed_gpu_prep is not None:
            plan = self.input_data.forward_metadata_plan
            if plan is None:
                raise RuntimeError("mixed MTP forward has no metadata plan")
            plan = plan.with_gpu_patch(num_rows=nd, qlen=1 + kk)
            plan.materialize(
                self.input_data,
                mixed_gpu_prep.mixed_patch_materializer(
                    drafts_gpu=drafts_gpu_for_mixed
                ),
            )

        total_tokens = int(self.input_data.tokens_cpu.shape[0])
        all_hidden = None
        if (
            self._piecewise_runner is not None
            and self.input_data.embedding_size == total_tokens
            and all(seq.mm_contents is None for seq in verify_and_prefill)
            and self._piecewise_runner.can_run(total_tokens)
        ):
            self._prepare_attention_metadata(self.input_data)
            num_decode_tokens = sum(
                seq.to_compute_token_num
                for seq in self.input_data.seqs
                if seq.computed_prompt
            )
            self._fixup_vl_decode_embeddings(num_decode_tokens)
            mixed_embeddings = self.input_hidden_states[:total_tokens]
            with torch.profiler.record_function("gllm::mtp_target_mixed_piecewise"):
                all_hidden = self._piecewise_runner.run(
                    self.input_data, mixed_embeddings
                )
            if all_hidden is not None and confidence_rows:
                bucket = self._piecewise_runner.bucket_for(total_tokens)
                for row in confidence_rows:
                    row.execution_signature += (
                        "verify_piecewise", bucket, total_tokens, len(extra_prefill_seqs),
                    )
        if all_hidden is None:
            with torch.profiler.record_function("gllm::mtp_target_mixed_eager"):
                self.forward()
            all_hidden = self.output_hidden_states[:total_tokens]
            if confidence_rows:
                for row in confidence_rows:
                    row.execution_signature += (
                        "verify_eager", None, total_tokens, len(extra_prefill_seqs),
                    )

        num_verify_tokens = nd * (1 + kk)
        verify_hidden = all_hidden[:num_verify_tokens]
        prefill_tokens = []
        prefill_tokens_gpu = None
        new_state_seq_ids = ()
        new_state_context_lens = None
        new_state_tokens = None
        new_state_hidden = None

        if extra_prefill_seqs:
            num_extra = len(extra_prefill_seqs)
            last_rows = self._mtp_staging.mixed_last_rows[:num_extra]
            last_rows.copy_(
                self.input_data.query_start_loc[nd + 1 : nd + num_extra + 1]
            )
            last_rows.sub_(1)
            prefill_hidden = all_hidden.index_select(0, last_rows)

            # Project only verify rows and each prefill's final row. Projecting
            # every prompt token can otherwise allocate several GiB of logits.
            selected_hidden = torch.cat((verify_hidden, prefill_hidden), dim=0)
            selected_logits = self.model.logits_from_hidden(selected_hidden)
            verify_logits = selected_logits[:num_verify_tokens]
            prefill_logits = selected_logits[num_verify_tokens:]

            self.input_data.seqs = extra_prefill_seqs
            mixed_greedy = all(
                seq.top_k == 1 and seq.repetition_penalty == 1.0
                for seq in extra_prefill_seqs
            )
            if mixed_greedy:
                self.input_data.needs_repetition_penalty = False
            else:
                self.input_data.prepare_sample()
            prefill_tokens_gpu = self.sampler.forward_gpu(
                prefill_logits, self.input_data
            )
            if get_tp_size() > 1:
                self._mtp_bcast_tp(prefill_tokens_gpu)
            self.sampler.stage_structured_feedback(
                prefill_tokens_gpu, extra_prefill_seqs,
                stream=self.copy_stream if async_accept else None,
            )

            completed = [
                i
                for i, seq in enumerate(extra_prefill_seqs)
                if seq.computed_token_num + seq.to_compute_token_num
                >= seq.prompt_len
            ]
            if async_accept:
                if completed:
                    new_state_seq_ids = tuple(
                        extra_prefill_seqs[i].seq_id for i in completed
                    )
                    completed_contexts = [
                        extra_prefill_seqs[i].computed_token_num
                        + extra_prefill_seqs[i].to_compute_token_num
                        for i in completed
                    ]
                    completed_gpu, new_state_context_lens = (
                        self._mtp_staging.stage_completed_prefills(
                            completed, completed_contexts
                        )
                    )
                    new_state_tokens = prefill_tokens_gpu.index_select(
                        0, completed_gpu
                    )
                    new_state_hidden = prefill_hidden.index_select(0, completed_gpu)
            else:
                prefill_tokens = prefill_tokens_gpu.cpu().tolist()
                # A completed prompt's final hidden predicts its sampled token;
                # keep it as that request's draft seed.
                for i in completed:
                    seq = extra_prefill_seqs[i]
                    self._mtp_relay[seq.seq_id] = (
                        seq.computed_token_num + seq.to_compute_token_num,
                        prefill_hidden[i],
                    )
        else:
            verify_logits = self.model.logits_from_hidden(verify_hidden)

        # Sampling above temporarily narrows ``input_data.seqs`` to prefill
        # rows. Restore the real mixed layout for the head KV replay.
        self.input_data.seqs = verify_and_prefill
        with torch.profiler.record_function("gllm::mtp_head_kv_sync"):
            self._mtp_sync_kv(
                self.input_data,
                all_hidden,
                tail_seqs=extra_prefill_seqs,
                tail_next_tokens=prefill_tokens_gpu,
                num_verify_rows=nd,
            )

        return MtpVerifyResult(
            logits=verify_logits,
            hidden=verify_hidden,
            drafts=drafts,
            prefill_tokens=prefill_tokens,
            prefill_tokens_gpu=prefill_tokens_gpu,
            new_state_seq_ids=new_state_seq_ids,
            new_state_context_lens=new_state_context_lens,
            new_state_tokens=new_state_tokens,
            new_state_hidden=new_state_hidden,
        )

    @torch.inference_mode()
    def _mtp_decode(
        self,
        hidden: torch.Tensor,
        x1_tokens: list,
        extra_prefill_seqs=None,
        *,
        verify_length=None,
    ):
        """MTP speculative decode, optionally sharing verify with prefill.

        ``x1`` is each request's single uncached token, ``token_ids[-1]``,
        exactly as in ordinary decode. Returns one emitted-token list per seq:
        the accepted draft prefix plus the target's bonus token (1..k+1
        tokens). The bonus is committed immediately and becomes the next
        step's uncached ``token_ids[-1]``; the relay keeps only the hidden
        state that predicted it, so any later step -- speculative or not --
        consumes it exactly once.

        Correctness model (greedy): with a greedy target and greedy draft, the
        accepted tokens are exactly the tokens the target would have produced
        one-at-a-time, so committing them is identical to non-speculative greedy
        decoding. KV for committed tokens is written by the verify forward into
        the seqs' real slots; rejected-tail slots are simply overwritten next
        step (seq length only advances by the accepted count).
        """
        # The optional prefix is an internal synchronous primitive, not a
        # policy switch. Only the explicit Graph owner may opt into captured
        # Target shapes. K still sizes Draft/resources; Verify/accept use L.
        # Reject unsupported layouts before allocation, RNG or request changes.
        if verify_length is not None and not getattr(self, "_dspark_verify_async_prefix", False):
            graph_prefix = getattr(self, "_dspark_verify_graph_prefix", False)
            observed_sync = (
                getattr(self, "_dspark_confidence_sync_prefix", False)
                and getattr(self, "_dspark_confidence_observer", None) is not None
            )
            if (
                type(verify_length) is not int
                or not 1 <= verify_length <= self.speculative_num_draft_tokens
            ):
                raise ValueError("Eager DSpark verify prefix must be in [1, K]")
            if (
                getattr(self, "_dspark_drafter", None) is None
                or (self._mtp_async_publish and not observed_sync) or torch.is_tensor(x1_tokens)
                or extra_prefill_seqs
                or self.config.overlap_scheduling
                or (not self.config.disable_cuda_graph and not graph_prefix)
                or self.config.piecewise_cuda_graph is not False
                or (getattr(self, "_mtp_verify_graph", False) and not graph_prefix)
                or getattr(self, "_piecewise_runner", None) is not None
                or ((getattr(self, "_dspark_draft_graphs", None)
                     or getattr(self, "_dspark_sampled_graphs", None)) and not (
                         graph_prefix and getattr(getattr(
                             self, "_dspark_verify_graph_config", None), "draft_graph", False)
                     ))
                or (getattr(self, "_dspark_confidence_observer", None) is not None
                    and not observed_sync)
                or any(getattr(s, "structured_output", None) is not None
                       for s in self.input_data.seqs[:self.input_data.num_decodes])
            ):
                raise ValueError("verify prefix requires synchronous DSpark Eager")
        extra_prefill_seqs = list(extra_prefill_seqs or ())
        nd = self.input_data.num_decodes
        k = self.speculative_num_draft_tokens
        mtp = self.model.mtp
        decode_seqs = self.input_data.seqs[:nd]
        observer = getattr(self, "_dspark_confidence_observer", None)
        async_confidence = (
            observer is not None and self._mtp_async_publish
            and getattr(self, "_dspark_confidence_startup_frozen", False)
        )
        if observer is not None:
            if async_confidence:
                observer.check_async_runner(
                    self, decode_seqs, gpu_anchor=torch.is_tensor(x1_tokens)
                )
            else:
                observer.check_runner(
                    self, mixed=bool(extra_prefill_seqs), gpu_anchor=torch.is_tensor(x1_tokens)
                )
        dev = hidden.device
        # ``hidden`` is a view into the persistent output_hidden_states buffer;
        # clone so subsequent forwards (draft/verify) can't mutate it underfoot.
        seed_hidden = self._mtp_staging.seed_hidden[:nd]
        seed_hidden.copy_(hidden[:nd])
        hidden = seed_hidden

        x1_is_gpu = torch.is_tensor(x1_tokens)
        if x1_is_gpu:
            x1_gpu = x1_tokens[:nd].to(device=dev, dtype=torch.int64)
            # GenerationSequence mutations below exist only to reserve pages and provide
            # fallback shapes.  The graph fast path consumes x1 directly from
            # ``x1_gpu`` through MtpGpuPrep, so no D2H is needed here.
            x1 = [0] * nd
        else:
            x1 = [int(x1_tokens[i]) for i in range(nd)]
            self._mtp_staging.x1_host_np[:nd] = x1
            x1_gpu = self._mtp_staging.x1_gpu[:nd]
            x1_gpu.copy_(self._mtp_staging.x1_host[:nd], non_blocking=True)
        # x1 is already TP-synchronized by ``step_once`` (it broadcasts the
        # sampled x1 from TP-rank-0 before calling this method whenever sampling
        # is active), so no broadcast here. Runtime dispatch: if ANY seq in the
        # batch samples take the lossless rejection path. Match ordinary
        # sampling's all-greedy predicate before temperature scaling: BF16
        # scaling can round distinct logits to a tie. No env flag.
        _rej_active = self._mtp_can_sample and any(
            s.temperature != 0 and s.top_k != 1 for s in decode_seqs
        )
        self._mtp_sampling_seen |= _rej_active
        # Greedy and sampled batches share the same GPU completion contract.  The
        # completion carries variable-width decode commits followed by the
        # one-token prefill samples, while freshly completed prefills are also
        # appended to the live request-id keyed relay state.
        _async_accept = self._mtp_async_publish
        # Preserve the scheduler-owned sequence view while draft/verify uses
        # compact ``to_compute_tokens`` suffixes. ``token_ids`` itself remains
        # untouched: copying every request's full context each step made host
        # preparation slower as generation progressed.
        orig_tokens = [s.token_ids for s in decode_seqs]
        # Cached context per seq: everything before the uncached x1. Under
        # overlap these lengths include optimistic placeholders and therefore
        # bound the device-side context from above.
        ctx_lens = [len(tokens) - 1 for tokens in orig_tokens]
        orig_ctn = [s.computed_token_num for s in decode_seqs]
        orig_tctn = [s.to_compute_token_num for s in decode_seqs]
        orig_compute_tokens = [s.to_compute_tokens for s in decode_seqs]
        self._mtp_penalties = SpeculativeRepetitionPenalty.prepare(self.memory_manager, decode_seqs)
        self._mtp_prep_epoch += 1
        # Pre-allocate the KV pages for the WHOLE speculative window once: the
        # draft chain writes tokens at ctx .. ctx+k-1 and the verify forward at
        # ctx .. ctx+k, so the verify shape's allocation covers both phases.
        # Doing it here (instead of once per phase) also freezes every seq's page
        # table for the rest of the step, which is what lets the GPU-native prep
        # stage the page tables a single time (see ``_mtp_gpu_prep_batch``).
        self.memory_manager.pre_allocate_page_for_lengths(
            decode_seqs, [ctx + 1 + k for ctx in ctx_lens]
        )

        # --- Hybrid GDN recurrent-state: block-table column commit ---
        # The verify forward (GDN ``_forward_mtp_verify``) wrote each of the
        # ``1+k`` verify tokens' post-state into that column of every seq's SSM
        # block table (column 0 held the committed pre-x1 state on entry). After
        # the accept step decides how many drafts each seq kept (``na``), the
        # exact post-acceptance state (after ``1+na`` committed tokens) sits at
        # column ``na``. We promote it to column 0 so the plain decode /
        # snapshot paths keep reading column 0. Pure-attention models (DeepSeek
        # MTP) have no SSM segment and skip this.
        _ssm_seg = getattr(self.memory_manager, "ssm_segment", None)
        _has_gdn = _ssm_seg is not None and all(
            s.ssm_block_table is not None for s in decode_seqs
        )
        # A target bonus is not a verify INPUT, so it has no KV/GDN state yet:
        # it is emitted as the seq's new uncached last token. Its draft seed is
        # the target hidden at the accepted verify row, and the recurrent state
        # *before* the bonus is the checkpoint in column ``na``, which the
        # accept path below promotes to column zero. Whatever step runs next
        # (verify or plain decode) consumes the bonus exactly once.

        def restore():
            # NOTE: deliberately do NOT restore page_table. The verify forward
            # wrote each committed token's KV into the pages allocated during
            # verify; the scheduler will commit ``m`` tokens and must keep those
            # exact pages so the next decode step reads valid KV. Restoring the
            # page_table here would orphan the verify pages and let the scheduler
            # hand out different physical slots (garbage KV) -> divergence.
            for i, s in enumerate(decode_seqs):
                # Restore the scheduler-owned view; token_ids was never mutated.
                s.token_ids = orig_tokens[i]
                s.computed_token_num = orig_ctn[i]
                s.to_compute_token_num = orig_tctn[i]
                s.to_compute_tokens = orig_compute_tokens[i]
                s._mtp_verify = False

        # --- 1. Draft k tokens per seq by looping the MTP head. ---
        # Two paths: a CUDA-graph replay path (``_mtp_draft_graph``) that captures
        # one draft-step graph per decode bucket and replays it k times with
        # in-place GPU buffer advance (no per-step Python / H2D / .item()); and an
        # eager fallback. Only the eager fallback materializes CPU drafts.
        # ``_rej_active`` (computed above for the x1 broadcast) also selects the
        # sampling draft chain, which keeps the per-step draft dist ``q``.
        _use_rej = _rej_active
        q_dists = None
        # Choose the proposal q representation once. Target p is always full
        # vocabulary and is independent of this sparse/dense draft choice.
        _sparse = _rej_active and self._mtp_sparse_eligible(decode_seqs)
        confidence_rows = confidence_out = None
        confidence_positions = None
        if async_confidence:
            confidence_out = self._dspark_confidence_scratch[:nd]
            confidence_positions = self._dspark_confidence_positions[:nd]
        elif observer is not None:
            confidence_rows = observer.begin(
                decode_seqs, ctx_lens, x1, k, sampled=_use_rej, sparse=_sparse
            )
            confidence_out = torch.empty(
                (nd, k), device=dev,
                dtype=self._dspark_drafter.draft.confidence_head.proj.weight.dtype,
            )
        # One TP-synced generator per MTP step, used by BOTH the eager sampled
        # draft chain (if taken) AND the accept-step residual/bonus draws below.
        # (The graph draft path uses the default CUDA generator internally and
        # broadcasts its tokens, so it doesn't consume ``gen``.)
        gen = self._mtp_rng_step(dev) if _use_rej else None
        # Both graph chains fill the GPU stash; eager fallbacks return lists.
        self._drafts_gpu = None
        with torch.profiler.record_function("gllm::mtp_draft_chain"):
            if getattr(self, "_dspark_drafter", None) is not None:
                drafts = None
                if async_confidence:
                    # Reserve history availability at the actual Draft launch.
                    # The executed draft/verify paths fill the signature below;
                    # no CPU acceptance read or extra drain is needed.
                    confidence_rows = observer.begin_async(
                        decode_seqs, k, sampled=_use_rej, sparse=_sparse,
                        execution_signature=("pending_draft",),
                        **({} if verify_length is None else {"verify_length": verify_length}),
                    )
                try:
                    proposed = self._dspark_propose(
                        decode_seqs, ctx_lens, x1_tokens, x1_gpu, x1_is_gpu,
                        sampled=_use_rej, sparse=_sparse,
                        **({"confidence_out": confidence_out} if observer is not None else {}),
                        **({"confidence_positions": confidence_positions,
                            "confidence_rows": confidence_rows} if async_confidence else {}),
                    )
                except BaseException:
                    if async_confidence:
                        observer.discard_async_rows(confidence_rows)
                    if async_confidence or verify_length is not None:
                        restore()
                    raise
                if _use_rej:
                    self._drafts_gpu, q_dists = proposed
                else:
                    self._drafts_gpu = proposed
            elif _use_rej:
                # Sampling draft chain: prefer the captured Gumbel-max graph
                # (draft forward + sampling in-graph, token broadcast between
                # replays); fall back to eager when graphs are off or the batch
                # exceeds the max bucket. Both draw from q and keep the per-step
                # q dist for accept.
                _sg = (
                    self._draft_size_to_graph_sampled_sparse
                    if _sparse
                    else self._draft_size_to_graph_sampled
                )
                if self._mtp_draft_graph and _sg and nd <= max(_sg.keys()):
                    drafts, q_dists = self._draft_chain_graph(
                        decode_seqs,
                        ctx_lens,
                        x1_tokens,
                        hidden,
                        k,
                        nd,
                        sampled=True,
                        sparse=_sparse,
                    )
                else:
                    drafts, q_dists = self._draft_chain_eager(
                        decode_seqs,
                        ctx_lens,
                        x1,
                        hidden,
                        k,
                        nd,
                        gen=gen,
                        sparse=_sparse,
                    )
            elif (
                self._mtp_draft_graph
                and self.capture_sizes
                and nd <= max(self.capture_sizes)
            ):
                drafts = self._draft_chain_graph(
                    decode_seqs, ctx_lens, x1_tokens, hidden, k, nd
                )
            else:
                drafts = self._draft_chain_eager(
                    decode_seqs, ctx_lens, x1, hidden, k, nd
                )
        restore()

        # Observation transports all K proposals through the startup-owned ring,
        # while Target/acceptance below consume only L. No extra buffer or copy.
        confidence_proposals = self._drafts_gpu if async_confidence else None

        # Preserve the proposal distribution actually used for all K draws.
        # Views select positions, never vocabulary IDs or a newly normalized q.
        # Discarded suffix draws still consume RNG; acceptance draws use only L.
        if verify_length is not None:
            if self._drafts_gpu is not None:
                self._drafts_gpu = self._drafts_gpu[:, :verify_length]
            if drafts is not None:
                drafts = [row[:verify_length] for row in drafts]
            if q_dists is not None:
                q_dists = MtpQDist(
                    **{name: (None if value is None else value[:, :verify_length])
                       for name, value in (
                           ("dense", q_dists.dense), ("vals", q_dists.vals),
                           ("idx", q_dists.idx), ("drawn", q_dists.drawn),
                       )}
                )

        # --- 2. Verify: one base forward over [x1, d1..dk] per seq. ---
        kk = (k if drafts is None else len(drafts[0])) if nd else 0
        if verify_length is not None:
            kk = verify_length
        structured_inputs = None
        if any(getattr(s, "structured_output", None) is not None for s in decode_seqs):
            dg = self._drafts_gpu
            if dg is None:
                dg = torch.tensor(drafts, dtype=torch.int64, device=dev)
            contexts = (self._mtp_async_state.context_lens[:nd] if x1_is_gpu else
                        torch.tensor(ctx_lens, dtype=torch.int64, device=dev))
            structured_inputs = self.sampler._structured.stage_speculative_inputs(
                contexts, x1_gpu, dg, stream=getattr(self, "copy_stream", None)
            )
        try:
            verify = self._mtp_verify_target(
                decode_seqs=decode_seqs,
                ctx_lens=ctx_lens,
                x1_tokens=x1_tokens,
                x1=x1,
                drafts=drafts,
                nd=nd,
                kk=kk,
                extra_prefill_seqs=extra_prefill_seqs,
                async_accept=_async_accept,
                **({"confidence_rows": confidence_rows} if async_confidence else {}),
            )
        except BaseException:
            if async_confidence:
                observer.discard_async_rows(confidence_rows)
            if async_confidence or verify_length is not None:
                restore()
            raise
        if async_confidence and any(
            len(row.execution_signature) != 9
            or row.execution_signature[0] not in ("draft_graph", "draft_eager")
            or row.execution_signature[5] not in (
                "verify_graph", "verify_piecewise", "verify_eager",
            )
            for row in confidence_rows
        ):
            observer.discard_async_rows(confidence_rows)
            restore()
            raise RuntimeError("confidence completion is missing its actual execution path")
        v_logits = verify.logits
        v_hidden = verify.hidden
        drafts = verify.drafts
        prefill_tokens = verify.prefill_tokens
        prefill_tokens_gpu = verify.prefill_tokens_gpu
        new_state_seq_ids = verify.new_state_seq_ids
        new_state_context_lens = verify.new_state_context_lens
        new_state_tokens = verify.new_state_tokens
        new_state_hidden = verify.new_state_hidden

        penalty_candidates = None
        if self._mtp_penalties is not None:
            dg = self._drafts_gpu
            if dg is None:
                dg = torch.tensor(drafts, dtype=torch.int64, device=dev)
            penalty_candidates = torch.cat((x1_gpu[:, None], dg), dim=1)
            self._mtp_penalties.verify(v_logits, penalty_candidates)

        structured_active = []
        if structured_inputs is not None:
            # Verify is already enqueued. Wait only for the earlier candidate
            # copy and predecessor acceptance, then build masks while it runs.
            with torch.profiler.record_function("gllm::mtp_grammar_ready"):
                host, ready = structured_inputs
                if ready is not None:
                    ready.synchronize()
                rows = host.tolist()
                structured_active = self.sampler._structured.mask_speculative(
                    v_logits, decode_seqs,
                    None if x1_is_gpu else [t[:-1] for t in orig_tokens],
                    [row[1:] for row in rows], positions=[row[0] for row in rows],
                )

        # Target p follows ordinary sampling; proposal q records the actual
        # draft distribution and may have a smaller or different support.
        # Small-k p uses original masses and full tie support. Large/unbounded
        # k retains the dense transform; route from host request parameters.
        p_dense = None
        target_capacity = None
        if _use_rej:
            target_has_greedy = any(s.temperature == 0 or s.top_k == 1 for s in decode_seqs)
            target_capacity = self._mtp_target_capacity(decode_seqs)
            num_v = nd * (1 + kk)
            # Match Sampler._get_sampling_flags for this logical verify batch.
            # Resolve on host once: chunking must not change a row's transform.
            target_need_temperature = any(
                s.temperature > 1e-5 and abs(s.temperature - 1.0) > 1e-5
                for s in decode_seqs
            )
            temps, top_ks, top_ps = self._mtp_sample_params(decode_seqs, dev, target=True)
            rep = 1 + kk
            p_dense = (
                v_logits[:num_v], temps.repeat_interleave(rep, dim=0),
                top_ks.repeat_interleave(rep), top_ps.repeat_interleave(rep),
            )

        # --- 3. Greedy accept per seq. ---
        # Verify inputs per seq are [x1, d1..dk] at positions start..start+k.
        # v_pred[start+p] = target's greedy token AFTER consuming input p. So the
        # target's token following x1 is v_pred[start+0]; accept d_{p+1} iff it
        # equals v_pred[start+p]. Commit x1 always; append accepted drafts; the
        # bonus token is the target prediction at the first rejection (or after
        # the last accepted draft).
        # Emit the longest prefix of drafts the target agrees with, followed by
        # the target's bonus/corrected token. x1 was emitted by the step that
        # sampled it. Every accepted draft was a verify INPUT, so its KV and GDN
        # state are valid; the bonus is the new uncached ``token_ids[-1]``.
        # Size to ``nd`` (the real decode seqs captured at entry). The graph path
        # leaves ``self.input_data.seqs`` holding bucket-padded seqs, so it is no
        # longer a reliable count here -- use ``nd`` directly. This batch is pure
        # decode/verify (no real non-decode seqs), so there is no tail to fill.
        results = [None] * nd
        n_accepted = [0] * nd  # accepted DRAFT tokens per seq (excludes x1)
        new_relay = {}

        if _use_rej:
            # --- 3b. Rejection-sampling accept (distribution-lossless). ---
            # x1 is an already-emitted target sample. For each draft d_p ~ q,
            # accept with prob min(1, p/q);
            # on reject, resample the position from the residual (p-q)+ and stop;
            # if all accepted, sample a bonus from p at the last position.
            #
            # The bonus is emitted with the accepted drafts and becomes the next
            # step's uncached x1. ``bonus_hidden`` is the verify hidden at the
            # last-accepted position (start+na), exactly the state the bonus was
            # sampled from, so it correctly seeds the next draft.
            # Fully vectorized on the GPU. The previous per-seq python loop read
            # ``float(q_dists[i,p,d])`` / ``float(px_all[start+p,d])`` -- each of
            # those is a device-scalar sync, up to ``2*nd*kk`` (384 at nd=64) per
            # step -- and then ran one ``torch.multinomial`` + ``.item()`` per
            # sequence. That accept phase measured 20.5 ms of a 34.6 ms sampling
            # step. Here every decision is a batched tensor op and the host learns
            # the outcome through ONE packed D2H at the end.
            qlen = 1 + kk
            seq_ar = self._mtp_staging.row_idx[:nd]
            if kk > 0:
                dg = getattr(self, "_drafts_gpu", None)
                if dg is not None and tuple(dg.shape) == (nd, kk):
                    d_gpu = dg.to(torch.int64)
                else:
                    d_gpu = torch.tensor(drafts, device=dev, dtype=torch.int64)
                q_d = self._mtp_q_drawn(q_dists, d_gpu)
                # Constructing p consumes no RNG; preserve acceptance draw order.
                u = torch.rand((nd, kk), generator=gen, device=dev)
                na_gpu, p_row = self._mtp_target_accept(
                    *p_dense, d_gpu, q_d, u,
                    need_temperature=target_need_temperature, capacity=target_capacity,
                    has_greedy=target_has_greedy,
                )
            else:
                d_gpu = None
                empty = torch.empty((nd, 0), device=dev)
                na_gpu, p_row = self._mtp_target_accept(
                    *p_dense, empty.long(), empty, empty,
                    need_temperature=target_need_temperature, capacity=target_capacity,
                    has_greedy=target_has_greedy,
                )
            na_l = na_gpu.to(torch.long)
            # q stays the actual proposal distribution, aligned by global ID.
            q_at_p = (self._mtp_q_row(q_dists, na_l.clamp(max=kk-1), p_row.shape[-1])
                      if kk > 0 else None)
            resid = self._mtp_target_residual(p_row, q_at_p, na_gpu == kk)
            bonus_gpu = torch.multinomial(resid, 1, generator=gen).squeeze(1)
            # Rank zero's acceptance must win BEFORE gathering hidden state,
            # committing penalties or publishing the next GPU relay. Use the
            # model TP communicator so collectives retain forward-stream order.
            if get_tp_size() > 1:
                decisions = torch.stack((na_gpu, bonus_gpu))
                self._mtp_bcast_tp(decisions)
                na_gpu, bonus_gpu = decisions.unbind(0)
                na_l = na_gpu.to(torch.long)
            drafts_gpu = d_gpu
            next_bonus = bonus_gpu
            bonus_hidden_all = v_hidden.index_select(0, seq_ar * qlen + na_l)
        else:
            # --- 3. Greedy accept per seq (vectorized on GPU). ---
            # Verify inputs per seq are [x1, d1..dk] at positions start..start+k.
            # v_pred[start+p] = target's greedy token AFTER consuming input p, so
            # accept d_{p+1} iff it equals v_pred[start+p]; the accepted count is
            # the length of the leading all-match prefix. ``v_pred`` is a GPU
            # tensor ``[nd*qlen]`` (qlen == 1+kk, uniform); compute ``n_accepted``
            # on-device and D2H only the tiny ``[nd]`` results (+ ``[nd]`` fused
            # bonus tokens), instead of the old blocking ``[nd*qlen]`` v_pred D2H.
            # ``results`` is rebuilt on the host from the already-known ``x1`` /
            # ``drafts`` lists sliced to ``n_accepted`` -- no full v_pred needed.
            qlen = 1 + kk
            # Greedy target: one argmax over the verify logits (the rejection
            # branch instead transforms the same logits into ``p``).
            vp = v_logits[: nd * qlen].argmax(dim=-1).view(nd, qlen)
            seq_ar = self._mtp_staging.row_idx[:nd]
            if kk > 0:
                # Prefer the GPU draft tensor threaded from the draft chain (the
                # graph chain never materializes the drafts on the host at all).
                # Fall back to a one-shot H2D only when a host-side chain ran.
                dg = getattr(self, "_drafts_gpu", None)
                if dg is not None and tuple(dg.shape) == (nd, kk):
                    drafts_gpu = dg.to(vp.dtype)
                else:
                    drafts_gpu = torch.tensor(drafts, device=dev, dtype=vp.dtype)
                match = vp[:, :kk] == drafts_gpu  # [nd,kk] bool
                # cumprod over the bool prefix: 1 until the first mismatch, 0 after
                # -> sum = length of the leading all-accept prefix.
                na_gpu = torch.cumprod(match.to(torch.int32), dim=1).sum(dim=1)  # [nd]
            else:
                drafts_gpu = None
                na_gpu = torch.zeros(nd, device=dev, dtype=torch.int32)
            na_l = na_gpu.to(torch.long)
            # Batch-gather every seq's bonus hidden in ONE op (verify row
            # ``i*qlen + na``) instead of nd separate per-seq ``.clone()``s.
            bonus_rows = seq_ar * qlen + na_l
            bonus_hidden_all = v_hidden.index_select(0, bonus_rows)  # [nd, H]
            next_bonus = vp[seq_ar, na_l]

        if _async_accept:
            if self._mtp_penalties is not None:
                self._mtp_penalties.commit(penalty_candidates, na_gpu)
            state = self._mtp_async_state
            seq_ids = tuple(s.seq_id for s in decode_seqs)
            if state is None:
                state = MtpAsyncBatchState(
                    max_batch_size=self.max_running_seqs,
                    k=kk,
                    hidden_size=bonus_hidden_all.shape[-1],
                    hidden_dtype=bonus_hidden_all.dtype,
                    device=dev,
                )
                self._mtp_async_state = state
            if not state.matches(seq_ids):
                if any(state._busy):
                    raise RuntimeError(
                        "MTP async cohort changed before pending completion was collected"
                    )
                self._mtp_staging.install_ctx_host_np[:nd] = [
                    ctx for ctx in ctx_lens
                ]
                state.install(
                    seq_ids,
                    self._mtp_staging.install_ctx_host[:nd],
                    x1_gpu,
                    hidden,
                )
            try:
                with torch.profiler.record_function("gllm::mtp_accept_publish"):
                    completion = state.publish(
                        current_x1=x1_gpu,
                        drafts=(
                            confidence_proposals if async_confidence else (
                                drafts_gpu
                                if drafts_gpu is not None
                                else torch.empty((nd, 0), dtype=torch.int64, device=dev)
                            )
                        ),
                        num_accepted_drafts=na_gpu,
                        next_bonus=next_bonus,
                        next_hidden=bonus_hidden_all,
                        producer_stream=torch.cuda.current_stream(),
                        extra_tokens=prefill_tokens_gpu,
                        extra_seq_ids=tuple(s.seq_id for s in extra_prefill_seqs),
                        new_state_seq_ids=new_state_seq_ids,
                        new_state_context_lens=new_state_context_lens,
                        new_state_tokens=new_state_tokens,
                        new_state_hidden=new_state_hidden,
                        **({
                            "confidence_logits": confidence_out,
                            "confidence_positions": confidence_positions,
                            "confidence_rows": confidence_rows,
                        } if async_confidence else {}),
                    )
            except BaseException:
                if async_confidence:
                    observer.discard_async_rows(confidence_rows)
                    restore()
                raise
            # All speculative GenerationSequence mutations are host bookkeeping only;
            # restore them now.  The completion event orders the later CPU
            # finalize after verify/accept and the D2H record.
            try:
                if structured_active:
                    self.sampler._structured.record_speculative(structured_active, completion)
            except BaseException:
                if async_confidence:
                    completion.discard_confidence()
                    restore()
                raise
            restore()
            return completion

        # Synchronous fallback: ONE D2H per step carries everything the
        # host still needs.  This must stay after the async early return;
        # doing it before that branch silently serialized overlap MTP.
        #   row 0        : n_accepted
        #   row 1        : the bonus token
        #   rows 2..2+kk : the draft token grid (transposed)
        rows = [na_gpu.to(torch.int64)]
        rows.append(next_bonus.to(torch.int64))
        if drafts_gpu is not None:
            rows.extend(drafts_gpu.to(torch.int64).t())
        packed_cpu = torch.stack(rows).cpu()  # [2+kk, nd]
        na_cpu = packed_cpu[0].tolist()
        bonus_cpu2 = packed_cpu[1].tolist()
        drafts_cpu = packed_cpu[2:].t().tolist() if drafts_gpu is not None else None
        for i, s in enumerate(decode_seqs):
            na = na_cpu[i]
            n_accepted[i] = na
            accepted = drafts_cpu[i][:na] if na else []
            results[i] = accepted + [bonus_cpu2[i]]
            # The bonus sits at position ctx + 1 + na. Its predecessor's hidden
            # (row i of the batched gather) seeds the next draft.
            new_relay[s.seq_id] = (ctx_lens[i] + 1 + na, bonus_hidden_all[i])

        if self._mtp_penalties is not None:
            self._mtp_penalties.commit(penalty_candidates, na_gpu)
        self._record_mtp_metrics(nd, kk, n_accepted)
        if structured_active:
            # Grammar history holds consumed tokens; the bonus stays pending
            # like any freshly sampled, not yet consumed token.
            self.sampler._structured.commit_speculative(
                structured_active,
                [[x1[i]] + results[i][:-1] for i in range(nd)],
                [results[i][-1] for i in range(nd)],
            )

        # Rows absent from this batch keep their entries: each entry names the
        # context it belongs to, so a stale one can never be mistaken for a hit.
        self._mtp_relay.update(new_relay)

        # --- Hybrid GDN recurrent-state: commit the accepted column to col 0 ---
        # The verify forward wrote token t's post-state into block-table column
        # t. Each seq consumed ``1+na`` tokens, so the post-acceptance state is
        # already sitting in the block at column ``na``. Rather than COPY that
        # block's 18.6MB (all 18 layers) into column 0 -- pure memory-bandwidth
        # cost, ~2.2ms at nd=64 -- we just SWAP the two block-table entries: the
        # physical block holding the committed state becomes column 0, and the
        # old column-0 block moves to column ``na`` where it's overwritten as
        # scratch by the next verify. O(1) per seq, zero data movement. The next
        # step rebuilds ``ssm_block_table_2d`` / ``recurrent_state_slot`` from the
        # (now-permuted) list, so decode/snapshot read the committed state from
        # column 0 as before. na==0 -> committed state already at column 0.
        if _has_gdn:
            for i in range(nd):
                na = n_accepted[i]
                if na > 0:
                    bt = decode_seqs[i].ssm_block_table
                    bt[0], bt[na] = bt[na], bt[0]
                    # Keep the scalar slot mirror consistent with column 0 (read
                    # by the plain decode path + prefix-cache snapshot capture).
                    decode_seqs[i].recurrent_state_slot = bt[0]
                # Reset the persisted resume column: committed state is now at
                # column 0, so next step's num_accepted is neutral (1).
                decode_seqs[i].ssm_num_accepted = 1

        restore()
        if observer is not None:
            # Eager acceptance is already synchronized. Keep scores separate
            # from the integer completion; never move this read into overlap.
            observer.complete(
                confidence_rows, confidence_out.cpu().tolist(),
                na_cpu, drafts_cpu, bonus_cpu2,
            )
        return results + prefill_tokens

    def _dspark_verify_graph_mode(self, seqs):
        """Identify the actual full-K Draft route for Graph cost isolation.

        Greedy/sparse captured Draft outputs alias startup Confidence scratch.
        Dense proposal sampling still runs eagerly. Captured buffers stay
        K-wide even when Target verifies a shorter prefix.
        """
        config = getattr(self, "_dspark_verify_graph_config", None)
        if config is None or not self._dspark_verify_graph_configuration().draft_graph:
            return "graph"
        return self._dspark_check_draft_graph_buffers(seqs)

    def _dspark_check_draft_graph_buffers(self, seqs):
        """Validate the actual optional Draft replay using host metadata only."""
        if getattr(self, "_mtp_gpu_prep", None) is None or not self._mtp_gpu_prep_on:
            raise ValueError("Draft Graph policy lost its GPU preparation")
        sampled = self._mtp_can_sample and any(
            seq.temperature != 0 and seq.top_k != 1 for seq in seqs)
        if sampled and not self._mtp_sparse_eligible(seqs):
            return "graph"  # existing dense-q eager fallback, not a Draft graph
        graphs = getattr(self, "_dspark_sampled_graphs" if sampled else "_dspark_draft_graphs", {})
        n, k = len(seqs), self.speculative_num_draft_tokens
        bucket = min((b for b in graphs if b >= n), default=None)
        target_bucket = min((b for b in self._verify_graphs_for_length(k) if b >= n), default=None)
        scores = getattr(self, "_dspark_sampled_confidence_out" if sampled
                         else "_dspark_draft_confidence_out", None)
        scratch = getattr(self, "_dspark_confidence_scratch", None)
        if (
            bucket is None or bucket != target_bucket or scores is None or scratch is None
            or scores.ndim != 2 or scores.shape[0] < bucket or scores.shape[1] != k
            or scores.dtype != scratch.dtype or scores.device != scratch.device
            or scores.data_ptr() != scratch.data_ptr()
        ):
            raise ValueError("Draft Graph confidence/bucket must match frozen K storage")
        return "graph_draft"

    def _check_dspark_graph_prefix(self, seqs, verify_length, *, observed):
        """Validate a settled synchronous Graph owner before any Draft work.

        Observed prefixes additionally require the startup-frozen sink and
        length set. Existing completion transport owns all optional copies;
        this guard never reads device values or changes request state.
        """
        seqs = tuple(seqs)
        state = getattr(self, "_mtp_async_state", None)
        config = getattr(self, "_dspark_verify_graph_config", None)
        draft_graph = observed and config is not None and config.draft_graph
        if (
            type(verify_length) is not int
            or verify_length not in {1, min(3, self.speculative_num_draft_tokens),
                                     self.speculative_num_draft_tokens}
            or not getattr(self, "dspark_enabled", False) or not self.mtp_enabled
            or getattr(self, "_dspark_drafter", None) is None
            or self.config.overlap_scheduling or self.config.disable_cuda_graph
            or self.config.piecewise_cuda_graph is not False
            or any(getattr(self.config, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))
            or not getattr(self, "_mtp_verify_graph", False)
            or getattr(self, "_piecewise_runner", None) is not None
            or self._mtp_async_publish
            or (observed != (getattr(self, "_dspark_confidence_observer", None) is not None))
            or (observed and (
                not getattr(self, "_dspark_confidence_startup_frozen", False)
                or getattr(self, "_dspark_confidence_startup_observer", None)
                    is not self._dspark_confidence_observer
                or not getattr(self, "_dspark_verify_graph_lengths_frozen", False)
                or verify_length not in (getattr(self, "_dspark_verify_startup_lengths", None) or ())
            ))
            or getattr(self, "_dspark_confidence_sync_pending", None) is not None
            or getattr(self, "_dspark_verify_graph_prefix", False)
            or ((getattr(self, "_dspark_draft_graphs", None)
                 or getattr(self, "_dspark_sampled_graphs", None)) and not draft_graph)
            or (state is not None and (any(state._busy) or state.seq_ids))
            or not seqs or len(self.input_data.seqs) != len(seqs)
            or self.input_data.num_decodes != len(seqs)
            or any(a is not b for a, b in zip(self.input_data.seqs, seqs))
            or len({id(seq) for seq in seqs}) != len(seqs)
            or len({seq.seq_id for seq in seqs}) != len(seqs)
            or any(not getattr(seq, "computed_prompt", False)
                   or getattr(seq, "structured_output", None) is not None
                   or getattr(seq, "_overlap_freed", False) for seq in seqs)
            or getattr(self.input_data, "num_prefills", 0)
            or not any(bucket >= len(seqs) for bucket in self._verify_graphs_for_length(verify_length))
        ):
            raise ValueError("explicit Target Graph prefix requires settled supported synchronous DSpark")

        if draft_graph:
            self._dspark_verify_graph_mode(seqs)

    def _dspark_decode_graph_prefix(self, hidden, x1_tokens, *, verify_length):
        """Explicit synchronous Target-Graph prefix, without observation/policy.

        Draft remains eager K; the already-captured Target graph verifies L.
        This internal entry does not enable Worker/CLI routing or Overlap.
        Reject missing shapes and unsettled owners before proposal/RNG work.
        The caller retains the ordinary speculation/context eligibility gates.
        """
        if torch.is_tensor(x1_tokens):
            raise ValueError("explicit Target Graph prefix requires host anchors")
        self._check_dspark_graph_prefix(
            self.input_data.seqs[:self.input_data.num_decodes], verify_length, observed=False,
        )
        self._dspark_verify_graph_prefix = True
        try:
            return self._mtp_decode(hidden, x1_tokens, verify_length=verify_length)
        finally:
            self._dspark_verify_graph_prefix = False

    def _check_dspark_eager_batch(self, seqs):
        """Check synchronous ownership before decision callbacks or execution."""
        state = getattr(self, "_mtp_async_state", None)
        observer = getattr(self, "_dspark_confidence_observer", None)
        if (
            not self.mtp_enabled or not getattr(self, "dspark_enabled", False)
            or getattr(self, "_dspark_drafter", None) is None
            or self.config.overlap_scheduling or not self.config.disable_cuda_graph
            or self.config.piecewise_cuda_graph is not False
            or any(getattr(self.config, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))
            or self._mtp_async_publish
            or (observer is not None and (
                not getattr(self, "_dspark_confidence_startup_frozen", False)
                or getattr(self, "_dspark_confidence_startup_observer", None) is not observer
            ))
            or getattr(self, "_mtp_verify_graph", False)
            or getattr(self, "_piecewise_runner", None) is not None
            or getattr(self, "_dspark_draft_graphs", None)
            or getattr(self, "_dspark_sampled_graphs", None)
            or getattr(self, "_dspark_confidence_sync_pending", None) is not None
            or getattr(self, "_dspark_confidence_sync_prefix", False)
            or (state is not None and (any(state._busy) or state.seq_ids))
            or not seqs or len({id(seq) for seq in seqs}) != len(seqs)
            or len({seq.seq_id for seq in seqs}) != len(seqs)
            or any(not seq.computed_prompt or getattr(seq, "_overlap_freed", False)
                   or getattr(seq, "structured_output", None) is not None for seq in seqs)
        ):
            raise ValueError("explicit DSpark length requires settled pure-decode Eager ownership")
        return observer

    def _dspark_step_dynamic_eager(
        self, seqs, *, policy, cost_key, current_length, held_steps,
    ):
        """Select from committed history, then execute through existing Eager paths.

        Returns (tokens, decision) only after successful execution. The caller
        owns current_length/held_steps and updates them on success; this method
        never caches a speculative switch or modifies a supplied policy.
        No public enable flag or Worker routing is added by this entry point.
        """
        from time import perf_counter_ns
        from gllm.speculative.dspark_verify import (
            DSparkVerifyDecision, choose_dspark_verify_from_history,
        )
        if (
            type(current_length) is not int
            or not 0 <= current_length <= self.speculative_num_draft_tokens
            or type(held_steps) is not int or held_steps < 0
        ):
            raise ValueError("invalid Eager verify control state")
        seqs = tuple(seqs)
        observer = self._check_dspark_eager_batch(seqs)
        # Preserve existing admission/context/relay/logprob gates. Fixed K is a
        # policy fallback, not permission to bypass runtime eligibility.
        if not (
            self.mtp_speculate_batch(len(seqs)) and self.mtp_sampling_compatible(seqs)
            and self.mtp_context_compatible(seqs) and self.mtp_relay_ready(seqs)
        ):
            decision = DSparkVerifyDecision(0, "ineligible_speculation")
        else:
            sampled = self._mtp_can_sample and any(
                s.temperature != 0 and s.top_k != 1 for s in seqs
            )
            sparse = sampled and self._mtp_sparse_eligible(seqs)
            decision = choose_dspark_verify_from_history(
                observer, seqs, policy=policy, k=self.speculative_num_draft_tokens,
                sampled=sampled, sparse=sparse, cost_key=cost_key,
                current_length=current_length, held_steps=held_steps,
                launch_ns=perf_counter_ns(),
            )
        tokens = self._dspark_step_eager(seqs, verify_length=decision.verify_length)
        return tokens, decision

    def _dspark_step_plain_decode(self, seqs, observer):
        """Reuse ordinary preparation/sampling and age history without a Draft."""
        previous = self._mtp_spec_decision
        self._mtp_spec_decision = (len(seqs), False)
        try:
            self.prepare_input(list(seqs))
            result = self.step_once()
        finally:
            self._mtp_spec_decision = previous
        if observer is not None:
            observer.advance_plain_decode(seqs)
        return result

    def _dspark_plain_graph_bucket(self, batch_size):
        """Match ordinary step_once's host bucket search, without preparation.

        Ordinary Decode iterates capture_sizes and keeps the LAST fitting
        bucket; do not assume the container's ordering. Only an existing graph
        can justify a Graph L=0 cost. Missing shapes remain unscored.
        """
        bucket = None
        for size in getattr(self, "capture_sizes", ()):
            if type(size) is int and size >= batch_size:
                bucket = size
        graph = getattr(self, "size_to_graph", {}).get(bucket)
        return bucket if graph is not None else None

    def _dspark_step_dynamic_graph(
        self, seqs, *, policy, cost_key, current_length, held_steps,
    ):
        """Select a supported L from committed history, then execute its path.

        This synchronous internal primitive owns no cohort counter or public
        enable flag. The caller commits control state only after success.
        All eligible candidates must use the same actual physical bucket;
        absent or differently bucketed shapes are not scored as Graph work.
        L=0 uses the original ordinary step, never a zero-width Draft/Verify.
        It is scored only when ordinary replay uses the same physical bucket.
        It ages history without refreshing Confidence; expiry restores fixed K.
        Positive L preserves full-K Draft, using its registered actual mode.
        """
        from time import perf_counter_ns
        from gllm.speculative.dspark_verify import (
            DSparkVerifyDecision, choose_dspark_verify_from_history,
        )
        k = self.speculative_num_draft_tokens
        if (type(current_length) is not int or not 0 <= current_length <= k
                or type(held_steps) is not int or held_steps < 0):
            raise ValueError("invalid Graph verify control state")
        seqs = tuple(seqs)
        self._check_dspark_graph_prefix(seqs, k, observed=True)
        observer = self._dspark_confidence_observer
        if not (
            self.mtp_speculate_batch(len(seqs)) and self.mtp_sampling_compatible(seqs)
            and self.mtp_context_compatible(seqs) and self.mtp_relay_ready(seqs)
        ):
            return (self._dspark_step_plain_decode(seqs, observer),
                    DSparkVerifyDecision(0, "ineligible_speculation"))
        n = len(seqs)
        bucket = min(b for b in self._verify_graphs_for_length(k) if b >= n)
        allowed = tuple(length for length in sorted({1, min(3, k), k})
            if length in self._dspark_verify_startup_lengths
            and min((b for b in self._verify_graphs_for_length(length) if b >= n),
                    default=None) == bucket)
        if self._dspark_plain_graph_bucket(n) == bucket:
            allowed = (0,) + allowed
        mode = self._dspark_verify_graph_mode(seqs)
        # A key from another mode, bucket or logical batch must never select
        # using an Eager cost or a differently padded Graph's measurements.
        if (not isinstance(cost_key, tuple) or len(cost_key) != 5
                or cost_key[1] != mode or type(cost_key[2]) is not int
                or cost_key[2] != bucket or type(cost_key[4]) is not int
                or cost_key[4] != n):
            decision = DSparkVerifyDecision(k, "cost_context_mismatch")
        else:
            sampled = self._mtp_can_sample and any(
                seq.temperature != 0 and seq.top_k != 1 for seq in seqs)
            decision = choose_dspark_verify_from_history(
                observer, seqs, policy=policy, k=k, sampled=sampled,
                sparse=sampled and self._mtp_sparse_eligible(seqs),
                cost_key=cost_key, current_length=current_length,
                held_steps=held_steps, launch_ns=perf_counter_ns(),
                execution_mode=mode, allowed_lengths=allowed,
            )
        if decision.verify_length == 0:
            return self._dspark_step_plain_decode(seqs, observer), decision
        x1, hidden = self._mtp_relay_inputs(seqs)
        self.prepare_input_mtp(list(seqs))
        tokens = self._dspark_decode_observed_sync(
            hidden, x1, seqs, verify_length=decision.verify_length)
        return tokens, decision

    def _dspark_step_eager(self, seqs, *, verify_length):
        """Execute an explicit uniform L through existing synchronous paths.

        This is not the confidence policy. L=0 rebuilds full ordinary input:
        Worker may have installed only deferred-MTP bookkeeping. The ordinary
        step still performs its normal sampler, draft KV sync and relay seed.
        No zero-width Draft/Verify or confidence record is synthesized.
        """
        seqs = tuple(seqs)
        if (type(verify_length) is not int
                or not 0 <= verify_length <= self.speculative_num_draft_tokens):
            raise ValueError("DSpark Eager verify length must be in [0, K]")
        observer = self._check_dspark_eager_batch(seqs)
        if verify_length == 0:
            return self._dspark_step_plain_decode(seqs, observer)
        if not (
            self.mtp_speculate_batch(len(seqs)) and self.mtp_sampling_compatible(seqs)
            and self.mtp_context_compatible(seqs) and self.mtp_relay_ready(seqs)
        ):
            raise ValueError("positive DSpark length requires existing speculative eligibility")
        x1, hidden = self._mtp_relay_inputs(seqs)
        self.prepare_input_mtp(list(seqs))
        if observer is not None:
            return self._dspark_decode_observed_sync(hidden, x1, seqs, verify_length=verify_length)
        return self._mtp_decode(hidden, x1, verify_length=verify_length)

    def _dspark_decode_observed_sync(self, hidden, x1, seqs, *, verify_length=None):
        """Collect through the existing ring, deferring history to Worker commit.

        Only a startup-enabled, single-rank synchronous runner enters here.
        Finalization materializes its GPU relay/GDN mirrors at the synchronous
        output boundary. Overlap keeps its original chaining/collect order.
        """
        if (
            self.config.overlap_scheduling or self._mtp_async_publish
            or any(getattr(self.config, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))
            or getattr(self, "_dspark_confidence_sync_pending", None) is not None
            or getattr(self, "_dspark_confidence_sync_prefix", False)
            or getattr(self, "_dspark_confidence_startup_observer", None) is None
            or self._dspark_confidence_startup_observer is not self._dspark_confidence_observer
        ):
            raise RuntimeError("synchronous confidence requires prepared single-rank output ownership")
        seqs = tuple(seqs)
        completion = None
        prefix = verify_length is not None
        graph_prefix = prefix and not getattr(self.config, "disable_cuda_graph", True)
        if graph_prefix:
            if torch.is_tensor(x1):
                raise ValueError("observed Target Graph prefix requires host anchors")
            self._check_dspark_graph_prefix(seqs, verify_length, observed=True)
        if prefix:
            state = getattr(self, "_mtp_async_state", None)
            if state is not None and any(state._busy):
                raise RuntimeError("synchronous verify prefix has pending completion slots")
            # This scope identifies the synchronous owner even though transport
            # uses async publication internally. It never enables overlap.
            self._dspark_confidence_sync_prefix = True
            if graph_prefix:
                self._dspark_verify_graph_prefix = True
        self._mtp_async_publish = True
        try:
            completion = self._mtp_decode(
                hidden, x1, **({} if not prefix else {"verify_length": verify_length}),
            )
            if not isinstance(completion, MtpAsyncCompletion):
                raise RuntimeError("synchronous confidence did not produce an async completion")
            tokens = self.finalize_mtp_async(completion, seqs, materialize_state=True)
            # Keep the exact list object returned to Scheduler.add_next_tokens;
            # history remains unavailable until Worker.process_output succeeds.
            self._dspark_confidence_sync_pending = (completion, seqs, tokens)
            return tokens
        except BaseException:
            if isinstance(completion, MtpAsyncCompletion):
                completion.discard_confidence()
            raise
        finally:
            self._mtp_async_publish = False
            if prefix:
                del self._dspark_confidence_sync_prefix
            if graph_prefix:
                self._dspark_verify_graph_prefix = False

    def _dspark_async_prefix_can_chain(self, seqs, *, verify_length):
        """Host-only eligibility for a positive-L GPU successor.

        Retain the original cohort/Draft Graph/GPU-prep gates. The selected
        Target L must use that same physical bucket: staging is memoized by
        (step, bucket), and the full-K Draft reads the predecessor's context,
        anchor and GDN resume column before Verify. Dense eager Draft keeps
        the existing drain fallback. This query never remaps or collects.
        """
        k = self.speculative_num_draft_tokens
        if (
            type(verify_length) is not int or verify_length not in {1, min(3, k), k}
            or not getattr(self, "_dspark_verify_graph_lengths_frozen", False)
            or verify_length not in (getattr(self, "_dspark_verify_startup_lengths", None) or ())
            or not seqs or not self.mtp_async_can_chain(seqs)
        ):
            return False
        n = len(seqs)
        target = min((b for b in self._verify_graphs_for_length(verify_length) if b >= n),
                     default=None)
        draft = min((b for b in self._verify_size_to_graph if b >= n), default=None)
        return target is not None and target == draft

    def _dspark_decode_async_prefix(self, hidden, x1_tokens, *, verify_length):
        """Enqueue an explicit positive L from a host boundary or GPU relay.

        A GPU successor must already be remapped by the original Overlap
        caller and pass the existing chaining gates. Both anchors must alias
        that cohort's live relay; an arbitrary tensor cannot stand in for its
        context/GDN state. At most one earlier completion may own a slot.
        The caller retains speculation/context eligibility and normal
        launch-current/collect-previous order. No collect, history publication,
        synchronization or new drain is introduced here. Draft remains full K.
        """
        seqs = tuple(self.input_data.seqs[:self.input_data.num_decodes])
        state = getattr(self, "_mtp_async_state", None)
        observer = getattr(self, "_dspark_confidence_observer", None)
        k = self.speculative_num_draft_tokens
        gpu_anchor = torch.is_tensor(x1_tokens)
        if (
            type(verify_length) is not int or verify_length not in {1, min(3, k), k}
            or not getattr(self, "dspark_enabled", False) or not self.mtp_enabled
            or getattr(self, "_dspark_drafter", None) is None
            or not self.config.overlap_scheduling or self.config.disable_cuda_graph
            or self.config.piecewise_cuda_graph is not False
            or any(getattr(self.config, name, 1) != 1 for name in ("tp_size", "pp_size", "dp_size"))
            or not getattr(self, "_mtp_verify_graph", False)
            or getattr(self, "_piecewise_runner", None) is not None
            or self._mtp_async_publish
            or getattr(self, "_dspark_verify_async_prefix", False)
            or getattr(self, "_dspark_verify_graph_prefix", False)
            or getattr(self, "_dspark_confidence_sync_prefix", False)
            or getattr(self, "_dspark_confidence_sync_pending", None) is not None
            or getattr(self, "_dspark_verify_graph_config", None) is not None
            or getattr(self, "_dspark_verify_eager_config", None) is not None
            or observer is None or not getattr(self, "_dspark_confidence_startup_frozen", False)
            or getattr(self, "_dspark_confidence_startup_observer", None) is not observer
            or state is None or state.k != k
            or (not gpu_anchor and (any(state._busy) or state.seq_ids))
            or not getattr(self, "_dspark_verify_graph_lengths_frozen", False)
            or verify_length not in (getattr(self, "_dspark_verify_startup_lengths", None) or ())
            or not seqs or len(self.input_data.seqs) != len(seqs)
            or len({id(seq) for seq in seqs}) != len(seqs)
            or len({seq.seq_id for seq in seqs}) != len(seqs)
            or any(not getattr(seq, "computed_prompt", False)
                   or getattr(seq, "structured_output", None) is not None
                   or getattr(seq, "_overlap_freed", False) for seq in seqs)
            or getattr(self.input_data, "num_prefills", 0)
            or len(x1_tokens) != len(seqs)
            or not any(b >= len(seqs) for b in self._verify_graphs_for_length(verify_length))
        ):
            raise ValueError("async Verify prefix requires a settled prepared Overlap batch")
        if gpu_anchor:
            n = len(seqs)
            if (
                not state.matches([seq.seq_id for seq in seqs])
                or sum(state._busy) > 1 or state._busy[state._next_slot]
                or not self._dspark_async_prefix_can_chain(seqs, verify_length=verify_length)
                or x1_tokens.shape != (n,) or x1_tokens.dtype != state.relay_tokens.dtype
                or x1_tokens.device != state.relay_tokens.device
                or x1_tokens.stride() != state.relay_tokens[:n].stride()
                or x1_tokens.data_ptr() != state.relay_tokens.data_ptr()
                or not torch.is_tensor(hidden) or hidden.shape != state.relay_hidden[:n].shape
                or hidden.dtype != state.relay_hidden.dtype or hidden.device != state.relay_hidden.device
                or hidden.stride() != state.relay_hidden[:n].stride()
                or hidden.data_ptr() != state.relay_hidden.data_ptr()
            ):
                raise ValueError("async Verify successor requires the remapped live GPU relay")
        self._dspark_check_draft_graph_buffers(seqs)
        self._mtp_async_publish = True
        self._dspark_verify_async_prefix = True
        try:
            completion = self._mtp_decode(hidden, x1_tokens, verify_length=verify_length)
            if not isinstance(completion, MtpAsyncCompletion):
                raise RuntimeError("async Verify prefix did not return a completion")
            return completion
        finally:
            self._mtp_async_publish = False
            self._dspark_verify_async_prefix = False

    def _check_dspark_overlap_zero(self, seqs):
        """Validate L=0's actual ordinary Graph before any boundary drain."""
        config = self._dspark_verify_overlap_configuration()
        seqs = tuple(seqs)
        n, k = len(seqs), self.speculative_num_draft_tokens
        target_bucket = min((b for b in self._verify_graphs_for_length(k) if b >= n), default=None)
        if (
            not config.allow_zero or not n
            or len({id(seq) for seq in seqs}) != n
            or len({seq.seq_id for seq in seqs}) != n
            or any(not seq.computed_prompt or getattr(seq, "_overlap_freed", False)
                   or getattr(seq, "structured_output", None) is not None for seq in seqs)
            or self._mtp_async_publish
            or getattr(self, "_dspark_confidence_sync_pending", None) is not None
            or getattr(self, "_dspark_verify_async_prefix", False)
            or target_bucket is None or self._dspark_plain_graph_bucket(n) != target_bucket
        ):
            raise ValueError("Overlap L=0 requires an enabled compatible ordinary Graph")
        return self._dspark_confidence_observer

    def _dspark_step_overlap_zero(self, seqs):
        """Use ordinary Decode only after live GPU state is materialized.

        No zero-width draft/acceptance record or confidence copy is produced.
        The existing helper counts this successful Decode without refreshing
        history. The original Worker commits its one-token output and handles
        EOS/budget/IPC; model/sampler/KV/relay logic is unchanged.
        """
        observer = self._check_dspark_overlap_zero(seqs)
        state = self._mtp_async_state
        if state is not None and (any(state._busy) or state.seq_ids):
            raise ValueError("Overlap L=0 must settle GPU ownership before ordinary Decode")
        return self._dspark_step_plain_decode(seqs, observer)

    def _dspark_step_async_prefix(self, seqs, *, verify_length):
        """Run an explicit positive L through the original Overlap boundary.

        This is not a policy selector. Preserve existing sampling, batch,
        context and relay eligibility before minimal input preparation.
        A chained cohort has already been remapped by the Worker; otherwise
        only a fully settled host relay may enter the prefix primitive.
        """
        k = self.speculative_num_draft_tokens
        if (
            type(verify_length) is not int or verify_length not in {1, min(3, k), k}
            or not seqs or any(not seq.computed_prompt for seq in seqs)
            or not self.mtp_prep_eligible(seqs)
        ):
            raise ValueError("explicit Overlap Verify requires an eligible positive-L batch")
        state = self._mtp_async_state
        if state is not None and state.matches([seq.seq_id for seq in seqs]):
            n = len(seqs)
            x1, hidden = state.relay_tokens[:n], state.relay_hidden[:n]
        else:
            x1, hidden = self._mtp_relay_inputs(seqs)
        self.prepare_input_mtp(seqs)
        self._last_logprobs = None
        return self._dspark_decode_async_prefix(hidden, x1, verify_length=verify_length)

    def step_once_mtp_async(self) -> MtpAsyncCompletion:
        """Enqueue a greedy or sampled MTP step with deferred host output.

        Acceptance and relay state stay on device; the overlap worker collects
        this completion only after launching its successor when chaining fits.
        """
        self._mtp_async_publish = True
        try:
            completion = self.step_once()
        finally:
            self._mtp_async_publish = False
        if not isinstance(completion, MtpAsyncCompletion):
            raise RuntimeError("fused MTP did not produce an async completion")
        return completion

    @torch.inference_mode()
    def step_once_mtp_mixed(
        self, decode_seqs, prefill_seqs, *, async_publish: bool = False
    ):
        """Run one mixed verify+prefill step with exactly one input prepare.

        The overlap worker calls this directly from its prefetched sequence
        list.  Going through ordinary ``prepare_input`` first would build and
        release Qwen-VL-compatible prompt embeddings, only for ``_mtp_decode``
        to request the same prefill rows again.
        """
        decode_seqs = list(decode_seqs)
        prefill_seqs = list(prefill_seqs)
        if not decode_seqs or not prefill_seqs:
            raise ValueError("mixed MTP requires both decode and prefill rows")
        if not all(s.computed_prompt for s in decode_seqs):
            raise ValueError("mixed MTP decode prefix contains a prefill row")
        async_state = self._mtp_async_state
        if (
            async_publish
            and async_state is not None
            and async_state.matches([s.seq_id for s in decode_seqs])
        ):
            # The predecessor has published its acceptance/relay entirely on
            # the forward stream.  Consume those tensors directly; collecting
            # its host completion before this launch would break the pipeline.
            x1 = async_state.relay_tokens[: len(decode_seqs)]
            hidden = async_state.relay_hidden[: len(decode_seqs)]
            self.prepare_input_mtp(decode_seqs)
        else:
            x1, hidden = self._mtp_relay_inputs(decode_seqs)
            self.prepare_input_mtp(decode_seqs)
        self._last_logprobs = None
        old_publish = self._mtp_async_publish
        self._mtp_async_publish = async_publish
        try:
            result = self._mtp_decode(
                hidden, x1, extra_prefill_seqs=prefill_seqs
            )
        finally:
            self._mtp_async_publish = old_publish
        if async_publish and not isinstance(result, MtpAsyncCompletion):
            raise RuntimeError("mixed MTP did not produce an async completion")
        return result

    def finalize_mtp_async(
        self,
        completion: MtpAsyncCompletion,
        seqs,
        *,
        materialize_state=True,
        materialize_seqs=None,
    ):
        """Collect one result; publish CPU relay/GDN mirrors only at a drain.

        Stable overlap cohorts collect older user-visible outputs after their
        successor has already launched.  Mutating the CPU block table for such
        an intermediate completion would make it describe an obsolete GPU
        checkpoint.  The latest completion is materialized only when the MTP
        pipeline drains or changes cohort.
        """
        confidence_rows = getattr(completion, "confidence_rows", ())
        if confidence_rows:
            completion._start_confidence_finalize()
            if (
                len(confidence_rows) != len(seqs)
                or tuple(s.seq_id for s in seqs) != completion.seq_ids
                or any(row.state.owner() is not seq for row, seq in zip(confidence_rows, seqs))
            ):
                raise RuntimeError("confidence completion no longer matches request instances")
        if self.sampler._structured is not None:
            self.sampler._structured.finish_speculative(seqs, completion)
        valid, committed = completion.collect()
        if tuple(s.seq_id for s in seqs) != completion.seq_ids:
            raise RuntimeError("MTP async completion no longer matches its cohort")
        state = completion.owner
        if materialize_state:
            # One batched copy is paid only at a real drain boundary, not once
            # per speculative iteration.
            state_n = state.batch_size
            relay_hidden = state.relay_hidden[:state_n].clone()
            contexts = state.context_lens[:state_n].cpu().tolist()
            resume = state.resume_num_accepted[:state_n].cpu().tolist()
            candidates = list(materialize_seqs or seqs)
            by_id = {s.seq_id: s for s in candidates}
            missing = [seq_id for seq_id in state.seq_ids if seq_id not in by_id]
            if missing:
                raise RuntimeError(
                    f"cannot materialize MTP async state; missing seq ids {missing}"
                )
            for i, seq_id in enumerate(state.seq_ids):
                seq = by_id[seq_id]
                if getattr(seq, "_overlap_freed", False):
                    continue
                self._mtp_relay[seq.seq_id] = (int(contexts[i]), relay_hidden[i])
                na = int(resume[i]) - 1
                if seq.ssm_block_table is not None:
                    if na > 0:
                        bt = seq.ssm_block_table
                        bt[0], bt[na] = bt[na], bt[0]
                        seq.recurrent_state_slot = bt[0]
                    seq.ssm_num_accepted = 1
            # The GPU state used the pre-materialization block-table ordering.
            # Invalidate it so a later async run starts from the CPU column-0
            # view installed above instead of mixing the two conventions.
            state.reset()
        # The completion owns this launch's L; the ring remains sized by K.
        verify_length = getattr(completion, "verify_length", None)
        if verify_length is None:
            # Compatibility for callers constructing a completion by hand.
            verify_length = (
                getattr(confidence_rows[0], "verify_length", None) if confidence_rows else None
            )
        self._record_mtp_metrics(
            len(seqs), self.speculative_num_draft_tokens if verify_length is None else verify_length,
            [v - 1 for v in valid],
        )
        if confidence_rows:
            completion._finish_confidence_finalize()
        return committed


def __getattr__(name: str):
    # ``EmbeddingInfo`` is defined in ``gllm.multimodal.mixin`` (it is shared
    # with the multimodal embedding cache there). Resolve it lazily so this
    # module does not import the mixin at module level, keeping the import
    # graph one-directional.
    if name == "EmbeddingInfo":
        from gllm.multimodal.mixin import EmbeddingInfo

        return EmbeddingInfo
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
