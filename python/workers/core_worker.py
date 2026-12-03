"""Worker driven by the Rust engine core (``--engine-core rust``).

The core (``gllm._engine_core.EngineCore``) owns request queues, cache pages
and the launch/collect cadence of overlap scheduling. Each ``tick`` it calls
back into this worker, which acts as its runner:

* ``launch(plan)`` applies the plan's deltas (admitted requests, page-table
  growth, released slots) to per-request runner records and enqueues the step
  on the forward stream;
* ``collect(step)`` waits for a launched step's sampled tokens and returns
  them per row;
* ``speculate(seq_ids)`` and ``can_chain(seq_ids)`` answer the runner-side
  speculation gates (draft seeds, sampling, graph buckets).

A decode row's first input is the request's previous sample, which only the
device holds: it is staged as ``-(req + 1)`` and resolved from
:class:`~gllm.runtime.async_runtime.LastTokens`, which the sampler writes by
the step's ``req`` column. A speculative step keeps its acceptance on the
device for its successor; when it is collected, each row's last committed
token is written back to ``LastTokens`` for a plain step that may follow.

Runner records are the frontend's ``GenerationSequence`` objects. They keep
what the model needs per request (sampling parameters, structured-output and
repetition-penalty state, prompt logprobs); their progress fields are
overwritten from each plan and never decide anything. Their ``token_ids``
follow the Python scheduler's discipline, which the speculative runner reads:
launching a sampling row appends placeholders (the verify window for a
speculative row, else one), and collecting it replaces the oldest ones with
the committed tokens.

Every PP-0 TP rank runs its own core on the same inputs, as with the Python
scheduler; only the frontend poller sends output.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from logger import logger

from gllm._engine_core import EngineCore
from gllm.distributed.comm import IPCPackage
from gllm.distributed.parallel_state import get_pp_size, get_world_size, is_dp_attn
from gllm.runtime.async_runtime import LastTokens
from gllm.runtime.input_data import InputData
from gllm.runtime.model_runner import OverlapModelRunner
from gllm.runtime.sleep_mode import KV_CACHE_TAG
from gllm.runtime.sequence import GenerationSequence
from gllm.speculative.output import append_output_row
from gllm.workers.worker import Worker


@dataclass
class _Launched:
    """One step on the device, awaiting its sampled tokens."""

    step: int
    copy_done: object
    batch_size: int
    buf_idx: int
    lp_k: Optional[int]
    seqs: list
    samples: list
    # Keeps the staged CPU input alive until the forward stream consumed it.
    input_data: object = None
    # A speculative step: its device completion and decode rows.
    completion: object = None
    decode: list = field(default_factory=list)


class _Frontdoor:
    """What ``Worker.recv_ipc_package`` hands its scheduler, routed to the core."""

    def __init__(self, worker: "CoreWorker"):
        self._worker = worker

    def add_new_requests(self, seqs) -> None:
        self._worker.admit(seqs)

    def add_abort_ids(self, ids) -> None:
        self._worker.core.add_aborts([int(i) for i in ids])

    def set_log(self, log) -> None:
        self._worker.log = bool(log)


class CoreWorker(Worker):
    """PP-0 worker whose scheduling decisions come from the Rust engine core."""

    def init(self):
        Worker.init(self)
        logger.info(
            "Rust engine core: %d pages of %d tokens, prefix cache %s",
            self._num_kv_pages, self.model_runner.memory_manager.page_size,
            "on" if self.model_runner.enable_prefix_caching else "off",
        )

    # ---- construction ---------------------------------------------------

    def _check_supported(self) -> None:
        mr = self.model_runner
        unsupported = []
        if not isinstance(mr, OverlapModelRunner):
            unsupported.append("overlap scheduling off")
        if get_pp_size() > 1:
            unsupported.append("pipeline parallelism")
        if is_dp_attn():
            unsupported.append("DP attention")
        if self.disagg_config is not None:
            unsupported.append("encoder disaggregation")
        if unsupported:
            raise NotImplementedError(
                "--engine-core rust does not support " + ", ".join(unsupported) + " yet"
            )

    def _init_role_state(self):
        self._check_supported()
        mr = self.model_runner
        mm = mr.memory_manager
        arena = mm.cache_arena
        kv_cache = arena.cache("kv_cache")
        kv_span = kv_cache.slot_bytes // arena.physical_page_bytes
        self._num_kv_pages = mm.num_pages
        reserved = [mm.dummy_page] if mm.dummy_page is not None else []
        # Recurrent state shares the arena; its blocks are ids into the
        # runner's state tensors, reset and restored as the plan says.
        hybrid = {}
        self._state_segment = None
        if mm.ssm_segment is not None or mm.dsv4_state_segment is not None:
            ssm = mm.ssm_segment is not None
            state_cache = arena.cache("ssm_state" if ssm else "dsv4_state")
            self._state_segment = mm.ssm_segment if ssm else mm.dsv4_state_segment
            hybrid = dict(
                state_kind="ssm" if ssm else "compressor",
                state_span=state_cache.slot_bytes // arena.physical_page_bytes,
                snapshot_stride=getattr(mm.segment, "ssm_snapshot_stride", 1),
            )
        # Snapshot blocks come from the plan; the runner only writes them.
        self._snapshot_by_page: Optional[dict] = None
        if hybrid and mr.enable_prefix_caching:
            self._snapshot_by_page = {}
            mm.segment.reserve_ssm_snapshot = self._reserve_snapshot
            mm.segment.publish_ssm_snapshot = lambda page, slot: None
        spec_k = mr.speculative_num_draft_tokens if mr.mtp_enabled else 0
        self.core = EngineCore(
            page_size=mm.page_size,
            num_pages=arena.allocator.num_physical_pages,
            kv_span=kv_span,
            reserved_pages=reserved,
            prefix_cache=bool(mr.enable_prefix_caching),
            maxd=mr.maxd,
            maxp=mr.maxp,
            max_num_batched_tokens=mr.max_num_batched_tokens,
            minp=mr.minp,
            iterp=mr.iterp,
            init_new_token_ratio=mr.init_new_token_ratio,
            min_new_token_ratio=mr.min_new_token_ratio,
            schedule_method=self.schedule_method,
            pp_size=1,
            world_size=get_world_size(),
            collect_lag=mr.overlap_depth,
            spec_k=spec_k,
            spec_max_batch=max(int(getattr(mr, "_mtp_max_batch", 0)), 0),
            **hybrid,
        )
        self._seal_arena(mm)
        # The scheduler-facing surface ``Worker.recv_ipc_package`` uses.
        self.scheduler = _Frontdoor(self)
        self.log = True
        # Sampled tokens by request slot; replaces the runner's future map.
        mr.future_map = LastTokens(mr.max_running_seqs, mr.forward_stream.device)
        self._waiting: Dict[int, GenerationSequence] = {}
        self._by_req: Dict[int, GenerationSequence] = {}
        # Retired before the core named a slot for them.
        self._unplaced: List[int] = []
        # Released since the last publish.
        self._released: List[int] = []
        self._launched: deque = deque()
        # Generation logprobs collected but not yet attached to an output.
        self._logprobs: Dict[int, deque] = {}
        self._log_time = 0.0

    @staticmethod
    def _seal_arena(mm) -> None:
        """From here on the core owns every arena page and state block.

        A runner-side allocation would hand out memory the core also owns, so
        it fails loudly instead (for example a verify window the core did not
        reserve).
        """
        def owned_by_core(*args, **kwargs):
            raise RuntimeError("the engine core owns the cache arena; the runner may not allocate")

        mm.segment.allocate = owned_by_core
        for seg in (mm.ssm_segment, mm.dsv4_state_segment):
            if seg is None:
                continue
            for name in ("allocate_block", "allocate_block_table", "allocate_snapshot"):
                if hasattr(seg, name):
                    setattr(seg, name, owned_by_core)

    # ---- frontend -------------------------------------------------------

    def admit(self, seqs) -> None:
        mr = self.model_runner
        for seq in seqs:
            self._waiting[seq.seq_id] = seq
            # ``token_ids[:_committed]`` are real; placeholder runs follow,
            # one per uncollected sampling row, widths in launch order.
            seq._committed = len(seq.token_ids)
            seq._placeholders = deque()
            # Content-derived ids for the prefix cache, so prompts that differ
            # only in their images never share pages.
            mr._mm_precompute_hash(seq)
            hash_prompt = getattr(seq, "hash_token_ids", None)
            self.core.add_request(
                seq.seq_id,
                [int(t) for t in seq.token_ids],
                [int(t) for t in seq.finish_tokens],
                int(seq.output_len),
                bool(seq.ignore_eos),
                hash_prompt=None if hash_prompt is None else [int(t) for t in hash_prompt],
                prompt_logprobs=bool(seq.prompt_logprobs_enabled),
            )

    def _ready_for_memory_cmd(self) -> bool:
        return (
            self.core.idle() and not self._launched and self.core.num_live_requests() == 0
        )

    def _sleep_memory(self, allocator, tags) -> dict:
        if KV_CACHE_TAG in tags and not allocator.is_sleeping(KV_CACHE_TAG):
            # The arena contents are discarded: no prefix may hit them.
            dropped = self.core.drop_cached_contents()
            if dropped:
                logger.info("Sleep mode: dropped %d cached prefix pages", dropped)
        return Worker._sleep_memory(self, allocator, tags)

    def check_abort_seqs(self):
        """Aborts are applied by the core inside ``tick``."""

    def run_pp0(self):
        self.recv_ipc_package()
        self.core.tick(self)
        self._publish()

    def _publish(self) -> None:
        # Slots released after the last launch: no plan may carry them soon.
        self._release(self.core.take_released())
        # One package per collected step, one entry per request in it, as the
        # Python scheduler sends: the frontend retires a finished request at
        # its first entry and drops any later one in the same package.
        packages = []
        for seq_ids, tokens, free_ids, errors in self.core.take_outputs():
            pkg = IPCPackage([])
            for seq_id, row in zip(seq_ids, tokens):
                seq = self._waiting.get(seq_id)
                if seq is None:
                    continue
                pending = self._logprobs.get(seq_id)
                if len(row) == 1:
                    logprobs = pending.popleft() if pending else None
                    append_output_row(pkg, seq, row[0], logprobs=logprobs)
                else:
                    # Speculative rows carry no generation logprobs.
                    append_output_row(pkg, seq, list(row))
            for seq_id, message in errors:
                pkg.request_errors[seq_id] = message
            for seq_id in free_ids:
                pkg.free_ids.append(seq_id)
                self._logprobs.pop(seq_id, None)
                seq = self._waiting.get(seq_id)
                if seq is not None and getattr(seq, "_core_req", None) is None:
                    self._unplaced.append(seq_id)
            if pkg.act_schedule_ids or pkg.free_ids:
                packages.append(pkg)
        for seq_id in self._released:
            self._waiting.pop(seq_id, None)
        self._released.clear()
        # A request retired before it was ever scheduled has no slot to
        # release; drop its record once the core no longer knows it.
        if self._unplaced:
            kept = []
            for seq_id in self._unplaced:
                seq = self._waiting.get(seq_id)
                if seq is None or getattr(seq, "_core_req", None) is not None:
                    continue
                if self.core.request_state(seq_id) is None:
                    del self._waiting[seq_id]
                else:
                    kept.append(seq_id)
            self._unplaced = kept
        if self._polls_frontend():
            for pkg in packages:
                self.comm.send_output(pkg)
        if self.log and self._polls_frontend() and time.time() - self._log_time > 1:
            self._log_stats()

    def _log_stats(self) -> None:
        self._log_time = time.time()
        core = self.core
        if core.idle():
            return
        total = self._num_kv_pages
        used = total - core.num_free_pages()
        looked_up, hit = core.cache_stats
        line = "#live: %4d memory_util: %5.2f %% #preempted: %d" % (
            core.num_live_requests(), 100.0 * used / max(total, 1), core.num_preempted(),
        )
        if self.model_runner.enable_prefix_caching:
            line += " cache_hit_rate: %5.2f %%" % (100.0 * hit / max(looked_up, 1))
        logger.info(line)

    # ---- runner protocol (called by EngineCore.tick) ---------------------

    def _release(self, reqs) -> None:
        mr = self.model_runner
        for req in reqs:
            seq = self._by_req.pop(req)
            # Outputs of the same tick may still name it; dropped on publish.
            self._released.append(seq.seq_id)
            mr.free_follower_state(seq.seq_id)
            mr.memory_manager.free_rep_slot(seq)
            seq._core_req = None
            # Skipped when a speculative completion materializes its state.
            seq._overlap_freed = True
            seq.recurrent_state_slot = None
            seq.ssm_block_table = None

    def _apply(self, plan) -> None:
        self._release(plan["released"])
        for req, seq_id in plan["admitted"]:
            seq = self._waiting[seq_id]
            seq._core_req = req
            seq.page_table = []
            self._by_req[req] = seq
        for req in plan["page_reset"]:
            # A new list: device page-table rows are keyed on its identity.
            self._by_req[req].page_table = []
        at = 0
        pages = plan["pages"]
        for req, offset, count in zip(plan["page_req"], plan["page_offset"], plan["page_count"]):
            table = self._by_req[req].page_table
            if len(table) != offset:
                raise RuntimeError(f"page delta for req {req} at {offset}, table has {len(table)}")
            table.extend(pages[at:at + count])
            at += count
        reqs, blocks = plan["state_req"], plan["state_blocks"]
        if reqs:
            width = len(blocks) // len(reqs)
            for i, req in enumerate(reqs):
                seq = self._by_req[req]
                run = blocks[i * width:(i + 1) * width]
                seq.recurrent_state_slot = run[0]
                if width > 1:
                    seq.ssm_block_table = list(run)
                    seq.ssm_num_accepted = 1
        if plan["state_ops"]:
            # In order, on the forward stream: after every earlier step, before
            # this one's forward.
            mr = self.model_runner
            seg = self._state_segment
            with torch.cuda.stream(mr.forward_stream):
                for src, dst in plan["state_ops"]:
                    if src < 0:
                        seg._reset_block(dst)
                    else:
                        seg.copy_state("snapshot", src, "working", dst)

    def _reserve_snapshot(self, page: int, n_tokens: int):
        return self._snapshot_by_page.pop(page, None)

    def launch(self, plan) -> None:
        self._apply(plan)
        reqs = plan["req"]
        if not reqs:
            raise RuntimeError(f"engine core launched empty step {plan['step']}")
        num_decode = plan["num_decode"]
        width = plan["decode_width"]
        speculative = width > 1
        tokens = plan["tokens"]
        page_size = self.model_runner.memory_manager.page_size
        seqs = []
        at = 0
        for i, (req, ctx, qlen, device_input, samples) in enumerate(zip(
            reqs, plan["ctx"], plan["qlen"], plan["device_input"], plan["samples"],
        )):
            seq = self._by_req[req]
            seq.computed_token_num = ctx
            if speculative and i < num_decode:
                # The runner reads the verify context from the placeholders:
                # everything before the one uncached token.
                if qlen != width or len(seq.token_ids) - 1 != ctx:
                    raise RuntimeError(
                        f"verify row of req {req} at {ctx}, width {qlen}: "
                        f"record holds {len(seq.token_ids)} tokens"
                    )
                if len(seq.page_table) * page_size < ctx + width:
                    raise RuntimeError(f"verify window of req {req} has no pages")
                seq.to_compute_token_num = 1
                seq.to_compute_tokens = None
            elif device_input:
                if qlen != 1:
                    raise RuntimeError(f"device row of req {req} with {qlen} tokens")
                seq.to_compute_token_num = 1
                seq.to_compute_tokens = [-(req + 1)]
            else:
                seq.to_compute_token_num = qlen
                seq.to_compute_tokens = tokens[at:at + qlen]
                at += qlen
            # ``computed_prompt`` before the step must say decode for exactly
            # the decode prefix.
            if i >= num_decode:
                end = ctx + qlen
                seq.prompt_len = end if samples else max(seq.prompt_len, end + 1)
            seqs.append(seq)
        if self._snapshot_by_page is not None:
            self._snapshot_by_page = {
                seqs[i].page_table[(ctx + qlen) // page_size - 1]: block
                for i, (ctx, qlen, block) in enumerate(
                    zip(plan["ctx"], plan["qlen"], plan["snapshot"]))
                if block >= 0
            }
        if speculative:
            entry = self._launch_speculative(plan, seqs, num_decode)
        else:
            entry = self._launch_plain(plan, seqs, num_decode)
        if self._snapshot_by_page:
            raise RuntimeError(
                f"step {plan['step']} took no snapshot at pages {sorted(self._snapshot_by_page)}"
            )
        for i, seq in enumerate(seqs):
            if entry.samples[i]:
                n = width if speculative and i < num_decode else 1
                seq.token_ids.extend([-1] * n)
                seq._placeholders.append(n)
        self._launched.append(entry)

    def _launch_plain(self, plan, seqs, num_decode) -> _Launched:
        mr = self.model_runner
        if mr.mtp_enabled:
            # Clears the speculation decision the core may have asked for.
            mr.mtp_begin_iter(None)
        input_data = InputData(
            use_buffer=False,
            memory_manager=mr.memory_manager,
            max_seq_length=mr.model_max_length,
        )
        input_data.cal_input(seqs, num_decodes=num_decode)
        mr.future_map.set_rows(plan["req"], mr.forward_stream)
        mr.prepare_input_cpu(input_data)
        mr.prepare_input_gpu()
        copy_done, batch_size, _, buf_idx, lp_k = mr.run_batch_async()
        return _Launched(
            plan["step"], copy_done, batch_size, buf_idx, lp_k, seqs,
            list(plan["samples"]), input_data,
        )

    def _launch_speculative(self, plan, seqs, num_decode) -> _Launched:
        """A verify step for the decode prefix, with any prefill rows fused."""
        mr = self.model_runner
        decode, prefill = seqs[:num_decode], seqs[num_decode:]
        default_stream = torch.cuda.current_stream()
        forward_stream = mr.forward_stream
        with torch.cuda.stream(forward_stream):
            forward_stream.wait_stream(default_stream)
            if plan["chain"]:
                mr.mtp_async_remap(decode)
            if prefill:
                completion = mr.step_once_mtp_mixed(decode, prefill, async_publish=True)
            else:
                mr.prepare_input_mtp(decode)
                completion = mr.step_once_mtp_async()
        return _Launched(
            plan["step"], None, len(seqs), None, None, seqs, list(plan["samples"]),
            completion=completion, decode=decode,
        )

    def collect(self, step: int):
        entry = self._launched.popleft()
        if entry.step != step:
            raise RuntimeError(f"collect of step {step}, oldest launched is {entry.step}")
        rows = (self._collect_speculative(entry) if entry.completion is not None
                else self._collect_plain(entry))
        # The runner's token history (repetition penalty, grammar rebuild
        # after preemption, the verify context) follows every sample; the
        # core decides which ones reach the client.
        for seq, row, samples in zip(entry.seqs, rows, entry.samples):
            if not samples:
                continue
            if not row:
                raise RuntimeError(f"step {step} committed nothing for request {seq.seq_id}")
            n = seq._placeholders.popleft()
            at = seq._committed
            if seq.token_ids[at:at + n] != [-1] * n:
                raise RuntimeError(f"request {seq.seq_id}: placeholders moved before collect")
            seq.token_ids[at:at + n] = row
            seq._committed = at + len(row)
        return rows

    def _collect_plain(self, entry: _Launched):
        entry.copy_done.synchronize()
        mr = self.model_runner
        tokens = mr.next_tokens_bufs[entry.buf_idx][: entry.batch_size].tolist()
        rows = [[t] if s else [] for t, s in zip(tokens, entry.samples)]
        if entry.lp_k is not None and self._polls_frontend():
            sampled = mr.lp_sampled_bufs[entry.buf_idx][: entry.batch_size].tolist()
            k = entry.lp_k
            if k > 0:
                ids = mr.lp_topid_bufs[entry.buf_idx][: entry.batch_size, :k].tolist()
                vals = mr.lp_topval_bufs[entry.buf_idx][: entry.batch_size, :k].tolist()
            for i, seq in enumerate(entry.seqs):
                if not (entry.samples[i] and seq.logprobs_enabled):
                    continue
                n = seq.num_top_logprobs
                row = (sampled[i], ids[i][:n], vals[i][:n]) if k > 0 else (sampled[i], [], [])
                self._logprobs.setdefault(seq.seq_id, deque()).append(row)
        return rows

    def _collect_speculative(self, entry: _Launched):
        mr = self.model_runner
        # A step collected while its successor runs no longer describes the
        # device state of the successor's requests.
        newer = {s.seq_id for e in self._launched if e.completion is not None for s in e.seqs}
        committed = mr.finalize_mtp_async(
            entry.completion, entry.decode,
            materialize_state=not newer, materialize_seqs=entry.seqs,
        )
        output_ids = getattr(entry.completion, "output_seq_ids", ())
        if output_ids and tuple(s.seq_id for s in entry.seqs) != tuple(output_ids):
            raise RuntimeError(f"speculative step {entry.step} completed other requests")
        rows = [[int(t) for t in committed[i]] if s else [] for i, s in enumerate(entry.samples)]
        # A plain step reads its device input from ``LastTokens``.
        reqs, last = [], []
        for seq, row in zip(entry.seqs, rows):
            if row and seq._core_req is not None and seq.seq_id not in newer:
                reqs.append(seq._core_req)
                last.append(row[-1])
        if reqs:
            mr.future_map.write(reqs, last, mr.forward_stream)
        return rows

    def speculate(self, seq_ids) -> bool:
        mr = self.model_runner
        seqs = [self._waiting[i] for i in seq_ids]
        return bool(
            mr.mtp_sampling_compatible(seqs) and mr.mtp_begin_iter(len(seqs), seqs=seqs)
        )

    def can_chain(self, seq_ids) -> bool:
        return bool(self.model_runner.mtp_async_can_chain([self._waiting[i] for i in seq_ids]))
