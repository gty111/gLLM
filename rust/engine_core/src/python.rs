//! Python bindings: `gllm._engine_core.EngineCore`.

use crate::config::{Config, ScheduleMethod, StateConfig, StateKind};
use crate::mm_rows::{MediaLayout, MmRowsConfig};
use crate::request::Extras;
use crate::plan::{BatchPlan, Collected, LogprobRow, PromptLogprob};
use crate::sched::{Core, Runner};
use crate::sched::handoff::{CopyFailure, ImportOutcome, PdPrompt};
use crate::EngineError;
use crate::python_wire::WireRequest;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};

/// A runner's `collect` result: token rows, per-row logprobs, prompt logprobs by row.
type CollectParts<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Vec<(usize, Vec<PromptLogprob>)>);

/// A step's logprob host buffers: sampled, top ids, top logprobs, `k`, and
/// per row whether it sampled and how many top entries it asked for.
type LogprobBuffers<'py> =
    (Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, usize, Vec<i64>, Vec<i64>);

/// Little-endian scalars of a host buffer's bytes.
fn le_i64(b: &[u8]) -> impl Iterator<Item = i64> + '_ {
    b.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c))
}

fn le_f32(b: &[u8]) -> impl Iterator<Item = f32> + '_ {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c))
}

fn check_len(b: &[u8], unit: usize, what: &str) -> PyResult<()> {
    if !b.len().is_multiple_of(unit) {
        return Err(PyValueError::new_err(format!("{what}: {} bytes is not a multiple of {unit}", b.len())));
    }
    Ok(())
}

/// `(grid, width, extra)` (see [`token_rows`]), told apart from the
/// `(rows, logprobs, prompt)` triple by its integer width.
fn is_grid(t: &Bound<'_, PyTuple>) -> bool {
    t.len() == 3
        && t.get_item(0).is_ok_and(|x| x.is_instance_of::<PyBytes>())
        && t.get_item(1).is_ok_and(|x| x.is_instance_of::<pyo3::types::PyInt>())
}

/// A collected step's token rows, as the runner hands them over:
/// * the host buffer of the sampled tokens, int64 bytes, one token per row;
/// * `(grid, width, extra)` for a speculative step: `grid` holds int64 rows
///   of `width` columns, `[committed count, consumed input, tokens...]`,
///   and `extra` int64 one-token rows that follow them;
/// * a list of rows, or a flat list with one token per row.
fn token_rows(v: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<i32>>> {
    if let Ok(b) = v.cast::<PyBytes>() {
        let b = b.as_bytes();
        check_len(b, 8, "token buffer")?;
        return Ok(le_i64(b).map(|t| vec![t as i32]).collect());
    }
    if let Ok(t) = v.cast::<PyTuple>()
        && is_grid(t)
    {
        let (grid, width, extra): (Bound<'_, PyBytes>, usize, Bound<'_, PyBytes>) = t.extract()?;
        let (grid, extra) = (grid.as_bytes(), extra.as_bytes());
        if width < 2 || !grid.len().is_multiple_of(8 * width) {
            return Err(PyValueError::new_err(format!("token grid of {} bytes, width {width}", grid.len())));
        }
        check_len(extra, 8, "extra token rows")?;
        let mut rows = Vec::with_capacity(grid.len() / (8 * width) + extra.len() / 8);
        for row in grid.chunks_exact(8 * width) {
            let vals: Vec<i64> = le_i64(row).collect();
            let n = usize::try_from(vals[0]).ok().filter(|&n| n <= width - 2).ok_or_else(|| {
                PyValueError::new_err(format!("token grid row commits {} of {} tokens", vals[0], width - 2))
            })?;
            rows.push(vals[2..2 + n].iter().map(|&t| t as i32).collect());
        }
        rows.extend(le_i64(extra).map(|t| vec![t as i32]));
        return Ok(rows);
    }
    match v.extract::<Vec<i32>>() {
        Ok(flat) => Ok(flat.into_iter().map(|t| vec![t]).collect()),
        Err(_) => v.extract(),
    }
}

/// Per-row logprobs: a list of `None` or `(logprob, top ids, top logprobs)`,
/// or the step's host buffers `(sampled, ids, vals, k, samples, counts)`:
/// f32 bytes of each row's logprob, int64 and f32 bytes of `k` top ids and
/// logprobs per row, and per row whether it sampled and how many top
/// entries it asked for (negative: none). A row that did not sample, or
/// asked for none, has `None`.
fn logprob_rows(v: &Bound<'_, PyAny>) -> PyResult<Vec<Option<LogprobRow>>> {
    let Ok(t) = v.cast::<PyTuple>() else {
        return v.extract();
    };
    let (sampled, ids, vals, k, samples, counts): LogprobBuffers<'_> = t.extract()?;
    let (sampled, ids, vals) = (sampled.as_bytes(), ids.as_bytes(), vals.as_bytes());
    check_len(sampled, 4, "sampled logprobs")?;
    let n = sampled.len() / 4;
    if ids.len() != 8 * k * n || vals.len() != 4 * k * n || samples.len() > n || counts.len() != samples.len() {
        return Err(PyValueError::new_err(format!(
            "logprob buffers for {n} rows of {k}: {} id and {} value bytes, {} rows of flags",
            ids.len(), vals.len(), samples.len()
        )));
    }
    let sampled: Vec<f32> = le_f32(sampled).collect();
    Ok((0..samples.len())
        .map(|i| {
            let want = usize::try_from(counts[i]).ok().filter(|_| samples[i] != 0)?;
            let take = want.min(k);
            let top_ids = le_i64(&ids[8 * k * i..8 * (k * i + take)]).map(|x| x as u32).collect();
            let top_vals = le_f32(&vals[4 * k * i..4 * (k * i + take)]).map(f64::from).collect();
            Some((f64::from(sampled[i]), top_ids, top_vals))
        })
        .collect())
}

fn err(e: EngineError) -> PyErr {
    PyRuntimeError::new_err(e.0)
}

impl From<EngineError> for PyErr {
    fn from(e: EngineError) -> Self {
        err(e)
    }
}

pyo3::create_exception!(gllm._engine_core, HandoffRejected, PyRuntimeError);
pyo3::create_exception!(gllm._engine_core, HandoffUnknown, PyRuntimeError);

#[pyclass(module = "gllm._engine_core", unsendable)]
pub struct EngineCore {
    core: Core,
    /// Top-k of a request that bounds none.
    vocab_size: i32,
}

/// A `Runner` backed by a Python object with `launch(plan)` (the plan's
/// [`BatchPlan::encode`] bytes),
/// `collect(step)`, `speculate(seq_ids, reqs, ctx)` and `can_chain(seq_ids, top_ks)`. The
/// first Python error is kept and re-raised once the core returns.
struct PyRunner<'a, 'py> {
    obj: &'a Bound<'py, PyAny>,
    failure: Option<PyErr>,
}

impl PyRunner<'_, '_> {
    fn call<T>(&mut self, r: PyResult<T>, what: &str) -> crate::Result<T> {
        r.map_err(|e| {
            self.failure.get_or_insert(e);
            EngineError(format!("runner.{what} failed"))
        })
    }
}

impl Runner for PyRunner<'_, '_> {
    fn launch(&mut self, plan: &BatchPlan) -> crate::Result<()> {
        let data = PyBytes::new(self.obj.py(), &plan.encode());
        let r = self.obj.call_method1("launch", (data,));
        self.call(r, "launch").map(|_| ())
    }

    /// The runner returns its rows (see [`token_rows`]). With logprobs it
    /// returns `(rows, logprobs, prompt)`: logprobs as [`logprob_rows`]
    /// reads them, and `[(row, prompt logprobs), ...]`.
    fn collect(&mut self, step: u64) -> crate::Result<Collected> {
        let r = self.obj.call_method1("collect", (step,)).and_then(|v| {
            let parts = match v.cast::<PyTuple>() {
                Ok(t) if !is_grid(t) => t,
                _ => return Ok(Collected::tokens(token_rows(&v)?)),
            };
            let (r, logprobs, prompt): CollectParts<'_> = parts.extract()?;
            let rows = token_rows(&r)?;
            let logprobs = logprob_rows(&logprobs)?;
            let mut by_row = vec![None; if prompt.is_empty() { 0 } else { rows.len() }];
            for (i, p) in prompt {
                if i >= by_row.len() {
                    return Err(PyValueError::new_err(format!("prompt logprobs for row {i} of {}", rows.len())));
                }
                by_row[i] = Some(p);
            }
            Ok(Collected { rows, logprobs, prompt: by_row })
        });
        self.call(r, "collect")
    }

    fn speculate(&mut self, seq_ids: &[u64], reqs: &[u32], ctx: &[usize]) -> crate::Result<bool> {
        let r = self.obj
            .call_method1("speculate", (seq_ids.to_vec(), reqs.to_vec(), ctx.to_vec()))
            .and_then(|v| v.extract());
        self.call(r, "speculate")
    }

    fn can_chain(&mut self, seq_ids: &[u64], top_ks: &[i32]) -> crate::Result<bool> {
        let r = self.obj
            .call_method1("can_chain", (seq_ids.to_vec(), top_ks.to_vec()))
            .and_then(|v| v.extract());
        self.call(r, "can_chain")
    }
}

fn with_runner(
    runner: &Bound<'_, PyAny>,
    f: impl FnOnce(&mut dyn Runner) -> crate::Result<()>,
) -> PyResult<()> {
    let mut rn = PyRunner { obj: runner, failure: None };
    let result = f(&mut rn);
    match (result, rn.failure) {
        (_, Some(e)) => Err(e),
        (Ok(()), None) => Ok(()),
        (Err(e), None) => Err(err(e)),
    }
}

impl EngineCore {
    /// A request's resolved sampling settings, rejecting a top-k that keeps
    /// no token.
    fn sampling(&self, seq_id: u64, temperature: f64, top_p: f64, top_k: i64) -> PyResult<(f32, f32, i32)> {
        let sampling = crate::sampling::resolve(temperature, top_p, top_k, self.vocab_size);
        if sampling.2 < 1 {
            return Err(PyValueError::new_err(format!(
                "request {seq_id}: top-k {top_k} with a vocabulary of {}", self.vocab_size)));
        }
        Ok(sampling)
    }
}

#[pymethods]
impl EngineCore {
    #[new]
    #[pyo3(signature = (*, page_size, num_pages, prefix_cache, maxd, maxp,
        max_num_batched_tokens, minp, iterp, init_new_token_ratio,
        min_new_token_ratio, schedule_method, pp_size=1, world_size=1, spec_k=0,
        spec_max_batch=0, collect_lag=1, kv_span=1, state_span=0, snapshot_stride=1,
        state_kind="ssm", reserved_pages=Vec::new(), table_rows=0, snapshot_alignment=0,
        vocab_size=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        page_size: usize,
        num_pages: usize,
        prefix_cache: bool,
        maxd: usize,
        maxp: usize,
        max_num_batched_tokens: usize,
        minp: usize,
        iterp: usize,
        init_new_token_ratio: f64,
        min_new_token_ratio: f64,
        schedule_method: &str,
        pp_size: usize,
        world_size: usize,
        spec_k: usize,
        spec_max_batch: usize,
        collect_lag: usize,
        kv_span: usize,
        state_span: usize,
        snapshot_stride: usize,
        state_kind: &str,
        reserved_pages: Vec<u32>,
        table_rows: usize,
        snapshot_alignment: usize,
        vocab_size: i32,
    ) -> PyResult<Self> {
        let kind = match state_kind {
            "ssm" => StateKind::Ssm,
            "compressor" => StateKind::Compressor,
            _ => return Err(PyValueError::new_err(format!("unknown state kind {state_kind:?}"))),
        };
        let method = ScheduleMethod::parse(schedule_method)
            .ok_or_else(|| PyValueError::new_err(format!("unknown schedule method {schedule_method:?}")))?;
        let cfg = Config {
            page_size,
            num_pages,
            kv_span,
            // A hybrid model passes the arena span of one state block.
            state: (state_span > 0).then_some(StateConfig {
                kind, span: state_span, snapshot_stride, snapshot_alignment,
            }),
            reserved_pages,
            prefix_cache,
            maxd,
            maxp,
            max_num_batched_tokens,
            minp,
            iterp,
            init_new_token_ratio,
            min_new_token_ratio,
            method,
            pp_size,
            world_size,
            spec_k,
            spec_max_batch,
            collect_lag,
            table_rows,
        };
        Ok(Self { core: Core::new(cfg).map_err(err)?, vocab_size })
    }

    #[pyo3(signature = (seq_id, tokens, finish_tokens, output_len, ignore_eos,
        *, hash_prompt=None, logprobs=-1, prompt_logprobs=-1, temperature=0.0, top_p=1.0, top_k=-1, repetition_penalty=1.0, mrope_delta=0, media=Vec::new(),
        placeholders=None, segments=Vec::new(), report_prompt=false, remote_spans=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn add_request(
        &mut self,
        seq_id: u64,
        tokens: Vec<i32>,
        finish_tokens: Vec<i32>,
        output_len: usize,
        ignore_eos: bool,
        hash_prompt: Option<Vec<i64>>,
        logprobs: i32,
        prompt_logprobs: i32,
        temperature: f64,
        top_p: f64,
        top_k: i64,
        repetition_penalty: f32,
        mrope_delta: i64,
        media: Vec<(u64, usize, usize, usize)>,
        placeholders: Option<(Vec<u32>, Vec<u32>, Vec<u32>)>,
        segments: Vec<i64>,
        report_prompt: bool,
        remote_spans: Vec<(usize, usize)>,
    ) -> PyResult<()> {
        let sampling = self.sampling(seq_id, temperature, top_p, top_k)?;
        let (pos, item, row) = placeholders.unwrap_or_default();
        let layout = MediaLayout { pos, item, row, segments };
        let extras = Extras {
            hash_prompt, logprobs, prompt_logprobs, sampling, repetition_penalty, mrope_delta, media, layout,
            report_prompt, remote_spans,
        };
        self.core
            .add_request(seq_id, tokens, finish_tokens, output_len, ignore_eos, extras)
            .map_err(err)
    }

    /// Admit a decoded front-end request straight from its record: no Python
    /// copy of its prompt. A request with media passes its prepared layout
    /// as `add_request` takes it.
    #[pyo3(signature = (req, *, mrope_delta=0, media=Vec::new(), placeholders=None, segments=Vec::new(), remote_spans=Vec::new()))]
    fn add_wire_request(
        &mut self,
        req: PyRef<'_, WireRequest>,
        mrope_delta: i64,
        media: Vec<(u64, usize, usize, usize)>,
        placeholders: Option<(Vec<u32>, Vec<u32>, Vec<u32>)>,
        segments: Vec<i64>,
        remote_spans: Vec<(usize, usize)>,
    ) -> PyResult<()> {
        let r = &req.req;
        let (pos, item, row) = placeholders.unwrap_or_default();
        let extras = Extras {
            hash_prompt: r.hash_token_ids.clone(),
            logprobs: r.logprobs.map_or(-1, |n| n as i32),
            prompt_logprobs: r.prompt_logprobs.map_or(-1, |n| n as i32),
            sampling: self.sampling(r.seq_id, r.temperature, r.top_p, req.top_k())?,
            repetition_penalty: r.repetition_penalty as f32,
            mrope_delta,
            media,
            layout: MediaLayout { pos, item, row, segments },
            // The front end submitted placeholders an encoder expands.
            report_prompt: r.disagg_items.is_some(),
            remote_spans,
        };
        self.core
            .add_request(
                r.seq_id, r.token_ids.clone(), r.finish_tokens.clone(), r.output_len as usize,
                r.ignore_eos, extras,
            )
            .map_err(err)
    }

    /// Admit a plain greedy prompt for synchronous handoff.
    #[pyo3(signature = (seq_id, tokens, finish_tokens, output_len, ignore_eos=false))]
    fn add_pd_prefill(
        &mut self, seq_id: u64, tokens: Vec<i32>, finish_tokens: Vec<i32>,
        output_len: usize, ignore_eos: bool,
    ) -> PyResult<()> {
        self.core.add_pd_prefill(seq_id, tokens, finish_tokens, output_len, ignore_eos).map_err(err)
    }

    /// The ready (seq_id, source step) ticket, scoped to this core.
    fn pd_ready(&self) -> Option<(u64, u64)> {
        self.core.pd_ready()
    }

    /// Pin P until a matching definitive reply. Pages are local to P.
    fn pd_export(&mut self, ticket: (u64, u64), attempt: u128) -> PyResult<(Vec<u32>, PdPrompt)> {
        self.core.pd_export(ticket, attempt).map_err(err)
    }

    fn pd_resolve(&mut self, ticket: (u64, u64), attempt: u128, committed: bool) -> PyResult<()> {
        self.core.pd_resolve(ticket, attempt, committed).map_err(err)
    }

    /// A synchronous receive must return None or raise after all writes stop.
    /// Raise HandoffUnknown if completion cannot be established.
    fn pd_import(&mut self, seq_id: u64, prompt: PdPrompt, receive: &Bound<'_, PyAny>) -> PyResult<bool> {
        let capacity = self.core.kv.num_pages;
        let outcome = self.core.pd_import(seq_id, prompt, |pages, n, size| {
            match receive.call1((pages.to_vec(), n, size, capacity)) {
                Ok(value) if value.is_none() => Ok(()),
                Ok(_) => Err(CopyFailure::Unknown(HandoffUnknown::new_err("synchronous KV copy must return None"))),
                Err(e) if e.is_instance_of::<HandoffUnknown>(receive.py()) => Err(CopyFailure::Unknown(e)),
                Err(e) => Err(CopyFailure::Stopped(e)),
            }
        })?;
        match outcome {
            ImportOutcome::Rejected(reason) => Err(HandoffRejected::new_err(reason.0)),
            ImportOutcome::NoSpace => Ok(false),
            ImportOutcome::Committed => Ok(true),
        }
    }

    /// Rows `[0, rows)` of media item `idx` of request `seq_id` landed
    /// from an outside encoder; `done` when all of them did.
    fn media_landed(&mut self, seq_id: u64, idx: usize, rows: usize, done: bool) {
        self.core.media_landed(seq_id, idx, rows, done);
    }

    /// Bound a request's prefill at `limit` tokens; `None` lifts the bound.
    #[pyo3(signature = (seq_id, limit))]
    fn set_prefill_limit(&mut self, seq_id: u64, limit: Option<usize>) {
        self.core.set_prefill_limit(seq_id, limit);
    }

    /// Describe each step's multimodal prefill rows in its plan: which ids
    /// are media placeholders, whether positions are three-axis rotary
    /// ones, video frames per rotary time step, and whether the MTP head
    /// embeds media rows too.
    #[pyo3(signature = (placeholders, mrope, tokens_per_second=1.0, mtp=false))]
    fn set_mm_rows(&mut self, placeholders: Vec<i32>, mrope: bool, tokens_per_second: f64, mtp: bool) {
        self.core.set_mm_rows(MmRowsConfig { placeholders, mrope, tokens_per_second, mtp });
    }

    /// Register the group whose slots hold encoded media rows, `rows` per
    /// slot of `span` pages. Items are cached by content and shared across
    /// prompts; `remote` ones are filled by an encoder outside the plans.
    #[pyo3(signature = (span, rows, remote=false))]
    fn register_mm(&mut self, span: usize, rows: usize, remote: bool) -> PyResult<()> {
        self.core.register_mm(span, rows, remote).map_err(err)
    }

    /// Claim media item `idx` (content `key`, `count` slots) of request
    /// `seq_id`, admitted or not yet, for an encoder outside the plans:
    /// `(cached, slots, zero, ops)`, or `None` when the arena is full. A
    /// cached item needs no write; otherwise the item stays pinned until
    /// `unpin`, and the media slots `zero` and state commands `ops` (`(src,
    /// dst)`) run, in that order, before the encoder writes.
    #[allow(clippy::type_complexity)]
    fn claim_media(
        &mut self,
        seq_id: u64,
        idx: u32,
        key: u64,
        count: usize,
    ) -> PyResult<Option<(bool, Vec<u32>, Vec<u32>, Vec<(i64, u32)>)>> {
        self.core.claim_media(seq_id, idx, key, count).map_err(err)
    }

    /// No encoder writes item `idx` of request `seq_id` any more; `ok` when
    /// all its rows landed.
    fn unpin(&mut self, seq_id: u64, idx: u32, ok: bool) -> PyResult<()> {
        self.core.kv.unpin(seq_id, idx, ok).map_err(err)
    }

    /// `(seq_id, item index)` an outside encoder must fill again.
    fn take_media_wants(&mut self) -> Vec<(u64, u32)> {
        self.core.kv.take_media_wants()
    }

    /// Media slots in use; cached items no request holds are not counted.
    fn media_slots(&self) -> usize {
        self.core.kv.mm_busy()
    }

    fn add_aborts(&mut self, ids: Vec<u64>) {
        self.core.add_aborts(ids);
    }

    /// One worker iteration against `runner`.
    fn tick(&mut self, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        let core = &mut self.core;
        with_runner(runner, |rn| core.tick(rn))
    }

    /// Collect every launched step and release every deferred page.
    fn drain_all(&mut self, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        let core = &mut self.core;
        with_runner(runner, |rn| core.drain_all(rn))
    }

    /// `[(seq_ids, tokens, free_ids, errors), ...]` since the last call.
    #[allow(clippy::type_complexity)]
    fn take_outputs(&mut self) -> Vec<(Vec<u64>, Vec<Vec<i32>>, Vec<u64>, Vec<(u64, String)>)> {
        self.core
            .take_outputs()
            .into_iter()
            .map(|o| (o.seq_ids, o.tokens, o.free_ids, o.errors))
            .collect()
    }

    /// Outputs since the last call, one `(bytes, free_ids)` per package:
    /// the front-end message and the requests it retires.
    fn take_output_packages<'py>(&mut self, py: Python<'py>) -> Vec<(Bound<'py, PyBytes>, Vec<u64>)> {
        self.core
            .take_outputs()
            .into_iter()
            .map(|o| (PyBytes::new(py, &crate::wire::encode_output(&o)), o.free_ids))
            .collect()
    }

    /// Forget the prefix cache and cached media items (their memory is about
    /// to be discarded); only on an idle core. Returns the slots dropped.
    fn drop_cached_contents(&mut self) -> PyResult<usize> {
        self.core.drop_cached_contents().map_err(err)
    }

    /// Request slots released since the last plan; see `BatchPlan.released`.
    fn take_released(&mut self) -> Vec<u32> {
        self.core.take_released()
    }

    /// Requests forgotten without a plan ever admitting them; see
    /// `Core::take_dropped`.
    fn take_dropped(&mut self) -> Vec<u64> {
        self.core.take_dropped()
    }

    fn idle(&self) -> bool {
        self.core.idle()
    }

    /// `(tokens, pending, computed, page_table)` of a live request.
    fn request_state(&self, seq_id: u64) -> Option<(Vec<i32>, usize, usize, Vec<u32>)> {
        self.core
            .request(seq_id)
            .map(|r| (r.tokens.clone(), r.pending, r.computed, r.page_table.clone()))
    }

    /// Raise if a structural invariant of the core is broken (tests only).
    fn check(&self) -> PyResult<()> {
        self.core.check().map_err(err)
    }

    fn num_free_pages(&self) -> usize {
        self.core.kv.num_free()
    }

    fn num_live_requests(&self) -> usize {
        self.core.num_live_requests()
    }

    fn num_preempted(&self) -> usize {
        self.core.num_preempted
    }

    /// `(speculative launches, drains leaving speculation, microseconds in
    /// those drains)`.
    #[getter]
    fn spec_stats(&self) -> (u64, u64, u64) {
        self.core.spec_stats
    }

    /// `(drafts, accepted draft tokens, per-position accept counts)` of the
    /// verify rows collected since the last call.
    fn take_spec_accept(&mut self) -> (u64, u64, Vec<u64>) {
        let a = std::mem::take(&mut self.core.spec_accept);
        (a.drafts, a.accepted, a.per_pos)
    }

    #[getter]
    fn cache_stats(&self) -> (usize, usize) {
        (self.core.kv.num_allocated_pages, self.core.kv.num_hit_pages)
    }
}

/// The front-end message for one package, as the core encodes it.
#[pyfunction]
#[pyo3(signature = (seq_ids, tokens, free_ids, errors, logprobs=Vec::new(), prompt_logprobs=Vec::new()))]
fn encode_output<'py>(
    py: Python<'py>,
    seq_ids: Vec<u64>,
    tokens: Vec<Vec<i32>>,
    free_ids: Vec<u64>,
    errors: Vec<(u64, String)>,
    logprobs: Vec<Option<LogprobRow>>,
    prompt_logprobs: Vec<(u64, Vec<PromptLogprob>)>,
) -> Bound<'py, PyBytes> {
    let out = crate::plan::Output {
        seq_ids, tokens, free_ids, errors, logprobs, prompt_logprobs, ..Default::default()
    };
    PyBytes::new(py, &crate::wire::encode_output(&out))
}

#[pymodule]
fn _engine_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EngineCore>()?;
    m.add("HandoffRejected", m.py().get_type::<HandoffRejected>())?;
    m.add("HandoffUnknown", m.py().get_type::<HandoffUnknown>())?;
    m.add_class::<crate::python_arena::ArenaCore>()?;
    m.add_class::<crate::python_arena::MediaStaging>()?;
    m.add_class::<crate::python_follower::Followers>()?;
    m.add_class::<crate::python_follower::FollowerSeq>()?;
    m.add_function(wrap_pyfunction!(crate::python_staging::encode_host_rows, m)?)?;
    m.add_function(wrap_pyfunction!(crate::python_staging::mla_context_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(crate::python_staging::pack_sampling, m)?)?;
    m.add_function(wrap_pyfunction!(crate::python_staging::sampling_params, m)?)?;
    m.add_function(wrap_pyfunction!(encode_output, m)?)?;
    m.add_class::<WireRequest>()?;
    m.add_function(wrap_pyfunction!(crate::python_wire::decode_input, m)?)?;
    Ok(())
}
