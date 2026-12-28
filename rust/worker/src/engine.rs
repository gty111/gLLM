//! Python bindings: `gllm._worker.EngineCore`.

use gllm_engine_core::config::{Config, ScheduleMethod, StateConfig, StateKind};
use gllm_engine_core::mm_rows::{MediaLayout, MmRowsConfig};
use gllm_engine_core::request::Extras;
use gllm_protocol::{LogprobRow, MediaItem, PromptLogprob};

use gllm_engine_core::plan::{BatchPlan, Collected};
use gllm_engine_core::sched::handoff::{CopyFailure, ImportOutcome, PdPrompt};
use gllm_engine_core::sched::{Core, Runner};
use gllm_engine_core::EngineError;
use crate::media::{MediaPlacement, encoder_calls};
use crate::record::{Records, Request};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};

/// Tokens per row of a step.
type TokenRows = Vec<Vec<i32>>;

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
    matches!(t.len(), 3 | 4)
        && t.get_item(0).is_ok_and(|x| x.is_instance_of::<PyBytes>())
        && t.get_item(1).is_ok_and(|x| x.is_instance_of::<pyo3::types::PyInt>())
}

/// A collected step's token rows, as the runner hands them over:
/// * the host buffer of the sampled tokens, int64 bytes, one token per row;
/// * `(grid, width, extra)` for a speculative step: `grid` holds int64 rows
///   of `width` columns, `[committed count, consumed input, tokens...]`,
///   and `extra` int64 one-token rows that follow them;
/// * `(grid, width, extra, k)` from a runner that drafts ahead: the last `k`
///   columns hold the row's drafts, -1 for a row without any;
/// * a list of rows, or a flat list with one token per row.
///
/// Returns the rows and, if the runner sent any, each row's drafts.
fn token_rows(v: &Bound<'_, PyAny>) -> PyResult<(TokenRows, TokenRows)> {
    let mut drafts = Vec::new();
    if let Ok(b) = v.cast::<PyBytes>() {
        let b = b.as_bytes();
        check_len(b, 8, "token buffer")?;
        return Ok((le_i64(b).map(|t| vec![t as i32]).collect(), drafts));
    }
    if let Ok(t) = v.cast::<PyTuple>()
        && is_grid(t)
    {
        let (grid, width, extra): (Bound<'_, PyBytes>, usize, Bound<'_, PyBytes>) =
            t.get_slice(0, 3).extract()?;
        let k: usize = if t.len() == 4 { t.get_item(3)?.extract()? } else { 0 };
        let (grid, extra) = (grid.as_bytes(), extra.as_bytes());
        if width < 2 + k || !grid.len().is_multiple_of(8 * width) {
            return Err(PyValueError::new_err(format!("token grid of {} bytes, width {width}", grid.len())));
        }
        check_len(extra, 8, "extra token rows")?;
        let mut rows = Vec::with_capacity(grid.len() / (8 * width) + extra.len() / 8);
        for row in grid.chunks_exact(8 * width) {
            let vals: Vec<i64> = le_i64(row).collect();
            let n = usize::try_from(vals[0]).ok().filter(|&n| n <= width - 2 - k).ok_or_else(|| {
                PyValueError::new_err(format!("token grid row commits {} of {} tokens", vals[0], width - 2 - k))
            })?;
            if k > 0 {
                let row = &vals[width - k..];
                drafts.push(if row[0] < 0 { Vec::new() } else { row.iter().map(|&t| t as i32).collect() });
            }
            rows.push(vals[2..2 + n].iter().map(|&t| t as i32).collect());
        }
        rows.extend(le_i64(extra).map(|t| vec![t as i32]));
        return Ok((rows, drafts));
    }
    let rows = match v.extract::<Vec<i32>>() {
        Ok(flat) => flat.into_iter().map(|t| vec![t]).collect(),
        Err(_) => v.extract()?,
    };
    Ok((rows, drafts))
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

pyo3::create_exception!(gllm._worker, HandoffRejected, PyRuntimeError, "A handoff refused before any KV was written.");
pyo3::create_exception!(gllm._worker, HandoffUnknown, PyRuntimeError, "A handoff whose outcome cannot be established.");

#[pyclass(module = "gllm._worker", unsendable)]
pub struct EngineCore {
    pub(crate) core: Core,
    pub(crate) records: Records,
    /// Top-k of a request that bounds none.
    vocab_size: i32,
    /// Rows of input one encoder call takes.
    pub(crate) encode_budget: usize,
}

/// A `Runner` backed by a Python object with `launch(plan, released,
/// admitted, rows, encodes)` (see [`Runner::launch`]), `collect(step)`, `speculate(seq_ids, reqs, ctx)` and `can_chain(seq_ids, top_ks)`. The
/// first Python error is kept and re-raised once the core returns.
pub(crate) struct PyRunner<'a, 'py> {
    pub(crate) obj: &'a Bound<'py, PyAny>,
    pub(crate) records: &'a mut Records,
    /// Rows of input one encoder call takes.
    pub(crate) encode_budget: usize,
    pub(crate) failure: Option<PyErr>,
}

impl PyRunner<'_, '_> {
    pub(crate) fn call<T>(&mut self, r: PyResult<T>, what: &str) -> gllm_engine_core::Result<T> {
        r.map_err(|e| {
            self.failure.get_or_insert(e);
            EngineError(format!("runner.{what} failed"))
        })
    }
}

impl Runner for PyRunner<'_, '_> {
    /// The runner gets the plan's [`BatchPlan::encode`] bytes and what its
    /// slots mean: `(request id, slot)` of each released request, `(slot,
    /// record)` of each admitted one, each row's record, and the encoder calls
    /// (see [`Encode`]).
    fn launch(&mut self, plan: &BatchPlan) -> gllm_engine_core::Result<()> {
        let py = self.obj.py();
        let r = resolve(py, self.records, plan, self.encode_budget).and_then(|(released, admitted, rows, encodes)| {
            let data = PyBytes::new(py, &plan.encode());
            self.obj.call_method1("launch", (data, released, admitted, rows, encodes))
        });
        self.call(r, "launch").map(|_| ())
    }

    /// The runner returns its rows (see [`token_rows`]). With logprobs it
    /// returns `(rows, logprobs, prompt)`: logprobs as [`logprob_rows`]
    /// reads them, and `[(row, prompt logprobs), ...]`.
    fn collect(&mut self, step: u64) -> gllm_engine_core::Result<Collected> {
        let r = self.obj.call_method1("collect", (step,)).and_then(|v| {
            let parts = match v.cast::<PyTuple>() {
                Ok(t) if !is_grid(t) => t,
                _ => {
                    let (rows, drafts) = token_rows(&v)?;
                    return Ok(Collected { rows, drafts, ..Default::default() });
                }
            };
            let (r, logprobs, prompt): CollectParts<'_> = parts.extract()?;
            let (rows, drafts) = token_rows(&r)?;
            let logprobs = logprob_rows(&logprobs)?;
            let mut by_row = vec![None; if prompt.is_empty() { 0 } else { rows.len() }];
            for (i, p) in prompt {
                if i >= by_row.len() {
                    return Err(PyValueError::new_err(format!("prompt logprobs for row {i} of {}", rows.len())));
                }
                by_row[i] = Some(p);
            }
            Ok(Collected { rows, logprobs, prompt: by_row, drafts })
        });
        self.call(r, "collect")
    }

    fn speculate(&mut self, seq_ids: &[u64], reqs: &[u32], ctx: &[usize]) -> gllm_engine_core::Result<bool> {
        let r = self.obj
            .call_method1("speculate", (seq_ids.to_vec(), reqs.to_vec(), ctx.to_vec()))
            .and_then(|v| v.extract());
        self.call(r, "speculate")
    }

    fn can_chain(&mut self, seq_ids: &[u64], top_ks: &[i32]) -> gllm_engine_core::Result<bool> {
        let r = self.obj
            .call_method1("can_chain", (seq_ids.to_vec(), top_ks.to_vec()))
            .and_then(|v| v.extract());
        self.call(r, "can_chain")
    }
}

/// A media item to encode: `(record, item, rows, media slots)`.
pub(crate) type Encode = (Py<Request>, u32, usize, Vec<u32>);

pub(crate) type Resolved = (
    Vec<(u64, u32)>,
    Vec<(u32, Py<Request>)>,
    Vec<Py<Request>>,
    Vec<Vec<Encode>>,
);

/// Apply a plan's releases and admissions to the records, name its rows, and
/// split the media it encodes into calls of `encode_budget` rows.
pub(crate) fn resolve(
    py: Python<'_>,
    records: &mut Records,
    plan: &BatchPlan,
    encode_budget: usize,
) -> PyResult<Resolved> {
    let released = plan.released.iter().map(|&r| Ok((records.release(py, r)?, r))).collect::<PyResult<_>>()?;
    let admitted =
        plan.admitted.iter().map(|&(r, seq_id)| Ok((r, records.admit(py, r, seq_id)?))).collect::<PyResult<_>>()?;
    let rows = plan.req.iter().map(|&r| records.at(py, r)).collect::<PyResult<_>>()?;
    let encodes = plan
        .mm_alloc
        .iter()
        .map(|(r, item, slots)| {
            let record = records.at(py, *r)?;
            let media = record.borrow(py).req.media.as_ref().and_then(|m| m.get(*item as usize)).map(MediaItem::outline);
            let rows = media.as_ref().map_or(0, MediaItem::rows);
            Ok((media, (record, *item, rows, slots.clone())))
        })
        .collect::<PyResult<_>>()?;
    Ok((released, admitted, rows, encoder_calls(encodes, encode_budget)))
}

fn with_runner(
    runner: &Bound<'_, PyAny>,
    records: &mut Records,
    encode_budget: usize,
    f: impl FnOnce(&mut dyn Runner) -> gllm_engine_core::Result<()>,
) -> PyResult<()> {
    let mut rn = PyRunner { obj: runner, records, encode_budget, failure: None };
    let result = f(&mut rn);
    finish(result, rn.failure)
}

/// The outcome of running the core: a runner's Python error first.
pub(crate) fn finish(result: gllm_engine_core::Result<()>, failure: Option<PyErr>) -> PyResult<()> {
    match (result, failure) {
        (_, Some(e)) => Err(e),
        (Ok(()), None) => Ok(()),
        (Err(e), None) => Err(err(e)),
    }
}

impl EngineCore {
    pub(crate) fn admit(&mut self, py: Python<'_>, record: Py<Request>, at: MediaPlacement) -> PyResult<()> {
        let req = record.borrow(py);
        let r = &req.req;
        let (pos, item, row) = at.placeholders;
        let extras = Extras {
            hash_prompt: r.hash_token_ids.as_ref().map(|ids| ids.iter().map(|&t| i64::from(t)).collect()),
            logprobs: r.logprobs.map_or(-1, |n| n as i32),
            prompt_logprobs: r.prompt_logprobs.map_or(-1, |n| n as i32),
            sampling: self.sampling(r.seq_id, r.temperature, r.top_p, req.top_k())?,
            repetition_penalty: r.repetition_penalty as f32,
            mrope_delta: at.mrope_delta,
            media: at.items,
            layout: MediaLayout { pos, item, row, segments: at.segments },
            // The front end submitted placeholders an encoder expands.
            report_prompt: r.disagg_items.is_some(),
            remote_spans: at.remote_spans,
        };
        self.core
            .add_request(
                r.seq_id, core_tokens(&r.token_ids), core_tokens(&r.finish_tokens), r.output_len as usize,
                r.ignore_eos, extras,
            )
            .map_err(err)?;
        let seq_id = r.seq_id;
        drop(req);
        self.records.insert(seq_id, record);
        Ok(())
    }

    /// No request is left, in any state.
    pub(crate) fn is_empty(&self) -> bool {
        self.core.idle() && self.core.num_live_requests() == 0
    }

    /// A request's resolved sampling settings, rejecting a top-k that keeps
    /// no token.
    fn sampling(&self, seq_id: u64, temperature: f64, top_p: f64, top_k: i64) -> PyResult<(f32, f32, i32)> {
        let sampling = gllm_engine_core::sampling::resolve(temperature, top_p, top_k, self.vocab_size);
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
        spec_max_batch=0, max_len=0, collect_lag=1, kv_span=1, state_span=0, snapshot_stride=1,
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
        max_len: usize,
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
            max_len,
            collect_lag,
            table_rows,
        };
        Ok(Self {
            core: Core::new(cfg).map_err(err)?,
            records: Records::default(),
            vocab_size,
            encode_budget: max_num_batched_tokens,
        })
    }

    /// Admit a request. The core reads its prompt and settings off the
    /// record, which it keeps until the request's release. One with media
    /// passes where they go (see [`MediaPlacement`]).
    #[pyo3(signature = (record, *, mrope_delta=0, media=Vec::new(), placeholders=None, segments=Vec::new(), remote_spans=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn add_request(
        &mut self,
        py: Python<'_>,
        record: Py<Request>,
        mrope_delta: i64,
        media: Vec<(u64, usize, usize, usize)>,
        placeholders: Option<(Vec<u32>, Vec<u32>, Vec<u32>)>,
        segments: Vec<i64>,
        remote_spans: Vec<(usize, usize)>,
    ) -> PyResult<()> {
        let placeholders = placeholders.unwrap_or_default();
        self.admit(py, record, MediaPlacement { items: media, placeholders, mrope_delta, segments, remote_spans })
    }

    /// Admit a greedy text request whose decode another worker takes over
    /// (see `gllm.workers.pd_worker`). The core must be idle.
    fn add_pd_prefill(&mut self, py: Python<'_>, record: Py<Request>) -> PyResult<()> {
        let req = record.borrow(py);
        let r = &req.req;
        if r.temperature != 0.0 || r.repetition_penalty != 1.0 || r.has_media() || r.disagg_items.is_some()
            || r.logprobs.is_some() || r.prompt_logprobs.is_some() || r.structured.is_some()
        {
            return Err(PyValueError::new_err("a handoff requires greedy text without logprobs or constraints"));
        }
        let seq_id = r.seq_id;
        self.core
            .add_pd_prefill(
                seq_id, core_tokens(&r.token_ids), core_tokens(&r.finish_tokens), r.output_len as usize, r.ignore_eos,
            )
            .map_err(err)?;
        drop(req);
        self.records.insert(seq_id, record);
        Ok(())
    }

    /// The ready `(seq_id, source step)` ticket, scoped to this core.
    fn pd_ready(&self) -> Option<(u64, u64)> {
        self.core.pd_ready()
    }

    /// The pages holding the prompt's KV, and what the peer needs to go on.
    /// Pins them until [`Self::pd_resolve`] with the same `attempt`.
    fn pd_export(&mut self, ticket: (u64, u64), attempt: u128) -> PyResult<(Vec<u32>, PdPrompt)> {
        self.core.pd_export(ticket, attempt).map_err(err)
    }

    fn pd_resolve(&mut self, ticket: (u64, u64), attempt: u128, committed: bool) -> PyResult<()> {
        self.core.pd_resolve(ticket, attempt, committed).map_err(err)
    }

    /// Take over a prefilled request: `receive(pages, prompt length, page
    /// size, slots)` returns `None` once its KV landed, or raises after all
    /// writes stopped; `HandoffUnknown` if that cannot be established.
    /// `False` when the prompt does not fit.
    fn pd_import(
        &mut self,
        py: Python<'_>,
        seq_id: u64,
        prompt: PdPrompt,
        receive: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let slots = self.core.kv.num_pages;
        let (history, stops, budget, ignore_eos, _) = &prompt;
        let ids = |tokens: &[i32]| tokens.iter().map(|&t| t as u32).collect::<Vec<_>>();
        // As the source admitted it: the first sample is output.
        let req = gllm_protocol::Request {
            seq_id,
            token_ids: ids(history.split_last().map_or(&[], |(_, prompt)| prompt)),
            finish_tokens: ids(stops),
            output_len: *budget as u64,
            ignore_eos: *ignore_eos,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        let record = Py::new(py, Request::new(py, req))?;
        let outcome = self.core.pd_import(seq_id, prompt, |pages, n, size| {
            match receive.call1((pages.to_vec(), n, size, slots)) {
                Ok(value) if value.is_none() => Ok(()),
                Ok(_) => Err(CopyFailure::Unknown(HandoffUnknown::new_err("synchronous KV copy must return None"))),
                Err(e) if e.is_instance_of::<HandoffUnknown>(py) => Err(CopyFailure::Unknown(e)),
                Err(e) => Err(CopyFailure::Stopped(e)),
            }
        });
        match outcome.map_err(err)? {
            ImportOutcome::Rejected(reason) => Err(HandoffRejected::new_err(reason.0)),
            ImportOutcome::NoSpace => Ok(false),
            ImportOutcome::CopyFailed(e) => Err(e),
            ImportOutcome::Committed => {
                self.records.insert(seq_id, record);
                Ok(true)
            }
        }
    }

    /// Rows `[0, rows)` of media item `idx` of request `seq_id` landed
    /// from an outside encoder; `done` when all of them did.
    pub(crate) fn media_landed(&mut self, seq_id: u64, idx: usize, rows: usize, done: bool) {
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
    pub(crate) fn claim_media(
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
    pub(crate) fn unpin(&mut self, seq_id: u64, idx: u32, ok: bool) -> PyResult<()> {
        self.core.kv.unpin(seq_id, idx, ok).map_err(err)
    }

    /// `(seq_id, item index)` an outside encoder must fill again.
    pub(crate) fn take_media_wants(&mut self) -> Vec<(u64, u32)> {
        self.core.kv.take_media_wants()
    }

    /// Media slots in use; cached items no request holds are not counted.
    pub(crate) fn media_slots(&self) -> usize {
        self.core.kv.mm_busy()
    }

    pub(crate) fn add_aborts(&mut self, ids: Vec<u64>) {
        self.core.add_aborts(ids);
    }

    /// One worker iteration against `runner`.
    fn tick(&mut self, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        let core = &mut self.core;
        with_runner(runner, &mut self.records, self.encode_budget, |rn| core.tick(rn))
    }

    /// Collect every launched step and release every deferred page.
    fn drain_all(&mut self, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        let core = &mut self.core;
        with_runner(runner, &mut self.records, self.encode_budget, |rn| core.drain_all(rn))
    }

    /// `[(seq_ids, tokens, free_ids, errors), ...]` since the last call.
    #[allow(clippy::type_complexity)]
    fn take_outputs(&mut self) -> Vec<(Vec<u64>, Vec<Vec<u32>>, Vec<u64>, Vec<(u64, String)>)> {
        self.core
            .take_outputs()
            .into_iter()
            .map(|o| (o.seq_ids, o.tokens, o.finished, o.errors.into_iter().collect()))
            .collect()
    }

    /// Outputs since the last call, each as its front-end message.
    fn take_output_packages<'py>(&mut self, py: Python<'py>) -> Vec<Bound<'py, PyBytes>> {
        self.core.take_outputs().iter().map(|o| PyBytes::new(py, &o.encode())).collect()
    }

    /// Forget the prefix cache and cached media items (their memory is about
    /// to be discarded); only on an idle core. Returns the slots dropped.
    fn drop_cached_contents(&mut self) -> PyResult<usize> {
        self.core.drop_cached_contents().map_err(err)
    }

    /// `(request id, slot)` of each request released since the last plan;
    /// see `BatchPlan.released`.
    pub(crate) fn take_released(&mut self, py: Python<'_>) -> PyResult<Vec<(u64, u32)>> {
        let slots = self.core.take_released();
        slots.into_iter().map(|r| Ok((self.records.release(py, r)?, r))).collect()
    }

    /// Requests forgotten without a plan ever admitting them; see
    /// `Core::take_dropped`.
    pub(crate) fn take_dropped(&mut self, py: Python<'_>) -> Vec<u64> {
        let dropped = self.core.take_dropped();
        for &seq_id in &dropped {
            self.records.forget(py, seq_id);
        }
        dropped
    }

    /// Requests the core holds a record of.
    fn num_records(&self) -> usize {
        self.records.len()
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

/// Front-end token ids as the core holds them.
fn core_tokens(ids: &[u32]) -> Vec<i32> {
    ids.iter().map(|&t| t as i32).collect()
}
