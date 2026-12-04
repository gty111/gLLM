//! Python bindings: `gllm._engine_core.EngineCore`.

use crate::config::{Config, ScheduleMethod, StateConfig, StateKind};
use crate::request::Extras;
use crate::plan::{BatchPlan, StateOp};
use crate::sched::{Core, Runner};
use crate::EngineError;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

fn err(e: EngineError) -> PyErr {
    PyRuntimeError::new_err(e.0)
}

#[pyclass(module = "gllm._engine_core", unsendable)]
pub struct EngineCore {
    core: Core,
}

/// A `Runner` backed by a Python object with `launch(plan)`,
/// `collect(step)`, `speculate(seq_ids)` and `can_chain(seq_ids)`. The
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
        let r = plan_dict(self.obj.py(), plan).and_then(|d| self.obj.call_method1("launch", (d,)));
        self.call(r, "launch").map(|_| ())
    }

    /// The runner returns a list of rows, or for a one-token step a flat
    /// list with one token per row.
    fn collect(&mut self, step: u64) -> crate::Result<Vec<Vec<i32>>> {
        let r = self.obj.call_method1("collect", (step,)).and_then(|v| {
            match v.extract::<Vec<i32>>() {
                Ok(flat) => Ok(flat.into_iter().map(|t| vec![t]).collect()),
                Err(_) => v.extract(),
            }
        });
        self.call(r, "collect")
    }

    fn speculate(&mut self, seq_ids: &[u64]) -> crate::Result<bool> {
        let r = self.obj.call_method1("speculate", (seq_ids.to_vec(),)).and_then(|v| v.extract());
        self.call(r, "speculate")
    }

    fn can_chain(&mut self, seq_ids: &[u64]) -> crate::Result<bool> {
        let r = self.obj.call_method1("can_chain", (seq_ids.to_vec(),)).and_then(|v| v.extract());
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

fn le_bytes<'py>(py: Python<'py>, v: &[i64]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    PyBytes::new(py, &out)
}

/// Columns of a staged row; the runner's `RowField` layout, whose last
/// three columns only speculative rows use.
const ROW_W: usize = 8;

/// A one-token step's input, packed for the runner: per row
/// `[ctx, qlen, start, table row, pages, 0, 0, 0]` and the input ids
/// (`-(req + 1)` names `last_token[req]`).
fn staged<'py>(py: Python<'py>, p: &BatchPlan) -> PyResult<Bound<'py, PyTuple>> {
    let n = p.req.len();
    let mut meta = Vec::with_capacity(n * ROW_W);
    let mut ids = Vec::with_capacity(p.tokens.len() + n);
    let (mut start, mut at) = (0i64, 0usize);
    for i in 0..n {
        let qlen = p.qlen[i] as usize;
        meta.extend_from_slice(&[p.ctx[i] as i64, qlen as i64, start, p.row[i] as i64, p.row_pages[i] as i64, 0, 0, 0]);
        start += qlen as i64;
        if p.device_input[i] {
            ids.push(-(p.req[i] as i64 + 1));
        } else {
            ids.extend(p.tokens[at..at + qlen].iter().map(|&t| t as i64));
            at += qlen;
        }
    }
    // Temperature, top-p (f32) and top-k (i32), each a run of `n`.
    let mut sampling = Vec::with_capacity(12 * n);
    for &(t, _, _) in &p.sampling {
        sampling.extend_from_slice(&t.to_le_bytes());
    }
    for &(_, top_p, _) in &p.sampling {
        sampling.extend_from_slice(&top_p.to_le_bytes());
    }
    for &(_, _, k) in &p.sampling {
        sampling.extend_from_slice(&k.to_le_bytes());
    }
    PyTuple::new(py, [le_bytes(py, &meta), le_bytes(py, &ids), PyBytes::new(py, &sampling)])
}

/// Device page-table writes `[rows..., cols..., pages...]`.
fn table_writes<'py>(py: Python<'py>, p: &BatchPlan) -> Bound<'py, PyBytes> {
    let mut table = Vec::with_capacity(3 * p.table_row.len());
    table.extend(p.table_row.iter().map(|&x| x as i64));
    table.extend(p.table_col.iter().map(|&x| x as i64));
    table.extend(p.table_page.iter().map(|&x| x as i64));
    le_bytes(py, &table)
}

fn plan_dict<'py>(py: Python<'py>, p: &BatchPlan) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("step", p.step)?;
    if !p.row.is_empty() && p.decode_width == 1 {
        d.set_item("staged", staged(py, p)?)?;
    }
    if !p.table_row.is_empty() {
        d.set_item("table_writes", table_writes(py, p))?;
    }
    d.set_item("num_decode", p.num_decode)?;
    d.set_item("decode_width", p.decode_width)?;
    d.set_item("chain", p.chain)?;
    d.set_item("req", &p.req)?;
    d.set_item("row", &p.row)?;
    d.set_item("ctx", &p.ctx)?;
    d.set_item("qlen", &p.qlen)?;
    d.set_item("device_input", &p.device_input)?;
    d.set_item("samples", &p.samples)?;
    d.set_item("tokens", &p.tokens)?;
    d.set_item("admitted", &p.admitted)?;
    d.set_item("page_reset", &p.page_reset)?;
    d.set_item("page_req", &p.page_req)?;
    d.set_item("page_offset", &p.page_offset)?;
    d.set_item("page_count", &p.page_count)?;
    d.set_item("pages", &p.pages)?;
    d.set_item("state_req", &p.state_req)?;
    d.set_item("state_blocks", &p.state_blocks)?;
    // `(src, dst)`: a restore from snapshot `src`, or a reset when `src` is -1.
    let ops: Vec<(i64, u32)> = p
        .state_ops
        .iter()
        .map(|op| match *op {
            StateOp::Reset(dst) => (-1, dst),
            StateOp::Restore { src, dst } => (src as i64, dst),
        })
        .collect();
    d.set_item("state_ops", ops)?;
    d.set_item("snapshot", &p.snapshot)?;
    d.set_item("released", &p.released)?;
    Ok(d)
}

#[pymethods]
impl EngineCore {
    #[new]
    #[pyo3(signature = (*, page_size, num_pages, prefix_cache, maxd, maxp,
        max_num_batched_tokens, minp, iterp, init_new_token_ratio,
        min_new_token_ratio, schedule_method, pp_size=1, world_size=1, spec_k=0,
        spec_max_batch=0, collect_lag=1, kv_span=1, state_span=0, snapshot_stride=1,
        state_kind="ssm", reserved_pages=Vec::new(), table_rows=0))]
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
            state: (state_span > 0).then_some(StateConfig { kind, span: state_span, snapshot_stride }),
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
        Ok(Self { core: Core::new(cfg).map_err(err)? })
    }

    #[pyo3(signature = (seq_id, tokens, finish_tokens, output_len, ignore_eos,
        *, hash_prompt=None, prompt_logprobs=false, sampling=(1.0, 1.0, 1), host_output=false))]
    #[allow(clippy::too_many_arguments)]
    fn add_request(
        &mut self,
        seq_id: u64,
        tokens: Vec<i32>,
        finish_tokens: Vec<i32>,
        output_len: usize,
        ignore_eos: bool,
        hash_prompt: Option<Vec<i64>>,
        prompt_logprobs: bool,
        sampling: (f32, f32, i32),
        host_output: bool,
    ) -> PyResult<()> {
        let extras = Extras { hash_prompt, prompt_logprobs, sampling, host_output };
        self.core
            .add_request(seq_id, tokens, finish_tokens, output_len, ignore_eos, extras)
            .map_err(err)
    }

    /// Bound a request's prefill at `limit` tokens; `None` lifts the bound.
    #[pyo3(signature = (seq_id, limit))]
    fn set_prefill_limit(&mut self, seq_id: u64, limit: Option<usize>) {
        self.core.set_prefill_limit(seq_id, limit);
    }

    /// Register an arena group the runner claims directly (`span` pages per
    /// slot); returns its id for `allocate_pages` / `free_pages`.
    fn register_pages(&mut self, span: usize) -> PyResult<usize> {
        self.core.kv.register_extra(span).map_err(err)
    }

    /// `count` slots of a registered group, or `None` when the arena is full.
    fn allocate_pages(&mut self, group: usize, count: usize) -> PyResult<Option<Vec<u32>>> {
        self.core.kv.alloc_extra(group, count).map_err(err)
    }

    fn free_pages(&mut self, group: usize, slots: Vec<u32>) -> PyResult<()> {
        self.core.kv.free_extra(group, slots).map_err(err)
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

    /// Outputs since the last call, one entry per package. A package the
    /// core can encode is `(bytes, free_ids)`, ready for the front end;
    /// one naming a `host_output` request is
    /// `(None, seq_ids, tokens, free_ids, errors)` for the worker to complete.
    fn take_output_packages<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        self.core
            .take_outputs()
            .into_iter()
            .map(|o| {
                if o.host {
                    (py.None(), o.seq_ids, o.tokens, o.free_ids, o.errors).into_pyobject(py)
                } else {
                    let data = PyBytes::new(py, &crate::wire::encode_output(&o));
                    (data, o.free_ids).into_pyobject(py)
                }
            })
            .collect()
    }

    /// Forget the prefix cache (its memory is about to be discarded); only
    /// on an idle core. Returns the number of pages dropped.
    fn drop_cached_contents(&mut self) -> PyResult<usize> {
        self.core.drop_cached_contents().map_err(err)
    }

    /// Request slots released since the last plan; see `BatchPlan.released`.
    fn take_released(&mut self) -> Vec<u32> {
        self.core.take_released()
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

    fn num_free_pages(&self) -> usize {
        self.core.kv.num_free()
    }

    fn num_live_requests(&self) -> usize {
        self.core.num_live_requests()
    }

    fn num_preempted(&self) -> usize {
        self.core.num_preempted
    }

    #[getter]
    fn cache_stats(&self) -> (usize, usize) {
        (self.core.kv.num_allocated_pages, self.core.kv.num_hit_pages)
    }
}

/// The front-end message for one package without per-token extras.
#[pyfunction]
fn encode_output<'py>(
    py: Python<'py>,
    seq_ids: Vec<u64>,
    tokens: Vec<Vec<i32>>,
    free_ids: Vec<u64>,
    errors: Vec<(u64, String)>,
) -> Bound<'py, PyBytes> {
    let out = crate::plan::Output { seq_ids, tokens, free_ids, errors, host: false };
    PyBytes::new(py, &crate::wire::encode_output(&out))
}

#[pymodule]
fn _engine_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EngineCore>()?;
    m.add_class::<crate::python_arena::ArenaCore>()?;
    m.add_function(wrap_pyfunction!(encode_output, m)?)?;
    Ok(())
}
