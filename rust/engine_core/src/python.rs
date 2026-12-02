//! Python bindings: `gllm._engine_core.EngineCore`.

use crate::config::{Config, ScheduleMethod};
use crate::plan::BatchPlan;
use crate::sched::Core;
use crate::EngineError;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn err(e: EngineError) -> PyErr {
    PyRuntimeError::new_err(e.0)
}

#[pyclass(module = "gllm._engine_core", unsendable)]
pub struct EngineCore {
    core: Core,
}

/// Calls `drain(step_ids) -> [[token, ...], ...]`, keeping a Python error
/// to re-raise once the core returns.
fn with_drain<T>(
    py: Python<'_>,
    drain: &Bound<'_, PyAny>,
    f: impl FnOnce(&mut crate::sched::Drain<'_>) -> crate::Result<T>,
) -> PyResult<T> {
    let mut failure: Option<PyErr> = None;
    let result = {
        let mut cb = |steps: &[u64]| -> crate::Result<Vec<Vec<i32>>> {
            let r = drain
                .call1((steps.to_vec(),))
                .and_then(|v| v.extract::<Vec<Vec<i32>>>());
            r.map_err(|e| {
                failure = Some(e);
                EngineError("drain callback failed".into())
            })
        };
        f(&mut cb)
    };
    let _ = py;
    match (result, failure) {
        (_, Some(e)) => Err(e),
        (Ok(v), None) => Ok(v),
        (Err(e), None) => Err(err(e)),
    }
}

fn plan_dict<'py>(py: Python<'py>, p: BatchPlan) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("step", p.step)?;
    d.set_item("num_decode", p.num_decode)?;
    d.set_item("req", p.req)?;
    d.set_item("ctx", p.ctx)?;
    d.set_item("qlen", p.qlen)?;
    d.set_item("device_input", p.device_input)?;
    d.set_item("samples", p.samples)?;
    d.set_item("tokens", p.tokens)?;
    d.set_item("admitted", p.admitted)?;
    d.set_item("page_reset", p.page_reset)?;
    d.set_item("page_req", p.page_req)?;
    d.set_item("page_offset", p.page_offset)?;
    d.set_item("page_count", p.page_count)?;
    d.set_item("pages", p.pages)?;
    d.set_item("released", p.released)?;
    Ok(d)
}

#[pymethods]
impl EngineCore {
    #[new]
    #[pyo3(signature = (*, page_size, num_pages, prefix_cache, maxd, maxp,
        max_num_batched_tokens, minp, iterp, init_new_token_ratio,
        min_new_token_ratio, schedule_method, pp_size=1, world_size=1))]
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
    ) -> PyResult<Self> {
        let method = ScheduleMethod::parse(schedule_method)
            .ok_or_else(|| PyValueError::new_err(format!("unknown schedule method {schedule_method:?}")))?;
        let cfg = Config {
            page_size,
            num_pages,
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
        };
        Ok(Self { core: Core::new(cfg).map_err(err)? })
    }

    fn add_request(
        &mut self,
        seq_id: u64,
        tokens: Vec<i32>,
        finish_tokens: Vec<i32>,
        output_len: usize,
        ignore_eos: bool,
    ) -> PyResult<()> {
        self.core
            .add_request(seq_id, tokens, finish_tokens, output_len, ignore_eos)
            .map_err(err)
    }

    fn add_aborts(&mut self, ids: Vec<u64>) {
        self.core.add_aborts(ids);
    }

    fn check_aborts(&mut self, py: Python<'_>, drain: &Bound<'_, PyAny>) -> PyResult<()> {
        let core = &mut self.core;
        with_drain(py, drain, |d| core.check_aborts(d))
    }

    fn build(&mut self, py: Python<'_>, drain: &Bound<'_, PyAny>) -> PyResult<bool> {
        let core = &mut self.core;
        with_drain(py, drain, |d| core.build(d))
    }

    fn drain(&mut self, py: Python<'_>, drain: &Bound<'_, PyAny>) -> PyResult<()> {
        let core = &mut self.core;
        with_drain(py, drain, |d| core.drain(d))
    }

    fn launch<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.core.launch().map_err(err)? {
            Some(p) => Ok(Some(plan_dict(py, p)?)),
            None => Ok(None),
        }
    }

    fn complete(&mut self, step: u64, tokens: Vec<i32>) -> PyResult<()> {
        self.core.complete(step, &tokens).map_err(err)
    }

    /// `[(seq_ids, tokens, free_ids, errors), ...]` since the last call.
    #[allow(clippy::type_complexity)]
    fn take_outputs(&mut self) -> Vec<(Vec<u64>, Vec<i32>, Vec<u64>, Vec<(u64, String)>)> {
        self.core
            .take_outputs()
            .into_iter()
            .map(|o| (o.seq_ids, o.tokens, o.free_ids, o.errors))
            .collect()
    }

    fn in_flight_steps(&self) -> Vec<u64> {
        self.core.in_flight_steps()
    }

    fn has_prefetched(&self) -> bool {
        self.core.has_prefetched()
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

#[pymodule]
fn _engine_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EngineCore>()?;
    Ok(())
}
