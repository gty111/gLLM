//! A later pipeline stage's request records (`gllm._engine_core.Followers`).
//!
//! The first stage's engine core admits a request to a slot and ships its
//! immutable fields once (a msgpack [`Register`]); the plans then name it by
//! slot.
//! A later stage keeps one [`FollowerSeq`] per registered request and maps
//! the plans' slots to them here, so applying a plan's releases and
//! admissions and listing its rows' records needs no Python loop.

use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::python_wire::structured_tuple;
use crate::wire_in::{Register, Structured, decode_registers};

/// A later stage's record of one request: every field of a
/// `GenerationSequence` the sampler, the repetition-penalty mask and prompt
/// logprobs read there. `token_ids` is the prompt when the stage seeds a
/// repetition-penalty mask from it, else `None`.
#[pyclass(module = "gllm._engine_core", dict, weakref)]
pub struct FollowerSeq {
    #[pyo3(get)]
    seq_id: u64,
    #[pyo3(get)]
    prompt_len: usize,
    #[pyo3(get)]
    finish_tokens: Vec<i64>,
    #[pyo3(get)]
    ignore_eos: bool,
    #[pyo3(get)]
    output_len: usize,
    #[pyo3(get)]
    temperature: f64,
    #[pyo3(get)]
    top_p: f64,
    #[pyo3(get)]
    top_k: i64,
    #[pyo3(get)]
    repetition_penalty: f64,
    #[pyo3(get)]
    raw_prompt_len: usize,
    /// The compiled output constraint, which the worker builds from
    /// [`FollowerSeq::structured`].
    #[pyo3(get, set)]
    structured_output: Py<PyAny>,
    structured: Option<Structured>,
    #[pyo3(get)]
    token_ids: Option<Vec<i64>>,
    /// The request slot it holds, while admitted.
    #[pyo3(get, set, name = "_req")]
    req: Option<u32>,
}

impl FollowerSeq {
    fn from_register(py: Python<'_>, reg: Register) -> Self {
        FollowerSeq {
            seq_id: reg.seq_id,
            prompt_len: reg.prompt_len,
            finish_tokens: reg.finish_tokens,
            ignore_eos: reg.ignore_eos,
            output_len: reg.output_len,
            temperature: reg.temperature,
            top_p: reg.top_p,
            top_k: reg.top_k,
            repetition_penalty: reg.repetition_penalty,
            raw_prompt_len: reg.raw_prompt_len,
            structured_output: py.None(),
            structured: reg.structured,
            token_ids: reg.keep_prompt.then_some(reg.prompt_token_ids),
            req: None,
        }
    }
}

#[pymethods]
impl FollowerSeq {
    /// The raw output constraint, as `WireRequest.structured`, or `None`.
    #[getter]
    fn structured<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        structured_tuple(py, self.structured.as_ref())
    }

    /// Media are prepared on the first stage only.
    #[getter]
    fn mm_contents(&self, py: Python<'_>) -> Py<PyAny> {
        py.None()
    }
}

fn i64s<'a>(b: &'a [u8], what: &str) -> PyResult<impl Iterator<Item = i64> + 'a> {
    if !b.len().is_multiple_of(8) {
        return Err(PyValueError::new_err(format!("{what}: {} bytes is not a multiple of 8", b.len())));
    }
    Ok(b.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)))
}

fn slot(x: i64, what: &str) -> PyResult<usize> {
    usize::try_from(x).map_err(|_| PyValueError::new_err(format!("{what}: slot {x}")))
}

/// A later stage's records by request id, and which one each request slot
/// holds.
#[pyclass(module = "gllm._engine_core", unsendable)]
#[derive(Default)]
pub struct Followers {
    records: HashMap<u64, Py<FollowerSeq>>,
    by_req: Vec<Option<u64>>,
}

impl Followers {
    fn holder(&self, req: usize) -> Option<u64> {
        self.by_req.get(req).copied().flatten()
    }

    /// Forget `seq_id`: its record and the slot it held, if it held one.
    fn take(&mut self, py: Python<'_>, seq_id: u64) -> (Option<Py<FollowerSeq>>, Option<u32>) {
        let Some(rec) = self.records.remove(&seq_id) else {
            return (None, None);
        };
        let req = rec.borrow(py).req;
        let held = req.filter(|&r| self.holder(r as usize) == Some(seq_id));
        if let Some(r) = held {
            self.by_req[r as usize] = None;
        }
        (Some(rec), held)
    }
}

#[pymethods]
impl Followers {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Keep the records of msgpack-encoded `Register`s; returns them.
    fn register(&mut self, py: Python<'_>, registers: &[u8]) -> PyResult<Vec<Py<FollowerSeq>>> {
        decode_registers(registers)
            .map_err(PyValueError::new_err)?
            .into_iter()
            .map(|reg| {
                let rec = Py::new(py, FollowerSeq::from_register(py, reg))?;
                let seq_id = rec.borrow(py).seq_id;
                self.records.insert(seq_id, rec.clone_ref(py));
                Ok(rec)
            })
            .collect()
    }

    fn get(&self, py: Python<'_>, seq_id: u64) -> Option<Py<FollowerSeq>> {
        self.records.get(&seq_id).map(|r| r.clone_ref(py))
    }

    /// Forget a request released between plans: `(record, slot)`, either
    /// `None` when unknown or not holding one.
    fn evict(&mut self, py: Python<'_>, seq_id: u64) -> (Option<Py<FollowerSeq>>, Option<u32>) {
        self.take(py, seq_id)
    }

    fn active_count(&self) -> usize {
        self.records.len()
    }

    /// Apply a plan, given its host fields as int64 bytes: the slots it
    /// releases, then the payload's msgpack `Register`s, then its admitted
    /// `(slot, request id)` pairs; and list each row's record by slot. Returns `(released, admitted, rows)`: `(request id, slot)` of
    /// each released request, `(slot, record)` of each admitted one, and the
    /// rows' records.
    #[allow(clippy::type_complexity)]
    fn follow<'py>(
        &mut self,
        py: Python<'py>,
        released: &[u8],
        registers: &[u8],
        admitted: &[u8],
        reqs: &[u8],
    ) -> PyResult<(Vec<(u64, u32)>, Vec<(u32, Py<FollowerSeq>)>, Bound<'py, PyList>)> {
        let mut gone = Vec::new();
        for r in i64s(released, "released")? {
            let r = slot(r, "released")?;
            let seq_id = self
                .holder(r)
                .ok_or_else(|| PyValueError::new_err(format!("plan releases empty slot {r}")))?;
            if let (_, Some(held)) = self.take(py, seq_id) {
                gone.push((seq_id, held));
            }
        }
        if !registers.is_empty() {
            self.register(py, registers)?;
        }
        let pairs: Vec<i64> = i64s(admitted, "admitted")?.collect();
        if !pairs.len().is_multiple_of(2) {
            return Err(PyValueError::new_err("admitted: odd number of words"));
        }
        let mut new = Vec::with_capacity(pairs.len() / 2);
        for p in pairs.as_chunks::<2>().0 {
            let (r, seq_id) = (slot(p[0], "admitted")?, p[1] as u64);
            let rec = self
                .records
                .get(&seq_id)
                .ok_or_else(|| PyValueError::new_err(format!("plan admits unregistered request {seq_id}")))?
                .clone_ref(py);
            rec.borrow_mut(py).req = Some(r as u32);
            if self.by_req.len() <= r {
                self.by_req.resize(r + 1, None);
            }
            self.by_req[r] = Some(seq_id);
            new.push((r as u32, rec));
        }
        let rows = PyList::empty(py);
        for r in i64s(reqs, "req")? {
            let r = slot(r, "req")?;
            let seq_id = self
                .holder(r)
                .ok_or_else(|| PyValueError::new_err(format!("plan row names empty slot {r}")))?;
            rows.append(&self.records[&seq_id])?;
        }
        Ok((gone, new, rows))
    }
}
