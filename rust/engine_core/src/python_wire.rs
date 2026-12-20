//! The worker's decode of a front-end input message
//! (`gllm._engine_core.decode_input`).
//!
//! A request decodes into a [`WireRequest`]: its prompt and settings stay
//! here, and the engine core admits it straight from the record
//! (`EngineCore.add_wire_request`). The worker reads the same attributes
//! off it as off a `GenerationSequence`, and prepares a request's media in
//! Python (tensors in the media arena, processors) onto it.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyTuple};

use crate::wire_in::{self, MediaItem, Tensor};

/// One decoded request, the worker's record of it until it finishes.
///
/// The prompt and settings live here. The worker sets the compiled output
/// constraint (`structured_output`, from the raw `structured`) and, for a
/// request with media, the prepared `mm_contents`; the media preparation
/// may replace the prompt (`token_ids`, `prompt_len`, `raw_prompt_len`,
/// `output_len`) and set `hash_token_ids`. Other attributes go to the instance dict.
#[pyclass(module = "gllm._engine_core", dict, weakref)]
pub struct WireRequest {
    pub(crate) req: wire_in::Request,
    #[pyo3(get, set)]
    prompt_len: usize,
    #[pyo3(get, set)]
    raw_prompt_len: usize,
    #[pyo3(get, set)]
    structured_output: Py<PyAny>,
    #[pyo3(get, set)]
    mm_contents: Py<PyAny>,
    /// `[(modality, ref)]` of a request whose media an encoder service
    /// prepares, else `None`.
    #[pyo3(get, set)]
    mm_items: Py<PyAny>,
}

impl WireRequest {
    fn new(py: Python<'_>, req: wire_in::Request) -> Self {
        let n = req.token_ids.len();
        WireRequest {
            req,
            prompt_len: n,
            raw_prompt_len: n,
            structured_output: py.None(),
            mm_contents: py.None(),
            mm_items: py.None(),
        }
    }

    /// The front end sends `top_k <= 0` for no limit; the samplers spell it
    /// -1, and a greedy request keeps one token.
    pub(crate) fn top_k(&self) -> i64 {
        if self.req.temperature == 0.0 {
            1
        } else if self.req.top_k <= 0 {
            -1
        } else {
            self.req.top_k
        }
    }
}

fn tensor<'py>(py: Python<'py>, t: &Tensor) -> PyResult<Bound<'py, PyTuple>> {
    (
        t.name.as_str(),
        t.dtype.as_str(),
        t.shape.clone(),
        t.batched,
        PyBytes::new(py, &t.data),
        t.offset,
    )
        .into_pyobject(py)
}

fn tensors<'py>(py: Python<'py>, ts: &[Tensor]) -> PyResult<Bound<'py, PyList>> {
    PyList::new(py, ts.iter().map(|t| tensor(py, t)).collect::<PyResult<Vec<_>>>()?)
}

fn items<'py>(py: Python<'py>, items: &Option<Vec<MediaItem>>) -> PyResult<Option<Bound<'py, PyList>>> {
    let Some(items) = items else { return Ok(None) };
    let rows = items
        .iter()
        .map(|m| {
            let ts = m.tensors.as_deref().map(|ts| tensors(py, ts)).transpose()?;
            let hash = m.hash.as_deref().map(|h| PyBytes::new(py, h));
            (m.modality.as_str(), m.reference.as_deref(), ts, hash).into_pyobject(py)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Some(PyList::new(py, rows)?))
}

#[pymethods]
impl WireRequest {
    #[getter]
    fn seq_id(&self) -> u64 {
        self.req.seq_id
    }

    /// Rebuild a pickled record (see `__getnewargs__`).
    #[new]
    fn py_new(py: Python<'_>, data: &[u8]) -> PyResult<Self> {
        Ok(Self::new(py, wire_in::Request::decode(data).map_err(PyValueError::new_err)?))
    }

    fn __getnewargs__<'py>(&self, py: Python<'py>) -> (Bound<'py, PyBytes>,) {
        (PyBytes::new(py, &self.req.encode()),)
    }

    fn __getstate__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let dict = slf.getattr("__dict__")?;
        let me = slf.borrow();
        (
            me.prompt_len,
            me.raw_prompt_len,
            me.structured_output.clone_ref(py),
            me.mm_contents.clone_ref(py),
            me.mm_items.clone_ref(py),
            dict,
        )
            .into_pyobject(py)
    }

    #[allow(clippy::type_complexity)]
    fn __setstate__(
        slf: &Bound<'_, Self>,
        state: (usize, usize, Py<PyAny>, Py<PyAny>, Py<PyAny>, Bound<'_, PyAny>),
    ) -> PyResult<()> {
        let (prompt_len, raw_prompt_len, structured_output, mm_contents, mm_items, dict) = state;
        {
            let mut me = slf.borrow_mut();
            me.prompt_len = prompt_len;
            me.raw_prompt_len = raw_prompt_len;
            me.structured_output = structured_output;
            me.mm_contents = mm_contents;
            me.mm_items = mm_items;
        }
        slf.getattr("__dict__")?.call_method1("update", (dict,))?;
        Ok(())
    }

    /// The prompt, as a new list on every read.
    #[getter]
    fn token_ids(&self) -> Vec<i32> {
        self.req.token_ids.clone()
    }

    #[setter]
    fn set_token_ids(&mut self, ids: Vec<i32>) {
        self.req.token_ids = ids;
    }

    fn __len__(&self) -> usize {
        self.req.token_ids.len()
    }

    #[getter]
    fn finish_tokens(&self) -> Vec<i32> {
        self.req.finish_tokens.clone()
    }

    /// The output budget; disaggregation resolves it again once the
    /// prompt's media are expanded.
    #[getter]
    fn output_len(&self) -> u64 {
        self.req.output_len
    }

    #[setter]
    fn set_output_len(&mut self, n: u64) {
        self.req.output_len = n;
    }

    #[getter]
    fn requested_output_len(&self) -> Option<u64> {
        self.req.requested_output_len
    }

    #[getter]
    fn model_max_length(&self) -> u64 {
        self.req.model_max_length
    }

    #[getter]
    fn ignore_eos(&self) -> bool {
        self.req.ignore_eos
    }

    #[getter]
    fn temperature(&self) -> f64 {
        self.req.temperature
    }

    #[getter]
    fn top_p(&self) -> f64 {
        self.req.top_p
    }

    #[getter(top_k)]
    fn get_top_k(&self) -> i64 {
        self.top_k()
    }

    #[getter]
    fn repetition_penalty(&self) -> f64 {
        self.req.repetition_penalty
    }

    #[getter]
    fn logprobs_enabled(&self) -> bool {
        self.req.logprobs.is_some()
    }

    #[getter]
    fn num_top_logprobs(&self) -> u32 {
        self.req.logprobs.unwrap_or(0)
    }

    #[getter]
    fn prompt_logprobs_enabled(&self) -> bool {
        self.req.prompt_logprobs.is_some()
    }

    #[getter]
    fn num_prompt_logprobs(&self) -> u32 {
        self.req.prompt_logprobs.unwrap_or(0)
    }

    /// The prompt as the prefix cache keys it, when it differs (media).
    #[getter]
    fn hash_token_ids(&self) -> Option<Vec<i64>> {
        self.req.hash_token_ids.clone()
    }

    #[setter]
    fn set_hash_token_ids(&mut self, ids: Option<Vec<i64>>) {
        self.req.hash_token_ids = ids;
    }

    /// Whether the request has media for the worker to prepare.
    #[getter]
    fn has_media(&self) -> bool {
        self.req.has_media()
    }

    /// The raw output constraint: `(schema, tag, think_start, think_end,
    /// thinking, allow_think_start, prefix_tail)`, or `None`.
    #[getter]
    fn structured<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        structured_tuple(py, self.req.structured.as_ref())
    }

    /// `[(modality, ref, tensors, hash)]` with tensors `[(name, dtype,
    /// shape, batched, data, offset)]`, or `None`.
    #[getter]
    fn media<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        items(py, &self.req.media)
    }

    #[getter]
    fn disagg_items<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        items(py, &self.req.disagg_items)
    }

    #[getter]
    fn media_tensors<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        self.req.media_tensors.as_deref().map(|ts| tensors(py, ts)).transpose()
    }

    /// `(table, delta)`, or `None`.
    #[getter]
    fn mrope(&self) -> Option<(Vec<i64>, i64)> {
        self.req.mrope.as_ref().map(|m| (m.table.clone(), m.delta))
    }
}

/// Decode one front-end message: `(requests, aborts, control, log)` with
/// `control` `(cmd, tags)` or `None`.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn decode_input(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Py<WireRequest>>, Vec<u64>, Option<(String, Option<Vec<String>>)>, Option<bool>)> {
    // Any contiguous byte buffer (bytes, a zmq frame, a memoryview) is read
    // in place.
    let buf = PyBuffer::<u8>::get(data)?;
    let cells = buf
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("input message must be a contiguous byte buffer"))?;
    // SAFETY: `ReadOnlyCell<u8>` is a transparent wrapper of `u8`. `buf`
    // keeps the export alive, and the GIL is held while the slice is read
    // (decoding runs no Python code and copies everything it keeps), so the
    // bytes cannot change or go away under it.
    let bytes = unsafe { std::slice::from_raw_parts(cells.as_ptr().cast::<u8>(), cells.len()) };
    let msg = wire_in::decode_input(bytes).map_err(PyValueError::new_err)?;
    drop(buf);
    let requests = msg
        .requests
        .into_iter()
        .map(|req| Py::new(py, WireRequest::new(py, req)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((requests, msg.aborts, msg.control.map(|c| (c.cmd, c.tags)), msg.log))
}

/// An output constraint as `(schema, tag, think_start, think_end, thinking,
/// allow_think_start, prefix_tail)`.
pub(crate) fn structured_tuple<'py>(
    py: Python<'py>,
    s: Option<&crate::wire_in::Structured>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    s.map(|s| {
        (
            s.schema.as_deref(),
            s.tag.as_deref(),
            s.think_start,
            s.think_end,
            s.thinking,
            s.allow_think_start,
            s.prefix_tail.clone(),
        )
            .into_pyobject(py)
    })
    .transpose()
}
