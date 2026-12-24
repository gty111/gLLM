//! The worker's record of a request (`gllm._worker.Request`) and the table
//! that holds them.
//!
//! A first-stage rank decodes the record from the front end's message; a
//! later pipeline stage from the first stage's [`Register`]. Records stay as
//! admitted: progress lives in the engine core. The plans name a request by
//! the slot it holds, and [`Records`] resolves those.

use std::collections::HashMap;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyTuple};

use gllm_protocol::{Input, MediaItem, Register, Structured, Tensor};

/// One request, from its arrival to its release.
///
/// The worker sets the compiled output constraint (`structured_output`, from
/// the raw `structured`) and, for a request with media, the prepared
/// `mm_contents`. An admission that expands the prompt replaces `token_ids`
/// (`prompt_len` follows), `hash_token_ids` and `output_len`. Other
/// attributes go to the instance dict.
#[pyclass(module = "gllm._worker", dict, weakref)]
pub struct Request {
    pub(crate) req: gllm_protocol::Request,
    /// Tokens of the prompt, also where a later stage does not keep them.
    #[pyo3(get, set)]
    pub(crate) prompt_len: usize,
    /// Whether `req.token_ids` holds the prompt.
    has_prompt: bool,
    #[pyo3(get, set)]
    structured_output: Py<PyAny>,
    #[pyo3(get, set)]
    mm_contents: Py<PyAny>,
    /// `[(modality, ref)]` of a request whose media an encoder service
    /// prepares, else `None`.
    #[pyo3(get, set)]
    mm_items: Py<PyAny>,
    /// The request slot it holds in the engine core, while it holds one.
    #[pyo3(get, set)]
    slot: Option<u32>,
}

impl Request {
    pub(crate) fn new(py: Python<'_>, req: gllm_protocol::Request) -> Self {
        Request {
            prompt_len: req.token_ids.len(),
            has_prompt: true,
            req,
            structured_output: py.None(),
            mm_contents: py.None(),
            mm_items: py.None(),
            slot: None,
        }
    }

    /// A later stage's record. It keeps the prompt only to seed a
    /// repetition-penalty mask.
    pub(crate) fn from_register(py: Python<'_>, reg: Register) -> Self {
        let mut record = Request::new(py, gllm_protocol::Request {
            seq_id: reg.seq_id,
            token_ids: reg.prompt.unwrap_or_default(),
            finish_tokens: reg.finish_tokens,
            temperature: reg.temperature,
            top_p: reg.top_p,
            top_k: reg.top_k,
            repetition_penalty: reg.repetition_penalty,
            structured: reg.structured,
            ..Default::default()
        });
        record.has_prompt = record.req.token_ids.len() == reg.prompt_len;
        record.prompt_len = reg.prompt_len;
        record
    }

    fn register(&self) -> Register {
        let r = &self.req;
        Register {
            seq_id: r.seq_id,
            prompt_len: self.prompt_len,
            prompt: (r.repetition_penalty != 1.0).then(|| r.token_ids.clone()),
            finish_tokens: r.finish_tokens.clone(),
            temperature: r.temperature,
            top_p: r.top_p,
            top_k: r.top_k,
            repetition_penalty: r.repetition_penalty,
            structured: r.structured.clone(),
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
impl Request {
    /// A request of the worker's own (warm-up, profiling, tests).
    #[new]
    #[pyo3(signature = (seq_id, token_ids, finish_tokens=Vec::new(), output_len=1, *, ignore_eos=false,
        temperature=0.6, top_p=0.9, top_k=10, repetition_penalty=1.0, logprobs=None,
        prompt_logprobs=None, structured_output=None, mm_contents=None))]
    #[allow(clippy::too_many_arguments)]
    fn py_new(
        py: Python<'_>,
        seq_id: u64,
        token_ids: Vec<u32>,
        finish_tokens: Vec<u32>,
        output_len: u64,
        ignore_eos: bool,
        temperature: f64,
        top_p: f64,
        top_k: i64,
        repetition_penalty: f64,
        logprobs: Option<u32>,
        prompt_logprobs: Option<u32>,
        structured_output: Option<Py<PyAny>>,
        mm_contents: Option<Py<PyAny>>,
    ) -> Self {
        let mut record = Request::new(py, gllm_protocol::Request {
            seq_id, token_ids, finish_tokens, output_len, ignore_eos, temperature, top_p, top_k,
            repetition_penalty, logprobs, prompt_logprobs, ..Default::default()
        });
        record.structured_output = structured_output.unwrap_or_else(|| py.None());
        record.mm_contents = mm_contents.unwrap_or_else(|| py.None());
        record
    }

    #[getter]
    fn seq_id(&self) -> u64 {
        self.req.seq_id
    }

    /// The prompt, as a new list on every read; `None` on a later stage
    /// that does not keep it.
    #[getter]
    fn token_ids(&self) -> Option<Vec<u32>> {
        self.has_prompt.then(|| self.req.token_ids.clone())
    }

    #[setter]
    fn set_token_ids(&mut self, ids: Vec<u32>) {
        self.prompt_len = ids.len();
        self.has_prompt = true;
        self.req.token_ids = ids;
    }

    fn __len__(&self) -> usize {
        self.req.token_ids.len()
    }

    #[getter]
    fn finish_tokens(&self) -> Vec<u32> {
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
    fn hash_token_ids(&self) -> Option<Vec<u32>> {
        self.req.hash_token_ids.clone()
    }

    #[setter]
    fn set_hash_token_ids(&mut self, ids: Option<Vec<u32>>) {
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
) -> PyResult<(Vec<Py<Request>>, Vec<u64>, Option<(String, Option<Vec<String>>)>, Option<bool>)> {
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
    let msg = Input::decode(bytes).map_err(PyValueError::new_err)?;
    drop(buf);
    let requests = msg
        .requests
        .into_iter()
        .map(|req| Py::new(py, Request::new(py, req)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((requests, msg.aborts, msg.control.map(|c| (c.cmd, c.tags)), msg.log))
}

/// The registrations of admitted requests, for the later pipeline stages;
/// empty without any.
#[pyfunction]
pub fn encode_registers<'py>(py: Python<'py>, reqs: Vec<PyRef<'py, Request>>) -> Bound<'py, PyBytes> {
    let regs: Vec<Register> = reqs.iter().map(|r| r.register()).collect();
    PyBytes::new(py, &if regs.is_empty() { Vec::new() } else { Register::encode_all(&regs) })
}

/// An output constraint as `(schema, tag, think_start, think_end, thinking,
/// allow_think_start, prefix_tail)`.
pub(crate) fn structured_tuple<'py>(
    py: Python<'py>,
    s: Option<&Structured>,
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

/// The live requests by id, and which one each request slot holds.
#[derive(Default)]
pub(crate) struct Records {
    by_seq: HashMap<u64, Py<Request>>,
    slots: Vec<Option<u64>>,
}

impl Records {
    pub(crate) fn len(&self) -> usize {
        self.by_seq.len()
    }

    /// Keep a request waiting for its slot.
    pub(crate) fn insert(&mut self, seq_id: u64, record: Py<Request>) {
        self.by_seq.insert(seq_id, record);
    }

    /// `seq_id`, inserted before, now holds `slot`.
    pub(crate) fn admit(&mut self, py: Python<'_>, slot: u32, seq_id: u64) -> PyResult<Py<Request>> {
        let record = self
            .by_seq
            .get(&seq_id)
            .ok_or_else(|| PyValueError::new_err(format!("plan admits unknown request {seq_id}")))?;
        record.borrow_mut(py).slot = Some(slot);
        let at = slot as usize;
        if self.slots.len() <= at {
            self.slots.resize(at + 1, None);
        }
        self.slots[at] = Some(seq_id);
        Ok(record.clone_ref(py))
    }

    pub(crate) fn at(&self, py: Python<'_>, slot: u32) -> PyResult<Py<Request>> {
        self.holder(slot)
            .and_then(|seq_id| self.by_seq.get(&seq_id))
            .map(|r| r.clone_ref(py))
            .ok_or_else(|| PyValueError::new_err(format!("plan names empty slot {slot}")))
    }

    fn holder(&self, slot: u32) -> Option<u64> {
        self.slots.get(slot as usize).copied().flatten()
    }

    /// Forget the request holding `slot`; returns its id.
    pub(crate) fn release(&mut self, py: Python<'_>, slot: u32) -> PyResult<u64> {
        let seq_id = self
            .holder(slot)
            .ok_or_else(|| PyValueError::new_err(format!("plan releases empty slot {slot}")))?;
        self.forget(py, seq_id);
        Ok(seq_id)
    }

    /// Forget `seq_id`; returns the slot it held, if any.
    pub(crate) fn forget(&mut self, py: Python<'_>, seq_id: u64) -> Option<u32> {
        // A step in flight may still hold the record: it then sees no slot.
        let slot = self.by_seq.remove(&seq_id)?.borrow_mut(py).slot.take()?;
        self.slots[slot as usize] = None;
        Some(slot)
    }
}

/// The front end's multimodal rotary segment table (flattened) and offset,
/// for checking against the worker's.
#[pyfunction]
#[pyo3(signature = (tokens, images, videos, *, image_token_id, video_token_id, spatial_merge_size, tokens_per_second=1.0, per_frame_video=false))]
#[allow(clippy::too_many_arguments)]
pub fn mrope_segments(
    tokens: Vec<u32>,
    images: Vec<[i64; 3]>,
    videos: Vec<[i64; 3]>,
    image_token_id: u32,
    video_token_id: u32,
    spatial_merge_size: i64,
    tokens_per_second: f64,
    per_frame_video: bool,
) -> PyResult<(Vec<i64>, i64)> {
    let spec = gllm_protocol::mrope::MropeSpec { image_token_id, video_token_id, spatial_merge_size, tokens_per_second, per_frame_video };
    let m = gllm_protocol::mrope::segments(&tokens, &images, &videos, &spec).map_err(PyValueError::new_err)?;
    Ok((m.table, m.delta))
}

