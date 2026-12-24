//! The worker's decode of a front-end input message
//! (`gllm._worker.decode_input`).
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

use gllm_protocol::{Input, MediaItem, Register, Request, Structured, Tensor};

/// One decoded request, the worker's record of it until it finishes.
///
/// The prompt and settings live here. The worker sets the compiled output
/// constraint (`structured_output`, from the raw `structured`) and, for a
/// request with media, the prepared `mm_contents`; the media preparation
/// may replace the prompt (`token_ids`, `prompt_len`, `raw_prompt_len`,
/// `output_len`) and set `hash_token_ids`. Other attributes go to the instance dict.
#[pyclass(module = "gllm._worker", dict, weakref)]
pub struct WireRequest {
    pub(crate) req: Request,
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
    fn new(py: Python<'_>, req: Request) -> Self {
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

    /// The prompt, as a new list on every read.
    #[getter]
    fn token_ids(&self) -> Vec<u32> {
        self.req.token_ids.clone()
    }

    #[setter]
    fn set_token_ids(&mut self, ids: Vec<u32>) {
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
    let msg = Input::decode(bytes).map_err(PyValueError::new_err)?;
    drop(buf);
    let requests = msg
        .requests
        .into_iter()
        .map(|req| Py::new(py, WireRequest::new(py, req)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((requests, msg.aborts, msg.control.map(|c| (c.cmd, c.tags)), msg.log))
}

/// The registrations of admitted requests, for the later pipeline stages;
/// empty without any.
#[pyfunction]
pub fn encode_registers<'py>(py: Python<'py>, reqs: Vec<PyRef<'py, WireRequest>>) -> Bound<'py, PyBytes> {
    let regs: Vec<Register> = reqs
        .iter()
        .map(|r| Register {
            seq_id: r.req.seq_id,
            prompt_token_ids: r.req.token_ids[..r.prompt_len].to_vec(),
            prompt_len: r.prompt_len,
            finish_tokens: r.req.finish_tokens.clone(),
            ignore_eos: r.req.ignore_eos,
            output_len: r.req.output_len as usize,
            temperature: r.req.temperature,
            top_p: r.req.top_p,
            top_k: r.top_k(),
            repetition_penalty: r.req.repetition_penalty,
            raw_prompt_len: r.raw_prompt_len,
            keep_prompt: r.req.repetition_penalty != 1.0,
            structured: r.req.structured.clone(),
        })
        .collect();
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

