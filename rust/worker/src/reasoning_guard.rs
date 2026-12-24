use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::reasoning::{END, Guard, START};

fn decode_python(
    decode: &Bound<'_, PyAny>,
    kwargs: &Bound<'_, PyDict>,
    ids: &[u32],
) -> PyResult<String> {
    let tokens = PyList::new(decode.py(), ids.iter().copied())?;
    decode.call((tokens,), Some(kwargs))?.extract()
}

#[pyclass(module = "gllm._worker", skip_from_py_object)]
#[derive(Clone)]
pub struct ReasoningGuard {
    decode: Arc<Py<PyAny>>,
    decode_kwargs: Arc<Py<PyDict>>,
    guard: Guard,
}

#[pymethods]
impl ReasoningGuard {
    #[new]
    #[pyo3(signature = (tokenizer, *, prefilled, prefix=None))]
    fn new(
        tokenizer: &Bound<'_, PyAny>,
        prefilled: bool,
        prefix: Option<Vec<u32>>,
    ) -> PyResult<Self> {
        let py = tokenizer.py();
        let decode = tokenizer.getattr("decode")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("skip_special_tokens", false)?;
        let control = |marker: &str| -> PyResult<Option<u32>> {
            let id = tokenizer
                .call_method1("convert_tokens_to_ids", (marker,))?
                .extract::<Option<u32>>()?;
            let Some(id) = id else { return Ok(None) };
            let content = decode_python(&decode, &kwargs, &[id])?;
            Ok((content == marker).then_some(id))
        };
        let controls = control(START)?
            .zip(control(END)?)
            .filter(|(start, end)| start != end);
        kwargs.set_item("skip_special_tokens", true)?;
        Ok(Self {
            decode: Arc::new(decode.unbind()),
            decode_kwargs: Arc::new(kwargs.unbind()),
            guard: Guard::new(prefilled, prefix.unwrap_or_default(), controls),
        })
    }

    fn accept(&mut self, py: Python<'_>, token: u32) -> PyResult<String> {
        let decode = self.decode.bind(py);
        let kwargs = self.decode_kwargs.bind(py);
        self.guard
            .accept(token, |ids| decode_python(decode, kwargs, ids))
    }

    fn fork(&self) -> Self {
        self.clone()
    }

    #[getter]
    fn started(&self) -> bool {
        self.guard.started()
    }

    #[getter]
    fn in_content(&self) -> bool {
        self.guard.in_content()
    }

    #[getter]
    fn allows_eos(&self) -> bool {
        self.guard.allows_eos()
    }
}
