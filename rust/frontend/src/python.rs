use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde::Deserialize;
use serde_json::Value;
use vllm_chat::{
    ChatOptions, ChatRenderer, ChatRequest, DeepSeekV4ChatRenderer, DeepSeekV32ChatRenderer,
    ResolvedToolContext,
};
use vllm_text::Prompt;
use vllm_tokenizer::{HuggingFaceTokenizer, Tokenizer};

use crate::chat_input;
use crate::reasoning::{self, END, Guard, START};

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn decode_python(
    decode: &Bound<'_, PyAny>,
    kwargs: &Bound<'_, PyDict>,
    ids: &[u32],
) -> PyResult<String> {
    let tokens = PyList::new(decode.py(), ids.iter().copied())?;
    decode.call((tokens,), Some(kwargs))?.extract()
}

#[pyfunction]
fn decode_delta(
    tokenizer: &Bound<'_, PyAny>,
    context: Vec<u32>,
    pending: Vec<u32>,
) -> PyResult<Option<String>> {
    let decode = tokenizer.getattr("decode")?;
    let kwargs = PyDict::new(tokenizer.py());
    kwargs.set_item("skip_special_tokens", true)?;
    reasoning::decode_delta(&context, &pending, &mut |ids| {
        decode_python(&decode, &kwargs, ids)
    })
}

#[pyclass(module = "gllm._offline_tokenizer", skip_from_py_object)]
#[derive(Clone)]
struct ReasoningGuard {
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

#[pyclass(frozen, module = "gllm._offline_tokenizer")]
struct OfflineTokenizer {
    inner: HuggingFaceTokenizer,
}

#[pymethods]
impl OfflineTokenizer {
    #[new]
    fn new(py: Python<'_>, tokenizer_file: String) -> PyResult<Self> {
        py.detach(|| {
            HuggingFaceTokenizer::new(Path::new(&tokenizer_file))
                .map(|inner| Self { inner })
                .map_err(value_error)
        })
    }

    fn encode(&self, py: Python<'_>, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        py.detach(|| {
            self.inner
                .encode(text, add_special_tokens)
                .map_err(value_error)
        })
    }

    fn __len__(&self) -> usize {
        self.inner.vocab_size()
    }

    fn decode(
        &self,
        py: Python<'_>,
        tokens: Vec<u32>,
        skip_special_tokens: bool,
    ) -> PyResult<String> {
        py.detach(|| {
            self.inner
                .decode(&tokens, skip_special_tokens)
                .map_err(value_error)
        })
    }
}

#[derive(Deserialize)]
struct ChatInput {
    messages: Vec<Value>,
    tools: Vec<Value>,
    template_kwargs: HashMap<String, Value>,
}

#[pyfunction]
fn render_deepseek(py: Python<'_>, variant: &str, input: &str) -> PyResult<String> {
    py.detach(|| {
        let input: ChatInput = serde_json::from_str(input).map_err(value_error)?;
        let messages = input
            .messages
            .iter()
            .map(chat_input::message)
            .collect::<Result<Vec<_>, _>>()
            .map_err(value_error)?;
        let tools = input
            .tools
            .iter()
            .map(chat_input::tool)
            .collect::<Result<Vec<_>, _>>()
            .map_err(value_error)?;
        let tool_context =
            ResolvedToolContext::new(&messages, tools, None, true).map_err(value_error)?;
        let request = ChatRequest {
            request_id: "offline-deepseek".into(),
            messages,
            sampling_params: Default::default(),
            chat_options: ChatOptions {
                template_kwargs: input.template_kwargs,
                ..Default::default()
            },
            tool_context,
            decode_options: Default::default(),
            intermediate: false,
            prompt_truncation: None,
            priority: 0,
            documents: None,
            cache_salt: None,
            add_special_tokens: false,
            data_parallel_rank: None,
            session_id: None,
            lora_request: None,
            return_prompt_text: false,
        };
        let rendered = match variant {
            "dsv32" => DeepSeekV32ChatRenderer::default().render(&request),
            "dsv4" => DeepSeekV4ChatRenderer::default().render(&request),
            _ => return Err(value_error("Unknown DeepSeek encoder version")),
        }
        .map_err(value_error)?;
        match rendered.prompt {
            Prompt::Text(text) => Ok(text),
            _ => Err(value_error(
                "Expected a text prompt from the DeepSeek renderer",
            )),
        }
    })
}

#[pymodule]
fn _offline_tokenizer(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<OfflineTokenizer>()?;
    module.add_class::<ReasoningGuard>()?;
    module.add_function(wrap_pyfunction!(decode_delta, module)?)?;
    module.add_function(wrap_pyfunction!(render_deepseek, module)?)?;
    Ok(())
}
