//! The engine in-process for the offline Python API (`gllm.LLM`): the same
//! start-up, request handling and worker protocol as the HTTP server, with
//! the routes called directly instead of over HTTP.

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt as _;
use futures::stream::FuturesUnordered;
use gllm_protocol::EngineConfig;
use gllm_protocol::config::OptionError;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use serde_json::Value;
use tokio::sync::{Mutex, mpsc};

use crate::http::{ApiError, AppState, chat, generate};
use crate::launcher::Launcher;
use crate::server::{self, EngineOptions};

fn runtime_error(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

#[pyclass(frozen, module = "gllm._frontend")]
pub struct Engine {
    runtime: tokio::runtime::Runtime,
    state: Arc<AppState>,
    launcher: Arc<Launcher>,
    exited: Mutex<mpsc::UnboundedReceiver<String>>,
}

#[derive(Clone, Copy)]
enum Route {
    Generate,
    Chat,
}

async fn run_one(state: &AppState, route: Route, body: &str) -> Value {
    let result = match route {
        Route::Generate => match serde_json::from_str(body) {
            Ok(b) => generate::run(state, None, b).await,
            Err(e) => Err(ApiError::invalid(e.to_string(), None, "invalid_request")),
        },
        Route::Chat => match serde_json::from_str(body) {
            Ok(b) => chat::run(state, b).await,
            Err(e) => Err(ApiError::invalid(e.to_string(), None, "invalid_request")),
        },
    };
    result.unwrap_or_else(|e| e.body())
}

impl Engine {
    /// Run every body at once; responses (or error bodies) in input order.
    fn run(&self, py: Python<'_>, route: Route, bodies: Vec<String>, progress: Option<Py<PyAny>>) -> PyResult<Vec<String>> {
        py.detach(|| {
            self.runtime.block_on(async {
                let mut exited = self.exited.lock().await;
                let mut pending: FuturesUnordered<_> = bodies
                    .iter()
                    .enumerate()
                    .map(|(i, body)| async move { (i, run_one(&self.state, route, body).await) })
                    .collect();
                let mut out = vec![String::new(); bodies.len()];
                loop {
                    tokio::select! {
                        next = pending.next() => {
                            let Some((i, value)) = next else { break };
                            out[i] = value.to_string();
                            if let Some(cb) = &progress {
                                Python::attach(|py| cb.call0(py).map(drop))?;
                            }
                        }
                        status = exited.recv() => {
                            return Err(runtime_error(format!("engine exited: {status:?}")));
                        }
                    }
                }
                Ok(out)
            })
        })
    }
}

#[pymethods]
impl Engine {
    /// Start the workers with `options`, a JSON object of engine options by
    /// name (`gllm_protocol::EngineConfig`).
    #[new]
    #[pyo3(signature = (model_path, options, *, python=None, tool_call_parser=None, reasoning_parser=None,
                        media_arena_gb=4.0, log_level="warn"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        model_path: &str,
        options: &str,
        python: Option<String>,
        tool_call_parser: Option<String>,
        reasoning_parser: Option<String>,
        media_arena_gb: f64,
        log_level: &str,
    ) -> PyResult<Self> {
        let options = serde_json::from_str(options).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let config = EngineConfig::from_options(model_path, &options).map_err(|e| match e {
            OptionError::Unknown(message) => PyTypeError::new_err(message),
            OptionError::Invalid(message) => PyValueError::new_err(message),
        })?;
        let filter = tracing_subscriber::EnvFilter::try_new(log_level).map_err(runtime_error)?;
        let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(runtime_error)?;
        let options = EngineOptions {
            config,
            served_model_names: Vec::new(),
            tool_call_parser,
            reasoning_parser,
            media_arena_gb,
            python,
            wake_timeout: Duration::from_secs(1800),
        };
        let engine = py.detach(|| runtime.block_on(server::start(options))).map_err(|e| runtime_error(format!("{e:#}")))?;
        Ok(Self { runtime, state: engine.state, launcher: engine.launcher, exited: Mutex::new(engine.exited) })
    }

    /// `/inference/v1/generate` request bodies (JSON) -> response bodies.
    #[pyo3(signature = (bodies, progress=None))]
    fn generate(&self, py: Python<'_>, bodies: Vec<String>, progress: Option<Py<PyAny>>) -> PyResult<Vec<String>> {
        self.run(py, Route::Generate, bodies, progress)
    }

    /// `/v1/chat/completions` request bodies (JSON, not streamed) -> response bodies.
    #[pyo3(signature = (bodies, progress=None))]
    fn chat(&self, py: Python<'_>, bodies: Vec<String>, progress: Option<Py<PyAny>>) -> PyResult<Vec<String>> {
        self.run(py, Route::Chat, bodies, progress)
    }

    fn encode(&self, py: Python<'_>, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        let tokenizer = self.state.chat.text().tokenizer();
        py.detach(|| tokenizer.encode(text, add_special_tokens).map_err(runtime_error))
    }

    #[pyo3(signature = (token_ids, skip_special_tokens=true))]
    fn decode(&self, py: Python<'_>, token_ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        let tokenizer = self.state.chat.text().tokenizer();
        py.detach(|| tokenizer.decode(&token_ids, skip_special_tokens).map_err(runtime_error))
    }

    /// The model name requests may use.
    #[getter]
    fn model(&self) -> String {
        self.state.public_model().to_owned()
    }

    #[getter]
    fn max_model_len(&self) -> u32 {
        self.state.max_model_len
    }

    /// Stop the workers (also done when the engine is dropped with the process).
    fn shutdown(&self, py: Python<'_>) {
        py.detach(|| self.runtime.block_on(self.launcher.stop()));
    }
}

#[pymodule]
fn _frontend(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Engine>()
}
