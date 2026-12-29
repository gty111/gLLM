//! What the worker loops share: their links as Python sets them up, and the
//! commands every rank runs.

use std::sync::Mutex;
use std::time::Duration;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use gllm_protocol::stage::Command;

use crate::link::{Pull, Push};

/// How long an idle worker blocks waiting for a message before it looks
/// around again.
pub(crate) const IDLE_WAIT: Duration = Duration::from_millis(100);

pub(crate) fn link_error(e: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{e:#}"))
}

pub(crate) fn bad_message(e: String) -> PyErr {
    PyValueError::new_err(e)
}

fn taken() -> PyErr {
    PyRuntimeError::new_err("this link already belongs to a worker loop")
}

/// A receiving end, until a loop takes it.
#[pyclass(name = "Pull", module = "gllm._worker")]
pub struct PyPull(Mutex<Option<Pull>>);

impl PyPull {
    pub(crate) fn bind(py: Python<'_>, endpoint: &str) -> PyResult<Self> {
        let pull = py.detach(|| Pull::bind(endpoint)).map_err(link_error)?;
        Ok(Self(Mutex::new(Some(pull))))
    }

    pub(crate) fn bound_port(&self) -> Option<u16> {
        self.0.lock().expect("link").as_ref()?.port
    }

    pub(crate) fn take(&self) -> PyResult<Pull> {
        self.0.lock().expect("link").take().ok_or_else(taken)
    }
}

#[pymethods]
impl PyPull {
    /// Bind `endpoint`; TCP port 0 picks a free one (see `port`).
    #[new]
    fn new(py: Python<'_>, endpoint: &str) -> PyResult<Self> {
        Self::bind(py, endpoint)
    }

    #[getter]
    fn port(&self) -> Option<u16> {
        self.bound_port()
    }

    /// The next message, its parts joined, waiting up to `timeout` seconds.
    #[pyo3(signature = (timeout=0.0))]
    fn recv<'py>(&self, py: Python<'py>, timeout: f64) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let msg = py
            .detach(|| {
                let mut guard = self.0.lock().expect("link");
                let pull = guard.as_mut().ok_or_else(|| anyhow::anyhow!("this link already belongs to a worker loop"))?;
                pull.wait(Duration::from_secs_f64(timeout))?;
                pull.take()
            })
            .map_err(link_error)?;
        Ok(msg.map(|parts| PyBytes::new(py, &parts.concat())))
    }
}

/// A sending end, until a loop takes it.
#[pyclass(name = "Push", module = "gllm._worker")]
pub struct PyPush(Mutex<Option<Push>>);

impl PyPush {
    pub(crate) fn connect(endpoint: &str) -> Self {
        Self(Mutex::new(Some(Push::connect(endpoint))))
    }

    pub(crate) fn take(&self) -> PyResult<Push> {
        self.0.lock().expect("link").take().ok_or_else(taken)
    }
}

#[pymethods]
impl PyPush {
    /// Connect to `endpoint`, once something binds it.
    #[new]
    fn new(endpoint: &str) -> Self {
        Self::connect(endpoint)
    }

    fn send(&self, data: Vec<u8>) -> PyResult<()> {
        self.0.lock().expect("link").as_ref().ok_or_else(taken)?.send(vec![data.into()]).map_err(link_error)
    }
}

/// Run a command on this rank. Sleep and wake return their acknowledgement,
/// a JSON object, once every rank of the replica is done.
pub(crate) fn run_command(runner: &Bound<'_, PyAny>, command: &Command) -> PyResult<Option<String>> {
    match command {
        Command::StartProfile(dir) => runner.call_method1("profile", (dir,)).map(|_| None),
        Command::StopProfile => runner.call_method1("profile", (None::<&str>,)).map(|_| None),
        Command::Sleep(tags) => runner.call_method1("memory", ("sleep", tags.clone()))?.extract().map(Some),
        Command::WakeUp(tags) => runner.call_method1("memory", ("wake_up", tags.clone()))?.extract().map(Some),
    }
}
