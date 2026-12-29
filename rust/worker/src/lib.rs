//! `gllm._worker`, the Python extension of the workers.
//!
//! The engine core and the disaggregation coordinator are plain Rust crates;
//! this one binds them, and holds what else the workers' Python needs from
//! Rust: the worker loops ([`first_stage`], [`later_stage`]), request records,
//! checkpoint reading and the reasoning guard.

mod arena;
mod checkpoint;
mod disagg;
mod encoder;
mod engine;
mod first_stage;
mod handoff;
mod intake;
mod later_stage;
mod link;
mod links;
mod literals;
mod media;
mod nixl;
mod ports;
mod reasoning;
mod reasoning_guard;
mod record;
mod staging;
mod weights;

use gllm_protocol::EngineConfig;
use gllm_protocol::config::OptionError;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// Log at `level` like the worker's own log: to stderr, without colors.
#[pyfunction]
fn init_logging(level: &str) {
    if let Ok(filter) = tracing_subscriber::EnvFilter::try_new(level) {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .try_init();
    }
}

/// The engine configuration (JSON) of options given by name, a JSON object:
/// the front end's defaults and checks for an engine built without one.
#[pyfunction]
fn engine_config(model_path: &str, options: &str) -> PyResult<String> {
    let options = serde_json::from_str(options).map_err(|e| PyValueError::new_err(e.to_string()))?;
    match EngineConfig::from_options(model_path, &options) {
        Ok(config) => Ok(config.to_json()),
        Err(OptionError::Unknown(message)) => Err(PyTypeError::new_err(message)),
        Err(OptionError::Invalid(message)) => Err(PyValueError::new_err(message)),
    }
}

#[pymodule]
fn _worker(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(init_logging, m)?)?;
    m.add_function(wrap_pyfunction!(engine_config, m)?)?;
    m.add_class::<engine::EngineCore>()?;
    m.add_class::<handoff::Handoff>()?;
    m.add_class::<handoff::KvTransfer>()?;
    m.add("HandoffUnknown", m.py().get_type::<handoff::HandoffUnknown>())?;
    m.add_class::<first_stage::FirstStage>()?;
    m.add_class::<later_stage::LaterStage>()?;
    m.add_class::<links::Links>()?;
    m.add_function(wrap_pyfunction!(links::connect, m)?)?;
    m.add_class::<ports::PyPull>()?;
    m.add_class::<ports::PyPush>()?;
    m.add_class::<arena::ArenaGrid>()?;
    m.add_class::<encoder::EncoderCore>()?;
    m.add_class::<record::Request>()?;
    m.add_function(wrap_pyfunction!(record::mrope_segments, m)?)?;
    m.add_function(wrap_pyfunction!(staging::encode_host_rows, m)?)?;
    m.add_function(wrap_pyfunction!(staging::mla_context_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(staging::pack_sampling, m)?)?;
    m.add_function(wrap_pyfunction!(staging::sampling_params, m)?)?;
    m.add_class::<checkpoint::Checkpoint>()?;
    m.add_class::<reasoning_guard::ReasoningGuard>()?;
    m.add_class::<disagg::DisaggControl>()?;
    m.add_function(wrap_pyfunction!(disagg::resolve_advertise_host, m)?)?;
    Ok(())
}
