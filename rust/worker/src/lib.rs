//! `gllm._worker`, the Python extension of the workers.
//!
//! The engine core and the disaggregation coordinator are plain Rust crates;
//! this one binds them, and holds what else the workers' Python needs from
//! Rust: request records, checkpoint reading and the reasoning guard.

mod arena;
mod checkpoint;
mod disagg;
mod engine;
mod follower;
mod literals;
mod reasoning;
mod reasoning_guard;
mod request;
mod staging;
mod weights;

use pyo3::prelude::*;

#[pymodule]
fn _worker(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<engine::EngineCore>()?;
    m.add_function(wrap_pyfunction!(engine::encode_reply, m)?)?;
    m.add_class::<arena::ArenaCore>()?;
    m.add_class::<arena::MediaStaging>()?;
    m.add_class::<request::WireRequest>()?;
    m.add_function(wrap_pyfunction!(request::decode_input, m)?)?;
    m.add_function(wrap_pyfunction!(request::encode_registers, m)?)?;
    m.add_function(wrap_pyfunction!(request::mrope_segments, m)?)?;
    m.add_class::<follower::Followers>()?;
    m.add_class::<follower::FollowerSeq>()?;
    m.add_function(wrap_pyfunction!(staging::encode_host_rows, m)?)?;
    m.add_function(wrap_pyfunction!(staging::mla_context_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(staging::pack_sampling, m)?)?;
    m.add_function(wrap_pyfunction!(staging::sampling_params, m)?)?;
    m.add_class::<checkpoint::Checkpoint>()?;
    m.add_class::<reasoning_guard::ReasoningGuard>()?;
    m.add_class::<disagg::DisaggControl>()?;
    m.add_function(wrap_pyfunction!(disagg::nixl_write_pieces, m)?)?;
    m.add_function(wrap_pyfunction!(disagg::resolve_advertise_host, m)?)?;
    Ok(())
}
