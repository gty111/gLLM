//! Encoder disaggregation control planes: the encoder service (a process
//! driving one Python GPU worker) and the LM side's coordinator.

pub mod coordinator;
pub mod discovery;
pub mod service;
pub mod wire;
