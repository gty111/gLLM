//! The encoder service of encoder disaggregation: a control-plane process
//! (this module) driving one Python GPU worker.

pub mod discovery;
pub mod service;
pub mod wire;
