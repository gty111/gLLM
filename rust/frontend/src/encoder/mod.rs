//! Encoder disaggregation control planes: the encoder service (a process
//! driving one Python GPU worker), the LM side's coordinator, and the
//! discovery registry both find each other through.

pub mod coordinator;
pub mod paging;
pub mod discovery;
pub mod prep;
pub mod registry;
pub mod service;
pub mod wire;
