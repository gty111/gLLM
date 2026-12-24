//! Encoder disaggregation: a request's media are encoded by services of their
//! own, which write the embeddings into the LM workers' memory.
//!
//! This crate is what both ends share (discovery, messages, page layouts) and
//! the LM's control plane ([`lm::Lm`], which drives [`coordinator::Coordinator`]). The encoder service
//! itself lives in the front end's crate, whose media preprocessing it uses.

pub mod coordinator;
pub mod discovery;
pub mod lm;
pub mod net;
pub mod paging;
pub mod registry;
pub mod wire;
