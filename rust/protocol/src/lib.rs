//! What gLLM's processes agree on: the messages between the front end and the
//! workers, and how a prompt with media is described in them.
//!
//! Every message is msgpack, a struct being an array of its fields in order.
//! Append new fields at the end with a default, so that older senders stay
//! decodable.

pub mod config;
pub mod input;
pub mod launch;
pub mod media;
pub mod mrope;
pub mod output;
pub mod register;
pub mod stage;

pub use config::EngineConfig;
pub use input::{Control, Input, MediaItem, Request, Structured, Tensor};
pub use mrope::{Mrope, MropeSpec};
pub use output::{LogprobRow, Output, PromptLogprob};
pub use register::Register;
