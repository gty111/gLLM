//! Request lifecycle, scheduling and cache-page ownership.
//!
//! The core owns every request's progress and its KV pages. Each
//! [`sched::Core::tick`] hands the [`sched::Runner`] one
//! [`plan::BatchPlan`] and collects the committed tokens of earlier steps.
//! See `docs/rust_engine_core.md`.

pub mod config;
pub mod kv;
pub mod plan;
pub mod request;
pub mod sched;
pub mod wire;

#[cfg(feature = "python")]
mod python;

/// A broken invariant or an impossible request; never a normal outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError(pub String);

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EngineError {}

impl From<cache_arena_core::ArenaError> for EngineError {
    fn from(e: cache_arena_core::ArenaError) -> Self {
        EngineError(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, EngineError>;

macro_rules! bail {
    ($($arg:tt)*) => {
        return Err($crate::EngineError(format!($($arg)*)))
    };
}
pub(crate) use bail;
