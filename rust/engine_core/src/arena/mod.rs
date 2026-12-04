//! Cache-arena ownership and prefix-index metadata.
//!
//! The engine core drives the allocator; the runner's arena layout uses the
//! same one through the `ArenaCore` Python class. CPU metadata only: no
//! tensors, no CUDA.

pub mod alloc;
pub mod prefix;

pub use alloc::ArenaCore;
pub use prefix::PrefixCore;

/// Error kinds mirror the Python exceptions the bindings raise.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArenaError {
    Index(&'static str),
    Runtime(&'static str),
    Value(&'static str),
}

impl std::fmt::Display for ArenaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArenaError::Index(m) | ArenaError::Runtime(m) | ArenaError::Value(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for ArenaError {}

pub type Result<T> = std::result::Result<T, ArenaError>;
