//! Cache-arena ownership and prefix-index metadata.
//!
//! Pure Rust so both the Python extension (`rust/cache_arena`) and the engine
//! core can drive the same allocator. CPU metadata only: no tensors, no CUDA.

pub mod arena;
pub mod prefix;

pub use arena::ArenaCore;
pub use prefix::PrefixCore;

/// Error kinds mirror the Python exceptions the extension raises.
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
