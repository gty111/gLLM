//! Cache-arena ownership and prefix-index metadata.
//!
//! `grid` fixes the slot geometry the runner's tensor views share with the
//! core, `alloc` tracks who owns which slot, `prefix` indexes the contents.
//! CPU metadata only: no tensors, no CUDA.

pub mod alloc;
pub mod grid;
pub mod prefix;

pub use alloc::ArenaCore;
pub use grid::{dummy_window, ArenaGrid};
pub use prefix::{PrefixCore, SnapshotRef};

/// Error kinds name the Python exceptions the bindings raise.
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
