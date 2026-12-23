//! Python bindings for [`crate::weights`]: `gllm._engine_core.Checkpoint`.
use std::path::PathBuf;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;

use crate::weights::{self, Share};

fn err(e: crate::EngineError) -> PyErr {
    PyValueError::new_err(e.0)
}

#[pyclass(name = "Checkpoint", module = "gllm._engine_core", frozen)]
pub struct Checkpoint {
    inner: weights::Checkpoint,
}

#[pymethods]
impl Checkpoint {
    /// `names` selects tensors as `(name, shard index)`; `layers` and
    /// `experts` describe this rank's share (see [`Share`]).
    #[new]
    #[pyo3(signature = (shards, window_bytes, names=None, layers=None, experts=None))]
    fn new(
        py: Python<'_>,
        shards: Vec<PathBuf>,
        window_bytes: usize,
        names: Option<Vec<(String, usize)>>,
        layers: Option<(usize, usize)>,
        experts: Option<(usize, usize)>,
    ) -> PyResult<Self> {
        if experts.is_some_and(|(rank, size)| rank >= size) {
            return Err(PyValueError::new_err("expert rank outside its group"));
        }
        let share = Share { layers, experts };
        let inner =
            py.detach(|| weights::Checkpoint::open(&shards, names.as_deref(), window_bytes, share)).map_err(err)?;
        Ok(Self { inner })
    }

    fn names(&self) -> Vec<String> {
        self.inner.names().cloned().collect()
    }

    /// `(window, offset, bytes, dtype, shape)` of a tensor.
    fn locate(&self, name: &str) -> PyResult<(usize, usize, usize, &str, Vec<usize>)> {
        let t = self.inner.get(name).ok_or_else(|| PyKeyError::new_err(name.to_owned()))?;
        Ok((t.window, t.offset, t.bytes, &t.dtype, t.shape.clone()))
    }

    fn window_bytes(&self, window: usize) -> PyResult<usize> {
        self.inner.window_bytes(window).ok_or_else(|| PyValueError::new_err(format!("no checkpoint window {window}")))
    }

    /// Fill the writable buffer `out` from `window`, starting at byte `start`.
    /// The caller must not touch `out` until this returns.
    fn read(&self, py: Python<'_>, window: usize, start: usize, out: &Bound<'_, PyAny>, threads: usize) -> PyResult<()> {
        let buf = PyBuffer::<u8>::get(out)?;
        let cells = buf
            .as_mut_slice(py)
            .ok_or_else(|| PyValueError::new_err("the destination must be a writable contiguous byte buffer"))?;
        // SAFETY: `Cell<u8>` is a transparent wrapper of `u8`, `buf` keeps the
        // export alive, and the caller leaves the buffer alone during the call.
        let bytes = unsafe { std::slice::from_raw_parts_mut(cells.as_ptr().cast_mut().cast::<u8>(), cells.len()) };
        py.detach(|| self.inner.read(window, start, bytes, threads)).map_err(err)
    }
}
