//! Python bindings for the cache-arena metadata in the engine core.
use gllm_engine_core::arena::ArenaError;
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn py_err(e: ArenaError) -> PyErr {
    match e {
        ArenaError::Index(m) => PyIndexError::new_err(m),
        ArenaError::Runtime(m) => PyRuntimeError::new_err(m),
        ArenaError::Value(m) => PyValueError::new_err(m),
    }
}

/// Wraps a core result as a Python one.
pub(crate) fn py<T>(r: gllm_engine_core::arena::Result<T>) -> PyResult<T> {
    r.map_err(py_err)
}

/// How the cache arena is divided into physical pages and slots
/// ([`gllm_engine_core::arena::ArenaGrid`]): `gllm._worker.ArenaGrid`.
#[pyclass(name = "ArenaGrid", module = "gllm._worker")]
pub struct ArenaGrid {
    inner: gllm_engine_core::arena::ArenaGrid,
}

#[pymethods]
impl ArenaGrid {
    /// `ranks`: every rank's caches as `(name, entry bytes)`, the KV cache
    /// first and the working recurrent state, if any, second.
    #[new]
    fn new(ranks: Vec<Vec<(String, usize)>>, rank: usize, alignment: usize) -> PyResult<Self> {
        Ok(Self { inner: py(gllm_engine_core::arena::ArenaGrid::new(&ranks, rank, alignment))? })
    }
    fn add(&mut self, name: &str, entry_bytes: usize) -> PyResult<()> {
        py(self.inner.add(name, entry_bytes))
    }
    fn __contains__(&self, name: &str) -> bool {
        self.inner.contains(name)
    }
    #[getter]
    fn page_bytes(&self) -> usize {
        self.inner.page_bytes()
    }
    #[getter]
    fn pages(&self) -> usize {
        self.inner.pages()
    }
    #[setter]
    fn set_pages(&mut self, pages: usize) {
        self.inner.set_pages(pages);
    }
    fn span(&self, name: &str) -> PyResult<usize> {
        py(self.inner.span(name))
    }
    fn slot_bytes(&self, name: &str) -> PyResult<usize> {
        py(self.inner.slot_bytes(name))
    }
    fn slots(&self, name: &str) -> PyResult<usize> {
        py(self.inner.slots(name))
    }
    #[getter]
    fn dummy_page(&self) -> usize {
        self.inner.dummy_page()
    }
    #[getter]
    fn dummy_state(&self) -> Vec<usize> {
        self.inner.dummy_state()
    }
    fn warmup_slots(&self, kv_pages: usize) -> usize {
        self.inner.warmup_slots(kv_pages)
    }
    fn request_kv_pages(&self) -> PyResult<Option<usize>> {
        py(self.inner.request_kv_pages())
    }
}
