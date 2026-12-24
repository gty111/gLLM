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
    fn warmup_slots(&self, kv_pages: usize, state_blocks: usize) -> usize {
        self.inner.warmup_slots(kv_pages, state_blocks)
    }
    fn request_kv_pages(&self, state_blocks: usize) -> PyResult<Option<usize>> {
        py(self.inner.request_kv_pages(state_blocks))
    }
}

fn engine(e: gllm_engine_core::EngineError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// The encoder's staging pages, finished items cached by content key
/// ([`gllm_engine_core::media_slots::MediaStaging`]):
/// `gllm._worker.MediaStaging`.
#[pyclass(name = "MediaStaging", module = "gllm._worker")]
pub struct MediaStaging {
    inner: gllm_engine_core::media_slots::MediaStaging,
}

#[pymethods]
impl MediaStaging {
    #[new]
    fn new(pages: usize) -> PyResult<Self> {
        Ok(Self { inner: gllm_engine_core::media_slots::MediaStaging::new(pages).map_err(engine)? })
    }
    fn alloc(&mut self, count: usize) -> PyResult<Option<Vec<usize>>> {
        self.inner.alloc(count).map_err(engine)
    }
    fn free(&mut self, pages: Vec<usize>) -> PyResult<()> {
        self.inner.free(pages).map_err(engine)
    }
    fn lookup(&mut self, key: u64) -> Option<(u32, Vec<usize>)> {
        self.inner.lookup(key)
    }
    fn hold(&mut self, id: u32) -> PyResult<()> {
        self.inner.hold(id).map_err(engine)
    }
    fn release(&mut self, id: u32) -> PyResult<()> {
        self.inner.release(id).map_err(engine)
    }
    fn cache(&mut self, key: u64, pages: Vec<usize>) -> PyResult<Option<u32>> {
        self.inner.cache(key, pages).map_err(engine)
    }
    /// `(free, cached and unheld)` pages.
    fn counts(&self) -> PyResult<(usize, usize)> {
        self.inner.counts().map_err(engine)
    }
}
