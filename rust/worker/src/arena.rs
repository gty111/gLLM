//! Python bindings for the cache-arena metadata in [`gllm_engine_core::arena`]:
//! `gllm._worker.ArenaCore`.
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

#[pyclass(name = "ArenaCore", module = "gllm._worker")]
pub struct ArenaCore {
    inner: gllm_engine_core::arena::ArenaCore,
}

#[pymethods]
impl ArenaCore {
    #[new]
    fn new(pages: usize) -> PyResult<Self> {
        Ok(Self { inner: py(gllm_engine_core::arena::ArenaCore::new(pages))? })
    }
    fn register(&mut self, span: usize, high: bool) -> PyResult<usize> {
        py(self.inner.register(span, high))
    }
    #[pyo3(signature=(id, count, slot=None, retain=false))]
    fn allocate(
        &mut self,
        id: usize,
        count: usize,
        slot: Option<usize>,
        retain: bool,
    ) -> PyResult<Option<Vec<usize>>> {
        py(self.inner.allocate(id, count, slot, retain))
    }
    fn retain_many(&mut self, id: usize, slots: Vec<usize>) -> PyResult<Option<Vec<usize>>> {
        py(self.inner.retain_many(id, slots))
    }
    fn free(&mut self, id: usize, slots: Vec<usize>) -> PyResult<()> {
        py(self.inner.free(id, slots))
    }
    fn mark_cached(&mut self, id: usize, slots: Vec<usize>) -> PyResult<()> {
        py(self.inner.mark_cached(id, slots))
    }
    fn discard_cached(&mut self, id: usize, slots: Vec<usize>) -> PyResult<()> {
        py(self.inner.discard_cached(id, slots))
    }
    fn invalidate_claimed(
        &mut self,
        id: usize,
        callbacks: Vec<bool>,
        preserve: bool,
    ) -> PyResult<Vec<(usize, usize)>> {
        py(self.inner.invalidate_claimed(id, callbacks, preserve))
    }
    // Determine stale views while the new owner is already pinned. Python
    // invokes policy callbacks after this method returns (no Rust borrow held).
    fn invalidate(
        &mut self,
        id: usize,
        slots: Vec<usize>,
        callbacks: Vec<bool>,
        preserve: bool,
    ) -> PyResult<Vec<(usize, usize)>> {
        py(self.inner.invalidate(id, slots, callbacks, preserve))
    }
    fn counts(&self, id: usize) -> PyResult<(usize, usize)> {
        py(self.inner.counts(id))
    }
    fn status(&self) -> (usize, u64) {
        self.inner.status()
    }
    fn is_free(&self, id: usize, s: usize) -> PyResult<bool> {
        py(self.inner.is_free(id, s))
    }
    fn slots(&self, id: usize, kind: &str) -> PyResult<Vec<usize>> {
        py(self.inner.slots(id, kind))
    }
    fn occupancy(&self, id: usize) -> PyResult<Vec<usize>> {
        py(self.inner.occupancy(id))
    }
    fn priorities(&self, id: usize) -> PyResult<Vec<u64>> {
        py(self.inner.priorities(id))
    }
    fn heap(&self, id: usize) -> PyResult<Vec<(u64, i64)>> {
        py(self.inner.heap(id))
    }
    fn ages(&self) -> Vec<u64> {
        self.inner.ages()
    }
    fn ranges(&self) -> Vec<(usize, usize, usize, usize)> {
        self.inner.ranges()
    }
    fn changed_ranges(&self) -> Vec<(usize, usize)> {
        self.inner.changed_ranges()
    }
    fn claimed_slots(&self) -> Vec<usize> {
        self.inner.claimed_slots()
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
