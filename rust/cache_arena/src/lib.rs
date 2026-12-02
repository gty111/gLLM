//! Python bindings for the cache-arena metadata in `cache_arena_core`.
mod prefix;

use cache_arena_core::ArenaError;
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pub(crate) fn py_err(e: ArenaError) -> PyErr {
    match e {
        ArenaError::Index(m) => PyIndexError::new_err(m),
        ArenaError::Runtime(m) => PyRuntimeError::new_err(m),
        ArenaError::Value(m) => PyValueError::new_err(m),
    }
}

/// Wraps a core result as a Python one.
pub(crate) fn py<T>(r: cache_arena_core::Result<T>) -> PyResult<T> {
    r.map_err(py_err)
}

#[pyclass(name = "ArenaCore")]
pub struct ArenaCore {
    pub(crate) inner: cache_arena_core::ArenaCore,
}

#[pymethods]
impl ArenaCore {
    #[new]
    fn new(pages: usize) -> PyResult<Self> {
        Ok(Self { inner: py(cache_arena_core::ArenaCore::new(pages))? })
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

#[pymodule]
fn _cache_arena(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ArenaCore>()?;
    m.add_class::<prefix::PrefixCore>()?;
    m.add_class::<prefix::PrefixHashes>()?;
    Ok(())
}
