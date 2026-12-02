//! Python bindings for the prefix index, plus the per-request hash chain over
//! Python token lists.
use crate::{py, ArenaCore};
use pyo3::exceptions::{PyIndexError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};
use std::collections::HashMap;

#[pyclass(module = "gllm._cache_arena", name = "PrefixCore")]
pub struct PrefixCore {
    inner: cache_arena_core::PrefixCore,
}

impl PrefixCore {
    fn scan_pages(
        &self,
        src: &Bound<'_, PyList>,
        hashes: &mut PrefixHashes,
        page_size: usize,
        count: usize,
        canary: &[i64],
    ) -> PyResult<Vec<usize>> {
        if page_size == 0 || count > src.len() / page_size {
            return Err(PyRuntimeError::new_err("invalid prefix scan length"));
        }
        self.inner
            .scan(count, canary, |i| hashes.page_hash(src, page_size, i))
    }
}

#[pymethods]
impl PrefixCore {
    #[new]
    fn new(count: usize) -> Self {
        Self { inner: cache_arena_core::PrefixCore::new(count) }
    }
    fn lookup(&self, hash: isize, canary: Vec<i64>) -> Option<usize> {
        self.inner.lookup(hash, &canary)
    }
    fn scan(
        &self,
        src: &Bound<'_, PyList>,
        hashes: &mut PrefixHashes,
        page_size: usize,
        count: usize,
        canary: Vec<i64>,
    ) -> PyResult<Vec<usize>> {
        self.scan_pages(src, hashes, page_size, count, &canary)
    }
    fn register(&mut self, p: usize, hash: isize, canary: Vec<i64>, replace: bool) -> PyResult<()> {
        py(self.inner.register(p, hash, canary, replace))
    }
    fn retain(&mut self, pages: Vec<usize>) -> PyResult<()> {
        py(self.inner.retain(pages))
    }
    fn release(&mut self, pages: Vec<usize>) -> PyResult<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        py(self.inner.release(pages))
    }
    #[allow(clippy::too_many_arguments)]
    fn retain_scanned(
        &mut self,
        mut arena: PyRefMut<'_, ArenaCore>,
        group: usize,
        src: &Bound<'_, PyList>,
        hashes: &mut PrefixHashes,
        page_size: usize,
        count: usize,
        canary: Vec<i64>,
    ) -> PyResult<Vec<usize>> {
        let pages = self.scan_pages(src, hashes, page_size, count, &canary)?;
        py(self.inner.retain_pages(&mut arena.inner, group, pages))
    }
    fn release_arena(
        &mut self,
        mut arena: PyRefMut<'_, ArenaCore>,
        group: usize,
        pages: Vec<usize>,
    ) -> PyResult<()> {
        py(self.inner.release_arena(&mut arena.inner, group, pages))
    }
    fn evict(&mut self, p: usize) -> PyResult<()> {
        py(self.inner.evict(p))
    }
    fn assert_evictable(&self, p: usize) -> PyResult<()> {
        py(self.inner.assert_evictable(p))
    }
    fn __len__(&self) -> usize {
        self.inner.len()
    }
    fn __getitem__(&self, p: usize) -> PyResult<Option<usize>> {
        py(self.inner.snapshot(p))
    }
    fn mirror_snapshots(&mut self, pages: Vec<usize>, slots: Vec<isize>) -> PyResult<()> {
        py(self.inner.mirror_snapshots(pages, slots))
    }
    fn snapshot(&self, p: usize) -> PyResult<Option<usize>> {
        py(self.inner.snapshot(p))
    }
    fn set_snapshot(&mut self, p: usize, slot: Option<usize>) -> PyResult<()> {
        py(self.inner.set_snapshot(p, slot))
    }
    fn prepare_snapshot(&mut self, p: usize) -> PyResult<Option<usize>> {
        py(self.inner.prepare_snapshot(p))
    }
    fn publish(&mut self, p: usize, slot: usize) -> PyResult<()> {
        py(self.inner.publish(p, slot))
    }
    fn valid_snapshot(&mut self, p: usize) -> PyResult<Option<usize>> {
        py(self.inner.valid_snapshot(p))
    }
    fn pin(&mut self, p: usize) -> PyResult<()> {
        py(self.inner.pin(p))
    }
    fn unpin(&mut self, p: usize) -> PyResult<()> {
        py(self.inner.unpin(p))
    }
    fn oldest_snapshot(&self) -> Option<usize> {
        self.inner.oldest_snapshot()
    }
    fn reclaimable(&self) -> usize {
        self.inner.reclaimable()
    }
    fn can_release_snapshot(&self, p: usize) -> PyResult<()> {
        py(self.inner.can_release_snapshot(p))
    }
    fn cacheable(&self, p: usize) -> PyResult<bool> {
        py(self.inner.cacheable(p))
    }
    // Diagnostic snapshots are never used in the scheduling hot path.
    fn refs(&self) -> Vec<usize> {
        self.inner.refs()
    }
    fn hashes(&self) -> Vec<isize> {
        self.inner.hashes()
    }
    fn canaries(&self) -> Vec<Option<Vec<i64>>> {
        self.inner.canaries()
    }
    fn set_canary(&mut self, p: usize, canary: Vec<i64>) -> PyResult<()> {
        py(self.inner.set_canary(p, canary))
    }
    fn snapshots(&self) -> Vec<Option<usize>> {
        self.inner.snapshots()
    }
    fn validity(&self) -> Vec<bool> {
        self.inner.validity()
    }
    fn pins(&self) -> HashMap<usize, usize> {
        self.inner.pins()
    }
    fn lru(&self) -> Vec<usize> {
        self.inner.lru()
    }
    fn index(&self) -> HashMap<isize, usize> {
        self.inner.index()
    }
}

/// Per-request chain. Holding the source prevents Python id reuse; page size
/// changes reset the chain even when the source object itself is unchanged.
#[pyclass(module = "gllm._cache_arena")]
pub struct PrefixHashes {
    source: Py<PyList>,
    page_size: usize,
    hashes: Vec<isize>,
}
#[pymethods]
impl PrefixHashes {
    #[new]
    fn new(source: &Bound<'_, PyList>) -> Self {
        Self {
            source: source.clone().unbind(),
            page_size: 0,
            hashes: Vec::new(),
        }
    }
    fn matches_source(&self, src: &Bound<'_, PyList>) -> bool {
        self.source.bind(src.py()).is(src)
    }
    fn __deepcopy__(&self, py: Python<'_>, memo: &Bound<'_, PyDict>) -> PyResult<Self> {
        let source = py
            .import("copy")?
            .getattr("deepcopy")?
            .call1((self.source.bind(py), memo))?
            .cast_into::<PyList>()?;
        Ok(Self {
            source: source.unbind(),
            page_size: self.page_size,
            hashes: self.hashes.clone(),
        })
    }
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyType>, (Py<PyList>,), (usize, Vec<isize>)) {
        (
            py.get_type::<Self>(),
            (self.source.clone_ref(py),),
            (self.page_size, self.hashes.clone()),
        )
    }
    fn __setstate__(&mut self, py: Python<'_>, state: (usize, Vec<isize>)) -> PyResult<()> {
        let (page_size, hashes) = state;
        if (!hashes.is_empty() && page_size == 0)
            || (page_size != 0 && hashes.len() > self.source.bind(py).len() / page_size)
        {
            return Err(PyRuntimeError::new_err("invalid prefix hash state"));
        }
        self.page_size = page_size;
        self.hashes = hashes;
        Ok(())
    }
    fn __len__(&self) -> usize {
        self.hashes.len()
    }
    fn page_hash(
        &mut self,
        src: &Bound<'_, PyList>,
        page_size: usize,
        idx: usize,
    ) -> PyResult<isize> {
        if page_size == 0 || idx >= src.len() / page_size {
            return Err(PyIndexError::new_err("hash requires a complete page"));
        }
        if !self.source.bind(src.py()).is(src) || self.page_size != page_size {
            self.source = src.clone().unbind();
            self.page_size = page_size;
            self.hashes.clear();
        }
        while self.hashes.len() <= idx {
            let i = self.hashes.len();
            let prev = if i == 0 {
                0x9e3779b97f4a7c15u64.into_pyobject(src.py())?.into_any()
            } else {
                self.hashes[i - 1].into_pyobject(src.py())?.into_any()
            };
            // CPython performs the contiguous slice/copy in C, avoiding one
            // PyO3 bound-object conversion and temporary Vec entry per token.
            let tokens = src.get_slice(i * page_size, (i + 1) * page_size).to_tuple();
            let key = PyTuple::new(src.py(), [prev, tokens.into_any()])?;
            self.hashes.push(key.hash()?);
        }
        Ok(self.hashes[idx])
    }
}
