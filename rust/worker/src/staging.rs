//! Encoded steps the core does not plan (`gllm._worker.padding_step` and
//! `draft_step`), and the context chunks of MLA prefill rows
//! (`mla_context_chunks`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};

use gllm_engine_core::mla;
use gllm_engine_core::unplanned::{self, Padding};

/// `decodes` rows of `width` tokens after one cached token (verify rows if
/// `width` is above 1), then a whole prompt of each length in `prefills`, all
/// on the page table's `row` and the recurrent-state slots `state` (see [`Padding::step`]).
#[pyfunction]
#[pyo3(signature = (decodes, width, prefills, *, row, page_size, max_pages, state))]
#[allow(clippy::too_many_arguments)]
pub fn padding_step<'py>(
    py: Python<'py>, decodes: usize, width: u32, prefills: Vec<u32>,
    row: u32, page_size: u32, max_pages: u32, state: Vec<u32>,
) -> PyResult<Bound<'py, PyBytes>> {
    if width == 0 || page_size == 0 || max_pages == 0 || prefills.contains(&0) {
        return Err(PyValueError::new_err("a padding step of empty rows or pages"));
    }
    let step = Padding { row, page_size, max_pages, state }.step(decodes, width, &prefills);
    Ok(PyBytes::new(py, &step.encode()))
}

/// One token per row after `ctx` cached ones, on the page-table rows and
/// recurrent-state slots of a planned step (see [`unplanned::draft_step`]).
#[pyfunction]
pub fn draft_step(
    py: Python<'_>, ctx: Vec<u32>, rows: Vec<u32>, pages: Vec<u32>, state: Vec<u32>, mrope_delta: Vec<i64>,
) -> PyResult<Bound<'_, PyBytes>> {
    let step = unplanned::draft_step(ctx, rows, pages, state, mrope_delta).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &step.encode()))
}

/// The chunks in which MLA prefill rows with cached context `ctx` read it
/// back (see [`mla::context_chunks`]): `(chunks, tables, totals, maxima)`,
/// `tables` the `int32` starts (`[chunks, rows]`) and row offsets
/// (`[chunks, rows + 1]`), or `None` when no row has context.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn mla_context_chunks<'py>(
    py: Python<'py>,
    ctx: Vec<i64>,
    workspace: i64,
    page_size: i64,
) -> PyResult<Option<(usize, Bound<'py, PyByteArray>, Vec<i64>, Vec<i64>)>> {
    let Some(c) = mla::context_chunks(&ctx, workspace, page_size).map_err(PyValueError::new_err)? else {
        return Ok(None);
    };
    let bytes: Vec<u8> = c.starts.iter().chain(&c.offsets)
        .flat_map(|x| x.to_le_bytes()).collect();
    Ok(Some((c.num_chunks, PyByteArray::new(py, &bytes), c.totals, c.maxima)))
}
