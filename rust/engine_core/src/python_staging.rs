//! Steps the runner builds on the host, and the rows' sampling settings
//! read off its records (`gllm._engine_core.encode_host_rows`,
//! `pack_sampling` and `sampling_params`); the context chunks of MLA
//! prefill rows (`mla_context_chunks`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};

use crate::mla;
use crate::plan::HostRows;
use crate::sampling;

/// `(temperature, top_p, top_k)` of a record, resolved (see
/// [`sampling::resolve`]).
fn settings(seq: &Bound<'_, PyAny>, vocab: i32) -> PyResult<(f32, f32, i32)> {
    Ok(sampling::resolve(
        seq.getattr("temperature")?.extract()?,
        seq.getattr("top_p")?.extract()?,
        seq.getattr("top_k")?.extract()?,
        vocab,
    ))
}

/// A record's `(temperature, top_p, top_k)` as ordinary sampling reads
/// them: temperature 1 when at most 1e-5, top-k 1 for temperature 0 and
/// `vocab_size` for -1.
#[pyfunction]
pub fn sampling_params(seq: &Bound<'_, PyAny>, vocab_size: i32) -> PyResult<(f32, f32, i32)> {
    settings(seq, vocab_size)
}

fn packed(seqs: &Bound<'_, PyAny>, vocab: i32) -> PyResult<Vec<i32>> {
    let mut rows = Vec::new();
    for seq in seqs.try_iter()? {
        let seq = seq?;
        let penalty = match seq.getattr_opt("repetition_penalty")? {
            Some(p) => p.extract()?,
            None => 1.0,
        };
        rows.push((settings(&seq, vocab)?, penalty));
    }
    Ok(sampling::pack(&rows))
}

/// The rows of a step built on the host, packed as its plan carries them:
/// `int32 [5, n]` bytes (see [`sampling::pack`]). A record without a
/// `repetition_penalty` has none.
#[pyfunction]
pub fn pack_sampling<'py>(
    py: Python<'py>,
    seqs: &Bound<'py, PyAny>,
    vocab_size: i32,
) -> PyResult<Bound<'py, PyByteArray>> {
    let bytes: Vec<u8> = packed(seqs, vocab_size)?.iter().flat_map(|w| w.to_le_bytes()).collect();
    Ok(PyByteArray::new(py, &bytes))
}

fn words(b: &[u8], what: &str) -> PyResult<Vec<i64>> {
    if !b.len().is_multiple_of(8) {
        return Err(PyValueError::new_err(format!("{what}: {} bytes is not a multiple of 8", b.len())));
    }
    Ok(b.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect())
}

/// A staged plan of rows built on the host (see [`HostRows::encode`]):
/// each row's cached context `ctx` and input `ids`, its sampling settings
/// off the records `seqs`, and its layout. `layout` is `(table rows,
/// pages, state blocks)` as int64 bytes (state packed by row, `b""`
/// without); `None` puts every row on the page table's `dummy_row`, with
/// the pages its context and query span (at least 1, at most
/// `max_pages`), and its state on block 0. `snapshots` is `(blocks,
/// ends)`: per row the recurrent-state snapshot block (-1 for none) and
/// the position it is taken at.
#[pyfunction]
#[pyo3(signature = (seqs, ctx, ids, *, vocab_size, layout=None, dummy_row=0, page_size=1,
    max_pages=1, state_width=0, num_decode=0, decode_width=1, snapshots=None))]
#[allow(clippy::too_many_arguments)]
pub fn encode_host_rows<'py>(
    py: Python<'py>,
    seqs: &Bound<'py, PyAny>,
    ctx: Vec<i64>,
    ids: Vec<Vec<i64>>,
    vocab_size: i32,
    layout: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>,
    dummy_row: i64,
    page_size: i64,
    max_pages: i64,
    state_width: usize,
    num_decode: usize,
    decode_width: usize,
    snapshots: Option<(Vec<i64>, Vec<i64>)>,
) -> PyResult<Bound<'py, PyBytes>> {
    let n = ctx.len();
    let (table, pages, state) = match layout {
        Some((table, pages, state)) => {
            (words(&table, "table")?, words(&pages, "pages")?, words(&state, "state")?)
        }
        None => {
            if page_size <= 0 {
                return Err(PyValueError::new_err(format!("page size {page_size}")));
            }
            let pages = ctx
                .iter()
                .zip(&ids)
                .map(|(&c, row)| ((c + row.len() as i64 + page_size - 1) / page_size).max(1).min(max_pages))
                .collect();
            (vec![dummy_row; n], pages, vec![0; n * state_width])
        }
    };
    let rows = HostRows {
        ctx,
        ids,
        table,
        pages,
        state_width,
        state,
        sampling: packed(seqs, vocab_size)?,
        num_decode,
        decode_width,
        snapshot: snapshots.as_ref().map_or_else(Vec::new, |s| s.0.clone()),
        snapshot_end: snapshots.map_or_else(Vec::new, |s| s.1),
    };
    let bytes = rows.encode().map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// The chunks in which MLA prefill rows with cached context `ctx` read it
/// back (see [`mla::context_chunks`]): `(chunks, tables, totals, maxima)`,
/// `tables` the `int32` starts, lengths (each `[chunks, rows]`) and row
/// offsets (`[chunks, rows + 1]`), or `None` when no row has context.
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
    let bytes: Vec<u8> = c.starts.iter().chain(&c.lens).chain(&c.offsets)
        .flat_map(|x| x.to_le_bytes()).collect();
    Ok(Some((c.num_chunks, PyByteArray::new(py, &bytes), c.totals, c.maxima)))
}
