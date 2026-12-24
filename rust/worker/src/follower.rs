//! A later pipeline stage's requests (`gllm._worker.Followers`): the first
//! stage registers each once, and its plans then name them by slot.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use gllm_protocol::Register;

use crate::record::{Records, Request};

fn i64s<'a>(b: &'a [u8], what: &str) -> PyResult<impl Iterator<Item = i64> + 'a> {
    if !b.len().is_multiple_of(8) {
        return Err(PyValueError::new_err(format!("{what}: {} bytes is not a multiple of 8", b.len())));
    }
    Ok(b.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)))
}

fn slot(x: i64, what: &str) -> PyResult<u32> {
    u32::try_from(x).map_err(|_| PyValueError::new_err(format!("{what}: slot {x}")))
}

type Followed = (Vec<(u64, u32)>, Vec<(u32, Py<Request>)>, Vec<Py<Request>>);

#[pyclass(module = "gllm._worker", unsendable)]
#[derive(Default)]
pub struct Followers {
    records: Records,
}

#[pymethods]
impl Followers {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Keep the records of msgpack-encoded `Register`s; returns them.
    fn register(&mut self, py: Python<'_>, registers: &[u8]) -> PyResult<Vec<Py<Request>>> {
        Register::decode_all(registers)
            .map_err(PyValueError::new_err)?
            .into_iter()
            .map(|reg| {
                let seq_id = reg.seq_id;
                let record = Py::new(py, Request::from_register(py, reg))?;
                self.records.insert(seq_id, record.clone_ref(py));
                Ok(record)
            })
            .collect()
    }

    /// Forget a request released between plans; returns the slot it held.
    fn evict(&mut self, py: Python<'_>, seq_id: u64) -> Option<u32> {
        self.records.forget(py, seq_id)
    }

    fn __len__(&self) -> usize {
        self.records.len()
    }

    /// Apply a plan, given its host fields as int64 bytes: the slots it
    /// releases, then the payload's `Register`s, then its admitted `(slot,
    /// request id)` pairs. Returns `(released, admitted, rows)`: `(request
    /// id, slot)` of each released request, `(slot, record)` of each
    /// admitted one, and each row's record.
    fn follow(
        &mut self,
        py: Python<'_>,
        released: &[u8],
        registers: &[u8],
        admitted: &[u8],
        reqs: &[u8],
    ) -> PyResult<Followed> {
        let gone = i64s(released, "released")?
            .map(|r| {
                let r = slot(r, "released")?;
                Ok((self.records.release(py, r)?, r))
            })
            .collect::<PyResult<_>>()?;
        if !registers.is_empty() {
            self.register(py, registers)?;
        }
        let pairs: Vec<i64> = i64s(admitted, "admitted")?.collect();
        if !pairs.len().is_multiple_of(2) {
            return Err(PyValueError::new_err("admitted: odd number of words"));
        }
        let new = pairs
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| {
                let r = slot(p[0], "admitted")?;
                Ok((r, self.records.admit(py, r, p[1] as u64)?))
            })
            .collect::<PyResult<_>>()?;
        let rows = i64s(reqs, "req")?
            .map(|r| self.records.at(py, slot(r, "req")?))
            .collect::<PyResult<_>>()?;
        Ok((gone, new, rows))
    }
}
