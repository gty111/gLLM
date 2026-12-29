//! `EncoderCore`: the encoder service's GPU worker apart from its vision
//! tower. Two Python threads use it: one encodes the segments it hands out,
//! the other runs [`EncoderCore::serve`], which takes the service's commands
//! ([`gllm_disagg::wire`]) and makes every NIXL call.

mod items;
mod sender;

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyList};

use gllm_disagg::wire::{Command, Event};
use serde_bytes::ByteBuf;

use crate::link::{Pull, Push};
use crate::ports::link_error;
use crate::record;
use items::{Items, Layout};
use sender::{Piece, SendBuffer, Sender, Transport};

fn failed(why: String) -> PyErr {
    PyRuntimeError::new_err(why)
}

/// How long the loop waits for a command while segments are on their way,
/// and while nothing is.
const BUSY_WAIT: Duration = Duration::from_millis(1);
const IDLE_WAIT: Duration = Duration::from_millis(50);

/// A `gllm.transfer.nixl_transfer.NixlEndpoint`.
struct Nixl(Py<PyAny>);

impl Nixl {
    fn call<T>(&self, f: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>) -> Result<T, String> {
        Python::attach(|py| f(self.0.bind(py)).map_err(|e| e.to_string()))
    }
}

impl Transport for Nixl {
    type Write = Py<PyAny>;

    fn connect(&mut self, meta: &[u8]) -> Result<String, String> {
        self.call(|n| n.call_method1("connect", (PyBytes::new(n.py(), meta),))?.extract())
    }

    fn disconnect(&mut self, agent: &str) {
        if let Err(e) = self.call(|n| n.call_method1("disconnect", (agent,)).map(|_| ())) {
            tracing::warn!("disconnecting {agent}: {e}");
        }
    }

    fn write(&mut self, local: &[Piece], remote: &[Piece], agent: &str) -> Result<Self::Write, String> {
        self.call(|n| Ok(n.call_method1("write_descs", (local.to_vec(), remote.to_vec(), agent))?.unbind()))
    }

    fn landed(&mut self, write: &Self::Write) -> Result<bool, String> {
        self.call(|n| n.call_method1("is_done", (write,))?.extract())
    }

    fn release(&mut self, write: Self::Write) {
        if let Err(e) = self.call(|n| n.call_method1("release", (write,)).map(|_| ())) {
            tracing::warn!("releasing a write: {e}");
        }
    }

    fn notify(&mut self, agent: &str, message: &[u8]) -> Result<(), String> {
        self.call(|n| n.call_method1("notify", (agent, PyBytes::new(n.py(), message))).map(|_| ()))
    }
}

struct Shared {
    items: Mutex<Items>,
    /// Segments came in, pages came free, or the item being encoded failed.
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Items> {
        self.items.lock().expect("encoder items")
    }

    /// Wait until `f` gives something.
    fn wait<T>(&self, mut f: impl FnMut(&mut Items) -> Option<T>) -> T {
        let mut items = self.lock();
        loop {
            if let Some(got) = f(&mut items) {
                return got;
            }
            items = self.changed.wait(items).expect("encoder items");
        }
    }
}

#[pyclass(module = "gllm._worker", frozen)]
pub struct EncoderCore {
    shared: Arc<Shared>,
    row_bytes: usize,
    rows_per_page: usize,
    capacity: usize,
}

#[pymethods]
impl EncoderCore {
    /// Rows of `row_bytes` are staged in pages of about 1 MiB: room for the
    /// largest item, `max_rows`, and `cache_mb` of finished ones kept for
    /// repeats. `merge` is the vision tower's spatial merge size; a video is
    /// encoded in up to `video_segments` runs of temporal groups.
    #[new]
    fn new(row_bytes: usize, max_rows: usize, cache_mb: f64, merge: usize, video_segments: usize) -> PyResult<Self> {
        if row_bytes == 0 || merge == 0 {
            return Err(failed(format!("rows of {row_bytes} bytes, merge size {merge}")));
        }
        let rows_per_page = ((1 << 20) / row_bytes).max(1);
        let cache_pages = (cache_mb * f64::from(1 << 20)) as usize / (rows_per_page * row_bytes);
        let pages = max_rows.div_ceil(rows_per_page) + cache_pages;
        let layout = Layout { row_bytes, rows_per_page, pages, merge, video_segments };
        let items = Mutex::new(Items::new(layout).map_err(failed)?);
        let shared = Arc::new(Shared { items, changed: Condvar::new() });
        Ok(Self { shared, row_bytes, rows_per_page, capacity: layout.capacity() })
    }

    /// Size of the send buffer the rows are staged in.
    #[getter]
    fn buffer_bytes(&self) -> usize {
        self.capacity * self.row_bytes
    }

    /// GPU thread: wait for the next segment to encode; its inputs, tensors
    /// as [`crate::record`] gives them. `encoded` or `encode_failed` ends it.
    fn next_segment<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let inputs = py.detach(|| self.shared.wait(Items::next_segment));
        record::tensors(py, &inputs)
    }

    /// GPU thread: where the segment's `rows` encoded rows go, as row
    /// numbers of the send buffer (int64); waits for free pages. `None` when
    /// the item is not wanted any more. Its inputs may go: they were read.
    fn stage<'py>(&self, py: Python<'py>, rows: usize) -> PyResult<Option<Bound<'py, PyByteArray>>> {
        let per_page = self.rows_per_page;
        let place = |pages: &[usize]| -> Vec<u8> {
            (0..rows).flat_map(|r| ((pages[r / per_page] * per_page + r % per_page) as i64).to_le_bytes()).collect()
        };
        let index = py.detach(|| {
            self.shared.lock().inputs_read();
            self.shared.wait(|items| {
                if !items.wanted() {
                    return Some(Ok(None));
                }
                items.stage(rows).map(|pages| pages.map(|p| Some(place(p)))).transpose()
            })
        });
        Ok(index.map_err(failed)?.map(|index| PyByteArray::new(py, &index)))
    }

    /// GPU thread: the segment is over, its rows where `stage` said.
    fn encoded(&self) {
        self.shared.lock().encoded(Ok(()));
    }

    /// GPU thread: encoding the segment failed, and so did its item.
    fn encode_failed(&self, why: String) {
        self.shared.lock().encoded(Err(why));
    }

    /// Serve the commands arriving at `commands` until a link closes, events
    /// going to `events`. `nixl` is the endpoint the send buffer, at address
    /// `base` of `device`, is registered with; `ready` is its metadata, the
    /// feature width, the media processor's hash and the model's dtype.
    #[pyo3(signature = (encoder_id, commands, events, nixl, *, agent, base, device, ready))]
    #[allow(clippy::too_many_arguments)]
    fn serve(
        &self,
        py: Python<'_>,
        encoder_id: String,
        commands: &str,
        events: &str,
        nixl: Py<PyAny>,
        agent: String,
        base: u64,
        device: u32,
        ready: (Vec<u8>, u64, String, String),
    ) -> PyResult<()> {
        let (nixl_meta, feat_dim, processor_config_hash, dtype) = ready;
        let ready = Event::Ready {
            agent_name: agent,
            nixl_meta: ByteBuf::from(nixl_meta),
            feat_dim,
            processor_config_hash,
            staging_rows: self.capacity as u64,
            dtype,
        };
        let mut sender = Sender::new(encoder_id, Nixl(nixl), SendBuffer { base, device });
        py.detach(|| -> anyhow::Result<()> {
            let (mut commands, events) = (Pull::bind(commands)?, Push::connect(events));
            events.send(vec![ready.encode().into()])?;
            loop {
                let busy = sender.busy() || self.shared.lock().busy();
                commands.wait(if busy { BUSY_WAIT } else { IDLE_WAIT })?;
                while let Some(message) = commands.take()? {
                    let command: Command = rmp_serde::from_slice(&message.concat())?;
                    sender.apply(command, &self.shared.items).map_err(anyhow::Error::msg)?;
                }
                for event in sender.step(&self.shared.items, Instant::now()) {
                    events.send(vec![event.encode().into()])?;
                }
                self.shared.changed.notify_all();
            }
        })
        .map_err(link_error)
    }
}
