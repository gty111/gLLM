//! Writes between the registered GPU memory of two processes.

use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// `(address, bytes, device)` of registered GPU memory.
pub(crate) type Piece = (u64, u64, u32);

/// NIXL, as the encoder's sender and the prefill/decode handoff use it.
pub(crate) trait Transport {
    type Write;
    /// Add the remote agent `meta` describes; its name.
    fn connect(&mut self, meta: &[u8]) -> Result<String, String>;
    fn disconnect(&mut self, agent: &str);
    /// Start writing the `local` pieces to the paired `remote` ones.
    fn write(&mut self, local: &[Piece], remote: &[Piece], agent: &str) -> Result<Self::Write, String>;
    fn landed(&mut self, write: &Self::Write) -> Result<bool, String>;
    fn release(&mut self, write: Self::Write);
    fn notify(&mut self, agent: &str, message: &[u8]) -> Result<(), String>;
}

/// A `gllm.transfer.nixl_transfer.NixlEndpoint`.
pub(crate) struct Nixl(pub(crate) Py<PyAny>);

impl Nixl {
    pub(crate) fn call<T>(&self, f: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>) -> Result<T, String> {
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
