//! One request handed from a prefill worker (P) to a decode worker (D), with
//! one core each, over a socket pair of its own.
//!
//! P offers the prompt, D reserves pages and names them, P writes the KV
//! there and says so, D confirms. The socket carries control messages only.
//! Once D named its pages, just P's word that it launched no write or that
//! the write completed makes them safe; anything else leaves the outcome
//! unknown and both cores pinned.

use std::io::{ErrorKind, Read as _, Write as _};
use std::os::fd::{FromRawFd as _, OwnedFd};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_bytes::ByteBuf;

use gllm_disagg::paging::{Paged, copy_pieces};
use gllm_engine_core::sched::Core;
use gllm_engine_core::sched::handoff::{CopyFailure, ImportOutcome, PdPrompt};

use crate::engine::EngineCore;
use crate::nixl::{Nixl, Piece, Transport};
use crate::record::Request;

/// Between checks for signals while waiting for the peer.
const SLICE: Duration = Duration::from_millis(50);
/// Between checks whether a write landed.
const POLL: Duration = Duration::from_micros(100);
/// No message is larger: a prompt of ten million tokens fits.
const MAX_FRAME: usize = 64 << 20;

/// What the protocol needs of its process.
trait Host: Transport {
    /// This side's transport metadata, for the peer's `connect`.
    fn metadata(&mut self) -> Result<Vec<u8>, String>;
    /// Wait for the device's earlier work: P's pages are read next, D's are
    /// written.
    fn drain(&mut self) -> Result<(), String>;
    /// Run a short blocking call; fails when a signal's handler does.
    fn pause<R: Send>(&mut self, call: impl FnOnce() -> R + Send) -> Result<R, String>;
}

/// Where a worker's registered arena holds the KV pages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Layout {
    base: u64,
    length: u64,
    device: u32,
    /// Bytes from one page of a bank to its next.
    page_stride: u64,
    num_pages: u32,
    /// Each layer's keys, then values: offset in the arena, bytes per token.
    banks: Vec<(u64, u64)>,
}

/// The pages P writes to.
#[derive(Debug, Serialize, Deserialize)]
struct Target {
    agent: ByteBuf,
    layout: Layout,
    pages: Vec<u32>,
}

#[derive(Debug, Serialize, Deserialize)]
enum FromPrefill {
    /// The first token ended the request.
    Finished,
    Offer { compatibility: String, prompt: PdPrompt },
    Written,
    /// No write was launched.
    Cancelled,
}

#[derive(Debug, Serialize, Deserialize)]
enum FromDecode {
    Refused(String),
    Reserved(Target),
    RolledBack,
    Committed,
}

/// What became of a handoff, when that is certain.
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    /// P kept the whole request.
    Finished,
    Refused(String),
    Committed(PdPrompt),
}

/// Messages over the socket. The timeout bounds a whole message, so a peer
/// that stalls inside one is noticed too.
struct Channel {
    stream: UnixStream,
    timeout: Duration,
}

impl Channel {
    /// Move bytes with `io(stream, done)` until `len` are done.
    fn all(
        &mut self, host: &mut impl Host, len: usize, deadline: Instant,
        mut io: impl FnMut(&mut UnixStream, usize) -> std::io::Result<usize> + Send,
    ) -> Result<(), String> {
        let mut done = 0;
        while done < len {
            let left = deadline.saturating_duration_since(Instant::now());
            let slice = Some(left.clamp(Duration::from_millis(1), SLICE));
            let stream = &mut self.stream;
            stream.set_read_timeout(slice).and_then(|()| stream.set_write_timeout(slice)).map_err(|e| e.to_string())?;
            match host.pause(|| io(stream, done))? {
                Ok(n) if n > 0 => done += n,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                    if left.is_zero() {
                        return Err("the handoff peer timed out".into());
                    }
                }
                Err(e) if !matches!(e.kind(), ErrorKind::BrokenPipe | ErrorKind::ConnectionReset) => {
                    return Err(format!("handoff socket: {e}"));
                }
                _ => return Err("the peer closed the handoff".into()),
            }
        }
        Ok(())
    }

    fn send(&mut self, host: &mut impl Host, message: &impl Serialize) -> Result<(), String> {
        let body = rmp_serde::to_vec(message).expect("msgpack encoding of plain data");
        let mut frame = (body.len() as u32).to_le_bytes().to_vec();
        frame.extend(body);
        let deadline = Instant::now() + self.timeout;
        self.all(host, frame.len(), deadline, |s, at| s.write(&frame[at..]))
    }

    fn recv<T: DeserializeOwned>(&mut self, host: &mut impl Host, timeout: Duration) -> Result<T, String> {
        let deadline = Instant::now() + timeout;
        let mut head = [0; 4];
        self.all(host, 4, deadline, |s, at| s.read(&mut head[at..]))?;
        let len = u32::from_le_bytes(head) as usize;
        if len > MAX_FRAME {
            return Err(format!("a handoff message of {len} bytes"));
        }
        let mut body = vec![0; len];
        self.all(host, len, deadline, |s, at| s.read(&mut body[at..]))?;
        rmp_serde::from_slice(&body).map_err(|e| format!("a malformed handoff message: {e}"))
    }
}

/// A worker's KV pages, registered with the transport for its lifetime.
struct Kv<H: Host> {
    host: H,
    layout: Layout,
    /// The most tokens a request may hold.
    max_len: usize,
    /// Equal on two workers that can use each other's KV.
    compatibility: String,
    /// The connected peer, by its metadata.
    peer: Option<(ByteBuf, String)>,
    /// A write that may still run. Kept, so that it is never released.
    unresolved: Option<H::Write>,
}

impl<H: Host> Kv<H> {
    /// The paired pieces of the first `rows` tokens in `pages` and in
    /// `target`: only computed rows, never what pads a page.
    fn pieces(&self, pages: &[u32], target: &Target, rows: usize, page_size: usize) -> Result<(Vec<Piece>, Vec<Piece>), String> {
        let (src, dst) = (&self.layout, &target.layout);
        let widths = |l: &Layout| l.banks.iter().map(|b| b.1).collect::<Vec<_>>();
        if widths(src) != widths(dst) {
            return Err("incompatible KV layout".into());
        }
        let mut seen = target.pages.clone();
        seen.sort_unstable();
        seen.dedup();
        if target.pages.len() != rows.div_ceil(page_size) || seen.len() != target.pages.len()
            || seen.last().is_some_and(|&p| p >= dst.num_pages)
        {
            return Err("invalid destination pages".into());
        }
        let wide = |pages: &[u32]| pages.iter().map(|&p| u64::from(p)).collect::<Vec<_>>();
        let (src_pages, dst_pages) = (wide(pages), wide(&target.pages));
        let side = |pages, l: &Layout, first_row| Paged {
            pages, rows_per_page: page_size as u64, first_row, base: 0, page_stride: l.page_stride,
        };
        let (mut local, mut remote) = (Vec::new(), Vec::new());
        // Merge banks across the full prefix. The tail skips unused rows in each bank.
        let tail = rows % page_size;
        let full = rows - tail;
        for (first, count) in [(0, full), (full, tail)] {
            if count == 0 {
                continue;
            }
            let source = side(&src_pages, src, first as u64);
            let destination = side(&dst_pages, dst, first as u64);
            let mut banks = src.banks.iter().zip(&dst.banks)
                .map(|(&(s, bytes), &(d, _))| (s, d, bytes))
                .peekable();
            while let Some((from, to, mut bytes)) = banks.next() {
                if count >= page_size {
                    while let Some(&(next_src, next_dst, width)) = banks.peek() {
                        let span = bytes * page_size as u64;
                        if next_src.checked_sub(from) != Some(span) || next_dst.checked_sub(to) != Some(span) {
                            break;
                        }
                        bytes += width;
                        banks.next();
                    }
                }
                for (s, d, n) in copy_pieces(&source, &destination, count as u64, bytes)? {
                    if to + d + n > dst.length {
                        return Err("the destination lies outside its arena".into());
                    }
                    local.push((src.base + from + s, n, src.device));
                    remote.push((dst.base + to + d, n, dst.device));
                }
            }
        }
        Ok((local, remote))
    }

    /// All of P's side that can fail before a write is launched.
    fn prepare(&mut self, pages: &[u32], target: &Target, prompt: &PdPrompt) -> Result<(Vec<Piece>, Vec<Piece>, String), String> {
        let (local, remote) = self.pieces(pages, target, prompt.prompt_len(), prompt.page_size)?;
        let agent = match &self.peer {
            Some((meta, agent)) if *meta == target.agent => agent.clone(),
            _ => {
                let agent = self.host.connect(&target.agent)?;
                self.peer = Some((target.agent.clone(), agent.clone()));
                agent
            }
        };
        self.host.drain()?;
        Ok((local, remote, agent))
    }

    /// A failed launch or a timeout does not prove that the write stopped.
    fn write(&mut self, local: &[Piece], remote: &[Piece], agent: &str, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        let write = self.unresolved.insert(self.host.write(local, remote, agent)?);
        while !self.host.landed(write)? {
            if Instant::now() > deadline {
                return Err("the KV write timed out".into());
            }
            self.host.pause(|| std::thread::sleep(POLL))?;
        }
        self.host.release(self.unresolved.take().expect("the landed write"));
        Ok(())
    }

    /// P: hand `core`'s ready request over. After an error it stays pinned.
    fn send(&mut self, core: &mut Core, ch: &mut Channel) -> Result<Outcome, String> {
        let (pages, prompt) = core.pd_export().map_err(|e| e.0)?;
        let outcome = self.offer(ch, &pages, prompt)?;
        core.pd_resolve(matches!(outcome, Outcome::Committed(_))).map_err(|e| e.0)?;
        Ok(outcome)
    }

    fn offer(&mut self, ch: &mut Channel, pages: &[u32], prompt: PdPrompt) -> Result<Outcome, String> {
        let timeout = ch.timeout;
        let offer = FromPrefill::Offer { compatibility: self.compatibility.clone(), prompt: prompt.clone() };
        ch.send(&mut self.host, &offer)?;
        let target = match ch.recv(&mut self.host, timeout)? {
            FromDecode::Refused(reason) => return Ok(Outcome::Refused(reason)),
            FromDecode::Reserved(target) => target,
            other => return Err(format!("unexpected reservation reply {other:?}")),
        };
        let refusal = match self.prepare(pages, &target, &prompt) {
            Ok((local, remote, agent)) => {
                self.write(&local, &remote, &agent, timeout)?;
                None
            }
            Err(reason) => Some(format!("could not prepare the KV write: {reason}")),
        };
        ch.send(&mut self.host, if refusal.is_none() { &FromPrefill::Written } else { &FromPrefill::Cancelled })?;
        match (ch.recv(&mut self.host, timeout)?, refusal) {
            (FromDecode::Committed, None) => Ok(Outcome::Committed(prompt)),
            (FromDecode::RolledBack, Some(reason)) => Ok(Outcome::Refused(reason)),
            (other, _) => Err(format!("unexpected handoff reply {other:?}")),
        }
    }

    /// D: take over the request P offers. After an error the core is
    /// pinned if P may still write to it.
    fn receive(&mut self, core: &mut Core, ch: &mut Channel) -> Result<Outcome, String> {
        let timeout = ch.timeout;
        let (compatibility, prompt) = match ch.recv(&mut self.host, timeout)? {
            FromPrefill::Finished => return Ok(Outcome::Finished),
            FromPrefill::Offer { compatibility, prompt } => (compatibility, prompt),
            other => return Err(format!("unexpected handoff offer {other:?}")),
        };
        /// Why no KV was written, and whether P waits for a rollback.
        struct Stopped {
            reason: String,
            exposed: bool,
        }
        let refused = |reason: String| CopyFailure::Stopped(Stopped { reason, exposed: false });
        let unknown = |reason: String| CopyFailure::Unknown(Stopped { reason, exposed: true });
        let imported = core.pd_import(prompt.clone(), |pages| {
            if compatibility != self.compatibility {
                return Err(refused("incompatible model or KV layout".into()));
            }
            // The budget is already resolved, but each worker has its own limit.
            if prompt.prompt_len() + prompt.output_len > self.max_len {
                return Err(refused("the request does not fit the decode worker's context window".into()));
            }
            let ready = self.host.drain().and_then(|()| self.host.metadata());
            let agent = ready.map_err(|e| refused(format!("could not prepare destination KV: {e}")))?;
            let target = Target { agent: ByteBuf::from(agent), layout: self.layout.clone(), pages: pages.to_vec() };
            // Even a failed send may have named the pages.
            ch.send(&mut self.host, &FromDecode::Reserved(target)).map_err(unknown)?;
            // Giving up before P does would lose a request P still completes.
            match ch.recv(&mut self.host, 2 * timeout).map_err(unknown)? {
                FromPrefill::Written => Ok(()),
                FromPrefill::Cancelled => {
                    Err(CopyFailure::Stopped(Stopped { reason: "the prefill worker launched no write".into(), exposed: true }))
                }
                other => Err(unknown(format!("unexpected write completion {other:?}"))),
            }
        });
        let (reply, outcome) = match imported.map_err(|e| e.0)? {
            ImportOutcome::Committed => (FromDecode::Committed, Outcome::Committed(prompt)),
            ImportOutcome::Rejected(e) => (FromDecode::Refused(e.0.clone()), Outcome::Refused(e.0)),
            ImportOutcome::NoSpace => {
                let reason = "the decode worker has no space for the prompt".to_owned();
                (FromDecode::Refused(reason.clone()), Outcome::Refused(reason))
            }
            ImportOutcome::Stopped(Stopped { reason, exposed: true }) => (FromDecode::RolledBack, Outcome::Refused(reason)),
            ImportOutcome::Stopped(Stopped { reason, .. }) => (FromDecode::Refused(reason.clone()), Outcome::Refused(reason)),
            ImportOutcome::Unknown(Stopped { reason, .. }) => return Err(reason),
        };
        ch.send(&mut self.host, &reply)?;
        Ok(outcome)
    }
}

pyo3::create_exception!(gllm._worker, HandoffUnknown, PyRuntimeError, "A handoff whose outcome cannot be established.");

struct PyHost {
    nixl: Nixl,
    /// Waits for the device's work.
    drain: Py<PyAny>,
    /// What a signal handler raised.
    raised: Option<PyErr>,
}

impl Transport for PyHost {
    type Write = Py<PyAny>;
    fn connect(&mut self, meta: &[u8]) -> Result<String, String> {
        self.nixl.connect(meta)
    }
    fn disconnect(&mut self, agent: &str) {
        self.nixl.disconnect(agent);
    }
    fn write(&mut self, local: &[Piece], remote: &[Piece], agent: &str) -> Result<Py<PyAny>, String> {
        self.nixl.write(local, remote, agent)
    }
    fn landed(&mut self, write: &Py<PyAny>) -> Result<bool, String> {
        self.nixl.landed(write)
    }
    fn release(&mut self, write: Py<PyAny>) {
        self.nixl.release(write);
    }
    fn notify(&mut self, agent: &str, message: &[u8]) -> Result<(), String> {
        self.nixl.notify(agent, message)
    }
}

impl Host for PyHost {
    fn metadata(&mut self) -> Result<Vec<u8>, String> {
        self.nixl.call(|n| n.call_method0("local_meta")?.extract())
    }

    fn drain(&mut self) -> Result<(), String> {
        Python::attach(|py| self.drain.call0(py).map(|_| ()).map_err(|e| e.to_string()))
    }

    fn pause<R: Send>(&mut self, call: impl FnOnce() -> R + Send) -> Result<R, String> {
        Python::attach(|py| {
            let result = py.detach(call);
            py.check_signals().map_err(|e| {
                let why = e.to_string();
                self.raised = Some(e);
                why
            })?;
            Ok(result)
        })
    }
}

/// A worker's KV pages as the peer of a [`Handoff`] reaches them.
#[pyclass(module = "gllm._worker", unsendable)]
pub struct KvTransfer(Kv<PyHost>);

#[pymethods]
impl KvTransfer {
    /// `endpoint` is a `NixlEndpoint` that registered `length` bytes at
    /// `base`, and `drain()` waits for the device's work. `banks`: each
    /// layer's keys, then values, as `(offset, bytes per token)`.
    #[new]
    #[pyo3(signature = (endpoint, drain, *, base, length, device, page_stride, num_pages, banks, max_len, compatibility))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        endpoint: Py<PyAny>, drain: Py<PyAny>, base: u64, length: u64, device: u32, page_stride: u64, num_pages: u32,
        banks: Vec<(u64, u64)>, max_len: usize, compatibility: String,
    ) -> Self {
        Self(Kv {
            host: PyHost { nixl: Nixl(endpoint), drain, raised: None },
            layout: Layout { base, length, device, page_stride, num_pages, banks },
            max_len,
            compatibility,
            peer: None,
            unresolved: None,
        })
    }
}

/// One side's end of one handoff attempt: one end of a fresh
/// `socket.socketpair()`, which it takes over.
#[pyclass(module = "gllm._worker")]
pub struct Handoff {
    stream: Option<UnixStream>,
    timeout: Duration,
    /// Why the peer or this side refused, after `False`.
    #[pyo3(get)]
    reason: Option<String>,
}

impl Handoff {
    fn channel(&mut self) -> PyResult<Channel> {
        let stream = self.stream.take().ok_or_else(|| PyRuntimeError::new_err("a handoff takes a fresh socket pair per attempt"))?;
        Ok(Channel { stream, timeout: self.timeout })
    }

    /// The outcome as Python sees it (see [`Self::receive`]).
    fn report(&mut self, py: Python<'_>, kv: &mut Kv<PyHost>, outcome: Result<Outcome, String>) -> PyResult<(Option<bool>, Option<PdPrompt>)> {
        match outcome {
            Ok(Outcome::Finished) => Ok((None, None)),
            Ok(Outcome::Committed(prompt)) => Ok((Some(true), Some(prompt))),
            Ok(Outcome::Refused(reason)) => {
                self.reason = Some(reason);
                Ok((Some(false), None))
            }
            Err(why) => {
                let e = HandoffUnknown::new_err(format!("handoff unresolved, do not retry: {why}"));
                e.set_cause(py, kv.host.raised.take());
                Err(e)
            }
        }
    }
}

#[pymethods]
impl Handoff {
    /// `timeout` seconds bound the KV write, every message and every wait
    /// for a reply; D waits twice as long for the write.
    #[new]
    #[pyo3(signature = (socket, timeout = 30.0))]
    fn new(socket: &Bound<'_, PyAny>, timeout: f64) -> PyResult<Self> {
        let timeout = Duration::try_from_secs_f64(timeout).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let fd: i32 = socket.call_method0("detach")?.extract()?;
        if fd < 0 {
            return Err(PyValueError::new_err("the handoff's socket is closed"));
        }
        // SAFETY: `detach` gave up the socket's ownership of the open `fd`.
        let stream = UnixStream::from(unsafe { OwnedFd::from_raw_fd(fd) });
        stream.set_nonblocking(false)?;
        Ok(Self { stream: Some(stream), timeout, reason: None })
    }

    #[getter]
    fn used(&self) -> bool {
        self.stream.is_none()
    }

    /// P: the first token ended the request, which P already published.
    fn finish(&mut self, kv: &mut KvTransfer, py: Python<'_>) -> PyResult<()> {
        let sent = self.channel()?.send(&mut kv.0.host, &FromPrefill::Finished);
        self.report(py, &mut kv.0, sent.map(|()| Outcome::Finished)).map(|_| ())
    }

    /// P: hand over `core`'s ready request. `True` once D owns it, `False`
    /// when it was refused and stays ready (see `reason`).
    fn send(&mut self, core: &mut EngineCore, kv: &mut KvTransfer, py: Python<'_>) -> PyResult<bool> {
        if core.core.pd_ready().is_none() {
            return Err(PyRuntimeError::new_err("no request is ready for a handoff"));
        }
        let outcome = kv.0.send(&mut core.core, &mut self.channel()?);
        Ok(self.report(py, &mut kv.0, outcome)?.0 == Some(true))
    }

    /// D: take over a request into the idle `core`. `True` once committed,
    /// `False` when refused (see `reason`), `None` when P finished it.
    fn receive(&mut self, core: &mut EngineCore, kv: &mut KvTransfer, py: Python<'_>) -> PyResult<Option<bool>> {
        let outcome = kv.0.receive(&mut core.core, &mut self.channel()?);
        let (taken, prompt) = self.report(py, &mut kv.0, outcome)?;
        if let Some(prompt) = prompt {
            let ids = |tokens: &[i32]| tokens.iter().map(|&t| t as u32).collect::<Vec<_>>();
            // As the source admitted it: the first sample is output.
            let req = gllm_protocol::Request {
                seq_id: prompt.seq_id,
                token_ids: ids(&prompt.history[..prompt.prompt_len()]),
                finish_tokens: ids(&prompt.finish_tokens),
                output_len: prompt.output_len as u64,
                ignore_eos: prompt.ignore_eos,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 1,
                repetition_penalty: 1.0,
                ..Default::default()
            };
            core.records.insert(prompt.seq_id, Py::new(py, Request::new(py, req))?);
        }
        Ok(taken)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use gllm_engine_core::config::{Config, ScheduleMethod};
    use gllm_engine_core::plan::{BatchPlan, Collected};
    use gllm_engine_core::request::Extras;
    use gllm_engine_core::sched::Runner;

    use super::*;

    const PAGE: usize = 4;
    const PAGES: usize = 6;
    /// Two banks whose tokens take 2 and 3 bytes, pages 8 bytes wider.
    const BANKS: [(u64, u64); 2] = [(0, 2), (8, 3)];
    const STRIDE: u64 = 28;
    const FIRST: i32 = 50;

    type Memory = Arc<Mutex<Vec<u8>>>;

    #[derive(Clone, Copy, PartialEq)]
    enum Fault {
        Connect,
        Drain,
        Launch,
        Stuck,
        Broken,
    }

    /// Writes land once polled for a second time, never earlier.
    struct Fake {
        own: Memory,
        peer: Memory,
        fault: Option<Fault>,
        connects: usize,
        polls: usize,
        released: usize,
    }

    impl Transport for Fake {
        type Write = (Vec<Piece>, Vec<Piece>);
        fn connect(&mut self, meta: &[u8]) -> Result<String, String> {
            if self.fault == Some(Fault::Connect) {
                return Err("no route".into());
            }
            self.connects += 1;
            Ok(String::from_utf8(meta.to_vec()).unwrap())
        }
        fn disconnect(&mut self, _: &str) {}
        fn write(&mut self, local: &[Piece], remote: &[Piece], agent: &str) -> Result<Self::Write, String> {
            assert_eq!(agent, "peer");
            if self.fault == Some(Fault::Launch) { Err("ERR".into()) } else { Ok((local.to_vec(), remote.to_vec())) }
        }
        fn landed(&mut self, (local, remote): &Self::Write) -> Result<bool, String> {
            self.polls += 1;
            match self.fault {
                Some(Fault::Stuck) => return Ok(false),
                Some(Fault::Broken) => return Err("disconnected".into()),
                _ if self.polls % 2 == 1 => return Ok(false),
                _ => {}
            }
            let (own, mut peer) = (self.own.lock().unwrap(), self.peer.lock().unwrap());
            for (&(s, n, _), &(d, m, _)) in local.iter().zip(remote) {
                assert_eq!(n, m);
                let (s, d, n) = (s as usize - 1000, d as usize - 5000, n as usize);
                peer[d..d + n].copy_from_slice(&own[s..s + n]);
            }
            Ok(true)
        }
        fn release(&mut self, _: Self::Write) {
            self.released += 1;
        }
        fn notify(&mut self, _: &str, _: &[u8]) -> Result<(), String> {
            unreachable!()
        }
    }

    impl Host for Fake {
        fn metadata(&mut self) -> Result<Vec<u8>, String> {
            Ok(b"peer".to_vec())
        }
        fn drain(&mut self) -> Result<(), String> {
            if self.fault == Some(Fault::Drain) { Err("device lost".into()) } else { Ok(()) }
        }
        fn pause<R: Send>(&mut self, call: impl FnOnce() -> R + Send) -> Result<R, String> {
            Ok(call())
        }
    }

    struct Sampler;

    impl Runner for Sampler {
        fn launch(&mut self, plan: &BatchPlan) -> gllm_engine_core::Result<()> {
            assert_eq!(plan.num_decode, 0);
            Ok(())
        }
        fn collect(&mut self, _: u64) -> gllm_engine_core::Result<Collected> {
            Ok(Collected::tokens(vec![vec![FIRST]]))
        }
        fn speculate(&mut self, _: &[u64], _: &[u32], _: &[usize]) -> gllm_engine_core::Result<bool> {
            unreachable!()
        }
        fn can_chain(&mut self, _: &[u64], _: &[i32]) -> gllm_engine_core::Result<bool> {
            unreachable!()
        }
    }

    fn core(reserved: &[u32]) -> Core {
        Core::new(Config {
            page_size: PAGE, num_pages: PAGES, kv_span: 1, state: None, reserved_pages: reserved.to_vec(),
            prefix_cache: false, maxd: 1, maxp: 64, max_num_batched_tokens: 64, minp: 1, iterp: 1,
            init_new_token_ratio: 0.1, min_new_token_ratio: 0.1, method: ScheduleMethod::ChunkedPrefill,
            pp_size: 1, world_size: 1, spec_k: 0, spec_max_batch: 0, max_len: 0, collect_lag: 0, table_rows: 2,
        })
        .unwrap()
    }

    fn kv(own: &Memory, peer: &Memory, base: u64) -> Kv<Fake> {
        Kv {
            host: Fake { own: own.clone(), peer: peer.clone(), fault: None, connects: 0, polls: 0, released: 0 },
            layout: Layout {
                base, length: STRIDE * PAGES as u64, device: 0, page_stride: STRIDE, num_pages: PAGES as u32,
                banks: BANKS.to_vec(),
            },
            max_len: 64,
            compatibility: "same".into(),
            peer: None,
            unresolved: None,
        }
    }

    /// P's core with an 7-token prompt ready in pages 0 and 2.
    fn prefilled() -> Core {
        let mut p = core(&[1, 3, 4, 5]);
        p.add_pd_prefill(7, (11..18).collect(), vec![2], 3, false).unwrap();
        for _ in 0..3 {
            p.tick(&mut Sampler).unwrap();
        }
        assert_eq!(p.pd_ready(), Some(7));
        p
    }

    struct Pair {
        p: Core,
        d: Core,
        pkv: Kv<Fake>,
        dkv: Kv<Fake>,
        timeout: Duration,
    }

    impl Pair {
        fn new() -> Self {
            let bytes = STRIDE as usize * PAGES;
            let src = Arc::new(Mutex::new((0..bytes).map(|i| i as u8).collect()));
            let dst = Arc::new(Mutex::new(vec![0xAA; bytes]));
            Self {
                p: prefilled(), d: core(&[0, 2, 4]), pkv: kv(&src, &dst, 1000), dkv: kv(&dst, &src, 5000),
                timeout: Duration::from_secs(20),
            }
        }

        fn run(&mut self) -> (Result<Outcome, String>, Result<Outcome, String>) {
            let (a, b) = UnixStream::pair().unwrap();
            let channel = |stream| Channel { stream, timeout: self.timeout };
            let (mut a, mut b) = (channel(a), channel(b));
            let (d, dkv) = (&mut self.d, &mut self.dkv);
            let both = std::thread::scope(|s| {
                let taken = s.spawn(move || {
                    let taken = dkv.receive(d, &mut b);
                    drop(b);
                    taken
                });
                let sent = self.pkv.send(&mut self.p, &mut a);
                drop(a);
                (sent, taken.join().unwrap())
            });
            self.p.check().unwrap();
            self.d.check().unwrap();
            both
        }

        fn untouched(&self) -> bool {
            self.dkv.host.own.lock().unwrap().iter().all(|&b| b == 0xAA)
        }

        /// D gave everything back and P may try again.
        fn assert_retryable(&mut self) {
            assert_eq!(self.p.pd_ready(), Some(7));
            assert!(self.d.idle() && self.d.request(7).is_none() && self.d.take_outputs().is_empty());
            assert_eq!(self.d.kv.num_free(), 3);
            assert!(self.untouched() && self.pkv.unresolved.is_none());
        }

        fn assert_committed(&mut self) {
            let (sent, taken) = self.run();
            assert!(matches!(sent, Ok(Outcome::Committed(_))), "{sent:?}");
            assert_eq!(sent, taken);
            assert!(self.p.idle() && self.p.kv.num_free() == 2 && self.p.take_outputs().is_empty());
        }
    }

    fn refused(outcome: &Result<Outcome, String>, reason: &str) {
        assert!(matches!(outcome, Ok(Outcome::Refused(r)) if r.contains(reason)), "{outcome:?}, not {reason}");
    }

    #[test]
    fn a_commit_moves_the_request_and_only_its_computed_rows() {
        let mut pair = Pair::new();
        pair.assert_committed();
        let req = pair.d.request(7).unwrap();
        let history: Vec<i32> = (11..18).chain([FIRST]).collect();
        assert_eq!((&req.tokens, req.pending, req.computed), (&history, 0, 7));
        // Room for the first sampled token too, in the pages D has.
        assert_eq!(req.page_table, [1, 3]);
        let out = pair.d.take_outputs();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].seq_ids, [7]);
        assert!(out[0].finished.is_empty());
        assert_eq!((pair.pkv.host.released, pair.pkv.host.connects), (1, 1));

        let (src, dst) = (pair.pkv.host.own.lock().unwrap(), pair.dkv.host.own.lock().unwrap());
        let mut expected = vec![0xAA; dst.len()];
        for row in 0..7 {
            let (from, to) = ([0, 2][row / PAGE], [1, 3][row / PAGE]);
            for (offset, bytes) in BANKS {
                let at = |page: usize| page * STRIDE as usize + offset as usize + row % PAGE * bytes as usize;
                expected[at(to)..at(to) + bytes as usize].copy_from_slice(&src[at(from)..at(from) + bytes as usize]);
            }
        }
        assert_eq!(*dst, expected);
    }

    #[test]
    fn a_refusal_leaves_the_request_ready_for_another_attempt() {
        let mut pair = Pair::new();
        type Change<'a> = &'a dyn Fn(&mut Pair);
        let mut attempt = |change: Change<'_>, undo: Change<'_>, reason: &str| {
            change(&mut pair);
            let (sent, taken) = pair.run();
            refused(&sent, reason);
            assert!(matches!(taken, Ok(Outcome::Refused(_))), "{taken:?}");
            undo(&mut pair);
            pair.assert_retryable();
        };
        attempt(&|p| p.dkv.compatibility = "other".into(), &|p| p.dkv.compatibility = "same".into(), "incompatible model");
        attempt(&|p| p.dkv.max_len = 9, &|p| p.dkv.max_len = 10, "context window");
        attempt(&|p| p.d = core(&[0, 1, 2, 3, 4]), &|p| p.d = core(&[0, 2, 4]), "no space");
        attempt(&|p| p.d.register_mm(1, 1, false).unwrap(), &|p| p.d = core(&[0, 2, 4]), "media cache");
        attempt(&|p| p.dkv.host.fault = Some(Fault::Drain), &|p| p.dkv.host.fault = None, "device lost");
        attempt(&|p| p.pkv.host.fault = Some(Fault::Drain), &|p| p.pkv.host.fault = None, "device lost");
        // Nor does a layout that P cannot write to get any bytes.
        attempt(&|p| p.dkv.layout.banks[1].1 = 2, &|p| p.dkv.layout.banks[1].1 = 3, "incompatible KV layout");
        attempt(&|p| p.dkv.layout.length = 60, &|p| p.dkv.layout.length = 168, "outside its arena");
        attempt(&|p| p.dkv.layout.num_pages = 3, &|p| p.dkv.layout.num_pages = 6, "invalid destination pages");
        attempt(
            &|p| (p.pkv.peer, p.pkv.host.fault) = (None, Some(Fault::Connect)),
            &|p| p.pkv.host.fault = None,
            "no route",
        );
        pair.assert_committed();
    }

    #[test]
    fn pages_must_be_distinct_and_cover_the_prompt() {
        let pair = Pair::new();
        let target = |pages: &[u32]| Target { agent: ByteBuf::new(), layout: pair.dkv.layout.clone(), pages: pages.to_vec() };
        let pieces = |pages: &[u32], rows| pair.pkv.pieces(&[0, 2], &target(pages), rows, PAGE);
        assert!(pieces(&[2, 2], 7).is_err());
        assert!(pieces(&[1], 7).is_err());
        assert!(pieces(&[1, 3], 4).is_err());
        for rows in 1..=8usize {
            let (local, remote) = pieces(&[1, 3][..rows.div_ceil(PAGE)], rows).unwrap();
            assert_eq!(local.iter().map(|p| p.1).sum::<u64>(), 5 * rows as u64);
            assert_eq!(remote.iter().map(|p| p.1).sum::<u64>(), 5 * rows as u64);
        }
    }

    #[test]
    fn full_pages_join_banks_only_when_contiguous_on_both_sides() {
        let mut pair = Pair::new();
        let mut target = Target { agent: ByteBuf::new(), layout: pair.dkv.layout.clone(), pages: vec![3, 1] };
        let (local, remote) = pair.pkv.pieces(&[0, 2], &target, 8, PAGE).unwrap();
        assert_eq!(local, [(1000, 20, 0), (1056, 20, 0)]);
        assert_eq!(remote, [(5084, 20, 0), (5028, 20, 0)]);

        // The last page has only three rows in each bank.
        let (local, remote) = pair.pkv.pieces(&[0, 2], &target, 7, PAGE).unwrap();
        assert_eq!(local, [(1000, 20, 0), (1056, 6, 0), (1064, 9, 0)]);
        assert_eq!(remote, [(5084, 20, 0), (5028, 6, 0), (5036, 9, 0)]);

        target.layout.banks[1].0 = 12;
        assert_eq!(pair.pkv.pieces(&[0, 2], &target, 8, PAGE).unwrap().0.len(), 4);
        target.layout.banks[1].0 = 8;
        pair.pkv.layout.banks[1].0 = 12;
        assert_eq!(pair.pkv.pieces(&[0, 2], &target, 8, PAGE).unwrap().0.len(), 4);
    }

    #[test]
    fn contiguous_pages_join_before_a_partial_tail() {
        let mut pair = Pair::new();
        pair.pkv.layout.page_stride = 20;
        let mut target = Target { agent: ByteBuf::new(), layout: pair.dkv.layout.clone(), pages: vec![1, 2] };
        target.layout.page_stride = 20;
        let (local, remote) = pair.pkv.pieces(&[0, 1], &target, 8, PAGE).unwrap();
        assert_eq!(local, [(1000, 40, 0)]);
        assert_eq!(remote, [(5020, 40, 0)]);

        target.pages.push(0);
        let (local, remote) = pair.pkv.pieces(&[0, 1, 3], &target, 9, PAGE).unwrap();
        assert_eq!(local, [(1000, 40, 0), (1060, 2, 0), (1068, 3, 0)]);
        assert_eq!(remote, [(5020, 40, 0), (5000, 2, 0), (5008, 3, 0)]);
    }

    #[test]
    fn a_write_that_may_still_run_pins_both_sides() {
        for fault in [Fault::Launch, Fault::Broken, Fault::Stuck] {
            let mut pair = Pair::new();
            pair.pkv.host.fault = Some(fault);
            if fault == Fault::Stuck {
                pair.timeout = Duration::from_millis(100);
            }
            let (sent, taken) = pair.run();
            assert!(sent.is_err() && taken.is_err(), "{sent:?} {taken:?}");
            assert_eq!(pair.pkv.host.released, 0);
            assert_eq!(pair.pkv.unresolved.is_some(), fault != Fault::Launch);
            for (core, free) in [(&mut pair.p, 0), (&mut pair.d, 1)] {
                core.add_aborts([7]);
                core.tick(&mut Sampler).unwrap();
                core.check().unwrap();
                assert!(!core.idle() && core.pd_ready().is_none() && core.take_outputs().is_empty());
                assert_eq!(core.kv.num_free(), free);
                assert!(core.add_request(8, vec![1], vec![], 1, false, Extras::default()).is_err());
            }
            assert!(pair.p.pd_export().is_err() && pair.p.pd_resolve(true).is_ok());
        }
    }

    /// What `peer` leaves P with; P's core must stay pinned.
    fn p_after(peer: impl FnOnce(&mut Fake, Channel) + Send) -> String {
        let mut pair = Pair::new();
        let (a, b) = UnixStream::pair().unwrap();
        let timeout = Duration::from_millis(200);
        let mut host = kv(&pair.dkv.host.own, &pair.dkv.host.peer, 5000).host;
        let sent = std::thread::scope(|s| {
            s.spawn(move || peer(&mut host, Channel { stream: b, timeout: Duration::from_secs(20) }));
            pair.pkv.send(&mut pair.p, &mut Channel { stream: a, timeout })
        });
        assert!(pair.p.pd_ready().is_none() && !pair.p.idle() && pair.p.kv.num_free() == 0);
        assert!(pair.untouched());
        sent.unwrap_err()
    }

    #[test]
    fn only_a_clear_answer_resolves_the_source() {
        let long = Duration::from_secs(20);
        let offer = move |h: &mut Fake, ch: &mut Channel| {
            assert!(matches!(ch.recv(h, long), Ok(FromPrefill::Offer { .. })));
        };
        assert!(p_after(|_, _| {}).contains("closed"));
        assert!(p_after(|h, mut ch| offer(h, &mut ch)).contains("closed"));
        assert!(p_after(|h, mut ch| { offer(h, &mut ch); std::thread::sleep(Duration::from_millis(400)); }).contains("timed out"));
        assert!(p_after(|h, mut ch| { offer(h, &mut ch); ch.send(h, &FromDecode::Committed).unwrap(); }).contains("unexpected"));
        assert!(p_after(|h, mut ch| { offer(h, &mut ch); ch.send(h, &"nonsense").unwrap(); }).contains("malformed"));
        // A message that stops halfway, and one of an absurd length.
        assert!(p_after(|h, mut ch| {
            offer(h, &mut ch);
            ch.stream.write_all(&[64, 0, 0, 0, 1]).unwrap();
            std::thread::sleep(Duration::from_millis(400));
        }).contains("timed out"));
        assert!(p_after(|h, mut ch| { offer(h, &mut ch); ch.stream.write_all(&[255; 4]).unwrap(); }).contains("bytes"));
    }

    #[test]
    fn a_peer_that_reads_nothing_times_a_large_message_out() {
        let (a, _b) = UnixStream::pair().unwrap();
        let mut host = kv(&Memory::default(), &Memory::default(), 0).host;
        let mut ch = Channel { stream: a, timeout: Duration::from_millis(100) };
        assert!(ch.send(&mut host, &FromDecode::Refused("x".repeat(8 << 20))).unwrap_err().contains("timed out"));
    }

    fn offer(prompt: PdPrompt) -> FromPrefill {
        FromPrefill::Offer { compatibility: "same".into(), prompt }
    }

    fn prompt() -> PdPrompt {
        PdPrompt {
            seq_id: 7, history: (11..18).chain([FIRST]).collect(), finish_tokens: vec![2], output_len: 3,
            ignore_eos: false, page_size: PAGE,
        }
    }

    /// What D does with what `peer` sends.
    fn d_after(core: &mut Core, timeout: u64, peer: impl FnOnce(&mut Fake, Channel) + Send) -> Result<Outcome, String> {
        let (src, dst) = (Memory::default(), Memory::default());
        let (a, b) = UnixStream::pair().unwrap();
        let (mut host, mut dkv) = (kv(&src, &dst, 1000).host, kv(&dst, &src, 5000));
        let taken = std::thread::scope(|s| {
            s.spawn(move || peer(&mut host, Channel { stream: a, timeout: Duration::from_secs(20) }));
            let mut ch = Channel { stream: b, timeout: Duration::from_millis(timeout) };
            let taken = dkv.receive(core, &mut ch);
            drop(ch);
            taken
        });
        core.check().unwrap();
        taken
    }

    #[test]
    fn named_pages_stay_pinned_without_a_clear_answer() {
        let long = Duration::from_secs(20);
        let reserved = move |h: &mut Fake, ch: &mut Channel| {
            ch.send(h, &offer(prompt())).unwrap();
            assert!(matches!(ch.recv(h, long), Ok(FromDecode::Reserved(_))));
        };
        type Peer = Box<dyn FnOnce(&mut Fake, Channel) + Send>;
        let run = |timeout, peer: Peer| {
            let mut d = core(&[0, 2, 4]);
            let why = d_after(&mut d, timeout, peer).unwrap_err();
            assert!(!d.idle() && d.kv.num_free() == 1 && d.take_outputs().is_empty());
            why
        };
        assert!(run(20_000, Box::new(move |h, mut ch| reserved(h, &mut ch))).contains("closed"));
        assert!(run(100, Box::new(move |h, mut ch| {
            reserved(h, &mut ch);
            std::thread::sleep(Duration::from_millis(400));
        })).contains("timed out"));
        assert!(run(20_000, Box::new(move |h, mut ch| {
            reserved(h, &mut ch);
            ch.send(h, &FromPrefill::Finished).unwrap();
        })).contains("unexpected"));
    }

    #[test]
    fn an_offer_that_cannot_be_taken_reserves_nothing() {
        type Change = fn(&mut PdPrompt);
        let change: [(&str, Change); 6] = [
            ("page sizes", |p| p.page_size = 8),
            ("terminal", |p| p.output_len = 1),
            ("terminal", |p| p.finish_tokens = vec![FIRST]),
            ("invalid", |p| p.history.truncate(1)),
            ("invalid", |p| p.history[2] = -1),
            ("invalid", |p| p.history.clear()),
        ];
        for (reason, change) in change {
            let (mut d, mut prompt) = (core(&[0, 2, 4]), prompt());
            change(&mut prompt);
            let taken = d_after(&mut d, 20_000, |h, mut ch| {
                ch.send(h, &offer(prompt)).unwrap();
                let reply = ch.recv(h, Duration::from_secs(20));
                assert!(matches!(&reply, Ok(FromDecode::Refused(r)) if r.contains(reason)), "{reply:?}");
            });
            refused(&taken, reason);
            assert!(d.idle() && d.kv.num_free() == 3);
        }
    }

    #[test]
    fn a_conflict_on_the_decode_side_is_no_refusal() {
        for aborted in [false, true] {
            let mut d = core(&[0, 2, 4]);
            if aborted {
                d.add_aborts([7]);
            } else {
                d.add_request(7, vec![11], vec![], 2, false, Extras::default()).unwrap();
            }
            let taken = d_after(&mut d, 20_000, |h, mut ch| {
                ch.send(h, &offer(prompt())).unwrap();
                assert!(ch.recv::<FromDecode>(h, Duration::from_secs(20)).unwrap_err().contains("closed"));
            });
            assert!(taken.unwrap_err().contains("conflicting"));
        }
    }

    #[test]
    fn nothing_arrives_when_the_first_token_ended_the_request() {
        let mut d = core(&[0, 2, 4]);
        let taken = d_after(&mut d, 20_000, |h, mut ch| ch.send(h, &FromPrefill::Finished).unwrap());
        assert_eq!(taken, Ok(Outcome::Finished));
        assert!(d.idle() && d.take_outputs().is_empty());
    }
}
