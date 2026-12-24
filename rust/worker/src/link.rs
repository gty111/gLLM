//! The workers' sockets: one-way ZMQ links that carry whole messages.
//!
//! A receiver binds and a sender connects, in whichever order the processes
//! come up. One background thread does the I/O, so a send never blocks the
//! worker loop, and a wait releases the GIL.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use bytes::Bytes;
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::mpsc;
use zeromq::{Socket as _, SocketRecv as _, SocketSend as _, ZmqMessage};

/// The parts of one message.
pub type Message = Vec<Bytes>;

/// Between attempts to reach a peer that has not bound its socket yet.
const RETRY: Duration = Duration::from_millis(5);
/// How long a peer may take before the log names it.
const SLOW: Duration = Duration::from_secs(10);

static IO: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("worker-links")
        .enable_all()
        .build()
        .expect("starting the workers' I/O thread")
});

/// Remove the socket file that a process which did not exit cleanly left at
/// an IPC `endpoint` (a worker restarted by a level-2 sleep binds the path
/// its predecessor had). One that something still listens at stays.
fn remove_stale(endpoint: &str) {
    let Some(path) = endpoint.strip_prefix("ipc://") else { return };
    let refused = |e: std::io::Error| e.kind() == std::io::ErrorKind::ConnectionRefused;
    if std::os::unix::net::UnixStream::connect(path).is_err_and(refused) {
        // Should this fail, so does the bind, which says why.
        let _ = std::fs::remove_file(path);
    }
}

/// A bound receiving end.
pub struct Pull {
    rx: std_mpsc::Receiver<Message>,
    /// Received while waiting, not yet taken.
    ready: VecDeque<Message>,
    /// The TCP port it is bound to, if any.
    pub port: Option<u16>,
}

impl Pull {
    /// Bind `endpoint`; TCP port 0 picks a free one.
    pub fn bind(endpoint: &str) -> Result<Self> {
        remove_stale(endpoint);
        let mut sock = zeromq::PullSocket::new();
        let bound = IO.block_on(sock.bind(endpoint)).with_context(|| format!("binding {endpoint}"))?;
        let port = match bound {
            zeromq::Endpoint::Tcp(_, port) => Some(port),
            _ => None,
        };
        let (tx, rx) = std_mpsc::channel();
        let endpoint = endpoint.to_owned();
        IO.spawn(async move {
            loop {
                match sock.recv().await {
                    Ok(msg) => {
                        if tx.send(msg.into_vec()).is_err() {
                            return;
                        }
                    }
                    // The receiver learns of it as a closed link.
                    Err(e) => return tracing::error!("receiving on {endpoint}: {e}"),
                }
            }
        });
        Ok(Self { rx, ready: VecDeque::new(), port })
    }

    /// The next message, if one has arrived.
    pub fn take(&mut self) -> Result<Option<Message>> {
        if let Some(msg) = self.ready.pop_front() {
            return Ok(Some(msg));
        }
        match self.rx.try_recv() {
            Ok(msg) => Ok(Some(msg)),
            Err(std_mpsc::TryRecvError::Empty) => Ok(None),
            Err(std_mpsc::TryRecvError::Disconnected) => bail!("a worker link closed"),
        }
    }

    /// Wait up to `timeout` for a message; whether one is there to take.
    pub fn wait(&mut self, timeout: Duration) -> Result<bool> {
        if self.ready.is_empty() {
            match self.rx.recv_timeout(timeout) {
                Ok(msg) => self.ready.push_back(msg),
                Err(std_mpsc::RecvTimeoutError::Timeout) => return Ok(false),
                Err(std_mpsc::RecvTimeoutError::Disconnected) => bail!("a worker link closed"),
            }
        }
        Ok(true)
    }
}

/// Wait until something listens at `endpoint`. The ZMQ library would wait too,
/// but doubles its pause after every attempt, so a peer that binds late would
/// be found as much later again.
async fn listening(endpoint: &str) {
    let start = Instant::now();
    let mut warned = false;
    loop {
        let reached = match endpoint.split_once("://") {
            Some(("ipc", path)) => UnixStream::connect(path).await.map(drop),
            Some(("tcp", addr)) => TcpStream::connect(addr).await.map(drop),
            _ => return,
        };
        let Err(e) = reached else { return };
        if !warned && start.elapsed() > SLOW {
            tracing::warn!("still waiting for a peer at {endpoint}: {e}");
            warned = true;
        }
        tokio::time::sleep(RETRY).await;
    }
}

/// A connecting sending end. Messages leave in order.
pub struct Push {
    tx: mpsc::UnboundedSender<Message>,
    failed: Arc<AtomicBool>,
}

impl Push {
    pub fn connect(endpoint: &str) -> Self {
        let (tx, mut rx) = mpsc::unbounded_channel::<Message>();
        let failed = Arc::new(AtomicBool::new(false));
        let (endpoint, flag) = (endpoint.to_owned(), failed.clone());
        IO.spawn(async move {
            let mut sock = zeromq::PushSocket::new();
            loop {
                listening(&endpoint).await;
                match sock.connect(&endpoint).await {
                    Ok(()) => break,
                    Err(e) => tracing::warn!("connecting to {endpoint}: {e}"),
                }
                if rx.is_closed() {
                    return;
                }
                tokio::time::sleep(RETRY).await;
            }
            while let Some(parts) = rx.recv().await {
                let sent = match ZmqMessage::try_from(parts) {
                    Ok(msg) => sock.send(msg).await.map_err(|e| e.to_string()),
                    Err(_) => Err("a message without parts".into()),
                };
                if let Err(e) = sent {
                    tracing::error!("sending to {endpoint}: {e}");
                    // The next send reports it.
                    flag.store(true, Ordering::Release);
                    return;
                }
            }
        });
        Self { tx, failed }
    }

    pub fn send(&self, msg: Message) -> Result<()> {
        if self.failed.load(Ordering::Acquire) || self.tx.send(msg).is_err() {
            bail!("a worker link's peer is gone");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG: Duration = Duration::from_secs(10);

    #[test]
    fn a_sender_may_come_first_and_messages_keep_their_parts_and_order() {
        let dir = std::env::temp_dir();
        let endpoint = format!("ipc://{}/gllm-link-test-{}", dir.display(), std::process::id());
        let push = Push::connect(&endpoint);
        push.send(vec![Bytes::from_static(b"a"), Bytes::new(), Bytes::from_static(b"b")]).unwrap();
        push.send(vec![Bytes::new()]).unwrap();
        std::thread::sleep(3 * RETRY);
        let mut pull = Pull::bind(&endpoint).unwrap();
        assert_eq!(pull.port, None);
        assert!(pull.wait(LONG).unwrap());
        assert!(pull.wait(LONG).unwrap(), "a waited-for message stays until taken");
        assert_eq!(pull.take().unwrap().unwrap(), [&b"a"[..], b"", b"b"]);
        assert!(pull.wait(LONG).unwrap());
        assert_eq!(pull.take().unwrap().unwrap(), [&b""[..]]);
        assert!(!pull.wait(Duration::from_millis(1)).unwrap());
        assert_eq!(pull.take().unwrap(), None);
    }

    #[test]
    fn a_peer_that_binds_late_is_found_at_once() {
        let ipc = format!("ipc://{}/gllm-link-late-{}", std::env::temp_dir().display(), std::process::id());
        // A port that was free a moment ago.
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        for endpoint in [ipc, format!("tcp://127.0.0.1:{port}")] {
            let push = Push::connect(&endpoint);
            push.send(vec![Bytes::from_static(b"a")]).unwrap();
            // Doubling pauses from 50 ms would try next at 750 ms.
            std::thread::sleep(Duration::from_millis(400));
            let mut pull = Pull::bind(&endpoint).unwrap();
            assert!(pull.wait(Duration::from_millis(200)).unwrap(), "{endpoint}");
        }
    }

    #[test]
    fn a_dead_processs_socket_is_replaced_but_not_a_live_ones() {
        let path = std::env::temp_dir().join(format!("gllm-link-stale-{}", std::process::id()));
        let endpoint = format!("ipc://{}", path.display());
        // Closing a listener leaves its file, as exiting does.
        drop(std::os::unix::net::UnixListener::bind(&path).unwrap());
        assert!(path.exists());
        let mut pull = Pull::bind(&endpoint).unwrap();
        assert!(Pull::bind(&endpoint).is_err());
        Push::connect(&endpoint).send(vec![Bytes::from_static(b"a")]).unwrap();
        assert!(pull.wait(LONG).unwrap());
    }

    #[test]
    fn a_free_tcp_port_is_reported() {
        let mut pull = Pull::bind("tcp://127.0.0.1:0").unwrap();
        let push = Push::connect(&format!("tcp://127.0.0.1:{}", pull.port.unwrap()));
        let big = Bytes::from(vec![7u8; 1 << 22]);
        push.send(vec![big.clone()]).unwrap();
        assert!(pull.wait(LONG).unwrap());
        assert_eq!(pull.take().unwrap().unwrap(), [big]);
    }
}
