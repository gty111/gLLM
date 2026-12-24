//! The coordinator's sockets.

use std::collections::HashMap;
use std::sync::mpsc as std_mpsc;
use std::time::Duration;

use anyhow::{Context as _, Result, bail};
use base64::Engine as _;
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use tracing::{error, warn};
use zeromq::{Socket as _, SocketRecv as _, SocketSend as _};

use crate::coordinator::{Outbox, Ranks};
use crate::discovery::{self, Change};
use crate::wire::MmItemMeta;

/// How long a job-channel message may wait for its encoder's socket.
const SEND_WAIT: Duration = Duration::from_secs(5);

enum NetCmd {
    Connect { identity: String, addr: String },
    Disconnect { identity: String },
    Send { identity: String, msg: Vec<u8> },
}

enum NetIn {
    Change(Change),
    Meta(Vec<u8>),
}

/// The coordinator's sockets, on a background thread: the meta intake, the
/// discovery lease and watch, and one job channel per encoder.
pub struct Net {
    cmds: mpsc::UnboundedSender<NetCmd>,
    inbox: std_mpsc::Receiver<NetIn>,
    payload: watch::Sender<Value>,
    pub meta_addr: String,
}

/// Received since the last call: encoder changes and metas, in order.
pub struct Inbox {
    pub changes: Vec<Change>,
    pub metas: Vec<MmItemMeta>,
}

impl Net {
    /// Bind the meta intake on `meta_bind`, advertised at `advertise_host`,
    /// publish `payload(meta_addr)` as LM `lm_id`, and watch the encoders.
    pub fn start(
        discovery_endpoint: &str,
        lm_id: &str,
        meta_bind: &str,
        advertise_host: &str,
        payload: impl FnOnce(&str) -> Value,
    ) -> Result<Self> {
        let (cmds, mut cmd_rx) = mpsc::unbounded_channel::<NetCmd>();
        let (in_tx, inbox) = std_mpsc::channel();
        let (bound_tx, bound_rx) = std_mpsc::channel::<Result<u16>>();
        let (lease_tx, lease_rx) = tokio::sync::oneshot::channel::<watch::Receiver<Value>>();
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        let bind = discovery::tcp_url(meta_bind);
        let (url, identity) = (discovery_endpoint.to_owned(), lm_id.to_owned());
        std::thread::Builder::new().name("disagg-net".into()).spawn(move || {
            rt.block_on(async move {
                let mut metas = zeromq::PullSocket::new();
                let port = match metas.bind(&bind).await {
                    Ok(zeromq::Endpoint::Tcp(_, port)) => Ok(port),
                    Ok(other) => Err(anyhow::anyhow!("meta intake bound to {other}")),
                    Err(e) => Err(e.into()),
                };
                let failed = port.is_err();
                let _ = bound_tx.send(port);
                let Ok(payloads) = lease_rx.await else { return };
                if failed {
                    return;
                }
                tokio::spawn(discovery::keep_published(
                    discovery::tcp_url(&url),
                    "lm".into(),
                    identity,
                    payloads,
                    true,
                ));
                let mut changes = discovery::watch(&url, "encoder");
                let mut links: HashMap<String, mpsc::UnboundedSender<Vec<u8>>> = HashMap::new();
                loop {
                    tokio::select! {
                        cmd = cmd_rx.recv() => match cmd {
                            None => break,
                            Some(NetCmd::Connect { identity, addr }) => {
                                let (tx, rx) = mpsc::unbounded_channel();
                                tokio::spawn(job_link(identity.clone(), addr, rx));
                                links.insert(identity, tx);
                            }
                            Some(NetCmd::Disconnect { identity }) => {
                                links.remove(&identity);
                            }
                            Some(NetCmd::Send { identity, msg }) => {
                                if let Some(link) = links.get(&identity) {
                                    let _ = link.send(msg);
                                }
                            }
                        },
                        Some(change) = changes.recv() => {
                            if in_tx.send(NetIn::Change(change)).is_err() {
                                break;
                            }
                        }
                        msg = metas.recv() => match msg {
                            Ok(msg) => {
                                if in_tx.send(NetIn::Meta(msg.into_vec().concat())).is_err() {
                                    break;
                                }
                            }
                            Err(e) => warn!("[lm-disagg] meta intake: {e}"),
                        },
                    }
                }
            });
        })?;
        let port = bound_rx.recv().context("disagg network thread exited")?;
        let (payload, meta_addr) = match port {
            Ok(port) => {
                let meta_addr = format!("tcp://{advertise_host}:{port}");
                let (tx, rx) = watch::channel(payload(&meta_addr));
                let _ = lease_tx.send(rx);
                (tx, meta_addr)
            }
            Err(e) => {
                let _ = lease_tx.send(watch::channel(Value::Null).1);
                return Err(e.context(format!("binding the meta intake on {meta_bind}")));
            }
        };
        Ok(Self { cmds, inbox, payload, meta_addr })
    }

    pub fn republish(&self, payload: Value) {
        let _ = self.payload.send(payload);
    }

    pub fn connect(&self, identity: &str, addr: &str) {
        let _ = self.cmds.send(NetCmd::Connect { identity: identity.to_owned(), addr: addr.to_owned() });
    }

    pub fn disconnect(&self, identity: &str) {
        let _ = self.cmds.send(NetCmd::Disconnect { identity: identity.to_owned() });
    }

    pub fn send(&self, outbox: Outbox) {
        for (identity, msg) in outbox {
            let _ = self.cmds.send(NetCmd::Send { identity, msg });
        }
    }

    /// Everything received since the last call.
    pub fn drain(&self) -> Inbox {
        let mut inbox = Inbox { changes: Vec::new(), metas: Vec::new() };
        while let Ok(msg) = self.inbox.try_recv() {
            match msg {
                NetIn::Change(c) => inbox.changes.push(c),
                NetIn::Meta(raw) => match rmp_serde::from_slice::<MmItemMeta>(&raw) {
                    Ok(m) => inbox.metas.push(m),
                    Err(e) => error!("[lm-disagg] dropping undecodable meta: {e}"),
                },
            }
        }
        inbox
    }
}

/// One encoder's job channel; a message its socket does not take within
/// [`SEND_WAIT`] is dropped (the watchdog dispatches the item again).
async fn job_link(identity: String, addr: String, mut rx: mpsc::UnboundedReceiver<Vec<u8>>) {
    let mut sock = zeromq::PushSocket::new();
    if let Err(e) = sock.connect(&addr).await {
        error!("[lm-disagg] connecting to encoder {identity} jobs at {addr}: {e}");
        return;
    }
    while let Some(msg) = rx.recv().await {
        match tokio::time::timeout(SEND_WAIT, sock.send(msg.into())).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => warn!("[lm-disagg] job send to encoder {identity} failed: {e}"),
            Err(_) => warn!("[lm-disagg] job send to encoder {identity} timed out"),
        }
    }
}

/// The discovery payload of an LM.
pub fn lm_payload(ranks: &Ranks, meta_addr: &str, feat_dim: u64, processor_config_hash: &str) -> Value {
    let b64 = base64::engine::general_purpose::STANDARD;
    let metas: Vec<String> = ranks.metas.iter().map(|m| b64.encode(m)).collect();
    json!({
        "role": "lm",
        "agent_name": ranks.agent_names.first(),
        "nixl_meta_b64": metas.first(),
        "agent_names": ranks.agent_names,
        "nixl_metas_b64": metas,
        "zmq_addr": meta_addr,
        "feat_dim": feat_dim,
        "processor_config_hash": processor_config_hash,
        "extra": {},
    })
}

/// Fails unless `ranks` describes at least one rank consistently.
pub fn check_ranks(ranks: &Ranks) -> Result<()> {
    let n = ranks.agent_names.len();
    if n == 0 || ranks.metas.len() != n || ranks.regions.len() != n {
        bail!(
            "LM ranks: {n} agent names, {} NIXL metas, {} regions",
            ranks.metas.len(),
            ranks.regions.len()
        );
    }
    Ok(())
}
