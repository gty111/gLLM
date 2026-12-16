//! Client of the discovery registry (`gllm.entrypoints.discovery_server`):
//! JSON requests over a DEALER socket, one reply each. Publishes this
//! encoder under a renewed lease and watches the LM role.

use std::collections::HashMap;
use std::net::UdpSocket;
use std::time::Duration;

use anyhow::{Result, bail};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tracing::{info, warn};
use zeromq::{Socket as _, SocketRecv as _, SocketSend as _};

const RPC_TIMEOUT: Duration = Duration::from_secs(3);
const RPC_RETRIES: usize = 5;
pub const TTL_MS: u64 = 10_000;
const WATCH_PERIOD: Duration = Duration::from_millis(100);

/// `tcp://host:port` for `host:port` or a URL.
pub fn tcp_url(endpoint: &str) -> String {
    if endpoint.contains("://") { endpoint.to_owned() } else { format!("tcp://{endpoint}") }
}

fn endpoint_host(endpoint: &str) -> Option<String> {
    let hostport = tcp_url(endpoint).split_once("://").map(|(_, rest)| rest.to_owned())?;
    let host = hostport.rsplit_once(':').map_or(hostport.as_str(), |(h, _)| h).to_owned();
    (!host.is_empty() && !host.contains('/')).then_some(host)
}

/// The address peers connect back to: `advertise` unless it is `auto`, else
/// the local egress IP toward the registry's host (no packet is sent).
pub fn resolve_advertise_host(advertise: &str, discovery: &str) -> String {
    if !advertise.is_empty() && advertise != "auto" {
        return advertise.to_owned();
    }
    let target = endpoint_host(discovery).unwrap_or_else(|| "8.8.8.8".into());
    let detect = || -> std::io::Result<String> {
        let sock = UdpSocket::bind("0.0.0.0:0")?;
        sock.connect((target.as_str(), 9))?;
        Ok(sock.local_addr()?.ip().to_string())
    };
    detect().unwrap_or_else(|_| "127.0.0.1".into())
}

struct Rpc {
    url: String,
    sock: zeromq::DealerSocket,
}

impl Rpc {
    async fn connect(url: &str) -> Result<Self> {
        let mut sock = zeromq::DealerSocket::new();
        sock.connect(url).await?;
        Ok(Self { url: url.to_owned(), sock })
    }

    /// Send `msg` and await its reply, on a fresh socket after a timeout:
    /// every registry operation is idempotent.
    async fn call(&mut self, msg: &Value) -> Result<Value> {
        let body = serde_json::to_vec(msg)?;
        for _ in 0..RPC_RETRIES {
            self.sock.send(body.clone().into()).await?;
            if let Ok(reply) = tokio::time::timeout(RPC_TIMEOUT, self.sock.recv()).await {
                let reply = reply?;
                let last = reply.into_vec().pop().unwrap_or_default();
                return Ok(serde_json::from_slice(&last)?);
            }
            let mut sock = zeromq::DealerSocket::new();
            sock.connect(&self.url).await?;
            self.sock = sock;
        }
        bail!("discovery RPC {} timed out against {}", msg["op"], self.url)
    }
}

/// A change of a watched role's membership.
#[derive(Debug, Clone)]
pub enum Change {
    Add { identity: String, payload: Value },
    Update { identity: String, payload: Value },
    Remove { identity: String },
}

/// Register `identity` under `role` and keep its lease alive; re-registers
/// when the registry forgot it (restarted).
pub async fn publish(endpoint: &str, role: &str, identity: &str, payload: Value) -> Result<()> {
    let url = tcp_url(endpoint);
    let register = json!({"op": "register", "role": role, "identity": identity, "payload": payload, "ttl_ms": TTL_MS});
    Rpc::connect(&url).await?.call(&register).await?;
    info!("[discovery] published {role}/{identity} -> {url} (ttl={TTL_MS}ms)");
    tokio::spawn(async move {
        let renew = json!({"op": "renew", "identity": register["identity"], "ttl_ms": TTL_MS});
        let mut rpc = None;
        loop {
            tokio::time::sleep(Duration::from_millis(TTL_MS / 3)).await;
            if rpc.is_none() {
                rpc = Rpc::connect(&url).await.ok();
            }
            let Some(r) = rpc.as_mut() else { continue };
            match r.call(&renew).await {
                Ok(reply) if reply["known"] == Value::Bool(false) => {
                    if let Err(e) = r.call(&register).await {
                        warn!("[discovery] re-register failed: {e}");
                    }
                }
                Ok(_) => {}
                Err(e) => warn!("[discovery] heartbeat renew failed: {e}"),
            }
        }
    });
    Ok(())
}

/// Poll `role`'s members and send each change; a failed poll is retried on
/// the next period.
pub fn watch(endpoint: &str, role: &str) -> mpsc::UnboundedReceiver<Change> {
    let (tx, rx) = mpsc::unbounded_channel();
    let url = tcp_url(endpoint);
    let list = json!({"op": "list", "role": role});
    tokio::spawn(async move {
        let mut seen: HashMap<String, Value> = HashMap::new();
        let mut rpc = None;
        loop {
            if rpc.is_none() {
                rpc = Rpc::connect(&url).await.ok();
            }
            if let Some(r) = rpc.as_mut() {
                match r.call(&list).await {
                    Ok(reply) => {
                        let members: HashMap<String, Value> = reply["members"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|m| Some((m["identity"].as_str()?.to_owned(), m["payload"].clone())))
                            .collect();
                        for (identity, payload) in &members {
                            let change = match seen.get(identity) {
                                None => Change::Add { identity: identity.clone(), payload: payload.clone() },
                                Some(old) if old != payload => Change::Update { identity: identity.clone(), payload: payload.clone() },
                                Some(_) => continue,
                            };
                            if tx.send(change).is_err() {
                                return;
                            }
                        }
                        for identity in seen.keys().filter(|i| !members.contains_key(*i)) {
                            if tx.send(Change::Remove { identity: identity.clone() }).is_err() {
                                return;
                            }
                        }
                        seen = members;
                    }
                    Err(e) => {
                        warn!("[discovery] poll failed ({e}); retrying");
                        rpc = None;
                    }
                }
            }
            tokio::time::sleep(WATCH_PERIOD).await;
        }
    });
    rx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advertise_host() {
        assert_eq!(resolve_advertise_host("10.1.2.3", "x:1"), "10.1.2.3");
        assert_eq!(resolve_advertise_host("auto", "127.0.0.1:9500"), "127.0.0.1");
        assert_eq!(endpoint_host("tcp://h:1").as_deref(), Some("h"));
        assert_eq!(endpoint_host("ipc:///tmp/x"), None);
    }
}
