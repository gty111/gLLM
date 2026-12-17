//! The discovery registry the LM and the encoders publish to and watch
//! (`--discovery-endpoint`): an in-memory, lease-based member list served as
//! JSON over a ZMQ ROUTER socket. Every operation (`register`, `renew`,
//! `revoke`, `list`) is idempotent, so a client may resend after a timeout; a
//! member whose lease is not renewed within its `ttl_ms` is reaped. This is
//! the etcd stand-in for single- and cross-node bring-up.

use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use indexmap::IndexMap;
use serde_json::{Value, json};
use tokio::sync::watch;
use tracing::info;
use zeromq::{Socket as _, SocketRecv as _, SocketSend as _};

const DEFAULT_TTL_MS: f64 = 10_000.0;
const REAP_PERIOD: Duration = Duration::from_secs(2);

struct Member {
    role: String,
    payload: Value,
    expire_at: Instant,
}

/// The member list, in registration order.
#[derive(Default)]
pub struct Registry {
    members: IndexMap<String, Member>,
}

fn lease(msg: &Value, now: Instant) -> Instant {
    let ttl = msg["ttl_ms"].as_f64().unwrap_or(DEFAULT_TTL_MS).max(0.0);
    now + Duration::from_secs_f64(ttl / 1000.0)
}

fn field<'a>(msg: &'a Value, key: &str) -> Result<&'a str> {
    msg[key].as_str().ok_or_else(|| anyhow!("missing {key:?}"))
}

impl Registry {
    /// Drop the members whose lease ran out.
    pub fn reap(&mut self, now: Instant) {
        self.members.retain(|identity, m| {
            let live = m.expire_at >= now;
            if !live {
                info!("[discovery-server] lease expired: {}/{identity}", m.role);
            }
            live
        });
    }

    /// Apply one request; the reply to send back.
    pub fn handle(&mut self, msg: &Value, now: Instant) -> Value {
        self.apply(msg, now).unwrap_or_else(|e| json!({"ok": false, "error": e.to_string()}))
    }

    fn apply(&mut self, msg: &Value, now: Instant) -> Result<Value> {
        match msg["op"].as_str() {
            Some("register") => {
                let (identity, role) = (field(msg, "identity")?, field(msg, "role")?);
                let member = Member { role: role.to_owned(), payload: msg["payload"].clone(), expire_at: lease(msg, now) };
                self.members.insert(identity.to_owned(), member);
                info!("[discovery-server] register {role}/{identity}");
                Ok(json!({"ok": true}))
            }
            Some("renew") => Ok(match self.members.get_mut(field(msg, "identity")?) {
                Some(m) => {
                    m.expire_at = lease(msg, now);
                    json!({"ok": true, "known": true})
                }
                None => json!({"ok": true, "known": false}),
            }),
            Some("revoke") => {
                let identity = field(msg, "identity")?;
                if let Some(m) = self.members.shift_remove(identity) {
                    info!("[discovery-server] revoke {}/{identity}", m.role);
                }
                Ok(json!({"ok": true}))
            }
            Some("list") => {
                self.reap(now);
                let role = msg["role"].as_str();
                let members: Vec<Value> = self
                    .members
                    .iter()
                    .filter(|(_, m)| role.is_none_or(|r| r == m.role))
                    .map(|(identity, m)| json!({"identity": identity, "payload": m.payload}))
                    .collect();
                Ok(json!({"ok": true, "members": members}))
            }
            _ => Ok(json!({"ok": false, "error": format!("unknown op {}", msg["op"])})),
        }
    }
}

/// A ROUTER socket bound at `url` (`tcp://host:port`; port 0 picks one).
/// Returns it with the bound `host:port`.
pub async fn bind(url: &str) -> Result<(zeromq::RouterSocket, String)> {
    let mut sock = zeromq::RouterSocket::new();
    let endpoint = match sock.bind(url).await? {
        zeromq::Endpoint::Tcp(host, port) => format!("{host}:{port}"),
        other => other.to_string(),
    };
    Ok((sock, endpoint))
}

/// Serve the registry on `sock` until `stop` turns true (or its sender drops).
pub async fn serve(mut sock: zeromq::RouterSocket, endpoint: &str, mut stop: watch::Receiver<bool>) -> Result<()> {
    info!("[discovery-server] serving at tcp://{endpoint}");
    let mut registry = Registry::default();
    let mut reap = tokio::time::interval(REAP_PERIOD);
    loop {
        tokio::select! {
            msg = sock.recv() => {
                let mut frames = msg?.into_vec();
                let (Some(body), false) = (frames.pop(), frames.is_empty()) else { continue };
                let reply = match serde_json::from_slice::<Value>(&body) {
                    Ok(req) => registry.handle(&req, Instant::now()),
                    Err(e) => json!({"ok": false, "error": e.to_string()}),
                };
                let mut out = zeromq::ZmqMessage::from(frames.swap_remove(0));
                out.push_back(serde_json::to_vec(&reply)?.into());
                sock.send(out).await?;
            }
            _ = reap.tick() => registry.reap(Instant::now()),
            changed = stop.changed() => if changed.is_err() || *stop.borrow() { break },
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(r: &mut Registry, msg: Value, now: Instant) -> Value {
        r.handle(&msg, now)
    }

    #[test]
    fn leases_renew_and_expire() {
        let mut r = Registry::default();
        let t0 = Instant::now();
        let reg = |id: &str, role: &str| json!({"op": "register", "identity": id, "role": role, "payload": {"id": id}, "ttl_ms": 1000});
        assert_eq!(op(&mut r, reg("e1", "encoder"), t0)["ok"], true);
        op(&mut r, reg("lm", "lm"), t0);
        op(&mut r, reg("e2", "encoder"), t0);
        let list = |r: &mut Registry, now| op(r, json!({"op": "list", "role": "encoder"}), now)["members"].clone();
        assert_eq!(list(&mut r, t0), json!([{"identity": "e1", "payload": {"id": "e1"}}, {"identity": "e2", "payload": {"id": "e2"}}]));
        assert_eq!(op(&mut r, json!({"op": "list"}), t0)["members"].as_array().unwrap().len(), 3);
        // e1 renews; e2 does not and is reaped.
        let renewed = op(&mut r, json!({"op": "renew", "identity": "e1", "ttl_ms": 1000}), t0 + Duration::from_millis(800));
        assert_eq!(renewed, json!({"ok": true, "known": true}));
        assert_eq!(list(&mut r, t0 + Duration::from_millis(1500)), json!([{"identity": "e1", "payload": {"id": "e1"}}]));
        // A forgotten member is told so (it registers again).
        assert_eq!(op(&mut r, json!({"op": "renew", "identity": "e2"}), t0)["known"], false);
        // Re-registering replaces the payload in place; revoke is idempotent.
        op(&mut r, json!({"op": "register", "identity": "e1", "role": "encoder", "payload": 7}), t0);
        assert_eq!(list(&mut r, t0)[0]["payload"], 7);
        for _ in 0..2 {
            assert_eq!(op(&mut r, json!({"op": "revoke", "identity": "e1"}), t0), json!({"ok": true}));
        }
        assert_eq!(list(&mut r, t0), json!([]));
    }

    #[test]
    fn bad_requests_get_errors() {
        let mut r = Registry::default();
        let now = Instant::now();
        assert_eq!(op(&mut r, json!({"op": "nope"}), now)["ok"], false);
        assert_eq!(op(&mut r, json!({"op": "register", "role": "lm"}), now)["ok"], false);
        assert_eq!(op(&mut r, json!({"op": "list"}), now)["members"], json!([]));
    }

    #[tokio::test]
    async fn serves_the_discovery_clients() {
        let (sock, endpoint) = bind("tcp://127.0.0.1:0").await.unwrap();
        let (stop_tx, stop) = watch::channel(false);
        let addr = endpoint.clone();
        let server = tokio::spawn(async move { serve(sock, &addr, stop).await });
        crate::encoder::discovery::publish(&endpoint, "encoder", "e1", json!({"x": 1})).await.unwrap();
        let mut changes = crate::encoder::discovery::watch(&endpoint, "encoder");
        let change = tokio::time::timeout(Duration::from_secs(5), changes.recv()).await.unwrap().unwrap();
        assert!(matches!(change, crate::encoder::discovery::Change::Add { ref identity, .. } if identity == "e1"));
        stop_tx.send(true).unwrap();
        server.await.unwrap().unwrap();
    }
}
