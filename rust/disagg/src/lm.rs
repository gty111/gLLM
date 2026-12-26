//! The LM's end of encoder disaggregation: the [`Coordinator`], its sockets,
//! and the memory side it needs from the worker ([`Transfer`]).
//!
//! It runs on the driver of the first pipeline stage only. Each iteration
//! [`Lm::poll`] returns the decisions the worker fans out, and every TP rank
//! applies them alike. The encoder writes all ranks and then notifies the
//! driver once, so a notification means that every rank's write landed.

use anyhow::Result;
use indexmap::IndexMap;

use crate::coordinator::{Budget, Coordinator, EncoderChange, Events, Ranks, Settings};
use crate::discovery::Change;
use crate::net::{Net, check_ranks, lm_payload};
use crate::wire::{Key, MmItemMeta};

/// The NIXL agent whose memory the encoders write, and the device's queue.
pub trait Transfer {
    /// A point in the device's queue.
    type Fence;
    type Error;
    /// Add a remote agent; returns its name.
    fn connect(&mut self, nixl_meta: &[u8]) -> Result<String, Self::Error>;
    fn disconnect(&mut self, agent: &str) -> Result<(), Self::Error>;
    /// Notifications since the last call.
    fn notifications(&mut self) -> Result<Vec<Vec<u8>>, Self::Error>;
    /// Mark the work enqueued so far.
    fn fence(&mut self) -> Result<Self::Fence, Self::Error>;
    /// Whether the device has finished the work before `fence`.
    fn passed(&mut self, fence: &Self::Fence) -> Result<bool, Self::Error>;
}

/// A claim whose pages an encoder may not write yet: the step in flight may
/// still read them, or an earlier plan zero them.
struct Gate<F> {
    claim: u64,
    /// The poll it was claimed after.
    poll: u64,
    /// Set by the next poll, behind the step every rank queued after it
    /// applied the claim.
    fence: Option<F>,
}

/// What a claim of media slots came to: `(cached, slots)`, or `None` to try
/// again later.
pub type Claim = Option<(bool, Vec<u64>)>;

pub struct Lm<F> {
    coord: Coordinator,
    net: Net,
    feat_dim: u64,
    processor_config_hash: String,
    gates: IndexMap<Key, Gate<F>>,
    polls: u64,
}

impl<F> Lm<F> {
    /// Publish this LM and watch the encoders in the background: text
    /// requests serve at once, requests with media queue until an encoder
    /// connects.
    pub fn start(
        cfg: Settings,
        ranks: Ranks,
        discovery_endpoint: &str,
        meta_bind: &str,
        advertise_host: &str,
        feat_dim: u64,
    ) -> Result<Self> {
        check_ranks(&ranks)?;
        let processor_config_hash = cfg.processor_config_hash.clone();
        let net = Net::start(discovery_endpoint, &cfg.lm_id, meta_bind, advertise_host, |addr| {
            lm_payload(&ranks, addr, feat_dim, &processor_config_hash)
        })?;
        let coord = Coordinator::new(cfg, ranks, net.meta_addr.clone());
        Ok(Self { coord, net, feat_dim, processor_config_hash, gates: IndexMap::new(), polls: 0 })
    }

    /// The meta intake encoders send to.
    pub fn meta_addr(&self) -> &str {
        &self.net.meta_addr
    }

    pub fn num_encoders(&self) -> usize {
        self.coord.num_encoders()
    }

    /// Advertise new per-rank NIXL metadata (the arena was registered again
    /// on wake); encoders reconnect.
    pub fn republish(&mut self, ranks: Ranks) -> Result<()> {
        check_ranks(&ranks)?;
        self.net.republish(lm_payload(&ranks, &self.net.meta_addr, self.feat_dim, &self.processor_config_hash));
        self.coord.set_ranks(ranks);
        Ok(())
    }

    /// Queue a request, its prompt a skeleton with one placeholder per item
    /// `(modality, reference)`.
    pub fn submit(&mut self, seq_id: u64, token_ids: Vec<i64>, items: Vec<(String, String)>, budget: Budget) {
        self.coord.submit(seq_id, token_ids, items, budget);
    }

    /// One step of the control plane, with `media_slots` in use.
    pub fn poll<T: Transfer<Fence = F>>(&mut self, transfer: &mut T, media_slots: usize) -> Result<Events, T::Error> {
        self.polls += 1;
        let inbox = self.net.drain();
        self.sync_encoders(transfer, inbox.changes)?;
        let opened = self.open_gates(transfer)?;
        let notifications = transfer.notifications()?;
        let metas: Vec<MmItemMeta> = inbox.metas;
        let events = self.coord.poll(metas, &notifications, &opened, media_slots);
        self.flush();
        Ok(events)
    }

    /// Connect the encoders that joined; disconnect those that left.
    fn sync_encoders<T: Transfer<Fence = F>>(&mut self, transfer: &mut T, changes: Vec<Change>) -> Result<(), T::Error> {
        for change in changes.into_iter().filter_map(|c| self.coord.accept(c)).collect::<Vec<_>>() {
            match change {
                EncoderChange::Remove { identity } => self.remove_encoder(transfer, &identity, false)?,
                EncoderChange::Add { identity, nixl_meta, zmq_addr, reconnect } => {
                    if reconnect {
                        self.remove_encoder(transfer, &identity, true)?;
                    }
                    let agent = transfer.connect(&nixl_meta)?;
                    self.net.connect(&identity, &zmq_addr);
                    self.coord.add_encoder(identity, agent);
                }
            }
        }
        Ok(())
    }

    fn remove_encoder<T: Transfer<Fence = F>>(&mut self, transfer: &mut T, identity: &str, quiet: bool) -> Result<(), T::Error> {
        self.net.disconnect(identity);
        match self.coord.remove_encoder(identity, quiet) {
            Some(agent) => transfer.disconnect(&agent),
            None => Ok(()),
        }
    }

    fn open_gates<T: Transfer<Fence = F>>(&mut self, transfer: &mut T) -> Result<Vec<(u64, u32, u64)>, T::Error> {
        let mut opened = Vec::new();
        for (&(seq_id, item), gate) in &mut self.gates {
            if gate.poll + 1 > self.polls {
                continue;
            }
            let fence = match gate.fence.take() {
                Some(fence) => fence,
                None => transfer.fence()?,
            };
            if transfer.passed(&fence)? {
                opened.push((seq_id, item, gate.claim));
            }
            gate.fence = Some(fence);
        }
        for &(seq_id, item, _) in &opened {
            self.gates.shift_remove(&(seq_id, item));
        }
        Ok(opened)
    }

    /// Every rank's core claimed slots for `requests` (an [`Events::allocs`])
    /// with these results.
    pub fn claimed(&mut self, requests: &[(u64, u32, u64, usize)], results: Vec<Claim>) {
        for (seq_id, item, claim) in self.coord.on_pages(requests, results) {
            self.gates.insert((seq_id, item), Gate { claim, poll: self.polls, fence: None });
        }
        self.flush();
    }

    /// Encode items of admitted requests again: a recompute needs them and
    /// the core no longer caches them.
    pub fn refetch(&mut self, wants: &[Key]) {
        self.coord.refetch(wants);
        self.flush();
    }

    /// A request left the engine core.
    pub fn forget(&mut self, seq_id: u64) {
        self.coord.forget(seq_id);
        self.flush();
    }

    /// Clients aborted these; the engine core tears down admitted ones.
    pub fn abort(&mut self, seq_ids: &[u64]) {
        self.coord.abort(seq_ids);
        self.flush();
    }

    fn flush(&mut self) {
        self.net.send(std::mem::take(&mut self.coord.outbox));
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use serde_json::{Value, json};
    use tokio::sync::{mpsc, watch};
    use zeromq::{Socket as _, SocketRecv as _, SocketSend as _};

    use gllm_protocol::media::media_key;

    use super::*;
    use crate::coordinator::Region;
    use crate::{discovery, registry};
    use crate::wire::JobMessage;

    const IMAGE: i64 = 126;
    const LIMIT: Duration = Duration::from_secs(10);

    #[derive(Default)]
    struct Nixl {
        connected: Vec<Vec<u8>>,
        notifications: Vec<Vec<u8>>,
        fences: usize,
        /// The device has finished everything enqueued.
        settled: bool,
    }

    impl Transfer for Nixl {
        type Fence = usize;
        type Error = std::convert::Infallible;
        fn connect(&mut self, nixl_meta: &[u8]) -> Result<String, Self::Error> {
            self.connected.push(nixl_meta.to_vec());
            Ok(format!("agent-{}", self.connected.len()))
        }
        fn disconnect(&mut self, _: &str) -> Result<(), Self::Error> {
            Ok(())
        }
        fn notifications(&mut self) -> Result<Vec<Vec<u8>>, Self::Error> {
            Ok(std::mem::take(&mut self.notifications))
        }
        fn fence(&mut self) -> Result<usize, Self::Error> {
            self.fences += 1;
            Ok(self.fences)
        }
        fn passed(&mut self, _: &usize) -> Result<bool, Self::Error> {
            Ok(self.settled)
        }
    }

    fn ranks(meta: &[u8]) -> Ranks {
        Ranks {
            agent_names: vec!["lm-tp0".into()],
            metas: vec![meta.to_vec()],
            regions: vec![Region { agent_name: "lm-tp0".into(), base_addr: 1 << 40, length: 1 << 20, dev_id: 0 }],
        }
    }

    /// An LM, a registry and an encoder that is its two sockets.
    struct Rig {
        lm: Lm<usize>,
        nixl: Nixl,
        registry: String,
        jobs: mpsc::UnboundedReceiver<Vec<u8>>,
        job_addr: String,
        _stop: watch::Sender<bool>,
    }

    impl Rig {
        async fn new() -> Self {
            let (sock, registry) = registry::bind("tcp://127.0.0.1:0").await.unwrap();
            let (stop_tx, stop) = watch::channel(false);
            let endpoint = registry.clone();
            tokio::spawn(async move { registry::serve(sock, &endpoint, stop).await });
            let mut pull = zeromq::PullSocket::new();
            let job_addr = pull.bind("tcp://127.0.0.1:0").await.unwrap().to_string();
            let (tx, jobs) = mpsc::unbounded_channel();
            tokio::spawn(async move {
                while let Ok(msg) = pull.recv().await {
                    if tx.send(msg.into_vec().concat()).is_err() {
                        return;
                    }
                }
            });
            let cfg = Settings {
                lm_id: "lm0".into(),
                processor_config_hash: "h".into(),
                image_token_id: IMAGE,
                video_token_id: 127,
                max_mm_pages: 16,
                rows_per_page: 4,
                page_stride: 4096,
                overlap: false,
                redispatch_timeout: Duration::from_secs(20),
                max_attempts: 5,
                mrope: None,
            };
            let lm = Lm::start(cfg, ranks(b"lm-meta"), &registry, "tcp://127.0.0.1:0", "127.0.0.1", 8).unwrap();
            Self { lm, nixl: Nixl::default(), registry, jobs, job_addr, _stop: stop_tx }
        }

        async fn publish_encoder(&self, hash: &str) {
            let payload = json!({
                "nixl_meta_b64": STANDARD.encode(b"enc-meta"),
                "zmq_addr": self.job_addr,
                "processor_config_hash": hash,
            });
            discovery::publish(&self.registry, "encoder", "enc0", payload).await.unwrap();
        }

        /// The LM's registry entry, once `cond` holds for it.
        async fn published(&self, cond: impl Fn(&Value) -> bool) -> Value {
            let mut changes = discovery::watch(&self.registry, "lm");
            loop {
                let change = tokio::time::timeout(LIMIT, changes.recv()).await.expect("published").unwrap();
                if let Change::Add { identity, payload } | Change::Update { identity, payload } = change
                    && identity == "lm0"
                    && cond(&payload)
                {
                    return payload;
                }
            }
        }

        async fn poll_until(&mut self, cond: impl Fn(&Events) -> bool) -> Events {
            let end = tokio::time::Instant::now() + LIMIT;
            loop {
                let events = self.lm.poll(&mut self.nixl, 0).unwrap();
                if cond(&events) {
                    return events;
                }
                assert!(tokio::time::Instant::now() < end, "condition not met");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }

        async fn job(&mut self) -> JobMessage {
            let end = tokio::time::Instant::now() + LIMIT;
            loop {
                self.lm.poll(&mut self.nixl, 0).unwrap();
                if let Ok(Some(raw)) = tokio::time::timeout(Duration::from_millis(5), self.jobs.recv()).await {
                    return rmp_serde::from_slice(&raw).unwrap();
                }
                assert!(tokio::time::Instant::now() < end, "no job");
            }
        }
    }

    #[tokio::test]
    async fn an_image_request_from_job_to_admission() {
        let mut rig = Rig::new().await;
        let published = rig.published(|_| true).await;
        assert_eq!(published["zmq_addr"], rig.lm.meta_addr());
        assert_eq!(published["nixl_metas_b64"], json!([STANDARD.encode(b"lm-meta")]));

        rig.lm.submit(5, vec![1, IMAGE, 2], vec![("image".into(), "data:x".into())], Budget { max_len: 64, requested: None });
        rig.publish_encoder("h").await;
        let JobMessage::Job(job) = rig.job().await else { panic!("a job") };
        assert_eq!((job.key(), job.content.as_str()), ((5, 0), "data:x"));
        assert_eq!(rig.nixl.connected, [b"enc-meta"]);

        // Its meta: 6 rows, so 2 pages.
        let digest: Vec<u8> = (1..33).collect();
        let mut meta = zeromq::PushSocket::new();
        meta.connect(rig.lm.meta_addr()).await.unwrap();
        let item = MmItemMeta {
            seq_id: 5,
            item_idx: 0,
            modality: "image".into(),
            num_tokens: 6,
            feat_dim: 8,
            grid_thw: vec![1, 2, 3],
            content_hash: serde_bytes::ByteBuf::from(digest.clone()),
            second_per_grid_ts: None,
            token_ids: vec![IMAGE as u32; 6],
            error: None,
        };
        meta.send(rmp_serde::to_vec(&item).unwrap().into()).await.unwrap();
        let events = rig.poll_until(|e| !e.allocs.is_empty()).await;
        assert_eq!(events.allocs, [(5, 0, media_key(&digest), 2)]);
        rig.lm.claimed(&events.allocs, vec![Some((false, vec![3, 4]))]);

        // The encoder hears of the pages once the device is past the claim,
        // and one fence is enough to tell.
        for _ in 0..3 {
            rig.lm.poll(&mut rig.nixl, 0).unwrap();
        }
        assert_eq!(rig.nixl.fences, 1);
        assert!(rig.jobs.try_recv().is_err());
        rig.nixl.settled = true;
        let JobMessage::Target { key, pages } = rig.job().await else { panic!("a target") };
        assert_eq!((key, pages), ((5, 0), vec![3, 4]));

        rig.nixl.notifications = vec![b"emb:5:0".to_vec()];
        let events = rig.poll_until(|e| !e.admits.is_empty()).await;
        let admit = &events.admits[0];
        assert_eq!(admit.token_ids, [1, 126, 126, 126, 126, 126, 126, 2]);
        assert_eq!((admit.output_len, &admit.spans), (56, &vec![(1, 7)]));
        assert_eq!(events.emb_ready, [(5, 0, 0, 6, true)]);
        assert_eq!(rig.poll_until(|e| !e.unpins.is_empty()).await.unpins, [(5, 0, true)]);
    }

    #[tokio::test]
    async fn an_encoder_with_another_processor_is_not_connected() {
        let mut rig = Rig::new().await;
        rig.publish_encoder("other").await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        rig.lm.poll(&mut rig.nixl, 0).unwrap();
        assert!(rig.nixl.connected.is_empty());
        assert_eq!(rig.lm.num_encoders(), 0);
    }

    #[tokio::test]
    async fn a_republish_reaches_the_registry() {
        let mut rig = Rig::new().await;
        rig.lm.republish(ranks(b"woken")).unwrap();
        let woken = STANDARD.encode(b"woken");
        rig.published(|p| p["nixl_meta_b64"] == woken.as_str()).await;
    }
}
