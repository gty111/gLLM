//! The encoder's control plane: discovery, the LM job channel, image
//! preprocessing, and the item bookkeeping. The GPU worker it drives
//! (`gllm.entrypoints.encoder_worker`) runs the vision tower and writes the
//! embeddings into the LM's pages over NIXL.
//!
//!   LM --job/target/cancel--> here --image(pixels in shm)/plan/target/cancel--> worker
//!   LM <--------MmItemMeta--- here <--planned/consumed/done/failed----------- worker
//!   LM <------------------- NIXL writes + notifications ---------------------- worker

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use base64::Engine as _;
use serde_bytes::ByteBuf;
use serde_json::{Value, json};
use tokio::sync::{Semaphore, mpsc, oneshot};
use tracing::{error, info, warn};
use zeromq::{Socket as _, SocketRecv as _, SocketSend as _};

use super::discovery::{self, Change};
use super::wire::{Command, Event, Job, JobMessage, Key, MmItemMeta};
use crate::arena::{MediaArena, Range};
use crate::image_prep::{ImagePreprocessor, Preprocessed, content_hash, exact_decode};

/// Jobs that arrive before the LM is known wait this long for it.
const LM_WAIT: Duration = Duration::from_secs(5);
/// Longest wait for the LM to take a meta message.
const SEND_WAIT: Duration = Duration::from_secs(5);
/// Finished items remembered to drop duplicate jobs.
const FINISHED_CAP: usize = 4096;

pub struct Config {
    pub model_path: PathBuf,
    pub encoder_id: String,
    pub discovery: String,
    /// `host:port` the job channel binds (port 0: ephemeral).
    pub job_listen: String,
    pub advertise_host: String,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    /// Images preprocessed at once.
    pub prep_threads: usize,
    /// Test only: drop the first N jobs, as an encoder that took them and hung.
    pub fail_first_n: usize,
}

/// The GPU worker's channels.
pub struct Worker {
    pub commands: zeromq::PushSocket,
    pub events: zeromq::PullSocket,
    pub exited: oneshot::Receiver<String>,
}

struct Lm {
    identity: String,
    meta: zeromq::PushSocket,
}

/// The preprocessed image, or `None` to let the worker preprocess it.
type Prepared = Option<(Preprocessed<Vec<u8>>, Vec<u8>)>;

struct PrepDone {
    key: Key,
    generation: u64,
    job: Vec<u8>,
    result: Result<Prepared, String>,
}

struct Service {
    cfg: Config,
    prep: Arc<ImagePreprocessor>,
    merge: i64,
    http: reqwest::Client,
    slots: Arc<Semaphore>,
    arena: Arc<MediaArena>,
    worker: Worker,
    feat_dim: u64,
    staging_rows: u64,
    lm: Option<Lm>,
    /// Items in progress, by the generation of their job.
    active: HashMap<Key, u64>,
    generation: u64,
    finished: HashSet<Key>,
    finished_order: VecDeque<Key>,
    /// Arena ranges the worker still reads, by token.
    ranges: HashMap<u64, Range>,
    token: u64,
    /// Jobs waiting for an LM connection.
    early: Vec<(Instant, Job, Vec<u8>)>,
    /// Preprocessed images waiting for room in the arena, which the worker
    /// frees as it reads pixels.
    parked: VecDeque<PrepDone>,
    jobs_seen: usize,
    prep_tx: mpsc::UnboundedSender<PrepDone>,
}

/// Spatial merge of the vision tower: rows of embedding = grid / merge^2.
fn spatial_merge(model_path: &Path) -> Result<i64> {
    let config: Value = serde_json::from_slice(&std::fs::read(model_path.join("config.json"))?)?;
    Ok(config["vision_config"]["spatial_merge_size"].as_i64().unwrap_or(2))
}

/// The bytes an image reference names, read as the Python loader reads it:
/// an http(s) URL, a file path, or (data-URL wrapped) base64.
async fn reference_bytes(http: &reqwest::Client, reference: &str) -> Result<Vec<u8>> {
    if reference.starts_with("http://") || reference.starts_with("https://") {
        let resp = http.get(reference).send().await?.error_for_status()?;
        return Ok(resp.bytes().await?.to_vec());
    }
    if Path::new(reference).is_file() {
        return Ok(tokio::fs::read(reference).await?);
    }
    let payload = match reference.strip_prefix("data:image/") {
        Some(rest) => rest.split_once(',').map_or("", |(_, b64)| b64),
        None => reference,
    };
    let clean: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(clean)
        .with_context(|| format!("incorrect image source {:?}", &reference[..reference.len().min(64)]))
}

impl Service {
    async fn command(&mut self, cmd: Command) -> Result<()> {
        self.worker.commands.send(cmd.encode().into()).await.context("sending to the encoder worker")
    }

    fn finish(&mut self, key: Key) {
        self.active.remove(&key);
        if self.finished.insert(key) {
            self.finished_order.push_back(key);
        }
        while self.finished_order.len() > FINISHED_CAP {
            if let Some(old) = self.finished_order.pop_front() {
                self.finished.remove(&old);
            }
        }
    }

    async fn on_job_message(&mut self, raw: Vec<u8>) -> Result<()> {
        let msg: JobMessage = match rmp_serde::from_slice(&raw) {
            Ok(msg) => msg,
            Err(e) => {
                warn!("[encoder {}] malformed job-channel message: {e}", self.cfg.encoder_id);
                return Ok(());
            }
        };
        match msg {
            JobMessage::Target { key, pages } => self.command(Command::Target { key, pages }).await,
            JobMessage::Cancel(key) => {
                // A later job for it (the LM encodes it again) is new work.
                self.finished.remove(&key);
                self.active.remove(&key);
                self.command(Command::Cancel(key)).await
            }
            JobMessage::Job(job) => {
                let key = job.key();
                if self.finished.contains(&key)
                    || self.active.contains_key(&key)
                    || self.early.iter().any(|(_, early, _)| early.key() == key)
                {
                    return Ok(()); // duplicate of an item in progress or done
                }
                self.jobs_seen += 1;
                if self.jobs_seen <= self.cfg.fail_first_n {
                    error!(
                        "[encoder {}] FAULT-INJECT drop job seq={} item={} ({}/{})",
                        self.cfg.encoder_id, job.seq_id, job.item_idx, self.jobs_seen, self.cfg.fail_first_n
                    );
                    return Ok(());
                }
                if self.lm.is_none() {
                    self.early.push((Instant::now(), job, raw));
                    return Ok(());
                }
                self.start(job, raw).await
            }
        }
    }

    async fn start(&mut self, job: Job, raw: Vec<u8>) -> Result<()> {
        let key = job.key();
        self.generation += 1;
        self.active.insert(key, self.generation);
        if job.modality != "image" {
            return self.command(Command::Plan { job: ByteBuf::from(raw) }).await;
        }
        let (http, prep, slots, done) = (self.http.clone(), self.prep.clone(), self.slots.clone(), self.prep_tx.clone());
        let generation = self.generation;
        tokio::spawn(async move {
            let result = async {
                let data = reference_bytes(&http, &job.content).await.map_err(|e| format!("{e:#}"))?;
                if !exact_decode(&data) {
                    return Ok(None);
                }
                let _slot = slots.acquire_owned().await.map_err(|e| e.to_string())?;
                tokio::task::spawn_blocking(move || {
                    let out = prep.run(&data)?;
                    let hash = content_hash(&out.0, &out.1, &out.2);
                    Ok(Some((out, hash)))
                })
                .await
                .map_err(|e| e.to_string())?
            }
            .await;
            let _ = done.send(PrepDone { key, generation, job: raw, result });
        });
        Ok(())
    }

    async fn on_prepared(&mut self, done: PrepDone) -> Result<()> {
        let key = done.key;
        if self.active.get(&key) != Some(&done.generation) {
            return Ok(()); // cancelled meanwhile
        }
        let prepared = match &done.result {
            Ok(Some(prepared)) => prepared,
            Ok(None) => return self.command(Command::Plan { job: ByteBuf::from(done.job) }).await,
            Err(e) => {
                error!("[encoder {}] job seq={} item={} preprocess failed: {e}", self.cfg.encoder_id, key.0, key.1);
                return self.fail(key, done.job).await;
            }
        };
        let ((pixels, _, grid), _) = prepared;
        let num_tokens = (grid.iter().product::<i64>() / (self.merge * self.merge)) as u64;
        if num_tokens > self.staging_rows {
            error!(
                "[encoder {}] job seq={} item={} stages {num_tokens} rows at once > staging capacity {}; dropped",
                self.cfg.encoder_id, key.0, key.1, self.staging_rows
            );
            return self.fail(key, done.job).await;
        }
        if pixels.len() > self.arena.size() {
            warn!(
                "[encoder {}] job seq={} item={}: {} pixel bytes exceed the media arena ({} bytes, \
                 --media-arena-gb); preprocessing it in the worker",
                self.cfg.encoder_id, key.0, key.1, pixels.len(), self.arena.size()
            );
            return self.command(Command::Plan { job: ByteBuf::from(done.job) }).await;
        }
        if !self.parked.is_empty() {
            self.parked.push_back(done); // keep arrival order
            return Ok(());
        }
        self.dispatch(done, num_tokens).await
    }

    /// Hand a preprocessed image to the worker, or park it until the arena
    /// has room.
    async fn dispatch(&mut self, done: PrepDone, num_tokens: u64) -> Result<()> {
        let Ok(Some(((pixels, _, _), _))) = &done.result else { unreachable!("dispatch takes a prepared image") };
        let Some(range) = self.arena.write(pixels, Duration::ZERO).await else {
            if self.parked.is_empty() {
                info!("[encoder {}] media arena full; images wait for the worker to read pixels", self.cfg.encoder_id);
            }
            self.parked.push_front(done);
            return Ok(());
        };
        let PrepDone { key, job, result, .. } = done;
        let Ok(Some(((_, shape, grid), hash))) = result else { unreachable!() };
        if !self.send_meta(key, "image", num_tokens, grid.clone(), hash.clone()).await {
            self.arena.release(range);
            return self.fail(key, job).await;
        }
        self.token += 1;
        self.ranges.insert(self.token, range);
        self.command(Command::Image {
            job: ByteBuf::from(job),
            num_tokens,
            grid,
            content_hash: ByteBuf::from(hash),
            offset: range.offset as u64,
            shape: shape.into_iter().map(|d| d as u64).collect(),
            token: self.token,
        })
        .await
    }

    /// Retry parked images in order, after the worker freed arena space.
    async fn unpark(&mut self) -> Result<()> {
        while let Some(done) = self.parked.pop_front() {
            if self.active.get(&done.key) != Some(&done.generation) {
                continue; // cancelled while parked
            }
            let Ok(Some(((_, _, grid), _))) = &done.result else { unreachable!("only prepared images park") };
            let num_tokens = (grid.iter().product::<i64>() / (self.merge * self.merge)) as u64;
            let before = self.parked.len();
            self.dispatch(done, num_tokens).await?;
            if self.parked.len() > before {
                return Ok(()); // still no room
            }
        }
        Ok(())
    }

    async fn fail(&mut self, key: Key, job: Vec<u8>) -> Result<()> {
        self.active.remove(&key);
        self.command(Command::Fail { job: ByteBuf::from(job) }).await
    }

    /// Gate A: the item's token count, grid and hash to the LM.
    async fn send_meta(&mut self, key: Key, modality: &str, num_tokens: u64, grid: Vec<i64>, hash: Vec<u8>) -> bool {
        let Some(lm) = self.lm.as_mut() else {
            error!("[encoder {}] job seq={} item={}: no LM connected", self.cfg.encoder_id, key.0, key.1);
            return false;
        };
        let meta = MmItemMeta {
            seq_id: key.0,
            item_idx: key.1,
            modality: modality.to_owned(),
            num_tokens,
            feat_dim: self.feat_dim,
            grid_thw: grid,
            content_hash: ByteBuf::from(hash),
            second_per_grid_ts: None,
        };
        match tokio::time::timeout(SEND_WAIT, lm.meta.send(meta.encode().into())).await {
            Ok(Ok(())) => true,
            Ok(Err(e)) => {
                error!("[encoder {}] job seq={} item={} meta send failed: {e}", self.cfg.encoder_id, key.0, key.1);
                false
            }
            Err(_) => {
                error!("[encoder {}] job seq={} item={} meta send timed out", self.cfg.encoder_id, key.0, key.1);
                false
            }
        }
    }

    async fn on_event(&mut self, event: Event) -> Result<()> {
        match event {
            Event::Planned { key, modality, num_tokens, grid, content_hash } => {
                if !self.active.contains_key(&key) {
                    return Ok(()); // cancelled meanwhile; the worker drops it
                }
                if !self.send_meta(key, &modality, num_tokens, grid, content_hash.into_vec()).await {
                    self.active.remove(&key);
                    self.command(Command::Cancel(key)).await?;
                }
            }
            Event::Consumed(token) => {
                if let Some(range) = self.ranges.remove(&token) {
                    self.arena.release(range);
                }
                self.unpark().await?;
            }
            Event::Done(key) => self.finish(key),
            Event::Failed(key) => {
                self.active.remove(&key);
            }
            Event::Ready { .. } => warn!("[encoder {}] worker reported ready twice", self.cfg.encoder_id),
        }
        Ok(())
    }

    async fn on_lm(&mut self, change: Change, processor_hash: &str) -> Result<()> {
        match change {
            Change::Add { identity, payload } | Change::Update { identity, payload } => {
                let peer = payload["processor_config_hash"].as_str().unwrap_or("");
                if !processor_hash.is_empty() && !peer.is_empty() && peer != processor_hash {
                    error!(
                        "[encoder {}] REJECT LM {identity}: processor_config_hash mismatch ({} != {})",
                        self.cfg.encoder_id,
                        &peer[..peer.len().min(12)],
                        &processor_hash[..processor_hash.len().min(12)]
                    );
                    return Ok(());
                }
                let metas = lm_metas(&payload)?;
                let zmq_addr = payload["zmq_addr"].as_str().context("LM payload has no zmq_addr")?.to_owned();
                let mut meta = zeromq::PushSocket::new();
                meta.connect(&zmq_addr).await.with_context(|| format!("connecting to LM meta {zmq_addr}"))?;
                if let Some(old) = self.lm.take() {
                    self.command(Command::Disconnect { identity: old.identity }).await?;
                }
                self.command(Command::Connect { identity: identity.clone(), metas }).await?;
                info!("[encoder {}] connected to LM {identity} meta={zmq_addr}", self.cfg.encoder_id);
                self.lm = Some(Lm { identity, meta });
                for (_, job, raw) in std::mem::take(&mut self.early) {
                    self.start(job, raw).await?;
                }
            }
            Change::Remove { identity } => {
                if self.lm.as_ref().is_some_and(|lm| lm.identity == identity) {
                    self.lm = None;
                    self.command(Command::Disconnect { identity: identity.clone() }).await?;
                    info!("[encoder {}] LM {identity} left; idle", self.cfg.encoder_id);
                }
            }
        }
        Ok(())
    }

    fn expire_early(&mut self) {
        let id = &self.cfg.encoder_id;
        self.early.retain(|(since, job, _)| {
            let keep = since.elapsed() < LM_WAIT;
            if !keep {
                error!("[encoder {id}] dropping job seq={} item={}: no LM connected", job.seq_id, job.item_idx);
            }
            keep
        });
    }
}

/// The LM's per-rank NIXL agent metadata, rank order.
fn lm_metas(payload: &Value) -> Result<Vec<ByteBuf>> {
    let b64 = base64::engine::general_purpose::STANDARD;
    let list: Vec<&str> = match payload["nixl_metas_b64"].as_array() {
        Some(list) => list.iter().filter_map(Value::as_str).collect(),
        None => vec![payload["nixl_meta_b64"].as_str().context("LM payload has no NIXL metadata")?],
    };
    list.into_iter().map(|m| Ok(ByteBuf::from(b64.decode(m)?))).collect()
}

/// Run the control plane until the worker exits (an error) or the process
/// is stopped.
pub async fn serve(cfg: Config, mut worker: Worker, arena: Arc<MediaArena>) -> Result<()> {
    let prep = {
        let (path, min, max) = (cfg.model_path.clone(), cfg.min_pixels, cfg.max_pixels);
        tokio::task::spawn_blocking(move || ImagePreprocessor::load(&path, min, max))
            .await?
            .map_err(anyhow::Error::msg)?
    };
    if !llm_multimodal::jpeg_turbo::turbojpeg_available() {
        warn!("libturbojpeg not found: JPEGs are preprocessed by the worker, other images here");
    }
    let merge = spatial_merge(&cfg.model_path)?;

    let ready = tokio::select! {
        msg = worker.events.recv() => rmp_serde::from_slice::<Event>(&msg?.into_vec().concat())?,
        why = &mut worker.exited => bail!("encoder worker exited before it was ready: {}", why.unwrap_or_default()),
    };
    let Event::Ready { agent_name, nixl_meta, feat_dim, processor_config_hash, staging_rows } = ready else {
        bail!("encoder worker sent {ready:?} before ready");
    };

    let mut jobs = zeromq::PullSocket::new();
    let bound = jobs.bind(&discovery::tcp_url(&cfg.job_listen)).await?;
    let port = match &bound {
        zeromq::Endpoint::Tcp(_, port) => *port,
        other => bail!("job channel bound to {other}"),
    };
    let job_addr = format!("tcp://{}:{port}", cfg.advertise_host);
    let meta_b64 = base64::engine::general_purpose::STANDARD.encode(&nixl_meta);
    let payload = json!({
        "role": "encoder",
        "agent_name": agent_name,
        "nixl_meta_b64": meta_b64,
        "agent_names": [agent_name],
        "nixl_metas_b64": [meta_b64],
        "zmq_addr": job_addr,
        "feat_dim": feat_dim,
        "processor_config_hash": processor_config_hash,
        "extra": {},
    });
    discovery::publish(&cfg.discovery, "encoder", &cfg.encoder_id, payload).await?;
    let mut lms = discovery::watch(&cfg.discovery, "lm");
    info!(
        "[encoder {}] job intake at {job_addr}; watching for LM via {}",
        cfg.encoder_id, cfg.discovery
    );

    let (prep_tx, mut prep_rx) = mpsc::unbounded_channel();
    let slots = Arc::new(Semaphore::new(cfg.prep_threads.max(1)));
    let mut svc = Service {
        prep: Arc::new(prep),
        merge,
        http: reqwest::Client::new(),
        slots,
        arena,
        worker,
        feat_dim,
        staging_rows,
        lm: None,
        active: HashMap::new(),
        generation: 0,
        finished: HashSet::new(),
        finished_order: VecDeque::new(),
        ranges: HashMap::new(),
        token: 0,
        early: Vec::new(),
        parked: VecDeque::new(),
        jobs_seen: 0,
        prep_tx,
        cfg,
    };
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    loop {
        tokio::select! {
            msg = jobs.recv() => svc.on_job_message(msg?.into_vec().concat()).await?,
            msg = svc.worker.events.recv() => {
                let event: Event = rmp_serde::from_slice(&msg?.into_vec().concat())?;
                svc.on_event(event).await?;
            }
            Some(done) = prep_rx.recv() => svc.on_prepared(done).await?,
            Some(change) = lms.recv() => svc.on_lm(change, &processor_config_hash).await?,
            why = &mut svc.worker.exited => bail!("encoder worker exited: {}", why.unwrap_or_default()),
            _ = tick.tick() => svc.expire_early(),
        }
    }
}
