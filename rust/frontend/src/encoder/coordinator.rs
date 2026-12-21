//! The LM side of encoder disaggregation: the control plane that runs on TP0
//! of the LM's first pipeline stage, inside the worker process.
//!
//! It owns the encoder discovery and job/meta channels (a background thread,
//! [`Net`]) and every per-item decision: which encoder encodes an item, when
//! its embedding pages are claimed and handed to the encoder, when a request
//! is admitted (its placeholders expanded) and which rows are ready, and the
//! re-dispatch watchdog. The decisions come out of [`Coordinator::poll`] as
//! [`Events`] that the worker fans out to every TP rank, so all of them apply
//! the same decisions in the same iteration.
//!
//! The worker keeps what only Python can do: the NIXL agents (it connects
//! the encoders [`Coordinator::discovery`] reports, and hands their
//! notifications to `poll`), the CUDA events that tell when claimed pages may
//! be written, and building the admitted requests.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc as std_mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use base64::Engine as _;
use indexmap::{IndexMap, IndexSet};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use tracing::{debug, error, info, warn};
use zeromq::{Socket as _, SocketRecv as _, SocketSend as _};

use super::discovery::{self, Change};
use super::wire::{Key, MmItemMeta};
use crate::backend::media_id;
use crate::mrope::{self, Mrope, MropeSpec};

/// Encoder jobs dispatched but not finished (bounds the encoders' queues).
const MAX_INFLIGHT_ITEMS: usize = 32;
/// Metas kept for requests not dispatched (yet): a rare race, or stale.
const MAX_ORPHAN_METAS: usize = 256;
/// How long a job-channel message may wait for its encoder's socket.
const SEND_WAIT: Duration = Duration::from_secs(5);

/// One LM TP rank's registered arena, as an encoder writes into it.
#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    pub agent_name: String,
    pub base_addr: u64,
    pub length: u64,
    pub dev_id: i64,
}

/// Every LM TP rank's NIXL agent and arena (rank order; index 0 is TP0).
#[derive(Debug, Clone, Default)]
pub struct Ranks {
    pub agent_names: Vec<String>,
    pub metas: Vec<Vec<u8>>,
    pub regions: Vec<Region>,
}

#[derive(Debug, Clone)]
pub struct Settings {
    pub lm_id: String,
    pub processor_config_hash: String,
    pub image_token_id: i64,
    pub video_token_id: i64,
    /// Largest number of embedding pages the media slots may hold.
    pub max_mm_pages: usize,
    pub rows_per_page: u64,
    pub page_stride: u64,
    /// Admit a request once its metas are in (prefill then advances item by
    /// item as rows land), instead of once all its rows are in.
    pub overlap: bool,
    pub redispatch_timeout: Duration,
    pub max_attempts: u32,
    /// The model's multimodal rotary positions, when it has them: each
    /// admitted prompt carries its segment table.
    pub mrope: Option<MropeSpec>,
}

/// Pages for `num_tokens` rows.
fn num_pages(num_tokens: u64, rows_per_page: u64) -> usize {
    num_tokens.div_ceil(rows_per_page.max(1)) as usize
}

/// The engine core's key for an item's content digest.
pub fn media_key(digest: &[u8]) -> u64 {
    let mut key = 0u64;
    for b in digest.iter().take(8) {
        key = (key << 8) | u64::from(*b);
    }
    key & ((1 << 63) - 1)
}

#[derive(Debug, Clone)]
struct Meta {
    num_tokens: u64,
    grid: Vec<i64>,
    hash: Vec<u8>,
    /// What the item's placeholder expands to.
    token_ids: Vec<i64>,
}

#[derive(Debug)]
struct Item {
    idx: u32,
    modality: String,
    /// The raw media reference; kept to dispatch the item again.
    content: String,
    meta: Option<Meta>,
    /// Every row landed (the final notification).
    ready: bool,
    /// Rows `[0, ready_rows)` landed (segment-streamed items).
    ready_rows: u64,
    /// Rows already reported in `emb_ready` events.
    emitted_rows: u64,
    emitted_final: bool,
    /// The item's pages once claimed (identical on every rank).
    pages: Option<Vec<u64>>,
    page_requested: bool,
    /// The core keeps the pages for an encoder's write until unpinned.
    pinned: bool,
    /// Numbers the claims: a gate reported for an older one is stale.
    claim: u64,
    /// The claimed pages may be written (the worker's gate passed).
    gate_open: bool,
    /// An encoder may be writing the pages.
    target_sent: bool,
    encoder: Option<String>,
    dispatched_at: Instant,
    attempts: u32,
    gave_up: bool,
    /// The encoder reported giving up on it.
    encoder_failed: bool,
    /// When the item first reached each stage, for the latency breakdown.
    marks: Marks,
}

/// First times an item reached each stage.
#[derive(Debug, Default, Clone, Copy)]
struct Marks {
    dispatched: Option<Instant>,
    meta: Option<Instant>,
    pages: Option<Instant>,
    target: Option<Instant>,
    ready: Option<Instant>,
}

impl Marks {
    fn set(slot: &mut Option<Instant>) {
        slot.get_or_insert_with(Instant::now);
    }
}

impl Item {
    fn new(idx: u32, modality: String, content: String) -> Self {
        Self {
            idx,
            modality,
            content,
            meta: None,
            ready: false,
            ready_rows: 0,
            emitted_rows: 0,
            emitted_final: false,
            pages: None,
            page_requested: false,
            pinned: false,
            claim: 0,
            gate_open: false,
            target_sent: false,
            encoder: None,
            dispatched_at: Instant::now(),
            attempts: 0,
            gave_up: false,
            encoder_failed: false,
            marks: Marks::default(),
        }
    }

    /// Both the meta and every row are in.
    fn done(&self) -> bool {
        self.meta.is_some() && self.ready
    }

    /// Encode the item again, into newly claimed pages.
    fn reset(&mut self) {
        self.ready = false;
        self.ready_rows = 0;
        self.emitted_rows = 0;
        self.emitted_final = false;
        self.pages = None;
        self.page_requested = false;
        self.pinned = false;
        self.claim += 1;
        self.gate_open = false;
        self.target_sent = false;
        self.attempts = 0;
        self.gave_up = false;
        self.encoder_failed = false;
    }
}

#[derive(Debug)]
struct Seq {
    id: u64,
    /// The prompt with one placeholder per item, until admission.
    skeleton: Vec<i64>,
    items: Vec<Item>,
    /// Placeholders in the skeleton; must equal the item count.
    n_sentinels: usize,
    admitted: bool,
    /// Aborted while pages are pinned or being claimed for it.
    aborted: bool,
    budget: Budget,
    submitted_at: Instant,
    admitted_at: Option<Instant>,
}

/// The context window an expanded prompt must leave room in, as the
/// worker's admission checks it: `requested` output tokens, else one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Budget {
    pub max_len: u64,
    pub requested: Option<u64>,
}

impl Budget {
    pub const UNLIMITED: Budget = Budget { max_len: u64::MAX, requested: None };

    /// The output budget of a prompt of `len` tokens that fits: the
    /// requested one, else the rest of the context window.
    fn output_len(&self, len: u64) -> u64 {
        self.requested.unwrap_or(self.max_len.saturating_sub(len))
    }

    /// Why a prompt of `len` tokens does not fit, worded as the worker words it.
    fn overflow(&self, len: u64) -> Option<String> {
        let remaining = self.max_len.saturating_sub(len);
        match self.requested {
            _ if remaining == 0 => Some(format!(
                "Input length ({len}) leaves no output space in the model's context window ({}).",
                self.max_len
            )),
            Some(out) if out > remaining => Some(format!(
                "Requested {len} input + {out} output tokens exceeds the model's context window ({}).",
                self.max_len
            )),
            _ => None,
        }
    }
}

/// Why a request was given up before admission: an error code for its
/// client (`invalid_request` for a request the deployment cannot serve) and
/// a message.
#[derive(Debug, Clone, PartialEq)]
pub struct Refusal {
    pub code: &'static str,
    pub message: String,
}

impl Refusal {
    fn invalid(message: String) -> Self {
        Self { code: "invalid_request", message }
    }

    fn internal(message: String) -> Self {
        Self { code: "internal_error", message }
    }
}

impl Seq {
    fn meta_complete(&self) -> bool {
        self.items.len() == self.n_sentinels && self.items.iter().all(|it| it.meta.is_some())
    }
}

/// A request whose metas are all in, as the engine core takes it: the
/// expanded prompt and its prefix-cache key, the output budget, the media
/// items and where each placeholder reads its row, and the rotary segment
/// table when the model has one.
#[derive(Debug, Clone, PartialEq)]
pub struct Admit {
    pub seq_id: u64,
    pub token_ids: Vec<i64>,
    /// The prompt with each item's placeholders replaced by an id derived
    /// from its content, as the front end keys a prompt it staged.
    pub hash_token_ids: Vec<i64>,
    pub output_len: u64,
    /// Per item (prompt order): `(content key, rows, first placeholder,
    /// last placeholder + 1)`.
    pub items: Vec<(u64, u64, usize, usize)>,
    /// Each placeholder's prompt position, item and row in the item.
    pub placeholders: (Vec<usize>, Vec<u32>, Vec<u64>),
    /// Each item's whole expansion `[start, end)`, timestamps included.
    pub spans: Vec<(usize, usize)>,
    pub mrope: Option<Mrope>,
}

/// One poll's decisions; every TP rank applies them in this order (see the
/// worker), except `dropped`, which only the coordinator's owner reads.
#[derive(Debug, Default, PartialEq)]
pub struct Events {
    /// Admit the expanded requests to the scheduler.
    pub admits: Vec<Admit>,
    /// `(seq_id, item_idx, content key, pages)`: claim media slots, in order;
    /// once one fails the rest fail too. A cached item needs no write.
    pub allocs: Vec<(u64, u32, u64, usize)>,
    /// An admitted request's item is encoded again; its rows land anew.
    pub refetch: Vec<Key>,
    /// `(seq_id, item_idx, row_start, row_end, final)`: rows landed.
    pub emb_ready: Vec<(u64, u32, u64, u64, bool)>,
    /// `(seq_id, item_idx, complete)`: no encoder writes the item's pages
    /// any more; the core caches a complete item for other prompts.
    pub unpins: Vec<(u64, u32, bool)>,
    /// Admitted requests whose encode failed for good.
    pub aborts: Vec<u64>,
    /// Requests given up before admission (never in a scheduler).
    pub dropped: Vec<(u64, Refusal)>,
}

/// An encoder the worker connected (NIXL) at runtime.
#[derive(Debug)]
struct Conn {
    agent_name: String,
}

/// A discovered encoder for the worker to connect, or one that left.
#[derive(Debug, Clone, PartialEq)]
pub enum EncoderChange {
    Add { identity: String, nixl_meta: Vec<u8>, zmq_addr: String, reconnect: bool },
    Remove { identity: String },
}

/// Where the coordinator's job-channel messages go: `(encoder, message)`.
pub type Outbox = Vec<(String, Vec<u8>)>;

type Handle = u64;

pub struct Coordinator {
    cfg: Settings,
    ranks: Ranks,
    meta_addr: String,
    encoders: IndexMap<String, Conn>,
    rr: usize,
    seqs: HashMap<Handle, Seq>,
    next_handle: Handle,
    /// Submitted, waiting for an encoder or for room in the encoders' queues.
    admission: VecDeque<Handle>,
    /// Dispatched, not yet all rows emitted.
    pending: IndexMap<u64, Handle>,
    /// Items with a meta, waiting for pages (FIFO).
    page_q: Vec<(Handle, u32)>,
    /// Claims in flight.
    requested: HashMap<Key, Handle>,
    /// Requests with pinned pages, until no encoder writes them.
    writing: IndexSet<Handle>,
    /// Admitted with every row in, until they leave the core: a recompute
    /// may need an item encoded again.
    done: IndexMap<u64, Handle>,
    refetched: Vec<Key>,
    orphans: VecDeque<MmItemMeta>,
    /// Requests an item's meta rules out (too large, malformed, or failed
    /// for good by its encoder).
    rejected: Vec<(Handle, Refusal)>,
    pub outbox: Outbox,
}

impl Coordinator {
    pub fn new(cfg: Settings, ranks: Ranks, meta_addr: String) -> Self {
        Self {
            cfg,
            ranks,
            meta_addr,
            encoders: IndexMap::new(),
            rr: 0,
            seqs: HashMap::new(),
            next_handle: 0,
            admission: VecDeque::new(),
            pending: IndexMap::new(),
            page_q: Vec::new(),
            requested: HashMap::new(),
            writing: IndexSet::new(),
            done: IndexMap::new(),
            refetched: Vec::new(),
            orphans: VecDeque::new(),
            rejected: Vec::new(),
            outbox: Vec::new(),
        }
    }

    pub fn set_ranks(&mut self, ranks: Ranks) {
        self.ranks = ranks;
    }

    pub fn num_encoders(&self) -> usize {
        self.encoders.len()
    }

    fn lm(&self) -> &str {
        &self.cfg.lm_id
    }

    /// Drop a request nothing refers to any more.
    fn release(&mut self, h: Handle) {
        let Some(s) = self.seqs.get(&h) else { return };
        let live = self.pending.get(&s.id) == Some(&h)
            || self.done.get(&s.id) == Some(&h)
            || self.writing.contains(&h)
            || self.admission.contains(&h)
            || self.requested.values().any(|r| *r == h);
        if !live {
            self.seqs.remove(&h);
        }
    }

    // ---- encoders ---------------------------------------------------------

    /// Whether to connect an encoder that discovery reported, by its payload.
    pub fn accept(&self, change: Change) -> Option<EncoderChange> {
        let (identity, payload, reconnect) = match change {
            Change::Remove { identity } => return Some(EncoderChange::Remove { identity }),
            Change::Add { identity, payload } => (identity, payload, false),
            Change::Update { identity, payload } => (identity, payload, true),
        };
        let peer = payload["processor_config_hash"].as_str().unwrap_or("");
        let own = &self.cfg.processor_config_hash;
        if !own.is_empty() && !peer.is_empty() && peer != own {
            error!(
                "[lm-disagg {}] REJECT encoder {identity}: processor_config_hash mismatch ({} != {})",
                self.lm(),
                &peer[..peer.len().min(12)],
                &own[..own.len().min(12)]
            );
            return None;
        }
        let meta = payload["nixl_meta_b64"].as_str().map(|m| base64::engine::general_purpose::STANDARD.decode(m));
        let (Some(Ok(nixl_meta)), Some(zmq_addr)) = (meta, payload["zmq_addr"].as_str()) else {
            error!("[lm-disagg {}] encoder {identity} published no NIXL metadata or job address", self.lm());
            return None;
        };
        let reconnect = reconnect && self.encoders.contains_key(&identity);
        Some(EncoderChange::Add { identity, nixl_meta, zmq_addr: zmq_addr.to_owned(), reconnect })
    }

    /// The worker NIXL-connected `identity` as `agent_name`.
    pub fn add_encoder(&mut self, identity: String, agent_name: String) {
        info!(
            "[lm-disagg {}] encoder {identity} connected (agent={agent_name}); live encoders={}",
            self.lm(),
            self.encoders.len() + 1
        );
        self.encoders.insert(identity, Conn { agent_name });
    }

    /// Forget `identity`; returns its NIXL agent for the worker to
    /// disconnect. Its unfinished items are dispatched again.
    pub fn remove_encoder(&mut self, identity: &str, quiet: bool) -> Option<String> {
        let conn = self.encoders.shift_remove(identity)?;
        let mut orphaned = 0;
        for h in self.pending.values() {
            for it in &mut self.seqs.get_mut(h).expect("pending request").items {
                if !it.done() && it.encoder.as_deref() == Some(identity) {
                    it.encoder = None;
                    orphaned += 1;
                }
            }
        }
        if !quiet {
            info!(
                "[lm-disagg {}] encoder {identity} left; live encoders={}{}",
                self.lm(),
                self.encoders.len(),
                if orphaned > 0 { format!("; orphaned {orphaned} in-flight item(s)") } else { String::new() }
            );
        }
        Some(conn.agent_name)
    }

    /// Round-robin a live encoder, preferring one other than `avoid`.
    fn pick_encoder(&mut self, avoid: Option<&str>) -> Option<String> {
        if self.encoders.is_empty() {
            return None;
        }
        let mut encs: Vec<&String> = self.encoders.keys().collect();
        if let Some(avoid) = avoid
            && encs.len() > 1
        {
            let preferred: Vec<&String> = encs.iter().copied().filter(|e| *e != avoid).collect();
            if !preferred.is_empty() {
                encs = preferred;
            }
        }
        let pick = encs[self.rr % encs.len()].clone();
        self.rr += 1;
        Some(pick)
    }

    fn send(&mut self, encoder: &str, msg: Vec<u8>) {
        self.outbox.push((encoder.to_owned(), msg));
    }

    fn job_bytes(&self, seq_id: u64, it: &Item) -> Vec<u8> {
        let regions: Vec<(&str, u64, u64, i64)> =
            self.ranks.regions.iter().map(|r| (r.agent_name.as_str(), r.base_addr, r.length, r.dev_id)).collect();
        rmp_serde::to_vec(&(
            "job",
            seq_id,
            it.idx,
            &it.modality,
            &it.content,
            regions,
            self.cfg.page_stride,
            self.cfg.rows_per_page,
            &self.meta_addr,
            &self.ranks.agent_names,
        ))
        .expect("msgpack encoding of plain data")
    }

    fn target_bytes(seq_id: u64, idx: u32, pages: &[u64]) -> Vec<u8> {
        rmp_serde::to_vec(&("target", seq_id, idx, pages)).expect("msgpack encoding of plain data")
    }

    fn cancel_bytes(seq_id: u64, idx: u32) -> Vec<u8> {
        rmp_serde::to_vec(&("cancel", seq_id, idx)).expect("msgpack encoding of plain data")
    }

    /// Send (or re-send) item `idx`'s job to a live encoder; its pages, when
    /// already writable, go right behind it (a new encoder overwrites them).
    /// False when no encoder is live.
    fn send_job(&mut self, h: Handle, idx: usize, avoid: Option<&str>) -> bool {
        let Some(encoder) = self.pick_encoder(avoid) else { return false };
        let s = &self.seqs[&h];
        let it = &s.items[idx];
        let mut msgs = vec![self.job_bytes(s.id, it)];
        if it.gate_open
            && let Some(pages) = &it.pages
        {
            msgs.push(Self::target_bytes(s.id, it.idx, pages));
        }
        let sent_target = msgs.len() > 1;
        for m in msgs {
            self.send(&encoder, m);
        }
        let it = &mut self.seqs.get_mut(&h).expect("request").items[idx];
        it.target_sent |= sent_target;
        it.encoder = Some(encoder);
        it.dispatched_at = Instant::now();
        Marks::set(&mut it.marks.dispatched);
        it.attempts += 1;
        true
    }

    // ---- requests ---------------------------------------------------------

    /// Queue a request whose prompt is `skeleton` (one placeholder per item)
    /// with its media `items` (`(modality, content)`, prompt order).
    pub fn submit(&mut self, seq_id: u64, skeleton: Vec<i64>, items: Vec<(String, String)>, budget: Budget) {
        let n_sentinels =
            skeleton.iter().filter(|t| **t == self.cfg.image_token_id || **t == self.cfg.video_token_id).count();
        let items: Vec<Item> =
            items.into_iter().enumerate().map(|(i, (modality, content))| Item::new(i as u32, modality, content)).collect();
        debug!(
            "[lm-disagg {}] submit seq={seq_id} items={} (live encoders={})",
            self.lm(),
            items.len(),
            self.encoders.len()
        );
        let h = self.next_handle;
        self.next_handle += 1;
        self.seqs.insert(h, Seq { id: seq_id, skeleton, items, n_sentinels, admitted: false, aborted: false, budget, submitted_at: Instant::now(), admitted_at: None });
        self.admission.push_back(h);
    }

    /// Send the jobs of queued requests (FIFO) while an encoder is live and
    /// the encoders' queues have room.
    fn try_dispatch(&mut self) {
        while let Some(&h) = self.admission.front() {
            if self.encoders.is_empty() {
                break;
            }
            let k = self.seqs[&h].items.len();
            let inflight: usize = self.pending.values().map(|p| self.seqs[p].items.len()).sum();
            if inflight > 0 && inflight + k > MAX_INFLIGHT_ITEMS {
                break;
            }
            self.admission.pop_front();
            for idx in 0..k {
                self.send_job(h, idx, None);
            }
            let s = &self.seqs[&h];
            if s.n_sentinels != k {
                // The frontend built both from the same messages; such a
                // request is never admitted.
                error!(
                    "[lm-disagg {}] seq={} sentinel/item skew: skeleton has {} image/video sentinels but {k} mm \
                     items; seq will not be admitted (client retry)",
                    self.lm(),
                    s.id,
                    s.n_sentinels
                );
            }
            debug!(
                "[lm-disagg {}] dispatched seq={} K={k} routing=[{}] across {} encoder(s)",
                self.lm(),
                s.id,
                s.items
                    .iter()
                    .map(|it| format!("item{}->{}", it.idx, it.encoder.as_deref().unwrap_or("-")))
                    .collect::<Vec<_>>()
                    .join(", "),
                self.encoders.len()
            );
            let seq_id = s.id;
            self.pending.insert(seq_id, h);
            let (mine, rest): (Vec<_>, Vec<_>) =
                std::mem::take(&mut self.orphans).into_iter().partition(|m| m.seq_id == seq_id);
            self.orphans = rest.into();
            for m in mine {
                self.apply_meta(m);
            }
        }
    }

    pub fn apply_meta(&mut self, meta: MmItemMeta) {
        let Some(&h) = self.pending.get(&meta.seq_id) else {
            // Before its request was dispatched (rare), or stale.
            self.orphans.push_back(meta);
            if self.orphans.len() > MAX_ORPHAN_METAS {
                let dropped = self.orphans.pop_front().expect("non-empty");
                warn!(
                    "[lm-disagg {}] orphan-meta buffer full ({MAX_ORPHAN_METAS}); dropping oldest (seq={} item={})",
                    self.lm(),
                    dropped.seq_id,
                    dropped.item_idx
                );
            }
            return;
        };
        let lm = self.cfg.lm_id.clone();
        let (rows_per_page, max_pages) = (self.cfg.rows_per_page, self.cfg.max_mm_pages);
        let s = self.seqs.get_mut(&h).expect("pending request");
        let Some(it) = s.items.get_mut(meta.item_idx as usize) else {
            error!(
                "[lm-disagg {lm}] dropping meta with out-of-range item_idx={} for seq={} (have {} items)",
                meta.item_idx,
                meta.seq_id,
                s.items.len()
            );
            return;
        };
        if let Some(why) = meta.error {
            error!("[lm-disagg {lm}] seq={} item={} failed for good at its encoder: {why}", meta.seq_id, meta.item_idx);
            self.rejected.push((h, Refusal::invalid(why)));
            return;
        }
        let sentinel = if it.modality == "video" { self.cfg.video_token_id } else { self.cfg.image_token_id };
        let token_ids: Vec<i64> = meta.token_ids.iter().map(|&t| i64::from(t)).collect();
        if let Some(have) = &it.meta {
            // A re-dispatched (or duplicated) job sends its meta again;
            // replicas with one processor config agree on it.
            if have.hash != meta.content_hash.as_ref() || have.num_tokens != meta.num_tokens || have.token_ids != token_ids {
                error!(
                    "[lm-disagg {lm}] FATAL inconsistent duplicate meta seq={} item={}: hash or num_tokens {} != {} \
                     (processor config mismatch across encoder replicas)",
                    meta.seq_id, meta.item_idx, have.num_tokens, meta.num_tokens
                );
            }
            return;
        }
        let rows = token_ids.iter().filter(|&&t| t == sentinel).count() as u64;
        let malformed = rows != meta.num_tokens;
        it.meta = Some(Meta { num_tokens: meta.num_tokens, grid: meta.grid_thw, hash: meta.content_hash.into_vec(), token_ids });
        Marks::set(&mut it.marks.meta);
        if malformed {
            let why = format!("media item {} expands to {rows} placeholders for {} embedding rows", meta.item_idx, meta.num_tokens);
            error!("[lm-disagg {lm}] seq={} {why}; aborting seq", meta.seq_id);
            self.rejected.push((h, Refusal::internal(why)));
            return;
        }
        let n = num_pages(meta.num_tokens, rows_per_page);
        if n > max_pages {
            let why = format!("media item {} needs {n} embedding pages > limit {max_pages}", meta.item_idx);
            error!("[lm-disagg {lm}] seq={} {why}; aborting seq", meta.seq_id);
            self.rejected.push((h, Refusal::invalid(why)));
            return;
        }
        if s.meta_complete() {
            // Known before any item is encoded: refuse a prompt the context
            // window cannot hold now, not after every embedding arrived.
            let len = s.skeleton.len() - s.n_sentinels
                + s.items.iter().map(|it| it.meta.as_ref().expect("meta complete").token_ids.len()).sum::<usize>();
            if let Some(why) = s.budget.overflow(len as u64) {
                warn!("[lm-disagg {lm}] seq={} refused: {why}", meta.seq_id);
                self.rejected.push((h, Refusal::invalid(why)));
                return;
            }
        }
        self.page_q.push((h, meta.item_idx));
    }

    // ---- pages ------------------------------------------------------------

    /// Claim pages for queued items (FIFO) within the embedding budget.
    fn request_pages(&mut self, media_slots: usize, events: &mut Events) {
        let mut budget = self.cfg.max_mm_pages as i64 - media_slots as i64;
        let mut blocked = false;
        let mut still = Vec::new();
        for (h, idx) in std::mem::take(&mut self.page_q) {
            let Some(s) = self.seqs.get_mut(&h) else { continue };
            if self.pending.get(&s.id) != Some(&h) {
                continue; // aborted
            }
            let seq_id = s.id;
            let it = &mut s.items[idx as usize];
            if it.page_requested || it.pages.is_some() {
                continue;
            }
            let meta = it.meta.as_ref().expect("queued for pages after its meta");
            let n = num_pages(meta.num_tokens, self.cfg.rows_per_page);
            if blocked || n as i64 > budget {
                blocked = true;
                still.push((h, idx));
                continue;
            }
            budget -= n as i64;
            it.page_requested = true;
            events.allocs.push((seq_id, idx, media_key(&meta.hash), n));
            self.requested.insert((seq_id, idx), h);
            still.push((h, idx));
        }
        self.page_q = still;
    }

    /// Every rank's core claimed this poll's `allocs` (`(cached, pages)`, or
    /// `None` for a claim that failed and is retried later). Returns the
    /// claims `(seq_id, item_idx, claim)` whose pages may be written once
    /// the worker's gate behind them passes ([`Self::poll`]'s `opened`).
    pub fn on_pages(
        &mut self,
        requests: &[(u64, u32, u64, usize)],
        results: Vec<Option<(bool, Vec<u64>)>>,
    ) -> Vec<(u64, u32, u64)> {
        let mut gates = Vec::new();
        for (&(seq_id, idx, _, _), got) in requests.iter().zip(results) {
            let Some(h) = self.requested.remove(&(seq_id, idx)) else { continue };
            let live = self.pending.get(&seq_id) == Some(&h);
            let s = self.seqs.get_mut(&h).expect("requested request");
            let it = &mut s.items[idx as usize];
            it.page_requested = false;
            let Some((cached, pages)) = got else {
                if !live && !self.writing.contains(&h) {
                    s.aborted = false;
                    self.release(h);
                }
                continue;
            };
            it.pages = Some(pages);
            Marks::set(&mut it.marks.pages);
            if live {
                self.page_q.retain(|q| *q != (h, idx));
            }
            if cached {
                // Another prompt's encode of the same content: no write.
                it.ready = true;
                Marks::set(&mut it.marks.ready);
                let encoder = it.encoder.clone();
                if !s.admitted {
                    // Held for the request until admitted (or unpinned once
                    // it is aborted).
                    it.pinned = true;
                    self.writing.insert(h);
                }
                if let Some(e) = encoder.filter(|e| self.encoders.contains_key(e)) {
                    self.send(&e, Self::cancel_bytes(seq_id, idx));
                }
                continue;
            }
            it.pinned = true;
            it.claim += 1;
            gates.push((seq_id, idx, it.claim));
            self.writing.insert(h);
        }
        gates
    }

    /// Mark claims whose gate passed and send every writable claim's pages
    /// to its encoder.
    fn send_targets(&mut self, opened: &[(u64, u32, u64)]) {
        for &(seq_id, idx, claim) in opened {
            let Some(h) = self.pending.get(&seq_id) else { continue };
            let Some(it) = self.seqs.get_mut(h).expect("pending request").items.get_mut(idx as usize) else {
                continue;
            };
            if it.claim == claim && it.pages.is_some() {
                it.gate_open = true;
            }
        }
        let now = Instant::now();
        let mut out = Vec::new();
        for h in self.pending.values() {
            let s = self.seqs.get_mut(h).expect("pending request");
            for it in &mut s.items {
                if !it.gate_open || it.target_sent || it.ready {
                    continue;
                }
                let (Some(pages), Some(enc)) = (&it.pages, &it.encoder) else { continue };
                if !self.encoders.contains_key(enc) {
                    continue;
                }
                out.push((enc.clone(), Self::target_bytes(s.id, it.idx, pages)));
                it.target_sent = true;
                Marks::set(&mut it.marks.target);
                // Waiting for pages is not encoder silence.
                it.dispatched_at = now;
            }
        }
        self.outbox.extend(out);
    }

    /// Unpin the items of admitted requests once all their rows landed, and
    /// of aborted ones once no encoder can still be writing them.
    fn unpin_settled(&mut self, events: &mut Events) {
        let now = Instant::now();
        for h in self.writing.clone() {
            let s = self.seqs.get_mut(&h).expect("writing request");
            if !(s.aborted || s.admitted) {
                continue; // pinned until the core admits it
            }
            for it in &mut s.items {
                if !it.pinned {
                    continue;
                }
                let writing = if s.aborted {
                    it.target_sent && !it.ready && now - it.dispatched_at < self.cfg.redispatch_timeout
                } else {
                    !it.ready
                };
                if writing {
                    continue;
                }
                it.pinned = false;
                events.unpins.push((s.id, it.idx, it.ready));
            }
            if !s.items.iter().any(|it| it.pinned || it.page_requested) {
                s.aborted = false;
                self.writing.shift_remove(&h);
                self.release(h);
            }
        }
    }

    /// Encode items again that a recompute needs and the core no longer
    /// caches: `(seq_id, item_idx)` of admitted requests.
    pub fn refetch(&mut self, wants: &[Key]) {
        for &(seq_id, idx) in wants {
            let h = self.done.shift_remove(&seq_id).or_else(|| self.pending.get(&seq_id).copied());
            let Some(h) = h.filter(|h| self.seqs[h].admitted) else {
                error!("[lm-disagg {}] refetch for unknown seq={seq_id}", self.lm());
                continue;
            };
            self.pending.entry(seq_id).or_insert(h);
            let it = &mut self.seqs.get_mut(&h).expect("request").items[idx as usize];
            if !it.ready && (it.pages.is_none() || it.pinned) {
                continue; // already on its way
            }
            it.reset();
            if let Some(old) = it.encoder.clone().filter(|e| self.encoders.contains_key(e)) {
                // Lets that replica take the job again.
                self.send(&old, Self::cancel_bytes(seq_id, idx));
            }
            self.send_job(h, idx as usize, None);
            self.page_q.push((h, idx));
            self.refetched.push((seq_id, idx));
            debug!("[lm-disagg {}] refetch seq={seq_id} item={idx}", self.lm());
        }
    }

    /// A request left the engine core: drop what was kept for it.
    pub fn forget(&mut self, seq_id: u64) {
        if let Some(h) = self.done.shift_remove(&seq_id) {
            self.release(h);
        }
        if let Some(&h) = self.pending.get(&seq_id) {
            self.abort_pending(h, None);
        }
    }

    /// Client aborts: drop requests not admitted yet (the scheduler already
    /// tears down admitted ones).
    pub fn abort(&mut self, seq_ids: &[u64]) {
        for seq_id in seq_ids {
            if let Some(&h) = self.pending.get(seq_id) {
                self.abort_pending(h, None);
            } else if let Some(pos) = self.admission.iter().position(|h| self.seqs[h].id == *seq_id) {
                let h = self.admission.remove(pos).expect("queued");
                self.release(h);
            }
        }
    }

    /// The worker could not build an admitted request (e.g. its output
    /// budget no longer fits): drop it as if never admitted.
    pub fn admit_failed(&mut self, seq_id: u64) {
        let h = match self.done.shift_remove(&seq_id) {
            Some(h) => {
                self.pending.insert(seq_id, h);
                h
            }
            None => match self.pending.get(&seq_id) {
                Some(&h) => h,
                None => return,
            },
        };
        self.seqs.get_mut(&h).expect("request").admitted = false;
        self.abort_pending(h, None);
    }

    /// Drop a dispatched request; its pinned pages are unpinned once no
    /// encoder writes them, and an admitted one is aborted in every
    /// scheduler (with `events`).
    /// `report`: the events to list the request in, and why it was given
    /// up (for one never admitted); `None` when the worker or client asked.
    fn abort_pending(&mut self, h: Handle, report: Option<(&mut Events, Refusal)>) {
        let s = self.seqs.get_mut(&h).expect("request");
        if self.pending.get(&s.id) != Some(&h) {
            return;
        }
        self.pending.shift_remove(&s.id);
        if s.items.iter().any(|it| it.pinned || it.page_requested) {
            s.aborted = true;
        }
        if let Some((events, why)) = report {
            if s.admitted {
                events.aborts.push(s.id);
            } else {
                events.dropped.push((s.id, why));
            }
        }
        // Encoders still working on its items stop.
        let seq_id = s.id;
        let unfinished: Vec<(String, u32)> =
            s.items.iter().filter(|it| !it.ready).filter_map(|it| Some((it.encoder.clone()?, it.idx))).collect();
        for (encoder, idx) in unfinished {
            if self.encoders.contains_key(&encoder) {
                self.send(&encoder, Self::cancel_bytes(seq_id, idx));
            }
        }
        self.release(h);
        self.try_dispatch();
    }

    // ---- notifications ----------------------------------------------------

    /// The single notification TP0 gets once an item's rows landed on every
    /// rank (`emb:`), a prefix of them (`embp:`), or its encoder gave up
    /// (`embf:`).
    fn apply_notif(&mut self, msg: &[u8]) {
        let Ok(text) = std::str::from_utf8(msg) else { return };
        let mut fields = text.split(':');
        let (Some(kind), Some(seq), Some(idx)) = (fields.next(), fields.next(), fields.next()) else { return };
        let (Ok(seq_id), Ok(idx)) = (seq.parse::<u64>(), idx.parse::<usize>()) else { return };
        let rows = fields.next();
        if fields.next().is_some() {
            return;
        }
        // A request aborted mid-write keeps its pages until the writer is
        // done: track its notifications too.
        let h = self.pending.get(&seq_id).copied().or_else(|| {
            self.writing.iter().copied().find(|h| self.seqs[h].id == seq_id)
        });
        match (kind, rows) {
            ("embp", Some(rows)) => {
                let Ok(rows) = rows.parse::<u64>() else { return };
                let Some(it) = h.and_then(|h| self.seqs.get_mut(&h)).and_then(|s| s.items.get_mut(idx)) else {
                    return;
                };
                if it.ready || rows <= it.ready_rows {
                    return;
                }
                it.ready_rows = rows;
                // Progress is liveness: a long video streams for longer than
                // the timeout in total.
                it.dispatched_at = Instant::now();
            }
            ("embf", None) => {
                let Some(&h) = self.pending.get(&seq_id) else { return };
                if let Some(it) = self.seqs.get_mut(&h).and_then(|s| s.items.get_mut(idx)) {
                    it.encoder_failed = true;
                }
            }
            ("emb", None) => {
                if let Some(it) = h.and_then(|h| self.seqs.get_mut(&h)).and_then(|s| s.items.get_mut(idx)) {
                    it.ready = true;
                    Marks::set(&mut it.marks.ready);
                }
            }
            _ => {}
        }
    }

    // ---- watchdog ---------------------------------------------------------

    /// Re-dispatch items whose encoder failed, left, or stalled. A timeout
    /// only moves an item to *another* encoder: with none, the encoder is
    /// merely busy and the timer restarts. An item out of attempts aborts
    /// its request.
    fn check_watchdog(&mut self, events: &mut Events) {
        if self.encoders.is_empty() {
            return; // nowhere to send it; hold until an encoder appears
        }
        let now = Instant::now();
        let mut give_up = Vec::new();
        let mut resend = Vec::new();
        for &h in self.pending.values() {
            let s = self.seqs.get_mut(&h).expect("pending request");
            for (i, it) in s.items.iter_mut().enumerate() {
                if it.done() {
                    continue;
                }
                let orphaned = it.encoder.is_none();
                let waiting_pages = it.meta.is_some() && !it.target_sent;
                let timed_out = !waiting_pages && now - it.dispatched_at > self.cfg.redispatch_timeout;
                if !(orphaned || it.encoder_failed || timed_out) {
                    continue;
                }
                // A slow item with no other encoder to move to keeps waiting.
                let merely_slow = !(orphaned || it.encoder_failed);
                let elsewhere = self.encoders.keys().any(|e| Some(e) != it.encoder.as_ref());
                if merely_slow && !elsewhere {
                    it.dispatched_at = now;
                    continue;
                }
                if it.attempts >= self.cfg.max_attempts {
                    if !it.gave_up {
                        it.gave_up = true;
                        error!(
                            "[lm-disagg {}] seq={} item={} unrecoverable after {} dispatch attempts; aborting seq \
                             (reclaiming pages; request -> client retry)",
                            self.cfg.lm_id, s.id, it.idx, it.attempts
                        );
                        give_up.push(h);
                    }
                    continue;
                }
                let reason = if orphaned {
                    "orphaned"
                } else if it.encoder_failed {
                    "encoder failed"
                } else {
                    "timeout"
                };
                it.encoder_failed = false;
                resend.push((h, i, reason));
            }
        }
        for (h, i, reason) in resend {
            let previous = self.seqs[&h].items[i].encoder.clone();
            if !self.send_job(h, i, previous.as_deref()) {
                continue;
            }
            let s = &self.seqs[&h];
            let it = &s.items[i];
            let (seq_id, idx, attempts, enc) = (s.id, it.idx, it.attempts, it.encoder.clone().unwrap_or_default());
            if let Some(prev) = previous.filter(|p| *p != enc && self.encoders.contains_key(p)) {
                // A slow (not dead) encoder must not keep writing pages the
                // new one now owns.
                self.send(&prev, Self::cancel_bytes(seq_id, idx));
            }
            warn!(
                "[lm-disagg {}] re-dispatched seq={seq_id} item={idx} ({reason}, attempt {attempts}) -> {enc} (pages kept)",
                self.lm()
            );
        }
        let mut seen = Vec::new();
        for h in give_up {
            if !seen.contains(&h) {
                seen.push(h);
                let why = Refusal::internal(format!(
                    "the request's media could not be encoded after {} attempts",
                    self.cfg.max_attempts
                ));
                self.abort_pending(h, Some((&mut *events, why)));
            }
        }
    }

    // ---- poll -------------------------------------------------------------

    /// Drive the control plane one step. `metas` arrived from encoders,
    /// `notifs` are TP0's NIXL notifications, `opened` the claims whose gate
    /// passed, and `media_slots` the slots the core's media items use.
    pub fn poll(
        &mut self,
        metas: Vec<MmItemMeta>,
        notifs: &[Vec<u8>],
        opened: &[(u64, u32, u64)],
        media_slots: usize,
    ) -> Events {
        let mut events = Events::default();
        self.try_dispatch();
        for m in metas {
            self.apply_meta(m);
        }
        for n in notifs {
            self.apply_notif(n);
        }
        self.check_watchdog(&mut events);
        let mut seen = Vec::new();
        for (h, why) in std::mem::take(&mut self.rejected) {
            if !seen.contains(&h) {
                seen.push(h);
                self.abort_pending(h, Some((&mut events, why)));
            }
        }
        self.unpin_settled(&mut events);
        events.refetch = std::mem::take(&mut self.refetched);
        self.request_pages(media_slots, &mut events);
        self.send_targets(opened);

        let mut freed = false;
        let mut refused = Vec::new();
        for (seq_id, h) in self.pending.clone() {
            let s = self.seqs.get_mut(&h).expect("pending request");
            let ready = s.meta_complete()
                && s.items.iter().all(|it| it.pages.is_some())
                && (self.cfg.overlap || s.items.iter().all(|it| it.ready));
            if !s.admitted && ready {
                debug!(
                    "[lm-disagg {}] admit seq={seq_id} (meta complete for {} items; embeddings arrived {}/{} at \
                     admit; overlap={})",
                    self.cfg.lm_id,
                    s.items.len(),
                    s.items.iter().filter(|it| it.ready).count(),
                    s.items.len(),
                    self.cfg.overlap
                );
                match expand(s, &self.cfg) {
                    Ok(admit) => events.admits.push(admit),
                    Err(message) => {
                        refused.push((h, Refusal::internal(format!("multimodal admission failed: {message}"))));
                        continue;
                    }
                }
                s.admitted = true;
                s.admitted_at = Some(Instant::now());
            }
            if s.admitted {
                emit_ready(s, &mut events);
                if s.items.iter().all(|it| it.emitted_final) {
                    debug!("[lm-disagg {}] seq={seq_id} timeline: {}", self.cfg.lm_id, timeline(s));
                    self.pending.shift_remove(&seq_id);
                    self.done.insert(seq_id, h);
                    freed = true;
                }
            }
        }
        for (h, why) in refused {
            self.abort_pending(h, Some((&mut events, why)));
            freed = true;
        }
        if !events.admits.is_empty() || freed {
            // Finished items may make room for queued requests.
            self.try_dispatch();
        }
        events
    }
}

/// Expand each placeholder of the skeleton as its encoder did; an item's
/// span covers its expansion, whose placeholders are its rows in order.
fn expand(s: &Seq, cfg: &Settings) -> Result<Admit, String> {
    let (image, video) = (cfg.image_token_id, cfg.video_token_id);
    let metas: Vec<&Meta> = s.items.iter().map(|it| it.meta.as_ref().expect("meta complete")).collect();
    let mut token_ids = Vec::with_capacity(s.skeleton.len());
    let mut hash_token_ids = Vec::with_capacity(s.skeleton.len());
    let mut items = Vec::with_capacity(metas.len());
    let mut spans = Vec::with_capacity(metas.len());
    let (mut pos, mut item_of, mut row_of) = (Vec::new(), Vec::new(), Vec::new());
    for &t in &s.skeleton {
        if t != image && t != video {
            token_ids.push(t);
            hash_token_ids.push(t);
            continue;
        }
        // The item's expansion; its placeholders are its rows in order
        // (timestamps between a video's frame groups are text).
        let idx = items.len();
        let meta = metas[idx];
        let id = i64::from(media_id(&meta.hash));
        let first = pos.len();
        let start = token_ids.len();
        for &e in &meta.token_ids {
            if e == image || e == video {
                row_of.push((pos.len() - first) as u64);
                pos.push(token_ids.len());
                item_of.push(idx as u32);
                hash_token_ids.push(id);
            } else {
                hash_token_ids.push(e);
            }
            token_ids.push(e);
        }
        let rows = pos.len() - first;
        if rows == 0 {
            return Err(format!("media item {idx} expands to no placeholder"));
        }
        items.push((media_key(&meta.hash), rows as u64, pos[first], pos[pos.len() - 1] + 1));
        spans.push((start, token_ids.len()));
    }
    let grids: Vec<Vec<i64>> = metas.iter().map(|m| m.grid.clone()).collect();
    let modalities: Vec<String> = s.items.iter().map(|it| it.modality.clone()).collect();
    let mrope = match &cfg.mrope {
        None => None,
        Some(spec) => Some(prompt_mrope(&token_ids, &modalities, &grids, spec)?),
    };
    Ok(Admit {
        seq_id: s.id,
        output_len: s.budget.output_len(token_ids.len() as u64),
        token_ids,
        hash_token_ids,
        items,
        placeholders: (pos, item_of, row_of),
        spans,
        mrope,
    })
}

/// The expanded prompt's rotary segment table, from its items' grids.
fn prompt_mrope(tokens: &[i64], modalities: &[String], grids: &[Vec<i64>], spec: &MropeSpec) -> Result<Mrope, String> {
    let tokens: Vec<u32> = tokens.iter().map(|&t| u32::try_from(t).map_err(|_| format!("token id {t} out of range"))).collect::<Result<_, _>>()?;
    let (mut images, mut videos) = (Vec::new(), Vec::new());
    for (modality, grid) in modalities.iter().zip(grids) {
        let thw: [i64; 3] = grid.as_slice().try_into().map_err(|_| format!("{modality} grid {grid:?} is not [t, h, w]"))?;
        if modality == "video" { videos.push(thw) } else { images.push(thw) }
    }
    mrope::segments(&tokens, &images, &videos, spec)
}

/// Milliseconds from the request's submission to each stage of its items,
/// and to its admission: where a disaggregated request waits.
fn timeline(s: &Seq) -> String {
    let ms = |t: Option<Instant>| t.map_or("-".to_owned(), |t| format!("{}", t.duration_since(s.submitted_at).as_millis()));
    let items: Vec<String> = s
        .items
        .iter()
        .map(|it| {
            let m = &it.marks;
            format!(
                "item{} dispatch {} meta {} pages {} target {} ready {}",
                it.idx,
                ms(m.dispatched),
                ms(m.meta),
                ms(m.pages),
                ms(m.target),
                ms(m.ready)
            )
        })
        .collect();
    format!("{}; admit {} ms", items.join("; "), ms(s.admitted_at))
}

/// Report the rows of an admitted request that landed since the last poll.
fn emit_ready(s: &mut Seq, events: &mut Events) {
    for it in &mut s.items {
        if it.emitted_final {
            continue;
        }
        let n = it.meta.as_ref().expect("admitted").num_tokens;
        let upto = if it.ready { n } else { it.ready_rows.min(n) };
        if upto <= it.emitted_rows {
            continue;
        }
        events.emb_ready.push((s.id, it.idx, it.emitted_rows, upto, it.ready));
        it.emitted_rows = upto;
        it.emitted_final = it.ready;
    }
}

// ---- network --------------------------------------------------------------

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

#[cfg(test)]
mod tests {
    use serde_bytes::ByteBuf;

    use super::*;
    use crate::encoder::wire::JobMessage;

    const IMG: i64 = 9;
    /// The cache id of an item whose digest is all ones.
    const PAD: i64 = (1 << 30) | 0x0101_0101;

    fn coord(overlap: bool, timeout: Duration) -> Coordinator {
        let cfg = Settings {
            lm_id: "lm".into(),
            processor_config_hash: "h".into(),
            image_token_id: IMG,
            video_token_id: 10,
            max_mm_pages: 8,
            rows_per_page: 4,
            page_stride: 4096,
            overlap,
            redispatch_timeout: timeout,
            max_attempts: 2,
            mrope: None,
        };
        let ranks = Ranks {
            agent_names: vec!["lm-tp0".into()],
            metas: vec![vec![1]],
            regions: vec![Region { agent_name: "lm-tp0".into(), base_addr: 1 << 40, length: 1 << 20, dev_id: 0 }],
        };
        let mut c = Coordinator::new(cfg, ranks, "tcp://lm:1".into());
        c.add_encoder("enc0".into(), "agent0".into());
        c
    }

    fn meta(seq_id: u64, item_idx: u32, num_tokens: u64) -> MmItemMeta {
        MmItemMeta {
            seq_id,
            item_idx,
            modality: "image".into(),
            num_tokens,
            feat_dim: 8,
            grid_thw: vec![1, 2, 2],
            content_hash: ByteBuf::from(vec![item_idx as u8 + 1; 32]),
            second_per_grid_ts: None,
            token_ids: vec![IMG as u32; num_tokens as usize],
            error: None,
        }
    }

    /// The job-channel messages sent, decoded, per encoder.
    fn sent(c: &mut Coordinator) -> Vec<(String, JobMessage)> {
        std::mem::take(&mut c.outbox)
            .into_iter()
            .map(|(e, m)| (e, rmp_serde::from_slice::<JobMessage>(&m).unwrap()))
            .collect()
    }

    fn poll(c: &mut Coordinator, metas: Vec<MmItemMeta>, notifs: &[&str], opened: &[(u64, u32, u64)]) -> Events {
        let notifs: Vec<Vec<u8>> = notifs.iter().map(|n| n.as_bytes().to_vec()).collect();
        c.poll(metas, &notifs, opened, 0)
    }

    /// Submit seq 1 (`[1, IMG, 2]`, one image) and bring it to a claimed,
    /// gated item; returns the gate.
    fn claimed(c: &mut Coordinator, num_tokens: u64) -> (u64, u32, u64) {
        c.submit(1, vec![1, IMG, 2], vec![("image".into(), "data:x".into())], Budget::UNLIMITED);
        poll(c, vec![], &[], &[]);
        let jobs = sent(c);
        assert!(matches!(&jobs[..], [(e, JobMessage::Job(j))] if e == "enc0" && j.key() == (1, 0) && j.content == "data:x"));
        let ev = poll(c, vec![meta(1, 0, num_tokens)], &[], &[]);
        let n = num_tokens.div_ceil(4) as usize;
        assert_eq!(ev.allocs, vec![(1, 0, media_key(&[1; 32]), n)]);
        let gates = c.on_pages(&ev.allocs, vec![Some((false, (0..n as u64).collect()))]);
        assert_eq!(gates.len(), 1);
        gates[0]
    }

    fn with_mrope(mut c: Coordinator) -> Coordinator {
        c.cfg.mrope = Some(MropeSpec {
            image_token_id: IMG as u32,
            video_token_id: 10,
            spatial_merge_size: 1,
            tokens_per_second: 1.0,
            per_frame_video: false,
        });
        c
    }

    #[test]
    fn admission_carries_the_rotary_table() {
        let mut c = with_mrope(coord(true, Duration::from_secs(20)));
        let gate = claimed(&mut c, 4);
        let ev = poll(&mut c, vec![], &[], &[gate]);
        // `[1, IMG x 4, 2]` with one 2x2 image at token 1: the text after it
        // resumes at position 3, two below its index.
        let want = mrope::segments(&[1, 9, 9, 9, 9, 2], &[[1, 2, 2]], &[], c.cfg.mrope.as_ref().unwrap()).unwrap();
        assert_eq!(want, Mrope { table: vec![1, 1, 2, 2, 0], delta: -2 });
        assert_eq!(ev.admits.len(), 1);
        assert_eq!(ev.admits[0].mrope, Some(want));
    }

    #[test]
    fn a_bad_grid_refuses_the_request() {
        let mut c = with_mrope(coord(true, Duration::from_secs(20)));
        c.submit(1, vec![1, IMG, 2], vec![("image".into(), "data:x".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        sent(&mut c);
        let mut m = meta(1, 0, 4);
        m.grid_thw = vec![2, 2];
        let ev = poll(&mut c, vec![m], &[], &[]);
        let gates = c.on_pages(&ev.allocs, vec![Some((false, vec![0]))]);
        let ev = poll(&mut c, vec![], &[], &gates);
        assert!(ev.admits.is_empty());
        assert!(matches!(&ev.dropped[..], [(1, why)] if why.code == "internal_error" && why.message.contains("not [t, h, w]")));
        assert!(c.pending.is_empty());
    }

    #[test]
    fn item_flows_from_job_to_admission() {
        let mut c = coord(false, Duration::from_secs(20));
        let gate = claimed(&mut c, 6);
        // The pages go to the encoder only once the gate passed.
        poll(&mut c, vec![], &[], &[]);
        assert!(sent(&mut c).is_empty());
        let ev = poll(&mut c, vec![], &[], &[gate]);
        assert!(ev.admits.is_empty());
        assert_eq!(sent(&mut c), vec![("enc0".into(), JobMessage::Target { key: (1, 0), pages: vec![0, 1] })]);
        // Admitted once every row landed (overlap off).
        let ev = poll(&mut c, vec![], &["emb:1:0"], &[]);
        assert_eq!(
            ev.admits,
            vec![Admit {
                seq_id: 1,
                token_ids: vec![1, IMG, IMG, IMG, IMG, IMG, IMG, 2],
                hash_token_ids: vec![1, PAD, PAD, PAD, PAD, PAD, PAD, 2],
                output_len: u64::MAX - 8,
                items: vec![(media_key(&[1; 32]), 6, 1, 7)],
                placeholders: ((1..7).collect(), vec![0; 6], (0..6).collect()),
                spans: vec![(1, 7)],
                mrope: None,
            }]
        );
        assert_eq!(ev.emb_ready, vec![(1, 0, 0, 6, true)]);
        let ev = poll(&mut c, vec![], &[], &[]);
        assert_eq!(ev.unpins, vec![(1, 0, true)]);
        assert!(c.writing.is_empty() && c.pending.is_empty() && c.done.contains_key(&1));
        c.forget(1);
        assert!(c.seqs.is_empty());
    }

    #[test]
    fn partial_rows_stream_after_an_early_admission() {
        let mut c = coord(true, Duration::from_secs(20));
        let gate = claimed(&mut c, 8);
        let ev = poll(&mut c, vec![], &["embp:1:0:3"], &[gate]);
        assert_eq!(ev.admits.len(), 1);
        assert_eq!(ev.emb_ready, vec![(1, 0, 0, 3, false)]);
        assert!(poll(&mut c, vec![], &["embp:1:0:3"], &[]).emb_ready.is_empty());
        let ev = poll(&mut c, vec![], &["emb:1:0"], &[]);
        assert_eq!(ev.emb_ready, vec![(1, 0, 3, 8, true)]);
        assert!(poll(&mut c, vec![], &["emb:1:0", "bogus", "emb:1"], &[]).emb_ready.is_empty());
    }

    #[test]
    fn stale_gate_is_ignored() {
        let mut c = coord(false, Duration::from_secs(20));
        let (seq, idx, claim) = claimed(&mut c, 4);
        poll(&mut c, vec![], &[], &[(seq, idx, claim + 1)]);
        assert!(sent(&mut c).is_empty());
    }

    #[test]
    fn cached_item_needs_no_write() {
        let mut c = coord(false, Duration::from_secs(20));
        c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        sent(&mut c);
        let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
        assert!(c.on_pages(&ev.allocs, vec![Some((true, vec![5]))]).is_empty());
        assert_eq!(sent(&mut c), vec![("enc0".into(), JobMessage::Cancel((1, 0)))]);
        let ev = poll(&mut c, vec![], &[], &[]);
        assert_eq!(ev.admits.len(), 1);
        assert_eq!(ev.emb_ready, vec![(1, 0, 0, 4, true)]);
    }

    #[test]
    fn failed_claim_is_retried() {
        let mut c = coord(false, Duration::from_secs(20));
        c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
        assert!(c.on_pages(&ev.allocs, vec![None]).is_empty());
        assert_eq!(poll(&mut c, vec![], &[], &[]).allocs, ev.allocs);
    }

    #[test]
    fn aborted_request_unpins_once_no_encoder_writes() {
        let mut c = coord(false, Duration::from_millis(50));
        let gate = claimed(&mut c, 4);
        poll(&mut c, vec![], &[], &[gate]);
        c.abort(&[1]);
        // The encoder may still be writing: pinned until it is done...
        assert!(poll(&mut c, vec![], &[], &[]).unpins.is_empty());
        let ev = poll(&mut c, vec![], &["emb:1:0"], &[]);
        assert_eq!(ev.unpins, vec![(1, 0, true)]);
        assert!(ev.admits.is_empty() && c.seqs.is_empty());
        // ...or until it timed out.
        sent(&mut c);
        let gate = claimed(&mut c, 4);
        poll(&mut c, vec![], &[], &[gate]);
        c.abort(&[1]);
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(poll(&mut c, vec![], &[], &[]).unpins, vec![(1, 0, false)]);
        assert!(c.seqs.is_empty());
    }

    #[test]
    fn unadmitted_request_keeps_its_claims() {
        let mut c = coord(false, Duration::from_secs(20));
        c.submit(1, vec![IMG, IMG], vec![("image".into(), "a".into()), ("image".into(), "b".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
        c.on_pages(&ev.allocs, vec![Some((true, vec![3]))]);
        // Item 0 is in, item 1 has no meta: nothing is unpinned.
        assert!(poll(&mut c, vec![], &[], &[]).unpins.is_empty());
    }

    #[test]
    fn refetch_encodes_an_item_again() {
        let mut c = coord(false, Duration::from_secs(20));
        let gate = claimed(&mut c, 4);
        poll(&mut c, vec![], &[], &[gate]);
        poll(&mut c, vec![], &["emb:1:0"], &[]);
        poll(&mut c, vec![], &[], &[]);
        sent(&mut c);
        c.refetch(&[(1, 0)]);
        let msgs = sent(&mut c);
        assert_eq!(msgs[0], ("enc0".into(), JobMessage::Cancel((1, 0))));
        assert!(matches!(&msgs[1], (_, JobMessage::Job(j)) if j.key() == (1, 0)));
        let ev = poll(&mut c, vec![], &[], &[]);
        assert_eq!(ev.refetch, vec![(1, 0)]);
        assert_eq!(ev.allocs.len(), 1);
        let gate = c.on_pages(&ev.allocs, vec![Some((false, vec![7]))])[0];
        poll(&mut c, vec![], &[], &[gate]);
        let ev = poll(&mut c, vec![], &["emb:1:0"], &[]);
        assert!(ev.admits.is_empty());
        assert_eq!(ev.emb_ready, vec![(1, 0, 0, 4, true)]);
        c.refetch(&[(2, 0)]);
    }

    #[test]
    fn watchdog_moves_items_and_gives_up() {
        let mut c = coord(false, Duration::from_secs(20));
        c.add_encoder("enc1".into(), "agent1".into());
        c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        assert_eq!(sent(&mut c)[0].0, "enc0");
        // An encoder that gives up: the item moves to the other one.
        poll(&mut c, vec![], &["embf:1:0"], &[]);
        let msgs = sent(&mut c);
        assert!(matches!(&msgs[0], (e, JobMessage::Job(_)) if e == "enc1"));
        assert_eq!(msgs[1], ("enc0".into(), JobMessage::Cancel((1, 0))));
        // Out of attempts: dropped before admission.
        let ev = poll(&mut c, vec![], &["embf:1:0"], &[]);
        assert_eq!(ev.dropped.iter().map(|(id, why)| (*id, why.code)).collect::<Vec<_>>(), vec![(1, "internal_error")]);
        assert!(c.pending.is_empty() && c.seqs.is_empty());
    }

    #[test]
    fn departed_encoder_orphans_its_items() {
        let mut c = coord(false, Duration::from_secs(20));
        c.add_encoder("enc1".into(), "agent1".into());
        c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        sent(&mut c);
        assert_eq!(c.remove_encoder("enc0", false).as_deref(), Some("agent0"));
        poll(&mut c, vec![], &[], &[]);
        assert!(matches!(&sent(&mut c)[..], [(e, JobMessage::Job(_))] if e == "enc1"));
    }

    #[test]
    fn requests_wait_for_an_encoder_and_queue_room() {
        let mut c = coord(false, Duration::from_secs(20));
        c.remove_encoder("enc0", true);
        c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        assert!(c.outbox.is_empty());
        // Aborted while queued: never dispatched.
        c.abort(&[1]);
        c.add_encoder("enc0".into(), "agent0".into());
        poll(&mut c, vec![], &[], &[]);
        assert!(c.outbox.is_empty() && c.seqs.is_empty());
        let many: Vec<(String, String)> = (0..MAX_INFLIGHT_ITEMS).map(|i| ("image".into(), i.to_string())).collect();
        c.submit(2, vec![IMG; MAX_INFLIGHT_ITEMS], many, Budget::UNLIMITED);
        c.submit(3, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        assert_eq!(sent(&mut c).len(), MAX_INFLIGHT_ITEMS);
        assert_eq!(c.admission.len(), 1);
    }

    #[test]
    fn early_meta_waits_for_its_request() {
        let mut c = coord(false, Duration::from_secs(20));
        c.remove_encoder("enc0", true);
        c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
        c.add_encoder("enc0".into(), "agent0".into());
        assert_eq!(poll(&mut c, vec![], &[], &[]).allocs.len(), 1);
    }

    #[test]
    fn oversized_item_drops_its_request() {
        let mut c = coord(false, Duration::from_secs(20));
        c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        let ev = poll(&mut c, vec![meta(1, 0, 33)], &[], &[]);
        assert_eq!(ev.dropped.iter().map(|(id, why)| (*id, why.code)).collect::<Vec<_>>(), vec![(1, "invalid_request")]);
        assert!(ev.allocs.is_empty() && c.seqs.is_empty());
    }

    #[test]
    fn prompt_over_the_context_window_is_refused_before_encoding() {
        let mut c = coord(false, Duration::from_secs(20));
        let skeleton = vec![1, IMG, IMG, 2];
        let items = vec![("image".into(), "a".into()), ("image".into(), "b".into())];
        // Expanded: 2 text + 4 + 3 rows = 9 tokens; 9 + 2 output > 10.
        c.submit(1, skeleton, items, Budget { max_len: 10, requested: Some(2) });
        poll(&mut c, vec![], &[], &[]);
        sent(&mut c);
        // One meta in: the length is not known yet.
        let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
        assert!(ev.dropped.is_empty() && ev.allocs.len() == 1);
        let ev = poll(&mut c, vec![meta(1, 1, 3)], &[], &[]);
        let [(1, why)] = &ev.dropped[..] else { panic!("refused: {ev:?}") };
        assert_eq!(why.code, "invalid_request");
        assert_eq!(why.message, "Requested 9 input + 2 output tokens exceeds the model's context window (10).");
        // The encoders working on it stop.
        let msgs = sent(&mut c);
        assert!(msgs.contains(&("enc0".into(), JobMessage::Cancel((1, 0)))), "{msgs:?}");
        assert!(msgs.iter().any(|(_, m)| *m == JobMessage::Cancel((1, 1))), "{msgs:?}");
    }

    #[test]
    fn budget_wording_matches_the_worker() {
        let fits = Budget { max_len: 10, requested: None };
        assert_eq!(fits.overflow(9), None);
        assert_eq!(
            fits.overflow(10).as_deref(),
            Some("Input length (10) leaves no output space in the model's context window (10).")
        );
        assert_eq!(Budget { max_len: 10, requested: Some(1) }.overflow(9), None);
        assert_eq!(Budget::UNLIMITED.overflow(1 << 40), None);
    }

    #[test]
    fn item_its_encoder_cannot_take_refuses_the_request() {
        let mut c = coord(false, Duration::from_secs(20));
        c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        let mut m = meta(1, 0, 0);
        m.error = Some("too large".into());
        let ev = poll(&mut c, vec![m], &[], &[]);
        let [(1, why)] = &ev.dropped[..] else { panic!("refused: {ev:?}") };
        assert_eq!((why.code, why.message.as_str()), ("invalid_request", "too large"));
        assert!(c.seqs.is_empty());
    }

    #[test]
    fn video_expands_as_its_encoder_did() {
        // Two temporal groups, each behind a timestamp (7, 8) and inside its
        // own vision start/end (5, 6); the skeleton keeps the outer pair.
        const VID: i64 = 10;
        let mut c = coord(false, Duration::from_secs(20));
        c.submit(1, vec![1, 5, VID, 6, 2], vec![("video".into(), "v".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        sent(&mut c);
        let v = VID as u32;
        let mut m = meta(1, 0, 4);
        m.modality = "video".into();
        m.grid_thw = vec![2, 2, 4];
        m.token_ids = vec![7, 5, v, v, 6, 8, 5, v, v];
        let ev = poll(&mut c, vec![m], &[], &[]);
        assert_eq!(ev.allocs.len(), 1);
        let gate = c.on_pages(&ev.allocs, vec![Some((false, vec![0]))])[0];
        poll(&mut c, vec![], &[], &[gate]);
        let ev = poll(&mut c, vec![], &["emb:1:0"], &[]);
        let [admit] = &ev.admits[..] else { panic!("one admission: {ev:?}") };
        assert_eq!(admit.token_ids, vec![1, 5, 7, 5, VID, VID, 6, 8, 5, VID, VID, 6, 2]);
        assert_eq!(admit.spans, vec![(2, 11)]);
        // Timestamps and markers stay text in the cache key; the frame
        // groups' placeholders are the item's rows in order.
        assert_eq!(admit.hash_token_ids, vec![1, 5, 7, 5, PAD, PAD, 6, 8, 5, PAD, PAD, 6, 2]);
        assert_eq!(admit.placeholders, (vec![4, 5, 9, 10], vec![0; 4], vec![0, 1, 2, 3]));
        assert_eq!(admit.items, vec![(media_key(&[1; 32]), 4, 4, 11)]);
    }

    #[test]
    fn output_budget_is_the_request_or_the_rest_of_the_window() {
        assert_eq!(Budget { max_len: 10, requested: Some(3) }.output_len(6), 3);
        assert_eq!(Budget { max_len: 10, requested: None }.output_len(6), 4);
    }

    #[test]
    fn expansion_must_hold_one_placeholder_per_row() {
        let mut c = coord(false, Duration::from_secs(20));
        c.submit(1, vec![IMG], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        let mut m = meta(1, 0, 4);
        m.token_ids.pop();
        let ev = poll(&mut c, vec![m], &[], &[]);
        assert_eq!(ev.dropped.iter().map(|(id, why)| (*id, why.code)).collect::<Vec<_>>(), vec![(1, "internal_error")]);
        assert!(ev.allocs.is_empty() && c.seqs.is_empty());
    }

    #[test]
    fn skeleton_item_skew_is_never_admitted() {
        let mut c = coord(false, Duration::from_secs(20));
        c.submit(1, vec![1, 2], vec![("image".into(), "a".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
        let gate = c.on_pages(&ev.allocs, vec![Some((false, vec![0]))])[0];
        poll(&mut c, vec![], &["emb:1:0"], &[gate]);
        assert!(poll(&mut c, vec![], &[], &[]).admits.is_empty());
    }

    #[test]
    fn failed_admission_releases_the_request() {
        let mut c = coord(false, Duration::from_secs(20));
        let gate = claimed(&mut c, 4);
        poll(&mut c, vec![], &[], &[gate]);
        assert_eq!(poll(&mut c, vec![], &["emb:1:0"], &[]).admits.len(), 1);
        c.admit_failed(1);
        assert_eq!(poll(&mut c, vec![], &[], &[]).unpins, vec![(1, 0, true)]);
        assert!(c.seqs.is_empty() && c.done.is_empty());
    }

    #[test]
    fn reused_seq_id_does_not_touch_an_aborted_writer() {
        let mut c = coord(false, Duration::from_secs(20));
        let gate = claimed(&mut c, 4);
        poll(&mut c, vec![], &[], &[gate]);
        c.abort(&[1]);
        // The id comes back for a new request while the old write is on.
        c.submit(1, vec![IMG], vec![("image".into(), "b".into())], Budget::UNLIMITED);
        poll(&mut c, vec![], &[], &[]);
        assert_eq!(c.seqs.len(), 2);
        let ev = poll(&mut c, vec![meta(1, 0, 4)], &[], &[]);
        assert_eq!(ev.allocs.len(), 1);
    }

    #[test]
    fn accept_checks_the_processor_config() {
        let c = coord(false, Duration::from_secs(20));
        let payload = |hash: &str| {
            json!({"nixl_meta_b64": "AQI=", "zmq_addr": "tcp://e:1", "processor_config_hash": hash})
        };
        assert_eq!(c.accept(Change::Add { identity: "x".into(), payload: payload("other") }), None);
        assert_eq!(
            c.accept(Change::Update { identity: "enc0".into(), payload: payload("h") }),
            Some(EncoderChange::Add {
                identity: "enc0".into(),
                nixl_meta: vec![1, 2],
                zmq_addr: "tcp://e:1".into(),
                reconnect: true
            })
        );
    }

    #[test]
    fn media_key_matches_python() {
        // int.from_bytes(bytes(range(0x80, 0x8a))[:8], "big") & ((1 << 63) - 1)
        let digest: Vec<u8> = (0x80..0x8a).collect();
        assert_eq!(media_key(&digest), 0x0081_8283_8485_8687);
        assert_eq!(media_key(&[1, 2]), 0x0102);
    }

    #[test]
    fn job_carries_the_layout() {
        let c = coord(false, Duration::from_secs(20));
        let it = Item::new(1, "image".into(), "u".into());
        let raw = c.job_bytes(3, &it);
        type Wire = (String, u64, u32, String, String, Vec<(String, u64, u64, i64)>, u64, u64, String, Vec<String>);
        let job: Wire = rmp_serde::from_slice(&raw).unwrap();
        assert_eq!(
            job,
            (
                "job".into(),
                3,
                1,
                "image".into(),
                "u".into(),
                vec![("lm-tp0".into(), 1 << 40, 1 << 20, 0)],
                4096,
                4,
                "tcp://lm:1".into(),
                vec!["lm-tp0".into()]
            )
        );
    }
}

#[cfg(feature = "python")]
pub mod python {
    //! `DisaggControl`: the coordinator and its sockets, for the worker's
    //! `gllm.disagg.lm_manager.DisaggCoordinator`.

    use std::time::Duration;

    use pyo3::exceptions::PyRuntimeError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    use super::*;

    type RegionTuple = (String, u64, u64, i64);
    /// `(seq_id, token_ids, hash_token_ids, output_len, items,
    /// placeholders, spans, mrope)`; see [`Admit`].
    type AdmitTuple = (
        u64,
        Vec<i64>,
        Vec<i64>,
        u64,
        Vec<(u64, u64, usize, usize)>,
        (Vec<usize>, Vec<u32>, Vec<u64>),
        Vec<(usize, usize)>,
        Option<(Vec<i64>, i64)>,
    );
    type EventTuple = (
        Vec<AdmitTuple>,
        Vec<(u64, u32, u64, usize)>,
        Vec<Key>,
        Vec<(u64, u32, u64, u64, bool)>,
        Vec<(u64, u32, bool)>,
        Vec<u64>,
        Vec<(u64, String, String)>,
    );
    type ChangeTuple = (&'static str, String, Option<Py<PyBytes>>, Option<String>, bool);

    fn ranks(agent_names: Vec<String>, metas: Vec<Vec<u8>>, regions: Vec<RegionTuple>) -> PyResult<Ranks> {
        let ranks = Ranks {
            agent_names,
            metas,
            regions: regions
                .into_iter()
                .map(|(agent_name, base_addr, length, dev_id)| Region { agent_name, base_addr, length, dev_id })
                .collect(),
        };
        check_ranks(&ranks).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(ranks)
    }

    #[pyclass(unsendable)]
    pub struct DisaggControl {
        coord: Coordinator,
        net: Net,
        feat_dim: u64,
        processor_config_hash: String,
        /// Received while draining for the other kind.
        changes: Vec<Change>,
        metas: Vec<MmItemMeta>,
    }

    impl DisaggControl {
        fn drain(&mut self) {
            let inbox = self.net.drain();
            self.changes.extend(inbox.changes);
            self.metas.extend(inbox.metas);
        }

        fn flush(&mut self) {
            self.net.send(std::mem::take(&mut self.coord.outbox));
        }
    }

    #[pymethods]
    impl DisaggControl {
        /// `mrope`: `(spatial_merge_size, tokens_per_second,
        /// per_frame_video)` for a model with multimodal rotary positions;
        /// each admission then carries the prompt's segment table and offset.
        #[new]
        #[pyo3(signature = (
            *, lm_id, discovery_endpoint, advertise_host, meta_bind, processor_config_hash, feat_dim,
            agent_names, metas, regions, image_token_id, video_token_id, max_mm_pages, rows_per_page,
            page_stride, overlap, redispatch_timeout_s, max_attempts, mrope = None, log_level = "info",
        ))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            lm_id: String,
            discovery_endpoint: &str,
            advertise_host: &str,
            meta_bind: &str,
            processor_config_hash: String,
            feat_dim: u64,
            agent_names: Vec<String>,
            metas: Vec<Vec<u8>>,
            regions: Vec<RegionTuple>,
            image_token_id: i64,
            video_token_id: i64,
            max_mm_pages: usize,
            rows_per_page: u64,
            page_stride: u64,
            overlap: bool,
            redispatch_timeout_s: f64,
            max_attempts: u32,
            mrope: Option<(i64, f64, bool)>,
            log_level: &str,
        ) -> PyResult<Self> {
            if let Ok(filter) = tracing_subscriber::EnvFilter::try_new(log_level) {
                // The worker's log: stderr, no colors.
                let _ = tracing_subscriber::fmt()
                    .with_env_filter(filter)
                    .with_writer(std::io::stderr)
                    .with_ansi(false)
                    .try_init();
            }
            let ranks = ranks(agent_names, metas, regions)?;
            let hash = processor_config_hash.clone();
            let net = Net::start(discovery_endpoint, &lm_id, meta_bind, advertise_host, |addr| {
                lm_payload(&ranks, addr, feat_dim, &hash)
            })
            .map_err(|e| PyRuntimeError::new_err(format!("{e:#}")))?;
            let cfg = Settings {
                lm_id,
                processor_config_hash: processor_config_hash.clone(),
                image_token_id,
                video_token_id,
                max_mm_pages,
                rows_per_page,
                page_stride,
                overlap,
                redispatch_timeout: Duration::from_secs_f64(redispatch_timeout_s),
                max_attempts,
                mrope: match mrope {
                    None => None,
                    Some((spatial_merge_size, tokens_per_second, per_frame_video)) => {
                        let id = |t: i64| u32::try_from(t).map_err(|_| PyRuntimeError::new_err(format!("token id {t} out of range")));
                        Some(MropeSpec {
                            image_token_id: id(image_token_id)?,
                            video_token_id: id(video_token_id)?,
                            spatial_merge_size,
                            tokens_per_second,
                            per_frame_video,
                        })
                    }
                },
            };
            let coord = Coordinator::new(cfg, ranks, net.meta_addr.clone());
            Ok(Self { coord, net, feat_dim, processor_config_hash, changes: Vec::new(), metas: Vec::new() })
        }

        /// The meta intake encoders send to.
        #[getter]
        fn meta_addr(&self) -> String {
            self.net.meta_addr.clone()
        }

        #[getter]
        fn num_encoders(&self) -> usize {
            self.coord.num_encoders()
        }

        /// Advertise new per-rank NIXL metadata (the arena was registered
        /// again on wake); encoders reconnect.
        fn republish(&mut self, agent_names: Vec<String>, metas: Vec<Vec<u8>>, regions: Vec<RegionTuple>) -> PyResult<()> {
            let ranks = ranks(agent_names, metas, regions)?;
            self.net.republish(lm_payload(&ranks, &self.net.meta_addr, self.feat_dim, &self.processor_config_hash));
            self.coord.set_ranks(ranks);
            Ok(())
        }

        /// Encoders to NIXL-connect (`("add", identity, nixl_meta, job
        /// address, reconnect)`) or disconnect (`("remove", identity, ...)`).
        fn discovery(&mut self, py: Python<'_>) -> Vec<ChangeTuple> {
            self.drain();
            let changes = std::mem::take(&mut self.changes);
            changes
                .into_iter()
                .filter_map(|c| self.coord.accept(c))
                .map(|c| match c {
                    EncoderChange::Add { identity, nixl_meta, zmq_addr, reconnect } => {
                        ("add", identity, Some(PyBytes::new(py, &nixl_meta).unbind()), Some(zmq_addr), reconnect)
                    }
                    EncoderChange::Remove { identity } => ("remove", identity, None, None, false),
                })
                .collect()
        }

        fn add_encoder(&mut self, identity: String, agent_name: String, zmq_addr: &str) {
            self.net.connect(&identity, zmq_addr);
            self.coord.add_encoder(identity, agent_name);
        }

        /// Returns the encoder's NIXL agent to disconnect, if it was known.
        #[pyo3(signature = (identity, quiet = false))]
        fn remove_encoder(&mut self, identity: &str, quiet: bool) -> Option<String> {
            self.net.disconnect(identity);
            self.coord.remove_encoder(identity, quiet)
        }

        /// `max_len`: the context window the expanded prompt and
        /// `requested_output` (else one) tokens must fit in.
        #[pyo3(signature = (seq_id, token_ids, items, max_len, requested_output=None))]
        fn submit(
            &mut self,
            seq_id: u64,
            token_ids: Vec<i64>,
            items: Vec<(String, String)>,
            max_len: u64,
            requested_output: Option<u64>,
        ) {
            self.coord.submit(seq_id, token_ids, items, Budget { max_len, requested: requested_output });
        }

        /// One control-plane step: `(admits, allocs, refetch, emb_ready,
        /// unpins, aborts, dropped)`.
        fn poll(
            &mut self,
            media_slots: usize,
            notifs: Vec<Vec<u8>>,
            opened: Vec<(u64, u32, u64)>,
        ) -> EventTuple {
            self.drain();
            let metas = std::mem::take(&mut self.metas);
            let ev = self.coord.poll(metas, &notifs, &opened, media_slots);
            self.flush();
            let admits = ev
                .admits
                .into_iter()
                .map(|a| {
                    let mrope = a.mrope.map(|m| (m.table, m.delta));
                    (a.seq_id, a.token_ids, a.hash_token_ids, a.output_len, a.items, a.placeholders, a.spans, mrope)
                })
                .collect();
            let dropped = ev.dropped.into_iter().map(|(id, why)| (id, why.code.to_owned(), why.message)).collect();
            (admits, ev.allocs, ev.refetch, ev.emb_ready, ev.unpins, ev.aborts, dropped)
        }

        /// The cores claimed `requests` (`results`: `(cached, pages)` or
        /// `None`); returns the claims to gate before their write.
        fn on_pages(
            &mut self,
            requests: Vec<(u64, u32, u64, usize)>,
            results: Vec<Option<(bool, Vec<u64>)>>,
        ) -> Vec<(u64, u32, u64)> {
            let gates = self.coord.on_pages(&requests, results);
            self.flush();
            gates
        }

        fn refetch(&mut self, wants: Vec<Key>) {
            self.coord.refetch(&wants);
            self.flush();
        }

        fn forget(&mut self, seq_id: u64) {
            self.coord.forget(seq_id);
            self.flush();
        }

        fn abort(&mut self, seq_ids: Vec<u64>) {
            self.coord.abort(&seq_ids);
            self.flush();
        }

        fn admit_failed(&mut self, seq_id: u64) {
            self.coord.admit_failed(seq_id);
            self.flush();
        }
    }
}
