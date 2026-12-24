//! The LM side of encoder disaggregation: the control plane that runs on TP0
//! of the LM's first pipeline stage, inside the worker process.
//!
//! It owns the encoder discovery and job/meta channels (a background thread,
//! [`crate::net::Net`]) and every per-item decision: which encoder encodes an
//! item, when its embedding pages are claimed and handed to the encoder, when
//! a request is admitted (its placeholders expanded) and which rows are ready,
//! and the re-dispatch watchdog. The decisions come out of
//! [`Coordinator::poll`] as [`Events`] that the worker fans out to every TP
//! rank, so all of them apply the same decisions in the same iteration.
//!
//! The worker keeps what only Python can do: the NIXL agents (it connects
//! the encoders [`Coordinator::discovery`] reports, and hands their
//! notifications to `poll`), the CUDA events that tell when claimed pages may
//! be written, and building the admitted requests.

mod pages;
mod request;
#[cfg(test)]
mod tests;
mod watchdog;

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use base64::Engine as _;
use indexmap::{IndexMap, IndexSet};
use tracing::{debug, error, info, warn};

use gllm_protocol::mrope::{Mrope, MropeSpec};

pub use self::request::Budget;
use self::request::{Item, Marks, Meta, Seq, emit_ready, expand, num_pages, timeline};
use crate::discovery::Change;
use crate::wire::{Key, MmItemMeta};

/// Encoder jobs dispatched but not finished (bounds the encoders' queues).
const MAX_INFLIGHT_ITEMS: usize = 32;
/// Metas kept for requests not dispatched (yet): a rare race, or stale.
const MAX_ORPHAN_METAS: usize = 256;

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

/// The engine core's key for an item's content digest.
pub fn media_key(digest: &[u8]) -> u64 {
    let mut key = 0u64;
    for b in digest.iter().take(8) {
        key = (key << 8) | u64::from(*b);
    }
    key & ((1 << 63) - 1)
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
