//! Admission, chunked prefill, decode, speculation, preemption and
//! retirement.
//!
//! Decisions reproduce, step for step, the Python scheduler this core
//! replaced; the replay tests hold its recorded traces.

use crate::config::{Config, ScheduleMethod};
use crate::kv::{KvCache, MediaClaim};
use crate::mm_rows::{self, MmRowsConfig, RowRef};
use crate::plan::{BatchPlan, Collected, LogprobRow, Output, PromptLogprob};
use crate::request::{Extras, Request};
use crate::{bail, Result};
use std::collections::{BTreeSet, HashMap, VecDeque};

#[path = "check.rs"]
mod check;
#[path = "handoff.rs"]
pub mod handoff;
use handoff::PdPhase;

// Don't add a forward to save less than one default snapshot interval
// of replay on a later request. The actual checkpoint grid is unchanged.
const MIN_SHARED_REPLAY: usize = 256;

/// One row of a scheduled step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    pub req: u32,
    pub seq_id: u64,
    /// Cached tokens before this step when it was scheduled.
    pub ctx: usize,
    /// Query tokens this step.
    pub qlen: usize,
    /// A prefill chunk that does not finish the prompt. Its progress is
    /// applied when it is scheduled so the next chunk can follow at once.
    pub chunk: bool,
    /// Scheduled as a decode row.
    pub decode: bool,
}

/// A scheduled step waiting for launch.
#[derive(Debug, Clone)]
struct Batch {
    rows: Vec<Row>,
    /// Query tokens reserved in the page tables for each decode row.
    width: usize,
    /// Fill the remaining token and row budget when this batch reaches launch.
    prefill_pending: bool,
}

/// Output slots reserved at launch, filled at completion.
/// Draft acceptance of collected verify rows.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SpecAccept {
    /// Verify rows collected: one draft of `k` tokens each.
    pub drafts: u64,
    /// Accepted draft tokens.
    pub accepted: u64,
    /// Drafts whose accepted length reached position `i`.
    pub per_pos: Vec<u64>,
}

impl SpecAccept {
    /// A verify row of window `width` (1 + k) emitting `emitted` tokens:
    /// its accepted drafts and the target's bonus.
    fn note(&mut self, width: usize, emitted: usize) {
        let k = width - 1;
        if self.per_pos.len() < k {
            self.per_pos.resize(k, 0);
        }
        let accepted = emitted.saturating_sub(1).min(k);
        self.drafts += 1;
        self.accepted += accepted as u64;
        for n in &mut self.per_pos[..accepted] {
            *n += 1;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Deferred {
    idx: usize,
    req: u32,
    seq_id: u64,
    /// Request length before the slots.
    pos: usize,
    /// Slots reserved: 1, or the verify window of a speculative row.
    width: usize,
    /// `Request::launches` when this row launched.
    launches: u64,
}

#[derive(Debug)]
struct Launched {
    step: u64,
    rows: Vec<Row>,
    deferred: Vec<Deferred>,
    /// Retired requests whose pages a step launched before their retirement
    /// may still read; released when this step completes.
    release_after: Vec<u32>,
    snapshots: Vec<(u32, u32)>,
    /// A speculative step's requests whose state the device keeps for a
    /// chained successor, in the device's order: the verify rows, then the
    /// prefill rows that sample their first token.
    cohort: Vec<u32>,
}

/// Executes plans. Calls come from the thread that ticks the core.
pub trait Runner {
    /// Enqueue a step. Steps execute in launch order.
    fn launch(&mut self, plan: &BatchPlan) -> Result<()>;
    /// Output of the oldest uncollected step, waiting for it if needed: per
    /// row the committed tokens (empty for a row that samples nothing) and
    /// any logprobs the row's request asked for.
    fn collect(&mut self, step: u64) -> Result<Collected>;
    /// Whether the decode rows `seq_ids`, in request slots `reqs` with
    /// `ctx` cached tokens each, speculate this step. Asked only when the
    /// core reserved the verify window for them.
    fn speculate(&mut self, seq_ids: &[u64], reqs: &[u32], ctx: &[usize]) -> Result<bool>;
    /// Whether the speculative step for decode rows `seq_ids`, of resolved
    /// top-k `top_ks` (1 for greedy rows), can continue the one in flight
    /// on the device; otherwise the core collects it first.
    fn can_chain(&mut self, seq_ids: &[u64], top_ks: &[i32]) -> Result<bool>;
}

/// Where a retired request's pages go.
enum Release<'a> {
    Now,
    /// After the next launched step completes.
    NextLaunch,
    /// After the given launched step completes.
    Into(&'a mut Vec<u32>),
}

const STALL_ERROR: &str = "Insufficient cache capacity for a single request even without \
concurrent cache owners; reduce input/output length or increase cache capacity.";

pub struct Core {
    cfg: Config,
    pd: Option<(u32, PdPhase)>,
    pub kv: KvCache,
    reqs: Vec<Option<Request>>,
    free_slots: Vec<u32>,
    /// Repetition-penalty pool rows: returned rows, and how many were ever
    /// handed out (row 0 is the runner's no-penalty row).
    free_penalty_rows: Vec<u32>,
    penalty_rows: u32,
    by_seq: HashMap<u64, u32>,
    /// Unowned device page-table rows, highest first.
    free_rows: Vec<u32>,
    /// Per row: the request slot holding it and the last step that used it.
    row_owner: Vec<Option<u32>>,
    row_used: Vec<u64>,

    prefill: VecDeque<u32>,
    decode: VecDeque<u32>,
    /// Scheduled but not launched. With overlap this is the prefetched step.
    running: VecDeque<Batch>,

    new_token_ratio: f64,
    min_reserve_pages: usize,
    decode_jitter: usize,
    abort_ids: BTreeSet<u64>,
    pending_errors: Vec<(u64, String)>,
    blocked: Vec<u32>,
    recovery_ids: BTreeSet<u64>,
    pub num_preempted: usize,
    /// Speculative steps launched, times a plain step had to wait for the
    /// speculative step in flight, and the microseconds spent collecting it.
    pub spec_stats: (u64, u64, u64),
    /// Draft acceptance since the last `take_spec_accept`.
    pub spec_accept: SpecAccept,
    barrier_epoch: u64,
    follower_frees: Vec<u64>,

    /// Launched one-token steps, oldest first.
    in_flight: VecDeque<Launched>,
    /// Launched speculative steps, oldest first. Never both kinds at once.
    spec_flight: VecDeque<Launched>,
    pending_frees: Vec<u32>,
    next_step: u64,
    released: Vec<u32>,
    /// Requests forgotten without ever being admitted to the runner (no
    /// plan named their slot), until the runner takes them.
    dropped: Vec<u64>,
    /// Snapshots written by the step being launched: `(page, block)`.
    captures: Vec<(u32, u32)>,
    outbox: Vec<Output>,
    /// Set for a multimodal model: plans then carry what each prefill row
    /// embeds (see [`BatchPlan::mm`]).
    mm_rows: Option<MmRowsConfig>,
}

const NEW_TOKEN_RATIO_STEP: f64 = 0.05;
const NEW_TOKEN_RATIO_DECAY: f64 = 0.002;

/// Make state block `col`, which holds the request's committed state after
/// a verify, its first block; the runner learns the new order with the
/// request's next step.
fn commit_state_column(req: &mut Request, col: usize) {
    if col > 0 && col < req.state.len() {
        req.state.swap(0, col);
    }
}

/// Leading tokens a request keeps: up to and including the first finish
/// token, within its remaining output budget.
fn output_prefix_length(tokens: &[i32], remaining: usize, finish: &[i32], ignore_eos: bool) -> usize {
    let count = tokens.len().min(remaining);
    if !ignore_eos
        && let Some(i) = tokens[..count].iter().position(|t| finish.contains(t)) {
            return i + 1;
        }
    count
}

/// Record a prefix lookup's outcome for the request's usage report: the
/// prompt tokens it skips, and the complete prompt pages beyond the `found`
/// indexed ones, which its prefill registers. A lookup after the first token
/// went out changes nothing.
fn note_prompt_cache(req: &mut Request, found: usize, page_size: usize) {
    if req.prompt_cache_sent {
        return;
    }
    let cached = req.computed.min(req.raw_prompt_len);
    let created = (req.raw_prompt_len / page_size).saturating_sub(found) * page_size;
    req.prompt_cache = Some((cached as u32, created as u32));
}

impl Core {
    pub fn new(cfg: Config) -> Result<Self> {
        let kv = KvCache::new(&cfg)?;
        if cfg.spec_k > 0 && cfg.pp_size > 1 {
            bail!("speculative decoding requires pp_size 1");
        }
        let table_rows = cfg.table_rows;
        let free_rows = (0..table_rows as u32).rev().collect();
        Ok(Self {
            new_token_ratio: cfg.init_new_token_ratio,
            min_reserve_pages: cfg.pp_size.max(1),
            cfg,
            pd: None,
            kv,
            reqs: Vec::new(),
            free_slots: Vec::new(),
            free_penalty_rows: Vec::new(),
            penalty_rows: 0,
            by_seq: HashMap::new(),
            free_rows,
            row_owner: vec![None; table_rows],
            row_used: vec![0; table_rows],
            prefill: VecDeque::new(),
            decode: VecDeque::new(),
            running: VecDeque::new(),
            decode_jitter: 0,
            abort_ids: BTreeSet::new(),
            pending_errors: Vec::new(),
            blocked: Vec::new(),
            recovery_ids: BTreeSet::new(),
            num_preempted: 0,
            spec_stats: (0, 0, 0),
            spec_accept: SpecAccept::default(),
            barrier_epoch: 0,
            follower_frees: Vec::new(),
            in_flight: VecDeque::new(),
            spec_flight: VecDeque::new(),
            pending_frees: Vec::new(),
            next_step: 0,
            released: Vec::new(),
            dropped: Vec::new(),
            captures: Vec::new(),
            outbox: Vec::new(),
            mm_rows: None,
        })
    }

    // ---- request table -------------------------------------------------

    fn rq(&self, r: u32) -> &Request {
        self.reqs[r as usize].as_ref().expect("live request slot")
    }

    fn rq_mut(&mut self, r: u32) -> &mut Request {
        self.reqs[r as usize].as_mut().expect("live request slot")
    }

    /// Whether slot `r` still holds the unretired request `seq_id`.
    fn live(&self, r: u32, seq_id: u64) -> bool {
        self.reqs[r as usize].as_ref().is_some_and(|q| q.seq_id == seq_id && !q.retired)
    }

    pub fn request(&self, seq_id: u64) -> Option<&Request> {
        self.by_seq.get(&seq_id).map(|&r| self.rq(r))
    }

    pub fn add_request(
        &mut self,
        seq_id: u64,
        tokens: Vec<i32>,
        finish_tokens: Vec<i32>,
        output_len: usize,
        ignore_eos: bool,
        extras: Extras,
    ) -> Result<()> {
        if self.pd.is_some() {
            bail!("a handoff requires a dedicated core");
        }
        if self.by_seq.contains_key(&seq_id) {
            bail!("request {seq_id} is already admitted");
        }
        if tokens.is_empty() {
            bail!("request {seq_id} has an empty prompt");
        }
        if extras.hash_prompt.as_ref().is_some_and(|ids| ids.len() != tokens.len()) {
            bail!("request {seq_id}: hash ids do not cover the prompt");
        }
        if extras.media.iter().any(|&(_, rows, start, end)| rows == 0 || start >= end || end > tokens.len()) {
            bail!("request {seq_id}: a media item is empty or outside the prompt");
        }
        let layout = &extras.layout;
        if layout.item.len() != layout.pos.len() || layout.row.len() != layout.pos.len()
            || !layout.pos.windows(2).all(|w| w[0] < w[1])
            || layout.pos.last().is_some_and(|&p| p as usize >= tokens.len())
            || layout.item.iter().zip(&layout.row).any(|(&i, &row)| {
                extras.media.get(i as usize).is_none_or(|m| row as usize >= m.1)
            })
            || !layout.segments.len().is_multiple_of(mm_rows::SEGMENT_W)
        {
            bail!("request {seq_id}: media layout does not match its items");
        }
        let mut req = Request::new(seq_id, tokens, finish_tokens, output_len, ignore_eos, extras);
        self.kv.attach_media(&mut req)?;
        let r = self.insert_request(req);
        self.prefill.push_back(r);
        Ok(())
    }

    /// Register a request without deciding which queue may run it.
    fn insert_request(&mut self, req: Request) -> u32 {
        let seq_id = req.seq_id;
        let r = match self.free_slots.pop() {
            Some(r) => {
                self.reqs[r as usize] = Some(req);
                r
            }
            None => {
                self.reqs.push(Some(req));
                (self.reqs.len() - 1) as u32
            }
        };
        self.by_seq.insert(seq_id, r);
        r
    }

    pub fn register_mm(&mut self, span: usize, rows: usize, remote: bool) -> Result<()> {
        if self.pd.is_some() {
            bail!("cannot register a media cache during handoff");
        }
        self.kv.register_mm(span, rows, remote)
    }

    /// Describe each step's multimodal prefill rows in its plan.
    pub fn set_mm_rows(&mut self, cfg: MmRowsConfig) {
        self.mm_rows = Some(cfg);
    }

    /// Rows `[0, rows)` of media item `idx` of request `seq_id` landed
    /// from an outside encoder (`done`: all of them); its prefill may go up
    /// to the first row still missing. Unknown requests are ignored: the
    /// request may have finished.
    pub fn media_landed(&mut self, seq_id: u64, idx: usize, rows: usize, done: bool) {
        if let Some(&r) = self.by_seq.get(&seq_id) {
            self.rq_mut(r).note_arrival(idx, rows, done);
        }
    }

    /// Bound how far a request's prefill may advance, or lift the bound.
    /// Unknown requests are ignored: the request may have finished.
    pub fn set_prefill_limit(&mut self, seq_id: u64, limit: Option<usize>) {
        if let Some(&r) = self.by_seq.get(&seq_id) {
            self.rq_mut(r).prefill_limit = limit;
        }
    }

    pub fn add_aborts(&mut self, ids: impl IntoIterator<Item = u64>) {
        self.abort_ids.extend(ids);
    }

    pub fn take_outputs(&mut self) -> Vec<Output> {
        std::mem::take(&mut self.outbox)
    }

    /// Drop the prefix cache and cached media before the arena's memory is
    /// discarded. Only when no request is live.
    pub fn drop_cached_contents(&mut self) -> Result<usize> {
        if self.num_live_requests() != 0 || self.num_launched() != 0 {
            bail!("cannot drop cached pages while requests are live");
        }
        self.kv.drop_cached_contents()
    }

    /// Slots released since the last plan, which would otherwise reach the
    /// runner only with the next one (`BatchPlan::released`).
    pub fn take_released(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.released)
    }

    /// Requests the core forgot without a plan ever admitting them (aborted
    /// or failed while waiting): no later plan names them.
    pub fn take_dropped(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.dropped)
    }

    pub fn num_launched(&self) -> usize {
        self.in_flight.len() + self.spec_flight.len()
    }

    pub fn has_prefetched(&self) -> bool {
        !self.running.is_empty()
    }

    pub fn num_waiting(&self) -> usize {
        self.prefill.len()
    }

    pub fn num_decoding(&self) -> usize {
        self.decode.len()
    }

    pub fn num_live_requests(&self) -> usize {
        self.by_seq.len()
    }

    /// Nothing scheduled, launched or left to run.
    /// Nothing to schedule, launched or still to report: a rejection is
    /// reported by the next tick.
    pub fn idle(&self) -> bool {
        self.pd.is_none()
            && self.running.is_empty()
            && self.num_launched() == 0
            && self.prefill.is_empty()
            && self.decode.is_empty()
            && self.pending_errors.is_empty()
    }

    /// The repetition-penalty pool row of request `r`, handed out on its
    /// first launch; 0 without a penalty.
    /// Row `idx`'s logprobs from a collected step. A request's prompt
    /// logprobs go out once: a copy the runner computed again after a
    /// preemption is dropped.
    fn take_extras(req: &mut Request, got: &mut Collected, idx: usize) -> (Option<LogprobRow>, Option<Vec<PromptLogprob>>) {
        let (logprobs, mut prompt) = got.take_extras(idx);
        if prompt.is_some() {
            if req.prompt_logprobs_sent {
                prompt = None;
            }
            req.prompt_logprobs_sent = true;
        }
        (logprobs, prompt)
    }

    fn penalty_row(&mut self, r: u32) -> u32 {
        let req = self.rq(r);
        if req.extras.repetition_penalty == 1.0 || req.penalty_row > 0 {
            return req.penalty_row;
        }
        let row = self.free_penalty_rows.pop().unwrap_or_else(|| {
            self.penalty_rows += 1;
            self.penalty_rows
        });
        self.rq_mut(r).penalty_row = row;
        row
    }

    /// Release a request's pages and recurrent state. A retired request also
    /// gives up its slot.
    fn free_pages(&mut self, r: u32) -> Result<()> {
        let mut req = self.reqs[r as usize].take().unwrap();
        // Steps already launched read the row before any later write to it.
        if let Some(row) = req.table_row.take() {
            self.row_owner[row as usize] = None;
            self.free_rows.push(row);
        }
        let res = self.kv.free(&mut req);
        self.reqs[r as usize] = Some(req);
        res?;
        if self.rq(r).retired {
            self.release_mm(r)?;
            let req = self.reqs[r as usize].take().unwrap();
            self.by_seq.remove(&req.seq_id);
            if self.pd.is_some_and(|(slot, _)| slot == r) {
                self.pd = None;
            }
            self.free_slots.push(r);
            if req.penalty_row > 0 {
                self.free_penalty_rows.push(req.penalty_row);
            }
            // The runner only knows slots a plan has admitted.
            if req.sent_epoch.is_some() {
                self.released.push(r);
            } else {
                self.dropped.push(req.seq_id);
            }
        }
        Ok(())
    }

    fn owns_cache(&self, r: u32) -> bool {
        !self.rq(r).page_table.is_empty() || !self.rq(r).state.is_empty()
    }

    fn remove_from(queue: &mut VecDeque<u32>, r: u32) -> bool {
        match queue.iter().position(|&x| x == r) {
            Some(i) => {
                queue.remove(i);
                true
            }
            None => false,
        }
    }

    /// Stop scheduling `r` and report it finished.
    fn retire(&mut self, r: u32, out: &mut Output, release: Release<'_>) -> Result<()> {
        let seq_id = self.rq(r).seq_id;
        out.free_ids.push(seq_id);
        self.follower_frees.push(seq_id);
        self.rq_mut(r).retired = true;
        Self::remove_from(&mut self.decode, r);
        match release {
            Release::Now => self.free_pages(r)?,
            Release::NextLaunch => self.pending_frees.push(r),
            Release::Into(list) => list.push(r),
        }
        Ok(())
    }

    // ---- admission control ---------------------------------------------

    fn seq_reserve_pages(&self, r: u32, ratio: f64) -> usize {
        let req = self.rq(r);
        if !req.computed_prompt() {
            return 0;
        }
        let remaining = req.output_len as i64 - req.generated() as i64;
        if remaining <= 0 {
            return 0;
        }
        let est = (ratio * remaining as f64) as i64;
        let ps = self.cfg.page_size as i64;
        let tail_slack = req.page_table.len() as i64 * ps - req.len() as i64;
        let extra = est - tail_slack.max(0);
        if extra <= 0 {
            return 0;
        }
        ((extra + ps - 1) / ps) as usize
    }

    /// Pages held back from prefill for the projected growth of decoding
    /// requests (waiting and already scheduled).
    fn decode_reserve_pages(&self) -> usize {
        let ratio = self.new_token_ratio;
        let mut reserve = 0;
        let mut seen = BTreeSet::new();
        for &r in &self.decode {
            if seen.insert(self.rq(r).seq_id) {
                reserve += self.seq_reserve_pages(r, ratio);
            }
        }
        for batch in &self.running {
            for row in &batch.rows {
                if seen.insert(row.seq_id) && !row.chunk {
                    reserve += self.seq_reserve_pages(row.req, ratio);
                }
            }
        }
        if seen.is_empty() {
            0
        } else {
            reserve.max(self.min_reserve_pages)
        }
    }

    fn num_decode_seqs(&self) -> usize {
        self.decode.len() + self.running.iter().map(|b| b.rows.len()).sum::<usize>()
    }

    fn decay_token_ratio(&mut self) {
        self.new_token_ratio =
            (self.new_token_ratio - NEW_TOKEN_RATIO_DECAY).max(self.cfg.min_new_token_ratio);
    }

    fn balanced_decode_budget(&mut self, num_decode: usize) -> usize {
        let cohorts = self.cfg.pp_size.max(1);
        let budget = if num_decode < cohorts {
            1
        } else {
            let jitter = self.decode_jitter % cohorts;
            self.decode_jitter += 1;
            (num_decode + jitter) / cohorts
        };
        budget.min(self.cfg.maxd)
    }

    // ---- collecting launched steps -------------------------------------

    /// Collect the oldest one-token step.
    fn collect(&mut self, rn: &mut dyn Runner) -> Result<()> {
        let launched = self.in_flight.pop_front().expect("a launched step");
        let mut got = rn.collect(launched.step)?;
        let rows = std::mem::take(&mut got.rows);
        if rows.len() < launched.rows.len() {
            bail!("step {} returned {} of {} rows", launched.step, rows.len(), launched.rows.len());
        }
        for (page, block) in launched.snapshots {
            self.kv.publish_snapshot(page, block)?;
        }
        for r in launched.release_after {
            self.free_pages(r)?;
        }
        let mut out = Output::default();
        for d in launched.deferred {
            if !self.live(d.req, d.seq_id) {
                continue;
            }
            let Some(&tok) = rows[d.idx].first() else {
                bail!("step {} sampled nothing for request {}", launched.step, d.seq_id);
            };
            let mut req = self.reqs[d.req as usize].take().unwrap();
            if req.pending == 0 || d.pos != req.tokens.len() {
                let seq_id = req.seq_id;
                self.reqs[d.req as usize] = Some(req);
                bail!("request {seq_id} completed out of order");
            }
            req.tokens.push(tok);
            req.pending -= 1;
            // The token is in the KV cache only if a later launched step
            // consumed it as input.
            let written = req.launches > d.launches;
            let res = self.register_boundary(&mut req, d.pos, written);
            let computed_prompt = req.computed_prompt();
            let eos = !req.ignore_eos && req.finish_tokens.contains(&tok);
            let at_max = d.pos + 1 - req.raw_prompt_len >= req.output_len;
            let extras = Self::take_extras(&mut req, &mut got, d.idx);
            let cache = if computed_prompt { req.take_prompt_cache() } else { None };
            let prompt = if computed_prompt { req.take_prompt() } else { None };
            self.reqs[d.req as usize] = Some(req);
            res?;
            if self.pd == Some((d.req, PdPhase::Prefill)) {
                // An abort can drain this launch before the queue sweep.
                // No first token has been published, even at EOS or budget 1.
                if self.abort_ids.remove(&d.seq_id) {
                    self.retire(d.req, &mut out, Release::NextLaunch)?;
                    continue;
                }
                if !eos && !at_max {
                    self.pd = Some((d.req, PdPhase::Ready { step: launched.step, attempt: None }));
                    continue;
                }
            }
            if computed_prompt {
                out.push_row(d.seq_id, vec![tok], extras);
                out.push_prompt_cache(d.seq_id, cache);
                out.push_prompt(d.seq_id, prompt);
                if eos || at_max {
                    self.retire(d.req, &mut out, Release::NextLaunch)?;
                }
            }
        }
        if !out.is_empty() {
            self.outbox.push(out);
        }
        Ok(())
    }

    /// Collect a speculative step: replace each row's reserved slots by the
    /// tokens it committed.
    fn collect_spec(
        &mut self,
        launched: Launched,
        mut defer: Option<&mut Vec<u32>>,
        rn: &mut dyn Runner,
    ) -> Result<()> {
        let mut got = rn.collect(launched.step)?;
        let rows = std::mem::take(&mut got.rows);
        for r in launched.release_after {
            self.free_pages(r)?;
        }
        let page_size = self.cfg.page_size;
        let mut out = Output::default();
        for d in launched.deferred {
            if d.idx >= rows.len() {
                bail!("step {} is missing row {}", launched.step, d.idx);
            }
            if !self.live(d.req, d.seq_id) {
                continue;
            }
            let row = &rows[d.idx];
            if d.width > 1 {
                self.spec_accept.note(d.width, row.len());
            }
            let mut req = self.reqs[d.req as usize].take().unwrap();
            if req.pending != d.width || req.tokens.len() != d.pos || row.is_empty() {
                self.reqs[d.req as usize] = Some(req);
                bail!("request {} completed out of order", d.seq_id);
            }
            req.pending = 0;
            req.computed -= d.width - 1;
            req.spec_pending = false;
            let successor = req.launches > d.launches;
            if !successor {
                // The verify left the committed state in the block of the
                // last token it consumed. While a successor runs, the device
                // resumes from that block; once none does, the block becomes
                // the request's first.
                commit_state_column(&mut req, row.len() - 1);
            }
            let remaining = req.output_len.saturating_sub(req.generated()).max(1);
            let kept = output_prefix_length(row, remaining, &req.finish_tokens, req.ignore_eos);
            let start = req.tokens.len();
            req.tokens.extend_from_slice(&row[..kept]);
            req.computed += kept - 1;
            // Accepted drafts were verify inputs, so they are in the KV
            // cache; the bonus token is written by the next launched step.
            let last = start + kept - 1;
            let mut res = Ok(());
            let mut n = (start / page_size + 1) * page_size;
            while res.is_ok() && n <= start + kept {
                let pos = n - 1;
                let written = pos < last || kept < row.len() || successor;
                res = self.register_boundary(&mut req, pos, written);
                n += page_size;
            }
            let computed_prompt = req.computed_prompt();
            let finished = computed_prompt
                && ((!req.ignore_eos && req.finish_tokens.contains(&row[kept - 1]))
                    || req.generated() >= req.output_len);
            let extras = Self::take_extras(&mut req, &mut got, d.idx);
            let cache = if computed_prompt { req.take_prompt_cache() } else { None };
            let prompt = if computed_prompt { req.take_prompt() } else { None };
            self.reqs[d.req as usize] = Some(req);
            res?;
            if computed_prompt {
                out.push_row(d.seq_id, row[..kept].to_vec(), extras);
                out.push_prompt_cache(d.seq_id, cache);
                out.push_prompt(d.seq_id, prompt);
            }
            if finished {
                let release = match defer.as_deref_mut() {
                    Some(list) => Release::Into(list),
                    None => Release::Now,
                };
                self.retire(d.req, &mut out, release)?;
            }
        }
        if !out.is_empty() {
            self.outbox.push(out);
        }
        Ok(())
    }

    /// Index the page closed by the committed token at `pos` once a launched
    /// step has written that token; until then remember it.
    fn register_boundary(&mut self, req: &mut Request, pos: usize, written: bool) -> Result<()> {
        if !(pos + 1).is_multiple_of(self.cfg.page_size) {
            return Ok(());
        }
        if written {
            self.kv.register_boundary(req, pos)
        } else {
            req.pending_boundary = Some(pos);
            Ok(())
        }
    }

    /// A step including `rows` was launched. A row's first input is its
    /// request's newest committed token, so a page that token closes is now
    /// written and may enter the prefix index.
    fn note_launched(&mut self, rows: &[Row]) -> Result<()> {
        for row in rows {
            if !self.live(row.req, row.seq_id) {
                continue;
            }
            let mut req = self.reqs[row.req as usize].take().unwrap();
            req.launches += 1;
            let res = match req.pending_boundary.take() {
                Some(pos) if pos < req.tokens.len() => self.kv.register_boundary(&mut req, pos),
                _ => Ok(()),
            };
            self.reqs[row.req as usize] = Some(req);
            res?;
        }
        Ok(())
    }

    /// Collect every one-token step, then release deferred frees that no
    /// scheduled step still reads.
    fn drain(&mut self, rn: &mut dyn Runner) -> Result<()> {
        while !self.in_flight.is_empty() {
            self.collect(rn)?;
        }
        let scheduled = self.scheduled_prefills();
        for r in std::mem::take(&mut self.pending_frees) {
            if scheduled.contains(&self.rq(r).seq_id) {
                self.pending_frees.push(r);
            } else {
                self.free_pages(r)?;
            }
        }
        Ok(())
    }

    fn drain_spec(&mut self, rn: &mut dyn Runner) -> Result<()> {
        while let Some(launched) = self.spec_flight.pop_front() {
            self.collect_spec(launched, None, rn)?;
        }
        Ok(())
    }

    /// Collect everything launched and release every deferred page.
    pub fn drain_all(&mut self, rn: &mut dyn Runner) -> Result<()> {
        self.drain(rn)?;
        self.drain_spec(rn)
    }

    /// Retire launched readers before cache pressure resets a request.
    fn barrier(&mut self, rn: &mut dyn Runner) -> Result<bool> {
        let launched = self.num_launched() > 0;
        let held = self.pending_frees.len();
        self.drain_all(rn)?;
        Ok(launched || self.pending_frees.len() < held)
    }

    // ---- cancellation --------------------------------------------------

    /// Requests with a prefill row in a scheduled step. That row still
    /// launches when its request is cancelled: its prompt pages are already
    /// in the prefix index, and other rows of the step may have hit them.
    fn scheduled_prefills(&self) -> BTreeSet<u64> {
        self.running
            .iter()
            .flat_map(|b| b.rows.iter())
            .filter(|row| !row.decode)
            .map(|row| row.seq_id)
            .collect()
    }

    fn sweep_aborts(&mut self, decode: bool, out: &mut Output) -> Result<()> {
        let queue: Vec<u32> = if decode { &self.decode } else { &self.prefill }
            .iter()
            .copied()
            .collect();
        for r in queue {
            if self.abort_ids.is_empty() {
                break;
            }
            let seq_id = self.rq(r).seq_id;
            if self.abort_ids.contains(&seq_id) {
                let q = if decode { &mut self.decode } else { &mut self.prefill };
                Self::remove_from(q, r);
                if !self.rq(r).retired {
                    let release = if self.scheduled_prefills().contains(&seq_id) {
                        Release::NextLaunch
                    } else {
                        Release::Now
                    };
                    self.retire(r, out, release)?;
                }
                self.abort_ids.remove(&seq_id);
            }
        }
        Ok(())
    }

    fn scheduler_check_aborts(&mut self) -> Result<()> {
        let mut out = Output {
            errors: std::mem::take(&mut self.pending_errors),
            ..Default::default()
        };
        for (id, _) in &out.errors {
            out.free_ids.push(*id);
            self.abort_ids.remove(id);
        }
        // A ready export is live but deliberately in neither queue.
        if let Some((r, PdPhase::Ready { attempt: None, .. })) = self.pd {
            let id = self.rq(r).seq_id;
            if self.abort_ids.remove(&id) {
                self.retire(r, &mut out, Release::Now)?;
            }
        }
        self.sweep_aborts(false, &mut out)?;
        self.sweep_aborts(true, &mut out)?;
        if !out.free_ids.is_empty() {
            self.outbox.push(out);
        }
        Ok(())
    }

    /// Apply pending aborts. Requests still read by a launched or prefetched
    /// step are settled first, so their pages are released only after every
    /// reader completed.
    fn check_aborts(&mut self, rn: &mut dyn Runner) -> Result<()> {
        if self.abort_ids.is_empty() {
            return self.scheduler_check_aborts();
        }
        let mut owners: Vec<u64> = Vec::new();
        let mut push = |id: u64| {
            if !owners.contains(&id) {
                owners.push(id);
            }
        };
        for &r in &self.pending_frees {
            push(self.rq(r).seq_id);
        }
        for l in &self.in_flight {
            l.rows.iter().for_each(|row| push(row.seq_id));
        }
        for l in &self.spec_flight {
            for &r in &l.release_after {
                push(self.rq(r).seq_id);
            }
            l.rows.iter().for_each(|row| push(row.seq_id));
        }
        for batch in &self.running {
            batch.rows.iter().for_each(|row| push(row.seq_id));
        }
        let settle = owners.iter().any(|id| self.abort_ids.contains(id));
        if settle {
            self.drain_all(rn)?;
            for id in owners {
                if !self.abort_ids.contains(&id) {
                    continue;
                }
                let Some(&r) = self.by_seq.get(&id) else {
                    self.abort_ids.remove(&id);
                    continue;
                };
                if self.rq(r).retired {
                    self.abort_ids.remove(&id);
                    continue;
                }
                let q = if self.rq(r).computed_prompt() { &mut self.decode } else { &mut self.prefill };
                if !q.contains(&r) {
                    q.push_back(r);
                }
            }
        }
        self.scheduler_check_aborts()?;
        if settle {
            self.refresh_prefetched();
        }
        Ok(())
    }

    /// Drop decode rows of requests retired after the prefetched step was
    /// built. Prefill rows stay (see `scheduled_prefills`).
    fn refresh_prefetched(&mut self) {
        let Some(batch) = self.running.back() else {
            return;
        };
        let kept: Vec<Row> = batch
            .rows
            .iter()
            .copied()
            .filter(|row| !row.decode || self.live(row.req, row.seq_id))
            .collect();
        if kept.is_empty() {
            self.running.pop_back();
        } else {
            self.running.back_mut().unwrap().rows = kept;
        }
    }

    // ---- preemption and stall recovery ---------------------------------

    /// Free decode requests (largest first) until `needed` pages are free.
    /// Returns true when a barrier retired launched work instead, in which
    /// case the caller recomputes its demand.
    fn check_preempt(&mut self, needed: usize, rn: &mut dyn Runner) -> Result<bool> {
        if self.kv.num_free() >= needed || self.decode.is_empty() {
            return Ok(false);
        }
        if self.barrier(rn)? {
            self.barrier_epoch += 1;
            return Ok(true);
        }
        let mut victims: Vec<u32> = self.decode.iter().copied().collect();
        victims.sort_by_key(|&r| std::cmp::Reverse(self.rq(r).page_table.len()));
        let mut preempted = Vec::new();
        for v in victims {
            if self.kv.num_free() >= needed {
                break;
            }
            Self::remove_from(&mut self.decode, v);
            self.free_pages(v)?;
            self.rq_mut(v).preempt();
            preempted.push(v);
        }
        for &v in &preempted {
            self.prefill.push_front(v);
        }
        if !preempted.is_empty() {
            self.new_token_ratio = (self.new_token_ratio + NEW_TOKEN_RATIO_STEP).min(1.0);
        }
        self.num_preempted += preempted.len();
        Ok(false)
    }

    fn recover_stalled_prefills(&mut self, rn: &mut dyn Runner) -> Result<()> {
        if self.barrier(rn)? {
            return Ok(());
        }
        let owners: Vec<u32> = self.prefill.iter().copied().filter(|&r| self.owns_cache(r)).collect();
        let blocked_owners: Vec<u32> =
            self.blocked.iter().copied().filter(|&r| self.owns_cache(r)).collect();
        let victim = if !blocked_owners.is_empty() {
            let mut victim = blocked_owners[0];
            for &r in &blocked_owners[1..] {
                if self.rq(r).page_table.len() > self.rq(victim).page_table.len() {
                    victim = r;
                }
            }
            let capacity = (self.rq(victim).page_table.len() + self.kv.num_free()) * self.cfg.page_size;
            let impossible_alone = owners.len() == 1 && self.rq(victim).len() > capacity;
            if !impossible_alone {
                self.free_pages(victim)?;
                self.rq_mut(victim).preempt();
                Self::remove_from(&mut self.prefill, victim);
                self.prefill.push_back(victim);
                self.recovery_ids.insert(self.rq(victim).seq_id);
                self.num_preempted += 1;
                return Ok(());
            }
            victim
        } else if !owners.is_empty() {
            return Ok(());
        } else {
            self.blocked[0]
        };
        let seq_id = self.rq(victim).seq_id;
        Self::remove_from(&mut self.prefill, victim);
        self.rq_mut(victim).retired = true;
        self.free_pages(victim)?;
        self.follower_frees.push(seq_id);
        self.pending_errors.push((seq_id, STALL_ERROR.to_string()));
        Ok(())
    }

    // ---- batch selection -----------------------------------------------

    fn schedule_prefill_batch(
        &mut self,
        mut budget: i64,
        max_seqs: usize,
        reserve_pages: usize,
        has_scheduled_decode: bool,
    ) -> Result<(Vec<Row>, usize)> {
        let mut batch = Vec::new();
        let mut chunks: Vec<u32> = Vec::new();
        let mut deferred: Vec<u32> = Vec::new();
        // Waiting for embeddings, not for cache: requeued apart.
        let mut gated: Vec<u32> = Vec::new();
        let mut attempts = self.prefill.len();
        let recovering = !self.recovery_ids.is_empty();
        let mut resident_work = recovering
            && (has_scheduled_decode
                || !self.decode.is_empty()
                || !self.running.is_empty()
                || self.prefill.iter().any(|&r| self.owns_cache(r)));
        let mut num_tokens = 0usize;
        let page_size = self.cfg.page_size;
        while attempts > 0 && !self.prefill.is_empty() && budget > 0 && batch.len() < max_seqs {
            attempts -= 1;
            let r = self.prefill.pop_front().unwrap();
            if recovering && resident_work && !self.owns_cache(r) {
                deferred.push(r);
                continue;
            }
            let fresh = self.rq(r).computed == 0 && self.rq(r).page_table.is_empty();
            let counts = (fresh && self.kv.has_prefix())
                .then_some((self.kv.num_allocated_pages, self.kv.num_hit_pages));
            // Claim the recurrent state before the prefix lookup pins pages:
            // both share the arena, and pinned pages can leave no room for it.
            if !self.claim_state(r)? {
                self.defer_prefill(r, fresh, counts, &mut deferred)?;
                continue;
            }
            if self.kv.has_prefix() && self.rq(r).computed == 0 && !self.rq(r).owes_prompt_logprobs() {
                let mut req = self.reqs[r as usize].take().unwrap();
                let res = self.kv.retain_prefix(&mut req);
                if let Ok(found) = res {
                    note_prompt_cache(&mut req, found, page_size);
                }
                self.reqs[r as usize] = Some(req);
                res?;
            } else if fresh && self.kv.has_prefix() {
                note_prompt_cache(self.rq_mut(r), 0, page_size);
            }
            // Checked after the lookup: a hit must not jump past an item
            // whose embedding is still missing.
            let limit = self.rq(r).prefill_limit;
            if limit.is_some_and(|l| l <= self.rq(r).computed) {
                if fresh {
                    self.defer_prefill(r, fresh, counts, &mut deferred)?;
                    self.blocked.pop();
                } else {
                    gated.push(r);
                }
                continue;
            }
            // Media rows the prefill still embeds need their slots first;
            // after the lookup, which may have passed every media item.
            if !self.claim_mm(r)? {
                self.defer_prefill(r, fresh, counts, &mut deferred)?;
                continue;
            }
            let req = self.rq(r);
            let mut avail = req.len() as i64 - req.computed as i64;
            if let Some(l) = limit {
                avail = avail.min(l as i64 - req.computed as i64);
            }
            let new_pages = self.kv.num_free().saturating_sub(reserve_pages);
            let capacity = ((req.page_table.len() + new_pages) * page_size) as i64;
            avail = avail.min((capacity - req.computed as i64).max(0));
            if avail <= 0 {
                self.defer_prefill(r, fresh, counts, &mut deferred)?;
                continue;
            }
            let mut to_compute = avail.min(budget) as usize;
            let ctx = self.rq(r).computed;
            if let Some(stride) = self.kv.snapshot_stride() {
                let end = ctx + to_compute;
                let aligned = end / stride * stride;
                let can_export = self.can_export_in_chunk_snapshot(ctx, stride);
                // One snapshot per row. If the usual checkpoint lies in the
                // private suffix, stop once at the last shared grid point.
                // The next row can still export the deeper checkpoint.
                // Another request may have published the shared snapshot
                // while this request was replaying its earlier chunks.
                let shared = req.shared_prefix_end / stride * stride;
                if shared < aligned
                    && shared.saturating_sub(ctx) >= MIN_SHARED_REPLAY
                    && !self.kv.has_valid_snapshot(req.page_table[shared / page_size - 1])?
                {
                    to_compute = shared - ctx;
                } else if !end.is_multiple_of(stride) && aligned > ctx && !can_export {
                    to_compute = aligned - ctx;
                }
            }
            num_tokens += to_compute;
            budget -= to_compute as i64;
            self.rq_mut(r).to_compute = to_compute;
            {
                let mut req = self.reqs[r as usize].take().unwrap();
                let res = self.kv.grow(&mut req, ctx + to_compute, true);
                self.reqs[r as usize] = Some(req);
                res?;
            }
            resident_work = true;
            let chunk = ctx + to_compute < self.rq(r).prompt_len;
            if chunk {
                self.rq_mut(r).computed += to_compute;
                chunks.push(r);
            }
            let seq_id = self.rq(r).seq_id;
            for u in &mut self.rq_mut(r).media {
                u.new = false;
            }
            batch.push(Row { req: r, seq_id, ctx, qlen: to_compute, chunk, decode: false });
        }
        for &r in deferred.iter().rev() {
            self.prefill.push_front(r);
        }
        for &r in chunks.iter().rev() {
            self.prefill.push_front(r);
        }
        for &r in gated.iter().rev() {
            self.prefill.push_front(r);
        }
        Ok((batch, num_tokens))
    }

    fn can_export_in_chunk_snapshot(&self, ctx: usize, stride: usize) -> bool {
        self.cfg.state.as_ref().is_some_and(|state| {
            let align = state.snapshot_alignment;
            align != 0 && ctx.is_multiple_of(align) && stride.is_multiple_of(align)
        })
    }

    /// Claim the request's recurrent state if it has none.
    fn claim_state(&mut self, r: u32) -> Result<bool> {
        let mut req = self.reqs[r as usize].take().unwrap();
        let res = self.kv.alloc_state(&mut req);
        self.reqs[r as usize] = Some(req);
        res
    }

    /// Hold the media items the request's prefill still embeds.
    fn claim_mm(&mut self, r: u32) -> Result<bool> {
        let mut req = self.reqs[r as usize].take().unwrap();
        let res = self.kv.acquire_media(&mut req);
        self.reqs[r as usize] = Some(req);
        res
    }

    fn release_mm(&mut self, r: u32) -> Result<()> {
        let mut req = self.reqs[r as usize].take().unwrap();
        let res = self.kv.release_media(&mut req);
        self.reqs[r as usize] = Some(req);
        res
    }

    /// Claim media item `idx` of request `seq_id` for an encoder outside
    /// the plans: for an admitted request (filling an item again), or
    /// before its admission. See `KvCache::claim_media`.
    pub fn claim_media(&mut self, seq_id: u64, idx: u32, key: u64, count: usize) -> Result<Option<MediaClaim>> {
        match self.by_seq.get(&seq_id) {
            Some(&r) => {
                let mut req = self.reqs[r as usize].take().unwrap();
                let res = self.kv.claim_media(seq_id, idx, key, count, Some(&mut req));
                self.reqs[r as usize] = Some(req);
                res
            }
            None => self.kv.claim_media(seq_id, idx, key, count, None),
        }
    }

    /// Put back a request that cannot be scheduled now. A request admitted
    /// in this pass gives back everything it claimed, so its prefix stays
    /// evictable.
    fn defer_prefill(
        &mut self,
        r: u32,
        fresh: bool,
        counts: Option<(usize, usize)>,
        deferred: &mut Vec<u32>,
    ) -> Result<()> {
        self.rq_mut(r).to_compute = 0;
        // Items claimed in this pass go back unwritten.
        {
            let mut req = self.reqs[r as usize].take().unwrap();
            let res = self.kv.release_new_media(&mut req);
            self.reqs[r as usize] = Some(req);
            res?;
        }
        if fresh {
            self.free_pages(r)?;
            self.rq_mut(r).preempt();
            if let Some((a, h)) = counts {
                self.kv.num_allocated_pages = a;
                self.kv.num_hit_pages = h;
            }
        }
        deferred.push(r);
        self.blocked.push(r);
        Ok(())
    }

    /// Pop up to `budget` decode rows and allocate their pages. Returns the
    /// rows and the query tokens reserved for each: the verify window when
    /// the batch may speculate, else 1.
    fn schedule_decode_batch(
        &mut self,
        budget: usize,
        token_budget: Option<usize>,
        rn: &mut dyn Runner,
    ) -> Result<(Vec<Row>, usize)> {
        let page_size = self.cfg.page_size;
        let mut lookahead;
        loop {
            let candidates = budget.min(self.decode.len());
            let width = self.cfg.reservation_width(candidates);
            lookahead = if width > 1 { width } else { 0 };
            let needed: usize = self
                .decode
                .iter()
                .take(budget)
                .map(|&r| {
                    let req = self.rq(r);
                    (req.len() + lookahead).div_ceil(page_size).saturating_sub(req.page_table.len())
                })
                .sum();
            if self.kv.num_free() >= needed || self.decode.is_empty() {
                break;
            }
            self.check_preempt(needed, rn)?;
        }
        let mut num = budget.min(self.decode.len());
        if let Some(tb) = token_budget
            && num > 0 {
                num = num.min(tb / self.cfg.reservation_width(num));
            }
        let mut rows = Vec::with_capacity(num);
        for _ in 0..num {
            let Some(r) = self.decode.pop_front() else { break };
            let req = self.rq_mut(r);
            req.to_compute = 1;
            rows.push(Row { req: r, seq_id: req.seq_id, ctx: req.computed, qlen: 1, chunk: false, decode: true });
        }
        for row in &rows {
            let mut req = self.reqs[row.req as usize].take().unwrap();
            let cacheable = !req.spec_pending;
            let res = self.kv.grow(&mut req, row.ctx + 1, cacheable);
            self.reqs[row.req as usize] = Some(req);
            res?;
        }
        if lookahead > 0 {
            // Claim the verify window now: prefill admitted later in this
            // step could otherwise take the pages.
            for row in &rows {
                let mut req = self.reqs[row.req as usize].take().unwrap();
                let len = req.len() + lookahead;
                let res = self.kv.grow(&mut req, len, false);
                self.reqs[row.req as usize] = Some(req);
                res?;
            }
        }
        let width = if lookahead > 0 && !rows.is_empty() { lookahead } else { 1 };
        Ok((rows, width))
    }

    fn fill_chunked_batch(&mut self, batch: &mut Batch, reserve: usize) -> Result<()> {
        debug_assert!(batch.rows.iter().all(|row| row.decode));
        let n = batch.rows.len();
        let width = batch.width.max(self.cfg.reservation_width(n));
        let budget = self.cfg.maxp.min(self.cfg.max_num_batched_tokens)
            .saturating_sub(n * width);
        let (prefill, _) = self.schedule_prefill_batch(
            budget as i64, self.cfg.maxd - n, reserve, n != 0,
        )?;
        batch.rows.extend(prefill);
        batch.prefill_pending = false;
        Ok(())
    }

    fn chunked_prefill(&mut self, rn: &mut dyn Runner) -> Result<Batch> {
        let budget = self.cfg.maxp;
        let reserve = self.decode_reserve_pages();
        let num_decode = self.num_decode_seqs();
        let mut decode_budget = self.balanced_decode_budget(num_decode).min(budget);
        let prefer_prefill = self.cfg.method == ScheduleMethod::SplitPd
            && !self.prefill.is_empty()
            && self.kv.num_free() >= reserve;
        if prefer_prefill {
            decode_budget = 0;
        }
        let (decode, width) = self.schedule_decode_batch(decode_budget, Some(budget), rn)?;
        let prefill_pending = self.cfg.method == ScheduleMethod::ChunkedPrefill
            && self.cfg.world_size == 1
            && self.cfg.collect_lag > 0
            && width > 1
            && self.recovery_ids.is_empty();
        let mut batch = Batch { rows: decode, width, prefill_pending };
        if !prefill_pending {
            self.fill_chunked_batch(&mut batch, reserve)?;
        }
        if prefer_prefill && batch.rows.is_empty() {
            let fallback = self.balanced_decode_budget(num_decode).min(self.cfg.maxp);
            (batch.rows, batch.width) =
                self.schedule_decode_batch(fallback, Some(self.cfg.max_num_batched_tokens), rn)?;
        }
        self.decay_token_ratio();
        Ok(batch)
    }

    fn token_throttling(&mut self, rn: &mut dyn Runner) -> Result<Batch> {
        let reserve = self.decode_reserve_pages();
        let mut prefill_budget = self.cfg.maxp as i64;
        if self.cfg.world_size > 1 {
            let wait_tokens: usize = self
                .prefill
                .iter()
                .map(|&r| self.rq(r).len() - self.rq(r).computed)
                .sum();
            let num_pages = self.kv.num_pages;
            let free_ratio = self.kv.num_free() as f64 / num_pages as f64;
            let reserve_ratio = (reserve as f64 / num_pages.max(1) as f64).min(0.99);
            let ratio = ((free_ratio - reserve_ratio) / (1.0 - reserve_ratio)).max(0.0);
            let scaled = (ratio * self.cfg.maxp as f64).round_ties_even() as i64;
            prefill_budget = scaled.max(self.cfg.minp as i64).min(prefill_budget);
            if self.prefill.len() > 1 {
                let spread = (wait_tokens / self.cfg.iterp.max(1)) as i64;
                prefill_budget = spread.max(self.cfg.minp as i64).min(prefill_budget);
            }
        }
        let (prefill, prefill_tokens) =
            self.schedule_prefill_batch(prefill_budget, self.cfg.maxd, reserve, false)?;
        let num_decode = self.num_decode_seqs();
        let decode_budget = self
            .balanced_decode_budget(num_decode)
            .min(self.cfg.maxd - prefill.len());
        let capacity = self.cfg.max_num_batched_tokens.saturating_sub(prefill_tokens);
        let (mut decode, width) = self.schedule_decode_batch(decode_budget, Some(capacity), rn)?;
        self.decay_token_ratio();
        decode.extend(prefill);
        Ok(Batch { rows: decode, width, prefill_pending: false })
    }

    fn schedule_once(&mut self, rn: &mut dyn Runner) -> Result<()> {
        if !self.recovery_ids.is_empty() {
            let mut live = BTreeSet::new();
            for &r in self.prefill.iter().chain(self.decode.iter()) {
                live.insert(self.rq(r).seq_id);
            }
            for batch in &self.running {
                live.extend(batch.rows.iter().map(|row| row.seq_id));
            }
            self.recovery_ids.retain(|id| live.contains(id));
        }
        if self.decode.len() + self.prefill.len() != 0 && self.running.len() < self.cfg.pp_size {
            self.blocked.clear();
            let preempted_before = self.num_preempted;
            let barrier_epoch = self.barrier_epoch;
            let batch = match self.cfg.method {
                ScheduleMethod::TokenThrottling => self.token_throttling(rn)?,
                _ => self.chunked_prefill(rn)?,
            };
            if batch.rows.is_empty()
                && self.running.is_empty()
                && self.decode.is_empty()
                && !self.blocked.is_empty()
                && self.num_preempted == preempted_before
                && self.barrier_epoch == barrier_epoch
            {
                self.recover_stalled_prefills(rn)?;
            }
            if !batch.rows.is_empty() {
                self.running.push_back(batch);
            }
        }
        Ok(())
    }

    /// Schedule the next step if none is waiting to launch.
    fn build(&mut self, rn: &mut dyn Runner) -> Result<()> {
        if self.running.is_empty() {
            self.schedule_once(rn)?;
            if self.cfg.pp_size <= 1 {
                self.follower_frees.clear();
            }
        }
        Ok(())
    }

    /// Reserve decode pages while prefetching, then fill prefill rows once
    /// the worker has polled incoming requests and is ready to launch.
    fn finalize_prefetched(&mut self) -> Result<()> {
        let Some(batch) = self.running.front_mut() else {
            return Ok(());
        };
        if !std::mem::take(&mut batch.prefill_pending) || self.prefill.is_empty() {
            return Ok(());
        }
        let reserve = self.decode_reserve_pages();
        let mut batch = self.running.pop_front().unwrap();
        self.fill_chunked_batch(&mut batch, reserve)?;
        self.running.push_front(batch);
        Ok(())
    }

    // ---- launch --------------------------------------------------------

    /// The plan for `rows`, whose first `verify` rows check `width - 1`
    /// drafts each.
    fn make_plan(
        &mut self,
        step: u64,
        rows: &[Row],
        verify: usize,
        width: usize,
        chain: bool,
    ) -> Result<BatchPlan> {
        let mut plan = BatchPlan {
            step,
            decode_width: if verify > 0 { width } else { 1 },
            state_width: if self.cfg.table_rows > 0 { self.kv.state_blocks() } else { 0 },
            chain,
            released: std::mem::take(&mut self.released),
            ..Default::default()
        };
        let mut capture = Vec::new();
        let mut read_mm = Vec::new();
        // Per prefill row with media held: the slots of each item.
        let mut reads: Vec<(usize, Vec<Vec<u32>>)> = Vec::new();
        let checkpoint_grid = self.kv.snapshot_stride().filter(|&stride| {
            self.can_export_in_chunk_snapshot(0, stride)
        });
        let alignment = self.cfg.state.as_ref().map_or(0, |s| s.snapshot_alignment);
        for (i, row) in rows.iter().enumerate() {
            let r = row.req;
            let Some(req) = self.reqs[r as usize].as_mut().filter(|q| q.seq_id == row.seq_id) else {
                bail!("step {step} launches released request {}", row.seq_id);
            };
            if req.sent_epoch.is_none() {
                plan.admitted.push((r, req.seq_id));
            }
            if req.sent_epoch != Some(req.epoch) {
                // A new page table (preemption): its device row is rewritten
                // from the first column.
                req.sent_epoch = Some(req.epoch);
                req.table_sent = 0;
            }
            if self.cfg.table_rows > 0 {
                let row = match req.table_row {
                    Some(row) => row,
                    None => {
                        let row = self.take_row(step)?;
                        let req = self.reqs[r as usize].as_mut().unwrap();
                        req.table_row = Some(row);
                        req.table_sent = 0;
                        self.row_owner[row as usize] = Some(r);
                        row
                    }
                };
                self.row_used[row as usize] = step + 1;
                let penalty_row = self.penalty_row(r);
                let req = self.reqs[r as usize].as_mut().unwrap();
                for (col, &page) in req.page_table.iter().enumerate().skip(req.table_sent) {
                    plan.table_row.push(row);
                    plan.table_col.push(col as u32);
                    plan.table_page.push(page);
                }
                req.table_sent = req.page_table.len();
                plan.row.push(row);
                plan.row_pages.push(req.page_table.len() as u32);
                let (t, top_p, k) = req.extras.sampling;
                plan.sampling.push((t.to_bits(), top_p.to_bits(), k));
                plan.penalty.push(req.extras.repetition_penalty.to_bits());
                plan.penalty_row.push(penalty_row);
                plan.mrope_delta.push(req.extras.mrope_delta);
                if plan.state_width > 0 {
                    if req.state.len() != plan.state_width {
                        bail!("step {step} launches request {} without its state", req.seq_id);
                    }
                    plan.row_state.extend_from_slice(&req.state);
                }
            }
            let req = self.reqs[r as usize].as_mut().unwrap();
            // A chunk's progress moved on when it was scheduled; every other
            // row starts from the request's progress at launch, which a
            // speculative step collected since scheduling may have changed.
            let ctx = if row.chunk { row.ctx } else { req.computed };
            let verifying = i < verify;
            let qlen = if verifying { width } else { row.qlen };
            if self.cfg.table_rows > 0 {
                // A verify row's first input is the request's newest token;
                // absent while a launched step's tokens are pending.
                plan.anchor.push(if verifying { req.tokens.get(ctx).copied().unwrap_or(0) } else { 0 });
            }
            let decode = verifying || ctx >= req.prompt_len;
            // A newly imported request has no local last_token yet. Stage
            // its first sample literally, still counting the row as decode.
            let imported = req.launches == 0 && self.pd == Some((r, PdPhase::Decode));
            let device = decode && !imported;
            if decode {
                plan.num_decode += 1;
                if imported {
                    plan.tokens.push(req.tokens[ctx]);
                }
            } else {
                plan.tokens.extend_from_slice(&req.tokens[ctx..ctx + qlen]);
                let end = ctx + qlen;
                // Export the same deepest grid boundary that the split path
                // would have reached in its first forward.
                let end = checkpoint_grid.filter(|_| ctx % alignment == 0)
                    .map_or(end, |stride| end / stride * stride);
                let page_size = self.cfg.page_size;
                if end > ctx && end.is_multiple_of(page_size) && end / page_size <= req.page_table.len() {
                    capture.push((i, req.page_table[end / page_size - 1], end));
                }
            }
            if !decode && req.media.iter().any(|u| u.item.is_some()) {
                let req = self.reqs[r as usize].take().unwrap();
                let (encode, read) = self.kv.media_for_row(&req);
                let finishes = ctx + qlen >= req.prompt_len;
                self.reqs[r as usize] = Some(req);
                plan.mm_alloc.extend(encode.into_iter().map(|(i, slots)| (r, i, slots)));
                reads.push((i, read));
                if finishes {
                    // The prompt is computed by this step, the last to read them.
                    read_mm.push(r);
                }
            }
            let req = self.reqs[r as usize].as_mut().unwrap();
            plan.media_rows += !req.extras.media.is_empty() as usize;
            plan.req.push(r);
            plan.seq.push(req.seq_id);
            plan.ctx.push(ctx as u32);
            plan.qlen.push(qlen as u32);
            plan.device_input.push(device);
            let samples = verifying || ctx + qlen >= req.prompt_len;
            plan.samples.push(samples);
            plan.next.push(if samples { -1 } else { req.tokens[ctx + qlen] });
            plan.logprobs.push(req.extras.logprobs);
            plan.prompt_logprobs.push(if req.owes_prompt_logprobs() { req.extras.prompt_logprobs } else { -1 });
            plan.prev_row.push(-1);
        }
        if self.kv.has_state() {
            plan.snapshot = vec![-1; rows.len()];
            plan.snapshot_end = vec![0; rows.len()];
            // A shared prefix page has one snapshot slot. Give the first
            // capturing row ownership so two GPU rows never write that slot.
            let mut captured_pages = BTreeSet::new();
            for (i, page, end) in capture {
                if captured_pages.contains(&page) {
                    continue;
                }
                if let Some(block) = self.kv.reserve_snapshot(page, end)? {
                    captured_pages.insert(page);
                    plan.snapshot[i] = block as i32;
                    plan.snapshot_end[i] = end as u32;
                    self.captures.push((page, block));
                }
            }
        }
        // Only prefill rows embed anything but their ids.
        if let Some(cfg) = self.mm_rows.as_ref().filter(|_| plan.num_decode < rows.len()) {
            let mut at = 0;
            let views: Vec<RowRef<'_>> = rows.iter().enumerate().map(|(i, row)| {
                let reads = match reads.get(at) {
                    Some((j, read)) if *j == i => {
                        at += 1;
                        Some(read.as_slice())
                    }
                    _ => None,
                };
                RowRef {
                    req: self.reqs[row.req as usize].as_ref().unwrap(),
                    ctx: plan.ctx[i] as usize,
                    qlen: plan.qlen[i] as usize,
                    reads,
                }
            }).collect();
            plan.mm = mm_rows::build(cfg, &views, plan.num_decode, &plan.tokens,
                                     !plan.mm_alloc.is_empty(), self.kv.mm_rows_per_slot());
        }
        // Last: reserving a snapshot may reclaim one, whose reset belongs to
        // this step.
        plan.state_ops = std::mem::take(&mut self.kv.ops);
        // Media slots released so far, by this plan's allocations too (a
        // snapshot may evict a cached item): zeroed before its forward.
        plan.mm_zero = std::mem::take(&mut self.kv.mm_zero);
        // After every allocation of this plan: this forward reads the items,
        // so the slots of any it releases are zeroed by the next plan.
        for r in read_mm {
            self.release_mm(r)?;
        }
        Ok(plan)
    }

    /// A device page-table row for a request of step `step`: a free one, or
    /// the least recently used row no row of this step holds. Its owner
    /// re-sends its pages when it next runs; launched steps read the row
    /// before the rewrite, which follows them on the device.
    fn take_row(&mut self, step: u64) -> Result<u32> {
        if let Some(row) = self.free_rows.pop() {
            return Ok(row);
        }
        let row = (0..self.row_used.len())
            .filter(|&i| self.row_used[i] != step + 1)
            .min_by_key(|&i| self.row_used[i])
            .ok_or_else(|| crate::EngineError(format!("step {step} has more rows than the device page table")))?;
        if let Some(owner) = self.row_owner[row].take()
            && let Some(req) = self.reqs[owner as usize].as_mut() {
                req.table_row = None;
            }
        Ok(row as u32)
    }

    /// Enqueue a plan. Its snapshots hold valid state from then on: anything
    /// that later reads them runs after it.
    fn enqueue(&mut self, plan: &BatchPlan, rn: &mut dyn Runner) -> Result<Vec<(u32, u32)>> {
        rn.launch(plan)?;
        let captures = std::mem::take(&mut self.captures);
        if self.cfg.pp_size > 1 && self.cfg.state.as_ref().is_some_and(|s| s.snapshot_alignment != 0) {
            // Collect waits for token feedback from the final stage. Its
            // forward follows every upstream stage's cache writes.
            return Ok(captures);
        }
        for (page, block) in captures {
            self.kv.publish_snapshot(page, block)?;
        }
        Ok(Vec::new())
    }

    fn next_step(&mut self) -> u64 {
        let step = self.next_step;
        self.next_step += 1;
        step
    }

    /// Launch a one-token step: its sampled tokens become pending output.
    fn launch(&mut self, batch: Batch, rn: &mut dyn Runner) -> Result<()> {
        let step = self.next_step();
        let plan = self.make_plan(step, &batch.rows, 0, 1, false)?;
        let snapshots = self.enqueue(&plan, rn)?;
        self.note_launched(&batch.rows)?;
        let mut deferred = Vec::new();
        for (idx, row) in batch.rows.iter().enumerate() {
            if row.chunk || !self.live(row.req, row.seq_id) {
                continue;
            }
            let pp = self.cfg.pp_size;
            let req = self.rq_mut(row.req);
            req.computed += req.to_compute;
            if !req.computed_prompt() {
                continue;
            }
            let pos = req.len();
            req.pending += 1;
            let launches = req.launches;
            deferred.push(Deferred { idx, req: row.req, seq_id: row.seq_id, pos, width: 1, launches });
            // Stop before build() can prefetch a decode on the source,
            // even if collection of the first sample lags this launch.
            if req.generated() >= req.output_len || self.pd == Some((row.req, PdPhase::Prefill)) {
                continue;
            }
            if pp > 1 {
                self.decode.push_back(row.req);
            } else {
                self.decode.push_front(row.req);
            }
        }
        let release_after = std::mem::take(&mut self.pending_frees);
        self.in_flight.push_back(Launched { step, rows: batch.rows, deferred, release_after, snapshots, cohort: Vec::new() });
        Ok(())
    }

    /// Reserve output slots for a launched speculative step: a verify row
    /// may commit up to `width` tokens, a finished prompt one.
    fn spec_deferred(&mut self, rows: &[Row], verify: usize, width: usize) -> Vec<Deferred> {
        let mut deferred = Vec::new();
        let mut requeue = Vec::new();
        for (idx, row) in rows.iter().enumerate() {
            if row.chunk || !self.live(row.req, row.seq_id) {
                continue;
            }
            let req = self.rq_mut(row.req);
            req.computed += req.to_compute;
            if !req.computed_prompt() {
                continue;
            }
            let slots = if idx < verify { width } else { 1 };
            let pos = req.len();
            req.pending += slots;
            req.computed += slots - 1;
            req.spec_pending = true;
            let launches = req.launches;
            deferred.push(Deferred { idx, req: row.req, seq_id: row.seq_id, pos, width: slots, launches });
            // Every row commits at least one token; a row that this token
            // finishes must not be scheduled past its budget.
            if pos + 1 >= req.raw_prompt_len + req.output_len {
                continue;
            }
            requeue.push(row.req);
        }
        // Keep the batch order, so the next step's rows line up with the
        // device state of this one.
        for &r in requeue.iter().rev() {
            self.decode.push_front(r);
        }
        deferred
    }

    // ---- speculation ---------------------------------------------------

    /// Seq ids of the prefetched step's decode rows if they speculate.
    fn plan_spec(&mut self, rn: &mut dyn Runner) -> Result<Option<Vec<u64>>> {
        if self.cfg.spec_k == 0 {
            return Ok(None);
        }
        let Some(batch) = self.running.front() else {
            return Ok(None);
        };
        let ids: Vec<u64> = batch.rows.iter().take_while(|r| r.decode).map(|r| r.seq_id).collect();
        let n = ids.len();
        // Each row's progress now, which its launch stages unless a
        // speculative step in flight for it lands first.
        let ctx: Vec<usize> = batch.rows[..n]
            .iter()
            .map(|r| {
                self.reqs[r.req as usize]
                    .as_ref()
                    .filter(|q| q.seq_id == r.seq_id)
                    .map_or(r.ctx, |q| q.computed)
            })
            .collect();
        let fits = n > 0
            && batch.width > 1
            && n * batch.width <= self.cfg.max_num_batched_tokens
            && (self.cfg.spec_max_batch == 0 || n <= self.cfg.spec_max_batch)
            // A speculative step reports no logprobs: neither for its verify
            // rows nor for the prompts it prefills alongside them, whose last
            // chunk samples a first token.
            && batch.rows.iter().enumerate().all(|(i, r)| {
                self.reqs[r.req as usize].as_ref().filter(|q| q.seq_id == r.seq_id)
                    .is_none_or(|q| q.extras.logprobs < 0 && (i < n || !q.owes_prompt_logprobs()))
            });
        let reqs: Vec<u32> = batch.rows[..n].iter().map(|r| r.req).collect();
        Ok((fits && rn.speculate(&ids, &reqs, &ctx)?).then_some(ids))
    }

    /// Leading rows of the prefetched step that belong to `ids`.
    /// Resolved top-k of the prefetched step's first `n` rows, as the plan
    /// stages them.
    fn top_ks(&self, n: usize) -> Vec<i32> {
        self.running.front().map_or_else(Vec::new, |b| {
            b.rows[..n]
                .iter()
                .map(|r| {
                    self.reqs[r.req as usize]
                        .as_ref()
                        .filter(|q| q.seq_id == r.seq_id)
                        .map_or(1, |q| q.extras.sampling.2)
                })
                .collect()
        })
    }

    fn verify_rows(&self, ids: &[u64]) -> usize {
        self.running
            .front()
            .map_or(0, |b| b.rows.iter().take_while(|r| ids.contains(&r.seq_id)).count())
    }

    fn run_spec(&mut self, ids: &[u64], rn: &mut dyn Runner) -> Result<()> {
        self.drain(rn)?;
        if self.running.is_empty() {
            return self.build(rn);
        }
        self.refresh_prefetched();
        if self.running.is_empty() {
            self.drain_spec(rn)?;
            return self.build(rn);
        }
        if self.verify_rows(ids) == 0 {
            // Every decode row retired; the prefill rows run as an ordinary
            // step next tick.
            return self.drain_spec(rn);
        }
        self.launch_spec(ids, rn)
    }

    /// Launch the current speculative step, then collect the previous one
    /// while it runs.
    fn launch_spec(&mut self, ids: &[u64], rn: &mut dyn Runner) -> Result<()> {
        let width = 1 + self.cfg.spec_k;
        let mut verify = self.verify_rows(ids);
        let decode_ids: Vec<u64> =
            self.running.front().unwrap().rows[..verify].iter().map(|r| r.seq_id).collect();
        // The successor continues on the device only if every verify row
        // has device state from the step in flight.
        let members = self.spec_flight.front().is_some_and(|prev| {
            self.running.front().unwrap().rows[..verify].iter().all(|r| prev.cohort.contains(&r.req))
        });
        let has_prev = !self.spec_flight.is_empty();
        let chain = has_prev && rn.can_chain(&decode_ids, &self.top_ks(verify))? && members;
        if has_prev && !chain {
            self.drain_spec(rn)?;
            self.refresh_prefetched();
            if self.running.is_empty() {
                return self.build(rn);
            }
            verify = self.verify_rows(&decode_ids);
            if verify == 0 {
                return Ok(());
            }
        }
        let rows = self.running.front().unwrap().rows.clone();
        let step = self.next_step();
        let mut plan = self.make_plan(step, &rows, verify, width, chain)?;
        if chain {
            // Each verify row's row in the device state of the step in flight.
            let prev = &self.spec_flight.front().unwrap().cohort;
            for (i, row) in rows[..verify].iter().enumerate() {
                plan.prev_row[i] = prev.iter().position(|&r| r == row.req).unwrap() as i32;
            }
        }
        let cohort: Vec<u32> = (0..rows.len())
            .filter(|&i| i < verify || plan.samples[i])
            .map(|i| plan.req[i])
            .collect();
        self.spec_stats.0 += 1;
        let snapshots = self.enqueue(&plan, rn)?;
        self.note_launched(&rows)?;
        let mut release_after = std::mem::take(&mut self.pending_frees);
        if chain {
            let prev = self.spec_flight.pop_front().unwrap();
            self.collect_spec(prev, Some(&mut release_after), rn)?;
        }
        let batch = self.running.pop_front().unwrap();
        let deferred = self.spec_deferred(&batch.rows, verify, width);
        debug_assert!(snapshots.is_empty(), "pipelines do not speculate");
        self.spec_flight.push_back(Launched { step, rows: batch.rows, deferred, release_after, snapshots, cohort });
        self.build(rn)
    }

    // ---- the worker tick -----------------------------------------------

    /// One iteration: apply aborts, launch the prefetched step, collect the
    /// steps beyond the collect lag, and schedule the next step.
    pub fn tick(&mut self, rn: &mut dyn Runner) -> Result<()> {
        self.check_aborts(rn)?;
        if self.running.is_empty() {
            self.build(rn)?;
        }
        self.finalize_prefetched()?;
        let mut spec = self.plan_spec(rn)?;
        if !self.spec_flight.is_empty() && spec.is_none() {
            // Leaving speculation: one-token inputs are host-derived, so the
            // in-flight window must land first.
            let start = std::time::Instant::now();
            self.drain_spec(rn)?;
            self.spec_stats.1 += 1;
            self.spec_stats.2 += start.elapsed().as_micros() as u64;
            self.refresh_prefetched();
            if self.running.is_empty() {
                return self.build(rn);
            }
            spec = self.plan_spec(rn)?;
        }
        if let Some(ids) = spec {
            return self.run_spec(&ids, rn);
        }
        match self.running.pop_front() {
            Some(batch) => {
                self.launch(batch, rn)?;
                while self.in_flight.len() > self.cfg.collect_lag {
                    self.collect(rn)?;
                }
            }
            None => self.drain(rn)?,
        }
        self.build(rn)
    }
}

#[cfg(test)]
mod tests {
    use super::SpecAccept;

    #[test]
    fn spec_accept_counts_drafts_and_positions() {
        let mut a = SpecAccept::default();
        // k = 3: one row accepts 2 drafts (+ bonus), one none, one all.
        a.note(4, 3);
        a.note(4, 1);
        a.note(4, 4);
        assert_eq!(a, SpecAccept { drafts: 3, accepted: 5, per_pos: vec![2, 2, 1] });
    }
}
