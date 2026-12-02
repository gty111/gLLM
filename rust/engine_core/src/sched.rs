//! Admission, chunked prefill, decode, preemption and retirement.
//!
//! Decisions match the Python `Scheduler` / `OverlapScheduler` and the
//! overlap worker's retirement rules step for step, so the two can be
//! compared on the same request stream.

use crate::config::{Config, ScheduleMethod};
use crate::kv::KvCache;
use crate::plan::{BatchPlan, Output};
use crate::request::Request;
use crate::{bail, Result};
use std::collections::{BTreeSet, HashMap, VecDeque};

/// One row of a scheduled step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    pub req: u32,
    /// Cached tokens before this step.
    pub ctx: usize,
    /// Query tokens this step.
    pub qlen: usize,
    /// A prefill chunk that does not finish the prompt. Its progress is
    /// applied when it is scheduled so the next chunk can follow at once.
    pub chunk: bool,
}

/// An output token reserved at launch, filled at completion.
#[derive(Debug, Clone, Copy)]
struct Deferred {
    idx: usize,
    req: u32,
    seq_id: u64,
    pos: usize,
}

#[derive(Debug)]
struct Launched {
    step: u64,
    rows: Vec<Row>,
    deferred: Vec<Deferred>,
    /// Retired requests whose pages a step launched before their retirement
    /// may still read; released when this step completes.
    release_after: Vec<u32>,
}

/// Supplies the sampled tokens of the given launched steps, oldest first,
/// waiting for them if needed. One inner vector per step, one token per row.
pub type Drain<'a> = dyn FnMut(&[u64]) -> Result<Vec<Vec<i32>>> + 'a;

const STALL_ERROR: &str = "Insufficient cache capacity for a single request even without \
concurrent cache owners; reduce input/output length or increase cache capacity.";

pub struct Core {
    cfg: Config,
    pub kv: KvCache,
    reqs: Vec<Option<Request>>,
    free_slots: Vec<u32>,
    by_seq: HashMap<u64, u32>,

    prefill: VecDeque<u32>,
    decode: VecDeque<u32>,
    /// Scheduled but not launched. With overlap this is the prefetched step.
    running: VecDeque<Vec<Row>>,

    new_token_ratio: f64,
    min_reserve_pages: usize,
    decode_jitter: usize,
    abort_ids: BTreeSet<u64>,
    pending_errors: Vec<(u64, String)>,
    blocked: Vec<u32>,
    recovery_ids: BTreeSet<u64>,
    pub num_preempted: usize,
    barrier_epoch: u64,
    follower_frees: Vec<u64>,

    in_flight: VecDeque<Launched>,
    pending_frees: Vec<u32>,
    next_step: u64,
    released: Vec<u32>,
    outbox: Vec<Output>,
}

const NEW_TOKEN_RATIO_STEP: f64 = 0.05;
const NEW_TOKEN_RATIO_DECAY: f64 = 0.002;

impl Core {
    pub fn new(cfg: Config) -> Result<Self> {
        let kv = KvCache::new(cfg.num_pages, cfg.page_size, cfg.prefix_cache)?;
        Ok(Self {
            new_token_ratio: cfg.init_new_token_ratio,
            min_reserve_pages: cfg.pp_size.max(1),
            cfg,
            kv,
            reqs: Vec::new(),
            free_slots: Vec::new(),
            by_seq: HashMap::new(),
            prefill: VecDeque::new(),
            decode: VecDeque::new(),
            running: VecDeque::new(),
            decode_jitter: 0,
            abort_ids: BTreeSet::new(),
            pending_errors: Vec::new(),
            blocked: Vec::new(),
            recovery_ids: BTreeSet::new(),
            num_preempted: 0,
            barrier_epoch: 0,
            follower_frees: Vec::new(),
            in_flight: VecDeque::new(),
            pending_frees: Vec::new(),
            next_step: 0,
            released: Vec::new(),
            outbox: Vec::new(),
        })
    }

    // ---- request table -------------------------------------------------

    fn rq(&self, r: u32) -> &Request {
        self.reqs[r as usize].as_ref().expect("live request slot")
    }

    fn rq_mut(&mut self, r: u32) -> &mut Request {
        self.reqs[r as usize].as_mut().expect("live request slot")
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
    ) -> Result<()> {
        if self.by_seq.contains_key(&seq_id) {
            bail!("request {seq_id} is already admitted");
        }
        if tokens.is_empty() {
            bail!("request {seq_id} has an empty prompt");
        }
        let req = Request::new(seq_id, tokens, finish_tokens, output_len, ignore_eos);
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
        self.prefill.push_back(r);
        Ok(())
    }

    pub fn add_aborts(&mut self, ids: impl IntoIterator<Item = u64>) {
        self.abort_ids.extend(ids);
    }

    pub fn take_outputs(&mut self) -> Vec<Output> {
        std::mem::take(&mut self.outbox)
    }

    pub fn num_in_flight(&self) -> usize {
        self.in_flight.len()
    }

    pub fn in_flight_steps(&self) -> Vec<u64> {
        self.in_flight.iter().map(|l| l.step).collect()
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

    /// Release a request's pages. A retired request also gives up its slot.
    fn free_pages(&mut self, r: u32) -> Result<()> {
        let pages = self.rq(r).page_table.clone();
        self.kv.free(&pages)?;
        if self.rq(r).retired {
            let req = self.reqs[r as usize].take().unwrap();
            self.by_seq.remove(&req.seq_id);
            self.free_slots.push(r);
            // The runner only knows slots a plan has admitted.
            if req.sent_epoch.is_some() {
                self.released.push(r);
            }
        }
        Ok(())
    }

    fn owns_cache(&self, r: u32) -> bool {
        !self.rq(r).page_table.is_empty()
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

    /// Stop scheduling `r` and report it finished. With `defer`, its pages
    /// wait for the next launched step to complete.
    fn retire(&mut self, r: u32, out: &mut Output, defer: bool) -> Result<()> {
        let seq_id = self.rq(r).seq_id;
        out.free_ids.push(seq_id);
        self.follower_frees.push(seq_id);
        self.rq_mut(r).retired = true;
        Self::remove_from(&mut self.decode, r);
        if defer {
            self.pending_frees.push(r);
        } else {
            self.free_pages(r)?;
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
            for row in batch {
                if seen.insert(self.rq(row.req).seq_id) && !row.chunk {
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
        self.decode.len() + self.running.iter().map(|b| b.len()).sum::<usize>()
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

    // ---- retirement of launched steps ----------------------------------

    /// Complete every launched step, then release deferred frees.
    pub fn drain(&mut self, drain: &mut Drain<'_>) -> Result<()> {
        if !self.in_flight.is_empty() {
            let steps = self.in_flight_steps();
            let tokens = drain(&steps)?;
            if tokens.len() != steps.len() {
                bail!("drain returned {} steps for {}", tokens.len(), steps.len());
            }
            for (step, toks) in steps.into_iter().zip(tokens) {
                self.complete(step, &toks)?;
            }
        }
        for r in std::mem::take(&mut self.pending_frees) {
            self.free_pages(r)?;
        }
        Ok(())
    }

    /// Retire launched readers before cache pressure resets a request.
    fn barrier(&mut self, drain: &mut Drain<'_>) -> Result<bool> {
        let changed = !self.in_flight.is_empty() || !self.pending_frees.is_empty();
        self.drain(drain)?;
        Ok(changed)
    }

    /// Accept the sampled tokens of the oldest launched step.
    pub fn complete(&mut self, step: u64, tokens: &[i32]) -> Result<()> {
        let Some(front) = self.in_flight.front() else {
            bail!("completion for step {step} with nothing in flight");
        };
        if front.step != step {
            bail!("completion for step {step}, oldest in flight is {}", front.step);
        }
        let launched = self.in_flight.pop_front().unwrap();
        if tokens.len() < launched.rows.len() {
            bail!("step {step} completed {} of {} rows", tokens.len(), launched.rows.len());
        }
        for r in launched.release_after {
            self.free_pages(r)?;
        }
        let mut out = Output::default();
        for d in launched.deferred {
            if self.by_seq.get(&d.seq_id) != Some(&d.req) || self.rq(d.req).retired {
                continue;
            }
            let tok = tokens[d.idx];
            let mut req = self.reqs[d.req as usize].take().unwrap();
            if req.pending == 0 || d.pos != req.tokens.len() {
                let seq_id = req.seq_id;
                self.reqs[d.req as usize] = Some(req);
                bail!("request {seq_id} completed out of order");
            }
            req.tokens.push(tok);
            req.pending -= 1;
            let res = self.kv.register_boundary(&mut req, d.pos);
            let seq_id = req.seq_id;
            let computed_prompt = req.computed_prompt();
            let eos = !req.ignore_eos && req.finish_tokens.contains(&tok);
            let at_max = d.pos + 1 - req.raw_prompt_len >= req.output_len;
            self.reqs[d.req as usize] = Some(req);
            res?;
            if computed_prompt {
                out.seq_ids.push(seq_id);
                out.tokens.push(tok);
                if eos || at_max {
                    self.retire(d.req, &mut out, true)?;
                }
            }
        }
        if !out.is_empty() {
            self.outbox.push(out);
        }
        Ok(())
    }

    // ---- cancellation --------------------------------------------------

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
                    self.retire(r, out, false)?;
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
    pub fn check_aborts(&mut self, drain: &mut Drain<'_>) -> Result<()> {
        if self.abort_ids.is_empty() {
            return self.scheduler_check_aborts();
        }
        let mut owners: Vec<u64> = Vec::new();
        let push = |owners: &mut Vec<u64>, id: u64| {
            if !owners.contains(&id) {
                owners.push(id);
            }
        };
        for &r in &self.pending_frees {
            push(&mut owners, self.rq(r).seq_id);
        }
        for batch in &self.running {
            for row in batch {
                push(&mut owners, self.rq(row.req).seq_id);
            }
        }
        for l in &self.in_flight {
            for row in &l.rows {
                if let Some(req) = self.reqs[row.req as usize].as_ref() {
                    push(&mut owners, req.seq_id);
                }
            }
        }
        let settle = owners.iter().any(|id| self.abort_ids.contains(id));
        if settle {
            self.drain(drain)?;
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

    /// Drop rows of requests retired after the prefetched step was built.
    fn refresh_prefetched(&mut self) {
        let Some(batch) = self.running.back() else {
            return;
        };
        let kept: Vec<Row> = batch
            .iter()
            .copied()
            .filter(|row| self.reqs[row.req as usize].as_ref().is_some_and(|q| !q.retired))
            .collect();
        if kept.is_empty() {
            self.running.pop_back();
        } else {
            *self.running.back_mut().unwrap() = kept;
        }
    }

    // ---- preemption and stall recovery ---------------------------------

    /// Free decode requests (largest first) until `needed` pages are free.
    /// Returns true when a barrier retired launched work instead, in which
    /// case the caller recomputes its demand.
    fn check_preempt(&mut self, needed: usize, drain: &mut Drain<'_>) -> Result<bool> {
        if self.kv.num_free() >= needed || self.decode.is_empty() {
            return Ok(false);
        }
        if self.barrier(drain)? {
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

    fn recover_stalled_prefills(&mut self, drain: &mut Drain<'_>) -> Result<()> {
        if self.barrier(drain)? {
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
            if self.kv.has_prefix() && self.rq(r).computed == 0 {
                let mut req = self.reqs[r as usize].take().unwrap();
                let res = self.kv.retain_prefix(&mut req);
                self.reqs[r as usize] = Some(req);
                res?;
            }
            let req = self.rq(r);
            let mut avail = req.len() as i64 - req.computed as i64;
            let new_pages = self.kv.num_free().saturating_sub(reserve_pages);
            let capacity = ((req.page_table.len() + new_pages) * page_size) as i64;
            avail = avail.min((capacity - req.computed as i64).max(0));
            if avail <= 0 {
                self.rq_mut(r).to_compute = 0;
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
                continue;
            }
            let to_compute = avail.min(budget) as usize;
            num_tokens += to_compute;
            budget -= to_compute as i64;
            let ctx = self.rq(r).computed;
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
            batch.push(Row { req: r, ctx, qlen: to_compute, chunk });
        }
        for &r in deferred.iter().rev() {
            self.prefill.push_front(r);
        }
        for &r in chunks.iter().rev() {
            self.prefill.push_front(r);
        }
        Ok((batch, num_tokens))
    }

    fn schedule_decode_batch(
        &mut self,
        budget: usize,
        token_budget: Option<usize>,
        drain: &mut Drain<'_>,
    ) -> Result<Vec<Row>> {
        let page_size = self.cfg.page_size;
        loop {
            let needed: usize = self
                .decode
                .iter()
                .take(budget)
                .map(|&r| {
                    let req = self.rq(r);
                    req.len().div_ceil(page_size).saturating_sub(req.page_table.len())
                })
                .sum();
            if self.kv.num_free() >= needed || self.decode.is_empty() {
                break;
            }
            self.check_preempt(needed, drain)?;
        }
        let mut num = budget.min(self.decode.len());
        if let Some(tb) = token_budget {
            if num > 0 {
                num = num.min(tb);
            }
        }
        let mut rows = Vec::with_capacity(num);
        for _ in 0..num {
            let Some(r) = self.decode.pop_front() else { break };
            self.rq_mut(r).to_compute = 1;
            rows.push(Row { req: r, ctx: self.rq(r).computed, qlen: 1, chunk: false });
        }
        for row in &rows {
            let mut req = self.reqs[row.req as usize].take().unwrap();
            let res = self.kv.grow(&mut req, row.ctx + 1, true);
            self.reqs[row.req as usize] = Some(req);
            res?;
        }
        Ok(rows)
    }

    fn chunked_prefill(&mut self, drain: &mut Drain<'_>) -> Result<Vec<Row>> {
        let mut budget = self.cfg.maxp;
        let reserve = self.decode_reserve_pages();
        let num_decode = self.num_decode_seqs();
        let mut decode_budget = self.balanced_decode_budget(num_decode).min(budget);
        let prefer_prefill = self.cfg.method == ScheduleMethod::SplitPd
            && !self.prefill.is_empty()
            && self.kv.num_free() >= reserve;
        if prefer_prefill {
            decode_budget = 0;
        }
        let mut decode = self.schedule_decode_batch(decode_budget, Some(budget), drain)?;
        budget -= decode.len();
        let row_budget = self.cfg.maxd - decode.len();
        let (prefill, _) =
            self.schedule_prefill_batch(budget as i64, row_budget, reserve, !decode.is_empty())?;
        if prefer_prefill && prefill.is_empty() && decode.is_empty() {
            let fallback = self.balanced_decode_budget(num_decode).min(self.cfg.maxp);
            decode = self.schedule_decode_batch(fallback, Some(self.cfg.max_num_batched_tokens), drain)?;
        }
        self.decay_token_ratio();
        decode.extend(prefill);
        Ok(decode)
    }

    fn token_throttling(&mut self, drain: &mut Drain<'_>) -> Result<Vec<Row>> {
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
        let mut decode = self.schedule_decode_batch(decode_budget, Some(capacity), drain)?;
        self.decay_token_ratio();
        decode.extend(prefill);
        Ok(decode)
    }

    fn schedule_once(&mut self, drain: &mut Drain<'_>) -> Result<Vec<Row>> {
        if !self.recovery_ids.is_empty() {
            let mut live = BTreeSet::new();
            for &r in self.prefill.iter().chain(self.decode.iter()) {
                live.insert(self.rq(r).seq_id);
            }
            for batch in &self.running {
                for row in batch {
                    live.insert(self.rq(row.req).seq_id);
                }
            }
            self.recovery_ids.retain(|id| live.contains(id));
        }
        if self.decode.len() + self.prefill.len() != 0 && self.running.len() < self.cfg.pp_size {
            self.blocked.clear();
            let preempted_before = self.num_preempted;
            let barrier_epoch = self.barrier_epoch;
            let batch = match self.cfg.method {
                ScheduleMethod::TokenThrottling => self.token_throttling(drain)?,
                _ => self.chunked_prefill(drain)?,
            };
            if batch.is_empty()
                && self.running.is_empty()
                && self.decode.is_empty()
                && !self.blocked.is_empty()
                && self.num_preempted == preempted_before
                && self.barrier_epoch == barrier_epoch
            {
                self.recover_stalled_prefills(drain)?;
            }
            if !batch.is_empty() {
                self.running.push_back(batch.clone());
                return Ok(batch);
            }
        }
        Ok(Vec::new())
    }

    /// Schedule the next step if none is waiting to launch. Returns whether
    /// a step is ready.
    pub fn build(&mut self, drain: &mut Drain<'_>) -> Result<bool> {
        if self.running.is_empty() {
            self.schedule_once(drain)?;
            if self.cfg.pp_size <= 1 {
                self.follower_frees.clear();
            }
        }
        Ok(!self.running.is_empty())
    }

    // ---- launch --------------------------------------------------------

    fn make_plan(&mut self, step: u64, rows: &[Row]) -> BatchPlan {
        let mut plan = BatchPlan { step, released: std::mem::take(&mut self.released), ..Default::default() };
        for row in rows {
            let r = row.req;
            let req = self.reqs[r as usize].as_mut().expect("live request slot");
            if req.sent_epoch.is_none() {
                plan.admitted.push((r, req.seq_id));
            }
            if req.sent_epoch != Some(req.epoch) {
                if req.sent_epoch.is_some() {
                    plan.page_reset.push(r);
                }
                req.sent_epoch = Some(req.epoch);
                req.sent_pages = 0;
            }
            if req.page_table.len() > req.sent_pages {
                let new = &req.page_table[req.sent_pages..];
                plan.page_req.push(r);
                plan.page_offset.push(req.sent_pages as u32);
                plan.page_count.push(new.len() as u32);
                plan.pages.extend_from_slice(new);
                req.sent_pages = req.page_table.len();
            }
            let decode = row.ctx >= req.prompt_len;
            if decode {
                plan.num_decode += 1;
            } else {
                plan.tokens.extend_from_slice(&req.tokens[row.ctx..row.ctx + row.qlen]);
            }
            plan.req.push(r);
            plan.ctx.push(row.ctx as u32);
            plan.qlen.push(row.qlen as u32);
            plan.device_input.push(decode);
            plan.samples.push(row.ctx + row.qlen >= req.prompt_len);
        }
        plan
    }

    /// Launch the prefetched step: its sampled tokens become pending output.
    pub fn launch(&mut self) -> Result<Option<BatchPlan>> {
        let Some(rows) = self.running.pop_front() else {
            return Ok(None);
        };
        let step = self.next_step;
        self.next_step += 1;
        let plan = self.make_plan(step, &rows);
        let mut deferred = Vec::new();
        for (idx, row) in rows.iter().enumerate() {
            if row.chunk {
                continue;
            }
            let pp = self.cfg.pp_size;
            let req = self.rq_mut(row.req);
            if req.retired {
                continue;
            }
            req.computed += req.to_compute;
            if !req.computed_prompt() {
                continue;
            }
            let pos = req.len();
            req.pending += 1;
            deferred.push(Deferred { idx, req: row.req, seq_id: req.seq_id, pos });
            if req.generated() >= req.output_len {
                continue;
            }
            if pp > 1 {
                self.decode.push_back(row.req);
            } else {
                self.decode.push_front(row.req);
            }
        }
        let release_after = std::mem::take(&mut self.pending_frees);
        self.in_flight.push_back(Launched { step, rows, deferred, release_after });
        Ok(Some(plan))
    }
}
