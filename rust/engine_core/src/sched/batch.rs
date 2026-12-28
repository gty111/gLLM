//! Choosing the rows of the next step.

use std::collections::BTreeSet;

use super::{Batch, Core, Row, Runner};
use crate::Result;
use crate::config::ScheduleMethod;
use crate::kv::MediaClaim;
use crate::request::Request;

// Don't add a forward to save less than one default snapshot interval
// of replay on a later request. The actual checkpoint grid is unchanged.
const MIN_SHARED_REPLAY: usize = 256;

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
            self.grow_for_drafts(r, ctx + to_compute)?;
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

    pub(super) fn can_export_in_chunk_snapshot(&self, ctx: usize, stride: usize) -> bool {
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

    pub(super) fn release_mm(&mut self, r: u32) -> Result<()> {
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
        let max_len = self.cfg.max_len;
        // The pages a row of `len` tokens takes with `ahead` more behind it.
        let reach = |len: usize, ahead: usize| match max_len {
            0 => len + ahead,
            max => (len + ahead).min(max.max(len)),
        };
        loop {
            let candidates = budget.min(self.decode.len());
            let width = self.cfg.reservation_width(candidates);
            lookahead = if width > 1 { self.verify_reach(width) } else { 0 };
            let needed: usize = self
                .decode
                .iter()
                .take(budget)
                .map(|&r| {
                    let req = self.rq(r);
                    reach(req.len(), lookahead).div_ceil(page_size).saturating_sub(req.page_table.len())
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
                let len = reach(req.len(), lookahead);
                let res = self.kv.grow(&mut req, len, false);
                self.reqs[row.req as usize] = Some(req);
                res?;
            }
        }
        let width = if lookahead > 0 && !rows.is_empty() { 1 + self.cfg.spec_k } else { 1 };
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
                // A launched step of a pipeline returns its rows first.
                && (!self.cfg.drafts_ahead() || self.spec_flight.is_empty())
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
    pub(super) fn build(&mut self, rn: &mut dyn Runner) -> Result<()> {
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
    pub(super) fn finalize_prefetched(&mut self) -> Result<()> {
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
}
