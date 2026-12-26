//! The request table: adding requests, what the worker asks about them, and
//! giving back everything one owns.

use std::collections::VecDeque;

use gllm_protocol::{LogprobRow, Output, PromptLogprob};

use super::{Core, Release};
use crate::mm_rows::{self, MmRowsConfig};
use crate::plan::Collected;
use crate::request::{Extras, Request};
use crate::{bail, Result};

impl Core {
    pub(super) fn rq(&self, r: u32) -> &Request {
        self.reqs[r as usize].as_ref().expect("live request slot")
    }

    pub(super) fn rq_mut(&mut self, r: u32) -> &mut Request {
        self.reqs[r as usize].as_mut().expect("live request slot")
    }

    /// Whether slot `r` still holds the unretired request `seq_id`.
    pub(super) fn live(&self, r: u32, seq_id: u64) -> bool {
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
    pub(super) fn insert_request(&mut self, req: Request) -> u32 {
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

    /// Register the group of slots for encoded media (see
    /// [`crate::kv::KvCache::register_mm`]).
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

    /// How the runner embeds media, if the model takes any.
    pub fn mm_rows(&self) -> Option<&MmRowsConfig> {
        self.mm_rows.as_ref()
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
    pub(super) fn take_extras(req: &mut Request, got: &mut Collected, idx: usize) -> (Option<LogprobRow>, Option<Vec<PromptLogprob>>) {
        let (logprobs, mut prompt) = got.take_extras(idx);
        if prompt.is_some() {
            if req.prompt_logprobs_sent {
                prompt = None;
            }
            req.prompt_logprobs_sent = true;
        }
        (logprobs, prompt)
    }

    pub(super) fn penalty_row(&mut self, r: u32) -> u32 {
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
    pub(super) fn free_pages(&mut self, r: u32) -> Result<()> {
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

    pub(super) fn owns_cache(&self, r: u32) -> bool {
        !self.rq(r).page_table.is_empty() || !self.rq(r).state.is_empty()
    }

    pub(super) fn remove_from(queue: &mut VecDeque<u32>, r: u32) -> bool {
        match queue.iter().position(|&x| x == r) {
            Some(i) => {
                queue.remove(i);
                true
            }
            None => false,
        }
    }

    /// Stop scheduling `r` and report it finished.
    pub(super) fn retire(&mut self, r: u32, out: &mut Output, release: Release<'_>) -> Result<()> {
        let seq_id = self.rq(r).seq_id;
        out.finished.push(seq_id);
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
}
