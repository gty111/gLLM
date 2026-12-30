//! Turning a batch into a [`BatchPlan`] and handing it to the runner.

use std::collections::BTreeSet;

use super::handoff::PdPhase;
use super::{Batch, Core, Deferred, Launched, Row, Runner};
use crate::mm_rows::{self, RowRef};
use crate::plan::{BatchPlan, StateOp};
use crate::{bail, Result};

impl Core {
    /// The plan for `rows`, whose first `verify` rows check `width - 1`
    /// drafts each.
    pub(super) fn make_plan(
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
            state_width: if self.cfg.table_rows > 0 { self.kv.state_width() } else { 0 },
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
        let pd = self.pd;
        let ahead = self.cfg.drafts_ahead();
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
            // A verify resumes from the tokens its request's window holds;
            // any other row from the state block, which must have them.
            let accepted = std::mem::take(&mut req.window_tokens);
            plan.accepted.push(if verifying { accepted } else { 0 });
            if let (false, 1.., &[state, window]) = (verifying, accepted, &req.state[..]) {
                self.kv.ops.push(StateOp::Commit { state, window, accepted });
            }
            let decode = verifying || ctx >= req.prompt_len;
            // The device has no last token of a newly imported request.
            // Stage its first sample literally, still as a decode row.
            let imported = req.launches == 0 && pd == Some((r, PdPhase::Decode));
            // A pipeline that drafts ahead has every newest token.
            let device = decode && !imported && !ahead;
            if decode {
                plan.num_decode += 1;
                if verifying && ahead {
                    plan.drafts.append(&mut req.drafts);
                } else if !device && !verifying {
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
                let req = self.reqs[rows[i].req as usize].as_mut().unwrap();
                if let Some(block) = self.kv.reserve_snapshot(page, end, &mut req.last_snapshot)? {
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
            // Decode rows with host-known inputs hold the first tokens.
            let prompts: usize = views[plan.num_decode..].iter().map(|v| v.qlen).sum();
            let tokens = &plan.tokens[plan.tokens.len() - prompts..];
            plan.mm = mm_rows::build(cfg, &views, plan.num_decode, tokens,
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
    pub(super) fn enqueue(&mut self, plan: &BatchPlan, rn: &mut dyn Runner) -> Result<Vec<(u32, u32)>> {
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

    pub(super) fn next_step(&mut self) -> u64 {
        let step = self.next_step;
        self.next_step += 1;
        step
    }

    /// Launch a one-token step: its sampled tokens become pending output.
    pub(super) fn launch(&mut self, batch: Batch, rn: &mut dyn Runner) -> Result<()> {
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
            let source = self.pd == Some((row.req, PdPhase::Prefill));
            let req = self.rq_mut(row.req);
            req.computed += req.to_compute;
            if !req.computed_prompt() {
                continue;
            }
            let pos = req.len();
            req.pending += 1;
            let launches = req.launches;
            deferred.push(Deferred { idx, req: row.req, seq_id: row.seq_id, pos, width: 1, launches });
            // A handoff's source stops before build() can prefetch a decode,
            // even if collecting the first sample lags this launch.
            if req.generated() >= req.output_len || source {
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
    pub(super) fn spec_deferred(&mut self, rows: &[Row], verify: usize, width: usize) -> Vec<Deferred> {
        let mut deferred = Vec::new();
        let mut requeue = Vec::new();
        let ahead = self.cfg.drafts_ahead();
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
            // finishes must not be scheduled past its budget. A pipeline
            // queues the row again when it collects the step.
            if ahead || pos + 1 >= req.raw_prompt_len + req.output_len {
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
}
