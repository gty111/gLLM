//! Speculation across pipeline stages.
//!
//! The draft head sits on the last stage and the first stage starts each
//! forward, so a verify step needs its drafts on the host before it launches.
//! The last stage therefore drafts right after it samples: every step returns
//! each sampled row's committed tokens with drafts of the tokens after them.
//! A request launches again only once its last step was collected. The running
//! requests are split into [`Config::cohorts`] steps in flight to keep every
//! stage busy meanwhile.
//!
//! [`Config::cohorts`]: crate::config::Config::cohorts

use super::{Batch, Core, Launched, Row, Runner};
use crate::Result;

impl Core {
    /// One iteration of a pipeline that speculates, after the aborts.
    pub(super) fn tick_pipeline(&mut self, rn: &mut dyn Runner) -> Result<()> {
        if self.spec_flight.len() >= self.cfg.cohorts() {
            self.collect_oldest(rn)?;
        }
        self.build(rn)?;
        if let Some(batch) = self.running.pop_front() {
            return self.launch_pipeline(batch, rn);
        }
        if self.spec_flight.is_empty() {
            // Nothing runs: release what waited for a launched step.
            return self.drain(rn);
        }
        self.collect_oldest(rn)
    }

    fn collect_oldest(&mut self, rn: &mut dyn Runner) -> Result<()> {
        match self.spec_flight.pop_front() {
            Some(launched) => self.collect_spec(launched, None, rn),
            None => Ok(()),
        }
    }

    /// Leading decode rows that verify drafts in this step: all or none,
    /// since a step has one decode width.
    fn verifying(&self, batch: &Batch) -> usize {
        let n = batch.rows.iter().take_while(|r| r.decode).count();
        let width = 1 + self.cfg.spec_k;
        let ready = |row: &Row| {
            let req = self.rq(row.req);
            req.drafts.len() == self.cfg.spec_k
                && req.page_table.len() * self.cfg.page_size >= req.computed + width
                && self.fits_len(req.computed + 1 + width)
        };
        // A speculative step reports no logprobs, neither for its verify rows
        // nor for the prompts beside them.
        let quiet = |(i, row): (usize, &Row)| {
            let req = self.rq(row.req);
            req.extras.logprobs < 0 && (i < n || !req.owes_prompt_logprobs())
        };
        let fits = batch.width > 1 && batch.rows[..n].iter().all(ready)
            && batch.rows.iter().enumerate().all(quiet);
        if fits { n } else { 0 }
    }

    fn launch_pipeline(&mut self, batch: Batch, rn: &mut dyn Runner) -> Result<()> {
        let verify = self.verifying(&batch);
        let width = if verify > 0 { 1 + self.cfg.spec_k } else { 1 };
        let step = self.next_step();
        let plan = self.make_plan(step, &batch.rows, verify, width, false)?;
        self.spec_stats.0 += (verify > 0) as u64;
        let snapshots = self.enqueue(&plan, rn)?;
        self.note_launched(&batch.rows)?;
        let deferred = self.spec_deferred(&batch.rows, verify, width);
        let release_after = std::mem::take(&mut self.pending_frees);
        self.spec_flight.push_back(Launched {
            step, rows: batch.rows, deferred, release_after, snapshots, cohort: Vec::new(),
        });
        Ok(())
    }

    /// Pages for the drafts after a prompt that this step completes, if they
    /// are free: without them the last stage drafts nothing for the row, and
    /// its next step is an ordinary one.
    pub(super) fn grow_for_drafts(&mut self, r: u32, end: usize) -> Result<()> {
        let want = end + self.cfg.spec_k;
        let req = self.rq(r);
        let pages = want.div_ceil(self.cfg.page_size).saturating_sub(req.page_table.len());
        if !self.cfg.drafts_ahead() || end < req.prompt_len || !self.fits_len(want)
            || pages > self.kv.num_free()
        {
            return Ok(());
        }
        let mut req = self.reqs[r as usize].take().unwrap();
        let res = self.kv.grow(&mut req, want, false);
        self.reqs[r as usize] = Some(req);
        res
    }

    /// Tokens past a decode row's committed ones that its step writes when
    /// it verifies: the window and, in a pipeline, the drafts that follow it.
    pub(super) fn verify_reach(&self, width: usize) -> usize {
        width + if self.cfg.drafts_ahead() { self.cfg.spec_k } else { 0 }
    }

    pub(super) fn fits_len(&self, len: usize) -> bool {
        self.cfg.max_len == 0 || len <= self.cfg.max_len
    }
}
