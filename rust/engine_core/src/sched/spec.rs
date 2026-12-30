//! Speculative steps: when to take one, and draft acceptance.

use super::{Core, Launched, Runner};
use crate::Result;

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
    pub(super) fn note(&mut self, width: usize, emitted: usize) {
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

impl Core {
    /// Seq ids of the prefetched step's decode rows if they speculate.
    pub(super) fn plan_spec(&mut self, rn: &mut dyn Runner) -> Result<Option<Vec<u64>>> {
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
    pub(super) fn top_ks(&self, n: usize) -> Vec<i32> {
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

    pub(super) fn run_spec(&mut self, ids: &[u64], rn: &mut dyn Runner) -> Result<()> {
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

    // Only a single live request can avoid the entire successor here. A mixed
    // step still has useful work even if its verify row finishes.
    fn drain_tail(&self, verify: usize) -> bool {
        if !self.cfg.drain_spec_tail || verify != 1 || self.num_live_requests() != 1 {
            return false;
        }
        let [row] = self.running.front().unwrap().rows.as_slice() else { return false };
        let Some(prev) = self.spec_flight.front() else { return false };
        let [d] = prev.deferred.as_slice() else { return false };
        if prev.rows.len() != 1 || d.width == 1 || d.req != row.req || d.seq_id != row.seq_id {
            return false;
        }
        let req = self.rq(row.req);
        // len() includes pending slots. Only the tokens before d.pos are committed.
        req.extras.sampling.2 == 1 && (req.raw_prompt_len + req.output_len).saturating_sub(d.pos) <= d.width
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
        let chain = has_prev && rn.can_chain(&decode_ids, &self.top_ks(verify))? && members
            && !self.drain_tail(verify);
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
        self.spec_flight.push_back(Launched { step, rows: batch.rows, deferred, release_after, snapshots, cohort });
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
