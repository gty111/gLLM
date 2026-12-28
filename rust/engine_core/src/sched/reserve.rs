//! How many pages and rows a step may take: what running requests still
//! need is held back from new prompts.

use std::collections::BTreeSet;

use super::Core;

const NEW_TOKEN_RATIO_DECAY: f64 = 0.002;

impl Core {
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
    pub(super) fn decode_reserve_pages(&self) -> usize {
        let ratio = self.new_token_ratio;
        let mut reserve = 0;
        let mut seen = BTreeSet::new();
        for &r in &self.decode {
            if seen.insert(self.rq(r).seq_id) {
                reserve += self.seq_reserve_pages(r, ratio);
            }
        }
        for r in self.returning() {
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

    /// Requests that decode again once their launched step is collected (in
    /// other modes a launched request is back in the decode queue).
    fn returning(&self) -> impl Iterator<Item = u32> + '_ {
        let ahead = self.cfg.drafts_ahead();
        self.spec_flight.iter().filter(move |_| ahead).flat_map(|l| &l.deferred)
            .filter(|d| self.live(d.req, d.seq_id)).map(|d| d.req)
    }

    pub(super) fn num_decode_seqs(&self) -> usize {
        self.decode.len()
            + self.running.iter().map(|b| b.rows.len()).sum::<usize>()
            + self.returning().count()
    }

    pub(super) fn decay_token_ratio(&mut self) {
        self.new_token_ratio =
            (self.new_token_ratio - NEW_TOKEN_RATIO_DECAY).max(self.cfg.min_new_token_ratio);
    }

    pub(super) fn balanced_decode_budget(&mut self, num_decode: usize) -> usize {
        let cohorts = self.cfg.cohorts();
        let budget = if num_decode < cohorts {
            1
        } else {
            let jitter = self.decode_jitter % cohorts;
            self.decode_jitter += 1;
            (num_decode + jitter) / cohorts
        };
        budget.min(self.cfg.maxd)
    }
}
