//! Taking pages back when the cache runs out.

use super::{Core, Runner};

use crate::Result;

/// How much one preemption raises the share of each request's remaining
/// output that is held back.
const NEW_TOKEN_RATIO_STEP: f64 = 0.05;

const STALL_ERROR: &str = "Insufficient cache capacity for a single request even without \
concurrent cache owners; reduce input/output length or increase cache capacity.";

impl Core {
    /// Free decode requests (largest first) until `needed` pages are free.
    /// Returns true when a barrier retired launched work instead, in which
    /// case the caller recomputes its demand.
    pub(super) fn check_preempt(&mut self, needed: usize, rn: &mut dyn Runner) -> Result<bool> {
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

    pub(super) fn recover_stalled_prefills(&mut self, rn: &mut dyn Runner) -> Result<()> {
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
}
