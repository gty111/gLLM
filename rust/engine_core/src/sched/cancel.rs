//! Client aborts and requests that failed.

use std::collections::BTreeSet;

use gllm_protocol::Output;

use super::handoff::PdPhase;
use super::{Core, Release, Row, Runner};
use crate::Result;

impl Core {
    /// Requests with a prefill row in a scheduled step. That row still
    /// launches when its request is cancelled: its prompt pages are already
    /// in the prefix index, and other rows of the step may have hit them.
    pub(super) fn scheduled_prefills(&self) -> BTreeSet<u64> {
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
            errors: std::mem::take(&mut self.pending_errors).into_iter().collect(),
            ..Default::default()
        };
        for id in out.errors.keys() {
            out.finished.push(*id);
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
        if !out.finished.is_empty() {
            self.outbox.push(out);
        }
        Ok(())
    }

    /// Apply pending aborts. Requests still read by a launched or prefetched
    /// step are settled first, so their pages are released only after every
    /// reader completed.
    pub(super) fn check_aborts(&mut self, rn: &mut dyn Runner) -> Result<()> {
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
    pub(super) fn refresh_prefetched(&mut self) {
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
}
