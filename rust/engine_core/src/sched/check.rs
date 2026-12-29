//! Structural invariants of the core, for tests that drive it step by step.

use std::collections::BTreeSet;

use super::handoff::PdPhase;
use super::Core;
use crate::{bail, Result};

impl Core {
    /// Check the request table, the queues, the device page-table rows and
    /// cache ownership. Cheap enough to run after every tick of a test, too
    /// slow for serving.
    pub fn check(&self) -> Result<()> {
        // Request table.
        let free: BTreeSet<u32> = self.free_slots.iter().copied().collect();
        if free.len() != self.free_slots.len() {
            bail!("a request slot is free twice");
        }
        for (r, slot) in self.reqs.iter().enumerate() {
            let r = r as u32;
            match slot {
                None if !free.contains(&r) => bail!("empty request slot {r} is not free"),
                Some(_) if free.contains(&r) => bail!("request slot {r} is free and held"),
                _ => {}
            }
        }
        for (&seq_id, &r) in &self.by_seq {
            match self.reqs.get(r as usize).and_then(Option::as_ref) {
                Some(req) if req.seq_id == seq_id => {}
                _ => bail!("request {seq_id} maps to slot {r}, which does not hold it"),
            }
        }
        let held = self.reqs.iter().filter(|q| q.is_some()).count();
        if held != self.by_seq.len() {
            bail!("{held} held request slots, {} indexed requests", self.by_seq.len());
        }

        // Queues hold live requests once each, never in both.
        let mut queued = BTreeSet::new();
        for (name, queue) in [("prefill", &self.prefill), ("decode", &self.decode)] {
            for &r in queue {
                let Some(req) = self.reqs.get(r as usize).and_then(Option::as_ref) else {
                    bail!("{name} queue holds empty slot {r}");
                };
                if req.retired {
                    bail!("{name} queue holds retired request {}", req.seq_id);
                }
                if !queued.insert(r) {
                    bail!("request {} is queued twice", req.seq_id);
                }
            }
        }

        if let Some((r, phase)) = self.pd {
            if held != 1 || self.reqs.get(r as usize).is_none_or(Option::is_none) {
                bail!("handoff lost its dedicated request slot");
            }
            let req = self.rq(r);
            if let PdPhase::Ready | PdPhase::Exported = phase
                && (req.retired || queued.contains(&r) || !self.running.is_empty()
                    || self.num_launched() != 0 || req.pending != 0
                    || req.computed != req.raw_prompt_len || req.tokens.len() != req.computed + 1
                    || req.page_table.len() != req.computed.div_ceil(self.cfg.page_size))
            {
                bail!("invalid ready handoff for request {}", req.seq_id);
            }
        }

        // Per-request progress.
        let ps = self.cfg.page_size;
        for req in self.reqs.iter().flatten() {
            if req.computed > req.len() {
                bail!("request {}: {} computed of {} tokens", req.seq_id, req.computed, req.len());
            }
            if !req.page_table.is_empty() && req.page_table.len() * ps < req.computed {
                bail!(
                    "request {}: {} pages cover fewer than {} computed tokens",
                    req.seq_id, req.page_table.len(), req.computed
                );
            }
            let mut a = req.state.clone();
            let mut b = req.state_alloc.clone();
            a.sort_unstable();
            b.sort_unstable();
            if a != b {
                bail!("request {}: state blocks {:?} differ from {:?}", req.seq_id, req.state, req.state_alloc);
            }
        }

        // Device page-table rows.
        let free_rows: BTreeSet<u32> = self.free_rows.iter().copied().collect();
        if free_rows.len() != self.free_rows.len() {
            bail!("a page-table row is free twice");
        }
        for (row, owner) in self.row_owner.iter().enumerate() {
            let row = row as u32;
            if let Some(r) = *owner {
                if free_rows.contains(&row) {
                    bail!("page-table row {row} is free and owned");
                }
                match self.reqs.get(r as usize).and_then(Option::as_ref) {
                    Some(req) if req.table_row == Some(row) => {}
                    _ => bail!("page-table row {row} names slot {r}, which does not hold it"),
                }
            }
        }
        let owned_rows = self.row_owner.iter().filter(|o| o.is_some()).count();
        if owned_rows + free_rows.len() != self.row_owner.len() {
            bail!("{owned_rows} owned and {} free of {} page-table rows", free_rows.len(), self.row_owner.len());
        }
        for (r, req) in self.reqs.iter().enumerate() {
            if let Some(row) = req.as_ref().and_then(|q| q.table_row)
                && self.row_owner.get(row as usize).copied().flatten() != Some(r as u32) {
                    bail!("request {} holds page-table row {row}, owned elsewhere", req.as_ref().unwrap().seq_id);
                }
        }

        // Cache ownership.
        let tables: Vec<&[u32]> = self.reqs.iter().flatten().map(|q| q.page_table.as_slice()).collect();
        let states: Vec<&[u32]> = self.reqs.iter().flatten().map(|q| q.state_alloc.as_slice()).collect();
        let media: Vec<&[crate::request::MediaUse]> = self.reqs.iter().flatten().map(|q| q.media.as_slice()).collect();
        self.kv.check(&tables, &states, &media, &self.cfg.reserved_pages)
    }
}
