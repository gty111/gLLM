//! Embedding pages of the media items: claiming them, handing them to the
//! encoders that write them, and unpinning them.

use std::time::Instant;

use gllm_protocol::media::media_key;
use tracing::{debug, error};

use super::request::{Marks, num_pages};
use super::{Coordinator, Events};
use crate::wire::Key;

impl Coordinator {
    /// Claim pages for queued items (FIFO) within the embedding budget.
    pub(super) fn request_pages(&mut self, media_slots: usize, events: &mut Events) {
        let mut budget = self.cfg.max_mm_pages as i64 - media_slots as i64;
        let mut blocked = false;
        let mut still = Vec::new();
        for (h, idx) in std::mem::take(&mut self.page_q) {
            let Some(s) = self.seqs.get_mut(&h) else { continue };
            if self.pending.get(&s.id) != Some(&h) {
                continue; // aborted
            }
            let seq_id = s.id;
            let it = &mut s.items[idx as usize];
            if it.page_requested || it.pages.is_some() {
                continue;
            }
            let meta = it.meta.as_ref().expect("queued for pages after its meta");
            let n = num_pages(meta.num_tokens, self.cfg.rows_per_page);
            if blocked || n as i64 > budget {
                blocked = true;
                still.push((h, idx));
                continue;
            }
            budget -= n as i64;
            it.page_requested = true;
            events.allocs.push((seq_id, idx, media_key(&meta.hash), n));
            self.requested.insert((seq_id, idx), h);
            still.push((h, idx));
        }
        self.page_q = still;
    }

    /// Every rank's core claimed this poll's `allocs` (`(cached, pages)`, or
    /// `None` for a claim that failed and is retried later). Returns the
    /// claims `(seq_id, item_idx, claim)` whose pages may be written once
    /// the worker's gate behind them passes ([`Self::poll`]'s `opened`).
    pub fn on_pages(
        &mut self,
        requests: &[(u64, u32, u64, usize)],
        results: Vec<Option<(bool, Vec<u64>)>>,
    ) -> Vec<(u64, u32, u64)> {
        let mut gates = Vec::new();
        for (&(seq_id, idx, _, _), got) in requests.iter().zip(results) {
            let Some(h) = self.requested.remove(&(seq_id, idx)) else { continue };
            let live = self.pending.get(&seq_id) == Some(&h);
            let s = self.seqs.get_mut(&h).expect("requested request");
            let it = &mut s.items[idx as usize];
            it.page_requested = false;
            let Some((cached, pages)) = got else {
                if !live && !self.writing.contains(&h) {
                    s.aborted = false;
                    self.release(h);
                }
                continue;
            };
            it.pages = Some(pages);
            Marks::set(&mut it.marks.pages);
            if live {
                self.page_q.retain(|q| *q != (h, idx));
            }
            if cached {
                // Another prompt's encode of the same content: no write.
                it.ready = true;
                Marks::set(&mut it.marks.ready);
                let encoder = it.encoder.clone();
                if !s.admitted {
                    // Held for the request until admitted (or unpinned once
                    // it is aborted).
                    it.pinned = true;
                    self.writing.insert(h);
                }
                if let Some(e) = encoder.filter(|e| self.encoders.contains_key(e)) {
                    self.send(&e, Self::cancel_bytes(seq_id, idx));
                }
                continue;
            }
            it.pinned = true;
            it.claim += 1;
            gates.push((seq_id, idx, it.claim));
            self.writing.insert(h);
        }
        gates
    }

    /// Mark claims whose gate passed and send every writable claim's pages
    /// to its encoder.
    pub(super) fn send_targets(&mut self, opened: &[(u64, u32, u64)]) {
        for &(seq_id, idx, claim) in opened {
            let Some(h) = self.pending.get(&seq_id) else { continue };
            let Some(it) = self.seqs.get_mut(h).expect("pending request").items.get_mut(idx as usize) else {
                continue;
            };
            if it.claim == claim && it.pages.is_some() {
                it.gate_open = true;
            }
        }
        let now = Instant::now();
        let mut out = Vec::new();
        for h in self.pending.values() {
            let s = self.seqs.get_mut(h).expect("pending request");
            for it in &mut s.items {
                if !it.gate_open || it.target_sent || it.ready {
                    continue;
                }
                let (Some(pages), Some(enc)) = (&it.pages, &it.encoder) else { continue };
                if !self.encoders.contains_key(enc) {
                    continue;
                }
                out.push((enc.clone(), Self::target_bytes(s.id, it.idx, pages)));
                it.target_sent = true;
                Marks::set(&mut it.marks.target);
                // Waiting for pages is not encoder silence.
                it.dispatched_at = now;
            }
        }
        self.outbox.extend(out);
    }

    /// Unpin the items of admitted requests once all their rows landed, and
    /// of aborted ones once no encoder can still be writing them.
    pub(super) fn unpin_settled(&mut self, events: &mut Events) {
        let now = Instant::now();
        for h in self.writing.clone() {
            let s = self.seqs.get_mut(&h).expect("writing request");
            if !(s.aborted || s.admitted) {
                continue; // pinned until the core admits it
            }
            for it in &mut s.items {
                if !it.pinned {
                    continue;
                }
                let writing = if s.aborted {
                    it.target_sent && !it.ready && now - it.dispatched_at < self.cfg.redispatch_timeout
                } else {
                    !it.ready
                };
                if writing {
                    continue;
                }
                it.pinned = false;
                events.unpins.push((s.id, it.idx, it.ready));
            }
            if !s.items.iter().any(|it| it.pinned || it.page_requested) {
                s.aborted = false;
                self.writing.shift_remove(&h);
                self.release(h);
            }
        }
    }

    /// Encode items again that a recompute needs and the core no longer
    /// caches: `(seq_id, item_idx)` of admitted requests.
    pub fn refetch(&mut self, wants: &[Key]) {
        for &(seq_id, idx) in wants {
            let h = self.done.shift_remove(&seq_id).or_else(|| self.pending.get(&seq_id).copied());
            let Some(h) = h.filter(|h| self.seqs[h].admitted) else {
                error!("[lm-disagg {}] refetch for unknown seq={seq_id}", self.lm());
                continue;
            };
            self.pending.entry(seq_id).or_insert(h);
            let it = &mut self.seqs.get_mut(&h).expect("request").items[idx as usize];
            if !it.ready && (it.pages.is_none() || it.pinned) {
                continue; // already on its way
            }
            it.reset();
            if let Some(old) = it.encoder.clone().filter(|e| self.encoders.contains_key(e)) {
                // Lets that replica take the job again.
                self.send(&old, Self::cancel_bytes(seq_id, idx));
            }
            self.send_job(h, idx as usize, None);
            self.page_q.push((h, idx));
            debug!("[lm-disagg {}] refetch seq={seq_id} item={idx}", self.lm());
        }
    }
}
