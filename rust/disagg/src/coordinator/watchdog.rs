//! Sending items again when their encoder failed, left or stalled.

use std::time::Instant;

use tracing::{error, warn};

use super::{Coordinator, Events, Refusal};

impl Coordinator {
    /// Re-dispatch items whose encoder failed, left, or stalled. A timeout
    /// only moves an item to *another* encoder: with none, the encoder is
    /// merely busy and the timer restarts. An item out of attempts aborts
    /// its request.
    pub(super) fn check_watchdog(&mut self, events: &mut Events) {
        if self.encoders.is_empty() {
            return; // nowhere to send it; hold until an encoder appears
        }
        let now = Instant::now();
        let mut give_up = Vec::new();
        let mut resend = Vec::new();
        for &h in self.pending.values() {
            let s = self.seqs.get_mut(&h).expect("pending request");
            for (i, it) in s.items.iter_mut().enumerate() {
                if it.done() {
                    continue;
                }
                let orphaned = it.encoder.is_none();
                let waiting_pages = it.meta.is_some() && !it.target_sent;
                let timed_out = !waiting_pages && now - it.dispatched_at > self.cfg.redispatch_timeout;
                if !(orphaned || it.encoder_failed || timed_out) {
                    continue;
                }
                // A slow item with no other encoder to move to keeps waiting.
                let merely_slow = !(orphaned || it.encoder_failed);
                let elsewhere = self.encoders.keys().any(|e| Some(e) != it.encoder.as_ref());
                if merely_slow && !elsewhere {
                    it.dispatched_at = now;
                    continue;
                }
                if it.attempts >= self.cfg.max_attempts {
                    if !it.gave_up {
                        it.gave_up = true;
                        error!(
                            "[lm-disagg {}] seq={} item={} unrecoverable after {} dispatch attempts; aborting seq \
                             (reclaiming pages; request -> client retry)",
                            self.cfg.lm_id, s.id, it.idx, it.attempts
                        );
                        give_up.push(h);
                    }
                    continue;
                }
                let reason = if orphaned {
                    "orphaned"
                } else if it.encoder_failed {
                    "encoder failed"
                } else {
                    "timeout"
                };
                it.encoder_failed = false;
                resend.push((h, i, reason));
            }
        }
        for (h, i, reason) in resend {
            let previous = self.seqs[&h].items[i].encoder.clone();
            if !self.send_job(h, i, previous.as_deref()) {
                continue;
            }
            let s = &self.seqs[&h];
            let it = &s.items[i];
            let (seq_id, idx, attempts, enc) = (s.id, it.idx, it.attempts, it.encoder.clone().unwrap_or_default());
            if let Some(prev) = previous.filter(|p| *p != enc && self.encoders.contains_key(p)) {
                // A slow (not dead) encoder must not keep writing pages the
                // new one now owns.
                self.send(&prev, Self::cancel_bytes(seq_id, idx));
            }
            warn!(
                "[lm-disagg {}] re-dispatched seq={seq_id} item={idx} ({reason}, attempt {attempts}) -> {enc} (pages kept)",
                self.lm()
            );
        }
        let mut seen = Vec::new();
        for h in give_up {
            if !seen.contains(&h) {
                seen.push(h);
                let why = Refusal::internal(format!(
                    "the request's media could not be encoded after {} attempts",
                    self.cfg.max_attempts
                ));
                self.abort_pending(h, Some((&mut *events, why)));
            }
        }
    }
}
