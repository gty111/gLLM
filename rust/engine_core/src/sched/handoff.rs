//! Transfer one plain greedy request between dedicated engine cores.

use gllm_protocol::Output;

use super::Core;
use crate::request::{Extras, Request};
use crate::{bail, Result};

/// History (prompt followed by y1), stop ids, budget, ignore_eos, page size.
/// Device slots and page numbers never cross the process boundary.
pub type PdPrompt = (Vec<i32>, Vec<i32>, usize, bool, usize);

/// A synchronous handoff uses one request per core. The source launch
/// step distinguishes retries from stale calls after a slot or id is reused.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PdPhase {
    Prefill,
    // A pending attempt pins the source until a matching reply.
    Ready { step: u64, attempt: Option<u128> },
    Decode,
    // Never schedule or release pages a failed writer might still touch.
    Quarantined,
}

pub enum ImportOutcome<E> {
    Rejected(crate::EngineError),
    NoSpace,
    /// The copy failed; its pages are free again or, after an unknown
    /// outcome, quarantined.
    CopyFailed(E),
    Committed,
}

pub enum CopyFailure<E> {
    Stopped(E),
    Unknown(E),
}

impl Core {
    fn check_handoff_admission(&self, seq_id: u64) -> Result<()> {
        if !self.by_seq.is_empty() || !self.idle() || self.abort_ids.contains(&seq_id) {
            bail!("handoff requires an idle core without a pending abort for {seq_id}");
        }
        // Even idle media slots can be reclaimed for KV. The next plan
        // would zero those slots after the imported prompt was written.
        if self.kv.has_media_cache() {
            bail!("handoff does not support a registered media cache");
        }
        if self.cfg.pp_size != 1 || self.cfg.world_size != 1 || self.cfg.spec_k != 0
            || self.cfg.prefix_cache || self.cfg.state.is_some() || self.cfg.table_rows == 0
            || self.cfg.page_size == 0
        {
            bail!("handoff requires single-rank plain decode with device tables and no prefix cache");
        }
        Ok(())
    }

    /// Opt in one plain greedy request. Ordinary admission is unchanged.
    pub fn add_pd_prefill(
        &mut self, seq_id: u64, tokens: Vec<i32>, finish_tokens: Vec<i32>,
        output_len: usize, ignore_eos: bool,
    ) -> Result<()> {
        self.check_handoff_admission(seq_id)?;
        if output_len == 0 || tokens.iter().any(|&token| token < 0) {
            bail!("handoff requires a positive output budget and nonnegative token ids");
        }
        self.add_request(seq_id, tokens, finish_tokens, output_len, ignore_eos, Extras::default())?;
        self.pd = Some((self.by_seq[&seq_id], PdPhase::Prefill));
        Ok(())
    }

    /// A stable (sequence id, source step) until success or cancellation.
    pub fn pd_ready(&self) -> Option<(u64, u64)> {
        let (r, PdPhase::Ready { step, attempt: None }) = self.pd? else { return None };
        let id = self.rq(r).seq_id;
        (!self.abort_ids.contains(&id)).then_some((id, step))
    }

    pub fn pd_export(&mut self, ticket: (u64, u64), attempt: u128) -> Result<(Vec<u32>, PdPrompt)> {
        if self.pd_ready() != Some(ticket) {
            bail!("stale or unready handoff");
        }
        let src = self.rq(self.by_seq[&ticket.0]);
        let size = self.cfg.page_size;
        let n = src.raw_prompt_len;
        if src.page_table.len() != n.div_ceil(size) || src.tokens.len() != n + 1 || src.tokens[n] < 0 {
            bail!("incomplete prompt or invalid first token for handoff");
        }
        let prompt = (src.tokens.clone(), src.finish_tokens.clone(), src.output_len, src.ignore_eos, size);
        let pages = src.page_table.clone();
        self.pd = Some((self.by_seq[&ticket.0], PdPhase::Ready { step: ticket.1, attempt: Some(attempt) }));
        Ok((pages, prompt))
    }

    /// Only a matching explicit rejection may reopen the same source ticket.
    pub fn pd_resolve(&mut self, ticket: (u64, u64), attempt: u128, committed: bool) -> Result<()> {
        let Some((r, PdPhase::Ready { step, attempt: Some(active) })) = self.pd else {
            bail!("stale handoff reply");
        };
        if active != attempt || (self.rq(r).seq_id, step) != ticket {
            bail!("stale handoff reply");
        }
        if !committed {
            self.pd = Some((r, PdPhase::Ready { step, attempt: None }));
            return Ok(());
        }
        // retire() would also tell the client the sequence is finished.
        self.abort_ids.remove(&ticket.0);
        self.rq_mut(r).retired = true;
        self.free_pages(r)
    }

    // Only failures of this read-only check are safe to report as a refusal.
    fn validate_import(&self, seq_id: u64, prompt: &PdPrompt) -> Result<()> {
        self.check_handoff_admission(seq_id)?;
        let (history, stops, budget, ignore, size) = prompt;
        if *size != self.cfg.page_size {
            bail!("incompatible handoff page sizes");
        }
        if history.len() < 2 || history.iter().any(|&t| t < 0) || *budget < 2
            || (!ignore && stops.contains(history.last().unwrap()))
        {
            bail!("invalid or terminal handoff history");
        }
        Ok(())
    }

    /// Reserve privately. Only a stopped writer may return its pages for reuse.
    pub fn pd_import<E>(
        &mut self, seq_id: u64, prompt: PdPrompt,
        copy: impl FnOnce(&[u32], usize, usize) -> std::result::Result<(), CopyFailure<E>>,
    ) -> Result<ImportOutcome<E>> {
        // A local conflict for this id cannot authorize another attempt.
        if self.by_seq.contains_key(&seq_id) || self.abort_ids.contains(&seq_id) {
            bail!("conflicting handoff for request {seq_id}");
        }
        if let Err(reason) = self.validate_import(seq_id, &prompt) {
            return Ok(ImportOutcome::Rejected(reason));
        }
        let (mut history, stops, budget, ignore, size) = prompt;
        let first = history.pop().expect("validated first sample");
        let n = history.len();
        let Some(pages) = self.kv.reserve_handoff(n)? else { return Ok(ImportOutcome::NoSpace) };
        let mut pending = Request::new(seq_id, history, stops, budget, ignore, Extras::default());
        pending.page_table = pages;
        let count = n.div_ceil(size);
        match copy(&pending.page_table[..count], n, size) {
            Ok(()) => {}
            Err(CopyFailure::Stopped(e)) => {
                self.kv.free(&mut pending)?;
                return Ok(ImportOutcome::CopyFailed(e));
            }
            Err(CopyFailure::Unknown(e)) => {
                let slot = self.insert_request(pending);
                self.pd = Some((slot, PdPhase::Quarantined));
                return Ok(ImportOutcome::CopyFailed(e));
            }
        }

        // y1 is sampled but has no KV yet. Only the original prompt is computed.
        pending.computed = n;
        pending.tokens.push(first);
        let mut out = Output::default();
        out.push_row(seq_id, vec![first as u32], (None, None));
        let d = self.insert_request(pending);
        self.pd = Some((d, PdPhase::Decode));
        self.decode.push_back(d);
        self.outbox.push(out);
        Ok(ImportOutcome::Committed)
    }
}
