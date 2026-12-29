//! Transfer one plain greedy request between dedicated engine cores.

use gllm_protocol::Output;
use serde::{Deserialize, Serialize};

use super::Core;
use crate::request::{Extras, Request};
use crate::{bail, Result};

/// What a decode worker needs to go on with a request, apart from its KV.
/// Device slots and page numbers never cross the process boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdPrompt {
    pub seq_id: u64,
    /// The prompt followed by the first sampled token, whose KV is not
    /// computed yet.
    pub history: Vec<i32>,
    pub finish_tokens: Vec<i32>,
    pub output_len: usize,
    pub ignore_eos: bool,
    pub page_size: usize,
}

impl PdPrompt {
    pub fn prompt_len(&self) -> usize {
        self.history.len().saturating_sub(1)
    }
}

/// A synchronous handoff uses one request per core.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PdPhase {
    Prefill,
    Ready,
    // Pinned until the peer's answer is known.
    Exported,
    Decode,
    // Never schedule or release pages a failed writer might still touch.
    Quarantined,
}

pub enum ImportOutcome<E> {
    Rejected(crate::EngineError),
    NoSpace,
    /// The copy ended without a writer; its pages are free again.
    Stopped(E),
    /// The copy's outcome is unknown; its pages are quarantined.
    Unknown(E),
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

    /// The request whose prompt is computed and which a decode worker may
    /// take, until one did or it is aborted.
    pub fn pd_ready(&self) -> Option<u64> {
        let (r, PdPhase::Ready) = self.pd? else { return None };
        let id = self.rq(r).seq_id;
        (!self.abort_ids.contains(&id)).then_some(id)
    }

    /// The pages holding the ready prompt's KV, and what the peer needs to
    /// go on. Pins the request until [`Self::pd_resolve`].
    pub fn pd_export(&mut self) -> Result<(Vec<u32>, PdPrompt)> {
        let Some(seq_id) = self.pd_ready() else { bail!("no request is ready for a handoff") };
        let r = self.by_seq[&seq_id];
        let src = self.rq(r);
        let page_size = self.cfg.page_size;
        let n = src.raw_prompt_len;
        if src.page_table.len() != n.div_ceil(page_size) || src.tokens.len() != n + 1 || src.tokens[n] < 0 {
            bail!("incomplete prompt or invalid first token for handoff");
        }
        let prompt = PdPrompt {
            seq_id,
            history: src.tokens.clone(),
            finish_tokens: src.finish_tokens.clone(),
            output_len: src.output_len,
            ignore_eos: src.ignore_eos,
            page_size,
        };
        let pages = src.page_table.clone();
        self.pd = Some((r, PdPhase::Exported));
        Ok((pages, prompt))
    }

    /// The exported request's peer took it over, or refused it for certain:
    /// it is ready again then.
    pub fn pd_resolve(&mut self, committed: bool) -> Result<()> {
        let Some((r, PdPhase::Exported)) = self.pd else { bail!("no handoff to resolve") };
        if !committed {
            self.pd = Some((r, PdPhase::Ready));
            return Ok(());
        }
        // retire() would also tell the client the sequence is finished.
        let seq_id = self.rq(r).seq_id;
        self.abort_ids.remove(&seq_id);
        self.rq_mut(r).retired = true;
        self.free_pages(r)
    }

    // Only failures of this read-only check are safe to report as a refusal.
    fn validate_import(&self, prompt: &PdPrompt) -> Result<()> {
        self.check_handoff_admission(prompt.seq_id)?;
        if prompt.page_size != self.cfg.page_size {
            bail!("incompatible handoff page sizes");
        }
        let history = &prompt.history;
        if history.len() < 2 || history.iter().any(|&t| t < 0) || prompt.output_len < 2
            || (!prompt.ignore_eos && prompt.finish_tokens.contains(history.last().unwrap()))
        {
            bail!("invalid or terminal handoff history");
        }
        Ok(())
    }

    /// Take over a prefilled request: `copy(pages)` returns once the KV of
    /// its prompt is in `pages`. Reserves privately; only a stopped writer
    /// may return its pages for reuse.
    pub fn pd_import<E>(
        &mut self, prompt: PdPrompt, copy: impl FnOnce(&[u32]) -> std::result::Result<(), CopyFailure<E>>,
    ) -> Result<ImportOutcome<E>> {
        let seq_id = prompt.seq_id;
        // A local conflict for this id cannot authorize another attempt.
        if self.by_seq.contains_key(&seq_id) || self.abort_ids.contains(&seq_id) {
            bail!("conflicting handoff for request {seq_id}");
        }
        if let Err(reason) = self.validate_import(&prompt) {
            return Ok(ImportOutcome::Rejected(reason));
        }
        let PdPrompt { mut history, finish_tokens, output_len, ignore_eos, page_size, .. } = prompt;
        let first = history.pop().expect("validated first sample");
        let n = history.len();
        let Some(pages) = self.kv.reserve_handoff(n)? else { return Ok(ImportOutcome::NoSpace) };
        let mut pending = Request::new(seq_id, history, finish_tokens, output_len, ignore_eos, Extras::default());
        pending.page_table = pages;
        // The rest is for the first decoded token.
        match copy(&pending.page_table[..n.div_ceil(page_size)]) {
            Ok(()) => {}
            Err(CopyFailure::Stopped(e)) => {
                self.kv.free(&mut pending)?;
                return Ok(ImportOutcome::Stopped(e));
            }
            Err(CopyFailure::Unknown(e)) => {
                let slot = self.insert_request(pending);
                self.pd = Some((slot, PdPhase::Quarantined));
                return Ok(ImportOutcome::Unknown(e));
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
