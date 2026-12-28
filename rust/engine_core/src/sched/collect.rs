//! Committing the output of launched steps, and waiting for those in
//! flight.

use gllm_protocol::Output;

use super::handoff::PdPhase;
use super::{Core, Launched, Release, Row, Runner};
use crate::request::Request;
use crate::{bail, Result};

/// Make state block `col`, which holds the request's committed state after
/// a verify, its first block; the runner learns the new order with the
/// request's next step.
fn commit_state_column(req: &mut Request, col: usize) {
    if col > 0 && col < req.state.len() {
        req.state.swap(0, col);
    }
}

/// Leading tokens a request keeps: up to and including the first finish
/// token, within its remaining output budget.
fn output_prefix_length(tokens: &[i32], remaining: usize, finish: &[i32], ignore_eos: bool) -> usize {
    let count = tokens.len().min(remaining);
    if !ignore_eos
        && let Some(i) = tokens[..count].iter().position(|t| finish.contains(t)) {
            return i + 1;
        }
    count
}

/// Committed tokens as the front end reads them.
fn wire_tokens(tokens: Vec<i32>) -> Vec<u32> {
    tokens.into_iter().map(|t| t as u32).collect()
}

impl Core {
    /// Collect the oldest one-token step.
    pub(super) fn collect(&mut self, rn: &mut dyn Runner) -> Result<()> {
        let launched = self.in_flight.pop_front().expect("a launched step");
        let mut got = rn.collect(launched.step)?;
        let rows = std::mem::take(&mut got.rows);
        if rows.len() < launched.rows.len() {
            bail!("step {} returned {} of {} rows", launched.step, rows.len(), launched.rows.len());
        }
        for (page, block) in launched.snapshots {
            self.kv.publish_snapshot(page, block)?;
        }
        for r in launched.release_after {
            self.free_pages(r)?;
        }
        let mut out = Output::default();
        for d in launched.deferred {
            if !self.live(d.req, d.seq_id) {
                continue;
            }
            let Some(&tok) = rows[d.idx].first() else {
                bail!("step {} sampled nothing for request {}", launched.step, d.seq_id);
            };
            let mut req = self.reqs[d.req as usize].take().unwrap();
            if req.pending == 0 || d.pos != req.tokens.len() {
                let seq_id = req.seq_id;
                self.reqs[d.req as usize] = Some(req);
                bail!("request {seq_id} completed out of order");
            }
            req.tokens.push(tok);
            req.pending -= 1;
            // The token is in the KV cache only if a later launched step
            // consumed it as input.
            let written = req.launches > d.launches;
            let res = self.register_boundary(&mut req, d.pos, written);
            let computed_prompt = req.computed_prompt();
            let eos = !req.ignore_eos && req.finish_tokens.contains(&tok);
            let at_max = d.pos + 1 - req.raw_prompt_len >= req.output_len;
            let extras = Self::take_extras(&mut req, &mut got, d.idx);
            let cache = if computed_prompt { req.take_prompt_cache() } else { None };
            let prompt = if computed_prompt { req.take_prompt() } else { None };
            self.reqs[d.req as usize] = Some(req);
            res?;
            if self.pd == Some((d.req, PdPhase::Prefill)) {
                // An abort can drain this launch before the queue sweep.
                // No first token has been published, even at EOS or budget 1.
                if self.abort_ids.remove(&d.seq_id) {
                    self.retire(d.req, &mut out, Release::NextLaunch)?;
                    continue;
                }
                if !eos && !at_max {
                    self.pd = Some((d.req, PdPhase::Ready { step: launched.step, attempt: None }));
                    continue;
                }
            }
            if computed_prompt {
                out.push_row(d.seq_id, wire_tokens(vec![tok]), extras);
                out.prompt_cache.extend(cache.map(|usage| (d.seq_id, usage)));
                out.prompts.extend(prompt.map(|tokens| (d.seq_id, wire_tokens(tokens))));
                if eos || at_max {
                    self.retire(d.req, &mut out, Release::NextLaunch)?;
                }
            }
        }
        if !out.is_empty() {
            self.outbox.push(out);
        }
        Ok(())
    }

    /// Collect a speculative step: replace each row's reserved slots by the
    /// tokens it committed.
    pub(super) fn collect_spec(
        &mut self,
        launched: Launched,
        mut defer: Option<&mut Vec<u32>>,
        rn: &mut dyn Runner,
    ) -> Result<()> {
        let mut got = rn.collect(launched.step)?;
        let rows = std::mem::take(&mut got.rows);
        for (page, block) in launched.snapshots {
            self.kv.publish_snapshot(page, block)?;
        }
        for r in launched.release_after {
            self.free_pages(r)?;
        }
        let page_size = self.cfg.page_size;
        let mut out = Output::default();
        for d in launched.deferred {
            if d.idx >= rows.len() {
                bail!("step {} is missing row {}", launched.step, d.idx);
            }
            if !self.live(d.req, d.seq_id) {
                continue;
            }
            let row = &rows[d.idx];
            if d.width > 1 {
                self.spec_accept.note(d.width, row.len());
            }
            let mut req = self.reqs[d.req as usize].take().unwrap();
            if req.pending != d.width || req.tokens.len() != d.pos || row.is_empty() {
                self.reqs[d.req as usize] = Some(req);
                bail!("request {} completed out of order", d.seq_id);
            }
            req.pending = 0;
            req.drafts = got.drafts.get_mut(d.idx).map(std::mem::take).unwrap_or_default();
            req.computed -= d.width - 1;
            req.spec_pending = false;
            let successor = req.launches > d.launches;
            if !successor {
                // The verify left the committed state in the block of the
                // last token it consumed. While a successor runs, the device
                // resumes from that block; once none does, the block becomes
                // the request's first.
                commit_state_column(&mut req, row.len() - 1);
            }
            let remaining = req.output_len.saturating_sub(req.generated()).max(1);
            let kept = output_prefix_length(row, remaining, &req.finish_tokens, req.ignore_eos);
            let start = req.tokens.len();
            req.tokens.extend_from_slice(&row[..kept]);
            req.computed += kept - 1;
            // Accepted drafts were verify inputs, so they are in the KV
            // cache; the bonus token is written by the next launched step.
            let last = start + kept - 1;
            let mut res = Ok(());
            let mut n = (start / page_size + 1) * page_size;
            while res.is_ok() && n <= start + kept {
                let pos = n - 1;
                let written = pos < last || kept < row.len() || successor;
                res = self.register_boundary(&mut req, pos, written);
                n += page_size;
            }
            let computed_prompt = req.computed_prompt();
            let finished = computed_prompt
                && ((!req.ignore_eos && req.finish_tokens.contains(&row[kept - 1]))
                    || req.generated() >= req.output_len);
            let extras = Self::take_extras(&mut req, &mut got, d.idx);
            let cache = if computed_prompt { req.take_prompt_cache() } else { None };
            let prompt = if computed_prompt { req.take_prompt() } else { None };
            self.reqs[d.req as usize] = Some(req);
            res?;
            if computed_prompt {
                out.push_row(d.seq_id, wire_tokens(row[..kept].to_vec()), extras);
                out.prompt_cache.extend(cache.map(|usage| (d.seq_id, usage)));
                out.prompts.extend(prompt.map(|tokens| (d.seq_id, wire_tokens(tokens))));
            }
            if finished {
                let release = match defer.as_deref_mut() {
                    Some(list) => Release::Into(list),
                    None => Release::Now,
                };
                self.retire(d.req, &mut out, release)?;
            } else if self.cfg.drafts_ahead() {
                self.decode.push_back(d.req);
            }
        }
        if !out.is_empty() {
            self.outbox.push(out);
        }
        Ok(())
    }

    /// Index the page closed by the committed token at `pos` once a launched
    /// step has written that token; until then remember it.
    fn register_boundary(&mut self, req: &mut Request, pos: usize, written: bool) -> Result<()> {
        if !(pos + 1).is_multiple_of(self.cfg.page_size) {
            return Ok(());
        }
        if written {
            self.kv.register_boundary(req, pos)
        } else {
            req.pending_boundary = Some(pos);
            Ok(())
        }
    }

    /// A step including `rows` was launched. A row's first input is its
    /// request's newest committed token, so a page that token closes is now
    /// written and may enter the prefix index.
    pub(super) fn note_launched(&mut self, rows: &[Row]) -> Result<()> {
        for row in rows {
            if !self.live(row.req, row.seq_id) {
                continue;
            }
            let mut req = self.reqs[row.req as usize].take().unwrap();
            req.launches += 1;
            let res = match req.pending_boundary.take() {
                Some(pos) if pos < req.tokens.len() => self.kv.register_boundary(&mut req, pos),
                _ => Ok(()),
            };
            self.reqs[row.req as usize] = Some(req);
            res?;
        }
        Ok(())
    }

    /// Collect every one-token step, then release deferred frees that no
    /// scheduled step still reads.
    pub(super) fn drain(&mut self, rn: &mut dyn Runner) -> Result<()> {
        while !self.in_flight.is_empty() {
            self.collect(rn)?;
        }
        let scheduled = self.scheduled_prefills();
        for r in std::mem::take(&mut self.pending_frees) {
            if scheduled.contains(&self.rq(r).seq_id) {
                self.pending_frees.push(r);
            } else {
                self.free_pages(r)?;
            }
        }
        Ok(())
    }

    pub(super) fn drain_spec(&mut self, rn: &mut dyn Runner) -> Result<()> {
        while let Some(launched) = self.spec_flight.pop_front() {
            self.collect_spec(launched, None, rn)?;
        }
        Ok(())
    }

    /// Collect everything launched and release every deferred page.
    pub fn drain_all(&mut self, rn: &mut dyn Runner) -> Result<()> {
        self.drain(rn)?;
        self.drain_spec(rn)
    }

    /// Retire launched readers before cache pressure resets a request.
    pub(super) fn barrier(&mut self, rn: &mut dyn Runner) -> Result<bool> {
        let launched = self.num_launched() > 0;
        let held = self.pending_frees.len();
        self.drain_all(rn)?;
        Ok(launched || self.pending_frees.len() < held)
    }
}
