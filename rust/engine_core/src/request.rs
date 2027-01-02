//! One request's progress. Only the core mutates it.

use crate::arena::SnapshotRef;
use crate::mm_rows::MediaLayout;

/// Tokens compared on a prefix-cache hit, guarding against hash collisions.
pub const CANARY_LEN: usize = 8;

const HASH_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

fn mix(mut x: u64) -> u64 {
    // splitmix64 finalizer
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Chain hash of one page given the previous page's hash.
pub fn page_hash(prev: u64, tokens: impl IntoIterator<Item = i64>) -> u64 {
    let mut h = mix(prev ^ HASH_SEED);
    for t in tokens {
        h = mix(h ^ (t as u64));
    }
    h
}

/// Optional properties of a request at admission.
#[derive(Debug, Clone)]
pub struct Extras {
    /// Prompt ids for prefix hashing, one per prompt token: a multimodal
    /// prompt replaces each item's placeholder run by an id derived from the
    /// item's content, so prompts that differ only in their images do not
    /// share pages.
    pub hash_prompt: Option<Vec<i64>>,
    /// Top tokens to report with each sampled token's logprob (-1: no
    /// logprobs).
    pub logprobs: i32,
    /// Top tokens to report with each prompt token's logprob (-1: no prompt
    /// logprobs). Until they are delivered the whole prompt is computed, so
    /// the request never starts from a cached prefix.
    pub prompt_logprobs: i32,
    /// Sampling inputs the runner stages per row: temperature, top-p and
    /// top-k, already resolved (greedy is temperature 1 with top-k 1).
    pub sampling: (f32, f32, i32),
    /// Repetition penalty the runner applies to the row's logits (1 for
    /// none).
    pub repetition_penalty: f32,
    /// Multimodal rotary position offset of the tokens after the prompt
    /// (the front end or the runner computes it from the media grids).
    pub mrope_delta: i64,
    /// The prompt's media items in prompt order: content key, encoded rows
    /// (one per placeholder token) and the item's span `[start, end)`.
    pub media: Vec<(u64, usize, usize, usize)>,
    /// Where the prompt's placeholders take their media rows, and its
    /// rotary segment table.
    pub layout: MediaLayout,
    /// Send the prompt back with the first token: it was expanded after the
    /// front end submitted it (media an outside encoder fills).
    pub report_prompt: bool,
    /// For media an outside encoder fills, each item's whole expansion
    /// `[start, end)` (prompt order); prefill waits for its rows to land.
    /// Empty when the runner encodes the media itself.
    pub remote_spans: Vec<(usize, usize)>,
}

impl Default for Extras {
    fn default() -> Self {
        Self {
            hash_prompt: None,
            logprobs: -1,
            prompt_logprobs: -1,
            sampling: (1.0, 1.0, 1),
            repetition_penalty: 1.0,
            mrope_delta: 0,
            media: Vec::new(),
            layout: MediaLayout::default(),
            report_prompt: false,
            remote_spans: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Request {
    pub seq_id: u64,
    /// Committed tokens: the prompt plus every output token already known on
    /// the host. Never holds a placeholder.
    pub tokens: Vec<i32>,
    /// Output tokens launched but not yet completed. They follow `tokens`.
    pub pending: usize,
    /// Drafts of the tokens after the last one, when the runner drafts
    /// ahead of the next step; empty if it made none.
    pub drafts: Vec<i32>,
    /// Prompt length at admission; output accounting is relative to it.
    pub raw_prompt_len: usize,
    /// Prefill boundary. Grows to the whole history on preemption, which is
    /// then recomputed.
    pub prompt_len: usize,
    pub output_len: usize,
    pub finish_tokens: Vec<i32>,
    pub ignore_eos: bool,
    /// Tokens whose KV is cached (or being written by a launched step).
    pub computed: usize,
    /// Query tokens of the step this request was last scheduled into.
    pub to_compute: usize,
    /// End of matched KV pages before falling back to a recurrent snapshot.
    /// Only a prefill split hint, never a count of computed tokens.
    pub shared_prefix_end: usize,
    /// Whether the prefix index counted where the request leaves the chain
    /// it found.
    pub branched: bool,
    /// The newest snapshot of the request's chain.
    pub last_snapshot: Option<SnapshotRef>,
    pub page_table: Vec<u32>,
    /// Bumped whenever the page table restarts.
    pub epoch: u64,
    /// Prefix hash chain over complete committed pages.
    pub hashes: Vec<u64>,
    /// No further rows or output; pages may still be awaiting release.
    pub retired: bool,
    /// The page-table epoch the runner has seen.
    pub sent_epoch: Option<u64>,
    /// Device page-table row, and how many pages it holds.
    pub table_row: Option<u32>,
    pub table_sent: usize,
    /// A launched speculative step holds `pending` output slots whose
    /// length is not known yet; no page is hashed until it completes.
    pub spec_pending: bool,
    /// Launched steps that include this request.
    pub launches: u64,
    /// A committed token that closes a page but is not in the KV cache yet;
    /// the page is indexed once a launched step writes it.
    pub pending_boundary: Option<usize>,
    /// The request's recurrent-state slots: its state block, then its
    /// speculative window when the runner speculates. Empty without
    /// recurrent state.
    pub state: Vec<u32>,
    /// Tokens kept of the last speculative step, which the window holds and
    /// the state block does not; 0 when the block is up to date.
    pub window_tokens: u32,
    pub extras: Extras,
    /// Row of the runner's repetition-penalty pool the request holds from
    /// its first launch until it retires (0: none, or no penalty).
    pub penalty_row: u32,
    /// The runner returned the prompt's logprobs, which went out with a
    /// token; a prompt recomputed after preemption asks for none.
    pub prompt_logprobs_sent: bool,
    /// Prefill may not go past this position yet (multimodal embeddings
    /// computed elsewhere that have not arrived).
    pub prefill_limit: Option<usize>,
    /// The prompt's media items, in prompt order. A prefill that still has
    /// an item's rows to embed holds a reference to the cached item until
    /// the prompt is computed or the request retires; kept across a
    /// preemption.
    pub media: Vec<MediaUse>,
    /// Prompt tokens the prefix lookup found cached, and prompt tokens it
    /// leaves to be indexed into the prefix cache; sent with the first
    /// token. `None` without a prefix cache.
    pub prompt_cache: Option<(u32, u32)>,
    pub prompt_cache_sent: bool,
}

/// One media item of a prompt.
#[derive(Debug, Clone)]
pub struct MediaUse {
    /// Content key: prompts that show the same item share its rows.
    pub key: u64,
    pub rows: usize,
    /// The item's span in the prompt.
    pub start: usize,
    pub end: usize,
    /// The cached item while the request holds it.
    pub item: Option<u32>,
    /// An encoder outside the plans was asked to fill the item again.
    pub wanted: bool,
    /// Held since the current scheduling pass began: a deferral gives it
    /// back.
    pub new: bool,
    /// The rows an outside encoder has written so far; `None` for an item
    /// the runner encodes.
    pub arrival: Option<Arrival>,
}

/// How far an outside encoder's rows for one item have landed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Arrival {
    /// The item's whole expansion `[from, to)`, markers and timestamps
    /// included.
    pub from: usize,
    pub to: usize,
    /// Rows `[0, landed)` are in the item's slots.
    pub landed: usize,
    /// Every row landed.
    pub done: bool,
}

impl Request {
    /// The runner still has to compute and return the prompt's logprobs.
    pub fn owes_prompt_logprobs(&self) -> bool {
        self.extras.prompt_logprobs >= 0 && !self.prompt_logprobs_sent
    }

    /// The prompt, once, if the front end does not know it: for the row
    /// carrying the request's first token.
    pub fn take_prompt(&mut self) -> Option<Vec<i32>> {
        std::mem::take(&mut self.extras.report_prompt).then(|| self.tokens[..self.raw_prompt_len].to_vec())
    }

    /// The prompt's cache usage, once: for the row carrying the request's
    /// first token.
    pub fn take_prompt_cache(&mut self) -> Option<(u32, u32)> {
        self.prompt_cache_sent = true;
        self.prompt_cache.take()
    }

    pub fn new(
        seq_id: u64,
        tokens: Vec<i32>,
        finish_tokens: Vec<i32>,
        output_len: usize,
        ignore_eos: bool,
        extras: Extras,
    ) -> Self {
        let n = tokens.len();
        let arrivals = extras.remote_spans.iter().map(|&(from, to)| Some(Arrival { from, to, landed: 0, done: false }));
        let media = extras
            .media
            .iter()
            .zip(arrivals.chain(std::iter::repeat(None)))
            .map(|(&(key, rows, start, end), arrival)| MediaUse {
                key,
                rows,
                start,
                end,
                item: None,
                wanted: false,
                new: false,
                arrival,
            })
            .collect();
        let mut req = Self {
            seq_id,
            tokens,
            pending: 0,
            drafts: Vec::new(),
            raw_prompt_len: n,
            prompt_len: n,
            output_len,
            finish_tokens,
            ignore_eos,
            computed: 0,
            to_compute: 0,
            shared_prefix_end: 0,
            branched: false,
            last_snapshot: None,
            page_table: Vec::new(),
            epoch: 0,
            hashes: Vec::new(),
            retired: false,
            sent_epoch: None,
            table_row: None,
            table_sent: 0,
            spec_pending: false,
            launches: 0,
            pending_boundary: None,
            state: Vec::new(),
            window_tokens: 0,
            extras,
            penalty_row: 0,
            prompt_logprobs_sent: false,
            prefill_limit: None,
            media,
            prompt_cache: None,
            prompt_cache_sent: false,
        };
        req.prefill_limit = req.arrival_limit();
        req
    }

    /// How far prefill may go while an outside encoder's rows are still
    /// landing: up to the first placeholder whose row has not (an item
    /// with none landed stops at its expansion's start). `None` once every
    /// row is in.
    pub fn arrival_limit(&self) -> Option<usize> {
        let pos = &self.extras.layout.pos;
        self.media
            .iter()
            .filter_map(|m| {
                let a = m.arrival.filter(|a| !a.done)?;
                Some(match a.landed {
                    0 => a.from,
                    n if n >= m.rows => a.to,
                    n => pos[pos.partition_point(|&p| (p as usize) < m.start) + n] as usize,
                })
            })
            .min()
    }

    /// Rows `[0, rows)` of item `idx` landed (`done`: all of them); the
    /// prefill bound follows.
    pub fn note_arrival(&mut self, idx: usize, rows: usize, done: bool) {
        if let Some(a) = self.media.get_mut(idx).and_then(|m| m.arrival.as_mut()) {
            a.landed = rows;
            a.done = done;
        }
        self.prefill_limit = self.arrival_limit();
    }

    /// Committed plus pending tokens.
    pub fn len(&self) -> usize {
        self.tokens.len() + self.pending
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn computed_prompt(&self) -> bool {
        self.computed >= self.prompt_len
    }

    pub fn seq_len(&self) -> usize {
        self.computed + self.to_compute
    }

    pub fn generated(&self) -> usize {
        self.len() - self.raw_prompt_len
    }

    /// Id of position `i` for prefix hashing.
    fn hash_id(&self, i: usize) -> i64 {
        match &self.extras.hash_prompt {
            Some(ids) if i < ids.len() => ids[i],
            _ => self.tokens[i] as i64,
        }
    }

    pub fn canary(&self) -> Vec<i64> {
        (0..self.tokens.len().min(CANARY_LEN)).map(|i| self.hash_id(i)).collect()
    }

    /// Hash of the first `idx + 1` complete pages.
    pub fn page_hash(&mut self, page_size: usize, idx: usize) -> isize {
        assert!((idx + 1) * page_size <= self.tokens.len(), "hash requires committed pages");
        while self.hashes.len() <= idx {
            let i = self.hashes.len();
            let prev = if i == 0 { 0 } else { self.hashes[i - 1] };
            let ids: Vec<i64> = (i * page_size..(i + 1) * page_size).map(|j| self.hash_id(j)).collect();
            self.hashes.push(page_hash(prev, ids));
        }
        self.hashes[idx] as isize
    }

    /// Drop cached progress so the whole history is prefilled again.
    pub fn preempt(&mut self) {
        debug_assert_eq!(self.pending, 0, "preempting a request with launched output");
        debug_assert!(self.state.is_empty(), "preempting a request that holds state");
        self.epoch += 1;
        self.computed = 0;
        self.to_compute = 0;
        self.prompt_len = self.len();
        self.page_table.clear();
        self.shared_prefix_end = 0;
        self.last_snapshot = None;
        self.spec_pending = false;
        self.pending_boundary = None;
        self.drafts.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[t, s, IMG x 2, e, t, s, IMG x 2, e]` behind a text token: one video
    /// of two frame groups (rows 0-3 at 3, 4, 8, 9), filled from outside.
    fn video_request() -> Request {
        let extras = Extras {
            media: vec![(7, 4, 3, 10)],
            layout: MediaLayout { pos: vec![3, 4, 8, 9], item: vec![0; 4], row: vec![0, 1, 2, 3], segments: Vec::new() },
            remote_spans: vec![(1, 11)],
            ..Extras::default()
        };
        Request::new(1, vec![0; 12], vec![], 4, false, extras)
    }

    #[test]
    fn prefill_waits_for_each_row_of_an_outside_item() {
        let mut req = video_request();
        // Nothing landed: not even the markers before the first frame.
        assert_eq!(req.prefill_limit, Some(1));
        req.note_arrival(0, 2, false);
        assert_eq!(req.prefill_limit, Some(8));
        req.note_arrival(0, 4, false);
        assert_eq!(req.prefill_limit, Some(11));
        req.note_arrival(0, 4, true);
        assert_eq!(req.prefill_limit, None);
    }

    #[test]
    fn media_the_runner_encodes_never_bound_prefill() {
        let extras = Extras {
            media: vec![(7, 2, 1, 3)],
            layout: MediaLayout { pos: vec![1, 2], item: vec![0; 2], row: vec![0, 1], segments: Vec::new() },
            ..Extras::default()
        };
        let mut req = Request::new(1, vec![0; 4], vec![], 4, false, extras);
        assert_eq!(req.prefill_limit, None);
        req.note_arrival(0, 1, false);
        assert_eq!(req.prefill_limit, None);
    }
}
