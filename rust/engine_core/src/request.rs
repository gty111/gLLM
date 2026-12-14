//! One request's progress. Only the core mutates it.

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
    /// Encoded media rows of the prompt (one per placeholder token) and the
    /// position after its last placeholder. While a prefill has not passed
    /// that position the request holds arena slots for the rows.
    pub mm_rows: usize,
    pub mm_end: usize,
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
            mm_rows: 0,
            mm_end: 0,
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
    /// Working recurrent-state blocks: the running state, then the verify
    /// checkpoints of a speculative step. Empty without recurrent state.
    pub state: Vec<u32>,
    /// The same blocks in allocation order, which freeing follows: a
    /// verify reorders `state`.
    pub state_alloc: Vec<u32>,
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
    /// Arena slots holding the prompt's encoded media rows, in row order,
    /// from the prefill that first needs them until the prompt is computed
    /// or the request retires; kept across a preemption. `mm_fresh` until a
    /// plan has told the runner to encode into them. `mm_remote` slots an
    /// encoder filled before admission stay until the request retires: a
    /// recompute after a preemption cannot encode them again.
    pub mm_slots: Vec<u32>,
    pub mm_fresh: bool,
    pub mm_remote: bool,
}

impl Request {
    /// The runner still has to compute and return the prompt's logprobs.
    pub fn owes_prompt_logprobs(&self) -> bool {
        self.extras.prompt_logprobs >= 0 && !self.prompt_logprobs_sent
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
        Self {
            seq_id,
            tokens,
            pending: 0,
            raw_prompt_len: n,
            prompt_len: n,
            output_len,
            finish_tokens,
            ignore_eos,
            computed: 0,
            to_compute: 0,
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
            state_alloc: Vec::new(),
            extras,
            penalty_row: 0,
            prompt_logprobs_sent: false,
            prefill_limit: None,
            mm_slots: Vec::new(),
            mm_fresh: false,
            mm_remote: false,
        }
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
        self.spec_pending = false;
        self.pending_boundary = None;
    }
}
