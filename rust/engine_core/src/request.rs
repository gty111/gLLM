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
pub fn page_hash(prev: u64, tokens: &[i32]) -> u64 {
    let mut h = mix(prev ^ HASH_SEED);
    for &t in tokens {
        h = mix(h ^ (t as u32 as u64));
    }
    h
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
    /// Page-table delta cursor for plans: pages and epoch already sent.
    pub sent_pages: usize,
    pub sent_epoch: Option<u64>,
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
    /// `state` was sent to the runner.
    pub state_sent: bool,
}

impl Request {
    pub fn new(
        seq_id: u64,
        tokens: Vec<i32>,
        finish_tokens: Vec<i32>,
        output_len: usize,
        ignore_eos: bool,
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
            sent_pages: 0,
            sent_epoch: None,
            spec_pending: false,
            launches: 0,
            pending_boundary: None,
            state: Vec::new(),
            state_sent: false,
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

    pub fn canary(&self) -> Vec<i64> {
        self.tokens.iter().take(CANARY_LEN).map(|&t| t as i64).collect()
    }

    /// Hash of the first `idx + 1` complete pages.
    pub fn page_hash(&mut self, page_size: usize, idx: usize) -> isize {
        assert!((idx + 1) * page_size <= self.tokens.len(), "hash requires committed pages");
        while self.hashes.len() <= idx {
            let i = self.hashes.len();
            let prev = if i == 0 { 0 } else { self.hashes[i - 1] };
            self.hashes.push(page_hash(prev, &self.tokens[i * page_size..(i + 1) * page_size]));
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
