//! Scheduling limits, fixed at construction.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleMethod {
    /// Decode first, then prefill into the remaining token budget.
    ChunkedPrefill,
    /// Like `ChunkedPrefill`, but skip decode while prefills wait and the
    /// decode reserve is free.
    SplitPd,
    /// Prefill first with a budget that shrinks as the cache fills.
    TokenThrottling,
}

impl ScheduleMethod {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "chunked_prefill" => Some(Self::ChunkedPrefill),
            "split_pd" => Some(Self::SplitPd),
            "token_throttling" => Some(Self::TokenThrottling),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateKind {
    /// Linear-attention (SSM) state: prefix snapshots, and verify
    /// checkpoints with speculative decoding.
    Ssm,
    /// Learned KV-compressor windows: one block per request and no
    /// snapshots, so a request always computes its prompt from the start.
    Compressor,
}

/// Per-request recurrent state kept in the same arena as the KV cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateConfig {
    pub kind: StateKind,
    /// Arena pages one state block spans.
    pub span: usize,
    /// Arena pages a request's speculative window spans (0: the runner does
    /// not speculate, or keeps none).
    pub window_span: usize,
    /// Prefix snapshots are taken only at multiples of this many KV pages.
    /// Used only with a prefix cache.
    pub snapshot_stride: usize,
    /// Required token alignment for an internal prefill snapshot, or zero
    /// when the runner can only export the state at the end of a forward.
    pub snapshot_alignment: usize,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Tokens per KV page.
    pub page_size: usize,
    /// Pages in the arena. A KV page spans `kv_span` of them.
    pub num_pages: usize,
    pub kv_span: usize,
    /// Recurrent state, for hybrid models.
    pub state: Option<StateConfig>,
    /// KV pages the runner keeps for itself (the graph-padding page); never
    /// handed to a request.
    pub reserved_pages: Vec<u32>,
    /// Retain finished prefixes for reuse.
    pub prefix_cache: bool,
    /// Maximum rows per batch.
    pub maxd: usize,
    /// Maximum prefill tokens per batch.
    pub maxp: usize,
    /// Maximum tokens per batch.
    pub max_num_batched_tokens: usize,
    /// Minimum prefill budget under token throttling.
    pub minp: usize,
    /// Token throttling spreads the waiting tokens over this many steps.
    pub iterp: usize,
    /// Starting and minimum share of a request's remaining output that the
    /// decode reserve assumes it will still produce.
    pub init_new_token_ratio: f64,
    pub min_new_token_ratio: f64,
    pub method: ScheduleMethod,
    pub pp_size: usize,
    pub world_size: usize,
    /// Draft tokens per speculative step; 0 disables speculation.
    pub spec_k: usize,
    /// Largest decode batch that speculates; 0 means no limit.
    pub spec_max_batch: usize,
    /// Longest sequence a request's pages may cover; 0 for no limit.
    pub max_len: usize,
    /// Launched steps that may stay uncollected.
    pub collect_lag: usize,
    /// Rows of the runner's device page table. Each request holding pages
    /// owns one while it does; 0 leaves rows to the runner.
    pub table_rows: usize,
}

impl Config {
    /// Whether a pipeline speculates. Its last stage then drafts for the
    /// next step of every row that samples, right after sampling it, so the
    /// host has the drafts of each verify row (see `sched/pipeline.rs`).
    pub fn drafts_ahead(&self) -> bool {
        self.spec_k > 0 && self.pp_size > 1
    }

    /// Query tokens of a verify row, 1 without speculation.
    pub fn verify_width(&self) -> usize {
        1 + self.spec_k
    }

    /// Groups the running requests are split into, each launched as a step
    /// of its own.
    pub fn cohorts(&self) -> usize {
        // A speculating pipeline launches a request again only once the host
        // has its last step: one group more than stages hides that trip.
        self.pp_size.max(1) + self.drafts_ahead() as usize
    }

    /// Query tokens reserved per decode row for `num_decode` rows: the
    /// verify window when such a batch may speculate, else one.
    pub fn reservation_width(&self, num_decode: usize) -> usize {
        let width = self.verify_width();
        if self.spec_k == 0
            || num_decode == 0
            || (self.spec_max_batch > 0 && num_decode > self.spec_max_batch)
            || width > self.max_num_batched_tokens
        {
            1
        } else {
            width
        }
    }
}
