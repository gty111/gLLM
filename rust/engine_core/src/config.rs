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

#[derive(Clone, Debug)]
pub struct Config {
    /// Tokens per KV page.
    pub page_size: usize,
    /// KV pages in the arena.
    pub num_pages: usize,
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
}
