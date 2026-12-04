//! What the core hands the runner each step, and what it reports to clients.

pub use crate::kv::StateOp;

/// One step of work. Rows are the decode prefix followed by the prefill
/// suffix. Columns are per row.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchPlan {
    pub step: u64,
    pub num_decode: usize,
    /// Query tokens of a decode row: 1, or `1 + k` when the decode rows
    /// verify `k` drafts. A verify row's `ctx` is an upper bound; the
    /// device holds the accepted length of the step before.
    pub decode_width: usize,
    /// The decode rows continue the previous speculative step on the
    /// device without a host round trip.
    pub chain: bool,
    /// Request slot of each row.
    pub req: Vec<u32>,
    /// Device page-table row of each row and the pages it holds (empty
    /// when the runner owns rows).
    pub row: Vec<u32>,
    pub row_pages: Vec<u32>,
    /// Each row's request sampling inputs (with rows): temperature and
    /// top-p as `f32` bits, top-k.
    pub sampling: Vec<(u32, u32, i32)>,
    /// Device page-table writes before the step: `table[row][col] = page`.
    pub table_row: Vec<u32>,
    pub table_col: Vec<u32>,
    pub table_page: Vec<u32>,
    /// Tokens already in the KV cache.
    pub ctx: Vec<u32>,
    /// Query tokens this step.
    pub qlen: Vec<u32>,
    /// The row's first input is the request's previous sample, which only
    /// the device holds (`last_token[req]`); its other inputs are in `tokens`.
    pub device_input: Vec<bool>,
    /// The row produces an output token.
    pub samples: Vec<bool>,
    /// Host-known input tokens, packed by row.
    pub tokens: Vec<i32>,
    /// Requests seen for the first time: `(req, seq_id)`.
    pub admitted: Vec<(u32, u64)>,
    /// Page-table changes to apply before the step reads page tables.
    pub page_reset: Vec<u32>,
    pub page_req: Vec<u32>,
    pub page_offset: Vec<u32>,
    pub page_count: Vec<u32>,
    pub pages: Vec<u32>,
    /// Recurrent state. Requests whose working blocks changed: `state_req[i]`
    /// now owns the `state_blocks` run `i`, every run the same length.
    pub state_req: Vec<u32>,
    pub state_blocks: Vec<u32>,
    /// Applied in order before the forward.
    pub state_ops: Vec<StateOp>,
    /// Per row: snapshot block that receives the row's final state, or -1.
    /// Empty without recurrent state.
    pub snapshot: Vec<i32>,
    /// Request slots whose pages were released; the slot may be reused by a
    /// later `admitted` entry.
    pub released: Vec<u32>,
}

impl BatchPlan {
    pub fn num_rows(&self) -> usize {
        self.req.len()
    }
}

/// Client-visible results, in the order they were produced.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Output {
    /// Requests that produced tokens, with the tokens of each.
    pub seq_ids: Vec<u64>,
    pub tokens: Vec<Vec<i32>>,
    /// Requests that are finished, aborted or rejected.
    pub free_ids: Vec<u64>,
    /// Terminal errors, keyed by request.
    pub errors: Vec<(u64, String)>,
    /// Some row belongs to a request whose outputs the worker completes.
    pub host: bool,
}

impl Output {
    pub fn is_empty(&self) -> bool {
        self.seq_ids.is_empty() && self.free_ids.is_empty() && self.errors.is_empty()
    }
}
