//! What the core hands the runner each step, and what it reports to clients.

pub use crate::kv::StateOp;
use crate::mm_rows::MmRows;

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
    /// Request id of each row.
    pub seq: Vec<u64>,
    /// Device page-table row of each row and the pages it holds (empty
    /// when the runner owns rows).
    pub row: Vec<u32>,
    pub row_pages: Vec<u32>,
    /// Each row's request sampling inputs (with rows): temperature and
    /// top-p as `f32` bits, top-k.
    pub sampling: Vec<(u32, u32, i32)>,
    /// Each row's repetition penalty as `f32` bits (with rows; 1 for none),
    /// and the row of the runner's penalty pool its request holds (0 for
    /// none). A pool row passes to a later request once its holder is
    /// released.
    pub penalty: Vec<u32>,
    pub penalty_row: Vec<u32>,
    /// Each row's multimodal rotary position offset (with rows).
    pub mrope_delta: Vec<i64>,
    /// Each verify row's first query token when the host knows it (with
    /// rows; 0 for other rows and for a chained row, whose token only the
    /// device holds).
    pub anchor: Vec<i32>,
    /// Recurrent-state blocks a row's request holds (with rows; 0 without
    /// recurrent state), and each row's blocks, packed by row. The first
    /// holds the request's committed state; a verify step writes its
    /// token `t`'s state into block `t`.
    pub state_width: usize,
    pub row_state: Vec<u32>,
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
    /// Per row: the token after its query when the row samples nothing (a
    /// prefill chunk short of the prompt end), else -1.
    pub next: Vec<i32>,
    /// Per row: top tokens to report with the sampled token's logprob (-1:
    /// none), and with each prompt token's logprob while the prompt's are
    /// still owed (-1: none).
    pub logprobs: Vec<i32>,
    pub prompt_logprobs: Vec<i32>,
    /// Per row of a chained speculative step: the verify row's row in the
    /// device state the step in flight leaves (-1 elsewhere).
    pub prev_row: Vec<i32>,
    /// Host-known input tokens, packed by row.
    pub tokens: Vec<i32>,
    /// Requests seen for the first time: `(req, seq_id)`.
    pub admitted: Vec<(u32, u64)>,
    /// Applied in order before the forward.
    pub state_ops: Vec<StateOp>,
    /// Per row: snapshot block that receives the row's state at token
    /// `snapshot_end[i]`, or -1. Empty without recurrent state.
    pub snapshot: Vec<i32>,
    /// Per row: the sequence length whose state the snapshot captures (the
    /// row end, or a grid point inside the row); 0 without a snapshot.
    pub snapshot_end: Vec<u32>,
    /// Request slots whose pages were released; the slot may be reused by a
    /// later `admitted` entry.
    pub released: Vec<u32>,
    /// Media items this step encodes: `(req, item, slots)`, item `item` of
    /// the request's prompt, its row `j` at row `j % rows_per_slot` of slot
    /// `slots[j / rows_per_slot]`. The runner writes them before the forward.
    pub mm_alloc: Vec<(u32, u32, Vec<u32>)>,
    /// For a multimodal model's step with prefill rows: the rotary
    /// positions, placeholder masks and media slots its rows read. `None`
    /// when the runner embeds every token from its id (see
    /// [`crate::mm_rows::build`]).
    pub mm: Option<MmRows>,
    /// Rows whose request's prompt shows media, decode rows included.
    pub media_rows: usize,
    /// Media slots to zero, released after earlier steps read them. Before
    /// the forward the runner zeroes them, then applies `state_ops` (a
    /// restore may land on their pages), then encodes `mm_alloc` (a reset
    /// may cover pages a claim reuses).
    pub mm_zero: Vec<u32>,
}

impl BatchPlan {
    pub fn num_rows(&self) -> usize {
        self.req.len()
    }
}

/// A sampled token's logprob, then the ids and logprobs of the top tokens.
pub type LogprobRow = (f64, Vec<u32>, Vec<f64>);
/// A prompt position: its token, the token's logprob, then the ids and
/// logprobs of the top tokens. The first position has none.
pub type PromptLogprob = Option<(u32, f64, Vec<u32>, Vec<f64>)>;

/// What the runner returns for a launched step, per row.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Collected {
    /// The committed tokens (empty for a row that samples nothing).
    pub rows: Vec<Vec<i32>>,
    /// The sampled token's logprobs, for rows that asked; may be empty.
    pub logprobs: Vec<Option<LogprobRow>>,
    /// The whole prompt's logprobs, for rows that completed a prompt that
    /// asked for them; may be empty.
    pub prompt: Vec<Option<Vec<PromptLogprob>>>,
}

impl Collected {
    pub fn tokens(rows: Vec<Vec<i32>>) -> Self {
        Collected { rows, ..Default::default() }
    }

    /// Row `i`'s per-token extras, moved out.
    pub fn take_extras(&mut self, i: usize) -> (Option<LogprobRow>, Option<Vec<PromptLogprob>>) {
        (
            self.logprobs.get_mut(i).and_then(Option::take),
            self.prompt.get_mut(i).and_then(Option::take),
        )
    }
}

/// Client-visible results, in the order they were produced.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Output {
    /// Requests that produced tokens, with the tokens of each.
    pub seq_ids: Vec<u64>,
    pub tokens: Vec<Vec<i32>>,
    /// Requests that are finished, aborted or rejected.
    pub free_ids: Vec<u64>,
    /// Terminal errors, keyed by request.
    pub errors: Vec<(u64, String)>,
    /// Per row of `seq_ids`, the sampled token's logprobs; shorter when the
    /// last rows have none.
    pub logprobs: Vec<Option<LogprobRow>>,
    /// Whole-prompt logprobs, each sent with the request's first token.
    pub prompt_logprobs: Vec<(u64, Vec<PromptLogprob>)>,
    /// Per request, prompt tokens read from and newly written to the prefix
    /// cache, each sent with the request's first token.
    pub prompt_cache: Vec<(u64, u32, u32)>,
    /// Prompts the front end does not know (expanded after it submitted
    /// them), each sent with the request's first token.
    pub prompts: Vec<(u64, Vec<i32>)>,
}

impl Output {
    /// One request's committed tokens with their extras.
    pub fn push_row(
        &mut self,
        seq_id: u64,
        tokens: Vec<i32>,
        (logprobs, prompt): (Option<LogprobRow>, Option<Vec<PromptLogprob>>),
    ) {
        if logprobs.is_some() {
            self.logprobs.resize(self.seq_ids.len(), None);
            self.logprobs.push(logprobs);
        }
        if let Some(prompt) = prompt {
            self.prompt_logprobs.push((seq_id, prompt));
        }
        self.seq_ids.push(seq_id);
        self.tokens.push(tokens);
    }

    pub fn push_prompt_cache(&mut self, seq_id: u64, usage: Option<(u32, u32)>) {
        if let Some((cached, created)) = usage {
            self.prompt_cache.push((seq_id, cached, created));
        }
    }

    pub fn push_prompt(&mut self, seq_id: u64, prompt: Option<Vec<i32>>) {
        if let Some(prompt) = prompt {
            self.prompts.push((seq_id, prompt));
        }
    }

    pub fn is_empty(&self) -> bool {
        self.seq_ids.is_empty() && self.free_ids.is_empty() && self.errors.is_empty()
    }
}

/// Words in the header of an encoded plan; see [`BatchPlan::encode`].
pub const PLAN_HEADER: usize = 22;
/// Layout version, the header's first word.
pub const PLAN_VERSION: i64 = 18;

/// A staged step's lengths as the runner's host reads them (`i32`, two to
/// a word, the last word padded): each row's ctx, qlen, pages and sequence
/// length (`ctx + qlen`), the query starts (`rows + 1`), then the longest
/// sequence, the longest query and the page-table width (the most pages of
/// a row, at least 1).
fn lens_words(ctx: &[i64], qlen: &[i64], pages: &[i64]) -> Vec<i64> {
    let n = ctx.len();
    let mut halves: Vec<i32> = Vec::with_capacity(5 * n + 5);
    halves.extend(ctx.iter().map(|&x| x as i32));
    halves.extend(qlen.iter().map(|&x| x as i32));
    halves.extend(pages.iter().map(|&x| x as i32));
    halves.extend((0..n).map(|i| (ctx[i] + qlen[i]) as i32));
    let mut start = 0i64;
    halves.push(0);
    for &q in qlen {
        start += q;
        halves.push(start as i32);
    }
    let max_seq = (0..n).map(|i| ctx[i] + qlen[i]).max().unwrap_or(0);
    let max_query = qlen.iter().copied().max().unwrap_or(0);
    let cols = pages.iter().copied().max().unwrap_or(0).max(1);
    halves.extend_from_slice(&[max_seq as i32, max_query as i32, cols as i32]);
    if halves.len() % 2 == 1 {
        halves.push(0);
    }
    halves.as_chunks::<2>().0.iter()
        .map(|p| ((p[1] as u32 as u64) << 32 | p[0] as u32 as u64) as i64)
        .collect()
}

/// Two `i32` in a word, `lo` first.
fn pair(lo: i64, hi: i64) -> i64 {
    ((hi as i32 as u32 as u64) << 32 | lo as i32 as u32 as u64) as i64
}

/// A staged step's recurrent-state rows, given each row's committed block
/// and its snapshot (`snapshot` empty or one block per row, -1 for none,
/// taken at `snapshot_end`).
///
/// On the device, two runs of rows: whether the row starts from cached
/// context, and the snapshot block that receives its state at the row end
/// (-1 for none, or for a snapshot inside the row). On the runner's host:
/// the numbers of checkpoints and of row-end copies; each row's checkpoint
/// inside the row (its offset in the row and its block, two `i32` in a
/// word, both -1 for none); then the rows with a row-end snapshot, their
/// committed blocks and their snapshot blocks (each a run of `rows` words,
/// the first `copies` used, the rest 0).
fn ssm_words(
    ctx: &[i64],
    qlen: &[i64],
    committed: &[i64],
    snapshot: &[i64],
    snapshot_end: &[i64],
) -> (Vec<i64>, Vec<i64>) {
    let n = ctx.len();
    let mut dev: Vec<i64> = ctx.iter().map(|&c| (c > 0) as i64).collect();
    let mut checkpoints = vec![pair(-1, -1); n];
    let mut num_checkpoints = 0;
    let (mut rows, mut src, mut dst) = (vec![0; n], vec![0; n], vec![0; n]);
    let mut copies = 0;
    for i in 0..n {
        let end = ctx[i] + qlen[i];
        let mut target = -1;
        if let Some(&block) = snapshot.get(i)
            && block >= 0
        {
            let point = snapshot_end[i];
            assert!(ctx[i] < point && point <= end,
                    "row {i} snapshots at {point}, outside ({}, {end}]", ctx[i]);
            if point == end {
                target = block;
                (rows[copies], src[copies], dst[copies]) = (i as i64, committed[i], block);
                copies += 1;
            } else {
                checkpoints[i] = pair(point - ctx[i], block);
                num_checkpoints += 1;
            }
        }
        dev.push(target);
    }
    let mut host = Vec::with_capacity(2 + 4 * n);
    host.extend_from_slice(&[num_checkpoints, copies as i64]);
    host.extend(checkpoints);
    host.extend(rows);
    host.extend(src);
    host.extend(dst);
    (dev, host)
}

impl BatchPlan {
    /// The plan as little-endian `i64` words, the runner's view of a step.
    ///
    /// Header (`PLAN_HEADER` words): version, step, num_decode,
    /// decode_width, chain, rows, host tokens, staged (0/1), staged ids,
    /// table writes, admitted, state ops,
    /// snapshots, released, table rows, state width, media-encode words,
    /// media-row words, media zeroes, rotary-position words, media-input
    /// words, rows of requests with media.
    ///
    /// Then the device section, one contiguous run the runner uploads as
    /// is: the table writes (`rows, cols, pages`), each row's
    /// `last_token` slot (`req + 1`), and for a staged step the row meta
    /// (`ctx, qlen, start, table row, pages, anchor, mrope delta, accepted`
    /// per row; `accepted` is 1 on a verify row, which resumes from its
    /// committed state, and 0 elsewhere), the input
    /// ids (`-(req + 1)` names `last_token[req]`), the query start
    /// offsets, and the sampling inputs (temperature and top-p as `f32`,
    /// top-k as `i32`, the repetition penalty as `f32` and its penalty-pool
    /// row, each a run of rows, packed two to a word), then
    /// each row's `state width` recurrent-state blocks and, with recurrent
    /// state, the device runs of [`ssm_words`]. Last, with media rows
    /// (see [`MmRows`]): with mrope, the `[3, tokens]` rotary positions of
    /// every row; then the placeholder mask of the prefill tokens, a byte
    /// per token (`MEDIA`, `STRAY` or 0), eight to a word; each placeholder's media slot, then its
    /// row in the slot; each MTP placeholder's batch position, slot and row
    /// in the slot, each a run.
    ///
    /// A step is staged when the core names device page-table rows.
    /// A verify row's ids are `-(req + 1)` and `width - 1` zeros: the
    /// runner replaces them with the anchor token and the drafts, and its
    /// `ctx` with the accepted length, on the device.
    ///
    /// Then the host section: req, row, ctx, qlen, device_input, samples, next,
    /// logprobs, prompt logprobs, prev row, seq, tokens, admitted `(req, seq_id)` pairs, state ops
    /// `(src, dst)` (`src` -1 for a reset), snapshot, snapshot end, released,
    /// media encodes (`req, item, n, n slots` each), media rows, media
    /// zeroes, and for a staged step the lengths (see [`lens_words`]) and,
    /// with recurrent state, the snapshot rows (see [`ssm_words`]).
    /// Media rows, present with prefill rows to embed: the
    /// placeholders and MTP placeholders of the step, flags (1: an MTP
    /// input waits for an encoder, 2: a placeholder's item holds no slots,
    /// 4: a prompt without media shows a placeholder id, 8: the MTP head
    /// reads media rows),
    /// then per prefill row its placeholders, then its MTP input's (-1:
    /// none, -2: waiting).
    pub fn encode(&self) -> Vec<u8> {
        let n = self.req.len();
        let verify = if self.decode_width > 1 { self.num_decode } else { 0 };
        let staged = !self.row.is_empty();
        let ids_of = |i: usize| -> usize {
            if i < verify {
                self.decode_width
            } else if self.device_input[i] {
                1
            } else {
                self.qlen[i] as usize
            }
        };
        let num_ids: usize = if staged { (0..n).map(ids_of).sum() } else { 0 };
        let mut w: Vec<i64> = Vec::with_capacity(PLAN_HEADER + 26 * n + self.tokens.len() + 2 * num_ids);
        w.extend_from_slice(&[
            PLAN_VERSION,
            self.step as i64,
            self.num_decode as i64,
            self.decode_width as i64,
            self.chain as i64,
            n as i64,
            self.tokens.len() as i64,
            staged as i64,
            num_ids as i64,
            self.table_row.len() as i64,
            self.admitted.len() as i64,
            self.state_ops.len() as i64,
            self.snapshot.len() as i64,
            self.released.len() as i64,
            self.row.len() as i64,
            if staged { self.state_width as i64 } else { 0 },
            self.mm_alloc.iter().map(|(_, _, s)| 3 + s.len()).sum::<usize>() as i64,
            self.mm.as_ref().map_or(0, |m| 3 + 2 * m.visual.len()) as i64,
            self.mm_zero.len() as i64,
            self.mm.as_ref().map_or(0, |m| m.positions.len()) as i64,
            self.mm.as_ref().map_or(0, |m| {
                m.mask.len().div_ceil(8) + 2 * m.slot.len() + 3 * m.mtp_idx.len()
            }) as i64,
            self.media_rows as i64,
        ]);
        debug_assert_eq!(w.len(), PLAN_HEADER);
        let lens: (Vec<i64>, Vec<i64>) = (
            self.ctx.iter().map(|&x| x as i64).collect(),
            self.qlen.iter().map(|&x| x as i64).collect(),
        );
        let mut ssm_host = Vec::new();
        // Device section.
        w.extend(self.table_row.iter().map(|&x| x as i64));
        w.extend(self.table_col.iter().map(|&x| x as i64));
        w.extend(self.table_page.iter().map(|&x| x as i64));
        w.extend(self.req.iter().map(|&r| r as i64 + 1));
        if staged {
            let mut start = 0i64;
            for i in 0..n {
                let qlen = self.qlen[i] as i64;
                w.extend_from_slice(&[
                    self.ctx[i] as i64, qlen, start, self.row[i] as i64,
                    self.row_pages[i] as i64, self.anchor[i] as i64, self.mrope_delta[i],
                    (i < verify) as i64,
                ]);
                start += qlen;
            }
            let mut at = 0usize;
            for i in 0..n {
                if i < verify {
                    w.push(-(self.req[i] as i64 + 1));
                    w.extend(std::iter::repeat_n(0, self.decode_width - 1));
                } else if self.device_input[i] {
                    w.push(-(self.req[i] as i64 + 1));
                } else {
                    let q = self.qlen[i] as usize;
                    w.extend(self.tokens[at..at + q].iter().map(|&t| t as i64));
                    at += q;
                }
            }
            let mut start = 0i64;
            w.push(0);
            for i in 0..n {
                start += self.qlen[i] as i64;
                w.push(start);
            }
            debug_assert_eq!(self.penalty.len(), n);
            debug_assert_eq!(self.penalty_row.len(), n);
            let mut halves: Vec<u32> = Vec::with_capacity(5 * n + 1);
            halves.extend(self.sampling.iter().map(|s| s.0));
            halves.extend(self.sampling.iter().map(|s| s.1));
            halves.extend(self.sampling.iter().map(|s| s.2 as u32));
            halves.extend_from_slice(&self.penalty);
            halves.extend_from_slice(&self.penalty_row);
            if halves.len() % 2 == 1 {
                halves.push(0);
            }
            w.extend(halves.chunks(2).map(|p| ((p[1] as u64) << 32 | p[0] as u64) as i64));
            debug_assert_eq!(self.row_state.len(), n * self.state_width);
            w.extend(self.row_state.iter().map(|&b| b as i64));
            if self.state_width > 0 {
                let committed: Vec<i64> = self.row_state.iter().step_by(self.state_width)
                    .map(|&b| b as i64).collect();
                let snapshot: Vec<i64> = self.snapshot.iter().map(|&x| x as i64).collect();
                let snapshot_end: Vec<i64> = self.snapshot_end.iter().map(|&x| x as i64).collect();
                let (dev, host) = ssm_words(&lens.0, &lens.1, &committed, &snapshot, &snapshot_end);
                w.extend(dev);
                ssm_host = host;
            }
        }
        if let Some(mm) = &self.mm {
            w.extend_from_slice(&mm.positions);
            w.extend(mm.mask.chunks(8).map(|c| {
                let mut b = [0u8; 8];
                b[..c.len()].copy_from_slice(c);
                i64::from_le_bytes(b)
            }));
            for run in [&mm.slot, &mm.off, &mm.mtp_idx, &mm.mtp_slot, &mm.mtp_off] {
                w.extend_from_slice(run);
            }
        }
        // Host section.
        w.extend(self.req.iter().map(|&x| x as i64));
        w.extend(self.row.iter().map(|&x| x as i64));
        w.extend(self.ctx.iter().map(|&x| x as i64));
        w.extend(self.qlen.iter().map(|&x| x as i64));
        w.extend(self.device_input.iter().map(|&x| x as i64));
        w.extend(self.samples.iter().map(|&x| x as i64));
        w.extend(self.next.iter().map(|&x| x as i64));
        w.extend(self.logprobs.iter().map(|&x| x as i64));
        w.extend(self.prompt_logprobs.iter().map(|&x| x as i64));
        w.extend(self.prev_row.iter().map(|&x| x as i64));
        w.extend(self.seq.iter().map(|&x| x as i64));
        w.extend(self.tokens.iter().map(|&x| x as i64));
        for &(req, seq_id) in &self.admitted {
            w.extend_from_slice(&[req as i64, seq_id as i64]);
        }
        for op in &self.state_ops {
            match *op {
                StateOp::Reset(dst) => w.extend_from_slice(&[-1, dst as i64]),
                StateOp::Restore { src, dst } => w.extend_from_slice(&[src as i64, dst as i64]),
            }
        }
        w.extend(self.snapshot.iter().map(|&x| x as i64));
        debug_assert_eq!(self.snapshot_end.len(), self.snapshot.len());
        w.extend(self.snapshot_end.iter().map(|&x| x as i64));
        w.extend(self.released.iter().map(|&x| x as i64));
        for (req, item, slots) in &self.mm_alloc {
            w.extend_from_slice(&[*req as i64, *item as i64, slots.len() as i64]);
            w.extend(slots.iter().map(|&x| x as i64));
        }
        if let Some(mm) = &self.mm {
            let waiting = mm.mtp.contains(&-2) as i64;
            let missing = (mm.slot.contains(&-1) || mm.mtp_slot.contains(&-1)) as i64;
            let stray = mm.mask.contains(&crate::mm_rows::STRAY) as i64;
            let mtp = mm.mtp.iter().any(|&c| c != -1) as i64;
            w.extend_from_slice(&[mm.slot.len() as i64, mm.mtp_idx.len() as i64,
                                  waiting | missing << 1 | stray << 2 | mtp << 3]);
            w.extend_from_slice(&mm.visual);
            w.extend_from_slice(&mm.mtp);
        }
        w.extend(self.mm_zero.iter().map(|&x| x as i64));
        if staged {
            let pages: Vec<i64> = self.row_pages.iter().map(|&x| x as i64).collect();
            w.extend(lens_words(&lens.0, &lens.1, &pages));
            w.extend(ssm_host);
        }
        let mut out = Vec::with_capacity(8 * w.len());
        for x in w {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }
}

/// Rows of a step built on the host, for forwards the core does not plan
/// (warmup and graph capture, eager speculative forwards, DP fillers).
#[derive(Debug, Clone, Default)]
pub struct HostRows {
    /// Per row: cached context, then its input ids.
    pub ctx: Vec<i64>,
    pub ids: Vec<Vec<i64>>,
    /// Per row: device page-table row and the pages it holds.
    pub table: Vec<i64>,
    pub pages: Vec<i64>,
    /// `state_width` recurrent-state blocks per row, packed by row.
    pub state_width: usize,
    pub state: Vec<i64>,
    /// `int32 [5, n]` (see [`crate::sampling::pack`]).
    pub sampling: Vec<i32>,
    /// The leading `num_decode` rows verify, `decode_width` ids each.
    pub num_decode: usize,
    pub decode_width: usize,
    /// Empty, or per row the recurrent-state snapshot block (-1 for none)
    /// and the position it is taken at.
    pub snapshot: Vec<i64>,
    pub snapshot_end: Vec<i64>,
}

impl HostRows {
    /// The rows as a staged plan (the layout of [`BatchPlan::encode`]):
    /// the row meta `ctx, qlen, start, table row, pages` (the speculative
    /// columns 0), every row's ids, the query starts, the sampling runs,
    /// the state blocks and, with state, whether each row starts from
    /// cached context and its snapshot. No row names a request: the
    /// `last_token` slots and the host section's request fields are 0,
    /// `next`, logprobs, prompt logprobs and predecessor rows -1; then the
    /// snapshots, the lengths and the snapshot rows.
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let n = self.ctx.len();
        if self.ids.len() != n || self.table.len() != n || self.pages.len() != n {
            return Err(format!(
                "host rows: {n} contexts, {} id rows, {} table rows, {} page counts",
                self.ids.len(), self.table.len(), self.pages.len()));
        }
        if self.state.len() != n * self.state_width {
            return Err(format!("host rows: {} state blocks for {n} rows of {}",
                               self.state.len(), self.state_width));
        }
        if !self.snapshot.is_empty() && (self.snapshot.len() != n || self.snapshot_end.len() != n) {
            return Err(format!("host rows: {} snapshots, {} ends for {n} rows",
                               self.snapshot.len(), self.snapshot_end.len()));
        }
        if self.sampling.len() != 5 * n {
            return Err(format!("host rows: {} sampling words for {n} rows", self.sampling.len()));
        }
        let num_ids: usize = self.ids.iter().map(Vec::len).sum();
        let mut header = [0i64; PLAN_HEADER];
        header[0] = PLAN_VERSION;
        header[2] = self.num_decode as i64;
        header[3] = self.decode_width as i64;
        header[5] = n as i64;
        header[7] = 1;
        header[8] = num_ids as i64;
        header[12] = self.snapshot.len() as i64;
        header[15] = self.state_width as i64;
        let mut w: Vec<i64> = Vec::with_capacity(PLAN_HEADER + 22 * n + num_ids + self.state.len());
        w.extend_from_slice(&header);
        w.extend(std::iter::repeat_n(0, n));
        let mut start = 0i64;
        for i in 0..n {
            let qlen = self.ids[i].len() as i64;
            w.extend_from_slice(&[self.ctx[i], qlen, start, self.table[i], self.pages[i], 0, 0, 0]);
            start += qlen;
        }
        for row in &self.ids {
            w.extend_from_slice(row);
        }
        let mut start = 0i64;
        w.push(0);
        for row in &self.ids {
            start += row.len() as i64;
            w.push(start);
        }
        let mut halves: Vec<u32> = self.sampling.iter().map(|&x| x as u32).collect();
        if halves.len() % 2 == 1 {
            halves.push(0);
        }
        w.extend(halves.as_chunks::<2>().0.iter().map(|p| ((p[1] as u64) << 32 | p[0] as u64) as i64));
        w.extend_from_slice(&self.state);
        let qlen: Vec<i64> = self.ids.iter().map(|r| r.len() as i64).collect();
        let mut ssm_host = Vec::new();
        if self.state_width > 0 {
            let committed: Vec<i64> = self.state.iter().step_by(self.state_width).copied().collect();
            let (dev, host) = ssm_words(&self.ctx, &qlen, &committed, &self.snapshot, &self.snapshot_end);
            w.extend(dev);
            ssm_host = host;
        }
        // Host section: req, ctx, qlen, device_input, samples, then next,
        // logprobs, prompt logprobs, prev row, seq, the snapshots, the
        // lengths and the snapshot rows.
        w.extend(std::iter::repeat_n(0, 5 * n));
        w.extend(std::iter::repeat_n(-1, 4 * n));
        w.extend(std::iter::repeat_n(0, n));
        w.extend_from_slice(&self.snapshot);
        w.extend_from_slice(&self.snapshot_end);
        w.extend(lens_words(&self.ctx, &qlen, &self.pages));
        w.extend(ssm_host);
        Ok(w.iter().flat_map(|x| x.to_le_bytes()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halves(words: &[i64]) -> Vec<i32> {
        words.iter().flat_map(|&w| [w as i32, (w >> 32) as i32]).collect()
    }

    #[test]
    fn lens_carry_rows_starts_and_maxima() {
        let h = halves(&lens_words(&[3, 0], &[1, 5], &[1, 2]));
        assert_eq!(h, [3, 0, 1, 5, 1, 2, 4, 5, 0, 1, 6, 5, 5, 2]);
        // An odd count pads the last word; no pages still means one column.
        let h = halves(&lens_words(&[7], &[2], &[0]));
        assert_eq!(h, [7, 2, 0, 9, 0, 2, 9, 2, 1, 0]);
    }

    #[test]
    fn ssm_rows_split_row_end_copies_from_checkpoints() {
        // Row 0 snapshots at its end, row 1 inside, row 2 not at all.
        let (dev, host) = ssm_words(&[0, 16, 4], &[32, 40, 1], &[7, 8, 9], &[3, 5, -1], &[32, 48, 0]);
        assert_eq!(dev, [0, 1, 1, 3, -1, -1]);
        assert_eq!(host[..2], [1, 1]);
        assert_eq!(halves(&host[2..5]), [-1, -1, 32, 5, -1, -1]);
        assert_eq!(host[5..], [0, 0, 0, 7, 0, 0, 3, 0, 0]);
        // Without snapshots: no work, every row's target -1.
        let (dev, host) = ssm_words(&[0, 2], &[1, 1], &[1, 2], &[], &[]);
        assert_eq!(dev, [0, 1, -1, -1]);
        assert_eq!(host[..2], [0, 0]);
    }

    #[test]
    #[should_panic(expected = "outside")]
    fn ssm_snapshot_outside_its_row_is_a_bug() {
        ssm_words(&[8], &[4], &[1], &[2], &[8]);
    }

    #[test]
    fn host_rows_end_with_their_lens() {
        let rows = HostRows {
            ctx: vec![4, 0],
            ids: vec![vec![1], vec![2, 3, 4]],
            table: vec![0, 1],
            pages: vec![1, 1],
            sampling: vec![0; 10],
            ..Default::default()
        };
        let bytes = rows.encode().unwrap();
        let words: Vec<i64> = bytes.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b)).collect();
        let tail = halves(&words[words.len() - 7..]);
        assert_eq!(tail, [4, 0, 1, 3, 1, 1, 5, 3, 0, 1, 4, 5, 3, 1]);
    }
}
