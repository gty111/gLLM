//! Steps the scheduler does not plan, for forwards that compute no request's
//! token: warm-up and graph capture, the filler of an idle DP replica, and
//! the eager forwards of a draft chain. They are [`BatchPlan`]s like any
//! other, so the runner stages every forward the same way.

use crate::plan::BatchPlan;

/// The id of every input token: the forward's shape is all that matters, or
/// (in a draft chain) the head takes its token from the device.
const TOKEN: i32 = 1;

/// Rows on the page table's reserved row, whose pages and recurrent state
/// belong to no request.
#[derive(Debug, Clone)]
pub struct Padding {
    pub row: u32,
    pub page_size: u32,
    /// Columns of the page table.
    pub max_pages: u32,
    /// The padding recurrent-state slots, one of each kind a row has.
    pub state: Vec<u32>,
}

impl Padding {
    /// `decodes` rows of `width` tokens after one cached token (verify rows
    /// if `width` is above 1), then a whole prompt of each length in
    /// `prefills`.
    pub fn step(&self, decodes: usize, width: u32, prefills: &[u32]) -> BatchPlan {
        let mut ctx = vec![1; decodes];
        ctx.resize(decodes + prefills.len(), 0);
        let mut qlen = vec![width; decodes];
        qlen.extend(prefills);
        let pages = ctx.iter().zip(&qlen)
            .map(|(&c, &q)| (c + q).div_ceil(self.page_size).clamp(1, self.max_pages))
            .collect();
        let n = ctx.len();
        rows(decodes, width as usize, ctx, qlen, vec![self.row; n], pages, self.state.repeat(n))
    }
}

/// One token per row after `ctx` cached ones, over the page-table rows
/// (`row`, `pages`) and the recurrent-state slots (`state`, packed by row)
/// that a planned step gave the same requests.
pub fn draft_step(
    ctx: Vec<u32>, row: Vec<u32>, pages: Vec<u32>, state: Vec<u32>, mrope_delta: Vec<i64>,
) -> Result<BatchPlan, String> {
    let n = ctx.len();
    if n == 0 || row.len() != n || pages.len() != n || mrope_delta.len() != n || !state.len().is_multiple_of(n) {
        return Err(format!("{n} contexts, {} table rows, {} page counts and {} state blocks do not make a batch",
                           row.len(), pages.len(), state.len()));
    }
    Ok(BatchPlan { mrope_delta, ..rows(n, 1, ctx, vec![1; n], row, pages, state) })
}

/// Rows that name no request and sample nothing.
fn rows(
    num_decode: usize, decode_width: usize, ctx: Vec<u32>, qlen: Vec<u32>,
    row: Vec<u32>, row_pages: Vec<u32>, row_state: Vec<u32>,
) -> BatchPlan {
    let n = ctx.len();
    let verify = if decode_width > 1 { num_decode } else { 0 };
    let suffix: u32 = qlen[verify..].iter().sum();
    let one = 1f32.to_bits();
    BatchPlan {
        num_decode,
        decode_width,
        req: vec![0; n],
        seq: vec![0; n],
        sampling: vec![(one, one, 1); n],
        penalty: vec![one; n],
        penalty_row: vec![0; n],
        mrope_delta: vec![0; n],
        anchor: (0..n).map(|i| if i < verify { TOKEN } else { 0 }).collect(),
        drafts: vec![TOKEN; verify * (decode_width - 1)],
        state_width: row_state.len() / n.max(1),
        device_input: vec![false; n],
        samples: vec![false; n],
        next: vec![-1; n],
        logprobs: vec![-1; n],
        prompt_logprobs: vec![-1; n],
        prev_row: vec![-1; n],
        accepted: vec![0; n],
        tokens: vec![TOKEN; suffix as usize],
        ctx, qlen, row, row_pages, row_state,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn padding() -> Padding {
        Padding { row: 9, page_size: 16, max_pages: 3, state: vec![0, 3] }
    }

    #[test]
    fn padding_covers_the_shape_it_is_asked_for() {
        let step = padding().step(2, 4, &[33, 100]);
        assert_eq!((step.num_decode, step.decode_width), (2, 4));
        assert_eq!((&step.ctx[..], &step.qlen[..]), (&[1, 1, 0, 0][..], &[4, 4, 33, 100][..]));
        // Every row reads the reserved one, at most as wide as the table.
        assert_eq!((&step.row[..], &step.row_pages[..]), (&[9; 4][..], &[1, 1, 3, 3][..]));
        assert_eq!(step.row_state, [0, 3, 0, 3, 0, 3, 0, 3]);
        // A verify row's ids are its anchor and drafts, the others' tokens.
        assert_eq!((step.anchor.len(), step.drafts.len(), step.tokens.len()), (4, 6, 133));
        assert!(!step.samples.contains(&true));
        step.encode();
        let decode = padding().step(3, 1, &[]);
        assert_eq!((decode.drafts.len(), decode.tokens.len()), (0, 3));
        decode.encode();
    }

    #[test]
    fn a_draft_step_reads_its_requests_rows() {
        let step = draft_step(vec![4, 20], vec![7, 2], vec![1, 2], vec![5, 50, 6, 60], vec![0, -9]).unwrap();
        assert_eq!(step.mrope_delta, [0, -9]);
        assert_eq!((step.num_decode, step.decode_width, step.state_width), (2, 1, 2));
        assert_eq!((&step.row[..], &step.row_pages[..], &step.row_state[..]), (&[7, 2][..], &[1, 2][..], &[5, 50, 6, 60][..]));
        step.encode();
        assert!(draft_step(vec![4, 20], vec![7], vec![1, 2], vec![], vec![0; 2]).is_err());
        assert!(draft_step(vec![4, 20], vec![7, 2], vec![1, 2], vec![1], vec![0; 2]).is_err());
    }
}
