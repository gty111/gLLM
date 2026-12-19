//! What a multimodal step's prefill rows read: rotary positions,
//! placeholder masks and where each placeholder's encoded row lives.

use crate::request::Request;

/// Columns of a rotary segment table row: the item's first prompt
/// position, its grid `t, h, w`, and whether it is a video.
pub const SEGMENT_W: usize = 5;

/// How the runner embeds and positions a multimodal model's tokens.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MmRowsConfig {
    /// Token ids that stand for an encoded media row.
    pub placeholders: Vec<i32>,
    /// Three-axis rotary positions (`[3, n]`), from each prompt's segment
    /// table; otherwise the runner keeps plain positions.
    pub mrope: bool,
    /// Video frames per rotary time step.
    pub tokens_per_second: f64,
    /// The MTP head also embeds media rows, for its input shifted one
    /// token left.
    pub mtp: bool,
}

/// A prompt's placeholders, in prompt order: placeholder `k` at prompt
/// position `pos[k]` is row `row[k]` of media item `item[k]`; and its
/// rotary segment table, `SEGMENT_W` words per item.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediaLayout {
    pub pos: Vec<u32>,
    pub item: Vec<u32>,
    pub row: Vec<u32>,
    pub segments: Vec<i64>,
}

impl MediaLayout {
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// Placeholders at positions `[start, end)`.
    fn range(&self, start: usize, end: usize) -> std::ops::Range<usize> {
        let at = |p: usize| self.pos.partition_point(|&x| (x as usize) < p);
        at(start)..at(end)
    }
}

/// A prefill token that takes a media row.
pub const MEDIA: u8 = 1;
/// A placeholder id in a prompt without media: no row, embedded as id 0.
pub const STRAY: u8 = 2;

/// See [`crate::plan::BatchPlan::mm`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MmRows {
    /// `[3, tokens]` rotary positions of every row (with mrope).
    pub positions: Vec<i64>,
    /// Per prefill token: [`MEDIA`] for a placeholder that takes a media
    /// row, [`STRAY`] for a placeholder id in a prompt without media.
    pub mask: Vec<u8>,
    /// Per prefill row: its placeholders, and those of its MTP input (one
    /// token on; -1 when the MTP head reads no media for the row, -2 while
    /// a disaggregated encoder has not supplied them).
    pub visual: Vec<i64>,
    pub mtp: Vec<i64>,
    /// Per placeholder of the rows, in row order: media slot (-1 when the
    /// request holds no slots for its item) and row in the slot.
    pub slot: Vec<i64>,
    pub off: Vec<i64>,
    /// Per placeholder of the MTP inputs: its batch position (the input of
    /// a row is its tokens one on, at the row's positions), media slot and
    /// row in the slot.
    pub mtp_idx: Vec<i64>,
    pub mtp_slot: Vec<i64>,
    pub mtp_off: Vec<i64>,
}

/// `[3, end - start]` rotary positions of prompt tokens `[start, end)`,
/// appended to `out` (three runs of `total` words, this span at `at`).
/// Text after the last item, in the prompt or past it (outputs computed
/// again after a preemption), keeps that item's offset.
fn span_positions(segments: &[i64], start: usize, end: usize, tps: f64, out: &mut [i64], total: usize, at: usize) {
    let n = end - start;
    let items = segments.as_chunks::<SEGMENT_W>().0;
    // Text: index plus the offset in force after the preceding item.
    let mut shift = vec![0i64; items.len() + 1];
    let mut bases = vec![0i64; items.len()];
    let mut ends = vec![0i64; items.len()];
    let (mut top, mut prev_end) = (-1i64, 0i64);
    for (k, s) in items.iter().enumerate() {
        let (offset, t, h, w, video) = (s[0], s[1], s[2], s[3], s[4] != 0);
        bases[k] = top + 1 + (offset - prev_end);
        let t_top = if video { ((t - 1) as f64 * tps) as i64 } else { 0 };
        top = bases[k] + t_top.max(h - 1).max(w - 1);
        prev_end = offset + t * h * w;
        ends[k] = prev_end;
        shift[k + 1] = top + 1 - prev_end;
    }
    for j in 0..n {
        let idx = (start + j) as i64;
        let k = ends.partition_point(|&e| e <= idx);
        let p = idx + shift[k];
        out[at + j] = p;
        out[total + at + j] = p;
        out[2 * total + at + j] = p;
    }
    // Media tokens: the item's base plus its grid indices.
    for (k, s) in items.iter().enumerate() {
        let (offset, t, h, w, video) = (s[0], s[1], s[2], s[3], s[4] != 0);
        let lo = (start as i64).max(offset);
        let hi = (end as i64).min(offset + t * h * w);
        let area = h * w;
        for p in lo..hi {
            let j = p - offset;
            let ti = if video { (((j / area) as f64) * tps) as i64 } else { 0 };
            let col = at + (p - start as i64) as usize;
            out[col] = bases[k] + ti;
            out[total + col] = bases[k] + (j % area) / w;
            out[2 * total + col] = bases[k] + j % w;
        }
    }
}

/// One row of a step, as [`build`] reads it.
pub struct RowRef<'a> {
    pub req: &'a Request,
    pub ctx: usize,
    pub qlen: usize,
    /// The slots of each of the request's media items (empty for an item
    /// it holds none of); `None` when it holds none at all.
    pub reads: Option<&'a [Vec<u32>]>,
}

fn slot_of(reads: Option<&[Vec<u32>]>, item: u32, row: u32, per: usize) -> (i64, i64) {
    match reads.and_then(|r| r.get(item as usize)).filter(|s| !s.is_empty()) {
        Some(slots) => (slots[row as usize / per] as i64, (row as usize % per) as i64),
        None => (-1, 0),
    }
}

/// The step's [`MmRows`]: `rows` in plan order, the first `num_decode`
/// computing tokens the prompt already holds, then prefill rows whose
/// inputs are `tokens` in order. `None` for a step the runner embeds from
/// its ids alone: no prefill row, or (with mrope) no prefill row with
/// media and nothing to encode.
pub fn build(
    cfg: &MmRowsConfig,
    rows: &[RowRef<'_>],
    num_decode: usize,
    tokens: &[i32],
    encodes: bool,
    rows_per_slot: usize,
) -> Option<MmRows> {
    let prefill = &rows[num_decode..];
    if prefill.is_empty()
        || (cfg.mrope && !encodes && prefill.iter().all(|r| r.req.extras.layout.is_empty()))
    {
        return None;
    }
    let per = rows_per_slot.max(1);
    let mut mm = MmRows::default();
    if cfg.mrope {
        let total: usize = rows.iter().map(|r| r.qlen).sum();
        mm.positions = vec![0; 3 * total];
        let mut at = 0;
        for (i, r) in rows.iter().enumerate() {
            let layout = &r.req.extras.layout;
            if i >= num_decode && !layout.segments.is_empty() {
                span_positions(&layout.segments, r.ctx, r.ctx + r.qlen, cfg.tokens_per_second,
                               &mut mm.positions, total, at);
            } else {
                // Decode rows continue after the prompt's offset; a text
                // prompt has none.
                let base = r.ctx as i64 + if i < num_decode { r.req.extras.mrope_delta } else { 0 };
                for j in 0..r.qlen {
                    let p = base + j as i64;
                    mm.positions[at + j] = p;
                    mm.positions[total + at + j] = p;
                    mm.positions[2 * total + at + j] = p;
                }
            }
            at += r.qlen;
        }
    }
    let mut at = 0;
    // Batch position of the row's first token.
    let mut first = rows[..num_decode].iter().map(|r| r.qlen).sum::<usize>();
    for r in prefill {
        let (start, end) = (r.ctx, r.ctx + r.qlen);
        let row_first = first;
        first += r.qlen;
        let layout = &r.req.extras.layout;
        let base = mm.mask.len();
        mm.mask.resize(base + r.qlen, 0);
        if layout.is_empty() {
            // A placeholder id in a prompt without media embeds as id 0.
            for (j, t) in tokens[at..at + r.qlen].iter().enumerate() {
                if cfg.placeholders.contains(t) {
                    mm.mask[base + j] = STRAY;
                }
            }
            mm.visual.push(0);
            mm.mtp.push(-1);
            at += r.qlen;
            continue;
        }
        at += r.qlen;
        let ks = layout.range(start, end);
        mm.visual.push(ks.len() as i64);
        for k in ks {
            mm.mask[base + layout.pos[k] as usize - start] = MEDIA;
            let (slot, off) = slot_of(r.reads, layout.item[k], layout.row[k], per);
            mm.slot.push(slot);
            mm.off.push(off);
        }
        if !cfg.mtp {
            mm.mtp.push(-1);
            continue;
        }
        // The MTP input is the row's tokens shifted one left, the next
        // chunk's first token included.
        let n = r.req.raw_prompt_len;
        let (lo, hi) = ((start + 1).min(n), (end + 1).min(n));
        if r.req.prefill_limit.is_some_and(|limit| hi > limit) {
            // A disaggregated encoder has not supplied the next chunk's
            // first rows yet.
            mm.mtp.push(-2);
            continue;
        }
        let ks = layout.range(lo, hi);
        mm.mtp.push(ks.len() as i64);
        for k in ks {
            let (slot, off) = slot_of(r.reads, layout.item[k], layout.row[k], per);
            // Input `t` of the row's MTP input is its token `lo + t`, at
            // the row's own batch positions.
            mm.mtp_idx.push((row_first + layout.pos[k] as usize - lo) as i64);
            mm.mtp_slot.push(slot);
            mm.mtp_off.push(off);
        }
    }
    Some(mm)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn positions(segments: &[i64], start: usize, end: usize, tps: f64) -> Vec<i64> {
        let n = end - start;
        let mut out = vec![0; 3 * n];
        span_positions(segments, start, end, tps, &mut out, n, 0);
        out
    }

    #[test]
    fn image_grid_positions() {
        // Two text tokens, a 1x2x2 image, then text.
        let seg = [2, 1, 2, 2, 0];
        let got = positions(&seg, 0, 8, 1.0);
        assert_eq!(&got[0..8], &[0, 1, 2, 2, 2, 2, 4, 5]);
        assert_eq!(&got[8..16], &[0, 1, 2, 2, 3, 3, 4, 5]);
        assert_eq!(&got[16..24], &[0, 1, 2, 3, 2, 3, 4, 5]);
        // A span inside the image.
        assert_eq!(positions(&seg, 3, 5, 1.0), vec![2, 2, 2, 3, 3, 2]);
    }

    #[test]
    fn video_time_steps() {
        // A 3x1x1 video at two frames per step: t indices 0, 2, 4.
        let got = positions(&[0, 3, 1, 1, 1], 0, 4, 2.0);
        assert_eq!(&got[0..4], &[0, 2, 4, 5]);
    }
}
