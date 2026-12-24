//! Multimodal rotary positions of a prompt as a compact segment table; the
//! same computation as `python/multimodal/mrope.py::segments`.
//!
//! A Qwen-VL prompt's rotary positions are text runs (all three components
//! equal to `token index + offset`) and media items, whose components walk
//! the item's `(t, h, w)` grid. One row per media item, `[offset, t, h, w,
//! video]` with the merged grid, is enough for the worker to place any span.

use serde::{Deserialize, Serialize};

/// What the worker reports about a model with multimodal rotary positions.
#[derive(Debug, Clone, Deserialize)]
pub struct MropeSpec {
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub spatial_merge_size: i64,
    #[serde(default = "one")]
    pub tokens_per_second: f64,
    /// The prompt puts a timestamp before each temporal frame group of a
    /// video, so every group is an item of its own (`t` 1).
    #[serde(default)]
    pub per_frame_video: bool,
}

fn one() -> f64 {
    1.0
}

/// A prompt's segment table, flattened row-major, and the rotary offset of
/// the positions after the prompt.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Mrope {
    pub table: Vec<i64>,
    pub delta: i64,
}

pub const SEGMENT_W: usize = 5;

/// The table for `tokens` with the processor's image and video grids
/// (`[t, h, w]` before merging), in prompt order per modality.
///
/// The next item is the earlier of the next image and the next video
/// placeholder; it spans `t * h * w` merged tokens from there.
pub fn segments(tokens: &[u32], images: &[[i64; 3]], videos: &[[i64; 3]], spec: &MropeSpec) -> Result<Mrope, String> {
    let frames: Vec<[i64; 3]>;
    let videos = if spec.per_frame_video {
        frames = videos.iter().flat_map(|&[t, h, w]| std::iter::repeat_n([1, h, w], t.max(0) as usize)).collect();
        &frames[..]
    } else {
        videos
    };
    let at = |id: u32| tokens.iter().enumerate().filter(|&(_, &t)| t == id).map(|(p, _)| p as i64).collect::<Vec<_>>();
    let (image_at, video_at) = (at(spec.image_token_id), at(spec.video_token_id));
    let next = |positions: &[i64], start: i64| {
        positions
            .get(positions.partition_point(|&p| p < start))
            .copied()
            .ok_or_else(|| format!("no media placeholder after token {start}"))
    };
    let n = tokens.len() as i64;
    let merge = spec.spatial_merge_size.max(1);
    let mut table = Vec::with_capacity((images.len() + videos.len()) * SEGMENT_W);
    let (mut image, mut video) = (0, 0);
    let mut st = 0i64;
    let mut top = -1i64; // the largest position so far
    for _ in 0..images.len() + videos.len() {
        let ed_image = if image < images.len() { next(&image_at, st)? } else { n + 1 };
        let ed_video = if video < videos.len() { next(&video_at, st)? } else { n + 1 };
        let (ed, grid, is_video) = if ed_image < ed_video {
            image += 1;
            (ed_image, images[image - 1], 0)
        } else {
            video += 1;
            (ed_video, videos[video - 1], 1)
        };
        let (t, h, w) = (grid[0], grid[1] / merge, grid[2] / merge);
        let base = top + 1 + (ed - st);
        let t_top = if is_video == 1 { ((t - 1) as f64 * spec.tokens_per_second) as i64 } else { 0 };
        top = base + t_top.max(h - 1).max(w - 1);
        table.extend_from_slice(&[ed, t, h, w, is_video]);
        st = ed + t * h * w;
    }
    if st < n {
        top += n - st;
    }
    Ok(Mrope { table, delta: top + 1 - n })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> MropeSpec {
        MropeSpec { image_token_id: 9, video_token_id: 8, spatial_merge_size: 2, tokens_per_second: 1.0, per_frame_video: false }
    }

    #[test]
    fn image_between_text_runs() {
        // text(0) | 2x2 image at [1, 5) | text(5): positions after resume at 3.
        let got = segments(&[1, 9, 9, 9, 9, 2], &[[1, 4, 4]], &[], &spec()).unwrap();
        assert_eq!(got, Mrope { table: vec![1, 1, 2, 2, 0], delta: -2 });
    }

    #[test]
    fn items_follow_prompt_order_across_modalities() {
        // video (2 frames of 1x2) first, then a 1x1 image.
        let tokens = [1, 8, 8, 8, 8, 2, 9, 3];
        let mut s = spec();
        s.tokens_per_second = 2.0;
        let got = segments(&tokens, &[[1, 2, 2]], &[[2, 2, 4]], &s).unwrap();
        assert_eq!(got.table, vec![1, 2, 1, 2, 1, 6, 1, 1, 1, 0]);
        // video base 1, top 1 + max(2, 0, 1) = 3; text at 5 -> 4; image base
        // 5, top 5; text at 7 -> 6: delta 6 + 1 - 8.
        assert_eq!(got.delta, -1);
    }

    #[test]
    fn timestamped_frame_groups_are_items_of_their_own() {
        // <t0> | frame 0 (1x2) | <t1> | frame 1 (1x2) | text
        let tokens = [5, 8, 8, 6, 8, 8, 2];
        let mut s = spec();
        s.per_frame_video = true;
        let got = segments(&tokens, &[], &[[2, 2, 4]], &s).unwrap();
        assert_eq!(got.table, vec![1, 1, 1, 2, 1, 4, 1, 1, 2, 1]);
        // frame 0 at 1..2 (top 2), <t1> at 3, frame 1 base 4 (top 5), text 6.
        assert_eq!(got.delta, 0);
    }

    #[test]
    fn missing_placeholder_is_an_error() {
        assert!(segments(&[1, 2], &[[1, 2, 2]], &[], &spec()).is_err());
    }

    #[test]
    fn text_only_prompt_has_no_rows() {
        assert_eq!(segments(&[1, 2, 3], &[], &[], &spec()).unwrap(), Mrope { table: vec![], delta: 0 });
    }
}
