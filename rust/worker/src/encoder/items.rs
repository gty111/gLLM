//! The items of an encoder's GPU worker, from their inputs to staged rows.
//!
//! An item is encoded one *segment* at a time, a whole image or a run of a
//! video's temporal groups, so a long video's first rows reach the LM while
//! later ones are still encoded. Segments go to the GPU in the order their
//! items came. Their rows are staged in pages of the send buffer, and a
//! finished item stays cached by content in those pages until they are
//! wanted, so that a repeated item is sent again without encoding it.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use gllm_disagg::wire::{Job, Key};
use gllm_engine_core::media_slots::MediaStaging;
use gllm_protocol::Tensor;

/// A run `[first, last)` of an item's rows.
pub(super) type Rows = (u64, u64);

/// How a worker stages and splits items.
#[derive(Debug, Clone, Copy)]
pub(super) struct Layout {
    pub(super) row_bytes: usize,
    pub(super) rows_per_page: usize,
    pub(super) pages: usize,
    /// Patches a side that the vision tower merges into one row.
    pub(super) merge: usize,
    /// Segments a video is split into at most, unless staging holds less.
    pub(super) video_segments: usize,
}

impl Layout {
    pub(super) fn capacity(&self) -> usize {
        self.pages * self.rows_per_page
    }
}

/// One item on its way to the LM.
struct Item {
    job: Job,
    content: u64,
    rows: Vec<Rows>,
    /// Segments whose rows landed at the LM.
    sent: Vec<bool>,
    /// Segments neither sent nor given up yet; the item goes with the last.
    open: usize,
    failed: bool,
    source: Source,
    /// The arena ranges of its inputs, until the GPU has read them.
    token: Option<u64>,
}

enum Source {
    /// Encoded here: each segment's inputs until it is, and the pages of the
    /// sent ones, kept to cache the item (`None`: it will not be).
    Inputs { segments: Vec<Option<Vec<Tensor>>>, kept: Option<BTreeMap<usize, Vec<usize>>> },
    /// A cached item, held once per segment.
    Cached(u32),
}

/// A segment whose rows are in the send buffer.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Staged {
    pub(super) item: u64,
    pub(super) index: usize,
    pub(super) pages: Vec<usize>,
}

/// An item given up here: its request's item and the agent to tell.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Failure {
    pub(super) key: Key,
    pub(super) agent: String,
    pub(super) why: String,
}

/// The agent that a job's progress is reported to.
pub(super) fn reports_to(job: &Job) -> String {
    let first_region = || job.regions.first().map(|r| r.0.clone());
    job.agents.first().cloned().or_else(first_region).unwrap_or_default()
}

pub(super) struct Items {
    layout: Layout,
    staging: MediaStaging,
    /// Each cached item's segments, by its staging id.
    cached: HashMap<u32, Vec<(Vec<usize>, Rows)>>,
    items: BTreeMap<u64, Item>,
    /// The item last taken in for each key.
    active: HashMap<Key, u64>,
    next: u64,
    /// Segments to encode, in order.
    ready: BTreeSet<(u64, usize)>,
    /// The segment the GPU is on.
    encoding: Option<(u64, usize)>,
    /// The pages that segment's rows go to, once allocated.
    pages: Option<Vec<usize>>,
    staged: VecDeque<Staged>,
    /// Arena tokens whose inputs nobody reads any more.
    consumed: Vec<u64>,
    failures: Vec<Failure>,
}

type Result<T> = std::result::Result<T, String>;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl Items {
    pub(super) fn new(layout: Layout) -> Result<Self> {
        Ok(Self {
            staging: MediaStaging::new(layout.pages).map_err(text)?,
            layout,
            cached: HashMap::new(),
            items: BTreeMap::new(),
            active: HashMap::new(),
            next: 0,
            ready: BTreeSet::new(),
            encoding: None,
            pages: None,
            staged: VecDeque::new(),
            consumed: Vec::new(),
            failures: Vec::new(),
        })
    }

    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    // ---- the serving loop ----------------------------------------------

    /// Take an item in. One that cannot be encoded fails right away.
    pub(super) fn add(&mut self, mut job: Job, content: u64, num_tokens: u64, grid: &[i64], tensors: Vec<Tensor>, token: u64) {
        let hit = self.staging.lookup(content);
        let segments = match &hit {
            Some((id, _)) => Ok((self.cached[id].iter().map(|s| s.1).collect(), Vec::new())),
            None => {
                let parts = if job.modality == "video" { self.layout.video_segments } else { 1 };
                split(tensors, grid, self.layout.merge, parts, self.layout.capacity())
            }
        };
        let segments = segments.and_then(|(rows, inputs): (Vec<Rows>, _)| match rows.last() {
            Some(&(_, n)) if n == num_tokens => Ok((rows, inputs)),
            other => Err(format!("{} rows for {num_tokens} tokens", other.map_or(0, |r| r.1))),
        });
        let (rows, inputs) = match segments {
            Ok(segments) => segments,
            Err(why) => {
                if let Some((id, _)) = hit {
                    self.release(id);
                }
                self.consumed.push(token);
                self.failures.push(Failure { key: job.key(), agent: reports_to(&job), why });
                return;
            }
        };
        let order = self.next;
        self.next += 1;
        self.active.insert(job.key(), order);
        job.content.clear();
        let source = match hit {
            Some((id, _)) => {
                self.consumed.push(token);
                for _ in 1..rows.len() {
                    self.staging.hold(id).expect("the item was looked up");
                }
                let pages = self.cached[&id].iter().map(|s| s.0.clone());
                self.staged.extend(pages.enumerate().map(|(index, pages)| Staged { item: order, index, pages }));
                Source::Cached(id)
            }
            None => {
                self.ready.extend((0..rows.len()).map(|seg| (order, seg)));
                Source::Inputs { segments: inputs.into_iter().map(Some).collect(), kept: Some(BTreeMap::new()) }
            }
        };
        let token = matches!(source, Source::Inputs { .. }).then_some(token);
        let (open, sent) = (rows.len(), vec![false; rows.len()]);
        self.items.insert(order, Item { job, content, rows, sent, open, failed: false, source, token });
    }

    /// The LM does not want the item any more.
    pub(super) fn cancel(&mut self, key: Key) {
        if let Some(&item) = self.active.get(&key) {
            self.give_up(item);
        }
    }

    /// The item failed; its LM has to hear of it, unless it cancelled.
    pub(super) fn fail(&mut self, item: u64, why: String) {
        let Some(it) = self.items.get(&item) else { return };
        let key = it.job.key();
        if self.active.get(&key) == Some(&item) {
            self.failures.push(Failure { key, agent: reports_to(&it.job), why });
        }
        self.give_up(item);
    }

    /// Stop encoding an item and tracking its key; what is staged of it is
    /// dropped by whoever holds it.
    fn give_up(&mut self, item: u64) {
        let Some(it) = self.items.get_mut(&item) else { return };
        it.failed = true;
        if self.active.get(&it.job.key()) == Some(&item) {
            self.active.remove(&it.job.key());
        }
        let queued: Vec<_> = self.ready.range((item, 0)..(item + 1, 0)).copied().collect();
        for segment in &queued {
            self.ready.remove(segment);
        }
        // The GPU may be reading the inputs still.
        if self.encoding.is_none_or(|(on, _)| on != item) {
            self.consumed.extend(it.token.take());
        }
        self.uncache(item);
        self.settle(item, queued.len());
    }

    pub(super) fn job(&self, item: u64) -> Option<&Job> {
        self.items.get(&item).filter(|it| !it.failed).map(|it| &it.job)
    }

    pub(super) fn rows(&self, item: u64, segment: usize) -> Rows {
        self.items[&item].rows[segment]
    }

    /// The segments staged since the last call.
    pub(super) fn take_staged(&mut self) -> Vec<Staged> {
        self.staged.drain(..).collect()
    }

    pub(super) fn take_consumed(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.consumed)
    }

    pub(super) fn take_failures(&mut self) -> Vec<Failure> {
        std::mem::take(&mut self.failures)
    }

    /// Whether the GPU has segments, or staged ones wait to be taken.
    pub(super) fn busy(&self) -> bool {
        !self.ready.is_empty() || self.encoding.is_some() || !self.staged.is_empty()
    }

    /// A staged segment will not be sent.
    pub(super) fn drop_staged(&mut self, staged: Staged) {
        match self.items[&staged.item].source {
            Source::Cached(id) => self.release(id),
            Source::Inputs { .. } => {
                self.free(staged.pages);
                self.uncache(staged.item);
            }
        }
        self.settle(staged.item, 1);
    }

    /// A segment landed: its pages go back, or stay to cache the item.
    /// Returns how many of the item's rows have landed from the start on,
    /// if that grew, and whether these are all.
    pub(super) fn landed(&mut self, staged: Staged) -> Option<(u64, bool)> {
        let it = self.items.get_mut(&staged.item).expect("an item with a segment in flight");
        let prefix = |it: &Item| it.sent.iter().zip(&it.rows).take_while(|(sent, _)| **sent).last().map_or(0, |(_, r)| r.1);
        let before = prefix(it);
        it.sent[staged.index] = true;
        let (after, total) = (prefix(it), it.rows.last().map_or(0, |r| r.1));
        let progress = (after > before && !it.failed).then_some((after, after == total));
        match &mut it.source {
            Source::Cached(id) => {
                let id = *id;
                self.release(id);
            }
            Source::Inputs { kept: Some(kept), .. } if !it.failed => {
                kept.insert(staged.index, staged.pages);
                if kept.len() == it.rows.len() {
                    self.cache(staged.item);
                }
            }
            Source::Inputs { .. } => self.free(staged.pages),
        }
        if let Some((_, true)) = progress {
            let key = self.items[&staged.item].job.key();
            if self.active.get(&key) == Some(&staged.item) {
                self.active.remove(&key);
            }
        }
        self.settle(staged.item, 1);
        progress
    }

    // ---- the GPU thread --------------------------------------------------

    /// The inputs of the next segment to encode.
    pub(super) fn next_segment(&mut self) -> Option<Vec<Tensor>> {
        let (item, index) = self.ready.pop_first()?;
        self.encoding = Some((item, index));
        let Source::Inputs { segments, .. } = &mut self.items.get_mut(&item).expect("a queued item").source else {
            unreachable!("cached items are not queued")
        };
        Some(segments[index].take().expect("a segment is encoded once"))
    }

    /// The GPU has read the segment's inputs: the item's go back after its
    /// last one.
    pub(super) fn inputs_read(&mut self) {
        let Some((item, index)) = self.encoding else { return };
        let it = self.items.get_mut(&item).expect("an item being encoded");
        if it.failed || index + 1 == it.rows.len() {
            self.consumed.extend(it.token.take());
        }
    }

    /// Take pages for the segment's `rows` encoded rows; `None` while too few
    /// are free. Those kept to cache unfinished items are taken back first.
    pub(super) fn stage(&mut self, rows: usize) -> Result<Option<&[usize]>> {
        let (item, index) = self.encoding.ok_or("no segment is being encoded")?;
        let (lo, hi) = self.rows(item, index);
        if rows as u64 != hi - lo {
            return Err(format!("segment {index} gave {rows} rows, not {}", hi - lo));
        }
        let pages = rows.div_ceil(self.layout.rows_per_page);
        self.pages = self.staging.alloc(pages).map_err(text)?;
        if self.pages.is_none() {
            let unfinished: Vec<u64> = self.items.keys().copied().collect();
            for item in unfinished {
                self.uncache(item);
            }
            self.pages = self.staging.alloc(pages).map_err(text)?;
        }
        Ok(self.pages.as_deref())
    }

    /// Whether the segment being encoded is still wanted.
    pub(super) fn wanted(&self) -> bool {
        self.encoding.is_some_and(|(item, _)| !self.items[&item].failed)
    }

    /// The GPU is done with its segment: the rows are in the pages taken for
    /// them, or it failed. Without pages nobody wants the segment.
    pub(super) fn encoded(&mut self, result: Result<()>) {
        let Some((item, index)) = self.encoding else { return };
        self.inputs_read();
        match (result, self.pages.take()) {
            (Ok(()), Some(pages)) => {
                self.encoding = None;
                self.staged.push_back(Staged { item, index, pages });
            }
            (result, pages) => {
                if let Some(pages) = pages {
                    self.free(pages);
                }
                if let Err(why) = result {
                    self.fail(item, format!("encoding segment {index}: {why}"));
                }
                self.encoding = None;
                let it = self.items.get_mut(&item).expect("an item being encoded");
                self.consumed.extend(it.token.take());
                self.settle(item, 1);
            }
        }
    }

    // ---- pages -------------------------------------------------------------

    fn free(&mut self, pages: Vec<usize>) {
        self.staging.free(pages).expect("staging pages are freed once");
    }

    fn release(&mut self, id: u32) {
        self.staging.release(id).expect("a cached item is released once per segment");
    }

    /// `segments` of an item are over; the item with its last.
    fn settle(&mut self, item: u64, segments: usize) {
        let it = self.items.get_mut(&item).expect("an item with open segments");
        it.open -= segments;
        if it.open == 0 {
            self.items.remove(&item);
        }
    }

    /// Give back the pages kept for an unfinished item, which is not cached.
    fn uncache(&mut self, item: u64) {
        if let Some(Item { source: Source::Inputs { kept, .. }, .. }) = self.items.get_mut(&item)
            && let Some(kept) = kept.take()
        {
            for pages in kept.into_values() {
                self.free(pages);
            }
        }
    }

    fn cache(&mut self, item: u64) {
        let it = self.items.get_mut(&item).expect("an item with a segment in flight");
        let Source::Inputs { kept, .. } = &mut it.source else { return };
        let segments: Vec<_> = kept.take().into_iter().flat_map(BTreeMap::into_values).zip(it.rows.iter().copied()).collect();
        let pages = segments.iter().flat_map(|s| s.0.iter().copied()).collect();
        if let Some(id) = self.staging.cache(it.content, pages).expect("the item's pages are allocated") {
            self.cached.insert(id, segments);
        }
    }

    #[cfg(test)]
    pub(super) fn free_pages(&self) -> usize {
        let (free, cached) = self.staging.counts().unwrap();
        free + cached
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty() && self.active.is_empty()
    }
}

fn item_size(dtype: &str) -> Result<usize> {
    match dtype {
        "int64" => Ok(8),
        "float32" | "int32" => Ok(4),
        "bfloat16" | "float16" => Ok(2),
        "uint8" | "bool" => Ok(1),
        other => Err(format!("unsupported tensor dtype {other}")),
    }
}

/// Rows `[lo, hi)` of a tensor, on dim 0.
fn slice(t: &Tensor, lo: usize, hi: usize) -> Result<Tensor> {
    let row = item_size(&t.dtype)? * t.shape.iter().skip(1).product::<usize>();
    let mut shape = t.shape.clone();
    match shape.first_mut() {
        Some(n) if hi <= *n => *n = hi - lo,
        _ => return Err(format!("{} of shape {:?} has no rows {lo}..{hi}", t.name, t.shape)),
    }
    let data = match t.offset {
        Some(_) => Vec::new(),
        None => t.data.get(lo * row..hi * row).ok_or_else(|| format!("{} is cut short", t.name))?.to_vec(),
    };
    Ok(Tensor { name: t.name.clone(), dtype: t.dtype.clone(), shape, data, offset: t.offset.map(|o| o + lo * row) })
}

/// Split an item's inputs into runs of whole temporal groups, at most `parts`
/// of them if `max_rows` embedding rows can take each. Qwen-VL vision towers
/// attend within a temporal group, so the runs' embeddings together are the
/// item's, up to rounding: the attention kernels' depends on how many groups
/// they see at once.
#[allow(clippy::type_complexity)]
fn split(tensors: Vec<Tensor>, grid: &[i64], merge: usize, parts: usize, max_rows: usize) -> Result<(Vec<Rows>, Vec<Vec<Tensor>>)> {
    let dims: Vec<usize> = grid.iter().filter_map(|&n| usize::try_from(n).ok()).collect();
    let &[groups, h, w] = &dims[..] else { return Err(format!("grid {grid:?} is not [t, h, w]")) };
    let group_rows = h * w / (merge * merge);
    if groups == 0 || group_rows == 0 {
        return Err(format!("grid {grid:?} has no rows"));
    }
    if group_rows > max_rows {
        return Err(format!("a temporal group of {group_rows} rows exceeds {max_rows}"));
    }
    let run = groups.div_ceil(parts.max(1)).min(max_rows / group_rows);
    let mut rows = Vec::new();
    let mut segments = Vec::new();
    for lo in (0..groups).step_by(run) {
        let hi = (lo + run).min(groups);
        rows.push(((lo * group_rows) as u64, (hi * group_rows) as u64));
        let part = |t: &Tensor| match t.name.as_str() {
            "pixel_values" | "pixel_values_videos" => slice(t, lo * h * w, hi * h * w),
            "image_grid_thw" | "video_grid_thw" => {
                if t.dtype != "int64" {
                    return Err(format!("{} is {}, not int64", t.name, t.dtype));
                }
                let data = [hi - lo, h, w].iter().flat_map(|&n| (n as i64).to_le_bytes()).collect();
                Ok(Tensor { data, offset: None, ..t.clone() })
            }
            _ => Ok(t.clone()),
        };
        segments.push(tensors.iter().map(part).collect::<Result<Vec<_>>>()?);
    }
    Ok((rows, segments))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::encoder) const LAYOUT: Layout = Layout { row_bytes: 16, rows_per_page: 2, pages: 4, merge: 1, video_segments: 4 };

    pub(in crate::encoder) fn job(seq_id: u64, modality: &str) -> Job {
        Job {
            seq_id, item_idx: 0, modality: modality.into(), content: "x".into(),
            regions: vec![("lm-0".into(), 1 << 20, 4096, 0), ("lm-1".into(), 1 << 30, 4096, 1)],
            page_stride: 32, rows_per_page: 2, agents: vec!["lm-0".into(), "lm-1".into()],
        }
    }

    /// `groups` temporal groups of 1x2 patches in the arena.
    pub(in crate::encoder) fn video(groups: usize) -> (Vec<i64>, Vec<Tensor>) {
        let grid = vec![groups as i64, 1, 2];
        let tensor = |name: &str, dtype: &str, shape: Vec<usize>, data: Vec<u8>, offset| Tensor {
            name: name.into(), dtype: dtype.into(), shape, data, offset,
        };
        let thw = grid.iter().flat_map(|n| n.to_le_bytes()).collect();
        let tensors = vec![
            tensor("pixel_values_videos", "float32", vec![groups * 2, 3], Vec::new(), Some(256)),
            tensor("video_grid_thw", "int64", vec![1, 3], thw, None),
            tensor("second_per_grid_ts", "float32", vec![1], vec![0, 0, 128, 63], None),
        ];
        (grid, tensors)
    }

    fn add(items: &mut Items, seq: u64, content: u64, groups: usize) {
        let (grid, tensors) = video(groups);
        items.add(job(seq, "video"), content, 2 * groups as u64, &grid, tensors, 100 + seq);
    }

    /// Encode one segment; whether there was one and pages for it.
    fn encode(items: &mut Items) -> Option<(u64, usize)> {
        items.next_segment()?;
        let segment = items.encoding.unwrap();
        let (lo, hi) = items.rows(segment.0, segment.1);
        items.stage((hi - lo) as usize).unwrap().expect("free pages");
        items.encoded(Ok(()));
        Some(segment)
    }

    #[test]
    fn a_video_splits_into_runs_of_whole_groups() {
        let (_, mut tensors) = video(5);
        tensors[0].shape = vec![5 * 24, 3];
        let grid = [5i64, 4, 6];
        tensors[1].data = grid.iter().flat_map(|n| n.to_le_bytes()).collect();
        let (rows, segs) = split(tensors.clone(), &grid, 2, 3, 100).unwrap();
        assert_eq!(rows, [(0, 12), (12, 24), (24, 30)]);
        let pixels: Vec<_> = segs.iter().map(|s| (s[0].shape.clone(), s[0].offset)).collect();
        assert_eq!(pixels, [(vec![48, 3], Some(256)), (vec![48, 3], Some(256 + 48 * 12)), (vec![24, 3], Some(256 + 96 * 12))]);
        assert_eq!(segs[2][1].data, [1i64, 4, 6].iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>());
        assert_eq!(segs[2][2], tensors[2]);
        // Staging room caps a run: 13 rows take two groups at most.
        assert_eq!(split(tensors.clone(), &grid, 2, 1, 13).unwrap().0, rows);
        assert!(split(tensors.clone(), &grid, 2, 1, 5).unwrap_err().contains("exceeds 5"));
        assert_eq!(split(tensors.clone(), &grid, 2, 1, 100).unwrap().1, [tensors.clone()]);
        // Pixels sent inline are cut there; too few are an error.
        let inline = Tensor { data: (0..12).collect(), offset: None, dtype: "uint8".into(), shape: vec![4, 3], ..tensors[0].clone() };
        let (_, segs) = split(vec![inline.clone()], &[2, 1, 2], 1, 2, 100).unwrap();
        assert_eq!(segs[1][0].data, (6..12).collect::<Vec<u8>>());
        assert!(split(vec![inline], &[3, 1, 2], 1, 3, 100).unwrap_err().contains("no rows 4..6"));
    }

    #[test]
    fn segments_are_encoded_first_come_first_served() {
        let mut items = Items::new(Layout { pages: 8, ..LAYOUT }).unwrap();
        add(&mut items, 1, 11, 2);
        add(&mut items, 2, 12, 2);
        let order: Vec<_> = std::iter::from_fn(|| encode(&mut items)).collect();
        assert_eq!(order, [(0, 0), (0, 1), (1, 0), (1, 1)]);
        // An item's inputs go back once its last segment was read.
        assert_eq!(items.take_consumed(), [101, 102]);
        assert!(items.busy());
        assert_eq!(items.take_staged().len(), 4);
        assert!(!items.busy());
    }

    #[test]
    fn rows_are_reported_as_a_growing_prefix() {
        let mut items = Items::new(LAYOUT).unwrap();
        add(&mut items, 1, 11, 3);
        while encode(&mut items).is_some() {}
        let staged = items.take_staged();
        assert_eq!(items.landed(staged[1].clone()), None);
        assert_eq!(items.landed(staged[0].clone()), Some((4, false)));
        assert_eq!(items.landed(staged[2].clone()), Some((6, true)));
        assert!(items.is_empty());
        assert_eq!(items.free_pages(), 4);
    }

    #[test]
    fn a_repeated_item_is_sent_from_its_pages() {
        let mut items = Items::new(LAYOUT).unwrap();
        add(&mut items, 1, 11, 2);
        while encode(&mut items).is_some() {}
        let first = items.take_staged();
        for s in &first {
            items.landed(s.clone());
        }
        items.take_consumed();
        add(&mut items, 2, 11, 2);
        assert!(items.next_segment().is_none());
        assert_eq!(items.take_consumed(), [102]);
        let again = items.take_staged();
        assert_eq!(again.iter().map(|s| &s.pages).collect::<Vec<_>>(), first.iter().map(|s| &s.pages).collect::<Vec<_>>());
        // Held until both segments are over.
        assert_eq!(items.free_pages(), 2);
        assert_eq!(items.landed(again[0].clone()), Some((2, false)));
        items.drop_staged(again[1].clone());
        assert_eq!(items.free_pages(), 4);
        // The same content with another size is refused, and holds nothing.
        let (grid, tensors) = video(3);
        items.add(job(3, "video"), 11, 6, &grid, tensors, 9);
        assert_eq!(items.take_failures()[0].why, "4 rows for 6 tokens");
        assert_eq!((items.free_pages(), items.take_consumed()), (4, vec![9]));
    }

    #[test]
    fn unfinished_items_lose_their_kept_pages_before_the_gpu_waits() {
        let mut items = Items::new(LAYOUT).unwrap();
        add(&mut items, 1, 11, 4);
        add(&mut items, 2, 12, 2);
        encode(&mut items);
        let staged = items.take_staged();
        items.landed(staged[0].clone());
        assert_eq!(items.free_pages(), 3);
        for _ in 0..3 {
            encode(&mut items);
        }
        // Item 2 takes the page kept for the first segment of item 1.
        assert_eq!(encode(&mut items), Some((1, 0)));
        items.next_segment().unwrap();
        assert_eq!(items.stage(2).unwrap(), None);
        assert_eq!(items.encoding, Some((1, 1)));
        let staged = items.take_staged();
        assert_eq!(items.landed(staged[0].clone()), Some((4, false)));
        assert_eq!(items.stage(2).unwrap().map(<[_]>::len), Some(1));
        for s in &staged[1..3] {
            items.landed(s.clone());
        }
        assert!(items.staging.lookup(11).is_none(), "item 1 is not cached without its first page");
    }

    #[test]
    fn a_failed_item_is_given_up_and_others_go_on() {
        let mut items = Items::new(LAYOUT).unwrap();
        add(&mut items, 1, 11, 3);
        add(&mut items, 2, 12, 1);
        encode(&mut items);
        items.next_segment().unwrap();
        items.stage(2).unwrap().unwrap();
        items.encoded(Err("corrupt".into()));
        assert_eq!(items.take_consumed(), [101]);
        let failures = items.take_failures();
        assert_eq!((failures[0].key, failures[0].agent.as_str()), ((1, 0), "lm-0"));
        assert!(failures[0].why.contains("segment 1: corrupt"));
        assert_eq!(encode(&mut items), Some((1, 0)));
        let staged = items.take_staged();
        assert!(items.job(staged[0].item).is_none());
        items.drop_staged(staged[0].clone());
        assert_eq!(items.landed(staged[1].clone()), Some((2, true)));
        assert!(items.is_empty());
        assert_eq!(items.free_pages(), 4);
    }

    #[test]
    fn a_cancelled_item_frees_its_inputs_once_the_gpu_has_read_them() {
        let mut items = Items::new(LAYOUT).unwrap();
        add(&mut items, 1, 11, 2);
        add(&mut items, 2, 12, 1);
        items.next_segment().unwrap();
        items.cancel((1, 0));
        items.cancel((2, 0));
        assert_eq!(items.take_consumed(), [102]);
        assert!(!items.wanted());
        items.encoded(Ok(()));
        assert_eq!(items.take_consumed(), [101]);
        assert!(items.take_failures().is_empty() && items.is_empty() && !items.busy());
        // The key is free for a job sent again.
        add(&mut items, 1, 11, 2);
        assert_eq!(encode(&mut items), Some((2, 0)));
    }

    #[test]
    fn rows_that_were_not_planned_are_an_error() {
        let mut items = Items::new(LAYOUT).unwrap();
        add(&mut items, 1, 11, 1);
        items.next_segment().unwrap();
        assert!(items.stage(3).unwrap_err().contains("gave 3 rows, not 2"));
    }
}
