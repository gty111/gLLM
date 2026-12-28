//! A prompt's media: where they go in the engine core, and which of the
//! items a plan names one encoder call takes.

use gllm_engine_core::mm_rows::MmRowsConfig;
use gllm_protocol::MediaItem;
use gllm_protocol::media::media_key;

/// Where a prompt's media go.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct MediaPlacement {
    /// `(content key, rows, first placeholder, last + 1)` per item.
    pub(crate) items: Vec<(u64, usize, usize, usize)>,
    /// Each placeholder's position, item and row in the item.
    pub(crate) placeholders: (Vec<u32>, Vec<u32>, Vec<u32>),
    pub(crate) mrope_delta: i64,
    /// The rotary segment table, flattened.
    pub(crate) segments: Vec<i64>,
    /// Expansions of items an outside encoder fills: prefill waits there.
    pub(crate) remote_spans: Vec<(usize, usize)>,
}

impl MediaPlacement {
    /// The media a front end preprocessed, one item each, for a model that
    /// takes them (`cfg`). The front end keys them by content, both here and
    /// in the prompt the prefix cache hashes: without that, prompts which
    /// differ only in their images would share pages.
    pub(crate) fn of(req: &gllm_protocol::Request, cfg: Option<&MmRowsConfig>) -> Result<Self, String> {
        let mut at = Self { mrope_delta: req.mrope.as_ref().map_or(0, |m| m.delta), ..Self::default() };
        let (Some(media), Some(cfg)) = (req.media.as_ref().filter(|m| !m.is_empty()), cfg) else { return Ok(at) };
        let sent_no = |what: &str| format!("request {}: the front end sent no {what}", req.seq_id);
        if req.hash_token_ids.is_none() {
            return Err(sent_no("media keys"));
        }
        if cfg.mrope {
            at.segments = req.mrope.as_ref().ok_or_else(|| sent_no("rotary table"))?.table.clone();
        }
        for (i, item) in media.iter().enumerate() {
            let hash = item.hash.as_ref().ok_or_else(|| sent_no("media keys"))?;
            let (Some(&(start, _)), Some(&(last, n))) = (item.embeds.first(), item.embeds.last()) else {
                return Err(sent_no("media positions"));
            };
            at.items.push((media_key(hash), item.rows(), start, last + n));
            let (pos, items, rows) = &mut at.placeholders;
            pos.extend(item.embeds.iter().flat_map(|&(first, n)| first as u32..(first + n) as u32));
            items.resize(pos.len(), i as u32);
            rows.extend(0..item.rows() as u32);
        }
        Ok(at)
    }
}

/// Split the media items to encode into encoder calls: items go together
/// when their tensors concatenate, up to `budget` rows of input. `None` is
/// an item no front end described, which goes alone.
pub(crate) fn encoder_calls<T>(mut items: Vec<(Option<MediaItem>, T)>, budget: usize) -> Vec<Vec<T>> {
    items.sort_by(|(a, _), (b, _)| a.as_ref().map(|i| &i.modality).cmp(&b.as_ref().map(|i| &i.modality)));
    let mut calls: Vec<Vec<T>> = Vec::new();
    let mut last: Option<(MediaItem, usize)> = None;
    for (item, what) in items {
        let cost = item.as_ref().map_or(0, input_rows);
        match (&mut last, &item) {
            (Some((first, used)), Some(item)) if concatenate(first, item) && *used + cost <= budget => {
                *used += cost;
                calls.last_mut().expect("holds `first`").push(what);
            }
            _ => {
                calls.push(vec![what]);
                last = item.map(|item| (item, cost));
            }
        }
    }
    calls
}

/// An item's rows of encoder input (patches): its longest tensor.
fn input_rows(item: &MediaItem) -> usize {
    item.tensors.iter().flatten().filter_map(|t| t.shape.first().copied()).max().unwrap_or(0)
}

fn concatenate(a: &MediaItem, b: &MediaItem) -> bool {
    let (Some(x), Some(y)) = (&a.tensors, &b.tensors) else { return false };
    a.modality == b.modality
        && x.len() == y.len()
        && x.iter().zip(y).all(|(x, y)| x.name == y.name && x.dtype == y.dtype && x.shape.get(1..) == y.shape.get(1..))
}

#[cfg(test)]
mod tests {
    use gllm_protocol::{Mrope, Request, Tensor};

    use super::*;

    fn item(modality: &str, patches: usize, width: usize) -> MediaItem {
        let tensor = |name: &str, shape: Vec<usize>| Tensor {
            name: name.into(), dtype: "float32".into(), shape, data: Vec::new(), offset: None,
        };
        MediaItem {
            modality: modality.into(),
            reference: None,
            tensors: Some(vec![tensor("grid", vec![1, 3]), tensor("pixels", vec![patches, width])]),
            hash: Some(vec![0, 0, 0, 0, 0, 0, 1, patches as u8]),
            embeds: Vec::new(),
        }
    }

    fn calls(items: &[MediaItem], budget: usize) -> Vec<Vec<usize>> {
        encoder_calls(items.iter().cloned().map(Some).zip(0..).collect(), budget)
    }

    #[test]
    fn items_of_a_modality_share_a_call_up_to_the_budget() {
        let items = [item("image", 4, 6), item("video", 2, 6), item("image", 3, 6), item("image", 2, 6)];
        assert_eq!(calls(&items, 16), [vec![0, 2, 3], vec![1]]);
        assert_eq!(calls(&items, 7), [vec![0, 2], vec![3], vec![1]]);
        // One item larger than the budget goes alone.
        assert_eq!(calls(&items, 3), [vec![0], vec![2], vec![3], vec![1]]);
    }

    #[test]
    fn items_whose_tensors_do_not_concatenate_go_apart() {
        let mut other = item("image", 2, 6);
        other.tensors.as_mut().unwrap()[1].dtype = "bfloat16".into();
        let items = [item("image", 2, 6), item("image", 2, 8), other.clone(), other];
        assert_eq!(calls(&items, 16), [vec![0], vec![1], vec![2, 3]]);
        assert_eq!(encoder_calls(vec![(None, 0), (None, 1)], 16), [vec![0], vec![1]]);
    }

    fn request() -> Request {
        let mut video = item("video", 3, 6);
        video.embeds = vec![(1, 2), (4, 1)];
        let mut image = item("image", 2, 6);
        image.embeds = vec![(6, 2)];
        Request {
            token_ids: vec![1, 9, 9, 5, 9, 2, 8, 8],
            hash_token_ids: Some(vec![0; 8]),
            media: Some(vec![video, image]),
            mrope: Some(Mrope { table: vec![1, 2, 3, 4, 5], delta: -4 }),
            ..Request::default()
        }
    }

    #[test]
    fn a_prompts_items_are_placed_in_prompt_order() {
        let cfg = MmRowsConfig { mrope: true, ..Default::default() };
        let at = MediaPlacement::of(&request(), Some(&cfg)).unwrap();
        assert_eq!(at.items, vec![((1 << 8) | 3, 3, 1, 5), ((1 << 8) | 2, 2, 6, 8)]);
        assert_eq!(at.placeholders, (vec![1, 2, 4, 6, 7], vec![0, 0, 0, 1, 1], vec![0, 1, 2, 0, 1]));
        assert_eq!((at.mrope_delta, at.segments), (-4, vec![1, 2, 3, 4, 5]));
    }

    #[test]
    fn media_the_front_end_did_not_describe_are_refused() {
        let cfg = MmRowsConfig { mrope: true, ..Default::default() };
        let refused = |change: fn(&mut Request)| {
            let mut req = request();
            change(&mut req);
            MediaPlacement::of(&req, Some(&cfg)).unwrap_err()
        };
        assert!(refused(|r| r.hash_token_ids = None).contains("media keys"));
        assert!(refused(|r| r.media.as_mut().unwrap()[1].hash = None).contains("media keys"));
        assert!(refused(|r| r.media.as_mut().unwrap()[0].embeds.clear()).contains("media positions"));
        assert!(refused(|r| r.mrope = None).contains("rotary table"));
    }
}
