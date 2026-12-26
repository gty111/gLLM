//! A request's media items, how far each has come, and its expansion into the
//! prompt the engine core admits.

use std::time::Instant;

use gllm_protocol::media::{media_id, media_key};
use gllm_protocol::mrope::{self, Mrope, MropeSpec};

use super::{Admit, Events, Settings};

/// Pages for `num_tokens` rows.
pub(super) fn num_pages(num_tokens: u64, rows_per_page: u64) -> usize {
    num_tokens.div_ceil(rows_per_page.max(1)) as usize
}

#[derive(Debug, Clone)]
pub(super) struct Meta {
    pub(super) num_tokens: u64,
    pub(super) grid: Vec<i64>,
    pub(super) hash: Vec<u8>,
    /// What the item's placeholder expands to.
    pub(super) token_ids: Vec<i64>,
}

#[derive(Debug)]
pub(super) struct Item {
    pub(super) idx: u32,
    pub(super) modality: String,
    /// The raw media reference; kept to dispatch the item again.
    pub(super) content: String,
    pub(super) meta: Option<Meta>,
    /// Every row landed (the final notification).
    pub(super) ready: bool,
    /// Rows `[0, ready_rows)` landed (segment-streamed items).
    pub(super) ready_rows: u64,
    /// Rows already reported in `emb_ready` events.
    pub(super) emitted_rows: u64,
    pub(super) emitted_final: bool,
    /// The item's pages once claimed (identical on every rank).
    pub(super) pages: Option<Vec<u64>>,
    pub(super) page_requested: bool,
    /// The core keeps the pages for an encoder's write until unpinned.
    pub(super) pinned: bool,
    /// Numbers the claims: a gate reported for an older one is stale.
    pub(super) claim: u64,
    /// The claimed pages may be written (the worker's gate passed).
    pub(super) gate_open: bool,
    /// An encoder may be writing the pages.
    pub(super) target_sent: bool,
    pub(super) encoder: Option<String>,
    pub(super) dispatched_at: Instant,
    pub(super) attempts: u32,
    pub(super) gave_up: bool,
    /// The encoder reported giving up on it.
    pub(super) encoder_failed: bool,
    /// When the item first reached each stage, for the latency breakdown.
    pub(super) marks: Marks,
}

/// First times an item reached each stage.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Marks {
    pub(super) dispatched: Option<Instant>,
    pub(super) meta: Option<Instant>,
    pub(super) pages: Option<Instant>,
    pub(super) target: Option<Instant>,
    pub(super) ready: Option<Instant>,
}

impl Marks {
    pub(super) fn set(slot: &mut Option<Instant>) {
        slot.get_or_insert_with(Instant::now);
    }
}

impl Item {
    pub(super) fn new(idx: u32, modality: String, content: String) -> Self {
        Self {
            idx,
            modality,
            content,
            meta: None,
            ready: false,
            ready_rows: 0,
            emitted_rows: 0,
            emitted_final: false,
            pages: None,
            page_requested: false,
            pinned: false,
            claim: 0,
            gate_open: false,
            target_sent: false,
            encoder: None,
            dispatched_at: Instant::now(),
            attempts: 0,
            gave_up: false,
            encoder_failed: false,
            marks: Marks::default(),
        }
    }

    /// Both the meta and every row are in.
    pub(super) fn done(&self) -> bool {
        self.meta.is_some() && self.ready
    }

    /// Encode the item again, into newly claimed pages.
    pub(super) fn reset(&mut self) {
        self.ready = false;
        self.ready_rows = 0;
        self.emitted_rows = 0;
        self.emitted_final = false;
        self.pages = None;
        self.page_requested = false;
        self.pinned = false;
        self.claim += 1;
        self.gate_open = false;
        self.target_sent = false;
        self.attempts = 0;
        self.gave_up = false;
        self.encoder_failed = false;
    }
}

#[derive(Debug)]
pub(super) struct Seq {
    pub(super) id: u64,
    /// The prompt with one placeholder per item, until admission.
    pub(super) skeleton: Vec<i64>,
    pub(super) items: Vec<Item>,
    /// Placeholders in the skeleton; must equal the item count.
    pub(super) n_sentinels: usize,
    pub(super) admitted: bool,
    /// Aborted while pages are pinned or being claimed for it.
    pub(super) aborted: bool,
    pub(super) budget: Budget,
    pub(super) submitted_at: Instant,
    pub(super) admitted_at: Option<Instant>,
}

/// The context window an expanded prompt must leave room in, as the
/// worker's admission checks it: `requested` output tokens, else one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Budget {
    pub max_len: u64,
    pub requested: Option<u64>,
}

impl Budget {
    pub const UNLIMITED: Budget = Budget { max_len: u64::MAX, requested: None };

    /// The output budget of a prompt of `len` tokens that fits: the
    /// requested one, else the rest of the context window.
    pub(super) fn output_len(&self, len: u64) -> u64 {
        self.requested.unwrap_or(self.max_len.saturating_sub(len))
    }

    /// Why a prompt of `len` tokens does not fit, worded as the worker words it.
    pub(super) fn overflow(&self, len: u64) -> Option<String> {
        let remaining = self.max_len.saturating_sub(len);
        match self.requested {
            _ if remaining == 0 => Some(format!(
                "Input length ({len}) leaves no output space in the model's context window ({}).",
                self.max_len
            )),
            Some(out) if out > remaining => Some(format!(
                "Requested {len} input + {out} output tokens exceeds the model's context window ({}).",
                self.max_len
            )),
            _ => None,
        }
    }
}

impl Seq {
    pub(super) fn meta_complete(&self) -> bool {
        self.items.len() == self.n_sentinels && self.items.iter().all(|it| it.meta.is_some())
    }
}

/// Expand each placeholder of the skeleton as its encoder did; an item's
/// span covers its expansion, whose placeholders are its rows in order.
pub(super) fn expand(s: &Seq, cfg: &Settings) -> Result<Admit, String> {
    let (image, video) = (cfg.image_token_id, cfg.video_token_id);
    let metas: Vec<&Meta> = s.items.iter().map(|it| it.meta.as_ref().expect("meta complete")).collect();
    let mut token_ids = Vec::with_capacity(s.skeleton.len());
    let mut hash_token_ids = Vec::with_capacity(s.skeleton.len());
    let mut items = Vec::with_capacity(metas.len());
    let mut spans = Vec::with_capacity(metas.len());
    let (mut pos, mut item_of, mut row_of) = (Vec::new(), Vec::new(), Vec::new());
    for &t in &s.skeleton {
        if t != image && t != video {
            token_ids.push(t);
            hash_token_ids.push(t);
            continue;
        }
        // The item's expansion; its placeholders are its rows in order
        // (timestamps between a video's frame groups are text).
        let idx = items.len();
        let meta = metas[idx];
        let id = i64::from(media_id(&meta.hash));
        let first = pos.len();
        let start = token_ids.len();
        for &e in &meta.token_ids {
            if e == image || e == video {
                row_of.push((pos.len() - first) as u64);
                pos.push(token_ids.len());
                item_of.push(idx as u32);
                hash_token_ids.push(id);
            } else {
                hash_token_ids.push(e);
            }
            token_ids.push(e);
        }
        let rows = pos.len() - first;
        if rows == 0 {
            return Err(format!("media item {idx} expands to no placeholder"));
        }
        items.push((media_key(&meta.hash), rows as u64, pos[first], pos[pos.len() - 1] + 1));
        spans.push((start, token_ids.len()));
    }
    let grids: Vec<Vec<i64>> = metas.iter().map(|m| m.grid.clone()).collect();
    let modalities: Vec<String> = s.items.iter().map(|it| it.modality.clone()).collect();
    let mrope = match &cfg.mrope {
        None => None,
        Some(spec) => Some(prompt_mrope(&token_ids, &modalities, &grids, spec)?),
    };
    Ok(Admit {
        seq_id: s.id,
        output_len: s.budget.output_len(token_ids.len() as u64),
        token_ids,
        hash_token_ids,
        items,
        placeholders: (pos, item_of, row_of),
        spans,
        mrope,
    })
}

/// The expanded prompt's rotary segment table, from its items' grids.
fn prompt_mrope(tokens: &[i64], modalities: &[String], grids: &[Vec<i64>], spec: &MropeSpec) -> Result<Mrope, String> {
    let tokens: Vec<u32> = tokens.iter().map(|&t| u32::try_from(t).map_err(|_| format!("token id {t} out of range"))).collect::<Result<_, _>>()?;
    let (mut images, mut videos) = (Vec::new(), Vec::new());
    for (modality, grid) in modalities.iter().zip(grids) {
        let thw: [i64; 3] = grid.as_slice().try_into().map_err(|_| format!("{modality} grid {grid:?} is not [t, h, w]"))?;
        if modality == "video" { videos.push(thw) } else { images.push(thw) }
    }
    mrope::segments(&tokens, &images, &videos, spec)
}

/// Milliseconds from the request's submission to each stage of its items,
/// and to its admission: where a disaggregated request waits.
pub(super) fn timeline(s: &Seq) -> String {
    let ms = |t: Option<Instant>| t.map_or("-".to_owned(), |t| format!("{}", t.duration_since(s.submitted_at).as_millis()));
    let items: Vec<String> = s
        .items
        .iter()
        .map(|it| {
            let m = &it.marks;
            format!(
                "item{} dispatch {} meta {} pages {} target {} ready {}",
                it.idx,
                ms(m.dispatched),
                ms(m.meta),
                ms(m.pages),
                ms(m.target),
                ms(m.ready)
            )
        })
        .collect();
    format!("{}; admit {} ms", items.join("; "), ms(s.admitted_at))
}

/// Report the rows of an admitted request that landed since the last poll.
pub(super) fn emit_ready(s: &mut Seq, events: &mut Events) {
    for it in &mut s.items {
        if it.emitted_final {
            continue;
        }
        let n = it.meta.as_ref().expect("admitted").num_tokens;
        let upto = if it.ready { n } else { it.ready_rows.min(n) };
        if upto <= it.emitted_rows {
            continue;
        }
        events.emb_ready.push((s.id, it.idx, it.emitted_rows, upto, it.ready));
        it.emitted_rows = upto;
        it.emitted_final = it.ready;
    }
}
