//! Paged KV and recurrent-state ownership on top of the shared cache arena.

use std::collections::HashMap;

use crate::config::{Config, StateKind};
use crate::request::{MediaUse, Request};
use crate::{bail, Result};
use crate::arena::{dummy_window, ArenaCore, PrefixCore, SnapshotRef};
use crate::media_slots::{MediaItem, MediaSlots, Settled};

/// A recurrent-state command the runner applies, in order, before the
/// forward of the plan that carries it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateOp {
    /// Zero a state block.
    Reset(u32),
    /// Zero a speculative window whose request gave it up.
    ResetWindow(u32),
    /// Apply the first `accepted` tokens of the request's last speculative
    /// window, and what the window held before it, to its state.
    Commit { state: u32, window: u32, accepted: u32 },
    /// Copy a prefix snapshot into a request's working block.
    Restore { src: u32, dst: u32 },
}

impl StateOp {
    /// Two words: `(source, target)` of a restore, `(-1, block)` and
    /// `(-2, window)` of the resets, and `(-2 - accepted, state | window <<
    /// 32)` of a commit.
    pub fn words(self) -> (i64, i64) {
        match self {
            StateOp::Restore { src, dst } => (src as i64, dst as i64),
            StateOp::Reset(block) => (-1, block as i64),
            StateOp::ResetWindow(window) => (-2, window as i64),
            StateOp::Commit { state, window, accepted } => {
                (-2 - accepted as i64, state as i64 | (window as i64) << 32)
            }
        }
    }
}

/// Recurrent-state groups. Working blocks and prefix snapshots use the same
/// slot grid, so their ids index the same tensors.
struct StateGroups {
    working: usize,
    /// Absent for compressor state, which a prefix hit cannot restore.
    snapshot: Option<usize>,
    span: usize,
    /// Snapshot grid, in tokens.
    stride_tokens: usize,
    /// Speculative windows, one per request, of a runner that speculates:
    /// their group and the padding slot.
    window: Option<(usize, usize)>,
}

/// Redundant snapshots a full cache keeps for the next ones to take their
/// slots. The rest, such as one per chunk of a long prompt, make room for KV.
const MAX_SUPERSEDED: usize = 8;

/// Working block 0 is the padding target of graph-captured rows.
const DUMMY_BLOCK: u32 = 0;

/// Encoded media rows, cached by content and shared by the prompts that
/// show them. An unheld item stays until its slots are wanted.
struct MediaCache {
    group: usize,
    span: usize,
    rows_per_slot: usize,
    /// Items are filled by an encoder outside the plans, never locally.
    remote: bool,
    slots: MediaSlots,
    /// Items claimed for requests not yet admitted: `(item index, item)`.
    claims: HashMap<u64, Vec<(u32, u32)>>,
    /// Items an outside encoder may be writing, by request and item index.
    pins: HashMap<(u64, u32), u32>,
    /// `(seq_id, item index)` an outside encoder must fill again.
    wants: Vec<(u64, u32)>,
}

/// A plan row's media: the items to encode (`(index, slots)`) and every
/// item's slots.
pub type RowMedia = (Vec<(u32, Vec<u32>)>, Vec<Vec<u32>>);

/// What a media claim found: whether the item was cached (nothing to
/// write), its slots, and the zeroes and state commands to run before an
/// encoder may write.
pub type MediaClaim = (bool, Vec<u32>, Vec<u32>, Vec<(i64, i64)>);

pub struct KvCache {
    arena: ArenaCore,
    prefix: Option<PrefixCore>,
    group: usize,
    state: Option<StateGroups>,
    kv_span: usize,
    pub page_size: usize,
    pub num_pages: usize,
    /// Prefix-cache statistics: prompt pages looked up and pages hit.
    pub num_allocated_pages: usize,
    pub num_hit_pages: usize,
    /// State commands for the next launched plan.
    pub ops: Vec<StateOp>,
    /// Encoded media items in arena slots, when registered.
    mm: Option<MediaCache>,
    /// Media slots released since the last plan. The next plan zeroes them
    /// before its forward: their pages may come back as KV pages, whose
    /// unwritten slots must not read as NaN.
    pub mm_zero: Vec<u32>,
}

impl KvCache {
    pub fn new(cfg: &Config) -> Result<Self> {
        let kv_span = cfg.kv_span.max(1);
        let mut arena = ArenaCore::new(cfg.num_pages)?;
        let group = arena.register(kv_span, false)?;
        let num_pages = cfg.num_pages / kv_span;
        let state = match &cfg.state {
            Some(s) => {
                let ssm = s.kind == StateKind::Ssm;
                let working = arena.register(s.span, true)?;
                let snapshot = if ssm { Some(arena.register(s.span, true)?) } else { None };
                if arena.allocate(working, 1, Some(DUMMY_BLOCK as usize))?.is_none() {
                    bail!("cannot reserve the padding state block");
                }
                let window = if s.window_span > 0 {
                    let (group, dummy) = (arena.register(s.window_span, true)?, dummy_window(s.span, s.window_span));
                    if arena.allocate(group, 1, Some(dummy))?.is_none() {
                        bail!("cannot reserve the padding window");
                    }
                    Some((group, dummy))
                } else {
                    None
                };
                Some(StateGroups {
                    working,
                    snapshot,
                    span: s.span,
                    stride_tokens: s.snapshot_stride.max(1) * cfg.page_size,
                    window,
                })
            }
            None => None,
        };
        for &page in &cfg.reserved_pages {
            if arena.allocate(group, 1, Some(page as usize))?.is_none() {
                bail!("cannot reserve KV page {page}");
            }
        }
        Ok(Self {
            arena,
            prefix: cfg.prefix_cache.then(|| PrefixCore::new(num_pages)),
            group,
            state,
            kv_span,
            page_size: cfg.page_size,
            num_pages,
            num_allocated_pages: 0,
            num_hit_pages: 0,
            ops: Vec::new(),
            mm: None,
            mm_zero: Vec::new(),
        })
    }

    pub fn has_prefix(&self) -> bool {
        self.prefix.is_some()
    }

    pub fn has_state(&self) -> bool {
        self.state.is_some()
    }

    /// Slots of a request's recurrent state: its block and, when the runner
    /// speculates, its window. 0 without recurrent state.
    pub fn state_width(&self) -> usize {
        self.state.as_ref().map_or(0, |s| 1 + s.window.is_some() as usize)
    }

    /// Snapshot grid in tokens when prefill chunks should end on it.
    pub fn snapshot_stride(&self) -> Option<usize> {
        self.state
            .as_ref()
            .filter(|s| s.snapshot.is_some() && self.prefix.is_some())
            .map(|s| s.stride_tokens)
    }

    fn free_slots(&self, group: usize) -> usize {
        self.arena.counts(group).map(|c| c.0).unwrap_or(0)
    }

    /// KV pages available to new work: free pages plus those that reclaiming
    /// prefix snapshots would free.
    pub fn num_free(&self) -> usize {
        let reclaimable = match (&self.state, &self.prefix) {
            (Some(s), Some(p)) if s.snapshot.is_some() => p.reclaimable() * s.span,
            _ => 0,
        };
        let idle_media = self.mm.as_ref().map_or(0, |m| m.slots.idle_slots * m.span);
        self.num_pages.min(self.free_slots(self.group) + (reclaimable + idle_media) / self.kv_span)
    }

    // ---- media items ------------------------------------------------------

    /// Register the group whose slots hold encoded media rows, `rows` per
    /// slot of `span` pages. Its slots compete with KV pages: a claim evicts
    /// cached prefix pages like a KV allocation does, and unheld items go
    /// first. `remote` items are filled by an encoder outside the plans.
    pub fn register_mm(&mut self, span: usize, rows: usize, remote: bool) -> Result<()> {
        if self.mm.is_some() {
            bail!("media slots are already registered");
        }
        if rows == 0 {
            bail!("a media slot must hold at least one row");
        }
        let group = self.arena.register(span, true)?;
        self.mm = Some(MediaCache {
            group,
            span,
            rows_per_slot: rows,
            remote,
            slots: MediaSlots::default(),
            claims: HashMap::new(),
            pins: HashMap::new(),
            wants: Vec::new(),
        });
        Ok(())
    }

    pub(crate) fn has_media_cache(&self) -> bool {
        self.mm.is_some()
    }

    /// Encoded media rows a slot holds (1 without media slots).
    pub fn mm_rows_per_slot(&self) -> usize {
        self.mm.as_ref().map_or(1, |m| m.rows_per_slot)
    }

    /// Media slots in use: held by an item some request holds (or an
    /// encoder writes). Cached items no request holds are reclaimable and
    /// not counted.
    pub fn mm_busy(&self) -> usize {
        self.mm.as_ref().map_or(0, |m| m.slots.held - m.slots.idle_slots)
    }

    /// `(seq_id, item index)` an outside encoder must fill again: a
    /// recompute needs an item no longer cached.
    pub fn take_media_wants(&mut self) -> Vec<(u64, u32)> {
        self.mm.as_mut().map_or_else(Vec::new, |m| std::mem::take(&mut m.wants))
    }

    fn media(&mut self) -> Result<&mut MediaCache> {
        match self.mm.as_mut() {
            Some(m) => Ok(m),
            None => bail!("media slots are not registered"),
        }
    }

    fn item(&mut self, id: u32) -> &mut MediaItem {
        self.mm.as_mut().unwrap().slots.item(id)
    }

    fn new_item(&mut self, item: MediaItem) -> u32 {
        self.mm.as_mut().unwrap().slots.insert(item)
    }

    /// Return an item's slots to the arena; `written` ones are zeroed by the
    /// next plan, before anything else lands on their pages.
    fn drop_slots(&mut self, slots: Vec<u32>, written: bool) -> Result<()> {
        if written {
            self.mm_zero.extend_from_slice(&slots);
        }
        let group = self.mm.as_ref().unwrap().group;
        self.arena.free(group, slots.into_iter().map(|s| s as usize).collect())?;
        Ok(())
    }

    fn settled(&mut self, settled: Settled) -> Result<()> {
        match settled {
            Settled::Kept => Ok(()),
            Settled::Dropped { slots, written } => self.drop_slots(slots, written),
        }
    }

    fn settle(&mut self, id: u32) -> Result<()> {
        let settled = self.mm.as_mut().unwrap().slots.settle(id);
        self.settled(settled)
    }

    fn hold(&mut self, id: u32) {
        self.mm.as_mut().unwrap().slots.hold(id);
    }

    fn unhold(&mut self, id: u32) -> Result<()> {
        let settled = self.mm.as_mut().unwrap().slots.unhold(id)?;
        self.settled(settled)
    }

    /// Evict the least recently released unheld item.
    fn reclaim_media(&mut self) -> Result<bool> {
        let Some(slots) = self.mm.as_mut().and_then(|m| m.slots.evict()) else {
            return Ok(false);
        };
        self.drop_slots(slots, true)?;
        Ok(true)
    }

    fn alloc_slots(&mut self, count: usize) -> Result<Option<Vec<u32>>> {
        let group = self.media()?.group;
        Ok(self.alloc(group, count)?.map(|s| s.into_iter().map(|x| x as u32).collect()))
    }

    /// Hold the media items the request's next prefill still embeds (those
    /// ending past its progress): cached ones are shared, missing ones are
    /// claimed for local encoding. False when the arena cannot hold them, or
    /// when an item only an outside encoder can fill is missing (it is
    /// wanted once).
    pub fn acquire_media(&mut self, req: &mut Request) -> Result<bool> {
        let Some(m) = self.mm.as_ref() else {
            return Ok(true);
        };
        let (rows_per_slot, remote) = (m.rows_per_slot, m.remote);
        let mut ok = true;
        for i in 0..req.media.len() {
            let MediaUse { key, rows, end, item, wanted, .. } = req.media[i];
            if item.is_some() || end <= req.computed {
                continue;
            }
            // The item an outside encoder is still filling for this request,
            // else the cached one.
            let m = self.mm.as_ref().unwrap();
            let found = m.pins.get(&(req.seq_id, i as u32)).or_else(|| m.slots.index.get(&key)).copied();
            if let Some(id) = found {
                self.hold(id);
                req.media[i].item = Some(id);
                req.media[i].new = true;
                continue;
            }
            if remote {
                if !wanted {
                    self.mm.as_mut().unwrap().wants.push((req.seq_id, i as u32));
                    req.media[i].wanted = true;
                }
                ok = false;
                continue;
            }
            let Some(slots) = self.alloc_slots(rows.div_ceil(rows_per_slot))? else {
                return Ok(false);
            };
            let id = self.new_item(MediaItem {
                key,
                slots,
                refs: 1,
                pinned: false,
                fresh: true,
                indexed: true,
                idle: false,
                stamp: 0,
            });
            self.mm.as_mut().unwrap().slots.index.insert(key, id);
            req.media[i].item = Some(id);
            req.media[i].new = true;
        }
        Ok(ok)
    }

    /// Give back the items held since this scheduling pass began; an item
    /// claimed for local encoding and named by no plan goes back unwritten.
    pub fn release_new_media(&mut self, req: &mut Request) -> Result<()> {
        for i in 0..req.media.len() {
            if std::mem::take(&mut req.media[i].new)
                && let Some(id) = req.media[i].item.take()
            {
                self.unhold(id)?;
            }
        }
        Ok(())
    }

    /// Release every item the request holds.
    pub fn release_media(&mut self, req: &mut Request) -> Result<()> {
        for i in 0..req.media.len() {
            if let Some(id) = req.media[i].item.take() {
                self.unhold(id)?;
            }
        }
        Ok(())
    }

    /// For a plan row: the items to encode (`(index, slots)`, now named)
    /// and every item's slots, empty for one the request does not hold.
    pub fn media_for_row(&mut self, req: &Request) -> RowMedia {
        let mut encode = Vec::new();
        let mut read = Vec::with_capacity(req.media.len());
        for (i, u) in req.media.iter().enumerate() {
            match u.item {
                Some(id) => {
                    let item = self.item(id);
                    if std::mem::take(&mut item.fresh) {
                        encode.push((i as u32, item.slots.clone()));
                    }
                    read.push(item.slots.clone());
                }
                None => read.push(Vec::new()),
            }
        }
        (encode, read)
    }

    /// Claim media item `idx` of request `seq_id` (admitted as `req`, or
    /// not yet) for an encoder outside the plans; `None` when the arena
    /// cannot hold it. A cached item is shared and needs no write.
    /// Otherwise the item stays pinned until `unpin`, and the claim hands
    /// over what the next plan would run before its forward: the media
    /// slots to zero, then the state commands (`(src, dst)`, `src < 0` for a
    /// reset). Either may cover the slots, so the caller runs them, in that
    /// order, before the encoder may write.
    pub fn claim_media(
        &mut self,
        seq_id: u64,
        idx: u32,
        key: u64,
        count: usize,
        mut req: Option<&mut Request>,
    ) -> Result<Option<MediaClaim>> {
        if let Some(req) = req.as_deref_mut() {
            match req.media.get(idx as usize) {
                // Found again since it was wanted: nothing to write.
                Some(u) if u.key == key && u.item.is_some() => {
                    let slots = self.item(u.item.unwrap()).slots.clone();
                    let rows = u.rows;
                    req.note_arrival(idx as usize, rows, true);
                    return Ok(Some((true, slots, Vec::new(), Vec::new())));
                }
                Some(u) if u.key == key => {}
                _ => bail!("request {seq_id} has no media item {idx} with that key"),
            }
            if self.mm.as_ref().is_some_and(|m| m.pins.contains_key(&(seq_id, idx))) {
                bail!("request {seq_id} media item {idx} is already being written");
            }
        }
        let hit = self.media()?.slots.index.get(&key).copied();
        let (id, claim) = match hit {
            Some(id) => {
                self.hold(id);
                (id, (true, self.item(id).slots.clone(), Vec::new(), Vec::new()))
            }
            None => {
                let Some(slots) = self.alloc_slots(count)? else {
                    return Ok(None);
                };
                let zero = std::mem::take(&mut self.mm_zero);
                let ops = std::mem::take(&mut self.ops)
                    .into_iter()
                    .map(StateOp::words)
                    .collect();
                let id = self.new_item(MediaItem {
                    key,
                    slots: slots.clone(),
                    refs: 1,
                    pinned: true,
                    fresh: false,
                    indexed: false,
                    idle: false,
                    stamp: 0,
                });
                self.mm.as_mut().unwrap().pins.insert((seq_id, idx), id);
                (id, (false, slots, zero, ops))
            }
        };
        match req {
            Some(req) => {
                req.media[idx as usize].item = Some(id);
                req.media[idx as usize].wanted = false;
                // Filled again: prefill waits for the rows, unless cached.
                let (cached, rows) = (claim.0, req.media[idx as usize].rows);
                req.note_arrival(idx as usize, if cached { rows } else { 0 }, cached);
            }
            None => self.mm.as_mut().unwrap().claims.entry(seq_id).or_default().push((idx, id)),
        }
        Ok(Some(claim))
    }

    /// Hand a newly admitted request the items claimed for it.
    pub fn attach_media(&mut self, req: &mut Request) -> Result<()> {
        let Some(claims) = self.mm.as_mut().and_then(|m| m.claims.remove(&req.seq_id)) else {
            return Ok(());
        };
        for (idx, id) in claims {
            match req.media.get_mut(idx as usize) {
                Some(u) if u.item.is_none() && u.key == self.mm.as_ref().unwrap().slots.items[id as usize].as_ref().unwrap().key => {
                    u.item = Some(id);
                }
                _ => bail!("request {} has no media item {idx} for its claim", req.seq_id),
            }
        }
        Ok(())
    }

    /// No encoder writes item `idx` of request `seq_id` any more; `ok` when
    /// all its rows landed, and only then is it cached for other prompts.
    /// Also drops the claim of a request never admitted.
    pub fn unpin(&mut self, seq_id: u64, idx: u32, ok: bool) -> Result<()> {
        let m = self.media()?;
        if let Some(id) = m.pins.remove(&(seq_id, idx)) {
            let item = m.slots.item(id);
            item.pinned = false;
            let key = item.key;
            if ok && !m.slots.index.contains_key(&key) {
                m.slots.index(id);
            }
            self.settle(id)?;
        }
        let m = self.mm.as_mut().unwrap();
        let mut drop = None;
        if let Some(claims) = m.claims.get_mut(&seq_id) {
            if let Some(pos) = claims.iter().position(|&(i, _)| i == idx) {
                drop = Some(claims.remove(pos).1);
            }
            if claims.is_empty() {
                m.claims.remove(&seq_id);
            }
        }
        if let Some(id) = drop {
            self.unhold(id)?;
        }
        Ok(())
    }

    // ---- arena -----------------------------------------------------------

    /// Detach and free the snapshot of `page`.
    fn release_snapshot(&mut self, page: usize) -> Result<()> {
        let (Some(group), Some(prefix)) =
            (self.state.as_ref().and_then(|s| s.snapshot), self.prefix.as_mut())
        else {
            return Ok(());
        };
        if let Some(slot) = prefix.snapshot(page)? {
            prefix.can_release_snapshot(page)?;
            // Zeroed before its arena pages can hold anything else: a KV
            // page's unwritten slots must never read as NaN.
            self.ops.push(StateOp::Reset(slot as u32));
            self.arena.free(group, vec![slot])?;
        }
        prefix.set_snapshot(page, None)?;
        Ok(())
    }

    /// Forget the prefix entry of a KV page whose arena pages were taken.
    fn evict_page(&mut self, page: usize) -> Result<()> {
        if let Some(prefix) = self.prefix.as_ref() {
            prefix.assert_evictable(page)?;
        }
        self.release_snapshot(page)?;
        if let Some(prefix) = self.prefix.as_mut() {
            prefix.evict(page)?;
        }
        Ok(())
    }

    /// Forget every cached prefix page and its snapshot, and every cached
    /// media item, before the arena's memory is discarded (sleep mode): a
    /// later hit would read zeroes. Requires that no request holds a page.
    /// Returns the number of slots dropped (prefix pages plus media slots).
    pub fn drop_cached_contents(&mut self) -> Result<usize> {
        let media = self.mm.as_ref().map_or(0, |m| m.slots.idle_slots);
        while self.reclaim_media()? {}
        if self.prefix.is_none() {
            return Ok(media);
        }
        let retained = self.arena.retained_slots(self.group)?;
        for &page in &retained {
            self.evict_page(page)?;
        }
        self.arena.discard_cached(self.group, retained.clone())?;
        Ok(media + retained.len())
    }

    /// Free a redundant snapshot, or else the least recently used unpinned one.
    fn reclaim_snapshot(&mut self) -> Result<bool> {
        if self.state.as_ref().and_then(|s| s.snapshot).is_none() {
            return Ok(false);
        }
        let Some(page) = self.prefix.as_mut().and_then(|p| p.take_superseded().or(p.oldest_snapshot())) else {
            return Ok(false);
        };
        self.release_snapshot(page)?;
        Ok(true)
    }

    /// Claim `count` slots of `group`, reclaiming snapshots for any other
    /// group, and drop the prefix entries of KV pages the claim overwrites.
    fn alloc(&mut self, group: usize, count: usize) -> Result<Option<Vec<usize>>> {
        let donor = self.state.as_ref().and_then(|s| s.snapshot).filter(|&s| s != group);
        while self.free_slots(group) < count {
            if self.reclaim_media()? {
                continue;
            }
            if donor.is_none() || !self.reclaim_snapshot()? {
                return Ok(None);
            }
        }
        let Some(slots) = self.arena.allocate(group, count, None)? else {
            return Ok(None);
        };
        if self.prefix.is_some() {
            for (g, slot) in self.arena.invalidate(group, slots.clone(), vec![true], false)? {
                if g == self.group {
                    self.evict_page(slot)?;
                }
            }
        }
        Ok(Some(slots))
    }

    /// Reserve the prompt and the first decode write in one allocation.
    /// A page-aligned prompt needs one extra, initially unwritten, page.
    pub(crate) fn reserve_handoff(&mut self, prompt_len: usize) -> Result<Option<Vec<u32>>> {
        let count = (prompt_len + 1).div_ceil(self.page_size);
        Ok(self.alloc(self.group, count)?.map(|pages| {
            pages.into_iter().map(|page| page as u32).collect()
        }))
    }

    /// Claim one page. With a prefix cache the page's previous tenant is
    /// evicted from the index and, for `cacheable`, the page is registered
    /// under the hash of `req`'s first `n_tokens` tokens.
    fn allocate(&mut self, cacheable: Option<(&mut Request, usize)>) -> Result<u32> {
        let Some(slots) = self.alloc(self.group, 1)? else {
            bail!("no free kv arena slot");
        };
        let page = slots[0];
        if self.prefix.is_some() {
            self.release_snapshot(page)?;
            let prefix = self.prefix.as_mut().unwrap();
            prefix.evict(page)?;
            if let Some((req, n_tokens)) = cacheable {
                let hash = req.page_hash(self.page_size, n_tokens / self.page_size - 1);
                prefix.register(page, hash, req.canary(), true)?;
            }
            prefix.retain(vec![page])?;
        }
        Ok(page as u32)
    }

    /// Release a request's pages and working state.
    pub fn free(&mut self, req: &mut Request) -> Result<()> {
        let pages: Vec<usize> = req.page_table.iter().map(|&p| p as usize).collect();
        match self.prefix.as_mut() {
            Some(prefix) => prefix.release_arena(&mut self.arena, self.group, pages)?,
            None => self.arena.free(self.group, pages)?,
        }
        if let Some(state) = &self.state {
            // As for snapshots: freed state is zeroed before reuse.
            if let Some(&block) = req.state.first() {
                self.ops.push(StateOp::Reset(block));
                self.arena.free(state.working, vec![block as usize])?;
            }
            if let (Some((group, _)), Some(&window)) = (state.window, req.state.get(1)) {
                self.ops.push(StateOp::ResetWindow(window));
                self.arena.free(group, vec![window as usize])?;
            }
        }
        req.state.clear();
        req.window_tokens = 0;
        Ok(())
    }

    /// Claim the request's state block, zeroed before the next step, and its
    /// speculative window. False when the arena cannot hold them.
    pub fn alloc_state(&mut self, req: &mut Request) -> Result<bool> {
        let Some((working, window)) = self.state.as_ref().map(|s| (s.working, s.window)) else {
            return Ok(true);
        };
        if !req.state.is_empty() {
            return Ok(true);
        }
        let Some(mut slots) = self.alloc(working, 1)? else {
            return Ok(false);
        };
        if let Some((group, _)) = window {
            match self.alloc(group, 1)? {
                Some(got) => slots.extend(got),
                None => {
                    self.arena.free(working, slots)?;
                    return Ok(false);
                }
            }
        }
        self.ops.push(StateOp::Reset(slots[0] as u32));
        req.state = slots.into_iter().map(|b| b as u32).collect();
        Ok(true)
    }

    // ---- prefix cache ----------------------------------------------------

    /// Grow the page table to cover `seq_len` tokens. With `cacheable`, the
    /// pages whose last slot this step writes are registered for prefix
    /// reuse: a page is registered only by the step that fills it, since a
    /// later chunk may never run. A prefill chunk also registers the earlier
    /// page it completes.
    pub fn grow(&mut self, req: &mut Request, seq_len: usize, cacheable: bool) -> Result<()> {
        let have = req.page_table.len();
        let ps = self.page_size;
        if cacheable && self.prefix.is_some() && !req.computed_prompt() {
            for n_pages in req.computed / ps + 1..=(seq_len / ps).min(have) {
                self.register_boundary(req, n_pages * ps - 1)?;
            }
        }
        let want = seq_len.div_ceil(ps);
        for i in have..want {
            let end = (i + 1) * ps;
            let page = if cacheable && self.prefix.is_some() && end <= seq_len {
                self.allocate(Some((req, end)))?
            } else {
                self.allocate(None)?
            };
            req.page_table.push(page);
        }
        Ok(())
    }

    /// Pin the longest cached prefix of a request that owns no pages yet and
    /// count it as computed. At least one token is left to compute so the
    /// step still produces a sample. With recurrent state the prefix is cut
    /// back to the deepest page whose snapshot is valid, and the snapshot is
    /// restored into the request's working block. Returns the number of
    /// prompt pages found in the index, cut back or not.
    pub fn retain_prefix(&mut self, req: &mut Request) -> Result<usize> {
        let Some(prefix) = self.prefix.as_mut() else {
            return Ok(0);
        };
        if !req.page_table.is_empty() {
            bail!("prefix lookup on a request that owns pages");
        }
        if !req.computed_prompt() {
            self.num_allocated_pages += req.len().div_ceil(self.page_size);
        }
        let count = req.len() / self.page_size;
        let canary = req.canary();
        let page_size = self.page_size;
        let pages = prefix.scan(count, &canary, |i| {
            Ok::<isize, crate::EngineError>(req.page_hash(page_size, i))
        })?;
        let pages = prefix.retain_pages(&mut self.arena, self.group, pages)?;
        for (g, slot) in self.arena.invalidate_claimed(self.group, vec![true], true)? {
            if g == self.group {
                self.evict_page(slot)?;
            }
        }
        req.page_table.extend(pages.iter().map(|&p| p as u32));
        req.computed += pages.len() * self.page_size;
        let found = pages.len();
        self.num_hit_pages += found;
        if req.computed == 0 {
            return Ok(found);
        }
        let stride = self.snapshot_stride();
        match self.state.as_ref().map(|s| s.snapshot.is_some()) {
            None => {
                if req.computed >= req.len() {
                    req.computed = req.len() - 1;
                }
                return Ok(found);
            }
            Some(false) => {
                // Compressor windows are not cached: keep the pinned pages
                // as allocation targets and recompute the prompt.
                self.num_hit_pages -= req.computed / self.page_size;
                req.computed = 0;
                return Ok(found);
            }
            Some(true) => {}
        }
        // Recomputing one token would apply its recurrence twice; give back
        // the whole last page instead.
        if req.computed >= req.len() {
            req.computed -= self.page_size;
            self.num_hit_pages -= 1;
        }
        let prefix = self.prefix.as_mut().unwrap();
        // Remember the branch point even if we must replay all these pages.
        // A later sibling can then restore the state recorded during replay.
        req.shared_prefix_end = req.computed;
        // The snapshot it would best resume from, taken or not. Once per
        // request: one that is put back looks the prefix up again.
        let boundary = stride.map_or(0, |stride| req.computed / stride * stride);
        if boundary > 0 && !std::mem::replace(&mut req.branched, true) {
            prefix.note_branch(req.page_table[boundary / self.page_size - 1] as usize)?;
        }
        while req.computed > 0 {
            let page = req.page_table[req.computed / self.page_size - 1] as usize;
            if let Some(src) = prefix.valid_snapshot(page)? {
                let Some(&dst) = req.state.first() else {
                    bail!("snapshot restore without a working block");
                };
                req.last_snapshot = Some(prefix.resume_snapshot(page));
                self.ops.push(StateOp::Restore { src: src as u32, dst });
                return Ok(found);
            }
            req.computed -= self.page_size;
            self.num_hit_pages -= 1;
        }
        Ok(found)
    }

    /// Register the page completed by the committed token at `pos`.
    pub fn register_boundary(&mut self, req: &mut Request, pos: usize) -> Result<()> {
        let Some(prefix) = self.prefix.as_mut() else {
            return Ok(());
        };
        let n = pos + 1;
        if !n.is_multiple_of(self.page_size) {
            return Ok(());
        }
        let idx = n / self.page_size - 1;
        if idx < req.page_table.len() {
            let hash = req.page_hash(self.page_size, idx);
            prefix.register(req.page_table[idx] as usize, hash, req.canary(), false)?;
        }
        Ok(())
    }

    /// Check a prefix snapshot without changing its eviction order.
    pub fn has_valid_snapshot(&self, page: u32) -> Result<bool> {
        let Some(prefix) = &self.prefix else {
            return Ok(false);
        };
        Ok(prefix.has_valid_snapshot(page as usize)?)
    }

    /// Snapshot block for the state after the first `n_tokens` tokens, held
    /// by `page` (the page those tokens end), or `None` when that boundary is
    /// off the snapshot grid, the page is not indexed, or the arena has no
    /// room. Called for a step about to launch; the snapshot becomes valid
    /// with [`KvCache::publish_snapshot`] once that step is enqueued. `last` is
    /// the request's previous snapshot, replaced by this one.
    pub fn reserve_snapshot(
        &mut self,
        page: u32,
        n_tokens: usize,
        last: &mut Option<SnapshotRef>,
    ) -> Result<Option<u32>> {
        let Some((snapshot, stride)) =
            self.state.as_ref().and_then(|s| Some((s.snapshot?, s.stride_tokens)))
        else {
            return Ok(None);
        };
        let Some(prefix) = self.prefix.as_mut() else {
            return Ok(None);
        };
        let page = page as usize;
        if n_tokens == 0 || !n_tokens.is_multiple_of(stride) || !prefix.cacheable(page)? {
            return Ok(None);
        }
        let slot = match prefix.prepare_snapshot(page)? {
            Some(slot) => slot,
            None => {
                let Some(slot) = self.snapshot_slot(snapshot)? else {
                    return Ok(None);
                };
                self.prefix.as_mut().unwrap().set_snapshot(page, Some(slot))?;
                slot
            }
        };
        *last = Some(self.prefix.as_mut().unwrap().chain_snapshot(page, *last));
        Ok(Some(slot as u32))
    }

    /// A slot for a new snapshot: an empty one, else that of a redundant
    /// snapshot. If that were freed instead, scattered KV pages would soon fill
    /// it, and the next snapshot, which spans many pages, would evict parts of
    /// other chains.
    fn snapshot_slot(&mut self, group: usize) -> Result<Option<usize>> {
        let prefix = self.prefix.as_mut().expect("snapshots need a prefix index");
        if !self.arena.has_empty_slot(group)?
            && let Some(old) = prefix.take_superseded()
        {
            let slot = prefix.snapshot(old)?;
            prefix.set_snapshot(old, None)?;
            return Ok(slot);
        }
        loop {
            if let Some(slots) = self.alloc(group, 1)? {
                return Ok(Some(slots[0]));
            }
            if !self.reclaim_snapshot()? {
                return Ok(None);
            }
        }
    }

    pub fn publish_snapshot(&mut self, page: u32, slot: u32) -> Result<()> {
        let Some(prefix) = self.prefix.as_mut() else {
            return Ok(());
        };
        prefix.publish(page as usize, slot as usize)?;
        prefix.supersede_snapshots(page as usize);
        let Some(group) = self.state.as_ref().and_then(|s| s.snapshot) else {
            return Ok(());
        };
        while let Some(prefix) = self.prefix.as_mut()
            && prefix.num_superseded() > MAX_SUPERSEDED
            && !self.arena.has_empty_slot(group)?
            && let Some(old) = prefix.take_superseded()
        {
            self.release_snapshot(old)?;
        }
        Ok(())
    }
}

impl KvCache {
    /// Media items: every live slot belongs to one item, each item is held
    /// as often as requests and claims name it, and the counts agree.
    fn check_media(&self, media: &[&[MediaUse]]) -> Result<()> {
        let Some(m) = &self.mm else {
            if media.iter().any(|uses| uses.iter().any(|u| u.item.is_some())) {
                bail!("a request holds media without a media group");
            }
            return Ok(());
        };
        let mut refs = vec![0u32; m.slots.items.len()];
        let held_ids = media.iter().flat_map(|uses| uses.iter().filter_map(|u| u.item));
        let claimed = m.claims.values().flat_map(|c| c.iter().map(|&(_, id)| id));
        for id in held_ids.chain(claimed) {
            match refs.get_mut(id as usize) {
                Some(n) if m.slots.items[id as usize].is_some() => *n += 1,
                _ => bail!("media item {id} is held but gone"),
            }
        }
        let live: std::collections::BTreeSet<usize> = self.arena.live_slots(m.group)?.into_iter().collect();
        let mut slots = std::collections::BTreeSet::new();
        let (mut held, mut idle) = (0, 0);
        for (id, item) in m.slots.items.iter().enumerate() {
            let Some(item) = item else { continue };
            if item.refs != refs[id] {
                bail!("media item {id} counts {} holders, has {}", item.refs, refs[id]);
            }
            if item.idle != (item.refs == 0 && !item.pinned) {
                bail!("media item {id} is idle {} with {} holders", item.idle, item.refs);
            }
            if item.indexed != (m.slots.index.get(&item.key) == Some(&(id as u32))) {
                bail!("media item {id} disagrees with the index");
            }
            if item.pinned != m.pins.values().any(|&p| p as usize == id) {
                bail!("media item {id} disagrees with the pins");
            }
            for &s in &item.slots {
                if !slots.insert(s as usize) || !live.contains(&(s as usize)) {
                    bail!("media slot {s} is shared or free");
                }
            }
            held += item.slots.len();
            if item.idle {
                idle += item.slots.len();
            }
        }
        if slots.len() != live.len() || held != m.slots.held || idle != m.slots.idle_slots {
            bail!("{} media slots live, {} in items, {} held, {}/{} idle", live.len(), slots.len(), m.slots.held, idle, m.slots.idle_slots);
        }
        Ok(())
    }

    /// Check page and state-block ownership against the requests that hold
    /// them: `tables` are the page tables of every request that still owns
    /// pages, `states` their state blocks and windows. Returns the first
    /// broken invariant.
    pub fn check(&self, tables: &[&[u32]], states: &[&[u32]], media: &[&[MediaUse]], reserved: &[u32]) -> Result<()> {
        self.check_media(media)?;
        let mut holders = vec![0usize; self.num_pages];
        for table in tables {
            for &p in *table {
                let Some(n) = holders.get_mut(p as usize) else {
                    bail!("page {p} is outside the cache");
                };
                *n += 1;
            }
        }
        for &p in reserved {
            if holders[p as usize] != 0 {
                bail!("reserved page {p} is in a page table");
            }
        }
        let live = self.arena.live_slots(self.group)?;
        let mut is_live = vec![false; self.num_pages];
        for &p in &live {
            is_live[p] = true;
        }
        let refs = self.prefix.as_ref().map(|p| p.refs());
        for p in 0..self.num_pages {
            let reserved_page = reserved.contains(&(p as u32));
            if let Some(refs) = &refs {
                if refs[p] != holders[p] {
                    bail!("page {p}: {} prefix references for {} page tables", refs[p], holders[p]);
                }
            } else if holders[p] > 1 {
                bail!("page {p} is in {} page tables without a prefix cache", holders[p]);
            }
            if is_live[p] != (holders[p] > 0 || reserved_page) {
                bail!("page {p}: live {} with {} holders", is_live[p], holders[p]);
            }
        }
        let Some(state) = &self.state else {
            if states.iter().any(|s| !s.is_empty()) {
                bail!("a request holds state blocks without recurrent state");
            }
            return Ok(());
        };
        let groups = [Some((state.working, DUMMY_BLOCK as usize)), state.window];
        for (column, (group, dummy)) in groups.into_iter().flatten().enumerate() {
            let mut owned = std::collections::BTreeSet::from([dummy]);
            for slots in states.iter().filter(|s| !s.is_empty()) {
                let Some(&slot) = slots.get(column) else {
                    bail!("a request holds no state slot {column}");
                };
                if !owned.insert(slot as usize) {
                    bail!("state slot {column} {slot} is held twice");
                }
            }
            let live: std::collections::BTreeSet<usize> = self.arena.live_slots(group)?.into_iter().collect();
            if live != owned {
                let leaked: Vec<_> = live.difference(&owned).collect();
                let unowned: Vec<_> = owned.difference(&live).collect();
                bail!("state slots {column}: leaked {leaked:?}, held but free {unowned:?}");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ScheduleMethod, StateConfig};
    use crate::request::Extras;

    const PAGE: usize = 4;
    /// Tokens between snapshots, and arena pages of one.
    const STRIDE: usize = 2 * PAGE;
    const SPAN: usize = 6;

    fn cache(num_pages: usize) -> KvCache {
        KvCache::new(&Config {
            page_size: PAGE, num_pages, kv_span: 1,
            state: Some(StateConfig { kind: StateKind::Ssm, span: SPAN, snapshot_stride: 2, snapshot_alignment: PAGE, window_span: 0 }),
            reserved_pages: Vec::new(), prefix_cache: true, maxd: 8, maxp: 64, max_num_batched_tokens: 64, minp: 1,
            iterp: 1, init_new_token_ratio: 0.1, min_new_token_ratio: 0.1, method: ScheduleMethod::ChunkedPrefill,
            pp_size: 1, world_size: 1, spec_k: 0, spec_max_batch: 0, max_len: 0, collect_lag: 1, table_rows: 8,
        })
        .unwrap()
    }

    /// Prefill `prompt` in one step and finish: the tokens taken from the
    /// cache, and the slot of the new snapshot.
    fn run(kv: &mut KvCache, prompt: &[i32]) -> (usize, Option<u32>) {
        let mut req = Request::new(0, prompt.to_vec(), Vec::new(), 1, true, Extras::default());
        assert!(kv.alloc_state(&mut req).unwrap());
        kv.retain_prefix(&mut req).unwrap();
        let hit = req.computed;
        kv.grow(&mut req, prompt.len(), true).unwrap();
        let end = prompt.len() / STRIDE * STRIDE;
        let mut slot = None;
        if end > hit {
            let page = req.page_table[end / PAGE - 1];
            slot = kv.reserve_snapshot(page, end, &mut req.last_snapshot).unwrap();
            kv.publish_snapshot(page, slot.unwrap()).unwrap();
        }
        kv.free(&mut req).unwrap();
        (hit, slot)
    }

    fn tokens(seed: i32, n: usize) -> Vec<i32> {
        (0..n as i32).map(|i| seed * 1000 + i).collect()
    }

    /// A cache whose pages all hold finished prompts, too short for a snapshot.
    fn full_cache(num_pages: usize) -> KvCache {
        let mut kv = cache(num_pages);
        for seed in 0..num_pages as i32 {
            assert_eq!(run(&mut kv, &tokens(100 + seed, PAGE + 1)), (0, None));
        }
        kv
    }

    #[test]
    fn snapshots_stay_while_memory_is_empty() {
        let mut kv = cache(400);
        let chat = tokens(1, 10 * STRIDE + 1);
        for turn in 1..=10 {
            run(&mut kv, &chat[..turn * STRIDE + 1]);
        }
        assert_eq!(kv.prefix.as_ref().unwrap().snapshots().iter().flatten().count(), 10);
        assert_eq!(run(&mut kv, &[&chat[..STRIDE], &tokens(2, STRIDE)].concat()).0, STRIDE);
    }

    #[test]
    fn a_conversation_reuses_the_slots_of_its_old_snapshots() {
        let mut kv = full_cache(400);
        let chat = tokens(1, 10 * STRIDE + 1);
        let mut slots = std::collections::BTreeSet::new();
        for turn in 1..=10 {
            let (hit, slot) = run(&mut kv, &chat[..turn * STRIDE + 1]);
            assert_eq!(hit, (turn - 1) * STRIDE);
            slots.insert(slot.unwrap());
        }
        // The two newest, and the one the next snapshot replaces.
        assert_eq!(slots.len(), 3);
        // A turn whose prompt ends differently falls back to the one before.
        let mut other = chat[..10 * STRIDE].to_vec();
        *other.last_mut().unwrap() = -1;
        assert_eq!(run(&mut kv, &other).0, 9 * STRIDE);
    }

    #[test]
    fn a_prefix_two_requests_branch_from_keeps_its_snapshot() {
        let mut kv = full_cache(800);
        let system = tokens(1, STRIDE);
        let first_hits: Vec<_> = (2..6)
            .map(|user| {
                let chat = [system.clone(), tokens(user, 6 * STRIDE + 1)].concat();
                for turn in 1..=7 {
                    run(&mut kv, &chat[..turn * STRIDE + 1]);
                }
                let next = [system.clone(), tokens(-user, 1)].concat();
                run(&mut kv, &next).0
            })
            .collect();
        // The first conversation replaced it; the request after it computed
        // the prefix again, and no later conversation replaces it.
        assert_eq!(first_hits, [0, STRIDE, STRIDE, STRIDE]);
    }

    #[test]
    fn another_request_does_not_lose_a_snapshot_it_resumed_from() {
        let mut kv = full_cache(400);
        let chat = tokens(1, 6 * STRIDE + 1);
        for turn in 1..=3 {
            run(&mut kv, &chat[..turn * STRIDE + 1]);
        }
        // The first is redundant until this request resumes from it.
        let fork = [&chat[..STRIDE], &tokens(2, STRIDE + 1)].concat();
        assert_eq!(run(&mut kv, &fork).0, STRIDE);
        run(&mut kv, &chat[..4 * STRIDE + 1]);
        assert_eq!(run(&mut kv, &[&chat[..STRIDE], &tokens(3, STRIDE + 1)].concat()).0, STRIDE);
    }

    #[test]
    fn redundant_snapshots_go_first_when_the_cache_is_full() {
        let mut kv = cache(40 + 4 * SPAN);
        run(&mut kv, &tokens(9, STRIDE + 1));
        let chat = tokens(1, 3 * STRIDE + 1);
        for turn in 1..=3 {
            run(&mut kv, &chat[..turn * STRIDE + 1]);
        }
        assert!(kv.reclaim_snapshot().unwrap());
        // The other conversation's is older, but still of use.
        assert_eq!(run(&mut kv, &tokens(9, 2 * STRIDE)).0, STRIDE);
    }
}
