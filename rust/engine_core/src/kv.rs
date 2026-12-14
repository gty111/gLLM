//! Paged KV and recurrent-state ownership on top of the shared cache arena.

use crate::config::{Config, StateKind};
use crate::request::Request;
use crate::{bail, Result};
use crate::arena::{ArenaCore, PrefixCore};

/// A recurrent-state command the runner applies, in order, before the
/// forward of the plan that carries it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateOp {
    /// Zero a freshly allocated working block.
    Reset(u32),
    /// Copy a prefix snapshot into a request's working block.
    Restore { src: u32, dst: u32 },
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
    /// Working blocks per request: one, or `1 + k` verify checkpoints.
    blocks: usize,
}

/// Working block 0 is the padding target of graph-captured rows.
const DUMMY_BLOCK: u32 = 0;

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
    /// Arena groups the runner fills outside the plans (encoder embeddings).
    extra: Vec<usize>,
    /// Media-row slots: the arena group and rows per slot.
    mm: Option<(usize, usize)>,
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
                if arena.allocate(working, 1, Some(DUMMY_BLOCK as usize), false)?.is_none() {
                    bail!("cannot reserve the padding state block");
                }
                Some(StateGroups {
                    working,
                    snapshot,
                    span: s.span,
                    stride_tokens: s.snapshot_stride.max(1) * cfg.page_size,
                    blocks: if ssm { 1 + cfg.spec_k } else { 1 },
                })
            }
            None => None,
        };
        for &page in &cfg.reserved_pages {
            if arena.allocate(group, 1, Some(page as usize), false)?.is_none() {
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
            extra: Vec::new(),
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

    /// Working state blocks per request: 0 without recurrent state.
    pub fn state_blocks(&self) -> usize {
        self.state.as_ref().map_or(0, |s| s.blocks)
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
        self.num_pages.min(self.free_slots(self.group) + reclaimable / self.kv_span)
    }

    // ---- pages outside the plans -----------------------------------------

    /// Register a group of `span`-page slots that the runner claims directly,
    /// such as encoder embeddings received for a request not yet admitted.
    /// Its slots compete with KV pages: a claim evicts cached prefix pages
    /// like a KV allocation does. Returns the group's id.
    pub fn register_extra(&mut self, span: usize) -> Result<usize> {
        let group = self.arena.register(span, true)?;
        self.extra.push(group);
        Ok(self.extra.len() - 1)
    }

    /// Register the group whose slots hold a prompt's encoded media rows,
    /// `rows` per slot of `span` pages; the core claims them for requests
    /// with media. Returns its extra-group id.
    pub fn register_mm(&mut self, span: usize, rows: usize) -> Result<usize> {
        if self.mm.is_some() {
            bail!("media slots are already registered");
        }
        if rows == 0 {
            bail!("a media slot must hold at least one row");
        }
        let id = self.register_extra(span)?;
        self.mm = Some((self.extra[id], rows));
        Ok(id)
    }

    /// Claim the media slots of a request whose next prefill still has
    /// media rows to embed. False when the arena cannot hold them.
    pub fn alloc_mm(&mut self, req: &mut Request) -> Result<bool> {
        let Some((group, rows)) = self.mm else {
            return Ok(true);
        };
        let need = req.extras.mm_rows.div_ceil(rows);
        if need == 0 || !req.mm_slots.is_empty() || req.computed >= req.extras.mm_end {
            return Ok(true);
        }
        let Some(slots) = self.alloc(group, need)? else {
            return Ok(false);
        };
        req.mm_slots = slots.into_iter().map(|s| s as u32).collect();
        req.mm_fresh = true;
        Ok(true)
    }

    /// Release a request's media slots. Slots a plan named may hold rows,
    /// which the next plan zeroes; fresh ones were never written.
    pub fn free_mm(&mut self, req: &mut Request) -> Result<()> {
        let Some((group, _)) = self.mm else {
            return Ok(());
        };
        if req.mm_slots.is_empty() {
            return Ok(());
        }
        let slots = std::mem::take(&mut req.mm_slots);
        if !std::mem::take(&mut req.mm_fresh) {
            self.mm_zero.extend_from_slice(&slots);
        }
        self.arena.free(group, slots.into_iter().map(|s| s as usize).collect())?;
        Ok(())
    }

    fn extra_group(&self, id: usize) -> Result<usize> {
        match self.extra.get(id) {
            Some(&g) => Ok(g),
            None => bail!("unknown extra arena group {id}"),
        }
    }

    /// Claim `count` slots of an extra group, or none if the arena cannot
    /// hold them.
    pub fn alloc_extra(&mut self, id: usize, count: usize) -> Result<Option<Vec<u32>>> {
        let group = self.extra_group(id)?;
        Ok(self.alloc(group, count)?.map(|s| s.into_iter().map(|x| x as u32).collect()))
    }

    pub fn free_extra(&mut self, id: usize, slots: Vec<u32>) -> Result<()> {
        let group = self.extra_group(id)?;
        self.arena.free(group, slots.into_iter().map(|x| x as usize).collect())?;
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

    /// Forget every cached prefix page and its snapshot, before the arena's
    /// memory is discarded (sleep mode). Requires that no request holds a
    /// page. Returns the number of pages dropped.
    pub fn drop_cached_contents(&mut self) -> Result<usize> {
        if self.prefix.is_none() {
            return Ok(0);
        }
        let retained = self.arena.slots(self.group, "retained")?;
        for &page in &retained {
            self.evict_page(page)?;
        }
        self.arena.discard_cached(self.group, retained.clone())?;
        Ok(retained.len())
    }

    /// Free the least recently used unpinned snapshot.
    fn reclaim_snapshot(&mut self) -> Result<bool> {
        if self.state.as_ref().and_then(|s| s.snapshot).is_none() {
            return Ok(false);
        }
        let Some(page) = self.prefix.as_ref().and_then(|p| p.oldest_snapshot()) else {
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
            if donor.is_none() || !self.reclaim_snapshot()? {
                return Ok(None);
            }
        }
        let Some(slots) = self.arena.allocate(group, count, None, false)? else {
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
            let blocks: Vec<usize> = req
                .state_alloc
                .drain(..)
                .filter(|&b| b != DUMMY_BLOCK)
                .map(|b| b as usize)
                .collect();
            if !blocks.is_empty() {
                // As for snapshots: freed state is zeroed before reuse.
                self.ops.extend(blocks.iter().map(|&b| StateOp::Reset(b as u32)));
                self.arena.free(state.working, blocks)?;
            }
        }
        req.state.clear();
        req.state_alloc.clear();
        Ok(())
    }

    /// Claim the request's working state blocks, zeroed before the next
    /// step. False when the arena cannot hold them.
    pub fn alloc_state(&mut self, req: &mut Request) -> Result<bool> {
        let Some((working, blocks)) = self.state.as_ref().map(|s| (s.working, s.blocks)) else {
            return Ok(true);
        };
        if !req.state.is_empty() {
            return Ok(true);
        }
        let Some(slots) = self.alloc(working, blocks)? else {
            return Ok(false);
        };
        for &b in &slots {
            self.ops.push(StateOp::Reset(b as u32));
        }
        req.state = slots.into_iter().map(|b| b as u32).collect();
        req.state_alloc = req.state.clone();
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
    /// restored into the request's working block.
    pub fn retain_prefix(&mut self, req: &mut Request) -> Result<()> {
        let Some(prefix) = self.prefix.as_mut() else {
            return Ok(());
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
        self.num_hit_pages += pages.len();
        if req.computed == 0 {
            return Ok(());
        }
        match self.state.as_ref().map(|s| s.snapshot.is_some()) {
            None => {
                if req.computed >= req.len() {
                    req.computed = req.len() - 1;
                }
                return Ok(());
            }
            Some(false) => {
                // Compressor windows are not cached: keep the pinned pages
                // as allocation targets and recompute the prompt.
                self.num_hit_pages -= req.computed / self.page_size;
                req.computed = 0;
                return Ok(());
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
        while req.computed > 0 {
            let page = req.page_table[req.computed / self.page_size - 1] as usize;
            if let Some(src) = prefix.valid_snapshot(page)? {
                let Some(&dst) = req.state.first() else {
                    bail!("snapshot restore without a working block");
                };
                self.ops.push(StateOp::Restore { src: src as u32, dst });
                return Ok(());
            }
            req.computed -= self.page_size;
            self.num_hit_pages -= 1;
        }
        Ok(())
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

    /// Snapshot block for the state after the first `n_tokens` tokens, held
    /// by `page` (the page those tokens end), or `None` when that boundary is
    /// off the snapshot grid, the page is not indexed, or the arena has no
    /// room. Called for a step about to launch; the snapshot becomes valid
    /// with [`KvCache::publish_snapshot`] once that step is enqueued.
    pub fn reserve_snapshot(&mut self, page: u32, n_tokens: usize) -> Result<Option<u32>> {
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
        if let Some(slot) = prefix.prepare_snapshot(page)? {
            return Ok(Some(slot as u32));
        }
        let mut slot = self.alloc(snapshot, 1)?;
        while slot.is_none() && self.reclaim_snapshot()? {
            slot = self.alloc(snapshot, 1)?;
        }
        let Some(slot) = slot.map(|s| s[0]) else {
            return Ok(None);
        };
        self.prefix.as_mut().unwrap().set_snapshot(page, Some(slot))?;
        Ok(Some(slot as u32))
    }

    pub fn publish_snapshot(&mut self, page: u32, slot: u32) -> Result<()> {
        if let Some(prefix) = self.prefix.as_mut() {
            prefix.publish(page as usize, slot as usize)?;
        }
        Ok(())
    }
}

impl KvCache {
    /// Check page and state-block ownership against the requests that hold
    /// them: `tables` are the page tables of every request that still owns
    /// pages, `states` their working blocks in allocation order. Returns the
    /// first broken invariant.
    pub fn check(&self, tables: &[&[u32]], states: &[&[u32]], mms: &[&[u32]], reserved: &[u32]) -> Result<()> {
        if let Some((group, _)) = self.mm {
            // Media slots are held once each and live. The runner may hold
            // slots of the same group outside the plans (encoder embeddings).
            let live: std::collections::BTreeSet<usize> =
                self.arena.slots(group, "live")?.into_iter().collect();
            let mut held = std::collections::BTreeSet::new();
            for slots in mms {
                for &s in *slots {
                    if !held.insert(s as usize) {
                        bail!("media slot {s} is held twice");
                    }
                    if !live.contains(&(s as usize)) {
                        bail!("media slot {s} is held but free");
                    }
                }
            }
        } else if mms.iter().any(|s| !s.is_empty()) {
            bail!("a request holds media slots without a media group");
        }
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
        let live = self.arena.slots(self.group, "live")?;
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
        let mut owned = std::collections::BTreeSet::from([DUMMY_BLOCK as usize]);
        for blocks in states {
            for &b in *blocks {
                if b == DUMMY_BLOCK || !owned.insert(b as usize) {
                    bail!("state block {b} is held twice");
                }
            }
        }
        let live: std::collections::BTreeSet<usize> =
            self.arena.slots(state.working, "live")?.into_iter().collect();
        if live != owned {
            let leaked: Vec<_> = live.difference(&owned).collect();
            let unowned: Vec<_> = owned.difference(&live).collect();
            bail!("state blocks: leaked {leaked:?}, held but free {unowned:?}");
        }
        Ok(())
    }
}
