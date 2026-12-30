//! Prefix metadata only. Tensor writes and arena ownership remain with their owners.
use super::alloc::ArenaCore;
use super::{ArenaError, Result};
use std::collections::{HashMap, VecDeque};

/// A recurrent-state snapshot as its chain refers to it: the page holding it,
/// and which of the snapshots that page has held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotRef {
    page: usize,
    id: u64,
}

#[derive(Default)]
struct Page {
    hash: Option<isize>,
    canary: Option<Vec<i64>>,
    refs: usize,
    snapshot: Option<usize>,
    valid: bool,
    pins: usize,
    /// Names the snapshot in a [`SnapshotRef`]; 0 without one.
    snapshot_id: u64,
    /// The snapshot before this one in the same chain.
    previous: Option<SnapshotRef>,
    /// Queued in `PrefixCore::superseded`.
    superseded: bool,
    /// Requests that found the chain up to this page and went their own way.
    branches: u32,
    older: Option<usize>,
    newer: Option<usize>,
    queued: bool,
}
pub struct PrefixCore {
    pages: Vec<Page>,
    index: HashMap<isize, usize>,
    oldest: Option<usize>,
    newest: Option<usize>,
    reclaimable_count: usize,
    next_snapshot_id: u64,
    /// Pages whose snapshot newer ones of its chain made redundant, oldest
    /// first. An entry counts only while its page is still marked.
    superseded: VecDeque<usize>,
}
impl PrefixCore {
    fn page(&self, p: usize) -> Result<&Page> {
        self.pages
            .get(p)
            .ok_or(ArenaError::Index("prefix page out of range"))
    }
    fn untouch(&mut self, p: usize) {
        if !self.pages[p].queued {
            return;
        }
        let (older, newer) = (self.pages[p].older, self.pages[p].newer);
        if let Some(i) = older {
            self.pages[i].newer = newer;
        } else {
            self.oldest = newer;
        }
        if let Some(i) = newer {
            self.pages[i].older = older;
        } else {
            self.newest = older;
        }
        self.pages[p].older = None;
        self.pages[p].newer = None;
        self.pages[p].queued = false;
        self.reclaimable_count -= 1;
    }
    fn touch(&mut self, p: usize) {
        self.untouch(p);
        if self.pages[p].valid && self.pages[p].pins == 0 {
            self.pages[p].older = self.newest;
            if let Some(i) = self.newest {
                self.pages[i].newer = Some(p);
            } else {
                self.oldest = Some(p);
            }
            self.newest = Some(p);
            self.pages[p].queued = true;
            self.reclaimable_count += 1;
        }
    }

    pub fn new(count: usize) -> Self {
        Self {
            pages: (0..count).map(|_| Page::default()).collect(),
            index: HashMap::new(),
            oldest: None,
            newest: None,
            reclaimable_count: 0,
            next_snapshot_id: 1,
            superseded: VecDeque::new(),
        }
    }
    pub fn lookup(&self, hash: isize, canary: &[i64]) -> Option<usize> {
        self.index
            .get(&hash)
            .copied()
            .filter(|&p| self.pages[p].canary.as_deref() == Some(canary))
    }
    /// Longest cached prefix: page `i` matches when `hash_at(i)` is indexed
    /// under the same canary. Hashes are requested lazily, stopping at the
    /// first miss.
    pub fn scan<E>(
        &self,
        count: usize,
        canary: &[i64],
        mut hash_at: impl FnMut(usize) -> std::result::Result<isize, E>,
    ) -> std::result::Result<Vec<usize>, E> {
        let mut result = Vec::new();
        for i in 0..count {
            let hash = hash_at(i)?;
            match self.index.get(&hash).copied() {
                Some(p) if self.pages[p].canary.as_deref() == Some(canary) => result.push(p),
                _ => break,
            }
        }
        Ok(result)
    }
    pub fn register(&mut self, p: usize, hash: isize, canary: Vec<i64>, replace: bool) -> Result<()> {
        self.page(p)?;
        if !replace && self.index.contains_key(&hash) {
            return Ok(());
        }
        if let Some(old) = self.pages[p].hash
            && self.index.get(&old) == Some(&p) {
                self.index.remove(&old);
            }
        self.pages[p].hash = Some(hash);
        self.pages[p].canary = Some(canary);
        self.index.insert(hash, p);
        Ok(())
    }
    pub fn retain(&mut self, pages: Vec<usize>) -> Result<()> {
        for &p in &pages {
            self.page(p)?;
        }
        for p in pages {
            self.pages[p].refs += 1;
        }
        Ok(())
    }
    pub fn release(&mut self, pages: Vec<usize>) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
        // Validate the entire batch before changing any reference counts.
        let mut sorted = pages.clone();
        sorted.sort_unstable();
        let mut i = 0;
        while i < sorted.len() {
            let p = sorted[i];
            let start = i;
            while i < sorted.len() && sorted[i] == p {
                i += 1;
            }
            if self.page(p)?.refs < i - start {
                return Err(ArenaError::Runtime("prefix reference underflow"));
            }
        }
        let mut released = Vec::new();
        for p in pages {
            self.pages[p].refs -= 1;
            if self.pages[p].refs == 0 {
                released.push(p);
            }
        }
        let mut cached = Vec::new();
        let mut discarded = Vec::new();
        for &p in released.iter().rev() {
            if self.pages[p]
                .hash
                .is_some_and(|h| self.index.get(&h) == Some(&p))
            {
                cached.push(p);
            } else {
                discarded.push(p);
            }
        }
        Ok((released, cached, discarded))
    }
    /// Pin `pages` (a `scan` result) in the arena and take a reference on each.
    pub fn retain_pages(
        &mut self,
        arena: &mut ArenaCore,
        group: usize,
        pages: Vec<usize>,
    ) -> Result<Vec<usize>> {
        if arena.retain_many(group, pages.clone())?.is_none() {
            return Err(ArenaError::Runtime(
                "cannot retain occupied prefix arena slots",
            ));
        }
        self.retain(pages.clone())?;
        Ok(pages)
    }
    pub fn release_arena(
        &mut self,
        arena: &mut ArenaCore,
        group: usize,
        pages: Vec<usize>,
    ) -> Result<()> {
        arena.check_group(group)?;
        // Validate arena ownership before dropping any request references.
        for &p in &pages {
            self.page(p)?;
            arena.groups[group].extent(p)?;
            if !arena.groups[group].live[p] {
                return Err(ArenaError::Runtime("prefix page is not owned by arena"));
            }
        }
        let (released, cached, discarded) = self.release(pages)?;
        if released.is_empty() {
            return Ok(());
        }
        arena.discard_cached(group, discarded)?;
        arena.mark_cached(group, cached)?;
        arena.free(group, released)
    }
    pub fn evict(&mut self, p: usize) -> Result<()> {
        let page = self.page(p)?;
        if page.refs != 0 || page.pins != 0 || page.snapshot.is_some() {
            return Err(ArenaError::Runtime("cannot evict referenced page or attached snapshot"));
        }
        if let Some(h) = page.hash
            && self.index.get(&h) == Some(&p) {
                self.index.remove(&h);
            }
        self.untouch(p);
        self.pages[p] = Page::default();
        Ok(())
    }
    pub fn assert_evictable(&self, p: usize) -> Result<()> {
        let page = self.page(p)?;
        if page.refs != 0 || page.pins != 0 {
            return Err(ArenaError::Runtime("cannot evict pinned prefix page"));
        }
        Ok(())
    }
    pub fn len(&self) -> usize {
        self.pages.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }
    pub fn mirror_snapshots(&mut self, pages: Vec<usize>, slots: Vec<isize>) -> Result<()> {
        if pages.len() != slots.len() {
            return Err(ArenaError::Runtime("snapshot assignment length mismatch"));
        }
        for (&p, &slot) in pages.iter().zip(&slots) {
            let page = self.page(p)?;
            let new = if slot < 0 { None } else { Some(slot as usize) };
            if page.pins != 0 && page.snapshot != new {
                return Err(ArenaError::Runtime("cannot replace pinned SSM snapshot"));
            }
        }
        for (p, slot) in pages.into_iter().zip(slots) {
            self.set_snapshot(p, if slot < 0 { None } else { Some(slot as usize) })?;
        }
        Ok(())
    }
    pub fn snapshot(&self, p: usize) -> Result<Option<usize>> {
        Ok(self.page(p)?.snapshot)
    }
    pub fn set_snapshot(&mut self, p: usize, slot: Option<usize>) -> Result<()> {
        let old = self.page(p)?;
        if old.pins != 0 && old.snapshot != slot {
            return Err(ArenaError::Runtime("cannot replace pinned SSM snapshot"));
        }
        self.untouch(p);
        let page = &mut self.pages[p];
        page.snapshot = slot;
        page.valid = false;
        page.snapshot_id = 0;
        page.previous = None;
        page.superseded = false;
        Ok(())
    }
    /// Name the snapshot about to be written to `p`, which follows
    /// `previous` in its chain.
    pub fn chain_snapshot(&mut self, p: usize, previous: Option<SnapshotRef>) -> SnapshotRef {
        let id = self.next_snapshot_id;
        self.next_snapshot_id += 1;
        let page = &mut self.pages[p];
        // Written again, it keeps its place in the chain.
        if previous.is_none_or(|s| s.page != p) {
            page.previous = previous;
        }
        page.snapshot_id = id;
        page.superseded = false;
        SnapshotRef { page: p, id }
    }
    /// The snapshot of `p`, which a request resumes from: it is in use again.
    pub fn resume_snapshot(&mut self, p: usize) -> SnapshotRef {
        let page = &mut self.pages[p];
        page.superseded = false;
        SnapshotRef { page: p, id: page.snapshot_id }
    }
    /// The snapshot before that of `p` in its chain, if it still exists.
    fn previous_snapshot(&self, p: usize) -> Option<usize> {
        self.pages[p].previous.filter(|s| self.pages[s.page].snapshot_id == s.id).map(|s| s.page)
    }
    /// A request found the chain up to page `p` and continues on its own.
    pub fn note_branch(&mut self, p: usize) -> Result<()> {
        self.page(p)?;
        self.pages[p].branches += 1;
        Ok(())
    }
    /// The next turn of a conversation resumes from its newest snapshot, or
    /// from the one before if its prompt ends differently. With a new one at
    /// `p` the third is redundant, unless chains share it: the second request
    /// to branch off at a page shows that more may come.
    pub fn supersede_snapshots(&mut self, p: usize) {
        let Some(third) = self.previous_snapshot(p).and_then(|second| self.previous_snapshot(second)) else {
            return;
        };
        let page = &mut self.pages[third];
        if page.valid && page.branches < 2 && !page.superseded {
            page.superseded = true;
            self.superseded.push_back(third);
        }
    }
    /// A page whose snapshot is redundant, the oldest first.
    pub fn take_superseded(&mut self) -> Option<usize> {
        while let Some(p) = self.superseded.pop_front() {
            let page = &mut self.pages[p];
            if std::mem::take(&mut page.superseded) && page.valid && page.pins == 0 && page.branches < 2 {
                return Some(p);
            }
        }
        None
    }
    pub fn num_superseded(&self) -> usize {
        self.superseded.len()
    }
    pub fn prepare_snapshot(&mut self, p: usize) -> Result<Option<usize>> {
        self.page(p)?;
        self.untouch(p);
        self.pages[p].valid = false;
        Ok(self.pages[p].snapshot)
    }
    pub fn publish(&mut self, p: usize, slot: usize) -> Result<()> {
        if self.page(p)?.snapshot == Some(slot) {
            self.pages[p].valid = true;
            self.touch(p);
        }
        Ok(())
    }
    pub fn has_valid_snapshot(&self, p: usize) -> Result<bool> {
        Ok(self.page(p)?.valid)
    }
    pub fn valid_snapshot(&mut self, p: usize) -> Result<Option<usize>> {
        if !self.page(p)?.valid {
            return Ok(None);
        }
        self.touch(p);
        Ok(self.pages[p].snapshot)
    }
    pub fn pin(&mut self, p: usize) -> Result<()> {
        self.page(p)?;
        self.untouch(p);
        self.pages[p].pins += 1;
        Ok(())
    }
    pub fn unpin(&mut self, p: usize) -> Result<()> {
        if self.page(p)?.pins == 0 {
            return Err(ArenaError::Runtime("SSM snapshot pin underflow"));
        }
        self.pages[p].pins -= 1;
        if self.pages[p].pins == 0 {
            self.touch(p);
        }
        Ok(())
    }
    pub fn oldest_snapshot(&self) -> Option<usize> {
        self.oldest
    }
    pub fn reclaimable(&self) -> usize {
        self.reclaimable_count
    }
    pub fn can_release_snapshot(&self, p: usize) -> Result<()> {
        if self.page(p)?.pins != 0 {
            return Err(ArenaError::Runtime("cannot release pinned SSM snapshot"));
        }
        Ok(())
    }
    pub fn cacheable(&self, p: usize) -> Result<bool> {
        Ok(self.page(p)?.hash.is_some())
    }
    // Diagnostic snapshots are never used in the scheduling hot path.
    pub fn refs(&self) -> Vec<usize> {
        self.pages.iter().map(|p| p.refs).collect()
    }
    pub fn hashes(&self) -> Vec<isize> {
        self.pages.iter().map(|p| p.hash.unwrap_or(0)).collect()
    }
    pub fn canaries(&self) -> Vec<Option<Vec<i64>>> {
        self.pages.iter().map(|p| p.canary.clone()).collect()
    }
    pub fn set_canary(&mut self, p: usize, canary: Vec<i64>) -> Result<()> {
        self.page(p)?;
        self.pages[p].canary = Some(canary);
        Ok(())
    }
    pub fn snapshots(&self) -> Vec<Option<usize>> {
        self.pages.iter().map(|p| p.snapshot).collect()
    }
    pub fn validity(&self) -> Vec<bool> {
        self.pages.iter().map(|p| p.valid).collect()
    }
    pub fn pins(&self) -> HashMap<usize, usize> {
        self.pages
            .iter()
            .enumerate()
            .filter(|(_, p)| p.pins != 0)
            .map(|(i, p)| (i, p.pins))
            .collect()
    }
    pub fn lru(&self) -> Vec<usize> {
        let mut result = Vec::with_capacity(self.reclaimable_count);
        let mut next = self.oldest;
        while let Some(p) = next {
            result.push(p);
            next = self.pages[p].newer;
        }
        result
    }
    pub fn index(&self) -> HashMap<isize, usize> {
        self.index.clone()
    }
}

