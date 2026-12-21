//! Encoded media items cached by content in arena slots: found by key,
//! held while in use, and kept once unheld until their slots are wanted
//! (least recently released first). The engine core's media slots
//! ([`crate::kv`]) and the encoder's staging pages
//! ([`MediaStaging`]) share it.

use std::collections::{HashMap, VecDeque};

use crate::arena::ArenaCore;
use crate::{Result, bail};

/// An encoded media item: its rows fill `slots`.
pub(crate) struct MediaItem {
    pub key: u64,
    pub slots: Vec<u32>,
    /// Holders: requests and claims in the core, segments being sent in
    /// the encoder.
    pub refs: u32,
    /// An encoder outside the plans may still be writing it.
    pub pinned: bool,
    /// Claimed for local encoding; no plan has named it yet.
    pub fresh: bool,
    /// Found by its key. Items an outside encoder fills join the index
    /// once it is done with them.
    pub indexed: bool,
    /// Unheld and evictable; `stamp` tells its entry in the idle queue from
    /// stale ones.
    pub idle: bool,
    pub stamp: u32,
}

impl MediaItem {
    /// A new item held once and found by nothing yet.
    pub fn held(key: u64, slots: Vec<u32>) -> Self {
        MediaItem { key, slots, refs: 1, pinned: false, fresh: false, indexed: false, idle: false, stamp: 0 }
    }
}

/// What became of an item nobody holds any more.
pub(crate) enum Settled {
    Kept,
    /// Removed: its slots go back, `written` ones zeroed first.
    Dropped { slots: Vec<u32>, written: bool },
}

/// The items, their key index and the idle queue.
#[derive(Default)]
pub(crate) struct MediaSlots {
    pub items: Vec<Option<MediaItem>>,
    free_ids: Vec<u32>,
    pub index: HashMap<u64, u32>,
    /// Unheld items, least recently released first.
    idle: VecDeque<(u32, u32)>,
    pub idle_slots: usize,
    pub held: usize,
}

impl MediaSlots {
    pub fn item(&mut self, id: u32) -> &mut MediaItem {
        self.items[id as usize].as_mut().unwrap()
    }

    pub fn insert(&mut self, item: MediaItem) -> u32 {
        self.held += item.slots.len();
        match self.free_ids.pop() {
            Some(id) => {
                self.items[id as usize] = Some(item);
                id
            }
            None => {
                self.items.push(Some(item));
                (self.items.len() - 1) as u32
            }
        }
    }

    /// Make `id` the item found by its key.
    pub fn index(&mut self, id: u32) {
        let item = self.item(id);
        item.indexed = true;
        let key = item.key;
        self.index.insert(key, id);
    }

    /// Forget an item; its slots are the caller's to return.
    pub fn remove(&mut self, id: u32) -> MediaItem {
        let item = self.items[id as usize].take().unwrap();
        self.free_ids.push(id);
        self.held -= item.slots.len();
        if item.idle {
            self.idle_slots -= item.slots.len();
        }
        if item.indexed && self.index.get(&item.key) == Some(&id) {
            self.index.remove(&item.key);
        }
        item
    }

    pub fn hold(&mut self, id: u32) {
        let item = self.item(id);
        item.refs += 1;
        if item.idle {
            item.idle = false;
            let n = item.slots.len();
            self.idle_slots -= n;
        }
    }

    pub fn unhold(&mut self, id: u32) -> Result<Settled> {
        let item = self.item(id);
        if item.refs == 0 {
            bail!("media item {id} released more often than held");
        }
        item.refs -= 1;
        Ok(self.settle(id))
    }

    /// An item nobody holds: unwritten ones go back, cached ones wait in the
    /// idle queue, others (never indexed, or written partly) are dropped.
    pub fn settle(&mut self, id: u32) -> Settled {
        let item = self.item(id);
        if item.refs > 0 || item.pinned {
            return Settled::Kept;
        }
        if item.fresh || !item.indexed {
            let written = !item.fresh;
            let slots = self.remove(id).slots;
            return Settled::Dropped { slots, written };
        }
        item.idle = true;
        item.stamp = item.stamp.wrapping_add(1);
        let (stamp, n) = (item.stamp, item.slots.len());
        self.idle.push_back((id, stamp));
        self.idle_slots += n;
        Settled::Kept
    }

    /// Evict the least recently released unheld item: its slots.
    pub fn evict(&mut self) -> Option<Vec<u32>> {
        while let Some((id, stamp)) = self.idle.pop_front() {
            if self.items[id as usize].as_ref().is_some_and(|it| it.idle && it.stamp == stamp) {
                return Some(self.remove(id).slots);
            }
        }
        None
    }
}

/// Paged staging rows whose finished items stay cached by content: an
/// allocation takes free pages, evicting cached items nobody sends
/// (least recently sent first) when it must.
pub struct MediaStaging {
    arena: ArenaCore,
    group: usize,
    slots: MediaSlots,
}

fn pages(slots: Vec<u32>) -> Vec<usize> {
    slots.into_iter().map(|s| s as usize).collect()
}

impl MediaStaging {
    pub fn new(num_pages: usize) -> Result<Self> {
        let mut arena = ArenaCore::new(num_pages)?;
        let group = arena.register(1, false)?;
        Ok(MediaStaging { arena, group, slots: MediaSlots::default() })
    }

    /// `count` pages, or `None` while too few are free or cached.
    pub fn alloc(&mut self, count: usize) -> Result<Option<Vec<usize>>> {
        while self.arena.counts(self.group)?.0 < count {
            match self.slots.evict() {
                Some(slots) => self.arena.free(self.group, pages(slots))?,
                None => return Ok(None),
            }
        }
        Ok(self.arena.allocate(self.group, count, None, false)?)
    }

    pub fn free(&mut self, pages: Vec<usize>) -> Result<()> {
        Ok(self.arena.free(self.group, pages)?)
    }

    /// The cached item with this key and its pages, held once more.
    pub fn lookup(&mut self, key: u64) -> Option<(u32, Vec<usize>)> {
        let id = *self.slots.index.get(&key)?;
        self.slots.hold(id);
        Some((id, pages(self.slots.item(id).slots.clone())))
    }

    pub fn hold(&mut self, id: u32) -> Result<()> {
        match self.slots.items.get(id as usize) {
            Some(Some(_)) => {
                self.slots.hold(id);
                Ok(())
            }
            _ => bail!("no staged media item {id}"),
        }
    }

    pub fn release(&mut self, id: u32) -> Result<()> {
        if !matches!(self.slots.items.get(id as usize), Some(Some(_))) {
            bail!("no staged media item {id}");
        }
        if let Settled::Dropped { slots, .. } = self.slots.unhold(id)? {
            self.arena.free(self.group, pages(slots))?;
        }
        Ok(())
    }

    /// Keep allocated `pages` holding an item's rows, cached under `key`
    /// and unheld; `None` (pages freed) when the key is cached already.
    pub fn cache(&mut self, key: u64, pages: Vec<usize>) -> Result<Option<u32>> {
        if self.slots.index.contains_key(&key) {
            self.arena.free(self.group, pages)?;
            return Ok(None);
        }
        let id = self.slots.insert(MediaItem::held(key, pages.into_iter().map(|p| p as u32).collect()));
        self.slots.index(id);
        self.release(id)?;
        Ok(Some(id))
    }

    /// `(free, cached and unheld)` pages.
    pub fn counts(&self) -> Result<(usize, usize)> {
        Ok((self.arena.counts(self.group)?.0, self.slots.idle_slots))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_items_go_least_recently_sent_first() {
        let mut st = MediaStaging::new(4).unwrap();
        let a = st.alloc(2).unwrap().unwrap();
        let b = st.alloc(2).unwrap().unwrap();
        assert!(st.alloc(1).unwrap().is_none());
        let ia = st.cache(1, a.clone()).unwrap().unwrap();
        st.cache(2, b.clone()).unwrap().unwrap();
        assert_eq!(st.counts().unwrap(), (0, 4));
        // Sending item 1 again makes item 2 the older one.
        assert_eq!(st.lookup(1), Some((ia, a.clone())));
        st.release(ia).unwrap();
        assert_eq!(st.alloc(2).unwrap().unwrap().len(), 2);
        assert!(st.lookup(2).is_none());
        assert!(st.lookup(1).is_some());
    }

    #[test]
    fn a_held_item_is_never_evicted() {
        let mut st = MediaStaging::new(2).unwrap();
        let a = st.alloc(2).unwrap().unwrap();
        let id = st.cache(7, a).unwrap().unwrap();
        st.lookup(7).unwrap();
        st.hold(id).unwrap();
        assert!(st.alloc(1).unwrap().is_none());
        st.release(id).unwrap();
        assert!(st.alloc(1).unwrap().is_none());
        st.release(id).unwrap();
        assert_eq!(st.alloc(1).unwrap().unwrap().len(), 1);
        assert!(st.release(id).is_err());
    }

    #[test]
    fn a_second_copy_of_a_cached_item_goes_back() {
        let mut st = MediaStaging::new(2).unwrap();
        let a = st.alloc(1).unwrap().unwrap();
        let b = st.alloc(1).unwrap().unwrap();
        st.cache(7, a).unwrap().unwrap();
        assert!(st.cache(7, b).unwrap().is_none());
        assert_eq!(st.counts().unwrap(), (1, 1));
    }
}
