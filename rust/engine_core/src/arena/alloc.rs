//! CPU-only aligned cache ownership. No tensor/device operations or unsafe code.
use super::{ArenaError, Result};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

type Extent = (usize, usize);
pub(crate) struct Group {
    span: usize,
    high: bool,
    occupied: Vec<usize>,
    pub(crate) live: Vec<bool>,
    free: Vec<bool>,
    retained: Vec<bool>,
    priority: Vec<u64>,
    cold_bits: Vec<u64>,
    next_word: usize,
    heap: BinaryHeap<Reverse<(u64, i64)>>,
    free_count: usize,
    live_count: usize,
}
impl Group {
    fn key(&self, slot: usize) -> i64 {
        if self.high {
            -(slot as i64)
        } else {
            slot as i64
        }
    }
    pub(crate) fn extent(&self, slot: usize) -> Result<Extent> {
        if slot >= self.live.len() {
            return Err(ArenaError::Index("arena slot out of range"));
        }
        Ok((slot * self.span, (slot + 1) * self.span))
    }
    fn overlapping(&self, start: usize, end: usize) -> std::ops::Range<usize> {
        start / self.span..((end - 1) / self.span + 1).min(self.live.len())
    }
    fn cold_free(&mut self, slot: usize) {
        let word = slot / 64;
        self.cold_bits[word] |= 1u64 << (slot % 64);
        self.next_word = if self.high {
            self.next_word.max(word)
        } else {
            self.next_word.min(word)
        };
    }
    fn build_heap(&mut self) {
        self.heap = BinaryHeap::from(
            (0..self.live.len())
                .filter(|&s| self.free[s])
                .map(|s| Reverse((self.priority[s], self.key(s))))
                .collect::<Vec<_>>(),
        );
    }
    fn queue(&mut self, slot: usize, cold: bool) {
        if cold {
            self.cold_free(slot);
            return;
        }
        self.heap
            .push(Reverse((self.priority[slot], self.key(slot))));
        if self.heap.len() > 4 * self.live.len() + 64 {
            self.build_heap();
        }
    }
    fn queue_batch(&mut self, slots: Vec<usize>, cold: bool) {
        if cold {
            for slot in slots {
                self.cold_free(slot);
            }
            return;
        }
        let entries: Vec<_> = slots
            .into_iter()
            .map(|s| Reverse((self.priority[s], self.key(s))))
            .collect();
        self.heap.extend(entries);
        if self.heap.len() > 4 * self.live.len() + 64 {
            self.build_heap();
        }
    }
    fn take(&mut self, cold: bool) -> Result<usize> {
        if cold {
            while self.next_word < self.cold_bits.len() {
                let bits = self.cold_bits[self.next_word];
                if bits != 0 {
                    let bit = if self.high {
                        63 - bits.leading_zeros()
                    } else {
                        bits.trailing_zeros()
                    };
                    let slot = self.next_word * 64 + bit as usize;
                    self.cold_bits[self.next_word] &= !(1u64 << bit);
                    self.free[slot] = false;
                    return Ok(slot);
                }
                if self.high {
                    if self.next_word == 0 {
                        break;
                    }
                    self.next_word -= 1;
                } else {
                    self.next_word += 1;
                }
            }
        } else {
            while let Some(Reverse((priority, key))) = self.heap.pop() {
                let slot = if self.high { -key } else { key } as usize;
                if self.free[slot] && priority == self.priority[slot] {
                    self.free[slot] = false;
                    return Ok(slot);
                }
            }
        }
        Err(ArenaError::Runtime("arena free-slot index is inconsistent"))
    }
}
fn set_bits(flags: &[bool]) -> Vec<usize> {
    (0..flags.len()).filter(|&s| flags[s]).collect()
}
fn merge(mut ranges: Vec<Extent>) -> Vec<Extent> {
    ranges.sort_unstable();
    let mut result: Vec<Extent> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = result.last_mut()
            && start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        result.push((start, end));
    }
    result
}
pub struct ArenaCore {
    pages: usize,
    // One byte per physical page.
    owned: Vec<u8>,
    // Materialize ages only when a prefix is actually retained.
    ages: Vec<u64>,
    clock: u64,
    used: usize,
    pub(crate) groups: Vec<Group>,
    claimed: Vec<usize>,
}
impl ArenaCore {
    pub(crate) fn check_group(&self, id: usize) -> Result<()> {
        if id >= self.groups.len() {
            Err(ArenaError::Index("unknown cache type"))
        } else {
            Ok(())
        }
    }
    fn update(&mut self, start: usize, end: usize, claim: bool) {
        let cold = self.clock == 0;
        for g in &mut self.groups {
            let overlapping = g.overlapping(start, end);
            let bulk = overlapping.len() > 32;
            let mut newly_free = Vec::new();
            for s in overlapping {
                let a = s * g.span;
                let b = a + g.span;
                let overlap = end.min(b) - start.max(a);
                let old = g.occupied[s];
                let new = if claim { old + overlap } else { old - overlap };
                debug_assert!(new <= g.span);
                g.occupied[s] = new;
                g.free[s] = new == 0;
                if cold && new != 0 {
                    g.cold_bits[s / 64] &= !(1u64 << (s % 64));
                }
                if old == 0 && new != 0 {
                    g.free_count -= 1;
                }
                if new == 0 && old != 0 {
                    g.free_count += 1;
                    g.priority[s] = if cold {
                        0
                    } else {
                        *self.ages[a..b].iter().max().unwrap()
                    };
                    if bulk {
                        newly_free.push(s);
                    } else {
                        g.queue(s, cold);
                    }
                }
            }
            if !newly_free.is_empty() {
                g.queue_batch(newly_free, cold);
            }
        }
    }
    fn refresh_ages(&mut self, ranges: Vec<Extent>) {
        for (start, end) in merge(ranges) {
            for g in &mut self.groups {
                for s in g.overlapping(start, end) {
                    if g.occupied[s] != 0 {
                        continue;
                    }
                    let a = s * g.span;
                    let priority = *self.ages[a..a + g.span].iter().max().unwrap();
                    if priority != g.priority[s] {
                        g.priority[s] = priority;
                        g.queue(s, false);
                    }
                }
            }
        }
    }
    fn claim_slots(&mut self, id: usize, slots: &[usize]) {
        self.claimed = slots.to_vec();
        let g = &mut self.groups[id];
        let mut ranges = Vec::with_capacity(slots.len());
        for &s in slots {
            let a = s * g.span;
            let b = a + g.span;
            g.live[s] = true;
            g.live_count += 1;
            self.owned[a..b].fill(1);
            self.used += g.span;
            ranges.push((a, b));
        }
        for (a, b) in merge(ranges) {
            self.update(a, b, true);
        }
    }

    pub fn new(pages: usize) -> Result<Self> {
        if pages == 0 {
            return Err(ArenaError::Value("arena must have physical pages"));
        }
        Ok(Self {
            pages,
            owned: vec![0; pages],
            ages: Vec::new(),
            clock: 0,
            used: 0,
            groups: Vec::new(),
            claimed: Vec::new(),
        })
    }
    pub fn register(&mut self, span: usize, high: bool) -> Result<usize> {
        if span == 0 {
            return Err(ArenaError::Value("slot span must be positive"));
        }
        let n = self.pages / span;
        let mut g = Group {
            span,
            high,
            occupied: vec![0; n],
            live: vec![false; n],
            free: vec![false; n],
            retained: vec![false; n],
            priority: vec![0; n],
            cold_bits: vec![0; n.div_ceil(64)],
            next_word: if high {
                n.div_ceil(64).saturating_sub(1)
            } else {
                0
            },
            heap: BinaryHeap::new(),
            free_count: 0,
            live_count: 0,
        };
        let mut entries = Vec::with_capacity(n);
        for s in 0..n {
            let a = s * span;
            g.occupied[s] = if self.used == 0 {
                0
            } else {
                self.owned[a..a + span].iter().map(|&x| x as usize).sum()
            };
            g.priority[s] = if self.clock == 0 {
                0
            } else {
                *self.ages[a..a + span].iter().max().unwrap()
            };
            if g.occupied[s] == 0 {
                g.free_count += 1;
                g.free[s] = true;
                if self.clock == 0 {
                    g.cold_free(s);
                } else {
                    entries.push(Reverse((g.priority[s], g.key(s))));
                }
            }
        }
        g.heap = BinaryHeap::from(entries);
        self.groups.push(g);
        Ok(self.groups.len() - 1)
    }
    pub fn allocate(
        &mut self,
        id: usize,
        count: usize,
        slot: Option<usize>,
    ) -> Result<Option<Vec<usize>>> {
        self.check_group(id)?;
        self.claimed.clear();
        if slot.is_some() && count != 1 {
            return Err(ArenaError::Value("invalid exact-slot allocation"));
        }
        if count == 0 {
            return Ok(Some(Vec::new()));
        }
        let g = &mut self.groups[id];
        let slots = if let Some(s) = slot {
            g.extent(s)?;
            if g.live[s] {
                return Err(ArenaError::Runtime("arena slot is already live"));
            }
            if g.occupied[s] != 0 {
                return Ok(None);
            }
            vec![s]
        } else {
            if g.free_count < count {
                return Ok(None);
            }
            let mut selected = Vec::with_capacity(count);
            for _ in 0..count {
                selected.push(g.take(self.clock == 0)?);
            }
            selected
        };
        self.claim_slots(id, &slots);
        Ok(Some(slots))
    }
    pub fn retain_many(&mut self, id: usize, slots: Vec<usize>) -> Result<Option<Vec<usize>>> {
        self.check_group(id)?;
        let g = &self.groups[id];
        let mut seen = HashSet::with_capacity(slots.len());
        let mut unique = Vec::with_capacity(slots.len());
        let mut fresh = Vec::new();
        for s in slots {
            g.extent(s)?;
            if !seen.insert(s) {
                continue;
            }
            if !g.live[s] && g.occupied[s] != 0 {
                return Ok(None);
            }
            unique.push(s);
            if !g.live[s] {
                fresh.push(s);
            }
        }
        self.claim_slots(id, &fresh);
        Ok(Some(unique))
    }
    pub fn free(&mut self, id: usize, slots: Vec<usize>) -> Result<()> {
        self.check_group(id)?;
        let mut sorted = slots;
        sorted.sort_unstable();
        let g = &self.groups[id];
        for (i, &s) in sorted.iter().enumerate() {
            g.extent(s)?;
            if (i > 0 && sorted[i - 1] == s) || !g.live[s] {
                return Err(ArenaError::Runtime("duplicate or unowned arena slot in free"));
            }
        }
        let g = &mut self.groups[id];
        let mut ranges = Vec::with_capacity(sorted.len());
        for s in sorted {
            let a = s * g.span;
            let b = a + g.span;
            g.live[s] = false;
            g.live_count -= 1;
            self.owned[a..b].fill(0);
            self.used -= g.span;
            ranges.push((a, b));
        }
        for (a, b) in merge(ranges) {
            self.update(a, b, false);
        }
        Ok(())
    }
    pub fn mark_cached(&mut self, id: usize, slots: Vec<usize>) -> Result<()> {
        self.check_group(id)?;
        let g = &self.groups[id];
        for &s in &slots {
            g.extent(s)?;
            if !g.live[s] {
                return Err(ArenaError::Runtime("cannot cache unowned arena slot"));
            }
        }
        if !slots.is_empty() && self.ages.is_empty() {
            self.ages = vec![0; self.pages];
            // Prefix ages switch the same allocator from a cold ordered bitset
            // to age-aware heaps. The bitsets are no longer needed afterwards.
            for group in &mut self.groups {
                group.build_heap();
                group.cold_bits = Vec::new();
            }
        }
        for s in slots {
            let g = &mut self.groups[id];
            self.clock = self
                .clock
                .checked_add(1)
                .ok_or(ArenaError::Runtime("cache age overflow"))?;
            self.ages[s * g.span..(s + 1) * g.span].fill(self.clock);
            g.retained[s] = true;
        }
        Ok(())
    }
    pub fn discard_cached(&mut self, id: usize, slots: Vec<usize>) -> Result<()> {
        self.check_group(id)?;
        for &s in &slots {
            self.groups[id].extent(s)?;
        }
        let g = &mut self.groups[id];
        let mut ranges = Vec::new();
        for s in slots {
            if g.retained[s] {
                g.retained[s] = false;
                let a = s * g.span;
                let b = a + g.span;
                self.ages[a..b].fill(0);
                ranges.push((a, b));
            }
        }
        self.refresh_ages(ranges);
        Ok(())
    }
    pub fn invalidate_claimed(
        &mut self,
        id: usize,
        callbacks: Vec<bool>,
        preserve: bool,
    ) -> Result<Vec<(usize, usize)>> {
        self.invalidate(id, self.claimed.clone(), callbacks, preserve)
    }
    /// Forget the retained contents of every slot that overlaps `slots`, just
    /// claimed; returns those of the groups with a set flag in `callbacks`.
    pub fn invalidate(
        &mut self,
        id: usize,
        slots: Vec<usize>,
        callbacks: Vec<bool>,
        preserve: bool,
    ) -> Result<Vec<(usize, usize)>> {
        self.check_group(id)?;
        let span = self.groups[id].span;
        for &s in &slots {
            self.groups[id].extent(s)?;
        }
        let mut seen = HashSet::new();
        let mut notify = Vec::new();
        let mut invalidated = Vec::new();
        let protected: HashSet<_> = if preserve {
            slots.iter().copied().collect()
        } else {
            HashSet::new()
        };
        for s in slots {
            let a = s * span;
            let b = a + span;
            for (i, g) in self.groups.iter_mut().enumerate() {
                let callback = callbacks.get(i).copied().unwrap_or(false);
                for t in g.overlapping(a, b) {
                    if i == id && protected.contains(&t) {
                        continue;
                    }
                    if !seen.insert((i, t)) {
                        continue;
                    }
                    if g.retained[t] {
                        g.retained[t] = false;
                        let x = t * g.span;
                        let y = x + g.span;
                        self.ages[x..y].fill(0);
                        invalidated.push((x, y));
                    }
                    if callback {
                        notify.push((i, t));
                    }
                }
            }
        }
        self.refresh_ages(invalidated);
        Ok(notify)
    }
    pub fn counts(&self, id: usize) -> Result<(usize, usize)> {
        self.check_group(id)?;
        let g = &self.groups[id];
        Ok((g.free_count, g.live_count))
    }
    /// Whether the next slot of `id` comes from memory with nothing cached.
    pub fn has_empty_slot(&mut self, id: usize) -> Result<bool> {
        self.check_group(id)?;
        let cold = self.clock == 0;
        let g = &mut self.groups[id];
        if cold {
            return Ok(g.free_count > 0);
        }
        while let Some(&Reverse((priority, key))) = g.heap.peek() {
            let slot = if g.high { -key } else { key } as usize;
            if g.free[slot] && priority == g.priority[slot] {
                return Ok(priority == 0);
            }
            g.heap.pop();
        }
        Ok(false)
    }
    /// Slots owned by a holder, ascending.
    pub fn live_slots(&self, id: usize) -> Result<Vec<usize>> {
        self.check_group(id)?;
        Ok(set_bits(&self.groups[id].live))
    }
    /// Slots whose contents a prefix may still reuse, ascending.
    pub fn retained_slots(&self, id: usize) -> Result<Vec<usize>> {
        self.check_group(id)?;
        Ok(set_bits(&self.groups[id].retained))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KV: usize = 0;
    const STATE: usize = 1;

    /// One-page KV slots and three-page state slots, taken from the top.
    fn arena(pages: usize) -> ArenaCore {
        let mut a = ArenaCore::new(pages).unwrap();
        a.register(1, false).unwrap();
        a.register(3, true).unwrap();
        a
    }

    impl ArenaCore {
        /// A claim as the core makes it: the stale views it overwrites go.
        fn take(&mut self, id: usize, count: usize) -> Option<Vec<usize>> {
            let slots = self.allocate(id, count, None).unwrap()?;
            self.invalidate(id, slots.clone(), vec![], false).unwrap();
            Some(slots)
        }
        fn take_slot(&mut self, id: usize, slot: usize) {
            assert_eq!(self.allocate(id, 1, Some(slot)), Ok(Some(vec![slot])));
            self.invalidate(id, vec![slot], vec![], false).unwrap();
        }
        fn hit(&mut self, id: usize, slots: &[usize]) -> Option<Vec<usize>> {
            let slots = self.retain_many(id, slots.to_vec()).unwrap()?;
            assert!(self.invalidate_claimed(id, vec![], true).unwrap().is_empty());
            Some(slots)
        }
        /// Release a finished prefix, tail first.
        fn cache_and_free(&mut self, slots: &[usize]) {
            self.mark_cached(KV, slots.iter().rev().copied().collect()).unwrap();
            self.free(KV, slots.to_vec()).unwrap();
        }
        fn free_slots(&self, id: usize) -> Vec<usize> {
            let g = &self.groups[id];
            (0..g.live.len()).filter(|&s| g.occupied[s] == 0).collect()
        }
    }

    #[test]
    fn unused_pages_go_first_then_the_oldest_prefix_from_its_tail() {
        let mut a = arena(12);
        let pages = a.take(KV, 4).unwrap();
        a.cache_and_free(&pages);
        assert_eq!(a.take(KV, 8), Some((4..12).collect()));
        assert_eq!(a.take(KV, 4), Some(vec![3, 2, 1, 0]));

        let mut a = arena(6);
        let (older, newer) = (a.take(KV, 3).unwrap(), a.take(KV, 3).unwrap());
        a.cache_and_free(&older);
        a.cache_and_free(&newer);
        assert_eq!(a.take(KV, 6), Some(vec![2, 1, 0, 5, 4, 3]));
    }

    #[test]
    fn a_hit_makes_a_prefix_the_newest_and_keeps_its_contents() {
        let mut a = arena(6);
        let (older, newer) = (a.take(KV, 3).unwrap(), a.take(KV, 3).unwrap());
        a.cache_and_free(&older);
        a.cache_and_free(&newer);
        assert_eq!(a.hit(KV, &older), Some(older.clone()));
        assert_eq!(a.retained_slots(KV), Ok((0..6).collect()));
        a.cache_and_free(&older);
        assert_eq!(a.take(KV, 6), Some(vec![5, 4, 3, 2, 1, 0]));
    }

    #[test]
    fn wide_slots_prefer_clean_extents_then_the_oldest() {
        let mut a = arena(12);
        for page in 9..12 {
            a.take_slot(KV, page);
        }
        a.cache_and_free(&[9, 10, 11]);
        let taken: Vec<_> = (0..4).map(|_| a.take(STATE, 1).unwrap()[0]).collect();
        assert_eq!(taken, [2, 1, 0, 3]);

        let mut a = arena(12);
        let pages = a.take(KV, 12).unwrap();
        for prefix in pages.chunks(3) {
            a.cache_and_free(prefix);
        }
        // Age comes before the preference for high slots.
        assert_eq!(a.take(STATE, 1), Some(vec![0]));
        a.free(STATE, vec![0]).unwrap();
        assert_eq!(a.take(KV, 3), Some(vec![0, 1, 2]));
    }

    #[test]
    fn held_pages_stay_and_a_batch_that_does_not_fit_takes_nothing() {
        let mut a = arena(6);
        let pages = a.take(KV, 6).unwrap();
        a.cache_and_free(&pages[1..]);
        assert_eq!(a.take(STATE, 2), None);
        assert_eq!(a.take(STATE, 1), Some(vec![1]));
        assert_eq!(a.take(KV, 2), Some(vec![2, 1]));
        assert_eq!(a.take(KV, 1), None);
        assert_eq!(a.hit(KV, &[0]), Some(vec![0]));
    }

    #[test]
    fn a_refused_call_changes_nothing() {
        let mut a = arena(12);
        a.take_slot(STATE, 2);
        let before = (a.owned.clone(), a.used);
        assert_eq!(a.retain_many(KV, vec![0, 1, 6]), Ok(None));
        assert!(matches!(a.retain_many(KV, vec![0, 1, 12]), Err(ArenaError::Index(_))));
        assert_eq!(a.allocate(KV, 1, Some(6)), Ok(None));
        assert!(a.allocate(STATE, 1, Some(2)).is_err());
        assert!(a.allocate(KV, 2, Some(0)).is_err());
        assert!(matches!(a.mark_cached(KV, vec![0]), Err(ArenaError::Runtime(_))));
        assert_eq!((a.owned.clone(), a.used), before);
        assert_eq!(a.hit(KV, &[0, 1, 0]), Some(vec![0, 1]));
        assert_eq!(a.used, before.1 + 2);
        for bad in [vec![0, 0], vec![0, 2]] {
            assert!(matches!(a.free(KV, bad), Err(ArenaError::Runtime(_))));
        }
        assert!(matches!(a.mark_cached(KV, vec![0, 12]), Err(ArenaError::Index(_))));
        assert_eq!((a.used, a.clock), (before.1 + 2, 0));
    }

    #[test]
    fn overwriting_one_page_forgets_the_whole_wide_slot() {
        for hit in [false, true] {
            let mut a = arena(6);
            a.take_slot(STATE, 0);
            a.mark_cached(STATE, vec![0]).unwrap();
            a.free(STATE, vec![0]).unwrap();
            if hit {
                a.hit(KV, &[0]);
            } else {
                a.take_slot(KV, 0);
            }
            assert_eq!(a.retained_slots(STATE), Ok(vec![]));
            assert_eq!(a.ages[..3], [0, 0, 0]);
            // No page of it keeps a phantom age.
            assert_eq!(a.take(KV, 2), Some(vec![1, 2]));
        }
    }

    #[test]
    fn slots_past_a_bitset_word_are_found_in_order() {
        for high in [false, true] {
            let ordered = |mut v: Vec<usize>| {
                v.sort_unstable();
                if high {
                    v.reverse();
                }
                v
            };
            let mut a = ArenaCore::new(131).unwrap();
            a.register(1, high).unwrap();
            assert_eq!(a.take(KV, 131), Some(ordered((0..131).collect())));
            assert_eq!(a.take(KV, 1), None);
            let released = vec![0, 1, 63, 64, 65, 127, 128, 130];
            a.free(KV, released.clone()).unwrap();
            assert_eq!(a.take(KV, 8), Some(ordered(released.clone())));
            a.mark_cached(KV, vec![64, 130]).unwrap();
            a.free(KV, released).unwrap();
            let mut expected = ordered(vec![0, 1, 63, 65, 127, 128]);
            expected.extend([64, 130]);
            assert_eq!(a.take(KV, 8), Some(expected));
            assert_eq!(a.used, 131);
        }
    }

    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
        fn sample(&mut self, from: &[usize], n: usize) -> Vec<usize> {
            let mut from = from.to_vec();
            (0..n.min(from.len())).map(|_| from.swap_remove(self.below(from.len()))).collect()
        }
    }

    const PAGES: usize = 257;

    /// The same rules, page by page and without any index.
    struct Oracle {
        owners: Vec<Option<(usize, usize)>>,
        ages: Vec<u64>,
        clock: u64,
        groups: Vec<(usize, bool, HashSet<usize>)>,
    }
    impl Oracle {
        fn extent(&self, id: usize, slot: usize) -> std::ops::Range<usize> {
            slot * self.groups[id].0..(slot + 1) * self.groups[id].0
        }
        fn slots(&self, id: usize) -> usize {
            PAGES / self.groups[id].0
        }
        fn is_free(&self, id: usize, slot: usize) -> bool {
            self.owners[self.extent(id, slot)].iter().all(|o| o.is_none())
        }
        fn age(&self, id: usize, slot: usize) -> u64 {
            *self.ages[self.extent(id, slot)].iter().max().unwrap()
        }
        fn live(&self, id: usize) -> Vec<usize> {
            let first = |s: &usize| self.owners[s * self.groups[id].0] == Some((id, *s));
            (0..self.slots(id)).filter(first).collect()
        }
        /// Claims `slots` and returns the views that go stale, in order.
        fn claim(&mut self, id: usize, slots: &[usize], keep: bool) -> Vec<(usize, usize)> {
            for &s in slots {
                let extent = self.extent(id, s);
                self.owners[extent].fill(Some((id, s)));
            }
            let mut stale = Vec::new();
            for &s in slots {
                let pages = self.extent(id, s);
                for other in 0..self.groups.len() {
                    for t in 0..self.slots(other) {
                        let e = self.extent(other, t);
                        if e.end <= pages.start || pages.end <= e.start {
                            continue;
                        }
                        if (keep && other == id && slots.contains(&t)) || stale.contains(&(other, t)) {
                            continue;
                        }
                        stale.push((other, t));
                        if self.groups[other].2.remove(&t) {
                            self.ages[e].fill(0);
                        }
                    }
                }
            }
            stale
        }
    }

    #[test]
    fn random_use_matches_a_page_by_page_account() {
        for seed in 1..=3 {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed);
            let mut a = ArenaCore::new(PAGES).unwrap();
            let mut o = Oracle {
                owners: vec![None; PAGES],
                ages: vec![0; PAGES],
                clock: 0,
                groups: Vec::new(),
            };
            let register = |a: &mut ArenaCore, o: &mut Oracle, span, high| {
                a.register(span, high).unwrap();
                o.groups.push((span, high, HashSet::new()));
            };
            for (span, high) in [(16, false), (5, false), (37, true), (1, false)] {
                register(&mut a, &mut o, span, high);
            }
            for step in 0..1000 {
                if step == 80 || step == 280 {
                    register(&mut a, &mut o, 7, false);
                }
                let id = rng.below(o.groups.len());
                let callbacks = vec![true; o.groups.len()];
                let live = o.live(id);
                if !live.is_empty() && rng.below(2) == 0 {
                    let count = 1 + rng.below(8);
                    let slots = rng.sample(&live, count);
                    if step > 150 && rng.below(10) < 3 {
                        a.mark_cached(id, slots.clone()).unwrap();
                        for &s in &slots {
                            o.clock += 1;
                            let extent = o.extent(id, s);
                            o.ages[extent].fill(o.clock);
                            o.groups[id].2.insert(s);
                        }
                    }
                    a.free(id, slots.clone()).unwrap();
                    for s in slots {
                        let extent = o.extent(id, s);
                        o.owners[extent].fill(None);
                    }
                } else if rng.below(2) == 0 {
                    let count = 1 + rng.below(8);
                    let mut free: Vec<_> = (0..o.slots(id)).filter(|&s| o.is_free(id, s)).collect();
                    let high = o.groups[id].1;
                    free.sort_by_key(|&s| (o.age(id, s), if high { -(s as i64) } else { s as i64 }));
                    let expected = (free.len() >= count).then(|| free[..count].to_vec());
                    assert_eq!(a.allocate(id, count, None).unwrap(), expected);
                    if let Some(slots) = expected {
                        let stale = o.claim(id, &slots, false);
                        assert_eq!(a.invalidate(id, slots, callbacks, false).unwrap(), stale);
                    }
                } else {
                    let count = if rng.below(2) == 0 { 3 } else { 1 };
                    let slots: Vec<_> = (0..count).map(|_| rng.below(o.slots(id))).collect();
                    let mut unique = Vec::new();
                    for &s in &slots {
                        if !unique.contains(&s) {
                            unique.push(s);
                        }
                    }
                    let fresh: Vec<_> =
                        unique.iter().copied().filter(|s| !live.contains(s)).collect();
                    let fits = fresh.iter().all(|&s| o.is_free(id, s));
                    assert_eq!(a.retain_many(id, slots).unwrap(), fits.then_some(unique));
                    if fits {
                        let stale = o.claim(id, &fresh, true);
                        assert_eq!(a.invalidate_claimed(id, callbacks, true).unwrap(), stale);
                    }
                }
                let owned: Vec<bool> = o.owners.iter().map(|x| x.is_some()).collect();
                assert_eq!(a.owned.iter().map(|&x| x != 0).collect::<Vec<_>>(), owned);
                assert_eq!(a.used, owned.iter().filter(|&&x| x).count());
                assert_eq!(a.clock, o.clock);
                assert!(a.ages == o.ages || (a.ages.is_empty() && o.clock == 0));
                for id in 0..o.groups.len() {
                    let free: Vec<_> = (0..o.slots(id)).filter(|&s| o.is_free(id, s)).collect();
                    let live = o.live(id);
                    assert_eq!(a.counts(id), Ok((free.len(), live.len())));
                    assert_eq!(a.live_slots(id), Ok(live));
                    let mut retained: Vec<_> = o.groups[id].2.iter().copied().collect();
                    retained.sort_unstable();
                    assert_eq!(a.retained_slots(id), Ok(retained));
                    for &s in &free {
                        assert_eq!(a.groups[id].priority[s], o.age(id, s));
                    }
                    assert_eq!(a.free_slots(id), free);
                }
            }
        }
    }
}
