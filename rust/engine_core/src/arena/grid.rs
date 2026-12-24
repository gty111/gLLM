//! How the cache arena is divided: the size of a physical page, the pages a
//! slot of each cache spans, and the slots the runner keeps for itself.
//!
//! The runner builds its tensor views on this grid and the core hands out
//! slots of it, so a slot id names the same bytes to both, and on every rank.
use super::{ArenaCore, ArenaError, Result};

/// Page sizes below this would cost too much ownership metadata.
const MIN_PAGE_BYTES: usize = 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Cache {
    name: String,
    /// Physical pages per slot.
    span: usize,
}

/// The first cache is the KV cache. The one after it, when a model has any
/// at construction, holds the working recurrent state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaGrid {
    page_bytes: usize,
    pages: usize,
    caches: Vec<Cache>,
    has_state: bool,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The finest page that divides every entry, within the floor.
fn natural_page(entries: &[(String, usize)], alignment: usize, floor: usize) -> usize {
    entries.iter().fold(0, |g, e| gcd(e.1, g)).next_multiple_of(alignment).max(floor)
}

impl ArenaGrid {
    /// The grid of rank `rank`, given every rank's caches as `(name, entry
    /// bytes)` and the alignment every page must keep.
    ///
    /// Slot ids are chosen once, on the first pipeline stage, and used on
    /// every stage, whose layers and so entry sizes differ. An id names the
    /// same physical pages everywhere only if a cache spans as many pages on
    /// every rank. Each cache takes its largest size relative to the KV cache
    /// over the ranks, so a rank pads those that are relatively smaller on
    /// it; its page is then the smallest that fits its own entries. Ranks
    /// with equal caches share the finest grain and need no such padding.
    pub fn new(ranks: &[Vec<(String, usize)>], rank: usize, alignment: usize) -> Result<Self> {
        Self::with_floor(ranks, rank, alignment, MIN_PAGE_BYTES)
    }

    fn with_floor(
        ranks: &[Vec<(String, usize)>],
        rank: usize,
        alignment: usize,
        floor: usize,
    ) -> Result<Self> {
        let own = ranks.get(rank).ok_or(ArenaError::Index("rank out of range"))?;
        if own.is_empty() || alignment == 0 || ranks.iter().flatten().any(|e| e.1 == 0) {
            return Err(ArenaError::Value("an arena needs caches, entry sizes and an alignment"));
        }
        for (i, (name, _)) in own.iter().enumerate() {
            if own[..i].iter().any(|e| e.0 == *name) {
                return Err(ArenaError::Value("an arena cache is named twice"));
            }
        }
        let same_names = |r: &Vec<(String, usize)>| {
            r.len() == own.len() && r.iter().zip(own).all(|(a, b)| a.0 == b.0)
        };
        if !ranks.iter().all(same_names) {
            return Err(ArenaError::Value("ranks register different caches"));
        }
        let floor = floor.next_multiple_of(alignment);
        let (page_bytes, spans) = if ranks.iter().all(|r| r == own) {
            let page = natural_page(own, alignment, floor);
            (page, own.iter().map(|e| e.1.div_ceil(page)).collect::<Vec<_>>())
        } else {
            // The finest grain any rank would use on its own for KV.
            let kv = ranks
                .iter()
                .map(|r| r[0].1.div_ceil(natural_page(r, alignment, floor)))
                .max()
                .unwrap();
            let spans: Vec<usize> = (0..own.len())
                .map(|c| {
                    let span = |r: &Vec<(String, usize)>| {
                        (kv as u128 * r[c].1 as u128).div_ceil(r[0].1 as u128) as usize
                    };
                    ranks.iter().map(span).max().unwrap()
                })
                .collect();
            let page = own.iter().zip(&spans).map(|(e, s)| e.1.div_ceil(*s)).max().unwrap();
            (page.next_multiple_of(alignment).max(floor), spans)
        };
        let caches = own
            .iter()
            .zip(spans)
            .map(|((name, _), span)| Cache { name: name.clone(), span })
            .collect::<Vec<_>>();
        Ok(Self { page_bytes, pages: 0, has_state: caches.len() > 1, caches })
    }

    /// Add a cache whose entries are no part of the choice of page size.
    pub fn add(&mut self, name: &str, entry_bytes: usize) -> Result<()> {
        if self.contains(name) {
            return Err(ArenaError::Value("an arena cache is named twice"));
        }
        if entry_bytes == 0 {
            return Err(ArenaError::Value("a cache entry must hold bytes"));
        }
        self.caches.push(Cache { name: name.into(), span: entry_bytes.div_ceil(self.page_bytes) });
        Ok(())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.caches.iter().any(|c| c.name == name)
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// Physical pages backed by memory.
    pub fn pages(&self) -> usize {
        self.pages
    }

    pub fn set_pages(&mut self, pages: usize) {
        self.pages = pages;
    }

    /// Physical pages a slot of the cache spans.
    pub fn span(&self, name: &str) -> Result<usize> {
        let cache = self.caches.iter().find(|c| c.name == name);
        cache.map(|c| c.span).ok_or(ArenaError::Index("unknown arena cache"))
    }

    pub fn slot_bytes(&self, name: &str) -> Result<usize> {
        Ok(self.span(name)? * self.page_bytes)
    }

    /// Slots of the cache that fit the arena when it holds nothing else.
    pub fn slots(&self, name: &str) -> Result<usize> {
        Ok(self.pages / self.span(name)?)
    }

    fn kv_span(&self) -> usize {
        self.caches[0].span
    }

    fn state_span(&self) -> Option<usize> {
        self.has_state.then(|| self.caches[1].span)
    }

    /// The KV page backing rows no request owns (warmup, graph capture,
    /// padding): the first one clear of state block 0, their state.
    pub fn dummy_page(&self) -> usize {
        self.state_span().map_or(0, |span| span.div_ceil(self.kv_span()))
    }

    /// KV slots worth of memory that hold `kv_pages`, state block 0 and one
    /// request's `state_blocks`.
    pub fn warmup_slots(&self, kv_pages: usize, state_blocks: usize) -> usize {
        // Slot alignment can leave a partial KV slot between the caches.
        kv_pages
            + self.state_span().map_or(0, |span| {
                1 + ((1 + state_blocks) * span).div_ceil(self.kv_span())
            })
    }

    /// KV pages left for a request that runs alone with `state_blocks`
    /// working states; `None` when the states do not fit.
    pub fn request_kv_pages(&self, state_blocks: usize) -> Result<Option<usize>> {
        let mut arena = ArenaCore::new(self.pages)?;
        let kv = arena.register(self.kv_span(), false)?;
        let state = self.state_span().map(|span| arena.register(span, true)).transpose()?;
        let mut fits = true;
        if let Some(state) = state {
            fits &= arena.allocate(state, 1, Some(0))?.is_some();
        }
        fits &= arena.allocate(kv, 1, Some(self.dummy_page()))?.is_some();
        if let Some(state) = state {
            fits &= arena.allocate(state, state_blocks, None)?.is_some();
        }
        Ok(if fits { Some(arena.counts(kv)?.0) } else { None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caches(entries: &[(&str, usize)]) -> Vec<(String, usize)> {
        entries.iter().map(|&(n, b)| (n.into(), b)).collect()
    }

    fn grid(entries: &[(&str, usize)], pages: usize) -> ArenaGrid {
        let mut g = ArenaGrid::new(&[caches(entries)], 0, 16).unwrap();
        g.set_pages(pages);
        g
    }

    #[test]
    fn the_page_is_the_common_divisor_above_the_floor() {
        assert_eq!(grid(&[("kv", 1 << 20)], 0).page_bytes(), 1 << 20);
        let g = grid(&[("a", 3072), ("b", 4608)], 12);
        assert_eq!((g.page_bytes(), g.span("a"), g.span("b")), (1536, Ok(2), Ok(3)));
        assert_eq!((g.slots("a"), g.slots("b"), g.slot_bytes("b")), (Ok(6), Ok(4), Ok(4608)));
        for (a, b) in [(1536, 2560), (16, 48)] {
            let g = grid(&[("a", a), ("b", b)], 12);
            assert_eq!(g.page_bytes(), 1024);
            assert_eq!(g.span("a"), Ok(a.div_ceil(1024)));
            assert_eq!(g.span("b"), Ok(b.div_ceil(1024)));
        }
        let odd = ArenaGrid::with_floor(&[caches(&[("kv", 32)])], 0, 16, 1025).unwrap();
        assert_eq!(odd.page_bytes(), 1040);
    }

    #[test]
    fn bad_grids_are_refused() {
        assert!(ArenaGrid::new(&[vec![]], 0, 16).is_err());
        assert!(ArenaGrid::new(&[caches(&[("kv", 0)])], 0, 16).is_err());
        assert!(ArenaGrid::new(&[caches(&[("kv", 16)])], 0, 0).is_err());
        assert!(ArenaGrid::new(&[caches(&[("kv", 16)])], 1, 16).is_err());
        assert!(ArenaGrid::new(&[caches(&[("kv", 16), ("kv", 16)])], 0, 16).is_err());
        let ranks = [caches(&[("kv", 1024)]), caches(&[("kv", 1024), ("state", 4096)])];
        assert_eq!(
            ArenaGrid::new(&ranks, 0, 16),
            Err(ArenaError::Value("ranks register different caches"))
        );
    }

    #[test]
    fn a_later_cache_fits_the_grid_it_finds() {
        let mut g = grid(&[("kv", 4096)], 12);
        g.add("media", 5000).unwrap();
        assert_eq!((g.page_bytes(), g.span("media"), g.slots("media")), (4096, Ok(2), Ok(6)));
        assert!(g.add("media", 16).is_err());
        assert!(g.span("other").is_err());
        // It is not the recurrent state: nothing is set aside for it.
        assert_eq!(g.dummy_page(), 0);
        assert_eq!(g.request_kv_pages(0), Ok(Some(11)));
    }

    #[test]
    fn pipeline_stages_share_one_slot_grid() {
        // Per-layer sizes of a small hybrid model; stages own different layers.
        let stage = |kv: usize, state: usize| {
            caches(&[("kv", kv * 32768), ("state", state * 1056768), ("snap", state * 1056768)])
        };
        for stages in [vec![(3, 9), (4, 8)], vec![(1, 11), (5, 7), (6, 6)]] {
            let ranks: Vec<_> = stages.iter().map(|&(k, s)| stage(k, s)).collect();
            let grids: Vec<_> =
                (0..ranks.len()).map(|r| ArenaGrid::new(&ranks, r, 16).unwrap()).collect();
            for (g, own) in grids.iter().zip(&ranks) {
                assert_eq!(g.caches, grids[0].caches);
                assert!(g.page_bytes().is_multiple_of(16) && g.page_bytes() >= 1024);
                for (name, size) in own {
                    // Every entry fits, with no more padding than the largest
                    // relative size needs, plus rounding.
                    let slot = g.slot_bytes(name).unwrap();
                    assert!(slot >= *size);
                    let ratio = ranks
                        .iter()
                        .map(|r| {
                            r.iter().find(|e| e.0 == *name).unwrap().1 as f64 / r[0].1 as f64
                        })
                        .fold(0.0, f64::max);
                    let bound = ratio * own[0].1 as f64 * (1.0 + 1e-9)
                        + (g.page_bytes() + 16 * g.span(name).unwrap()) as f64;
                    assert!(slot as f64 <= bound, "{name}: {slot} > {bound}");
                }
            }
        }
    }

    #[test]
    fn a_request_shares_the_arena_with_its_states_and_the_padding_slots() {
        assert_eq!(grid(&[("kv", 1024)], 40).request_kv_pages(0), Ok(Some(39)));
        // A state block spans three pages.
        let hybrid = |pages| grid(&[("kv", 1024), ("state", 3000)], pages);
        assert_eq!(hybrid(40).dummy_page(), 3);
        assert_eq!(hybrid(40).request_kv_pages(4), Ok(Some(40 - 3 - 12 - 1)));
        assert_eq!(hybrid(40).request_kv_pages(1), Ok(Some(40 - 3 - 3 - 1)));
        assert_eq!(hybrid(18).request_kv_pages(4), Ok(Some(2)));
        assert_eq!(hybrid(9).request_kv_pages(4), Ok(None));
        assert_eq!(hybrid(2).request_kv_pages(1), Err(ArenaError::Index("arena slot out of range")));
        // KV pages wider than a state block: the padding ones do not overlap.
        assert_eq!(grid(&[("kv", 4096), ("state", 1024)], 40).dummy_page(), 1);
    }

    #[test]
    fn warmup_memory_holds_what_warmup_uses() {
        assert_eq!(grid(&[("kv", 1024)], 0).warmup_slots(5, 0), 5);
        for (kv, state) in [(1024, 3072), (4096, 1024), (3072, 5120), (2048, 7168)] {
            for blocks in 1..5 {
                let mut g = grid(&[("kv", kv), ("state", state)], 0);
                g.set_pages(g.warmup_slots(4, blocks) * g.span("kv").unwrap());
                let left = g.request_kv_pages(blocks).unwrap().unwrap();
                assert!(left + 1 >= 4, "kv {kv} state {state} blocks {blocks}: {left}");
            }
        }
    }
}
