//! Paged KV ownership on top of the shared cache arena.

use crate::request::Request;
use crate::{bail, Result};
use cache_arena_core::{ArenaCore, PrefixCore};

pub struct KvCache {
    arena: ArenaCore,
    prefix: Option<PrefixCore>,
    group: usize,
    pub page_size: usize,
    pub num_pages: usize,
    /// Prefix-cache statistics: prompt pages looked up and pages hit.
    pub num_allocated_pages: usize,
    pub num_hit_pages: usize,
}

impl KvCache {
    pub fn new(num_pages: usize, page_size: usize, prefix_cache: bool) -> Result<Self> {
        let mut arena = ArenaCore::new(num_pages)?;
        let group = arena.register(1, false)?;
        Ok(Self {
            arena,
            prefix: prefix_cache.then(|| PrefixCore::new(num_pages)),
            group,
            page_size,
            num_pages,
            num_allocated_pages: 0,
            num_hit_pages: 0,
        })
    }

    pub fn has_prefix(&self) -> bool {
        self.prefix.is_some()
    }

    pub fn num_free(&self) -> usize {
        self.arena.counts(self.group).map(|c| c.0).unwrap_or(0)
    }

    /// Claim one page. With a prefix cache the page's previous tenant is
    /// evicted from the index and, for `cacheable`, the page is registered
    /// under the hash of `req`'s first `n_tokens` tokens.
    fn allocate(&mut self, cacheable: Option<(&mut Request, usize)>) -> Result<u32> {
        let Some(slots) = self.arena.allocate(self.group, 1, None, false)? else {
            bail!("no free kv arena slot");
        };
        let page = slots[0];
        if let Some(prefix) = self.prefix.as_mut() {
            for (_, slot) in self.arena.invalidate(self.group, slots, vec![true], false)? {
                prefix.assert_evictable(slot)?;
                prefix.evict(slot)?;
            }
            prefix.evict(page)?;
            if let Some((req, n_tokens)) = cacheable {
                let hash = req.page_hash(self.page_size, n_tokens / self.page_size - 1);
                prefix.register(page, hash, req.canary(), true)?;
            }
            prefix.retain(vec![page])?;
        }
        Ok(page as u32)
    }

    pub fn free(&mut self, pages: &[u32]) -> Result<()> {
        let pages: Vec<usize> = pages.iter().map(|&p| p as usize).collect();
        match self.prefix.as_mut() {
            Some(prefix) => prefix.release_arena(&mut self.arena, self.group, pages)?,
            None => self.arena.free(self.group, pages)?,
        }
        Ok(())
    }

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
    /// count it as computed. A full hit keeps the last token to recompute so
    /// the step still produces a sample.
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
        self.arena.invalidate_claimed(self.group, vec![true], true)?;
        req.page_table.extend(pages.iter().map(|&p| p as u32));
        req.computed += pages.len() * self.page_size;
        self.num_hit_pages += pages.len();
        if req.computed > 0 && req.computed >= req.len() {
            req.computed = req.len() - 1;
        }
        Ok(())
    }

    /// Register the page completed by the committed token at `pos`.
    pub fn register_boundary(&mut self, req: &mut Request, pos: usize) -> Result<()> {
        let Some(prefix) = self.prefix.as_mut() else {
            return Ok(());
        };
        let n = pos + 1;
        if n % self.page_size != 0 {
            return Ok(());
        }
        let idx = n / self.page_size - 1;
        if idx < req.page_table.len() {
            let hash = req.page_hash(self.page_size, idx);
            prefix.register(req.page_table[idx] as usize, hash, req.canary(), false)?;
        }
        Ok(())
    }
}
