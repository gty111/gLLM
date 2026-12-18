//! The chunks in which MLA prefill rows read their cached context back.

/// Chunks of the cached context of a step's prefill rows, read back one
/// chunk of `size` tokens per row at a time so a chunk of all rows fits
/// the runner's workspace. Each table is `[chunks, rows]` by chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextChunks {
    pub num_chunks: usize,
    /// Each chunk's first context token, the same for every row.
    pub starts: Vec<i32>,
    /// Each row's context tokens in the chunk.
    pub lens: Vec<i32>,
    /// `[chunks, rows + 1]`: each chunk's row offsets.
    pub offsets: Vec<i32>,
    /// Per chunk, the tokens of all rows and the most of one row.
    pub totals: Vec<i64>,
    pub maxima: Vec<i64>,
}

/// The chunks of `ctx`, each prefill row's cached context, for a workspace
/// of `workspace` tokens and pages of `page_size`: the workspace is split
/// evenly between the rows with context, rounded down to whole pages.
/// `None` when no row has context.
pub fn context_chunks(ctx: &[i64], workspace: i64, page_size: i64) -> Result<Option<ContextChunks>, String> {
    let longest = ctx.iter().copied().max().unwrap_or(0);
    if longest <= 0 {
        return Ok(None);
    }
    let with_context = ctx.iter().filter(|&&c| c > 0).count() as i64;
    let size = workspace / with_context / page_size * page_size;
    if size <= 0 {
        return Err(format!(
            "a context workspace of {workspace} tokens cannot give {with_context} rows a page of {page_size}"));
    }
    let num_chunks = (longest + size - 1) / size;
    let rows = ctx.len();
    let chunks = num_chunks as usize;
    let mut out = ContextChunks {
        num_chunks: chunks,
        starts: Vec::with_capacity(chunks * rows),
        lens: Vec::with_capacity(chunks * rows),
        offsets: Vec::with_capacity(chunks * (rows + 1)),
        totals: Vec::with_capacity(chunks),
        maxima: Vec::with_capacity(chunks),
    };
    for c in 0..num_chunks {
        let start = c * size;
        let (mut total, mut most) = (0i64, 0i64);
        out.offsets.push(0);
        for &x in ctx {
            let len = (x.min(start + size) - start).max(0);
            out.starts.push(start as i32);
            out.lens.push(len as i32);
            total += len;
            most = most.max(len);
            out.offsets.push(total as i32);
        }
        out.totals.push(total);
        out.maxima.push(most);
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_share_the_workspace_by_whole_pages() {
        // Two rows with context share 40 tokens: 20 each, 16 in pages.
        let c = context_chunks(&[40, 0, 20], 40, 16).unwrap().unwrap();
        assert_eq!(c.num_chunks, 3);
        assert_eq!(c.starts, [0, 0, 0, 16, 16, 16, 32, 32, 32]);
        assert_eq!(c.lens, [16, 0, 16, 16, 0, 4, 8, 0, 0]);
        assert_eq!(c.offsets, [0, 16, 16, 32, 0, 16, 16, 20, 0, 8, 8, 8]);
        assert_eq!(c.totals, [32, 20, 8]);
        assert_eq!(c.maxima, [16, 16, 8]);
    }

    #[test]
    fn no_context_no_chunks() {
        assert_eq!(context_chunks(&[0, 0], 64, 16), Ok(None));
        assert_eq!(context_chunks(&[], 64, 16), Ok(None));
        assert!(context_chunks(&[5, 5, 5], 32, 16).unwrap_err().contains("cannot give"));
    }
}
