//! NIXL write descriptors for an encoder's staged embedding rows.
//!
//! Both ends keep rows in pages: row `j` of an item lives at row
//! `j % rows_per_page` of page `pages[j / rows_per_page]`. A copy between two
//! such layouts splits into pieces that are contiguous on both sides; adjacent
//! pieces are merged so a write carries as few descriptors as possible.

/// One side of a copy: an item's pages in a registered region.
#[derive(Debug, Clone, Copy)]
pub struct Paged<'a> {
    pub pages: &'a [u64],
    pub rows_per_page: u64,
    /// Item row the copy starts at.
    pub first_row: u64,
    pub base: u64,
    /// Bytes between consecutive pages.
    pub page_stride: u64,
}

impl Paged<'_> {
    fn addr(&self, row: u64, row_bytes: u64) -> Option<u64> {
        let page = *self.pages.get(usize::try_from(row / self.rows_per_page).ok()?)?;
        Some(self.base + page * self.page_stride + (row % self.rows_per_page) * row_bytes)
    }
}

/// `(src offset, dst offset, bytes)` pieces copying `rows` rows from `src` to
/// `dst`, merged where both sides continue. Offsets are relative to each
/// side's `base`, so every destination region with the same layout reuses
/// them. Fails when a side has too few pages for the rows.
pub fn copy_pieces(src: &Paged, dst: &Paged, rows: u64, row_bytes: u64) -> Result<Vec<(u64, u64, u64)>, String> {
    if src.rows_per_page == 0 || dst.rows_per_page == 0 {
        return Err("a paged layout has no rows per page".into());
    }
    let (src, dst) = (Paged { base: 0, ..*src }, Paged { base: 0, ..*dst });
    let mut out: Vec<(u64, u64, u64)> = Vec::new();
    let mut i = 0;
    while i < rows {
        let (s, d) = (src.first_row + i, dst.first_row + i);
        let n = (src.rows_per_page - s % src.rows_per_page)
            .min(dst.rows_per_page - d % dst.rows_per_page)
            .min(rows - i);
        let missing = || format!("{rows} rows do not fit the pages given");
        let (sa, da) = (src.addr(s, row_bytes).ok_or_else(missing)?, dst.addr(d, row_bytes).ok_or_else(missing)?);
        match out.last_mut() {
            Some((ls, ld, len)) if *ls + *len == sa && *ld + *len == da => *len += n * row_bytes,
            _ => out.push((sa, da, n * row_bytes)),
        }
        i += n;
    }
    Ok(out)
}

#[cfg(feature = "python")]
pub mod python {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    use super::{copy_pieces, Paged};

    type Piece = (u64, u64, u32);

    /// The paired NIXL pieces of one staged segment: `(local, [(agent,
    /// remote)])`, the local pieces in the send buffer and, per destination
    /// region `(agent, base, dev)`, the matching pieces of its pages.
    #[pyfunction]
    #[pyo3(signature = (
        src_pages, src_rows_per_page, src_base, src_dev,
        dst_pages, dst_rows_per_page, dst_first_row, dst_page_stride, dst_regions,
        rows, row_bytes,
    ))]
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    pub fn nixl_write_pieces(
        src_pages: Vec<u64>,
        src_rows_per_page: u64,
        src_base: u64,
        src_dev: u32,
        dst_pages: Vec<u64>,
        dst_rows_per_page: u64,
        dst_first_row: u64,
        dst_page_stride: u64,
        dst_regions: Vec<(String, u64, u32)>,
        rows: u64,
        row_bytes: u64,
    ) -> PyResult<(Vec<Piece>, Vec<(String, Vec<Piece>)>)> {
        let src = Paged {
            pages: &src_pages,
            rows_per_page: src_rows_per_page,
            first_row: 0,
            base: 0,
            page_stride: src_rows_per_page * row_bytes,
        };
        let dst = Paged {
            pages: &dst_pages,
            rows_per_page: dst_rows_per_page,
            first_row: dst_first_row,
            base: 0,
            page_stride: dst_page_stride,
        };
        let pieces = copy_pieces(&src, &dst, rows, row_bytes).map_err(PyValueError::new_err)?;
        let local = pieces.iter().map(|&(s, _, n)| (src_base + s, n, src_dev)).collect();
        let remote = dst_regions
            .into_iter()
            .map(|(agent, base, dev)| (agent, pieces.iter().map(|&(_, d, n)| (base + d, n, dev)).collect()))
            .collect();
        Ok((local, remote))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn side(pages: &[u64], rows_per_page: u64, first_row: u64, row_bytes: u64) -> Paged<'_> {
        Paged { pages, rows_per_page, first_row, base: 0, page_stride: rows_per_page * row_bytes }
    }

    #[test]
    fn pieces_split_at_both_page_boundaries() {
        // Source pages of 4 rows, destination pages of 3 rows starting at row 2.
        let (src, dst) = ([5, 1], [7, 3, 9]);
        let p = copy_pieces(&side(&src, 4, 0, 1), &side(&dst, 3, 2, 1), 6, 1).unwrap();
        // (page * rows_per_page + row) for each side, one row per byte.
        assert_eq!(p, vec![(20, 23, 1), (21, 9, 3), (4, 27, 2)]);
        assert_eq!(p.iter().map(|x| x.2).sum::<u64>(), 6);
    }

    #[test]
    fn consecutive_pages_merge_into_one_piece() {
        let (src, dst) = ([0, 1, 2], [4, 5, 6, 7]);
        let p = copy_pieces(&side(&src, 4, 0, 8), &side(&dst, 3, 0, 8), 12, 8).unwrap();
        assert_eq!(p, vec![(0, 4 * 24, 96)]);
    }

    #[test]
    fn a_page_stride_wider_than_its_rows_keeps_pages_apart() {
        // Destination pages hold 2 rows of 8 bytes in a 32-byte slot.
        let src = [0];
        let dst = Paged { pages: &[0, 1], rows_per_page: 2, first_row: 0, base: 0, page_stride: 32 };
        let p = copy_pieces(&side(&src, 4, 0, 8), &dst, 4, 8).unwrap();
        assert_eq!(p, vec![(0, 0, 16), (16, 32, 16)]);
    }

    #[test]
    fn too_few_pages_is_an_error() {
        let p = copy_pieces(&side(&[0], 4, 0, 1), &side(&[0], 3, 0, 1), 4, 1);
        assert!(p.unwrap_err().contains("do not fit"));
    }
}
