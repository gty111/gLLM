//! A row's sampling settings as the runner stages them.

/// `(temperature, top_p, top_k)` as ordinary sampling reads them:
/// temperature 1 when at most 1e-5, top-k 1 for temperature 0 (greedy) and
/// the vocabulary size for -1.
pub fn resolve(temperature: f64, top_p: f64, top_k: i64, vocab: i32) -> (f32, f32, i32) {
    let t = if temperature > 1e-5 { temperature as f32 } else { 1.0 };
    let k = if temperature == 0.0 {
        1
    } else if top_k == -1 {
        vocab
    } else {
        top_k as i32
    };
    (t, top_p as f32, k)
}

/// Rows' settings packed as a staged step carries them: `int32 [5, n]`,
/// temperature and top-p (`f32` bits), top-k, the repetition penalty
/// (`f32` bits) and its penalty-pool row, here 0: rows built on the host
/// hold none.
pub fn pack(rows: &[((f32, f32, i32), f32)]) -> Vec<i32> {
    let n = rows.len();
    let mut out = vec![0i32; 5 * n];
    for (i, &((t, p, k), penalty)) in rows.iter().enumerate() {
        out[i] = t.to_bits() as i32;
        out[n + i] = p.to_bits() as i32;
        out[2 * n + i] = k;
        out[3 * n + i] = penalty.to_bits() as i32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_greedy_and_unbounded_top_k() {
        assert_eq!(resolve(0.0, 0.9, 20, 100), (1.0, 0.9, 1));
        assert_eq!(resolve(1e-6, 1.0, 20, 100), (1.0, 1.0, 20));
        assert_eq!(resolve(0.7, 1.0, -1, 100), (0.7, 1.0, 100));
        assert_eq!(resolve(0.7, 0.5, 5, 100), (0.7, 0.5, 5));
    }

    #[test]
    fn packs_runs_of_rows() {
        let words = pack(&[((0.5, 1.0, 3), 1.2), ((1.0, 0.25, 1), 1.0)]);
        assert_eq!(words.len(), 10);
        assert_eq!(f32::from_bits(words[0] as u32), 0.5);
        assert_eq!(f32::from_bits(words[3] as u32), 0.25);
        assert_eq!(&words[4..6], &[3, 1]);
        assert_eq!(f32::from_bits(words[6] as u32), 1.2);
        assert_eq!(&words[8..], &[0, 0]);
    }
}
