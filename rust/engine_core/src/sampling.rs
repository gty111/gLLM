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
}
