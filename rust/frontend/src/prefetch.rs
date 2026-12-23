//! Reading the checkpoint into the page cache while the workers start.
//!
//! A worker spends its first seconds importing Python packages; on a cold
//! page cache the weights can be read meanwhile, so its own reads hit memory.

use std::fs::File;
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use tracing::{info, warn};

const BLOCK: u64 = 16 << 20;
const THREADS: usize = 16;

/// Stops the reads when dropped.
pub struct Prefetch {
    stop: Arc<AtomicBool>,
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// The local directory of `model`: a directory, or a Hub id in the cache.
fn model_dir(model: &str) -> Option<PathBuf> {
    let dir = PathBuf::from(model);
    if dir.is_dir() {
        return Some(dir);
    }
    let hub = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).or_else(|| {
        let home = std::env::var_os("HF_HOME").map(PathBuf::from);
        Some(home.or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".cache/huggingface")))?.join("hub"))
    })?;
    let repo = hub.join(format!("models--{}", model.replace('/', "--")));
    let revision = std::fs::read_to_string(repo.join("refs/main")).ok()?;
    let dir = repo.join("snapshots").join(revision.trim());
    dir.is_dir().then_some(dir)
}

/// The shards the workers will read: the indexed ones, else every one.
fn shards(dir: &Path) -> Vec<PathBuf> {
    #[derive(serde::Deserialize)]
    struct Index {
        weight_map: std::collections::HashMap<String, String>,
    }
    let index = std::fs::read(dir.join("model.safetensors.index.json"))
        .ok()
        .and_then(|text| serde_json::from_slice::<Index>(&text).ok());
    let mut found: Vec<PathBuf> = match index {
        Some(index) => index.weight_map.into_values().map(|name| dir.join(name)).collect(),
        None => std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|path| path.extension().is_some_and(|e| e == "safetensors"))
            .collect(),
    };
    found.sort();
    found.dedup();
    found
}

/// Bytes the page cache can grow by without swapping.
fn available_memory() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
    Some(line.trim().trim_end_matches("kB").trim().parse::<u64>().ok()? << 10)
}

/// Whether the workers read weights at all (`--load-format dummy` does not).
fn loads_weights(engine_args: &[String]) -> bool {
    let mut dummy = false;
    for (i, arg) in engine_args.iter().enumerate() {
        match arg.strip_prefix("--load-format") {
            Some("") => dummy = engine_args.get(i + 1).is_some_and(|v| v == "dummy"),
            Some(value) => dummy = value == "=dummy",
            None => {}
        }
    }
    !dummy
}

/// Start reading `model`'s shards in the background. Best effort: a failed
/// read is only logged, and the worker reports it when it needs the tensor.
pub fn start(model: &str, engine_args: &[String]) -> Option<Prefetch> {
    if !loads_weights(engine_args) {
        return None;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let (model, stopped) = (model.to_owned(), stop.clone());
    std::thread::spawn(move || {
        let Some(dir) = model_dir(&model) else { return };
        run(&shards(&dir), &stopped);
    });
    Some(Prefetch { stop })
}

fn run(paths: &[PathBuf], stop: &AtomicBool) {
    let mut blocks: Vec<(usize, u64)> = Vec::new();
    let mut files: Vec<File> = Vec::new();
    let mut total = 0;
    for path in paths {
        match File::open(path).and_then(|f| Ok((f.metadata()?.len(), f))) {
            Ok((len, file)) => {
                blocks.extend((0..len.div_ceil(BLOCK)).map(|i| (files.len(), i * BLOCK)));
                files.push(file);
                total += len;
            }
            Err(err) => warn!("checkpoint prefetch skipped {}: {err}", path.display()),
        }
    }
    if blocks.is_empty() {
        return;
    }
    // A checkpoint that does not fit would push out its own first shards.
    if available_memory().is_some_and(|free| total > free / 10 * 8) {
        info!(gib = total >> 30, "checkpoint larger than the free memory; not prefetched");
        return;
    }
    let started = Instant::now();
    let (next, read) = (AtomicUsize::new(0), AtomicU64::new(0));
    let threads = std::thread::available_parallelism().map_or(4, |n| (n.get() / 4).clamp(1, THREADS));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut scratch = vec![0u8; BLOCK as usize];
                while !stop.load(Ordering::Relaxed)
                    && let Some(&(file, at)) = blocks.get(next.fetch_add(1, Ordering::Relaxed))
                {
                    let mut done = 0;
                    while let Ok(n) = files[file].read_at(&mut scratch[done..], at + done as u64)
                        && n > 0
                    {
                        done += n;
                    }
                    read.fetch_add(done as u64, Ordering::Relaxed);
                }
            });
        }
    });
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    info!(
        "prefetched {:.1} of {:.1} GiB of weights into the page cache in {:.1}s",
        gib(read.into_inner()), gib(total), started.elapsed().as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dummy_weights_are_not_prefetched() {
        let args = |list: &[&str]| -> Vec<String> { list.iter().map(|s| s.to_string()).collect() };
        assert!(loads_weights(&args(&["--tp", "2"])));
        assert!(!loads_weights(&args(&["--load-format", "dummy"])));
        assert!(!loads_weights(&args(&["--load-format=dummy"])));
        assert!(loads_weights(&args(&["--load-format=dummy", "--load-format", "auto"])));
    }

    #[test]
    fn indexed_shards_win_and_missing_ones_are_skipped() {
        let dir = std::env::temp_dir().join(format!("gllm-prefetch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["a.safetensors", "b.safetensors", "other.json"] {
            std::fs::write(dir.join(name), b"x").unwrap();
        }
        assert_eq!(shards(&dir), [dir.join("a.safetensors"), dir.join("b.safetensors")]);
        let index = r#"{"weight_map": {"w": "b.safetensors", "v": "b.safetensors", "u": "gone.safetensors"}}"#;
        std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        let found = shards(&dir);
        assert_eq!(found, [dir.join("b.safetensors"), dir.join("gone.safetensors")]);
        run(&found, &AtomicBool::new(false));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
