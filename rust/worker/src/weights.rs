//! Reading safetensors checkpoints in large parallel blocks.
//!
//! A mixture-of-experts checkpoint holds tens of thousands of small tensors,
//! and fetching them one by one costs far more than their bytes. Here the
//! tensors are packed, in file order, into windows of a few hundred MB that
//! are read whole; the loader keeps recent windows on the GPU and serves
//! tensors as views of them.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::{Result, anyhow, bail};

/// Start of each tensor in its window: enough for any dtype.
const ALIGN: usize = 64;
/// Largest single read.
const BLOCK: usize = 4 << 20;
/// Largest header the safetensors format allows.
const MAX_HEADER: u64 = 100_000_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: usize,
    file: usize,
    /// Position of the first byte in the file.
    start: u64,
    pub window: usize,
    /// Position of the first byte in the window.
    pub offset: usize,
}

#[derive(Debug, Clone, Copy)]
struct Extent {
    file: usize,
    start: u64,
    len: usize,
    at: usize,
}

#[derive(Debug, Default)]
struct Window {
    bytes: usize,
    extents: Vec<Extent>,
}

/// The part of a model this rank loads. Only a hint for packing: the tensors
/// outside it stay readable, from windows of their own.
#[derive(Debug, Clone, Copy, Default)]
pub struct Share {
    /// Half-open range of decoder layers.
    pub layers: Option<(usize, usize)>,
    /// `(rank, size)` of the group experts are distributed over.
    pub experts: Option<(usize, usize)>,
}

#[derive(Debug)]
pub struct Checkpoint {
    files: Vec<(PathBuf, File)>,
    tensors: HashMap<String, Tensor>,
    windows: Vec<Window>,
}

/// The number after `.<field>.` in a dotted tensor name.
fn index_after(name: &str, field: &str) -> Option<usize> {
    let mut parts = name.split('.');
    parts.find(|p| *p == field)?;
    parts.next()?.parse().ok()
}

fn io(path: &Path, e: impl std::fmt::Display) -> anyhow::Error {
    anyhow!("{}: {e}", path.display())
}

/// The tensors of one shard, with file-absolute positions.
fn read_header(path: &Path, file: &File, id: usize) -> Result<Vec<(String, Tensor)>> {
    #[derive(serde::Deserialize)]
    struct Entry {
        dtype: String,
        shape: Vec<usize>,
        data_offsets: (u64, u64),
    }
    let size = file.metadata().map_err(|e| io(path, e))?.len();
    let mut word = [0u8; 8];
    file.read_exact_at(&mut word, 0).map_err(|e| io(path, e))?;
    let len = u64::from_le_bytes(word);
    if len > MAX_HEADER || len + 8 > size {
        bail!("{}: invalid safetensors header length {len}", path.display());
    }
    let mut text = vec![0u8; len as usize];
    file.read_exact_at(&mut text, 8).map_err(|e| io(path, e))?;
    let mut header: HashMap<String, serde_json::Value> =
        serde_json::from_slice(&text).map_err(|e| io(path, e))?;
    header.remove("__metadata__");
    let base = 8 + len;
    header
        .into_iter()
        .map(|(name, value)| {
            let entry: Entry = serde_json::from_value(value).map_err(|e| io(path, format!("{name}: {e}")))?;
            let (start, end) = entry.data_offsets;
            if start > end || end > size - base {
                bail!("{}: {name} lies outside the file; the shard is truncated", path.display());
            }
            let tensor = Tensor {
                dtype: entry.dtype,
                shape: entry.shape,
                bytes: (end - start) as usize,
                file: id,
                start: base + start,
                window: 0,
                offset: 0,
            };
            Ok((name, tensor))
        })
        .collect()
}

impl Checkpoint {
    /// Open the shards and pack their tensors into windows of about
    /// `window_bytes`. `names` selects tensors as `(name, shard)`; without it
    /// every tensor is taken, and a name in two shards is an error.
    pub fn open(
        shards: &[PathBuf],
        names: Option<&[(String, usize)]>,
        window_bytes: usize,
        share: Share,
    ) -> Result<Self> {
        let slots: Vec<OnceLock<Result<_>>> = shards.iter().map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..shards.len().min(16) {
                scope.spawn(|| {
                    loop {
                        let id = next.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = shards.get(id) else { break };
                        let opened = File::open(path)
                            .map_err(|e| io(path, e))
                            .and_then(|file| Ok((read_header(path, &file, id)?, file)));
                        let _ = slots[id].set(opened);
                    }
                });
            }
        });
        let mut files = Vec::with_capacity(shards.len());
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        let wanted: Option<HashMap<&str, usize>> =
            names.map(|n| n.iter().map(|(name, shard)| (name.as_str(), *shard)).collect());
        for (id, (path, slot)) in shards.iter().zip(slots).enumerate() {
            let (header, file) = slot.into_inner().expect("every shard was opened")?;
            files.push((path.clone(), file));
            for (name, tensor) in header {
                if wanted.as_ref().is_some_and(|w| w.get(name.as_str()) != Some(&id)) {
                    continue;
                }
                if let Some(previous) = tensors.get(&name) {
                    bail!(
                        "Duplicate tensor key '{name}' in unindexed safetensors files '{}' and '{}'; add a \
                         model.safetensors.index.json to select the intended shard set",
                        shards[previous.file].display(),
                        path.display()
                    );
                }
                tensors.insert(name, tensor);
            }
        }
        let mut checkpoint = Self { files, tensors, windows: Vec::new() };
        checkpoint.pack(window_bytes, share);
        Ok(checkpoint)
    }

    fn pack(&mut self, window_bytes: usize, share: Share) {
        let experts = self.tensors.keys().filter_map(|n| index_after(n, "experts")).max().map_or(0, |m| m + 1);
        let owned = |name: &str| {
            let layer = share.layers.is_none_or(|(lo, hi)| {
                index_after(name, "layers").is_none_or(|layer| (lo..hi).contains(&layer))
            });
            let expert = share.experts.is_none_or(|(rank, size)| {
                // Even shares; the last rank takes the remainder.
                let each = experts / size;
                index_after(name, "experts")
                    .is_none_or(|e| e >= rank * each && (rank + 1 == size || e < (rank + 1) * each))
            });
            layer && expert
        };
        let mut order: Vec<(bool, &mut Tensor)> =
            self.tensors.iter_mut().map(|(name, tensor)| (!owned(name), tensor)).collect();
        order.sort_by_key(|(other, t)| (*other, t.file, t.start));
        let mut group = false;
        for (other, tensor) in order {
            let at = self.windows.last().map_or(0, |w| w.bytes.next_multiple_of(ALIGN));
            if self.windows.is_empty() || other != group || (at > 0 && at + tensor.bytes > window_bytes) {
                self.windows.push(Window::default());
            }
            group = other;
            let id = self.windows.len() - 1;
            let window = &mut self.windows[id];
            tensor.window = id;
            tensor.offset = window.bytes.next_multiple_of(ALIGN);
            window.bytes = tensor.offset + tensor.bytes;
            window.extents.push(Extent {
                file: tensor.file,
                start: tensor.start,
                len: tensor.bytes,
                at: tensor.offset,
            });
        }
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn window_bytes(&self, window: usize) -> Option<usize> {
        self.windows.get(window).map(|w| w.bytes)
    }

    /// Fill `out` with the bytes of `window` from `from` on, reading with up
    /// to `threads` threads. Alignment gaps are left as they are.
    pub fn read(&self, window: usize, from: usize, out: &mut [u8], threads: usize) -> Result<()> {
        let Some(w) = self.windows.get(window) else { bail!("no checkpoint window {window}") };
        let to = from + out.len();
        if to > w.bytes {
            bail!("read to {to} past the end of window {window} ({} bytes)", w.bytes);
        }
        // File-adjacent tensors that are also adjacent here are read together.
        let mut runs: Vec<Extent> = Vec::new();
        for e in &w.extents {
            let (lo, hi) = (e.at.max(from), (e.at + e.len).min(to));
            if lo >= hi {
                continue;
            }
            let part = Extent { file: e.file, start: e.start + (lo - e.at) as u64, len: hi - lo, at: lo - from };
            match runs.last_mut() {
                Some(r)
                    if r.file == part.file
                        && r.start + r.len as u64 == part.start
                        && r.at + r.len == part.at =>
                {
                    r.len += part.len;
                }
                _ => runs.push(part),
            }
        }
        // Split `out` into disjoint destinations, one per read.
        let mut jobs: Vec<(usize, u64, &mut [u8])> = Vec::new();
        let (mut rest, mut at) = (out, 0);
        for run in runs {
            let (_, tail) = std::mem::take(&mut rest).split_at_mut(run.at - at);
            let (body, tail) = tail.split_at_mut(run.len);
            let mut start = run.start;
            for block in body.chunks_mut(BLOCK) {
                let len = block.len() as u64;
                jobs.push((run.file, start, block));
                start += len;
            }
            (rest, at) = (tail, run.at + run.len);
        }
        let workers = threads.clamp(1, jobs.len().max(1));
        let queue = Mutex::new(jobs.into_iter());
        let failed: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let work = || {
            loop {
                // Small tensors are taken a few at a time.
                let mut batch = Vec::new();
                let mut bytes = 0;
                {
                    let mut queue = queue.lock().unwrap();
                    while bytes < BLOCK
                        && let Some(job) = queue.next()
                    {
                        bytes += job.2.len();
                        batch.push(job);
                    }
                }
                if batch.is_empty() || failed.lock().unwrap().is_some() {
                    return;
                }
                for (file, start, block) in batch {
                    let (path, file) = &self.files[file];
                    if let Err(e) = file.read_exact_at(block, start) {
                        *failed.lock().unwrap() = Some(io(path, e));
                        return;
                    }
                }
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..workers {
                scope.spawn(work);
            }
            work();
        });
        failed.into_inner().unwrap().map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory removed with the test.
    struct Dir(PathBuf);
    impl Dir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("gllm-weights-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        /// Write a shard of U8 tensors.
        fn shard(&self, file: &str, tensors: &[(&str, Vec<u8>)]) -> PathBuf {
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            for (name, bytes) in tensors {
                let start = data.len();
                data.extend_from_slice(bytes);
                header.insert(
                    (*name).to_owned(),
                    serde_json::json!({"dtype": "U8", "shape": [bytes.len()], "data_offsets": [start, data.len()]}),
                );
            }
            let header = serde_json::to_vec(&header).unwrap();
            let path = self.0.join(file);
            let mut out = (header.len() as u64).to_le_bytes().to_vec();
            out.extend(header);
            out.extend(data);
            std::fs::write(&path, out).unwrap();
            path
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn bytes(seed: usize, len: usize) -> Vec<u8> {
        (0..len).map(|i| ((i * 31 + seed * 7) % 251) as u8).collect()
    }

    fn tensor(c: &Checkpoint, name: &str, piece: usize) -> Vec<u8> {
        let t = c.get(name).unwrap();
        let mut all = vec![0; c.window_bytes(t.window).unwrap()];
        for (i, part) in all.chunks_mut(piece).enumerate() {
            c.read(t.window, i * piece, part, 4).unwrap();
        }
        all[t.offset..t.offset + t.bytes].to_vec()
    }

    #[test]
    fn windows_return_every_tensor_exactly() {
        let dir = Dir::new("exact");
        let lens = [5, 0, 64, 1000, 3, BLOCK + 17, 128];
        let names: Vec<String> = (0..lens.len()).map(|i| format!("t{i}")).collect();
        let data: Vec<Vec<u8>> = lens.iter().enumerate().map(|(i, &n)| bytes(i, n)).collect();
        let part = |r: std::ops::Range<usize>| -> Vec<(&str, Vec<u8>)> {
            r.map(|i| (names[i].as_str(), data[i].clone())).collect()
        };
        let shards = [dir.shard("a", &part(0..4)), dir.shard("b", &part(4..7))];
        for window in [1, 1100, 1 << 30] {
            let c = Checkpoint::open(&shards, None, window, Share::default()).unwrap();
            for piece in [333_333, 1 << 30] {
                for (name, want) in names.iter().zip(&data) {
                    assert_eq!(&tensor(&c, name, piece), want, "{name} window {window} piece {piece}");
                    assert_eq!(c.get(name).unwrap().offset % ALIGN, 0);
                }
            }
        }
    }

    #[test]
    fn windows_hold_only_this_ranks_share() {
        let dir = Dir::new("share");
        let names: Vec<String> = (0..2)
            .flat_map(|l| (0..5).map(move |e| format!("model.layers.{l}.mlp.experts.{e}.w")))
            .chain(["lm_head.weight".to_owned()])
            .collect();
        let tensors: Vec<(&str, Vec<u8>)> = names.iter().map(|n| (n.as_str(), bytes(1, 64))).collect();
        let shards = [dir.shard("a", &tensors)];
        let share = Share { layers: Some((1, 2)), experts: Some((1, 2)) };
        let c = Checkpoint::open(&shards, None, 1 << 20, share).unwrap();
        let mut first: Vec<&String> = c.names().filter(|n| c.get(n).unwrap().window == 0).collect();
        first.sort();
        // Five experts over two ranks: the last rank takes 2, 3 and 4.
        assert_eq!(first, [
            "lm_head.weight",
            "model.layers.1.mlp.experts.2.w",
            "model.layers.1.mlp.experts.3.w",
            "model.layers.1.mlp.experts.4.w",
        ]);
        // The rest stays readable.
        assert_eq!(tensor(&c, "model.layers.0.mlp.experts.0.w", 1 << 20), bytes(1, 64));
    }

    #[test]
    fn index_selects_the_shard_and_duplicates_are_refused() {
        let dir = Dir::new("index");
        let shards = [dir.shard("a", &[("w", bytes(1, 9))]), dir.shard("b", &[("w", bytes(2, 9))])];
        let err = Checkpoint::open(&shards, None, 100, Share::default()).unwrap_err();
        assert!(err.to_string().contains("Duplicate tensor key"), "{err}");
        let c = Checkpoint::open(&shards, Some(&[("w".into(), 1)]), 100, Share::default()).unwrap();
        assert_eq!(tensor(&c, "w", 100), bytes(2, 9));
    }

    #[test]
    fn a_truncated_shard_is_refused() {
        let dir = Dir::new("truncated");
        let path = dir.shard("a", &[("w", bytes(1, 100))]);
        let full = std::fs::read(&path).unwrap();
        std::fs::write(&path, &full[..full.len() - 1]).unwrap();
        let err = Checkpoint::open(&[path], None, 100, Share::default()).unwrap_err();
        assert!(err.to_string().contains("truncated"), "{err}");
    }
}
