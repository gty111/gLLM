//! Which CPUs the engine's workers run on.
//!
//! On a two-socket host, a server whose workers' main threads sit on different
//! sockets sometimes runs at half speed for its whole life: the launches of
//! one pipeline stage take twice as long, while the GPU work itself does not.
//! Which start is hit is up to the kernel's scheduler. With all workers on one
//! socket it does not happen, so they are started there: on the socket of the
//! server's first GPU, which also spreads several servers over the host.

use std::io;
use std::path::Path;

/// CPUs a worker needs for its main thread and its helpers.
const CPUS_PER_WORKER: usize = 4;

/// A set of CPUs to start a worker on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cpus(Vec<usize>);

impl Cpus {
    /// Where `workers` local workers should run, or `None` to leave them alone:
    /// a one-socket host, a caller that already chose a socket, or too few CPUs.
    pub fn for_workers(workers: usize) -> Option<Self> {
        let allowed = affinity().ok()?;
        let package = |cpu| package_of(Path::new("/sys"), cpu);
        let near = gpu_cpus(
            Path::new("/proc/driver/nvidia/gpus"),
            Path::new("/sys"),
            std::env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(),
        )?;
        choose(&allowed, package, *near.first()?, workers).map(Self)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn first(&self) -> usize {
        self.0[0]
    }

    /// Bind the calling thread, and every thread and process it starts.
    /// Async-signal-safe, as it runs between fork and exec.
    pub fn bind(&self) -> io::Result<()> {
        // SAFETY: a zeroed cpu_set_t is an empty set, and CPU_SET checks its bounds.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &cpu in &self.0 {
                libc::CPU_SET(cpu, &mut set);
            }
            if libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

fn choose(
    allowed: &[usize],
    package: impl Fn(usize) -> Option<usize>,
    near: usize,
    workers: usize,
) -> Option<Vec<usize>> {
    let packages: Vec<usize> = allowed.iter().map(|&cpu| package(cpu)).collect::<Option<_>>()?;
    if packages.windows(2).all(|pair| pair[0] == pair[1]) {
        return None;
    }
    let home = package(near)?;
    let cpus: Vec<usize> =
        allowed.iter().zip(&packages).filter(|(_, package)| **package == home).map(|(cpu, _)| *cpu).collect();
    (cpus.len() >= workers * CPUS_PER_WORKER).then_some(cpus)
}

fn affinity() -> io::Result<Vec<usize>> {
    // SAFETY: the kernel fills the zeroed set.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((0..libc::CPU_SETSIZE as usize).filter(|&cpu| libc::CPU_ISSET(cpu, &set)).collect())
    }
}

fn package_of(sys: &Path, cpu: usize) -> Option<usize> {
    let path = sys.join(format!("devices/system/cpu/cpu{cpu}/topology/physical_package_id"));
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The CPUs next to the first visible GPU.
fn gpu_cpus(gpus: &Path, sys: &Path, visible: Option<&str>) -> Option<Vec<usize>> {
    let mut addresses: Vec<_> = std::fs::read_dir(gpus).ok()?.flatten().map(|entry| entry.file_name()).collect();
    // CUDA numbers equal GPUs by PCI address.
    addresses.sort();
    let first = visible.unwrap_or("0").split(',').next()?.trim();
    let address = match first.parse::<usize>() {
        Ok(index) => addresses.get(index)?,
        Err(_) if first.starts_with("GPU-") => addresses.iter().find(|address| {
            std::fs::read_to_string(gpus.join(address).join("information")).is_ok_and(|text| {
                text.lines()
                    .filter_map(|line| line.strip_prefix("GPU UUID:"))
                    .any(|uuid| uuid.trim().starts_with(first))
            })
        })?,
        Err(_) => return None,
    };
    let device = sys.join("bus/pci/devices").join(address.to_str()?.to_lowercase());
    parse_list(&std::fs::read_to_string(device.join("local_cpulist")).ok()?)
}

/// Parse a kernel CPU list such as `0-3,8`.
fn parse_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',').filter(|part| !part.is_empty()) {
        let (start, end) = part.split_once('-').unwrap_or((part, part));
        cpus.extend(start.parse::<usize>().ok()?..=end.parse::<usize>().ok()?);
    }
    Some(cpus)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two sockets of eight CPUs.
    fn package(cpu: usize) -> Option<usize> {
        (cpu < 16).then_some(cpu / 8)
    }

    #[test]
    fn workers_share_the_socket_of_the_first_gpu() {
        let all: Vec<usize> = (0..16).collect();
        assert_eq!(choose(&all, package, 0, 2), Some((0..8).collect()));
        assert_eq!(choose(&all, package, 9, 2), Some((8..16).collect()));
        // Only what the caller was given.
        assert_eq!(choose(&[1, 2, 3, 4, 12], package, 0, 1), Some(vec![1, 2, 3, 4]));
    }

    #[test]
    fn workers_are_left_alone_without_a_choice_to_make() {
        let all: Vec<usize> = (0..16).collect();
        assert_eq!(choose(&all[..8], package, 9, 1), None, "already on one socket");
        assert_eq!(choose(&all, |_| Some(0), 0, 1), None, "one socket");
        assert_eq!(choose(&all, package, 0, 3), None, "too few CPUs");
        assert_eq!(choose(&all, |_| None, 0, 1), None, "unknown layout");
    }

    #[test]
    fn the_first_visible_gpu_names_the_cpus() {
        let root = std::env::temp_dir().join(format!("gllm_cpu_bind_{}", std::process::id()));
        let (gpus, sys) = (root.join("gpus"), root.join("sys"));
        for (address, uuid, cpus) in [("0000:8A:00.0", "GPU-aa11", "0-3"), ("0000:C1:00.0", "GPU-bb22", "8-9,12\n")] {
            std::fs::create_dir_all(gpus.join(address)).unwrap();
            std::fs::write(gpus.join(address).join("information"), format!("Model: x\nGPU UUID: \t {uuid}\n")).unwrap();
            let device = sys.join("bus/pci/devices").join(address.to_lowercase());
            std::fs::create_dir_all(&device).unwrap();
            std::fs::write(device.join("local_cpulist"), cpus).unwrap();
        }
        let near = |visible| gpu_cpus(&gpus, &sys, visible);
        assert_eq!(near(None), Some(vec![0, 1, 2, 3]));
        assert_eq!(near(Some("1,0")), Some(vec![8, 9, 12]));
        assert_eq!(near(Some("GPU-bb22")), Some(vec![8, 9, 12]));
        assert_eq!(near(Some("5")), None);
        assert_eq!(near(Some("MIG-1")), None);
        assert_eq!(near(Some("")), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_bound_thread_reports_its_cpus() {
        let one = Cpus(affinity().unwrap()[..1].to_vec());
        // On a thread of its own: the binding lasts as long as the thread.
        std::thread::spawn(move || {
            one.bind().unwrap();
            assert_eq!(affinity().unwrap(), one.0);
        })
        .join()
        .unwrap();
    }
}
