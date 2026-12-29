//! The engine's worker processes (`gllm.entrypoints.worker`), one per local
//! rank, started directly by the front end in one process group.
//!
//! Started once at boot. Sleep level 2 stops them, which frees every byte of
//! GPU memory they own, and starts them again on wake-up. An exit nobody asked
//! for is reported on the `fatal` channel.

use std::ffi::OsString;
use std::os::fd::AsRawFd as _;
use std::os::unix::fs::PermissionsExt as _;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context as _, Result, bail};
use futures::StreamExt as _;
use futures::stream::FuturesUnordered;
use tokio::io::{AsyncBufReadExt as _, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, mpsc, oneshot};
use gllm_disagg::discovery::resolve_advertise_host;
use gllm_protocol::EngineConfig;
use gllm_protocol::launch::WorkerLaunch;
use tracing::{info, warn};

use crate::backend::EngineReady;
use crate::cpu_bind::Cpus;

/// Grace period for the workers after SIGTERM.
const STOP_GRACE: Duration = Duration::from_secs(30);
const CHECKPOINT_TIMEOUT: Duration = Duration::from_secs(60);

struct Checkpoint {
    executable: PathBuf,
    library_path: Option<OsString>,
}

impl Checkpoint {
    fn discover() -> Option<Self> {
        let search = std::env::var_os("PATH")?;
        let executable = std::env::split_paths(&search)
            .map(|dir| dir.join("cuda-checkpoint"))
            .find_map(|candidate| {
                let path = candidate.canonicalize().ok()?;
                let metadata = path.metadata().ok()?;
                (metadata.is_file() && metadata.permissions().mode() & 0o111 != 0).then_some(path)
            })?;
        Some(Self { executable, library_path: std::env::var_os("LD_LIBRARY_PATH") })
    }

    fn set_library_path(&self, command: &mut Command) {
        // The worker and helper must use the same user-mode CUDA driver.
        if let Some(path) = &self.library_path {
            command.env("LD_LIBRARY_PATH", path);
        } else {
            command.env_remove("LD_LIBRARY_PATH");
        }
    }
}

pub struct Launcher {
    pub python: String,
    pub config: EngineConfig,
    pub ipc_prefix: String,
    pub arena_path: Option<PathBuf>,
    /// Longest wait for a restarted engine's ready line (wake from sleep level 2).
    pub wake_timeout: Duration,
    fatal: mpsc::UnboundedSender<String>,
    running: Mutex<Option<Running>>,
}

struct Running {
    /// The first worker's pid, which is also the workers' process group.
    pid: i32,
    checkpoint: Option<Checkpoint>,
    stopping: Arc<AtomicBool>,
    exited: oneshot::Receiver<()>,
}

fn signal_group(pid: i32, signal: libc::c_int) -> bool {
    // SAFETY: plain kill(2) on the workers' process group.
    unsafe { libc::kill(-pid, signal) == 0 }
}

impl Launcher {
    pub fn new(
        python: String,
        config: EngineConfig,
        ipc_prefix: String,
        arena_path: Option<PathBuf>,
        wake_timeout: Duration,
    ) -> (Arc<Self>, mpsc::UnboundedReceiver<String>) {
        let (fatal, fatal_rx) = mpsc::unbounded_channel();
        let launcher =
            Self { python, config, ipc_prefix, arena_path, wake_timeout, fatal, running: Mutex::new(None) };
        (Arc::new(launcher), fatal_rx)
    }

    /// Start the workers in their own process group and wait until every one
    /// has printed its ready line, at most `timeout` if given. Workers still
    /// running from a previous start are stopped first.
    pub async fn start(&self, timeout: Option<Duration>) -> Result<EngineReady> {
        let mut running = self.running.lock().await;
        if let Some(old) = running.take() {
            stop(old).await;
        }
        let mut config = self.config.clone();
        let num_workers = config.num_workers();
        let mut checkpoint = (cfg!(target_os = "linux") && config.nnodes == 1 && num_workers == 1)
            .then(Checkpoint::discover)
            .flatten();
        // Every worker must agree on the rendezvous port, so pick it here. The
        // socket stays open and goes to worker 0, so nobody can take the port.
        let rendezvous = match config.master_port {
            None if num_workers > 1 => Some(Rendezvous::bind(&config.master_addr)?),
            _ => None,
        };
        if let Some(rendezvous) = &rendezvous {
            config.master_port = Some(rendezvous.port);
        }
        // The interface that reaches node 0, unless one is named.
        let node_addr = (config.nnodes > 1).then(|| {
            let reference = format!("{}:{}", config.master_addr, config.master_port.unwrap_or_default());
            resolve_advertise_host(config.node_addr.as_deref().unwrap_or_default(), &reference)
        });
        // Dropped, and so stopped, once the workers are ready or failed.
        let _prefetch = crate::prefetch::start(&config);
        let cpus = Cpus::for_workers(num_workers as usize);
        if let Some(cpus) = &cpus {
            info!("workers run on one CPU socket: {} CPUs from CPU {}", cpus.len(), cpus.first());
        }
        let mut children: Vec<Child> = Vec::with_capacity(num_workers as usize);
        let mut group = 0;
        for index in 0..num_workers {
            let mut command = Command::new(&self.python);
            let rank = config.node_rank * num_workers + index;
            let rendezvous = rendezvous.as_ref().filter(|_| index == 0);
            let launch = WorkerLaunch {
                engine: &config,
                rank,
                local_rank: index,
                place: config.place(rank),
                node_addr: node_addr.clone(),
                ipc_prefix: &self.ipc_prefix,
                media_arena: self.arena_path.clone(),
                master_fd: rendezvous.map(Rendezvous::fd),
            };
            let launch = serde_json::to_string(&launch).context("describing a worker")?;
            command.args(["-m", "gllm.entrypoints.worker", &launch]);
            if let Some(rendezvous) = rendezvous {
                rendezvous.hand_to(&mut command);
            }
            if let Some(checkpoint) = &checkpoint {
                checkpoint.set_library_path(&mut command);
            }
            if let Some(cpus) = cpus.clone() {
                // SAFETY: `bind` only makes a system call.
                unsafe { command.pre_exec(move || cpus.bind()) };
            }
            let spawned = command
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .process_group(group)
                .kill_on_drop(true)
                .spawn()
                .with_context(|| format!("starting worker {index} with `{}`", self.python));
            let child = match spawned {
                Ok(child) => child,
                Err(err) => {
                    kill_all(group, children).await;
                    return Err(err);
                }
            };
            if index == 0 {
                group = child.id().context("worker pid")? as i32;
            }
            children.push(child);
        }
        let pid = group;
        // Worker 0 has its own copy; the port must close when that worker dies.
        drop(rendezvous);

        // Echo every worker's stdout; hand over the ready lines.
        let (ready_tx, mut ready_rx) = mpsc::unbounded_channel::<(usize, String)>();
        for (index, child) in children.iter_mut().enumerate() {
            let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
            let ready_tx = ready_tx.clone();
            tokio::spawn(async move {
                while let Ok(Some(line)) = lines.next_line().await {
                    match line.strip_prefix("GLLM_READY ") {
                        Some(json) => {
                            let _ = ready_tx.send((index, json.to_owned()));
                        }
                        None => println!("{line}"),
                    }
                }
            });
        }
        drop(ready_tx);

        let num_workers = children.len();
        let mut exits: FuturesUnordered<_> = children
            .into_iter()
            .enumerate()
            .map(|(index, mut child)| async move { (index, child.wait().await) })
            .collect();
        let read_ready = async {
            let mut first: Option<EngineReady> = None;
            let mut seen = vec![false; num_workers];
            while seen.iter().any(|s| !s) {
                tokio::select! {
                    line = ready_rx.recv() => {
                        let Some((index, json)) = line else { bail!("workers closed their output before they were ready") };
                        let ready: EngineReady = serde_json::from_str(&json).context("parsing a worker's ready line")?;
                        if index == 0 {
                            first = Some(ready);
                        }
                        seen[index] = true;
                    }
                    Some((index, status)) = exits.next() => {
                        bail!("worker {index} exited before it was ready: {status:?}");
                    }
                }
            }
            Ok(first.expect("worker 0 is ready"))
        };
        let ready: Result<EngineReady> = match timeout {
            None => read_ready.await,
            Some(limit) => tokio::time::timeout(limit, read_ready)
                .await
                .unwrap_or_else(|_| Err(anyhow::anyhow!("engine was not ready within {}s", limit.as_secs()))),
        };
        let ready = match ready {
            Ok(ready) => ready,
            Err(err) => {
                // Started workers must not keep their GPU memory.
                signal_group(pid, libc::SIGKILL);
                while exits.next().await.is_some() {}
                wait_group_gone(pid).await;
                return Err(err);
            }
        };
        let stopping = Arc::new(AtomicBool::new(false));
        let (exited_tx, exited) = oneshot::channel();
        let (fatal, asked) = (self.fatal.clone(), stopping.clone());
        tokio::spawn(async move {
            // The engine is gone once any worker is: the others block in their
            // next collective.
            if let Some((index, status)) = exits.next().await
                && !asked.load(Ordering::SeqCst)
            {
                let _ = fatal.send(format!("worker {index}: {status:?}"));
            }
            let _ = exited_tx.send(());
            // Reap the rest so the process group empties.
            while exits.next().await.is_some() {}
        });
        if !ready.sleep_mode || !ready.full_sleep || !ready.cuda {
            checkpoint = None;
        }
        if let Some(checkpoint) = &checkpoint {
            info!(executable = %checkpoint.executable.display(), "CUDA checkpoint available for full level 1 sleep");
        }
        *running = Some(Running { pid, checkpoint, stopping, exited });
        Ok(ready)
    }

    pub async fn checkpoint_enabled(&self) -> bool {
        self.running.lock().await.as_ref().is_some_and(|worker| worker.checkpoint.is_some())
    }

    /// Toggle CUDA on the single worker this launcher started.
    pub async fn toggle_checkpoint(&self) -> Result<f64> {
        let running = self.running.lock().await;
        let worker = running.as_ref().context("the worker is stopped")?;
        let checkpoint = worker.checkpoint.as_ref().context("CUDA checkpoint is unavailable")?;
        anyhow::ensure!(worker.exited.is_empty(), "the worker has exited");
        let start = std::time::Instant::now();
        let mut command = Command::new(&checkpoint.executable);
        command.args(["--toggle", "--pid", &worker.pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        checkpoint.set_library_path(&mut command);
        let mut child = command.spawn().context("starting cuda-checkpoint")?;
        let status = match tokio::time::timeout(CHECKPOINT_TIMEOUT, child.wait()).await {
            Ok(status) => status.context("waiting for cuda-checkpoint")?,
            Err(_) => {
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
                bail!("cuda-checkpoint timed out after {}s", CHECKPOINT_TIMEOUT.as_secs());
            }
        };
        anyhow::ensure!(status.success(), "cuda-checkpoint exited with {status}");
        Ok(start.elapsed().as_secs_f64())
    }

    /// Stop the workers and wait until they are gone.
    pub async fn stop(&self) {
        if let Some(running) = self.running.lock().await.take() {
            stop(running).await;
        }
    }
}

async fn stop(running: Running) {
    let Running { pid, stopping, mut exited, .. } = running;
    stopping.store(true, Ordering::SeqCst);
    signal_group(pid, libc::SIGTERM);
    if tokio::time::timeout(STOP_GRACE, &mut exited).await.is_err() {
        warn!("engine did not exit within {}s of SIGTERM; killing it", STOP_GRACE.as_secs());
        signal_group(pid, libc::SIGKILL);
        let _ = exited.await;
    }
    // Make sure no worker is left holding GPU memory before new ones start.
    wait_group_gone(pid).await;
}

/// Kill workers started so far after a later one failed to start.
async fn kill_all(group: i32, children: Vec<Child>) {
    if group != 0 {
        signal_group(group, libc::SIGKILL);
    }
    for mut child in children {
        let _ = child.wait().await;
    }
}

/// A free TCP port for the workers' rendezvous, held open. Workers that
/// connect before worker 0 serves it wait in the socket's backlog.
struct Rendezvous {
    listener: std::net::TcpListener,
    port: u16,
}

impl Rendezvous {
    fn bind(addr: &str) -> Result<Self> {
        let listener = std::net::TcpListener::bind((addr, 0)).with_context(|| format!("finding a free port on {addr}"))?;
        let port = listener.local_addr()?.port();
        Ok(Self { listener, port })
    }

    fn fd(&self) -> i32 {
        self.listener.as_raw_fd()
    }

    /// Let the process `command` starts inherit the socket. `self` must
    /// outlive the spawn.
    fn hand_to(&self, command: &mut Command) {
        let fd = self.fd();
        // SAFETY: only makes a system call, on the child's copy of the descriptor.
        unsafe {
            command.pre_exec(move || match libc::fcntl(fd, libc::F_SETFD, 0) {
                -1 => Err(std::io::Error::last_os_error()),
                _ => Ok(()),
            })
        };
    }
}

/// Wait until no worker of the group is left, killing stragglers
/// after the grace period.
async fn wait_group_gone(pid: i32) {
    let deadline = tokio::time::Instant::now() + STOP_GRACE;
    while signal_group(pid, 0) {
        if tokio::time::Instant::now() > deadline {
            signal_group(pid, libc::SIGKILL);
            warn!("engine workers outlived the engine; killed them");
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An "interpreter" that starts a child and never prints the ready line.
    fn hanging_engine(dir: &std::path::Path) -> String {
        use std::os::unix::fs::PermissionsExt as _;
        let path = dir.join("engine.sh");
        std::fs::write(&path, "#!/bin/sh\nsleep 600 &\necho $! > \"$(dirname \"$0\")/worker.pid\"\nwait\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[tokio::test]
    async fn only_the_process_given_the_port_inherits_it() {
        let rendezvous = Rendezvous::bind("127.0.0.1").unwrap();
        let taken = || std::net::TcpListener::bind(("127.0.0.1", rendezvous.port)).is_err();
        assert!(taken());
        let shell = || {
            let mut command = Command::new("sh");
            // $0 is the descriptor; `hand_to` appends a flag ($1) and the same number ($2).
            command.args(["-c", "test -e /proc/self/fd/${2:-$0}", &rendezvous.listener.as_raw_fd().to_string()]);
            command
        };
        assert!(!shell().status().await.unwrap().success());
        let mut command = shell();
        rendezvous.hand_to(&mut command);
        assert!(command.status().await.unwrap().success());
        assert!(taken());
    }

    #[tokio::test]
    async fn engine_that_never_gets_ready_times_out_and_is_killed() {
        let dir = std::env::temp_dir().join(format!("gllm_launcher_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (launcher, _fatal) =
            Launcher::new(hanging_engine(&dir), EngineConfig::from_args("m", &[]).unwrap(), "t".into(), None, Duration::from_millis(500));
        let err = launcher.start(Some(launcher.wake_timeout)).await.unwrap_err();
        assert!(err.to_string().contains("not ready"), "{err}");
        let worker: i32 = std::fs::read_to_string(dir.join("worker.pid")).unwrap().trim().parse().unwrap();
        // SAFETY: probing a pid with signal 0.
        assert!(unsafe { libc::kill(worker, 0) } != 0, "the engine's worker is still running");
        assert!(launcher.running.lock().await.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
