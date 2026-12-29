//! The transfer half of an encoder's GPU worker: staged segments written to
//! the LM's pages, and the LM told as rows land.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use indexmap::IndexMap;

use gllm_disagg::paging::{Paged, copy_pieces};
use gllm_disagg::wire::{Command, Event, Job, Key, notif};

use super::items::{Items, Rows, Staged, reports_to};

/// `(address, bytes, device)` of registered GPU memory.
pub(super) type Piece = (u64, u64, u32);

/// NIXL, as the sender uses it.
pub(super) trait Transport {
    type Write;
    /// Add the remote agent `meta` describes; its name.
    fn connect(&mut self, meta: &[u8]) -> Result<String, String>;
    fn disconnect(&mut self, agent: &str);
    /// Start writing the `local` pieces to the paired `remote` ones.
    fn write(&mut self, local: &[Piece], remote: &[Piece], agent: &str) -> Result<Self::Write, String>;
    fn landed(&mut self, write: &Self::Write) -> Result<bool, String>;
    fn release(&mut self, write: Self::Write);
    fn notify(&mut self, agent: &str, message: &[u8]) -> Result<(), String>;
}

/// A write is posted this often, with a new handshake in between, before its
/// item is given up: a hiccup of the transport should not lose items.
const ATTEMPTS: u32 = 3;
/// Staged rows wait this long for the pages they go to.
const TARGET_TIMEOUT: Duration = Duration::from_secs(120);
/// Targets kept for items that never come.
const MAX_TARGETS: usize = 4096;
/// Posting a write returns at once when the transport writes GPU memory
/// itself. A slow post means it copies the rows on the host (e.g. RMA
/// emulated over TCP), at about 0.5 s per 150 MB.
const SLOW_POST: Duration = Duration::from_millis(50);

struct Lm {
    identity: String,
    metas: Vec<Vec<u8>>,
    /// Its NIXL agents, rank order.
    agents: Vec<String>,
}

struct Flight<W> {
    staged: Staged,
    writes: Vec<W>,
    attempts: u32,
}

/// The registered send buffer the pages of [`Staged`] are in.
#[derive(Debug, Clone, Copy)]
pub(super) struct SendBuffer {
    pub(super) base: u64,
    pub(super) device: u32,
}

pub(super) struct Sender<T: Transport> {
    id: String,
    pub(super) transport: T,
    buffer: SendBuffer,
    lm: Option<Lm>,
    /// LM pages of items, sent apart from their jobs.
    targets: IndexMap<Key, Vec<u64>>,
    waiting: Vec<(Instant, Staged)>,
    flights: Vec<Flight<T::Write>>,
    warned_slow_post: bool,
}

/// The paired pieces of `rows` of an item, staged in `pages`: in the send
/// buffer, and by agent in every LM rank's arena.
#[allow(clippy::type_complexity)]
fn pieces(items: &Items, buffer: SendBuffer, job: &Job, pages: &[usize], rows: Rows, target: &[u64]) -> Result<(Vec<Piece>, Vec<(String, Vec<Piece>)>), String> {
    let layout = items.layout();
    let (row_bytes, rows_per_page) = (layout.row_bytes as u64, layout.rows_per_page as u64);
    let pages: Vec<u64> = pages.iter().map(|&p| p as u64).collect();
    let src = Paged { pages: &pages, rows_per_page, first_row: 0, base: 0, page_stride: rows_per_page * row_bytes };
    let dst = Paged { pages: target, rows_per_page: job.rows_per_page, first_row: rows.0, base: 0, page_stride: job.page_stride };
    let copies = copy_pieces(&src, &dst, rows.1 - rows.0, row_bytes)?;
    let local = copies.iter().map(|&(s, _, n)| (buffer.base + s, n, buffer.device)).collect();
    let remote = job.regions.iter().map(|(agent, base, _, device)| {
        let device = u32::try_from(*device).map_err(|_| format!("device {device} of {agent}"))?;
        Ok((agent.clone(), copies.iter().map(|&(_, d, n)| (base + d, n, device)).collect()))
    });
    Ok((local, remote.collect::<Result<_, String>>()?))
}

impl<T: Transport> Sender<T> {
    pub(super) fn new(id: String, transport: T, buffer: SendBuffer) -> Self {
        Self {
            id,
            transport,
            buffer,
            lm: None,
            targets: IndexMap::new(),
            waiting: Vec::new(),
            flights: Vec::new(),
            warned_slow_post: false,
        }
    }

    /// Whether segments wait for pages or are being written.
    pub(super) fn busy(&self) -> bool {
        !self.waiting.is_empty() || !self.flights.is_empty()
    }

    fn connect(&mut self, identity: String, metas: Vec<Vec<u8>>) -> Result<(), String> {
        if let Some(lm) = self.lm.take() {
            lm.agents.iter().for_each(|a| self.transport.disconnect(a));
        }
        let mut lm = Lm { identity, metas, agents: Vec::new() };
        let result = lm.metas.iter().try_for_each(|meta| {
            lm.agents.push(self.transport.connect(meta)?);
            Ok(())
        });
        // Kept when it failed too: the next attempt starts from it.
        self.lm = Some(lm);
        result
    }

    fn reconnect(&mut self) {
        let Some(lm) = &self.lm else { return };
        let (identity, metas) = (lm.identity.clone(), lm.metas.clone());
        if let Err(e) = self.connect(identity, metas) {
            tracing::warn!("[encoder {}] connecting to the LM again: {e}", self.id);
        }
    }

    pub(super) fn apply(&mut self, command: Command, items: &Mutex<Items>) -> Result<(), String> {
        match command {
            Command::Target { key, pages } => {
                self.targets.insert(key, pages);
                // Items this encoder never finishes, dropped or sent to
                // another one, would add up.
                if self.targets.len() > MAX_TARGETS {
                    self.targets.shift_remove_index(0);
                }
            }
            Command::Cancel(key) => {
                self.targets.swap_remove(&key);
                items.lock().expect("encoder items").cancel(key);
            }
            Command::Encode { job, num_tokens, grid, key, tensors, token } => {
                let job = Job::decode(&job)?;
                items.lock().expect("encoder items").add(job, key, num_tokens, &grid, tensors, token);
            }
            Command::Fail { job } => {
                let job = Job::decode(&job)?;
                self.notify(&reports_to(&job), &notif::failed(job.key()));
            }
            Command::Connect { identity, metas } => {
                let metas = metas.into_iter().map(|m| m.into_vec()).collect();
                self.connect(identity, metas)?;
                let lm = self.lm.as_ref().expect("just connected");
                tracing::info!("[encoder {}] connected to LM {}, agents {:?}", self.id, lm.identity, lm.agents);
            }
            Command::Disconnect { identity } => {
                if let Some(lm) = self.lm.take_if(|lm| lm.identity == identity) {
                    lm.agents.iter().for_each(|a| self.transport.disconnect(a));
                    tracing::info!("[encoder {}] LM {identity} left; idle", self.id);
                }
            }
        }
        Ok(())
    }

    fn notify(&mut self, agent: &str, message: &[u8]) {
        if let Err(e) = self.transport.notify(agent, message) {
            let message = String::from_utf8_lossy(message);
            tracing::warn!("[encoder {}] notification {message} to {agent} lost: {e}", self.id);
        }
    }

    /// Move every segment on as far as it goes, and report what happened.
    /// `items` is locked by its caller only as long as each access takes.
    pub(super) fn step(&mut self, items: &Mutex<Items>, now: Instant) -> Vec<Event> {
        let lock = || items.lock().expect("encoder items");
        self.waiting.extend(lock().take_staged().into_iter().map(|s| (now, s)));
        let mut events = Vec::new();
        for (since, staged) in std::mem::take(&mut self.waiting) {
            let key = lock().job(staged.item).map(Job::key);
            let Some(key) = key else {
                lock().drop_staged(staged);
                continue;
            };
            if self.targets.contains_key(&key) {
                let flight = Flight { staged, writes: Vec::new(), attempts: 0 };
                self.post(flight, items);
            } else if now.duration_since(since) > TARGET_TIMEOUT {
                // The LM dropped the request or has no pages: its own timer
                // sends the item out again.
                let mut items = lock();
                items.fail(staged.item, format!("no LM pages after {} s", TARGET_TIMEOUT.as_secs()));
                items.drop_staged(staged);
            } else {
                self.waiting.push((since, staged));
            }
        }
        for mut flight in std::mem::take(&mut self.flights) {
            let landed = flight.writes.iter().try_fold(true, |all, w| Ok(self.transport.landed(w)? && all));
            match landed {
                Ok(false) => self.flights.push(flight),
                Ok(true) => {
                    flight.writes.drain(..).for_each(|w| self.transport.release(w));
                    let mut items = lock();
                    let job = items.job(flight.staged.item).map(|j| (j.key(), reports_to(j)));
                    let progress = items.landed(flight.staged);
                    drop(items);
                    if let (Some((key, agent)), Some((rows, all))) = (job, progress) {
                        self.notify(&agent, &if all { notif::done(key) } else { notif::partial(key, rows) });
                        if all {
                            self.targets.swap_remove(&key);
                            events.push(Event::Done(key));
                        }
                    }
                }
                Err::<_, String>(e) => {
                    flight.writes.drain(..).for_each(|w| self.transport.release(w));
                    tracing::warn!("[encoder {}] a write failed: {e}", self.id);
                    self.reconnect();
                    self.post(flight, items);
                }
            }
        }
        let (consumed, failures) = {
            let mut items = lock();
            (items.take_consumed(), items.take_failures())
        };
        events.extend(consumed.into_iter().map(Event::Consumed));
        for failure in failures {
            let (seq, item) = failure.key;
            tracing::error!("[encoder {}] job seq={seq} item={item} dropped: {}; the LM will send it out again", self.id, failure.why);
            self.targets.swap_remove(&failure.key);
            events.push(Event::Failed(failure.key));
            self.notify(&failure.agent, &notif::failed(failure.key));
        }
        events
    }

    /// Start a segment's writes to every LM rank, or give its item up.
    fn post(&mut self, mut flight: Flight<T::Write>, items: &Mutex<Items>) {
        let lock = || items.lock().expect("encoder items");
        let plan = {
            let items = lock();
            let Flight { staged, .. } = &flight;
            items.job(staged.item).map(|job| {
                let target = self.targets.get(&job.key()).ok_or("its LM pages are gone")?;
                pieces(&items, self.buffer, job, &staged.pages, items.rows(staged.item, staged.index), target)
            })
        };
        let why = match plan {
            // Cancelled meanwhile: nobody to tell.
            None => String::new(),
            Some(Err(why)) => why,
            Some(Ok((local, remote))) => loop {
                if flight.attempts == ATTEMPTS {
                    break format!("{ATTEMPTS} writes failed");
                }
                flight.attempts += 1;
                let start = Instant::now();
                let posted = remote.iter().try_for_each(|(agent, pieces)| {
                    flight.writes.push(self.transport.write(&local, pieces, agent)?);
                    Ok::<_, String>(())
                });
                match posted {
                    Ok(()) => {
                        self.check_post_time(start.elapsed(), local.iter().map(|p| p.1).sum());
                        self.flights.push(flight);
                        return;
                    }
                    Err(e) => {
                        flight.writes.drain(..).for_each(|w| self.transport.release(w));
                        tracing::warn!("[encoder {}] posting a write, attempt {}/{ATTEMPTS}: {e}", self.id, flight.attempts);
                        std::thread::sleep(Duration::from_millis(100) * flight.attempts);
                        self.reconnect();
                    }
                }
            },
        };
        let mut items = lock();
        items.fail(flight.staged.item, why);
        items.drop_staged(flight.staged);
    }

    /// Whether a post was slow enough to warn of, the first time.
    fn check_post_time(&mut self, took: Duration, bytes: u64) -> bool {
        if took < SLOW_POST || self.warned_slow_post {
            return false;
        }
        self.warned_slow_post = true;
        tracing::warn!(
            "[encoder {}] posting a {} MiB NIXL write took {} ms: UCX is copying the rows instead of writing GPU \
             memory directly. Include rc (or another GPU-direct transport) in UCX_TLS (now {:?}).",
            self.id,
            bytes >> 20,
            took.as_millis(),
            std::env::var("UCX_TLS").unwrap_or_else(|_| "unset".into()),
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_bytes::ByteBuf;

    use super::super::items::tests::{LAYOUT, job, video};
    use super::*;

    /// Writes land when told to; the first `refuse` posts fail.
    #[derive(Default)]
    struct Fake {
        connected: Vec<String>,
        refuse: u32,
        broken: u32,
        held: bool,
        writes: HashMap<u32, (Vec<Piece>, Vec<Piece>, String)>,
        next: u32,
        released: Vec<u32>,
        told: Vec<(String, String)>,
    }

    impl Transport for Fake {
        type Write = u32;
        fn connect(&mut self, meta: &[u8]) -> Result<String, String> {
            let name = String::from_utf8(meta.to_vec()).unwrap();
            self.connected.push(name.clone());
            Ok(name)
        }
        fn disconnect(&mut self, agent: &str) {
            self.connected.retain(|a| a != agent);
        }
        fn write(&mut self, local: &[Piece], remote: &[Piece], agent: &str) -> Result<u32, String> {
            assert!(self.connected.iter().any(|a| a == agent));
            if self.refuse > 0 {
                self.refuse -= 1;
                return Err("refused".into());
            }
            self.next += 1;
            self.writes.insert(self.next, (local.to_vec(), remote.to_vec(), agent.into()));
            Ok(self.next)
        }
        fn landed(&mut self, _: &u32) -> Result<bool, String> {
            if self.broken > 0 {
                self.broken -= 1;
                return Err("disconnected".into());
            }
            Ok(!self.held)
        }
        fn release(&mut self, write: u32) {
            self.released.push(write);
        }
        fn notify(&mut self, agent: &str, message: &[u8]) -> Result<(), String> {
            self.told.push((agent.into(), String::from_utf8(message.to_vec()).unwrap()));
            Ok(())
        }
    }

    struct Rig {
        sender: Sender<Fake>,
        items: Mutex<Items>,
    }

    impl Rig {
        fn new() -> Self {
            let mut rig = Self {
                sender: Sender::new("t".into(), Fake::default(), SendBuffer { base: 1 << 40, device: 3 }),
                items: Mutex::new(Items::new(LAYOUT).unwrap()),
            };
            let metas = ["lm-0", "lm-1"].map(|m| ByteBuf::from(m.as_bytes().to_vec())).to_vec();
            rig.send(Command::Connect { identity: "lm".into(), metas });
            rig
        }

        fn send(&mut self, command: Command) {
            self.sender.apply(command, &self.items).unwrap();
        }

        /// A video of `groups` two-row groups, encoded in full.
        fn encoded(&mut self, seq: u64, groups: usize) {
            let (grid, tensors) = video(groups);
            let mut items = self.items.lock().unwrap();
            items.add(job(seq, "video"), seq, 2 * groups as u64, &grid, tensors, seq);
            while items.next_segment().is_some() {
                items.stage(2).unwrap().unwrap();
                items.encoded(Ok(()));
            }
        }

        fn step(&mut self) -> Vec<Event> {
            self.sender.step(&self.items, Instant::now())
        }

        fn told(&mut self) -> Vec<String> {
            std::mem::take(&mut self.sender.transport.told).into_iter().map(|(agent, m)| format!("{agent} {m}")).collect()
        }
    }

    #[test]
    fn rows_go_to_every_rank_once_their_pages_are_known() {
        let mut rig = Rig::new();
        rig.encoded(7, 2);
        assert_eq!(rig.step(), [Event::Consumed(7)]);
        assert!(rig.sender.busy() && rig.sender.transport.writes.is_empty());
        rig.send(Command::Target { key: (7, 0), pages: vec![9, 4] });
        rig.sender.transport.held = true;
        assert_eq!(rig.step(), []);
        // A page is two 16-byte rows on both sides.
        let writes = &rig.sender.transport.writes;
        let staged = |w: u32| writes[&w].0[0].0 - (1 << 40);
        assert_eq!(writes[&1], (vec![((1 << 40) + staged(1), 32, 3)], vec![((1 << 20) + 9 * 32, 32, 0)], "lm-0".into()));
        assert_eq!(writes[&2].1, [((1 << 30) + 9 * 32, 32, 1)]);
        assert_eq!(writes[&3].1, [((1 << 20) + 4 * 32, 32, 0)]);
        assert_ne!(staged(1), staged(3));
        rig.sender.transport.held = false;
        assert_eq!(rig.step(), [Event::Done((7, 0))]);
        assert_eq!(rig.told(), ["lm-0 embp:7:0:2", "lm-0 emb:7:0"]);
        assert_eq!(rig.sender.transport.released, [1, 2, 3, 4]);
        assert!(!rig.sender.busy() && rig.sender.targets.is_empty() && rig.items.lock().unwrap().is_empty());
    }

    #[test]
    fn a_write_is_tried_again_after_a_new_handshake() {
        let mut rig = Rig::new();
        rig.sender.transport.refuse = 1;
        rig.sender.transport.broken = 1;
        rig.send(Command::Target { key: (7, 0), pages: vec![1] });
        rig.encoded(7, 1);
        rig.step();
        assert_eq!(rig.step(), [Event::Done((7, 0))]);
        assert_eq!(rig.sender.transport.connected, ["lm-0", "lm-1"]);
        assert_eq!(rig.told(), ["lm-0 emb:7:0"]);
    }

    #[test]
    fn an_item_whose_writes_keep_failing_is_given_up() {
        let mut rig = Rig::new();
        rig.sender.transport.refuse = ATTEMPTS;
        rig.send(Command::Target { key: (7, 0), pages: vec![1] });
        rig.encoded(7, 1);
        assert_eq!(rig.step(), [Event::Consumed(7), Event::Failed((7, 0))]);
        assert_eq!(rig.told(), ["lm-0 embf:7:0"]);
        // Too few pages for its rows is the item's fault too.
        rig.send(Command::Target { key: (8, 0), pages: vec![] });
        rig.encoded(8, 1);
        assert_eq!(rig.step(), [Event::Consumed(8), Event::Failed((8, 0))]);
        assert!(rig.items.lock().unwrap().is_empty());
        assert_eq!(rig.items.lock().unwrap().free_pages(), LAYOUT.pages);
    }

    #[test]
    fn a_cancelled_item_is_dropped_without_a_word() {
        let mut rig = Rig::new();
        rig.sender.transport.held = true;
        rig.send(Command::Target { key: (7, 0), pages: vec![1] });
        rig.encoded(7, 1);
        rig.encoded(8, 1);
        rig.step();
        rig.send(Command::Cancel((7, 0)));
        rig.send(Command::Cancel((8, 0)));
        rig.sender.transport.held = false;
        assert_eq!(rig.step(), []);
        assert!(rig.told().is_empty() && !rig.sender.busy());
        assert_eq!(rig.items.lock().unwrap().free_pages(), LAYOUT.pages);
    }

    #[test]
    fn staged_rows_wait_only_so_long_for_their_pages() {
        let mut rig = Rig::new();
        rig.encoded(7, 1);
        rig.step();
        let later = Instant::now() + TARGET_TIMEOUT + Duration::from_secs(1);
        assert_eq!(rig.sender.step(&rig.items, later), [Event::Failed((7, 0))]);
        assert_eq!(rig.told(), ["lm-0 embf:7:0"]);
    }

    #[test]
    fn a_refused_job_is_only_reported_to_the_lm() {
        let mut rig = Rig::new();
        let raw = rmp_serde::to_vec(&(
            "job", 5, 2, "image", "u", vec![("lm-0", 0u64, 64u64, 0i64)], 32, 2, "tcp://lm:1", vec!["lm-0"],
        ));
        rig.send(Command::Fail { job: ByteBuf::from(raw.unwrap()) });
        assert_eq!((rig.told(), rig.step()), (vec!["lm-0 embf:5:2".into()], vec![]));
        // Another LM's leave changes nothing; its own drops the agents.
        rig.send(Command::Disconnect { identity: "other".into() });
        assert_eq!(rig.sender.transport.connected.len(), 2);
        rig.send(Command::Disconnect { identity: "lm".into() });
        assert!(rig.sender.transport.connected.is_empty() && rig.sender.lm.is_none());
    }

    #[test]
    fn a_slow_post_is_warned_of_once() {
        let mut sender = Rig::new().sender;
        assert!(!sender.check_post_time(Duration::from_millis(1), 1 << 20));
        assert!(sender.check_post_time(Duration::from_millis(500), 150 << 20));
        assert!(!sender.check_post_time(Duration::from_millis(500), 150 << 20));
    }
}
