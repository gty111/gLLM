//! Admission, chunked prefill, decode, speculation, preemption and
//! retirement.
//!
//! Decisions reproduce, step for step, the Python scheduler this core
//! replaced; the replay tests hold its recorded traces.

use std::collections::{BTreeSet, HashMap, VecDeque};

use gllm_protocol::Output;

use crate::config::Config;
use crate::kv::KvCache;
use crate::mm_rows::MmRowsConfig;
use crate::plan::{BatchPlan, Collected};
use crate::request::Request;
use crate::Result;

mod batch;
mod cancel;
mod check;
mod collect;
pub mod handoff;
mod launch;
mod pipeline;
mod preempt;
mod requests;
mod reserve;
mod spec;

use handoff::PdPhase;
pub use spec::SpecAccept;

/// One row of a scheduled step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    pub req: u32,
    pub seq_id: u64,
    /// Cached tokens before this step when it was scheduled.
    pub ctx: usize,
    /// Query tokens this step.
    pub qlen: usize,
    /// A prefill chunk that does not finish the prompt. Its progress is
    /// applied when it is scheduled so the next chunk can follow at once.
    pub chunk: bool,
    /// Scheduled as a decode row.
    pub decode: bool,
}

/// A scheduled step waiting for launch.
#[derive(Debug, Clone)]
struct Batch {
    rows: Vec<Row>,
    /// Query tokens reserved in the page tables for each decode row.
    width: usize,
    /// Fill the remaining token and row budget when this batch reaches launch.
    prefill_pending: bool,
}

/// Output slots reserved at launch, filled at completion.
#[derive(Debug, Clone, Copy)]
struct Deferred {
    idx: usize,
    req: u32,
    seq_id: u64,
    /// Request length before the slots.
    pos: usize,
    /// Slots reserved: 1, or the verify window of a speculative row.
    width: usize,
    /// `Request::launches` when this row launched.
    launches: u64,
}

#[derive(Debug)]
struct Launched {
    step: u64,
    rows: Vec<Row>,
    deferred: Vec<Deferred>,
    /// Retired requests whose pages a step launched before their retirement
    /// may still read; released when this step completes.
    release_after: Vec<u32>,
    snapshots: Vec<(u32, u32)>,
    /// A speculative step's requests whose state the device keeps for a
    /// chained successor, in the device's order: the verify rows, then the
    /// prefill rows that sample their first token.
    cohort: Vec<u32>,
}

/// Executes plans. Calls come from the thread that ticks the core.
pub trait Runner {
    /// Enqueue a step. Steps execute in launch order.
    fn launch(&mut self, plan: &BatchPlan) -> Result<()>;
    /// Output of the oldest uncollected step, waiting for it if needed: per
    /// row the committed tokens (empty for a row that samples nothing) and
    /// any logprobs the row's request asked for.
    fn collect(&mut self, step: u64) -> Result<Collected>;
    /// Whether the decode rows `seq_ids`, in request slots `reqs` with
    /// `ctx` cached tokens each, speculate this step. Asked only when the
    /// core reserved the verify window for them.
    fn speculate(&mut self, seq_ids: &[u64], reqs: &[u32], ctx: &[usize]) -> Result<bool>;
    /// Whether the speculative step for decode rows `seq_ids`, of resolved
    /// top-k `top_ks` (1 for greedy rows), can continue the one in flight
    /// on the device; otherwise the core collects it first.
    fn can_chain(&mut self, seq_ids: &[u64], top_ks: &[i32]) -> Result<bool>;
}

/// Where a retired request's pages go.
enum Release<'a> {
    Now,
    /// After the next launched step completes.
    NextLaunch,
    /// After the given launched step completes.
    Into(&'a mut Vec<u32>),
}

pub struct Core {
    cfg: Config,
    /// The request a prefill/decode handoff dedicates this core to.
    pd: Option<(u32, PdPhase)>,
    pub kv: KvCache,
    reqs: Vec<Option<Request>>,
    free_slots: Vec<u32>,
    /// Repetition-penalty pool rows: returned rows, and how many were ever
    /// handed out (row 0 is the runner's no-penalty row).
    free_penalty_rows: Vec<u32>,
    penalty_rows: u32,
    by_seq: HashMap<u64, u32>,
    /// Unowned device page-table rows, highest first.
    free_rows: Vec<u32>,
    /// Per row: the request slot holding it and the last step that used it.
    row_owner: Vec<Option<u32>>,
    row_used: Vec<u64>,

    prefill: VecDeque<u32>,
    decode: VecDeque<u32>,
    /// Scheduled but not launched. With overlap this is the prefetched step.
    running: VecDeque<Batch>,

    new_token_ratio: f64,
    min_reserve_pages: usize,
    decode_jitter: usize,
    abort_ids: BTreeSet<u64>,
    pending_errors: Vec<(u64, String)>,
    blocked: Vec<u32>,
    recovery_ids: BTreeSet<u64>,
    pub num_preempted: usize,
    /// Speculative steps launched, times a plain step had to wait for the
    /// speculative step in flight, and the microseconds spent collecting it.
    pub spec_stats: (u64, u64, u64),
    /// Draft acceptance since the last `take_spec_accept`.
    pub spec_accept: SpecAccept,
    barrier_epoch: u64,
    follower_frees: Vec<u64>,

    /// Launched one-token steps, oldest first.
    in_flight: VecDeque<Launched>,
    /// Launched speculative steps, oldest first; every step of a pipeline
    /// that speculates. Never both kinds at once.
    spec_flight: VecDeque<Launched>,
    pending_frees: Vec<u32>,
    next_step: u64,
    released: Vec<u32>,
    /// Requests forgotten without ever being admitted to the runner (no
    /// plan named their slot), until the runner takes them.
    dropped: Vec<u64>,
    /// Snapshots written by the step being launched: `(page, block)`.
    captures: Vec<(u32, u32)>,
    outbox: Vec<Output>,
    /// Set for a multimodal model: plans then carry what each prefill row
    /// embeds (see [`BatchPlan::mm`]).
    mm_rows: Option<MmRowsConfig>,
}

impl Core {
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn new(cfg: Config) -> Result<Self> {
        let kv = KvCache::new(&cfg)?;
        let table_rows = cfg.table_rows;
        let free_rows = (0..table_rows as u32).rev().collect();
        Ok(Self {
            new_token_ratio: cfg.init_new_token_ratio,
            min_reserve_pages: cfg.pp_size.max(1),
            cfg,
            pd: None,
            kv,
            reqs: Vec::new(),
            free_slots: Vec::new(),
            free_penalty_rows: Vec::new(),
            penalty_rows: 0,
            by_seq: HashMap::new(),
            free_rows,
            row_owner: vec![None; table_rows],
            row_used: vec![0; table_rows],
            prefill: VecDeque::new(),
            decode: VecDeque::new(),
            running: VecDeque::new(),
            decode_jitter: 0,
            abort_ids: BTreeSet::new(),
            pending_errors: Vec::new(),
            blocked: Vec::new(),
            recovery_ids: BTreeSet::new(),
            num_preempted: 0,
            spec_stats: (0, 0, 0),
            spec_accept: SpecAccept::default(),
            barrier_epoch: 0,
            follower_frees: Vec::new(),
            in_flight: VecDeque::new(),
            spec_flight: VecDeque::new(),
            pending_frees: Vec::new(),
            next_step: 0,
            released: Vec::new(),
            dropped: Vec::new(),
            captures: Vec::new(),
            outbox: Vec::new(),
            mm_rows: None,
        })
    }

    /// One iteration: apply aborts, launch the prefetched step, collect the
    /// steps beyond the collect lag, and schedule the next step.
    pub fn tick(&mut self, rn: &mut dyn Runner) -> Result<()> {
        self.check_aborts(rn)?;
        if self.cfg.drafts_ahead() {
            return self.tick_pipeline(rn);
        }
        if self.running.is_empty() {
            self.build(rn)?;
        }
        self.finalize_prefetched()?;
        let mut spec = self.plan_spec(rn)?;
        if !self.spec_flight.is_empty() && spec.is_none() {
            // Leaving speculation: one-token inputs are host-derived, so the
            // in-flight window must land first.
            let start = std::time::Instant::now();
            self.drain_spec(rn)?;
            self.spec_stats.1 += 1;
            self.spec_stats.2 += start.elapsed().as_micros() as u64;
            self.refresh_prefetched();
            if self.running.is_empty() {
                return self.build(rn);
            }
            spec = self.plan_spec(rn)?;
        }
        if let Some(ids) = spec {
            return self.run_spec(&ids, rn);
        }
        match self.running.pop_front() {
            Some(batch) => {
                self.launch(batch, rn)?;
                while self.in_flight.len() > self.cfg.collect_lag {
                    self.collect(rn)?;
                }
            }
            None => self.drain(rn)?,
        }
        self.build(rn)
    }
}
