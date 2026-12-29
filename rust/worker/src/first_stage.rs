//! The loop of a first-stage rank: the front end's input, the engine core's
//! tick, and the messages to the other ranks.
//!
//! Every TP rank of the stage runs its own core on the same input, so they
//! stay in lockstep; only the driver talks to the front end. A later stage's
//! rank follows the plans of the first stage's same rank (see
//! [`crate::later_stage`]).

use std::collections::VecDeque;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict};

use gllm_disagg::coordinator::{Budget, Events};
use gllm_disagg::lm::Claim;
use gllm_engine_core::plan::{BatchPlan, Collected};
use gllm_engine_core::sched::Runner;
use gllm_protocol::stage::{
    self, Command, DRAFT_PENALIZED, DRAFT_SAMPLED, DpStep, ReplicaStep, StageLogprobs, StageMessage, Step,
};
use gllm_protocol::{Control, Output};

use crate::disagg::DisaggControl;
use crate::engine::{EngineCore, PyRunner, finish, resolve};
use crate::intake::{Applied, Grammar, Input, Pending, Waiting};
use crate::link::{Pull, Push};
use crate::media::MediaPlacement;
use crate::ports::{IDLE_WAIT, PyPull, PyPush, bad_message, link_error, run_command};
use crate::record::Request;

/// How long the driver blocks for input while requests only wait for their
/// grammar to compile.
const COMPILE_WAIT: Duration = Duration::from_millis(1);
const STATS_PERIOD: Duration = Duration::from_secs(1);

/// What a collected step owes the requests that asked for logprobs.
struct Launched {
    step: u64,
    reqs: Vec<u32>,
    samples: Vec<bool>,
    logprobs: Vec<i32>,
    prompt_logprobs: Vec<i32>,
}

/// The first stage's side of the later ones.
struct Pipeline {
    stages: Vec<Push>,
    /// The last stage's logprobs, on the driver.
    logprobs: Option<Pull>,
    launched: VecDeque<Launched>,
}

impl Pipeline {
    fn send(&self, msg: &StageMessage) -> PyResult<()> {
        if self.stages.is_empty() {
            return Ok(());
        }
        let data = Bytes::from(stage::encode(msg));
        self.stages.iter().try_for_each(|s| s.send(vec![data.clone()])).map_err(link_error)
    }

    /// Add what the last stage reports of step `step` to its tokens.
    fn attach(&mut self, py: Python<'_>, step: u64, out: &mut Collected) -> PyResult<()> {
        let Some(launched) = self.launched.pop_front_if(|l| l.step == step) else { return Ok(()) };
        let Some(link) = &mut self.logprobs else { return Ok(()) };
        while !py.detach(|| link.wait(IDLE_WAIT)).map_err(link_error)? {
            py.check_signals()?;
        }
        let msg = link.take().map_err(link_error)?.expect("waited for");
        let mut got: StageLogprobs = stage::decode(&msg.concat()).map_err(bad_message)?;
        let n = launched.reqs.len();
        out.prompt = vec![None; n];
        for i in (0..n).filter(|&i| launched.samples[i]) {
            if launched.prompt_logprobs[i] >= 0 {
                out.prompt[i] = got.prompts.remove(&launched.reqs[i]);
            }
        }
        if !got.rows.is_empty() {
            out.logprobs = got.rows.into_iter().enumerate().map(|(i, (sampled, mut ids, mut top))| {
                let want = usize::try_from(launched.logprobs[i]).ok().filter(|_| launched.samples[i])?;
                ids.truncate(want);
                top.truncate(want);
                Some((sampled, ids, top))
            }).collect();
        }
        Ok(())
    }
}

/// The core's runner during a tick: the Python worker, with each step also
/// sent to the later stages.
struct StageRunner<'a, 'py> {
    inner: PyRunner<'a, 'py>,
    pipeline: &'a mut Pipeline,
    lockstep: bool,
    /// The last pipeline stage drafts for the rows that sample, after the step.
    drafts_ahead: bool,
    verify_width: i64,
    /// Requests whose slots the launched plans released.
    released: Vec<u64>,
    launched: bool,
}

impl StageRunner<'_, '_> {
    fn start(&mut self, plan: &BatchPlan) -> PyResult<()> {
        let obj = self.inner.obj;
        let py = obj.py();
        let (released, admitted, rows, encodes) = resolve(py, self.inner.records, plan, self.inner.encode_budget)?;
        self.released.extend(released.iter().map(|&(seq_id, _)| seq_id));
        self.launched = true;
        let dp = if self.lockstep {
            join(obj, replica_step(plan, self.drafts_ahead), false, self.verify_width)?.0
        } else {
            None
        };
        let data = plan.encode();
        let py_plan = PyBytes::new(py, &data);
        if !self.pipeline.stages.is_empty() {
            self.pipeline.send(&StageMessage::Step(Step {
                plan: data,
                released: plan.released.clone(),
                admitted: admitted.iter().map(|(slot, r)| (*slot, r.borrow(py).register())).collect(),
                rows: plan.req.clone(),
                dp: dp.clone(),
            }))?;
            let asked = |tops: &[i32]| tops.iter().any(|&n| n >= 0);
            if asked(&plan.logprobs) || asked(&plan.prompt_logprobs) {
                self.pipeline.launched.push_back(Launched {
                    step: plan.step,
                    reqs: plan.req.clone(),
                    samples: plan.samples.clone(),
                    logprobs: plan.logprobs.clone(),
                    prompt_logprobs: plan.prompt_logprobs.clone(),
                });
            }
        }
        obj.call_method1("launch", (py_plan, released, admitted, rows, encodes, dp)).map(|_| ())
    }
}

impl Runner for StageRunner<'_, '_> {
    fn launch(&mut self, plan: &BatchPlan) -> gllm_engine_core::Result<()> {
        let r = self.start(plan);
        self.inner.call(r, "launch")
    }

    fn collect(&mut self, step: u64) -> gllm_engine_core::Result<Collected> {
        let mut out = self.inner.collect(step)?;
        let r = self.pipeline.attach(self.inner.obj.py(), step, &mut out);
        self.inner.call(r, "collect").map(|()| out)
    }

    fn speculate(&mut self, seq_ids: &[u64], reqs: &[u32], ctx: &[usize]) -> gllm_engine_core::Result<bool> {
        self.inner.speculate(seq_ids, reqs, ctx)
    }

    fn can_chain(&mut self, seq_ids: &[u64], top_ks: &[i32]) -> gllm_engine_core::Result<bool> {
        self.inner.can_chain(seq_ids, top_ks)
    }
}

/// What the other DP replicas have to know of a plan. A verify step drafts for
/// its verify rows first. A pipeline drafts after each step (`ahead`), for at
/// most the rows that sample.
fn replica_step(plan: &BatchPlan, ahead: bool) -> ReplicaStep {
    let tokens = plan.qlen.iter().map(|&q| i64::from(q)).sum();
    let prefills = (plan.num_rows() - plan.num_decode) as i64;
    let leading = plan.num_decode as i64;
    let (decodes, verifies) = if plan.decode_width > 1 { (0, leading) } else { (leading, 0) };
    let (mut drafts, mut mode) = (0, 0);
    for i in (0..plan.num_rows()).filter(|&i| if ahead { plan.samples[i] } else { (i as i64) < verifies }) {
        drafts += 1;
        mode |= if plan.sampling[i].2 != 1 { DRAFT_SAMPLED } else { 0 };
        mode |= if f32::from_bits(plan.penalty[i]) != 1.0 { DRAFT_PENALIZED } else { 0 };
    }
    [tokens, decodes, verifies, prefills, drafts, mode]
}

/// Join the DP replicas' barrier, which every one of them does once per
/// iteration, with what this one runs: what each replica runs (`None`: no
/// replica has work), and whether all of them are idle.
fn join(runner: &Bound<'_, PyAny>, own: ReplicaStep, idle: bool, width: i64) -> PyResult<(Option<DpStep>, bool)> {
    let (steps, idle) = runner.call_method1("dp_join", (own, idle))?.extract()?;
    Ok((fill(steps, width), idle))
}

/// What the replicas run when `steps` have work, the others a filler of one
/// row; `None` when none has.
///
/// The filler is a verify row of `width` tokens (1 without speculation), the
/// only fixed-width row the graphs of verify and mixed steps take, or a
/// decode row if the others only decode.
fn fill(mut steps: DpStep, width: i64) -> Option<DpStep> {
    let busy: Vec<_> = steps.iter().filter(|step| step[0] > 0).collect();
    if busy.is_empty() {
        return None;
    }
    let verifies = width > 1 && busy.iter().any(|&&[_, _, verifies, prefills, ..]| verifies + prefills > 0);
    let filler = if verifies { [width, 0, 1, 0, 0, 0] } else { [1, 1, 0, 0, 0, 0] };
    steps.iter_mut().filter(|step| step[0] == 0).for_each(|step| *step = filler);
    Some(steps)
}

/// How far a request's grammar is; `None` without a constraint.
fn grammar(runner: &Bound<'_, PyAny>, record: &Py<Request>) -> PyResult<Option<Grammar>> {
    let py = runner.py();
    if record.borrow(py).req.structured.is_none() {
        return Ok(None);
    }
    let (done, error): (bool, Option<String>) = runner.call_method1("grammar", (record,))?.extract()?;
    Ok(Some(match error {
        Some(why) => Grammar::Refused(why),
        None if done => Grammar::Ready,
        None => Grammar::Compiling,
    }))
}

/// The front end's messages of one iteration, decoded and merged.
#[derive(Default)]
struct Decoded {
    requests: Vec<(u64, Py<Request>)>,
    aborts: Vec<u64>,
    control: Option<Control>,
    log: Option<bool>,
}

/// `media` holds arena bytes the driver sent along, if any.
fn decode(runner: &Bound<'_, PyAny>, frames: &[Bytes], media: &[(usize, Bytes)]) -> PyResult<Decoded> {
    let py = runner.py();
    // Writable copies, like the arena the front end's tensors view.
    let arena = (!media.is_empty())
        .then(|| {
            let d = PyDict::new(py);
            media.iter().try_for_each(|(at, data)| d.set_item(at, PyByteArray::new(py, data)))?;
            PyResult::Ok(d)
        })
        .transpose()?;
    let mut out = Decoded::default();
    for frame in frames {
        let msg = gllm_protocol::Input::decode(frame).map_err(bad_message)?;
        for req in msg.requests {
            let (seq_id, prepare) = (req.seq_id, req.structured.is_some() || req.media.is_some());
            let record = Py::new(py, Request::new(py, req))?;
            if prepare {
                runner.call_method1("prepare", (&record, &arena))?;
            }
            out.requests.push((seq_id, record));
        }
        out.aborts.extend(msg.aborts);
        out.control = msg.control.or(out.control);
        out.log = msg.log.or(out.log);
    }
    Ok(out)
}

/// The command a control message asks for, spelled out so that every rank
/// runs the same one.
fn command(runner: &Bound<'_, PyAny>, control: Control) -> PyResult<Option<Command>> {
    let tags = control.tags.unwrap_or_default();
    Ok(match control.cmd.as_str() {
        "sleep" => Some(Command::Sleep(tags)),
        "wake_up" => Some(Command::WakeUp(tags)),
        "start_profile" => {
            let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs());
            let dir: String = runner.getattr("profile_output_dir")?.extract()?;
            Some(Command::StartProfile(format!("{}/trace_session_{now}", dir.trim_end_matches('/'))))
        }
        "stop_profile" => Some(Command::StopProfile),
        other => {
            tracing::warn!("ignoring unknown control command {other:?}");
            None
        }
    })
}

/// A first-stage rank's loop. Its `runner` is the Python worker, the core's
/// runner (see [`PyRunner`]) that also answers:
///
/// * `prepare(record, arena)`: give a decoded request its output constraint
///   and media inputs; `grammar(record) -> (done, error)`: compile it;
/// * `release([(request id, slot or None)])`: forget requests;
/// * `run_state_ops(ops)`, `mm_zero_slots(slots)`: run now what a plan would
///   run before its forward;
/// * `profile(directory or None)`, `memory(name, tags)`: run a command;
///   `settle()` waits for every launched step first;
/// * `dp_join(step, idle)`, `filler(dp)`: the barrier of a DP replica in
///   lockstep, which returns every replica's step and whether all are idle,
///   and its step when only others have work;
/// * `media_bytes(records)`: media-arena bytes for peers on other nodes;
/// * `log_stats()`.
#[pyclass(module = "gllm._worker", unsendable)]
pub struct FirstStage {
    core: Py<EngineCore>,
    /// The front end's messages and the answers to them, on the driver.
    requests: Option<Pull>,
    output: Option<Push>,
    /// The driver's TP peers; a peer's link from its driver.
    peers: Vec<Push>,
    driver: Option<Pull>,
    pipeline: Pipeline,
    waiting: Waiting<Py<Request>>,
    /// A sleep or wake command, until no work is in flight.
    memory: Option<Command>,
    /// Peers sit on other nodes, which cannot map the media arena.
    cross_node: bool,
    /// This is one of several DP replicas that run every forward together.
    lockstep: bool,
    /// Every such replica was idle at the last barrier.
    all_idle: bool,
    /// Encoder disaggregation: whether media come from encoder services,
    /// the control plane (on the driver), and the requests it holds.
    disagg: bool,
    lm: Option<Py<DisaggControl>>,
    pending: Pending<Py<Request>>,
    log: bool,
    logged: Instant,
}

impl FirstStage {
    fn answer(&self, out: &Output) -> PyResult<()> {
        match &self.output {
            Some(link) => link.send(vec![out.encode().into()]).map_err(link_error),
            None => Ok(()),
        }
    }

    /// Answer requests the core never saw with an error.
    fn refuse<'a>(&self, errors: impl IntoIterator<Item = (u64, &'a str, String)>) -> PyResult<()> {
        let mut out = Output::default();
        for (seq_id, code, message) in errors {
            out.finished.push(seq_id);
            out.error_codes.insert(seq_id, code.to_owned());
            out.errors.insert(seq_id, message);
        }
        if out.finished.is_empty() { Ok(()) } else { self.answer(&out) }
    }

    fn core_is_empty(&self, py: Python<'_>) -> bool {
        self.core.borrow(py).is_empty()
    }

    /// Whether only the front end's input or a grammar can bring work. The
    /// control plane polls its encoders every iteration, so it never blocks.
    fn no_steps(&self, py: Python<'_>) -> bool {
        self.lm.is_none() && (self.memory.is_none() || !self.waiting.is_empty()) && self.core_is_empty(py)
    }

    /// Block for input when nothing else can bring work. Only the driver
    /// decides: its peers wait for its message meanwhile. DP replicas
    /// in lockstep block only once the last barrier found all of them idle;
    /// the front end then wakes every replica.
    fn wait_for_work(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.requests.is_none() || !self.no_steps(py) {
            return Ok(());
        }
        let wait = match (self.waiting.is_empty(), self.lockstep) {
            (true, false) => IDLE_WAIT,
            (true, true) if self.all_idle => IDLE_WAIT,
            (false, false) => COMPILE_WAIT,
            _ => return Ok(()),
        };
        let link = self.requests.as_mut().expect("the driver");
        py.detach(|| link.wait(wait)).map_err(link_error).map(|_| ())
    }

    /// Run a pending sleep or wake once nothing is in flight.
    fn run_memory(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.memory.is_none() || !self.waiting.is_empty() || !self.core_is_empty(py) {
            return Ok(());
        }
        let command = self.memory.take().expect("pending");
        runner.call_method0("settle")?;
        self.pipeline.send(&StageMessage::Command(command.clone()))?;
        let ack = run_command(runner, &command)?;
        if self.output.is_none() {
            return Ok(());
        }
        let ack = serde_json::from_str(&ack.unwrap_or_default()).map_err(|e| bad_message(format!("memory command: {e}")))?;
        self.answer(&Output { control_ack: Some(ack), ..Default::default() })
    }

    /// This iteration's input, the same on every TP rank.
    fn receive(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>) -> PyResult<(Input, Decoded)> {
        if let Some(link) = &mut self.driver {
            while !py.detach(|| link.wait(IDLE_WAIT)).map_err(link_error)? {
                py.check_signals()?;
            }
            let msg = link.take().map_err(link_error)?.expect("waited for");
            let input = Input::unpack(msg).map_err(bad_message)?;
            let decoded = decode(runner, &input.frames, &input.media)?;
            return Ok((input, decoded));
        }
        let mut input = Input::default();
        while let Some(parts) = self.requests.as_mut().expect("the driver").take().map_err(link_error)? {
            input.frames.push(match <[Bytes; 1]>::try_from(parts) {
                Ok([frame]) => frame,
                Err(parts) => parts.concat().into(),
            });
        }
        let mut decoded = decode(runner, &input.frames, &[])?;
        let d = &mut input.decisions;
        d.log = decoded.log;
        d.command = decoded.control.take().map(|c| command(runner, c)).transpose()?.flatten();
        let (errors, slow) =
            self.waiting.decide(Instant::now(), &decoded.requests, |r| grammar(runner, r), &mut input.decisions)?;
        for seq_id in slow {
            tracing::warn!("Request {seq_id} still waits for its grammar to compile");
        }
        self.refuse(errors.into_iter().map(|(seq_id, why)| (seq_id, "invalid_request", why)))?;
        if let Some(lm) = &self.lm {
            let media_slots = self.core.borrow(py).media_slots();
            let mut events = lm.borrow_mut(py).poll(py, media_slots)?;
            // A request its client aborted meanwhile needs no answer.
            let refusals = std::mem::take(&mut events.refusals);
            let known = refusals.into_iter().filter(|(seq_id, _)| self.pending.contains_key(seq_id));
            self.refuse(known.map(|(seq_id, why)| (seq_id, why.code, why.message)))?;
            input.decisions.events = (!events.is_empty()).then_some(events);
        }
        if !self.peers.is_empty() {
            let shows_media = decoded.requests.iter().any(|(_, r)| r.borrow(py).req.media.is_some());
            if self.cross_node && shows_media {
                let records: Vec<_> = decoded.requests.iter().map(|(_, r)| r).collect();
                let ranges: Vec<(usize, Vec<u8>)> = runner.call_method1("media_bytes", (records,))?.extract()?;
                input.media = ranges.into_iter().map(|(at, data)| (at, data.into())).collect();
            }
            let msg = input.pack();
            self.peers.iter().try_for_each(|p| p.send(msg.clone())).map_err(link_error)?;
        }
        Ok((input, decoded))
    }

    /// Apply one iteration's input, alike on every TP rank.
    fn apply(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>, input: Input, new: Decoded) -> PyResult<()> {
        let decisions = input.decisions;
        let Decoded { requests, mut aborts, .. } = new;
        for (seq_id, record) in &requests {
            if decisions.refused.contains(seq_id) {
                continue;
            }
            if self.pipeline.stages.is_empty() && self.driver.is_some() {
                // This rank samples too: its own copy, started now.
                grammar(runner, record)?;
            }
            let r = record.borrow(py);
            if let Some(s) = r.req.structured.as_ref().filter(|_| decisions.held.contains(seq_id)) {
                self.pipeline.send(&StageMessage::CompileGrammar {
                    schema: s.schema.clone(),
                    tag: s.tag.clone(),
                    stop_tokens: r.req.finish_tokens.clone(),
                })?;
            }
        }
        let Applied { admitted, aborted } = self.waiting.apply(Instant::now(), &decisions, requests, &mut aborts);
        if !aborted.is_empty() {
            self.answer(&Output { finished: aborted, ..Default::default() })?;
        }
        for record in admitted {
            self.admit(py, record)?;
        }
        if let Some(events) = decisions.events {
            self.apply_events(py, runner, events)?;
        }
        if !aborts.is_empty() {
            for seq_id in &aborts {
                self.pending.remove(seq_id);
            }
            if let Some(lm) = &self.lm {
                lm.borrow_mut(py).lm.abort(&aborts);
            }
            self.core.borrow_mut(py).add_aborts(aborts);
        }
        self.log = decisions.log.unwrap_or(self.log);
        match decisions.command {
            // Must not race the steps in flight.
            Some(command @ (Command::Sleep(_) | Command::WakeUp(_))) => self.memory = Some(command),
            Some(command) => {
                run_command(runner, &command)?;
                self.pipeline.send(&StageMessage::Command(command))?;
            }
            None => {}
        }
        Ok(())
    }

    /// Hand a request to the core, or one whose media an encoder service
    /// prepares to the control plane, which admits it once they are known.
    fn admit(&mut self, py: Python<'_>, record: Py<Request>) -> PyResult<()> {
        let mut r = record.borrow_mut(py);
        let seq_id = r.req.seq_id;
        if self.disagg && let Some(items) = r.req.disagg_items.as_mut().filter(|items| !items.is_empty()) {
            // The control plane holds the raw references from here on.
            let items = items
                .iter_mut()
                .map(|m| (m.modality.clone(), std::mem::take(&mut m.reference).unwrap_or_default()))
                .collect();
            if let Some(lm) = &self.lm {
                let budget = Budget {
                    max_len: r.req.model_max_length,
                    requested: r.req.requested_output_len.filter(|&n| n > 0),
                };
                let tokens = r.req.token_ids.iter().map(|&t| i64::from(t)).collect();
                lm.borrow_mut(py).lm.submit(seq_id, tokens, items, budget);
            }
            drop(r);
            self.pending.insert(seq_id, record);
            return Ok(());
        }
        let mut core = self.core.borrow_mut(py);
        let placement = MediaPlacement::of(&r.req, core.core.mm_rows()).map_err(bad_message)?;
        drop(r);
        core.admit(py, record, placement)
    }

    fn apply_events(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>, events: Events) -> PyResult<()> {
        if !events.allocs.is_empty() {
            let claims = self.claim(py, runner, &events)?;
            if let Some(lm) = &self.lm {
                lm.borrow_mut(py).lm.claimed(&events.allocs, claims);
            }
        }
        for seq_id in &events.dropped {
            self.pending.remove(seq_id);
        }
        for admit in events.admits {
            let Some(record) = self.pending.remove(&admit.seq_id) else {
                return Err(bad_message(format!("admission of unknown request {}", admit.seq_id)));
            };
            let ids = |ids: Vec<i64>| ids.into_iter().map(|t| t as u32).collect();
            {
                let mut r = record.borrow_mut(py);
                r.set_prompt(ids(admit.token_ids));
                r.req.hash_token_ids = Some(ids(admit.hash_token_ids));
                r.req.output_len = admit.output_len;
            }
            let (pos, item, row) = admit.placeholders;
            let mrope = admit.mrope;
            let placement = MediaPlacement {
                items: admit.items.into_iter().map(|(key, rows, start, end)| (key, rows as usize, start, end)).collect(),
                placeholders: (
                    pos.into_iter().map(|p| p as u32).collect(),
                    item,
                    row.into_iter().map(|r| r as u32).collect(),
                ),
                mrope_delta: mrope.as_ref().map_or(0, |m| m.delta),
                segments: mrope.map_or_else(Vec::new, |m| m.table),
                remote_spans: admit.spans,
            };
            self.core.borrow_mut(py).admit(py, record, placement)?;
        }
        let mut core = self.core.borrow_mut(py);
        for (seq_id, item, _, end, done) in events.emb_ready {
            core.media_landed(seq_id, item as usize, end as usize, done);
        }
        if !events.aborts.is_empty() {
            core.add_aborts(events.aborts);
        }
        // After the admissions, which hand the requests their claimed slots.
        events.unpins.into_iter().try_for_each(|(seq_id, item, ok)| core.unpin(seq_id, item, ok))
    }

    /// Claim media slots for the items the control plane named, in order;
    /// once one fails the rest are skipped, so large items are not starved.
    fn claim(&self, py: Python<'_>, runner: &Bound<'_, PyAny>, events: &Events) -> PyResult<Vec<Claim>> {
        let mut claims: Vec<Claim> = Vec::with_capacity(events.allocs.len());
        for &(seq_id, item, key, count) in &events.allocs {
            let got = match claims.last() {
                Some(None) => None,
                _ => self.core.borrow_mut(py).claim_media(seq_id, item, key, count)?,
            };
            claims.push(match got {
                None => None,
                Some((cached, slots, zero, ops)) => {
                    // What the next plan would run before its forward may
                    // cover the slots: run it before the encoder may write.
                    if !zero.is_empty() {
                        runner.call_method1("mm_zero_slots", (zero,))?;
                    }
                    if !ops.is_empty() {
                        runner.call_method1("run_state_ops", (ops,))?;
                    }
                    Some((cached, slots.into_iter().map(u64::from).collect()))
                }
            });
        }
        Ok(claims)
    }

    /// Run the core once; whether it launched a step.
    fn tick(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>) -> PyResult<bool> {
        let mut core = self.core.borrow_mut(py);
        let EngineCore { core, records, encode_budget, .. } = &mut *core;
        let (drafts_ahead, verify_width) = (core.config().drafts_ahead(), core.config().verify_width() as i64);
        let mut rn = StageRunner {
            inner: PyRunner { obj: runner, records, encode_budget: *encode_budget, failure: None },
            pipeline: &mut self.pipeline,
            lockstep: self.lockstep,
            drafts_ahead,
            verify_width,
            released: Vec::new(),
            launched: false,
        };
        let result = core.tick(&mut rn);
        let StageRunner { inner, released, launched, .. } = rn;
        finish(result, inner.failure)?;
        self.forget(py, &released);
        Ok(launched)
    }

    /// Requests left the core: drop what the control plane kept for them.
    fn forget(&self, py: Python<'_>, seq_ids: &[u64]) {
        if let Some(lm) = &self.lm {
            let mut lm = lm.borrow_mut(py);
            seq_ids.iter().for_each(|&seq_id| lm.lm.forget(seq_id));
        }
    }

    /// Hand out what the tick left: releases between plans, the front end's
    /// messages and the statistics.
    fn publish(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        let (released, outputs, dropped) = {
            let mut core = self.core.borrow_mut(py);
            (core.take_released(py)?, core.core.take_outputs(), core.take_dropped(py))
        };
        let mut gone: Vec<(u64, Option<u32>)> = released.iter().map(|&(seq_id, slot)| (seq_id, Some(slot))).collect();
        if !released.is_empty() {
            let seq_ids: Vec<u64> = released.into_iter().map(|(seq_id, _)| seq_id).collect();
            self.forget(py, &seq_ids);
            // A plan's own releases reach the later stages with it.
            self.pipeline.send(&StageMessage::Released(seq_ids))?;
        }
        // Requests no plan admitted; the later stages never heard of them.
        gone.extend(dropped.into_iter().map(|seq_id| (seq_id, None)));
        if !gone.is_empty() {
            runner.call_method1("release", (gone,))?;
        }
        // One message per collected step, with one entry per request: the
        // front end retires a finished request at its first entry.
        outputs.iter().try_for_each(|out| self.answer(out))?;
        if self.log && self.output.is_some() && self.logged.elapsed() > STATS_PERIOD {
            self.logged = Instant::now();
            runner.call_method0("log_stats")?;
        }
        Ok(())
    }
}

#[pymethods]
impl FirstStage {
    /// The driver has `requests` and `output`; a TP peer has `driver`.
    #[new]
    #[pyo3(signature = (core, *, requests=None, output=None, peers=Vec::new(), driver=None, stages=Vec::new(),
        logprobs=None, cross_node=false, lockstep=false, disagg=false, control_plane=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        core: Py<EngineCore>,
        requests: Option<&PyPull>,
        output: Option<&PyPush>,
        peers: Vec<PyRef<'_, PyPush>>,
        driver: Option<&PyPull>,
        stages: Vec<PyRef<'_, PyPush>>,
        logprobs: Option<&PyPull>,
        cross_node: bool,
        lockstep: bool,
        disagg: bool,
        control_plane: Option<Py<DisaggControl>>,
    ) -> PyResult<Self> {
        if requests.is_some() != output.is_some() || requests.is_some() == driver.is_some() {
            return Err(bad_message("a rank either drives its TP group or follows its driver".into()));
        }
        let pushes = |links: Vec<PyRef<'_, PyPush>>| links.iter().map(|l| l.take()).collect::<PyResult<Vec<_>>>();
        Ok(Self {
            core,
            requests: requests.map(PyPull::take).transpose()?,
            output: output.map(PyPush::take).transpose()?,
            peers: pushes(peers)?,
            driver: driver.map(PyPull::take).transpose()?,
            pipeline: Pipeline {
                stages: pushes(stages)?,
                logprobs: logprobs.map(PyPull::take).transpose()?,
                launched: VecDeque::new(),
            },
            waiting: Waiting::default(),
            memory: None,
            cross_node,
            lockstep,
            all_idle: false,
            disagg,
            lm: control_plane,
            pending: Pending::new(),
            log: true,
            logged: Instant::now(),
        })
    }

    /// One iteration.
    fn step(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        self.wait_for_work(py)?;
        self.run_memory(py, runner)?;
        let (input, decoded) = self.receive(py, runner)?;
        if !input.is_empty() {
            self.apply(py, runner, input, decoded)?;
        }
        let launched = self.tick(py, runner)?;
        if self.disagg {
            // Items a recompute needs that the core no longer caches: every
            // rank's core wants the same.
            let wants = self.core.borrow_mut(py).take_media_wants();
            if let Some(lm) = self.lm.as_ref().filter(|_| !wants.is_empty()) {
                lm.borrow_mut(py).lm.refetch(&wants);
            }
        }
        if self.lockstep && !launched {
            // The replicas' MoE layers run collectives together: join the
            // barrier, and a filler step if any other replica has work.
            let idle = self.waiting.is_empty() && self.no_steps(py);
            let width = self.core.borrow(py).core.config().verify_width() as i64;
            let (step, all_idle) = join(runner, ReplicaStep::default(), idle, width)?;
            self.all_idle = all_idle;
            if let Some(step) = step {
                self.pipeline.send(&StageMessage::Filler(step.clone()))?;
                runner.call_method1("filler", (step,))?;
            }
        }
        self.publish(py, runner)
    }

    /// Iterate until a step raises.
    fn run(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        loop {
            self.step(py, runner)?;
            py.check_signals()?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row of `qlen` tokens with a top-k and a penalty; whether it samples.
    fn plan(num_decode: usize, width: usize, rows: &[(u32, i32, f32, bool)]) -> BatchPlan {
        BatchPlan {
            num_decode,
            decode_width: width,
            req: (0..rows.len() as u32).collect(),
            qlen: rows.iter().map(|r| r.0).collect(),
            sampling: rows.iter().map(|r| (0, 0, r.1)).collect(),
            penalty: rows.iter().map(|r| r.2.to_bits()).collect(),
            samples: rows.iter().map(|r| r.3).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn a_step_names_the_rows_it_drafts_for() {
        let verify = plan(2, 4, &[(4, 1, 1.0, true), (4, 20, 1.0, true), (9, 1, 1.5, true), (7, 5, 1.0, false)]);
        // Before the forward: the verify rows alone.
        assert_eq!(replica_step(&verify, false), [24, 0, 2, 2, 2, DRAFT_SAMPLED]);
        // After it: every row that samples.
        assert_eq!(replica_step(&verify, true), [24, 0, 2, 2, 3, DRAFT_SAMPLED | DRAFT_PENALIZED]);
        let plain = plan(1, 1, &[(1, 1, 1.0, true), (5, 1, 1.0, false)]);
        assert_eq!(replica_step(&plain, false), [6, 1, 0, 1, 0, 0]);
        assert_eq!(replica_step(&plain, true), [6, 1, 0, 1, 1, 0]);
    }

    #[test]
    fn an_idle_replica_runs_a_row_the_others_graphs_take() {
        const IDLE: ReplicaStep = [0; 6];
        const DECODE: ReplicaStep = [1, 1, 0, 0, 0, 0];
        let (decodes, verifies, prompt) = ([3, 3, 0, 0, 0, 0], [8, 0, 2, 0, 2, 0], [20, 0, 0, 1, 0, 0]);
        assert_eq!(fill(vec![IDLE, IDLE], 4), None);
        assert_eq!(fill(vec![IDLE, decodes], 4), Some(vec![DECODE, decodes]));
        assert_eq!(fill(vec![verifies, IDLE], 4), Some(vec![verifies, [4, 0, 1, 0, 0, 0]]));
        assert_eq!(fill(vec![prompt, IDLE, decodes], 4), Some(vec![prompt, [4, 0, 1, 0, 0, 0], decodes]));
        // Without speculation every filler decodes.
        assert_eq!(fill(vec![prompt, IDLE], 1), Some(vec![prompt, DECODE]));
    }
}
