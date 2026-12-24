//! The loop of a later pipeline stage's rank: it follows the plans of the
//! first stage's same rank.

use std::collections::BTreeMap;
use std::time::Duration;

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use gllm_protocol::stage::{self, DpStep, StageLogprobs, StageMessage, Step};
use gllm_protocol::{LogprobRow, PromptLogprob};

use crate::link::{Pull, Push};
use crate::ports::{IDLE_WAIT, PyPull, PyPush, bad_message, link_error, run_command};
use crate::record::{Records, Request};

/// What `runner.follow` reports of a step that asked for logprobs.
type StepLogprobs = (Vec<LogprobRow>, BTreeMap<u32, Vec<PromptLogprob>>);

/// A later stage's loop. Its `runner` is the Python worker:
///
/// * `prepare(record, None)` compiles nothing yet, but gives a constrained
///   request its `structured_output`; `grammar(record)` starts compiling it;
/// * `follow(plan, released, admitted, rows, dp)` launches a step and returns
///   its logprobs when rows asked for any and this rank reports them;
/// * `filler(counts, padded)` launches an idle DP replica's step;
/// * `release([(request id, slot or None)])` forgets requests;
/// * `settle()` waits for every launched step;
/// * `profile(directory or None)` and `memory(name, tags)` run commands.
#[pyclass(module = "gllm._worker", unsendable)]
pub struct LaterStage {
    records: Records,
    messages: Pull,
    /// To the first stage, on the rank that reports logprobs.
    logprobs: Option<Push>,
    /// This stage samples.
    last: bool,
    /// Launched steps may be unsettled.
    busy: bool,
}

impl LaterStage {
    fn admit(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>, step: &mut Step) -> PyResult<Vec<(u32, Py<Request>)>> {
        std::mem::take(&mut step.admitted)
            .into_iter()
            .map(|(slot, register)| {
                let seq_id = register.seq_id;
                let constrained = register.structured.is_some();
                let record = Py::new(py, Request::from_register(py, register))?;
                if constrained {
                    runner.call_method1("prepare", (&record, py.None()))?;
                    if self.last {
                        runner.call_method1("grammar", (&record,))?;
                    }
                }
                self.records.insert(seq_id, record);
                Ok((slot, self.records.admit(py, slot, seq_id)?))
            })
            .collect()
    }

    fn follow(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>, mut step: Step) -> PyResult<()> {
        let released = step
            .released
            .iter()
            .map(|&slot| Ok((self.records.release(py, slot)?, slot)))
            .collect::<PyResult<Vec<_>>>()?;
        let admitted = self.admit(py, runner, &mut step)?;
        let rows = step.rows.iter().map(|&slot| self.records.at(py, slot)).collect::<PyResult<Vec<_>>>()?;
        let dp = step.dp.map(|d| (d.counts, d.padded));
        let plan = PyBytes::new(py, &step.plan);
        let reported: Option<StepLogprobs> =
            runner.call_method1("follow", (plan, released, admitted, rows, dp))?.extract()?;
        self.busy = true;
        if let (Some((rows, prompts)), Some(link)) = (reported, &self.logprobs) {
            link.send(vec![stage::encode(&StageLogprobs { rows, prompts }).into()]).map_err(link_error)?;
        }
        Ok(())
    }

    fn settle(&mut self, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.busy {
            runner.call_method0("settle")?;
            self.busy = false;
        }
        Ok(())
    }

    /// Wait up to `wait` for the first stage's next message.
    fn receive(&mut self, py: Python<'_>, wait: Duration) -> PyResult<Option<StageMessage>> {
        let messages = &mut self.messages;
        if !wait.is_zero() {
            py.detach(|| messages.wait(wait)).map_err(link_error)?;
        }
        let msg = messages.take().map_err(link_error)?;
        msg.map(|parts| stage::decode(&parts.concat()).map_err(bad_message)).transpose()
    }
}

#[pymethods]
impl LaterStage {
    /// `messages` come from the first stage; `last` when this stage samples.
    #[new]
    #[pyo3(signature = (messages, *, logprobs=None, last=false))]
    fn new(messages: &PyPull, logprobs: Option<&PyPush>, last: bool) -> PyResult<Self> {
        Ok(Self {
            records: Records::default(),
            messages: messages.take()?,
            logprobs: logprobs.map(PyPush::take).transpose()?,
            last,
            busy: false,
        })
    }

    /// Requests this stage holds a record of.
    fn num_records(&self) -> usize {
        self.records.len()
    }

    /// One iteration: act on the next message of the first stage.
    fn step(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        let wait = if self.busy { Duration::ZERO } else { IDLE_WAIT };
        let Some(msg) = self.receive(py, wait)? else {
            // Nothing to launch: let the copies of earlier steps finish.
            return self.settle(runner);
        };
        match msg {
            StageMessage::Step(step) => self.follow(py, runner, step),
            StageMessage::Filler(DpStep { counts, padded }) => {
                runner.call_method1("filler", (counts, padded))?;
                self.busy = true;
                Ok(())
            }
            StageMessage::Released(seq_ids) => {
                let gone: Vec<_> = seq_ids.into_iter().map(|s| (s, self.records.forget(py, s))).collect();
                runner.call_method1("release", (gone,)).map(|_| ())
            }
            StageMessage::Command(command) => {
                // Sleep and wake come once the first stage is idle.
                self.settle(runner)?;
                run_command(runner, &command).map(|_| ())
            }
            StageMessage::CompileGrammar { schema, tag, stop_tokens } => {
                if self.last {
                    runner.call_method1("compile_grammar", (schema, tag, stop_tokens))?;
                }
                Ok(())
            }
        }
    }

    /// Iterate until a step raises.
    fn run(&mut self, py: Python<'_>, runner: &Bound<'_, PyAny>) -> PyResult<()> {
        loop {
            self.step(py, runner)?;
            py.check_signals()?;
        }
    }
}
