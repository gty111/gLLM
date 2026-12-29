//! The sockets between a replica's workers and its front end. A receiver
//! binds and a sender connects:
//!
//! * front end -> driver: requests, aborts and commands; driver -> front end:
//!   tokens. The driver is the first stage's TP rank 0, one per DP replica;
//! * driver -> its TP peers: each iteration's input. It goes over sockets and
//!   not NCCL, whose broadcasts would share NVLink with the model's
//!   all-reduces;
//! * a first-stage rank -> the same TP rank of every later stage: its plans;
//! * the last stage's TP rank 0 -> driver: logprobs. Sampled tokens stay on
//!   the device.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use gllm_protocol::launch::{Place, Sockets};

use crate::ports::{PyPull, PyPush};

/// One rank's ends; those it has no part in stay unset.
#[pyclass(module = "gllm._worker", get_all)]
#[derive(Default)]
pub struct Links {
    requests: Option<Py<PyPull>>,
    output: Option<Py<PyPush>>,
    peers: Vec<Py<PyPush>>,
    driver: Option<Py<PyPull>>,
    stages: Vec<Py<PyPush>>,
    /// A later stage's messages from the first one.
    plans: Option<Py<PyPull>>,
    /// The driver's receiving end, or the last stage's sending one.
    logprobs: Option<Py<PyAny>>,
}

#[pymethods]
impl Links {
    #[new]
    #[pyo3(signature = (*, requests=None, output=None, peers=Vec::new(), driver=None, stages=Vec::new(), plans=None, logprobs=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        requests: Option<Py<PyPull>>, output: Option<Py<PyPush>>, peers: Vec<Py<PyPush>>, driver: Option<Py<PyPull>>,
        stages: Vec<Py<PyPush>>, plans: Option<Py<PyPull>>, logprobs: Option<Py<PyAny>>,
    ) -> Self {
        Self { requests, output, peers, driver, stages, plans, logprobs }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Peer,
    Driver,
    Stage,
    Plans,
    LogprobsIn,
    LogprobsOut,
}

impl Role {
    fn binds(self) -> bool {
        matches!(self, Self::Driver | Self::Plans | Self::LogprobsIn)
    }
}

/// The sizes of the pp x dp x tp grid.
#[derive(Clone, Copy)]
struct Grid {
    pp: u32,
    dp: u32,
    tp: u32,
}

impl Grid {
    /// `rank`'s ends towards other ranks, each with the rank at the other
    /// end. On several nodes the ranks exchange addresses in this order.
    fn ends(self, rank: u32, place: Place) -> Vec<(Role, u32)> {
        let stage = self.dp * self.tp;
        // The same position of the first stage.
        let first = rank % stage;
        if place.pp_rank > 0 {
            let mut ends = vec![(Role::Plans, first)];
            if place.pp_rank == self.pp - 1 && place.tp_rank == 0 {
                ends.push((Role::LogprobsOut, first));
            }
            return ends;
        }
        let mut ends: Vec<_> = (1..self.pp).map(|pp| (Role::Stage, pp * stage + rank)).collect();
        if place.tp_rank > 0 {
            ends.push((Role::Driver, rank - place.tp_rank));
            return ends;
        }
        ends.extend((rank + 1..rank + self.tp).map(|peer| (Role::Peer, peer)));
        if self.pp > 1 {
            ends.push((Role::LogprobsIn, (self.pp - 1) * stage + rank));
        }
        ends
    }
}

/// The links of the rank a launch describes (`WorkerLaunch`). `exchange` is
/// `None` on one node; on several it is `(tell, ask)`: `tell(address, rank)`
/// sends another rank the address of a bound end and `ask(rank)` receives
/// one. That is collective.
#[pyfunction]
#[pyo3(signature = (launch, exchange=None))]
pub fn connect(py: Python<'_>, launch: &Bound<'_, PyAny>, exchange: Option<(Py<PyAny>, Py<PyAny>)>) -> PyResult<Links> {
    let number = |of: &Bound<'_, PyAny>, name: &str| of.getattr(name)?.extract::<u32>();
    let engine = launch.getattr("engine")?;
    let rank = number(launch, "rank")?;
    let place = Place {
        pp_rank: number(launch, "pp_rank")?, dp_rank: number(launch, "dp_rank")?, tp_rank: number(launch, "tp_rank")?,
    };
    let grid = Grid { pp: number(&engine, "pp_size")?, dp: number(&engine, "dp_size")?, tp: number(&engine, "tp_size")? };
    let prefix: String = launch.getattr("ipc_prefix")?.extract()?;
    let sockets = Sockets(&prefix);
    let pull = |endpoint: &str| Py::new(py, PyPull::bind(py, endpoint)?);
    let push = |endpoint: &str| Py::new(py, PyPush::connect(endpoint));

    let mut links = Links::default();
    if place.pp_rank == 0 && place.tp_rank == 0 {
        links.requests = Some(pull(&sockets.requests(place.dp_rank, grid.dp))?);
        links.output = Some(push(&sockets.output())?);
    }
    for (role, other) in grid.ends(rank, place) {
        let local = match role {
            Role::Stage => sockets.plans(other),
            Role::Plans => sockets.plans(rank),
            Role::Peer => sockets.peer(other),
            Role::Driver => sockets.peer(rank),
            Role::LogprobsIn | Role::LogprobsOut => sockets.logprobs(place.dp_rank, grid.dp),
        };
        if role.binds() {
            let end = match &exchange {
                None => pull(&local)?,
                Some((tell, _)) => {
                    let host: Option<String> = launch.getattr("node_addr")?.extract()?;
                    let host = host.ok_or_else(|| PyValueError::new_err("workers on several nodes need this node's address"))?;
                    let end = pull(&format!("tcp://{host}:0"))?;
                    let port = end.borrow(py).bound_port().expect("a TCP port");
                    tell.call1(py, (format!("tcp://{host}:{port}"), other))?;
                    end
                }
            };
            match role {
                Role::Driver => links.driver = Some(end),
                Role::Plans => links.plans = Some(end),
                _ => links.logprobs = Some(end.into_any()),
            }
        } else {
            let end = push(&match &exchange {
                None => local,
                Some((_, ask)) => ask.call1(py, (other,))?.extract::<String>(py)?,
            })?;
            match role {
                Role::Peer => links.peers.push(end),
                Role::Stage => links.stages.push(end),
                _ => links.logprobs = Some(end.into_any()),
            }
        }
    }
    Ok(links)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Play the blocking address exchange of every rank: an end pairs up only
    /// when both ranks have come to it.
    fn play(pp: u32, dp: u32, tp: u32) -> Vec<(u32, Role, u32, Role)> {
        let grid = Grid { pp, dp, tp };
        let place = |rank: u32| {
            let within = rank % (dp * tp);
            Place { pp_rank: rank / (dp * tp), dp_rank: within / tp, tp_rank: within % tp }
        };
        let mut left: Vec<_> = (0..pp * dp * tp).map(|r| grid.ends(r, place(r)).into_iter().peekable()).collect();
        let mut pairs = Vec::new();
        loop {
            let ready = (0..left.len() as u32).find_map(|a| {
                let &(role, b) = left[a as usize].peek()?;
                let &(other, back) = left[b as usize].peek()?;
                (role.binds() && !other.binds() && back == a).then_some((a, role, b, other))
            });
            let Some(pair) = ready else { break };
            left[pair.0 as usize].next();
            left[pair.2 as usize].next();
            pairs.push(pair);
        }
        assert!(left.iter_mut().all(|ends| ends.peek().is_none()), "pp {pp} dp {dp} tp {tp} waits forever");
        pairs
    }

    #[test]
    fn every_end_meets_its_counterpart() {
        for (pp, dp, tp) in [(1, 1, 1), (1, 1, 4), (3, 1, 1), (2, 1, 2), (3, 1, 2), (1, 2, 2), (2, 2, 1), (3, 2, 2)] {
            let pairs = play(pp, dp, tp);
            for (_, bound, _, connected) in &pairs {
                let expected = match bound {
                    Role::Driver => Role::Peer,
                    Role::Plans => Role::Stage,
                    _ => Role::LogprobsOut,
                };
                assert_eq!(*connected, expected);
            }
            let logprobs = if pp > 1 { dp } else { 0 };
            assert_eq!(pairs.len() as u32, dp * (tp - 1) + (pp - 1) * dp * tp + logprobs);
        }
    }
}
