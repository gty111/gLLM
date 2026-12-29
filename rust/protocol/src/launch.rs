//! How the front end starts a worker, and the names of the sockets it and
//! the workers of one node share.

use std::path::PathBuf;

use serde::Serialize;

use crate::EngineConfig;

/// What the front end hands one worker process.
#[derive(Clone, Debug, Serialize)]
pub struct WorkerLaunch<'a> {
    pub engine: &'a EngineConfig,
    /// Global rank.
    pub rank: u32,
    /// Rank on this node: the GPU.
    pub local_rank: u32,
    #[serde(flatten)]
    pub place: Place,
    /// The address other nodes reach this node's workers at.
    pub node_addr: Option<String>,
    pub ipc_prefix: &'a str,
    /// Shared-memory media arena, which the workers map.
    pub media_arena: Option<PathBuf>,
    /// Inherited listening socket on the rendezvous port (rank 0 only).
    pub master_fd: Option<i32>,
}

/// A rank's place in the pp x dp x tp grid of the world.
///
/// Attention is TP within each DP replica, and experts are sharded across a
/// stage's dp x tp ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Place {
    pub pp_rank: u32,
    pub dp_rank: u32,
    pub tp_rank: u32,
}

impl EngineConfig {
    pub fn place(&self, rank: u32) -> Place {
        let stage = self.dp_size * self.tp_size;
        let within = rank % stage;
        Place { pp_rank: rank / stage, dp_rank: within / self.tp_size, tp_rank: within % self.tp_size }
    }
}

/// Paths of the sockets between processes of one node, under an engine's
/// `prefix`.
pub struct Sockets<'a>(pub &'a str);

impl Sockets<'_> {
    fn path(&self, name: &str) -> String {
        format!("ipc:///tmp/{}_gllm_{name}", self.0)
    }

    fn replica(&self, name: &str, dp_rank: u32, dp_size: u32) -> String {
        if dp_size > 1 { self.path(&format!("{name}_dp{dp_rank}")) } else { self.path(name) }
    }

    /// Front end -> a replica's driver.
    pub fn requests(&self, dp_rank: u32, dp_size: u32) -> String {
        self.replica("schedule", dp_rank, dp_size)
    }

    /// Every driver -> front end.
    pub fn output(&self) -> String {
        self.path("output")
    }

    /// The last stage -> a replica's driver.
    pub fn logprobs(&self, dp_rank: u32, dp_size: u32) -> String {
        self.replica("token", dp_rank, dp_size)
    }

    /// The first stage -> `rank` of a later one.
    pub fn plans(&self, rank: u32) -> String {
        self.path(&format!("schedule_{rank}"))
    }

    /// A driver -> `rank` of its TP group.
    pub fn peer(&self, rank: u32) -> String {
        self.path(&format!("schedule_tpinput_{rank}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn places(options: serde_json::Value) -> Vec<(u32, u32, u32)> {
        let serde_json::Value::Object(options) = options else { unreachable!() };
        let config = EngineConfig::from_options("/m", &options).unwrap();
        (0..config.num_workers()).map(|r| config.place(r)).map(|p| (p.pp_rank, p.dp_rank, p.tp_rank)).collect()
    }

    #[test]
    fn ranks_fill_the_grid_tp_first() {
        assert_eq!(places(serde_json::json!({"pp_size": 2, "tp_size": 2})), [(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 0, 1)]);
        assert_eq!(
            places(serde_json::json!({"pp_size": 2, "dp_size": 2, "tp_size": 2})),
            [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
        );
    }

    #[test]
    fn only_replicas_have_numbered_sockets() {
        let sockets = Sockets("p");
        assert_eq!(sockets.requests(0, 1), "ipc:///tmp/p_gllm_schedule");
        assert_eq!(sockets.requests(1, 2), "ipc:///tmp/p_gllm_schedule_dp1");
        assert_eq!(sockets.logprobs(0, 2), "ipc:///tmp/p_gllm_token_dp0");
        assert_eq!(sockets.output(), "ipc:///tmp/p_gllm_output");
    }
}
