//! The engine's configuration: its arguments, their defaults and their checks.
//!
//! The front end parses the arguments once, before anything starts, and hands
//! each worker the result as JSON; Python reads it as
//! `gllm.runtime.config.EngineConfig`. What only the checkpoint or the GPU can
//! decide is resolved there.

use clap::{ArgAction, CommandFactory as _, Parser, ValueEnum};
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};

/// Proposals of the one supported DSpark checkpoint.
const DSPARK_MAX_DRAFT_TOKENS: u32 = 7;
/// Attention backends DSpark's target verify has been validated with. It must
/// be chosen explicitly: a silent fallback would change verify numerics.
const DSPARK_ATTENTION_BACKENDS: [&str; 3] = ["fa3", "flashinfer", "fa4"];

/// `auto`, or forced on or off; `null`, `true` or `false` in JSON.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Switch {
    Auto,
    On,
    Off,
}

impl Serialize for Switch {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => s.serialize_none(),
            Self::On => s.serialize_bool(true),
            Self::Off => s.serialize_bool(false),
        }
    }
}

#[derive(Clone, Debug, Parser, Serialize)]
#[command(
    name = "engine",
    about = "Engine arguments",
    no_binary_name = true,
    infer_long_args = true,
    args_override_self = true,
    override_usage = "gllm-frontend --model-path M -- [ENGINE ARGUMENTS]"
)]
pub struct EngineConfig {
    #[arg(skip)]
    pub model_path: String,
    /// `dummy` initializes the model with random values.
    #[arg(long, default_value = "auto", value_parser = ["auto", "dummy"])]
    pub load_format: String,
    /// Maximum sequence length, prompt and generated tokens together.
    #[arg(long)]
    pub model_max_length: Option<u32>,

    /// Tensor-parallel ranks.
    #[arg(long = "tp", default_value_t = 1, value_parser = positive(), help_heading = "Parallel layout")]
    pub tp_size: u32,
    /// Pipeline stages.
    #[arg(long = "pp", default_value_t = 1, value_parser = positive(), help_heading = "Parallel layout")]
    pub pp_size: u32,
    /// Data-parallel (DP-attention) replicas. The world is pp x dp x tp ranks;
    /// with `--enable-ep` the MoE experts are sharded across dp x tp ranks.
    #[arg(long = "dp", default_value_t = 1, value_parser = positive(), help_heading = "Parallel layout")]
    pub dp_size: u32,
    /// Shard the MoE experts across ranks. Off by default: on small layouts a
    /// rank's few experts are too little work per kernel to fill the GPU.
    #[arg(long = "enable-ep", help_heading = "Parallel layout")]
    pub use_ep: bool,
    /// Layers of each pipeline stage, e.g. `16,16,17,15`.
    #[arg(long, help_heading = "Parallel layout")]
    pub assigned_layers: Option<String>,
    /// Nodes. `--tp/--pp/--dp` are global sizes; each node runs an even,
    /// contiguous share of the ranks.
    #[arg(long, default_value_t = 1, value_parser = positive(), help_heading = "Parallel layout")]
    pub nnodes: u32,
    /// This node's rank: node 0 runs the front end, the others only workers.
    #[arg(long, default_value_t = 0, help_heading = "Parallel layout")]
    pub node_rank: u32,
    /// Address other nodes reach this node at; default: the interface that
    /// reaches `--master-addr`.
    #[arg(long, help_heading = "Parallel layout")]
    pub node_addr: Option<String>,
    /// Node 0's address: the NCCL rendezvous of a multi-node engine.
    #[arg(long, default_value = "0.0.0.0", help_heading = "Parallel layout")]
    pub master_addr: String,
    /// NCCL rendezvous port; default on one node: a free one.
    #[arg(long, help_heading = "Parallel layout")]
    pub master_port: Option<u16>,

    /// Share of the GPU memory free before the weights load that the engine
    /// may use in all (weights, activations, CUDA graphs and KV cache).
    /// Default: the cache takes what the measured runtime headroom leaves.
    #[arg(long, help_heading = "Memory and cache")]
    pub gpu_memory_util: Option<f64>,
    /// Do not allocate the weights and the cache arena from releasable memory,
    /// which lets an idle server free most of its GPU memory (POST /sleep,
    /// /wake_up; requests wake it).
    #[arg(long = "no-sleep-mode", action = ArgAction::SetFalse, overrides_with = "sleep_mode_on",
          help_heading = "Memory and cache")]
    pub sleep_mode: bool,
    #[arg(long = "sleep-mode", overrides_with = "sleep_mode", hide = true)]
    #[serde(skip)]
    sleep_mode_on: bool,
    /// Sleep after this many seconds without a request; 0 leaves it to the endpoints.
    #[arg(long, default_value_t = 0.0, help_heading = "Memory and cache")]
    pub sleep_idle_timeout: f64,
    /// Sleep level of `--sleep-idle-timeout`: 1 backs the weights up to host
    /// memory, 2 stops the workers.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=2), help_heading = "Memory and cache")]
    pub sleep_idle_level: u32,
    /// Do not reuse the KV cache across requests.
    #[arg(long = "no-enable-prefix-caching", action = ArgAction::SetFalse, overrides_with = "enable_prefix_caching_on",
          help_heading = "Memory and cache")]
    pub enable_prefix_caching: bool,
    #[arg(long = "enable-prefix-caching", overrides_with = "enable_prefix_caching", hide = true)]
    #[serde(skip)]
    enable_prefix_caching_on: bool,
    /// Tokens per cache page.
    #[arg(long, default_value_t = 16, value_parser = positive(), help_heading = "Memory and cache")]
    pub page_size: u32,
    /// K/V cache precision: the activation dtype, or `fp8` (float8_e4m3fn with
    /// the checkpoint's per-layer scales; Qwen4 models).
    #[arg(long, default_value = "auto", value_parser = ["auto", "fp8"], help_heading = "Memory and cache")]
    pub kv_cache_dtype: String,
    /// MLA latent cache precision of DeepSeek Sparse Attention. `bf16` decodes
    /// densely (exact for prompts <= index_topk); `fp8` drives SM90 sparse
    /// decode for long contexts.
    #[arg(long, default_value = "bf16", value_parser = ["bf16", "fp8"], help_heading = "Memory and cache")]
    pub mla_cache_dtype: String,
    /// Recurrent-state precision of hybrid models. `auto` follows the
    /// checkpoint's hint, else the activation dtype.
    #[arg(long, default_value = "auto", value_parser = ["auto", "bfloat16", "float16", "float32"],
          help_heading = "Memory and cache")]
    pub mamba_ssm_cache_dtype: String,
    /// Tokens between the recurrent states a hybrid model caches for prefix
    /// reuse, rounded down to whole pages. Smaller recomputes less on a prefix
    /// hit but takes more state blocks per prompt from the pool that live
    /// sequences use. Prefill chunks also end on this grid.
    #[arg(long, default_value_t = 256, help_heading = "Memory and cache")]
    pub ssm_snapshot_stride_tokens: u32,
    /// Keep n-gram embedding (PLE) tables in host memory; the GPU reads the
    /// rows each step looks up over the host link.
    #[arg(long, help_heading = "Memory and cache")]
    pub ple_cpu_offload: bool,

    /// Attention kernel of paged QKV attention.
    #[arg(long, default_value = "flashinfer", value_parser = ["auto", "fa4", "flashinfer", "fa3"], help_heading = "Kernels and graphs")]
    pub attention_backend: String,
    /// Attention kernel of the vision tower. `auto` takes the first of fa4,
    /// flashinfer, fa3 (fa3 first on SM8x) that runs on the GPU for the tower's
    /// heads. Give the encoder service the same value.
    #[arg(long, default_value = "auto", value_parser = ["auto", "fa4", "flashinfer", "fa3"], help_heading = "Kernels and graphs")]
    pub vision_attention_backend: String,
    /// MLA decode kernel; `flashmla` raises the page size to 64.
    #[arg(long, default_value = "fa4", value_parser = ["fa4", "flashmla", "triton"], help_heading = "Kernels and graphs")]
    pub mla_decode_backend: String,
    /// Run without any CUDA graph.
    #[arg(long, help_heading = "Kernels and graphs")]
    pub disable_cuda_graph: bool,
    /// Piecewise CUDA graphs for prefill and mixed batches; `auto` uses them
    /// only for mixed batches that speculate.
    #[arg(long, default_value = "on", value_enum, help_heading = "Kernels and graphs")]
    pub piecewise_cuda_graph: Switch,
    /// Largest token count captured for piecewise graphs; default: the step's
    /// token budget. Larger batches run eagerly.
    #[arg(long, help_heading = "Kernels and graphs")]
    pub max_piecewise_cuda_graph_tokens: Option<u32>,
    /// Largest decode batch captured as a CUDA graph. Larger values cost
    /// start-up time and GPU memory.
    #[arg(long, default_value_t = 512, help_heading = "Kernels and graphs")]
    pub max_cuda_graph_bs: u32,

    /// Decode tokens per batch.
    #[arg(long, default_value_t = 512, value_parser = positive(), help_heading = "Scheduling")]
    pub maxd: u32,
    /// Token budget per batch (for `token_throttling`: prefill tokens).
    #[arg(long, default_value_t = 8192, value_parser = positive(), help_heading = "Scheduling")]
    pub maxp: u32,
    /// Fewest prefill tokens per batch (`token_throttling`).
    #[arg(long, default_value_t = 32, help_heading = "Scheduling")]
    pub minp: u32,
    /// Batches the waiting prefill tokens are spread over (`token_throttling`).
    #[arg(long, default_value_t = 8, value_parser = positive(), help_heading = "Scheduling")]
    pub iterp: u32,
    /// Initial and highest share of the remaining output length reserved for
    /// running requests when admitting new ones.
    #[arg(long, default_value_t = 0.7, help_heading = "Scheduling")]
    pub init_new_token_ratio: f64,
    /// Share that reservation decays to while nothing is preempted.
    #[arg(long, default_value_t = 0.1, help_heading = "Scheduling")]
    pub min_new_token_ratio: f64,
    #[arg(long, default_value = "chunked_prefill", value_parser = ["split_pd", "chunked_prefill", "token_throttling"],
          help_heading = "Scheduling")]
    pub schedule_method: String,

    /// Speculative decoding with the checkpoint's MTP head; `auto` uses it if
    /// there is one.
    #[arg(long, default_value = "auto", value_enum, help_heading = "Speculative decoding")]
    pub mtp_enabled: Switch,
    /// Speculate only while the decode batch has at most this many requests;
    /// 0: always.
    #[arg(long, default_value_t = 0, help_heading = "Speculative decoding")]
    pub mtp_max_batch: u32,
    /// Choose the drafter; by default `--mtp-enabled` decides.
    #[arg(long, value_parser = ["none", "mtp", "dspark"], help_heading = "Speculative decoding")]
    pub speculative_backend: Option<String>,
    /// Draft tokens per step. Default: 3 for MTP, 7 (the most) for DSpark.
    #[arg(long, value_parser = positive(), help_heading = "Speculative decoding")]
    pub speculative_num_draft_tokens: Option<u32>,
    /// Local DSpark checkpoint directory.
    #[arg(long, help_heading = "Speculative decoding")]
    pub dspark_model_path: Option<String>,

    /// Fewest pixels of a preprocessed image.
    #[arg(long, help_heading = "Multimodal")]
    pub mm_processor_min_pixels: Option<u32>,
    /// Most pixels of a preprocessed image.
    #[arg(long, help_heading = "Multimodal")]
    pub mm_processor_max_pixels: Option<u32>,
    /// Do not load the vision tower: the LM node of encoder disaggregation.
    #[arg(long, help_heading = "Encoder disaggregation")]
    pub skip_visual: bool,
    /// Discovery registry `HOST:PORT` (run `gllm-discovery` there).
    #[arg(long, help_heading = "Encoder disaggregation")]
    pub discovery_endpoint: Option<String>,
    /// Encoders to wait for before dispatching media.
    #[arg(long, default_value_t = 1, help_heading = "Encoder disaggregation")]
    pub encoder_dp: u32,
    /// Port of the socket encoders send item metadata to; 0: any.
    #[arg(long, default_value_t = 0, help_heading = "Encoder disaggregation")]
    pub meta_port: u16,
    /// Host encoders connect back to; `auto` detects the address that reaches
    /// the registry.
    #[arg(long, default_value = "auto", help_heading = "Encoder disaggregation")]
    pub nixl_advertise_host: String,
    #[arg(long, default_value = "UCX", value_parser = ["UCX"], help_heading = "Encoder disaggregation")]
    pub nixl_backend: String,
}

fn positive() -> clap::builder::RangedI64ValueParser<u32> {
    clap::value_parser!(u32).range(1..)
}

/// Why options given by name do not make a configuration.
#[derive(Debug, PartialEq)]
pub enum OptionError {
    Unknown(String),
    Invalid(String),
}

impl EngineConfig {
    /// The configuration of an engine command line, checked.
    pub fn from_args(model_path: &str, args: &[String]) -> Result<Self, clap::Error> {
        let mut config = Self::try_parse_from(args)?;
        config.model_path = model_path.to_owned();
        config.check().map_err(|e| Self::command().error(clap::error::ErrorKind::ValueValidation, e))?;
        Ok(config)
    }

    /// The configuration of options given by field name, as Python passes
    /// them. `null` means the default, or `auto` for a switch.
    pub fn from_options(model_path: &str, options: &Map<String, Value>) -> Result<Self, OptionError> {
        let command = Self::command();
        let mut args = Vec::new();
        for (name, value) in options {
            let arg = command
                .get_arguments()
                .find(|a| a.get_id() == name.as_str() && !a.is_hide_set())
                .ok_or_else(|| OptionError::Unknown(format!("unknown engine argument {name:?}")))?;
            let invalid = || OptionError::Invalid(format!("invalid value {value} for {name}"));
            let flag = format!("--{}", arg.get_long().ok_or_else(invalid)?);
            let switch = arg.get_possible_values().iter().any(|v| v.matches("off", false));
            match (arg.get_action(), value) {
                (ArgAction::SetTrue, Value::Bool(on)) => args.extend(on.then_some(flag)),
                (ArgAction::SetFalse, Value::Bool(on)) => args.extend((!on).then_some(flag)),
                (ArgAction::SetTrue | ArgAction::SetFalse, _) => return Err(invalid()),
                (_, Value::Null) if switch => args.push(format!("{flag}=auto")),
                (_, Value::Null) => {}
                (_, Value::Bool(on)) if switch => args.push(format!("{flag}={}", if *on { "on" } else { "off" })),
                (_, Value::String(text)) => args.push(format!("{flag}={text}")),
                (_, Value::Number(number)) => args.push(format!("{flag}={number}")),
                _ => return Err(invalid()),
            }
        }
        Self::from_args(model_path, &args).map_err(|e| OptionError::Invalid(e.to_string()))
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("plain fields")
    }

    /// Workers this node runs.
    pub fn num_workers(&self) -> u32 {
        self.tp_size * self.pp_size * self.dp_size / self.nnodes
    }

    /// What no single argument shows to be wrong.
    fn check(&self) -> Result<(), String> {
        let ensure = |ok: bool, message: &str| if ok { Ok(()) } else { Err(message.to_owned()) };
        ensure(self.node_rank < self.nnodes, "--node-rank must be below --nnodes")?;
        let world = self.tp_size * self.pp_size * self.dp_size;
        if !world.is_multiple_of(self.nnodes) {
            return Err(format!("{world} ranks (pp x dp x tp) do not split evenly over {} nodes", self.nnodes));
        }
        ensure(
            self.nnodes == 1 || (self.master_port.is_some() && !["0.0.0.0", ""].contains(&self.master_addr.as_str())),
            "multi-node needs --master-addr (node 0's address) and --master-port on every node",
        )?;
        ensure(
            (self.dp_size - 1) * self.tp_size < self.num_workers(),
            "node 0 must hold the first rank of every DP replica: the front end reaches them over local sockets",
        )?;
        ensure(self.gpu_memory_util.is_none_or(|u| u > 0.0 && u <= 1.0), "--gpu-memory-util must be in (0, 1]")?;
        ensure(self.max_piecewise_cuda_graph_tokens != Some(0), "--max-piecewise-cuda-graph-tokens must be positive")?;
        ensure(self.sleep_idle_timeout >= 0.0, "--sleep-idle-timeout must be >= 0 (0 disables idle sleep)")?;
        ensure(self.sleep_idle_timeout == 0.0 || self.sleep_mode, "--sleep-idle-timeout requires sleep mode")?;
        ensure(
            self.sleep_idle_level == 1 || (self.nnodes == 1 && !self.skip_visual),
            "--sleep-idle-level 2 requires a local, non-disaggregated server",
        )?;
        self.check_speculation(ensure)
    }

    fn check_speculation(&self, ensure: impl Fn(bool, &str) -> Result<(), String>) -> Result<(), String> {
        let backend = self.speculative_backend.as_deref();
        let off = backend == Some("none") || (backend.is_none() && self.mtp_enabled == Switch::Off);
        ensure(
            self.speculative_num_draft_tokens.is_none() || !off,
            "--speculative-num-draft-tokens requires an enabled speculative backend",
        )?;
        let conflict = match backend {
            Some("none" | "dspark") => self.mtp_enabled == Switch::On,
            Some("mtp") => self.mtp_enabled == Switch::Off,
            _ => false,
        };
        ensure(
            !conflict,
            "--speculative-backend conflicts with --mtp-enabled",
        )?;
        if backend != Some("dspark") {
            return ensure(self.dspark_model_path.is_none(), "--dspark-model-path requires --speculative-backend dspark");
        }
        ensure(self.dspark_model_path.as_deref().is_some_and(|p| !p.is_empty()), "DSpark requires --dspark-model-path")?;
        let drafts = self.speculative_num_draft_tokens.unwrap_or(DSPARK_MAX_DRAFT_TOKENS);
        ensure(
            drafts <= DSPARK_MAX_DRAFT_TOKENS,
            "DSpark's --speculative-num-draft-tokens must be within the checkpoint range [1, 7]",
        )?;
        // Target hidden taps (the draft's input) come from one GPU for now,
        // which a DP replica of the whole model is.
        ensure((self.tp_size, self.pp_size) == (1, 1), "DSpark requires --tp 1 and --pp 1")?;
        ensure(self.schedule_method == "chunked_prefill", "DSpark requires --schedule-method chunked_prefill")?;
        ensure(self.load_format == "auto", "DSpark requires --load-format auto")?;
        ensure(
            DSPARK_ATTENTION_BACKENDS.contains(&self.attention_backend.as_str()),
            "DSpark requires an explicit --attention-backend (fa3, flashinfer or fa4)",
        )?;
        ensure(self.maxp > drafts, "DSpark requires --maxp to cover one verify window (the draft tokens and one more)")?;
        ensure(!self.skip_visual && self.assigned_layers.is_none(), "DSpark does not support disaggregation or --assigned-layers")
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn parse(line: &str) -> Result<EngineConfig, String> {
        let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        EngineConfig::from_args("m", &args).map_err(|e| e.to_string())
    }

    fn options(value: Value) -> Result<EngineConfig, OptionError> {
        EngineConfig::from_options("m", value.as_object().unwrap())
    }

    #[test]
    fn the_command_is_well_formed() {
        EngineConfig::command().debug_assert();
    }

    #[test]
    fn json_has_python_values() {
        let v: Value = serde_json::from_str(&parse("--tp 2 --mtp-enabled off --enable-ep").unwrap().to_json()).unwrap();
        assert_eq!((&v["model_path"], &v["tp_size"], &v["use_ep"]), (&json!("m"), &json!(2), &json!(true)));
        assert_eq!((&v["mtp_enabled"], &v["piecewise_cuda_graph"]), (&json!(false), &json!(true)));
        assert_eq!((&v["sleep_mode"], &v["enable_prefix_caching"], &v["master_port"]), (&json!(true), &json!(true), &Value::Null));
        assert!(v.get("sleep_mode_on").is_none());
    }

    #[test]
    fn the_last_of_repeated_arguments_wins() {
        assert_eq!(parse("--tp 2 --tp=4").unwrap().tp_size, 4);
        assert!(!parse("--no-sleep-mode").unwrap().sleep_mode);
        assert!(parse("--no-sleep-mode --sleep-mode").unwrap().sleep_mode);
        assert!(!parse("--sleep-mode --no-sleep-mode").unwrap().sleep_mode);
        assert!(!parse("--enable-prefix-caching --no-enable-prefix-caching").unwrap().enable_prefix_caching);
    }

    #[test]
    fn options_by_name_equal_the_command_line() {
        let by_name = options(json!({
            "tp_size": 2, "use_ep": true, "enable_prefix_caching": false, "sleep_mode": true, "mtp_enabled": false,
            "piecewise_cuda_graph": null, "gpu_memory_util": 0.5, "model_max_length": null,
            "speculative_backend": null, "schedule_method": "split_pd",
        }));
        let line = "--tp 2 --enable-ep --no-enable-prefix-caching --mtp-enabled off --piecewise-cuda-graph auto \
                    --gpu-memory-util 0.5 --schedule-method split_pd";
        assert_eq!(by_name.unwrap().to_json(), parse(line).unwrap().to_json());
        assert!(matches!(options(json!({"mtp_k": 3})), Err(OptionError::Unknown(m)) if m.contains("mtp_k")));
        for hidden in ["sleep_mode_on", "model_path", "help"] {
            assert!(options(json!({hidden: true})).is_err(), "{hidden}");
        }
        for bad in [json!({"use_ep": 1}), json!({"maxp": true}), json!({"tp_size": 0}), json!({"load_format": "x"})] {
            assert!(matches!(options(bad.clone()), Err(OptionError::Invalid(_))), "{bad}");
        }
    }

    #[test]
    fn nodes_split_the_world_evenly() {
        let nodes = "--nnodes 2 --master-addr 10.0.0.1 --master-port 29500";
        assert_eq!(parse(&format!("--tp 8 --pp 2 {nodes}")).unwrap().num_workers(), 8);
        assert_eq!(parse(&format!("--dp 2 --pp 2 {nodes}")).unwrap().num_workers(), 2);
        for (line, message) in [
            (format!("--tp 3 {nodes}"), "evenly"),
            (format!("--tp 2 {nodes} --node-rank 2"), "--node-rank"),
            (format!("--dp 2 {nodes}"), "every DP replica"),
            ("--tp 8 --nnodes 2".into(), "--master-addr"),
            ("--tp 8 --nnodes 2 --master-port 1".into(), "--master-addr"),
        ] {
            assert!(parse(&line).unwrap_err().contains(message), "{line}");
        }
    }

    #[test]
    fn inconsistent_arguments_are_refused() {
        for (line, message) in [
            ("--gpu-memory-util 1.5", "--gpu-memory-util"),
            ("--sleep-idle-timeout 5 --no-sleep-mode", "sleep mode"),
            ("--sleep-idle-level 2 --skip-visual", "--sleep-idle-level"),
            ("--max-piecewise-cuda-graph-tokens 0", "must be positive"),
            ("--speculative-backend none --mtp-enabled on", "conflicts"),
            ("--speculative-backend mtp --mtp-enabled off", "conflicts"),
            ("--mtp-enabled off --speculative-num-draft-tokens 3", "enabled speculative"),
            ("--speculative-backend none --speculative-num-draft-tokens 3", "enabled speculative"),
            ("--dspark-model-path d", "--speculative-backend dspark"),
            ("--no-such-flag", "--no-such-flag"),
        ] {
            assert!(parse(line).unwrap_err().contains(message), "{line}");
        }
    }

    #[test]
    fn dspark_needs_one_verify_window_on_one_gpu() {
        let dspark = "--speculative-backend dspark --dspark-model-path d";
        for ok in ["", "--maxp 8", "--dp 2", "--maxp 2 --speculative-num-draft-tokens 1"] {
            parse(&format!("{dspark} {ok}")).unwrap();
        }
        for (bad, message) in [
            ("--tp 2", "--tp"),
            ("--pp 2", "--pp"),
            ("--maxp 7", "--maxp"),
            ("--maxp 1 --speculative-num-draft-tokens 1", "--maxp"),
            ("--speculative-num-draft-tokens 8", "checkpoint range"),
            ("--attention-backend auto", "--attention-backend"),
            ("--load-format dummy", "--load-format"),
            ("--skip-visual", "disaggregation"),
        ] {
            assert!(parse(&format!("{dspark} {bad}")).unwrap_err().contains(message), "{bad}");
        }
        assert!(parse("--speculative-backend dspark").unwrap_err().contains("--dspark-model-path"));
    }
}
