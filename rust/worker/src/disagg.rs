//! `DisaggControl`: the coordinator and its sockets, for the worker's
//! `gllm.disagg.lm_manager.DisaggCoordinator`.

use std::time::Duration;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use gllm_disagg::coordinator::*;
use gllm_disagg::discovery::Change;
use gllm_disagg::net::{Net, check_ranks, lm_payload};
use gllm_disagg::paging::{Paged, copy_pieces};
use gllm_disagg::wire::{Key, MmItemMeta};
use gllm_protocol::MropeSpec;

type RegionTuple = (String, u64, u64, i64);
/// `(seq_id, token_ids, hash_token_ids, output_len, items,
/// placeholders, spans, mrope)`; see [`Admit`].
type AdmitTuple = (
    u64,
    Vec<i64>,
    Vec<i64>,
    u64,
    Vec<(u64, u64, usize, usize)>,
    (Vec<usize>, Vec<u32>, Vec<u64>),
    Vec<(usize, usize)>,
    Option<(Vec<i64>, i64)>,
);
type EventTuple = (
    Vec<AdmitTuple>,
    Vec<(u64, u32, u64, usize)>,
    Vec<(u64, u32, u64, u64, bool)>,
    Vec<(u64, u32, bool)>,
    Vec<u64>,
    Vec<(u64, String, String)>,
);
type ChangeTuple = (&'static str, String, Option<Py<PyBytes>>, Option<String>, bool);

fn ranks(agent_names: Vec<String>, metas: Vec<Vec<u8>>, regions: Vec<RegionTuple>) -> PyResult<Ranks> {
    let ranks = Ranks {
        agent_names,
        metas,
        regions: regions
            .into_iter()
            .map(|(agent_name, base_addr, length, dev_id)| Region { agent_name, base_addr, length, dev_id })
            .collect(),
    };
    check_ranks(&ranks).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(ranks)
}

#[pyclass(unsendable)]
pub struct DisaggControl {
    coord: Coordinator,
    net: Net,
    feat_dim: u64,
    processor_config_hash: String,
    /// Received while draining for the other kind.
    changes: Vec<Change>,
    metas: Vec<MmItemMeta>,
}

impl DisaggControl {
    fn drain(&mut self) {
        let inbox = self.net.drain();
        self.changes.extend(inbox.changes);
        self.metas.extend(inbox.metas);
    }

    fn flush(&mut self) {
        self.net.send(std::mem::take(&mut self.coord.outbox));
    }
}

#[pymethods]
impl DisaggControl {
    /// `mrope`: `(spatial_merge_size, tokens_per_second,
    /// per_frame_video)` for a model with multimodal rotary positions;
    /// each admission then carries the prompt's segment table and offset.
    #[new]
    #[pyo3(signature = (
        *, lm_id, discovery_endpoint, advertise_host, meta_bind, processor_config_hash, feat_dim,
        agent_names, metas, regions, image_token_id, video_token_id, max_mm_pages, rows_per_page,
        page_stride, overlap, redispatch_timeout_s, max_attempts, mrope = None, log_level = "info",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        lm_id: String,
        discovery_endpoint: &str,
        advertise_host: &str,
        meta_bind: &str,
        processor_config_hash: String,
        feat_dim: u64,
        agent_names: Vec<String>,
        metas: Vec<Vec<u8>>,
        regions: Vec<RegionTuple>,
        image_token_id: i64,
        video_token_id: i64,
        max_mm_pages: usize,
        rows_per_page: u64,
        page_stride: u64,
        overlap: bool,
        redispatch_timeout_s: f64,
        max_attempts: u32,
        mrope: Option<(i64, f64, bool)>,
        log_level: &str,
    ) -> PyResult<Self> {
        if let Ok(filter) = tracing_subscriber::EnvFilter::try_new(log_level) {
            // The worker's log: stderr, no colors.
            let _ = tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_writer(std::io::stderr)
                .with_ansi(false)
                .try_init();
        }
        let ranks = ranks(agent_names, metas, regions)?;
        let hash = processor_config_hash.clone();
        let net = Net::start(discovery_endpoint, &lm_id, meta_bind, advertise_host, |addr| {
            lm_payload(&ranks, addr, feat_dim, &hash)
        })
        .map_err(|e| PyRuntimeError::new_err(format!("{e:#}")))?;
        let cfg = Settings {
            lm_id,
            processor_config_hash: processor_config_hash.clone(),
            image_token_id,
            video_token_id,
            max_mm_pages,
            rows_per_page,
            page_stride,
            overlap,
            redispatch_timeout: Duration::from_secs_f64(redispatch_timeout_s),
            max_attempts,
            mrope: match mrope {
                None => None,
                Some((spatial_merge_size, tokens_per_second, per_frame_video)) => {
                    let id = |t: i64| u32::try_from(t).map_err(|_| PyRuntimeError::new_err(format!("token id {t} out of range")));
                    Some(MropeSpec {
                        image_token_id: id(image_token_id)?,
                        video_token_id: id(video_token_id)?,
                        spatial_merge_size,
                        tokens_per_second,
                        per_frame_video,
                    })
                }
            },
        };
        let coord = Coordinator::new(cfg, ranks, net.meta_addr.clone());
        Ok(Self { coord, net, feat_dim, processor_config_hash, changes: Vec::new(), metas: Vec::new() })
    }

    /// The meta intake encoders send to.
    #[getter]
    fn meta_addr(&self) -> String {
        self.net.meta_addr.clone()
    }

    #[getter]
    fn num_encoders(&self) -> usize {
        self.coord.num_encoders()
    }

    /// Advertise new per-rank NIXL metadata (the arena was registered
    /// again on wake); encoders reconnect.
    fn republish(&mut self, agent_names: Vec<String>, metas: Vec<Vec<u8>>, regions: Vec<RegionTuple>) -> PyResult<()> {
        let ranks = ranks(agent_names, metas, regions)?;
        self.net.republish(lm_payload(&ranks, &self.net.meta_addr, self.feat_dim, &self.processor_config_hash));
        self.coord.set_ranks(ranks);
        Ok(())
    }

    /// Encoders to NIXL-connect (`("add", identity, nixl_meta, job
    /// address, reconnect)`) or disconnect (`("remove", identity, ...)`).
    fn discovery(&mut self, py: Python<'_>) -> Vec<ChangeTuple> {
        self.drain();
        let changes = std::mem::take(&mut self.changes);
        changes
            .into_iter()
            .filter_map(|c| self.coord.accept(c))
            .map(|c| match c {
                EncoderChange::Add { identity, nixl_meta, zmq_addr, reconnect } => {
                    ("add", identity, Some(PyBytes::new(py, &nixl_meta).unbind()), Some(zmq_addr), reconnect)
                }
                EncoderChange::Remove { identity } => ("remove", identity, None, None, false),
            })
            .collect()
    }

    fn add_encoder(&mut self, identity: String, agent_name: String, zmq_addr: &str) {
        self.net.connect(&identity, zmq_addr);
        self.coord.add_encoder(identity, agent_name);
    }

    /// Returns the encoder's NIXL agent to disconnect, if it was known.
    #[pyo3(signature = (identity, quiet = false))]
    fn remove_encoder(&mut self, identity: &str, quiet: bool) -> Option<String> {
        self.net.disconnect(identity);
        self.coord.remove_encoder(identity, quiet)
    }

    /// `max_len`: the context window the expanded prompt and
    /// `requested_output` (else one) tokens must fit in.
    #[pyo3(signature = (seq_id, token_ids, items, max_len, requested_output=None))]
    fn submit(
        &mut self,
        seq_id: u64,
        token_ids: Vec<i64>,
        items: Vec<(String, String)>,
        max_len: u64,
        requested_output: Option<u64>,
    ) {
        self.coord.submit(seq_id, token_ids, items, Budget { max_len, requested: requested_output });
    }

    /// One control-plane step: `(admits, allocs, emb_ready, unpins,
    /// aborts, dropped)`. An item encoded again is claimed again (in
    /// `allocs`); the engine core then waits for its rows anew.
    fn poll(
        &mut self,
        media_slots: usize,
        notifs: Vec<Vec<u8>>,
        opened: Vec<(u64, u32, u64)>,
    ) -> EventTuple {
        self.drain();
        let metas = std::mem::take(&mut self.metas);
        let ev = self.coord.poll(metas, &notifs, &opened, media_slots);
        self.flush();
        let admits = ev
            .admits
            .into_iter()
            .map(|a| {
                let mrope = a.mrope.map(|m| (m.table, m.delta));
                (a.seq_id, a.token_ids, a.hash_token_ids, a.output_len, a.items, a.placeholders, a.spans, mrope)
            })
            .collect();
        let dropped = ev.dropped.into_iter().map(|(id, why)| (id, why.code.to_owned(), why.message)).collect();
        (admits, ev.allocs, ev.emb_ready, ev.unpins, ev.aborts, dropped)
    }

    /// The cores claimed `requests` (`results`: `(cached, pages)` or
    /// `None`); returns the claims to gate before their write.
    fn on_pages(
        &mut self,
        requests: Vec<(u64, u32, u64, usize)>,
        results: Vec<Option<(bool, Vec<u64>)>>,
    ) -> Vec<(u64, u32, u64)> {
        let gates = self.coord.on_pages(&requests, results);
        self.flush();
        gates
    }

    fn refetch(&mut self, wants: Vec<Key>) {
        self.coord.refetch(&wants);
        self.flush();
    }

    fn forget(&mut self, seq_id: u64) {
        self.coord.forget(seq_id);
        self.flush();
    }

    fn abort(&mut self, seq_ids: Vec<u64>) {
        self.coord.abort(&seq_ids);
        self.flush();
    }

    fn admit_failed(&mut self, seq_id: u64) {
        self.coord.admit_failed(seq_id);
        self.flush();
    }
}

type Piece = (u64, u64, u32);

/// The paired NIXL pieces of one staged segment: `(local, [(agent,
/// remote)])`, the local pieces in the send buffer and, per destination
/// region `(agent, base, dev)`, the matching pieces of its pages.
#[pyfunction]
#[pyo3(signature = (
    src_pages, src_rows_per_page, src_base, src_dev,
    dst_pages, dst_rows_per_page, dst_first_row, dst_page_stride, dst_regions,
    rows, row_bytes,
))]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn nixl_write_pieces(
    src_pages: Vec<u64>,
    src_rows_per_page: u64,
    src_base: u64,
    src_dev: u32,
    dst_pages: Vec<u64>,
    dst_rows_per_page: u64,
    dst_first_row: u64,
    dst_page_stride: u64,
    dst_regions: Vec<(String, u64, u32)>,
    rows: u64,
    row_bytes: u64,
) -> PyResult<(Vec<Piece>, Vec<(String, Vec<Piece>)>)> {
    let src = Paged {
        pages: &src_pages,
        rows_per_page: src_rows_per_page,
        first_row: 0,
        base: 0,
        page_stride: src_rows_per_page * row_bytes,
    };
    let dst = Paged {
        pages: &dst_pages,
        rows_per_page: dst_rows_per_page,
        first_row: dst_first_row,
        base: 0,
        page_stride: dst_page_stride,
    };
    let pieces = copy_pieces(&src, &dst, rows, row_bytes).map_err(PyValueError::new_err)?;
    let local = pieces.iter().map(|&(s, _, n)| (src_base + s, n, src_dev)).collect();
    let remote = dst_regions
        .into_iter()
        .map(|(agent, base, dev)| (agent, pieces.iter().map(|&(_, d, n)| (base + d, n, dev)).collect()))
        .collect();
    Ok((local, remote))
}

/// The address peers connect back to: `advertise` unless empty or `auto`,
/// else the local egress IP toward `reference`'s host.
#[pyfunction]
#[pyo3(signature = (advertise, reference = ""))]
pub fn resolve_advertise_host(advertise: Option<&str>, reference: &str) -> String {
    gllm_disagg::discovery::resolve_advertise_host(advertise.unwrap_or(""), reference)
}
