//! `DisaggControl`: the LM's control plane of encoder disaggregation, over
//! the worker's NIXL agent.

use std::time::Duration;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use gllm_disagg::coordinator::{Events, Ranks, Region, Settings};
use gllm_disagg::lm::{Lm, Transfer};
use gllm_disagg::paging::{Paged, copy_pieces};
use gllm_protocol::MropeSpec;

type RegionTuple = (String, u64, u64, i64);

fn ranks(agent_names: Vec<String>, metas: Vec<Vec<u8>>, regions: Vec<RegionTuple>) -> Ranks {
    Ranks {
        agent_names,
        metas,
        regions: regions
            .into_iter()
            .map(|(agent_name, base_addr, length, dev_id)| Region { agent_name, base_addr, length, dev_id })
            .collect(),
    }
}

fn failed(e: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{e:#}"))
}

/// The worker's NIXL agent: `connect(meta) -> name`, `disconnect(name)`,
/// `notifications() -> [bytes]`, and `fence()`, an event behind the forward
/// stream's work so far whose `query()` tells whether it passed.
pub(crate) struct NixlAgent<'a, 'py>(&'a Bound<'py, PyAny>);

impl Transfer for NixlAgent<'_, '_> {
    type Fence = Py<PyAny>;
    type Error = PyErr;

    fn connect(&mut self, nixl_meta: &[u8]) -> PyResult<String> {
        self.0.call_method1("connect", (PyBytes::new(self.0.py(), nixl_meta),))?.extract()
    }

    fn disconnect(&mut self, agent: &str) -> PyResult<()> {
        self.0.call_method1("disconnect", (agent,)).map(|_| ())
    }

    fn notifications(&mut self) -> PyResult<Vec<Vec<u8>>> {
        self.0.call_method0("notifications")?.extract()
    }

    fn fence(&mut self) -> PyResult<Py<PyAny>> {
        self.0.call_method0("fence").map(Bound::unbind)
    }

    fn passed(&mut self, fence: &Py<PyAny>) -> PyResult<bool> {
        fence.bind(self.0.py()).call_method0("query")?.extract()
    }
}

/// The control plane the first stage's loop drives, on the driver.
#[pyclass(module = "gllm._worker", unsendable)]
pub struct DisaggControl {
    pub(crate) lm: Lm<Py<PyAny>>,
    agent: Py<PyAny>,
}

impl DisaggControl {
    pub(crate) fn poll(&mut self, py: Python<'_>, media_slots: usize) -> PyResult<Events> {
        self.lm.poll(&mut NixlAgent(self.agent.bind(py)), media_slots)
    }
}

#[pymethods]
impl DisaggControl {
    /// `agent` is this rank's receiver (see [`NixlAgent`]). `mrope`:
    /// `(spatial_merge_size, tokens_per_second, per_frame_video)` for a
    /// model with multimodal rotary positions; each admission then carries
    /// the prompt's segment table and offset.
    #[new]
    #[pyo3(signature = (
        agent, *, lm_id, discovery_endpoint, advertise_host, meta_bind, processor_config_hash, feat_dim,
        agent_names, metas, regions, image_token_id, video_token_id, max_mm_pages, rows_per_page,
        page_stride, overlap, redispatch_timeout_s, max_attempts, mrope = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        agent: Py<PyAny>,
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
    ) -> PyResult<Self> {
        let mrope = mrope
            .map(|(spatial_merge_size, tokens_per_second, per_frame_video)| {
                let id = |t: i64| u32::try_from(t).map_err(|_| PyRuntimeError::new_err(format!("token id {t} out of range")));
                PyResult::Ok(MropeSpec {
                    image_token_id: id(image_token_id)?,
                    video_token_id: id(video_token_id)?,
                    spatial_merge_size,
                    tokens_per_second,
                    per_frame_video,
                })
            })
            .transpose()?;
        let cfg = Settings {
            lm_id,
            processor_config_hash,
            image_token_id,
            video_token_id,
            max_mm_pages,
            rows_per_page,
            page_stride,
            overlap,
            redispatch_timeout: Duration::from_secs_f64(redispatch_timeout_s),
            max_attempts,
            mrope,
        };
        let ranks = ranks(agent_names, metas, regions);
        let lm = Lm::start(cfg, ranks, discovery_endpoint, meta_bind, advertise_host, feat_dim).map_err(failed)?;
        Ok(Self { lm, agent })
    }

    /// The meta intake encoders send to.
    #[getter]
    fn meta_addr(&self) -> &str {
        self.lm.meta_addr()
    }

    /// Advertise new per-rank NIXL metadata (the arena was registered
    /// again on wake); encoders reconnect.
    fn republish(&mut self, agent_names: Vec<String>, metas: Vec<Vec<u8>>, regions: Vec<RegionTuple>) -> PyResult<()> {
        self.lm.republish(ranks(agent_names, metas, regions)).map_err(failed)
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
