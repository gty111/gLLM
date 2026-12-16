//! Image preprocessing for the encoder service: decode an encoded image and
//! run the checkpoint's vision processor in Rust (off the GIL when called
//! from Python).

use std::fs;
use std::path::Path;

use bytes::Bytes;
use llm_multimodal::{
    EncoderDtype, ImageDetail, ImageSource, MediaConnector, Modality, ModelMetadata,
    ModelRegistry, ModelSpecificValue, PreProcessorConfig, TransparencyPolicy,
    VisionPreProcessor,
};
use llm_multimodal::jpeg_turbo::{is_jpeg, turbojpeg_available};
use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};

/// The registry matches a spec on the model id and `config.json`; vision
/// processors need no vocabulary.
struct NoVocab;

impl llm_multimodal::Tokenizer for NoVocab {
    fn token_to_id(&self, _: &str) -> Option<u32> {
        None
    }
    fn id_to_token(&self, _: u32) -> Option<String> {
        None
    }
    fn encode_text(&self, _: &str) -> Option<Vec<u32>> {
        None
    }
}

fn read_json(path: &Path) -> Result<Option<Value>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// The checkpoint's image processor config: the `image_processor` section of
/// `processor_config.json` when present, else `preprocessor_config.json`.
fn image_processor_config(dir: &Path) -> Result<Map<String, Value>, String> {
    let combined = read_json(&dir.join("processor_config.json"))?
        .and_then(|v| v.get("image_processor").cloned())
        .filter(|v| !v.is_null());
    let config = match combined {
        Some(config) => config,
        None => read_json(&dir.join("preprocessor_config.json"))?
            .ok_or_else(|| format!("{} has no preprocessor_config.json", dir.display()))?,
    };
    match config {
        Value::Object(map) => Ok(map),
        _ => Err("image processor config is not an object".into()),
    }
}

/// Pixel bounds override both spellings the processors read, as the Python
/// processors are overridden (`*_pixels` and the `size` edges).
fn apply_pixels(config: &mut Map<String, Value>, min_pixels: Option<usize>, max_pixels: Option<usize>) {
    for (bound, key, edge) in [
        (min_pixels, "min_pixels", "shortest_edge"),
        (max_pixels, "max_pixels", "longest_edge"),
    ] {
        let Some(bound) = bound else { continue };
        config.insert(key.into(), bound.into());
        let size = config
            .entry("size")
            .or_insert_with(|| Value::Object(Map::new()));
        if !size.is_object() {
            *size = Value::Object(Map::new());
        }
        size.as_object_mut().unwrap().insert(edge.into(), bound.into());
    }
}

/// `(float32 pixel_values, their shape, grid_thw)` of one image.
pub type Preprocessed<P> = (P, Vec<usize>, Vec<i64>);

/// A decode this module matches the Python loader on bit for bit.
pub fn exact_decode(data: &[u8]) -> bool {
    !is_jpeg(data) || turbojpeg_available()
}

#[cfg_attr(feature = "python", pyo3::pyclass(frozen, module = "gllm._offline_tokenizer"))]
pub struct ImagePreprocessor {
    processor: Box<dyn VisionPreProcessor>,
}

impl ImagePreprocessor {
    pub fn load(model_dir: &Path, min_pixels: Option<usize>, max_pixels: Option<usize>) -> Result<Self, String> {
        let model_config = read_json(&model_dir.join("config.json"))?
            .ok_or_else(|| format!("{} has no config.json", model_dir.display()))?;
        let mut pp = image_processor_config(model_dir)?;
        apply_pixels(&mut pp, min_pixels, max_pixels);
        let pp = PreProcessorConfig::from_value(Value::Object(pp)).map_err(|e| e.to_string())?;
        let model_id = model_dir.to_string_lossy();
        let registry = ModelRegistry::new();
        let metadata = ModelMetadata { model_id: &model_id, tokenizer: &NoVocab, config: &model_config };
        let spec = registry
            .lookup(&metadata)
            .ok_or_else(|| format!("no image processor for {model_id}"))?;
        let processor = spec
            .vision_processor(&model_config, &pp, Modality::Image)
            .map_err(|e| e.to_string())?;
        Ok(Self { processor })
    }

    /// One encoded image to `(float32 pixel bytes, pixel shape, grid_thw)`.
    pub fn run(&self, data: &[u8]) -> Result<Preprocessed<Vec<u8>>, String> {
        // The Python loader drops alpha (`convert("RGB")`) after applying the
        // EXIF orientation; a processor that handles alpha itself keeps it.
        let transparency = if self.processor.keeps_alpha() {
            TransparencyPolicy::KeepAlpha
        } else {
            TransparencyPolicy::DropAlpha
        };
        let frame = MediaConnector::decode_image(
            Bytes::copy_from_slice(data),
            ImageDetail::Auto,
            None,
            transparency,
            ImageSource::InlineBytes,
        )
        .map_err(|e| e.to_string())?;
        let image = frame.image().map_err(|e| e.to_string())?;
        let out = match self.processor.preprocess_wire(&[image], EncoderDtype::Float32) {
            Some(out) => out,
            None => self.processor.preprocess(&[image]),
        }
        .map_err(|e| e.to_string())?;
        let grid = match out.model_specific.get("image_grid_thw") {
            Some(ModelSpecificValue::IntTensor { data, .. }) => data.clone(),
            _ => return Err("image processor reports no image_grid_thw".into()),
        };
        let shape = out.encoder_input.shape().to_vec();
        let pixels = out.encoder_input.into_bytes_as(EncoderDtype::Float32)?;
        Ok((pixels, shape, grid))
    }
}

/// The per-item content hash the Python side computes over
/// `(pixel_values, grid_thw[0])` (`gllm.multimodal.mixin._hash_tensor_bytes`):
/// SHA-256 over each tensor's dtype name, shape tuple repr and raw bytes.
pub fn content_hash(pixels: &[u8], shape: &[usize], grid: &[i64]) -> Vec<u8> {
    fn shape_repr(shape: &[usize]) -> String {
        match shape {
            [one] => format!("({one},)"),
            _ => format!("({})", shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
        }
    }
    let mut h = Sha256::new();
    h.update(b"torch.float32");
    h.update(shape_repr(shape).as_bytes());
    h.update(pixels);
    h.update(b"torch.int64");
    h.update(shape_repr(&[grid.len()]).as_bytes());
    for g in grid {
        h.update(g.to_le_bytes());
    }
    h.finalize().to_vec()
}

/// The encoder's preprocessing exposed to Python, where tests check it
/// against the Python image processors.
#[cfg(feature = "python")]
mod python {
    use std::path::Path;

    use llm_multimodal::jpeg_turbo::turbojpeg_available;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::{PyByteArray, PyBytes};

    use super::{ImagePreprocessor, content_hash, exact_decode};

    fn value_error(error: impl std::fmt::Display) -> PyErr {
        PyValueError::new_err(error.to_string())
    }

    type Output<'py> = (Bound<'py, PyByteArray>, Vec<usize>, Vec<i64>, Bound<'py, PyBytes>);

    #[pymethods]
    impl ImagePreprocessor {
        #[new]
        #[pyo3(signature = (model_dir, min_pixels=None, max_pixels=None))]
        fn new(py: Python<'_>, model_dir: String, min_pixels: Option<usize>, max_pixels: Option<usize>) -> PyResult<Self> {
            py.detach(|| Self::load(Path::new(&model_dir), min_pixels, max_pixels)).map_err(value_error)
        }

        /// `(float32 pixel_values bytes, their shape, grid_thw, content hash)`
        /// of one encoded image, as the encoder sends it; `None` for a JPEG
        /// the encoder leaves to the worker (libturbojpeg not loadable).
        fn preprocess<'py>(&self, py: Python<'py>, data: &[u8]) -> PyResult<Option<Output<'py>>> {
            if !exact_decode(data) {
                return Ok(None);
            }
            let ((pixels, shape, grid), hash) = py
                .detach(|| {
                    let out = self.run(data)?;
                    let hash = content_hash(&out.0, &out.1, &out.2);
                    Ok::<_, String>((out, hash))
                })
                .map_err(value_error)?;
            Ok(Some((PyByteArray::new(py, &pixels), shape, grid, PyBytes::new(py, &hash))))
        }

        /// Whether JPEGs decode through libturbojpeg (bit-exact with the
        /// Python loader).
        #[getter]
        fn turbojpeg(&self) -> bool {
            turbojpeg_available()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::content_hash;

    #[test]
    fn content_hash_matches_python() {
        // `_build_item_content_hash(arange(6).reshape(2, 3) / 7, [[1, 2, 3]])`.
        let pixels: Vec<u8> = (0..6).flat_map(|i| (i as f32 / 7.0).to_le_bytes()).collect();
        let hex: String = content_hash(&pixels, &[2, 3], &[1, 2, 3]).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "edddd12901aa62107de55a8a62d965abc41a05d6a4844a49c989e85ecd5231bf");
    }
}
