//! Checkpoint I/O for IARA model weights.
//!
//! - [`safetensors`] — Read HuggingFace safetensors files (mmap, zero-copy).
//! - [`gguf`] — Read GGUF files (llama.cpp format) with dequantization; hostile-input safe.
//! - [`gguf_write`] — Write GGUF files tensor by tensor.
//! - [`writer`] — Write checkpoints in safetensors format.
//! - [`optimizer_state`] — Binary format for Adam optimizer moments.
//! - [`hash`] — FNV-1a hash for bit-identity verification.

pub mod gguf;
pub mod gguf_write;
pub mod hash;
pub mod optimizer_state;
pub mod safetensors;
pub mod writer;

use std::fmt;

// ── Error type ─────────────────────────────────────────────────────────────

/// Checkpoint I/O error.
#[derive(Debug)]
pub enum CkptError {
    /// Underlying I/O error.
    Io(std::io::Error),
    /// File format is invalid or corrupt.
    InvalidFormat(String),
    /// Requested tensor was not found in the checkpoint.
    TensorNotFound(String),
    /// Tensor uses an unsupported dtype.
    UnsupportedDtype(String),
    /// JSON parse error in safetensors header.
    JsonParse(String),
}

impl fmt::Display for CkptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CkptError::Io(e) => write!(f, "io error: {e}"),
            CkptError::InvalidFormat(msg) => write!(f, "invalid format: {msg}"),
            CkptError::TensorNotFound(name) => write!(f, "tensor not found: {name}"),
            CkptError::UnsupportedDtype(dt) => write!(f, "unsupported dtype: {dt}"),
            CkptError::JsonParse(msg) => write!(f, "json parse error: {msg}"),
        }
    }
}

impl std::error::Error for CkptError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CkptError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for CkptError {
    fn from(e: std::io::Error) -> Self {
        CkptError::Io(e)
    }
}

/// Result type for checkpoint operations.
pub type CkptResult<T> = Result<T, CkptError>;

// ── Re-exports ─────────────────────────────────────────────────────────────

pub use gguf::{parse_header, GgufHeader, q3k_scales, IQ4NL_VALUES, dequantize_to_f32, f16_to_f32, f32_to_f16, q4k_scales_mins, q6k_code, load_gguf, map_gguf_name, quantize_f32_to_q4_0, q4_0_byte_count, GgmlType, GgufFile, GgufTensorInfo, GgufValue};
pub use gguf_write::GgufBuilder;
pub use hash::{fnv1a_64, fnv1a_f32, verify_checkpoint};
pub use optimizer_state::{load_optimizer_state, save_optimizer_state, OptimizerParam};
pub use safetensors::{SafetensorsFile, SfDType, TensorInfo};
pub use writer::CheckpointWriter;

/// Scratch folder of the unit tests: `IARA_SCRATCH` when set, else a folder next
/// to the test binary (inside the build folder, never the system temp dir).
#[cfg(test)]
pub(crate) fn test_scratch() -> std::path::PathBuf {
    let dir = std::env::var_os("IARA_SCRATCH").map(std::path::PathBuf::from).unwrap_or_else(|| {
        std::env::current_exe().expect("test binary").parent().expect("test binary folder").join("test-scratch")
    });
    std::fs::create_dir_all(&dir).expect("test scratch folder");
    dir
}
