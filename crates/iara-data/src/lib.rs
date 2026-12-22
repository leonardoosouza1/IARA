//! Data pipeline for training.
//!
//! Memory-mapped corpus files, byte-level or token-level reading,
//! random-access batching with pinned host memory and async H2D transfer.

pub mod dataset;
pub mod loader;
pub mod mmap;
pub mod tokenizer;

// ── Convenience re-exports ─────────────────────────────────────────────────

// Dataset
pub use dataset::{Batch, Dataset, TokenDataset, TokenWidth};

// Loader
pub use loader::{DataLoader, DataLoaderConfig};

// Mmap
pub use mmap::MmapFile;

// Tokenizer
pub use tokenizer::{BpeTokenizer, ByteTokenizer, DataError, Tokenizer};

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
