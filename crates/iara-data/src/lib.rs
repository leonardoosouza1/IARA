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
