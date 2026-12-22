//! BRASA — Byte-Raw Adaptive Sequence Architecture.
//!
//! A byte-level language model with stress-guided adaptive resolution.
//! Starts at the atomic level (raw bytes, vocab 256) and adapts its
//! resolution dynamically: grouping bytes where confident, keeping
//! byte-level detail where uncertain.
//!
//! # Architecture (base path; options below add to it)
//!
//! ```text
//! Raw UTF-8 bytes
//!      |
//!      v
//! ByteEmbed (256 lookup + 8 bit features -> d_model)
//!      |
//!      v
//! ConvNgram (causal conv k=3,5,7 -> gate -> d_model)
//!      |
//!      v
//! N x TransformerBlock (RMSNorm + GQA + SwiGLU)
//!      |
//!      v
//! RMSNorm -> Linear(d_model, 256) -> logits
//! ```
//!
//! # Phases
//!
//! - **F0** (done): byte + conv n-gram + bit-aware, standard transformer
//! - Implemented beside it: word/phrase reading scales with boundaries from a
//!   frozen surprise table (`arch.rs`, `surprise.rs`; no learned pooling),
//!   Garimpo-guided training (`garimpo.rs`), stress arms (`stress.rs`)
//! - **F2** (not built): soft pooling guided by entropy
//! - **F4** (not built): vocab evolution during training
//!
//! # Key difference from ByT5 / MegaByte
//!
//! Those use a FIXED byte vocab. BRASA (F2+) adapts: the model decides
//! where to zoom in (byte level) and where to zoom out (merge).
//! F0 establishes the byte baseline with bit-aware embeddings.

pub mod arch;
pub mod batched;
pub mod byte_embed;
pub mod answer_memory;
pub mod bank_voice;
pub mod bank_mix;
pub mod nav_voice;
pub mod nav_recall;
pub mod byte_memory;
pub mod cache;
pub mod conv_ngram;
pub mod config;
pub mod contracts;
pub mod data;
pub mod garimpo;
pub mod gemm_plan;
pub mod generate;
pub mod hippo;
pub mod memory;
pub mod mc_exam;
pub mod memory_eval;
pub mod precision;
pub mod model;
pub mod probe;
pub mod resume;
pub mod side;
pub mod stress;
pub mod surprise;
pub mod trainer;
pub mod twins;

pub use config::BrasaConfig;
pub use data::{ByteBatch, ByteDataset, ByteLoader};
pub use memory::{KeyKind, MemoryConfig};
pub use model::BrasaModel;
pub use trainer::{BrasaTrainConfig, BrasaTrainer, BrasaMetrics, LrSchedule};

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
