//! BRASA — Byte-Raw Adaptive Sequence Architecture.
//!
//! A byte-level language model with stress-guided adaptive resolution.
//! Starts at the atomic level (raw bytes, vocab 256) and adapts its
//! resolution dynamically: grouping bytes where confident, keeping
//! byte-level detail where uncertain.
//!
//! # Architecture (F0 — no pooling)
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
//! - **F0** (this): byte + conv n-gram + bit-aware, standard transformer
//! - **F1** (future): funnel with fixed pooling schedule
//! - **F2** (future): BRASA soft pooling (entropy-guided)
//! - **F3** (future): Garimpo threshold + metabolismo pruning
//! - **F4** (future): vocab evolution during training
//!
//! # Key difference from ByT5 / MegaByte
//!
//! Those use a FIXED byte vocab. BRASA (F2+) adapts: the model decides
//! where to zoom in (byte level) and where to zoom out (merge).
//! F0 establishes the byte baseline with bit-aware embeddings.

pub mod arch;
pub mod batched;
pub mod byte_embed;
pub mod cache;
pub mod conv_ngram;
pub mod config;
pub mod data;
pub mod garimpo;
pub mod gemm_plan;
pub mod generate;
pub mod hippo;
pub mod memory;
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
pub use trainer::{BrasaTrainConfig, BrasaTrainer, BrasaMetrics};
