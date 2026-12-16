//! Training loop orchestration.
//!
//! Coordinates forward, backward, optimizer step, checkpoint, and logging.
//! Supports bf16 mixed precision with loss scaling, gradient accumulation
//! across micro-batches, and cosine warmup schedule.
//!
//! # Modules
//!
//! - [`config`] — `TrainConfig` with TOML serialization (no serde).
//! - [`trainer`] — `Trainer` struct: main training loop, resume, checkpoint.
//! - [`metrics`] — Loss, throughput, LR tracking with formatted logging.
//! - [`init`] — Deterministic model initialization (Kaiming uniform, N(0,1)).
//! - [`model`] — `TransformerModel`: embeddings + block stack + head, forward/backward.

pub mod config;
pub mod hf_config;
pub mod hf_loader;
pub mod init;
pub mod metrics;
pub mod model;
pub mod trainer;

// ── Convenience re-exports ──────────────────────────────────────────────

pub use config::{
    ConfigError, DataConfig, HardwareConfig, LrScheduleConfig, TokenFormat, TrainConfig, TrainingConfig,
};
pub use hf_config::HfModelConfig;
pub use hf_loader::HfLoader;
pub use init::{
    create_blocks, create_blocks_inference, init_model, init_model_flat, kaiming_uniform, model_param_specs, Rng,
    ParamKind, ParamSpec,
};
pub use metrics::Metrics;
pub use model::{KvCache, ModelBuffers, TransformerModel};
pub use trainer::{LogRecord, TrainError, TrainResult, Trainer};
