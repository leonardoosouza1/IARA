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
