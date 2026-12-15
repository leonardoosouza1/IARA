//! GPU-side optimizers for IARA training loops.
//!
//! - [`adam`] — AdamW optimizer with fused kernel (update + weight decay + bias
//!   correction in one launch).
//! - [`grad_clip`] — Gradient clipping by global L2 norm via a two-phase
//!   reduction pipeline (`sumsq_partial` + `clip_scale`).
//! - [`schedule`] — Learning rate schedules: warmup, cosine annealing, constant.
//! - [`grad_accum`] — Gradient accumulation helper for micro-batch training.

pub mod adam;
pub mod grad_accum;
pub mod grad_clip;
pub mod schedule;

// ── Convenience re-exports ─────────────────────────────────────────────────

pub use adam::{AdamConfig, AdamW, Param};
pub use grad_accum::GradAccumulator;
pub use grad_clip::{clip_by_global_norm, global_norm};
pub use schedule::{
    constant, linear_warmup, warmup_cosine, ConstantLr, LinearWarmupLr, LrSchedule, WarmupCosineLr,
};
