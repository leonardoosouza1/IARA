//! Neural network building blocks for IARA.
//!
//! Each layer implements forward and backward passes on GPU tensors
//! (via `iara-hip` BLAS and `iara-kernels`). Layers are composable:
//! a transformer block is Attention + MLP + LayerNorm/RMSNorm.
//!
//! # Modules
//!
//! - [`param`] — Trainable parameter (weight + gradient + Adam state)
//! - [`linear`] — Fully-connected layer (GEMM-based)
//! - [`norm`] — LayerNorm and RMSNorm
//! - [`rope`] — Rotary Position Embedding (RoPE)
//! - [`activation`] — GELU, SiLU, SwiGLU wrappers
//! - [`attention`] — Multi-head causal self-attention with GQA/MQA support
//! - [`mlp`] — MLP feed-forward blocks (standard + SwiGLU)
//! - [`transformer`] — TransformerBlock and Layout
//! - [`reference`] — CPU f64 oracle for gradient testing (test-only)

pub mod param;
pub mod linear;
pub mod norm;
pub mod rope;
pub mod activation;
pub mod attention;
pub mod mlp;
pub mod transformer;

#[cfg(test)]
pub mod reference;

#[cfg(all(test, feature = "gpu-tests"))]
mod reference_gpu;

// ── Convenience re-exports ──────────────────────────────────────────────────

pub use param::Param;
pub use linear::{Linear, QuantType, QuantWeight};
pub use norm::{LayerNorm, RmsNorm};
pub use rope::RoPE;
pub use activation::Activation;
pub use attention::{Attention, repeat_kv, reduce_kv};
pub use mlp::{Mlp, SwigluMlp};
pub use transformer::{Layout, NormType, TransformerBlock};
