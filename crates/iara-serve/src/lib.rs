//! HTTP inference server for IARA.
//!
//! Load a trained model, accept prompts via HTTP, generate and stream tokens.
//! Compatible with OpenAI-style `/v1/completions` and `/v1/chat/completions`
//! endpoints for easy integration with existing tooling.
//!
//! # Modules
//!
//! - [`sampling`] — Pure Rust sampling: temperature, softmax, top-K, top-P,
//!   deterministic xorshift64 PRNG, multinomial sampling.
//! - [`generate`] — Autoregressive text generation loop with configurable
//!   parameters and a `ForwardPass` trait for model abstraction.
//! - [`server`] — Minimal HTTP/1.1 server (pure Rust TCP, no external crates).
//!   Parses requests, routes to handlers, builds JSON responses by hand.
//! - [`model_server`] — Model loading and serving state. Wraps checkpoint
//!   loading, layout, and the generation pipeline into a single struct.
//! - [`qmodel`] — Quantised decoder engine (Qwen2, Qwen3, Llama): GGUF tensors run
//!   in their file encoding.
//! - [`qpack`] — Repacking of ggml blocks into the layout of `qinfer.hip`.

pub mod sampling;
pub mod generate;
pub mod server;
pub mod model_server;
pub mod qmodel;
pub mod qpack;

// ── Convenience re-exports ──────────────────────────────────────────────────

pub use sampling::{Rng, temperature_scale, softmax, top_k, top_p, sample_multinomial, sample_token};
pub use generate::{GenerateConfig, ForwardPass, SpeculativeForwardPass, SpeculativeResult, generate, generate_speculative, generate_streaming};
pub use server::{ServerConfig, serve};
pub use model_server::{ModelServer, CompletionResult, SpeculativeCompletionResult};
pub use qmodel::{QuantConfig, QuantModel, WaveTuning, WeightSource};
pub use qpack::QType;
