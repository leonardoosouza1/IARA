//! Fine-tuning of pretrained Qwen2-style models on one GPU.
//!
//! - [`arch`] — shapes, and where every Hugging Face tensor lives.
//! - [`model`] — whole-batch forward/backward, LoRA or full training,
//!   per-token loss weights, memory plan, AdamW.
//! - [`data`] — text windows and prompt/response examples, seeded order.
//! - [`checkpoint`] — Hugging Face weights in, adapters and merged models out.
//! - [`trainer`] — the training loop.
//! - [`tokenizer`] — the exact Qwen2 tokenisation.
//! - [`sample`] — greedy text through the inference path.
//! - [`signal`] — where a model is about to learn, read from a reference model.
//!
//! Kernels: `kernels/qwen_ft.hip` and `kernels/flash_ft.hip`.

pub mod arch;
pub mod checkpoint;
pub mod data;
pub mod gemm_rules;
pub mod half;
pub mod json;
pub mod model;
pub mod sample;
pub mod signal;
pub mod tokenizer;
pub mod trainer;
