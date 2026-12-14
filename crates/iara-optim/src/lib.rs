//! GPU-side optimizers.
//!
//! AdamW with fused kernel (update + weight decay + bias correction in one launch).
//! Gradient clipping by global norm. Mixed-precision loss scaler for bf16 training.
