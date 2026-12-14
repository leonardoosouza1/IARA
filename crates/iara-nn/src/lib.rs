//! Neural network building blocks.
//!
//! Each layer implements forward and backward passes on GPU tensors.
//! Layers are composable: a transformer block is Attention + MLP + LayerNorm.
