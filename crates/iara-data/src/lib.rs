//! Data pipeline for training.
//!
//! Memory-mapped corpus files, byte-level or token-level reading,
//! random-access batching with pinned host memory and async H2D transfer.
