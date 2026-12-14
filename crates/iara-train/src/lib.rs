//! Training loop orchestration.
//!
//! Coordinates forward, backward, optimizer step, checkpoint, and logging.
//! Supports bf16 mixed precision with loss scaling, gradient accumulation
//! across micro-batches, and cosine warmup schedule.
