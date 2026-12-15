//! Training metrics: loss, throughput, LR, step/epoch tracking.
//!
//! [`Metrics`] accumulates per-step loss and token counts, then formats
//! them for human-readable logging. No GPU dependency — all host-side math.

use std::time::Instant;

/// Training metrics accumulator.
///
/// Tracks running-average loss, token throughput, learning rate, and
/// step / epoch counters. Reset between epochs via [`reset_epoch`].
pub struct Metrics {
    // ── Step-level accumulators (reset every log interval) ─────────
    loss_sum: f64,
    loss_count: u64,

    // ── Epoch-level accumulators ───────────────────────────────────
    epoch_loss_sum: f64,
    epoch_loss_count: u64,
    epoch_tokens: u64,

    // ── Throughput timer ──────────────────────────────────────────
    epoch_start: Instant,
    interval_start: Instant,
    interval_tokens: u64,

    // ── Current state ─────────────────────────────────────────────
    /// Current optimizer step (0-indexed).
    pub step: u64,
    /// Current epoch (0-indexed).
    pub epoch: u64,
    /// Current learning rate.
    pub lr: f32,
    /// Last logged loss (bits/byte).
    pub last_loss: f64,
    /// Last logged throughput (tokens/sec).
    pub last_throughput: f64,
}

const LN2: f64 = std::f64::consts::LN_2;

impl Metrics {
    /// Create a new metrics tracker starting at step 0, epoch 0.
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            loss_sum: 0.0,
            loss_count: 0,
            epoch_loss_sum: 0.0,
            epoch_loss_count: 0,
            epoch_tokens: 0,
            epoch_start: now,
            interval_start: now,
            interval_tokens: 0,
            step: 0,
            epoch: 0,
            lr: 0.0,
            last_loss: f64::NAN,
            last_throughput: 0.0,
        }
    }

    /// Record one optimizer step's loss (in nats) and the number of
    /// tokens processed.
    pub fn record_step(&mut self, loss_nats: f64, tokens: u64) {
        self.loss_sum += loss_nats;
        self.loss_count += 1;
        self.epoch_loss_sum += loss_nats;
        self.epoch_loss_count += 1;
        self.epoch_tokens += tokens;
        self.interval_tokens += tokens;
        self.step += 1;
    }

    /// Log a step summary to stdout.
    ///
    /// Computes average loss (bits/byte) over the interval since the
    /// last call, plus throughput. Resets the interval accumulators.
    pub fn log_step(&mut self) {
        let bits = if self.loss_count > 0 {
            (self.loss_sum / self.loss_count as f64) / LN2
        } else {
            f64::NAN
        };

        let elapsed = self.interval_start.elapsed().as_secs_f64().max(1e-9);
        let tps = self.interval_tokens as f64 / elapsed;

        self.last_loss = bits;
        self.last_throughput = tps;

        println!(
            "  step {:>6}  loss {:.4} bits/byte  lr {:.3e}  {:.0} tok/s  {:.1}s",
            self.step,
            bits,
            self.lr,
            tps,
            self.epoch_start.elapsed().as_secs_f64(),
        );

        // Reset interval accumulators.
        self.loss_sum = 0.0;
        self.loss_count = 0;
        self.interval_start = Instant::now();
        self.interval_tokens = 0;
    }

    /// Log an epoch summary to stdout.
    pub fn log_epoch(&self) {
        let bits = if self.epoch_loss_count > 0 {
            (self.epoch_loss_sum / self.epoch_loss_count as f64) / LN2
        } else {
            f64::NAN
        };

        let elapsed = self.epoch_start.elapsed().as_secs_f64().max(1e-9);
        let tps = self.epoch_tokens as f64 / elapsed;

        println!(
            "epoch {:>3}  avg loss {:.4} bits/byte  {} tokens  {:.0} tok/s  {:.1}s",
            self.epoch, bits, self.epoch_tokens, tps, elapsed,
        );
    }

    /// Reset epoch-level accumulators for the next epoch.
    pub fn reset_epoch(&mut self) {
        self.epoch_loss_sum = 0.0;
        self.epoch_loss_count = 0;
        self.epoch_tokens = 0;
        self.epoch_start = Instant::now();
        self.interval_start = Instant::now();
        self.interval_tokens = 0;
        self.loss_sum = 0.0;
        self.loss_count = 0;
    }

    /// Average loss (bits/byte) for the current epoch so far.
    pub fn epoch_avg_loss(&self) -> f64 {
        if self.epoch_loss_count > 0 {
            (self.epoch_loss_sum / self.epoch_loss_count as f64) / LN2
        } else {
            f64::NAN
        }
    }

    /// Total tokens processed in the current epoch.
    pub fn epoch_total_tokens(&self) -> u64 {
        self.epoch_tokens
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

// ── Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_basic() {
        let mut m = Metrics::new();
        assert_eq!(m.step, 0);
        assert_eq!(m.epoch, 0);

        // Record a few steps.
        m.record_step(1.0, 512);
        m.record_step(0.8, 512);
        assert_eq!(m.step, 2);
        assert_eq!(m.epoch_total_tokens(), 1024);

        // Average should be (1.0 + 0.8) / 2 / ln(2) ≈ 1.298 bits/byte.
        let avg = m.epoch_avg_loss();
        assert!((avg - 0.9 / LN2).abs() < 0.01, "avg = {avg}");
    }

    #[test]
    fn metrics_reset_epoch() {
        let mut m = Metrics::new();
        m.record_step(1.0, 100);
        m.record_step(0.5, 100);
        m.epoch = 0;

        m.reset_epoch();
        m.epoch += 1;

        assert_eq!(m.epoch, 1);
        assert_eq!(m.epoch_total_tokens(), 0);
        assert!(m.epoch_avg_loss().is_nan());
    }

    #[test]
    fn metrics_log_step_does_not_panic() {
        let mut m = Metrics::new();
        m.record_step(0.7, 256);
        m.lr = 3e-4;
        m.log_step();
        // After logging, interval accumulators should be reset.
        assert_eq!(m.loss_count, 0);
    }

    #[test]
    fn metrics_log_epoch_does_not_panic() {
        let m = Metrics::new();
        m.log_epoch();
    }
}
