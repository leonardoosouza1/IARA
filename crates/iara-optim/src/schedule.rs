//! Learning rate schedules: warmup, cosine decay, constant, linear warmup.
//!
//! These are pure-math functions — no GPU, no allocation. Use them from the
//! training loop to compute the LR for each step, then pass it into
//! [`AdamW::step`](crate::adam::AdamW).

use std::f64::consts::PI;

// ── Standalone functions ───────────────────────────────────────────────────

/// Warmup + cosine annealing schedule.
///
/// During the first `warmup_steps`, LR ramps linearly from `lr_min` to
/// `lr_max`. After warmup, LR decays from `lr_max` to `lr_min` following a
/// half-cosine curve over the remaining `total_steps - warmup_steps` steps.
///
/// Returns `lr_min` for `step >= total_steps`.
///
/// # Panics
///
/// Panics if `warmup_steps > total_steps` or `total_steps == 0`.
pub fn warmup_cosine(step: u64, warmup_steps: u64, total_steps: u64, lr_max: f32, lr_min: f32) -> f32 {
    assert!(total_steps > 0, "total_steps must be > 0");
    assert!(warmup_steps <= total_steps, "warmup_steps ({warmup_steps}) > total_steps ({total_steps})");

    if step < warmup_steps {
        // Linear warmup: lr_min + (lr_max - lr_min) * (step + 1) / warmup_steps
        let progress = (step + 1) as f64 / warmup_steps as f64;
        (lr_min as f64 + (lr_max as f64 - lr_min as f64) * progress) as f32
    } else if step >= total_steps {
        lr_min
    } else {
        // Cosine decay from lr_max to lr_min over the post-warmup phase.
        let decay_steps = (total_steps - warmup_steps) as f64;
        let progress = (step - warmup_steps) as f64 / decay_steps;
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        (lr_min as f64 + (lr_max as f64 - lr_min as f64) * cosine) as f32
    }
}

/// Constant learning rate (identity schedule).
#[inline]
pub fn constant(lr: f32) -> f32 {
    lr
}

/// Linear warmup only: ramps from 0 to `lr_max` over `warmup_steps`.
///
/// After warmup, returns `lr_max` unchanged.
pub fn linear_warmup(step: u64, warmup_steps: u64, lr_max: f32) -> f32 {
    if warmup_steps == 0 || step >= warmup_steps {
        lr_max
    } else {
        let progress = (step + 1) as f64 / warmup_steps as f64;
        (lr_max as f64 * progress) as f32
    }
}

// ── Trait ───────────────────────────────────────────────────────────────────

/// A learning rate schedule: given the current optimiser step, returns the LR.
pub trait LrSchedule {
    /// Compute the learning rate for `step` (0-indexed).
    fn get_lr(&self, step: u64) -> f32;
}

/// Constant LR schedule.
pub struct ConstantLr {
    pub lr: f32,
}

impl LrSchedule for ConstantLr {
    #[inline]
    fn get_lr(&self, _step: u64) -> f32 {
        self.lr
    }
}

/// Linear warmup schedule (stays at `lr_max` after warmup).
pub struct LinearWarmupLr {
    pub warmup_steps: u64,
    pub lr_max: f32,
}

impl LrSchedule for LinearWarmupLr {
    fn get_lr(&self, step: u64) -> f32 {
        linear_warmup(step, self.warmup_steps, self.lr_max)
    }
}

/// Warmup + cosine annealing schedule.
pub struct WarmupCosineLr {
    pub warmup_steps: u64,
    pub total_steps: u64,
    pub lr_max: f32,
    pub lr_min: f32,
}

impl LrSchedule for WarmupCosineLr {
    fn get_lr(&self, step: u64) -> f32 {
        warmup_cosine(step, self.warmup_steps, self.total_steps, self.lr_max, self.lr_min)
    }
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_returns_same() {
        assert_eq!(constant(3e-4), 3e-4);
    }

    #[test]
    fn linear_warmup_ramps() {
        // step 0 → 1/10 of lr_max, step 9 → lr_max
        let lr = linear_warmup(0, 10, 1e-3);
        assert!((lr - 1e-4).abs() < 1e-7, "step 0 got {lr}");

        let lr = linear_warmup(9, 10, 1e-3);
        assert!((lr - 1e-3).abs() < 1e-7, "step 9 got {lr}");

        // After warmup
        let lr = linear_warmup(100, 10, 1e-3);
        assert_eq!(lr, 1e-3);
    }

    #[test]
    fn linear_warmup_zero_steps() {
        assert_eq!(linear_warmup(0, 0, 1e-3), 1e-3);
    }

    #[test]
    fn cosine_boundaries() {
        let lr_max = 1e-3_f32;
        let lr_min = 1e-4_f32;
        let total = 100;
        let warmup = 10;

        // End of warmup → lr_max
        let lr = warmup_cosine(warmup, warmup, total, lr_max, lr_min);
        // At step=warmup, progress=0, cos(0)=1 → cosine=1.0 → lr_max
        assert!((lr - lr_max).abs() < 1e-7, "at warmup end: got {lr}");

        // End of training → lr_min
        let lr = warmup_cosine(total - 1, warmup, total, lr_max, lr_min);
        // At last step, progress = (total-1-warmup)/(total-warmup) ≈ 1
        // cos(pi) = -1 → cosine ≈ 0 → lr_min
        assert!((lr - lr_min).abs() < 1e-5, "at end: got {lr}");

        // Past total → lr_min
        let lr = warmup_cosine(total + 10, warmup, total, lr_max, lr_min);
        assert_eq!(lr, lr_min);
    }

    #[test]
    fn cosine_midpoint() {
        let lr_max = 1.0_f32;
        let lr_min = 0.0_f32;
        let total = 100;
        let warmup = 0;

        // Midpoint: step=50, progress=0.5, cos(pi*0.5)=0 → cosine=0.5
        let lr = warmup_cosine(50, warmup, total, lr_max, lr_min);
        assert!((lr - 0.5).abs() < 1e-5, "midpoint got {lr}");
    }

    #[test]
    fn trait_dispatches() {
        let sched = WarmupCosineLr {
            warmup_steps: 10,
            total_steps: 100,
            lr_max: 1e-3,
            lr_min: 1e-4,
        };
        let lr0 = sched.get_lr(0);
        let lr_end = sched.get_lr(100);
        assert!(lr0 < 1e-3);
        assert_eq!(lr_end, 1e-4);
    }
}
