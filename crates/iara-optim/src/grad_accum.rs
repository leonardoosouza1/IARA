//! Gradient accumulation helper.
//!
//! When the effective batch size is larger than what fits in GPU memory, the
//! training loop splits it into micro-batches and accumulates gradients.
//! This module provides a small state machine that tracks the accumulation
//! count and dispatches the `axpy_f32` kernel from `iara-kernels/elementwise.hip`.
//!
//! # Typical usage
//!
//! ```ignore
//! let mut accum = GradAccumulator::new(4); // 4 micro-batches
//! for micro in micro_batches {
//!     let grads = forward_backward(micro);
//!     if accum.should_accumulate() {
//!         accum.accumulate(&mut grad_buf, &grads, 1.0 / 4.0);
//!     }
//!     if accum.is_ready() {
//!         optimizer.step(&mut params);
//!         optimizer.zero_grad(&mut params);
//!         accum.reset();
//!     }
//! }
//! ```

use std::ffi::c_void;
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::Tensor;

/// Gradient accumulation helper.
///
/// Tracks how many micro-batches have been accumulated and provides a
/// GPU-side `axpy` for adding scaled gradients into a buffer.
pub struct GradAccumulator {
    /// Number of micro-batches to accumulate before an optimizer step.
    accum_steps: u32,
    /// Current number of accumulated micro-batches.
    current: u32,
}

impl GradAccumulator {
    /// Create a new accumulator for `accum_steps` micro-batches.
    ///
    /// # Panics
    ///
    /// Panics if `accum_steps == 0`.
    pub fn new(accum_steps: u32) -> Self {
        assert!(accum_steps > 0, "accum_steps must be > 0");
        Self {
            accum_steps,
            current: 0,
        }
    }

    /// Number of micro-batches to accumulate.
    #[inline]
    pub fn accum_steps(&self) -> u32 {
        self.accum_steps
    }

    /// How many micro-batches have been accumulated so far.
    #[inline]
    pub fn current(&self) -> u32 {
        self.current
    }

    /// Whether another micro-batch should be accumulated (always true when
    /// `current < accum_steps`).
    #[inline]
    pub fn should_accumulate(&self) -> bool {
        self.current < self.accum_steps
    }

    /// Whether `accum_steps` micro-batches have been accumulated and the
    /// optimizer is ready to step.
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.current >= self.accum_steps
    }

    /// Increment the micro-batch counter by one.
    #[inline]
    pub fn tick(&mut self) {
        self.current += 1;
    }

    /// Reset the counter after an optimizer step.
    #[inline]
    pub fn reset(&mut self) {
        self.current = 0;
    }

    /// The scale factor for each micro-batch's gradient contribution:
    /// `1.0 / accum_steps`.
    #[inline]
    pub fn scale(&self) -> f32 {
        1.0 / self.accum_steps as f32
    }

    /// Accumulate `new_grad` into `grad_buffer` with scaling:
    ///   `grad_buffer += scale * new_grad`
    ///
    /// Uses the `axpy_f32` kernel from `iara-kernels/elementwise.hip`:
    ///   `axpy_f32<<<grid, block>>>(scale, new_grad.ptr, grad_buffer.ptr, n)`
    ///
    /// Increments the internal counter.
    ///
    /// # Panics
    ///
    /// Panics if `grad_buffer` and `new_grad` have different lengths.
    pub fn accumulate(
        &mut self,
        grad_buffer: &mut Tensor,
        new_grad: &Tensor,
        scale: f32,
        gpu: &mut GpuContext,
    ) {
        assert_eq!(
            grad_buffer.len(),
            new_grad.len(),
            "grad_buffer len {} != new_grad len {}",
            grad_buffer.len(),
            new_grad.len()
        );
        let n = grad_buffer.len();
        let dst = GpuPtr(grad_buffer.as_f32_ptr_mut() as *mut c_void);
        let src = GpuPtr(new_grad.as_f32_ptr() as *mut c_void);

        unsafe {
            gpu.axpy_f32(src, dst, scale, n)
                .expect("axpy_f32 dispatch failed");
        }
        self.current += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulator_lifecycle() {
        let mut acc = GradAccumulator::new(4);
        assert_eq!(acc.accum_steps(), 4);
        assert_eq!(acc.current(), 0);
        assert!(acc.should_accumulate());
        assert!(!acc.is_ready());
        assert!((acc.scale() - 0.25).abs() < 1e-7);

        // Simulate 4 accumulations (without actual GPU ops)
        for _ in 0..4 {
            acc.current += 1; // normally done inside accumulate()
        }
        assert!(acc.is_ready());
        assert!(!acc.should_accumulate());

        acc.reset();
        assert_eq!(acc.current(), 0);
        assert!(!acc.is_ready());
    }

    #[test]
    #[should_panic(expected = "accum_steps must be > 0")]
    fn zero_steps_panics() {
        GradAccumulator::new(0);
    }
}
