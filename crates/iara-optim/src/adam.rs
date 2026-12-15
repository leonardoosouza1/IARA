//! AdamW optimizer with fused GPU kernel.
//!
//! Matches PyTorch's AdamW (decoupled weight decay, non-amsgrad).
//! Uses two kernel variants from `iara-kernels/adam.hip`:
//!
//! - `adam_step_f32` — device-side step counter, fused bias correction.
//! - `adam_tick_f32` — increments the device-side step counter.
//!
//! # Usage
//!
//! ```ignore
//! let config = AdamConfig { lr: 3e-4, weight_decay: 0.01, ..Default::default() };
//! let mut optim = AdamW::new(&params, config);
//! // ... compute gradients ...
//! optim.step(&params);
//! optim.zero_grad(&params);
//! ```

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::Tensor;

// ── Config ─────────────────────────────────────────────────────────────────

/// Configuration for the AdamW optimizer.
#[derive(Debug, Clone, Copy)]
pub struct AdamConfig {
    /// Learning rate. Default: 1e-3.
    pub lr: f32,
    /// Exponential decay rate for the first moment (mean). Default: 0.9.
    pub beta1: f32,
    /// Exponential decay rate for the second moment (variance). Default: 0.999.
    pub beta2: f32,
    /// Small constant for numerical stability. Default: 1e-8.
    pub eps: f32,
    /// Decoupled weight decay coefficient. Default: 0.01.
    pub weight_decay: f32,
}

impl Default for AdamConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

// ── Trainable parameter ────────────────────────────────────────────────────

/// A trainable parameter: owns the weights and gradients on the GPU.
///
/// The optimizer maintains per-parameter `m` (first moment) and `v` (second
/// moment) buffers internally in [`AdamState`].
pub struct Param {
    /// Weight tensor (read-write by optimizer).
    pub w: Tensor,
    /// Gradient tensor (same shape as `w`).
    pub g: Tensor,
}

// ── Per-parameter optimizer state ──────────────────────────────────────────

/// First and second moment buffers for a single parameter.
struct MomentBuffers {
    /// First moment estimate (exponential moving average of gradients).
    m: Tensor,
    /// Second moment estimate (exponential moving average of squared gradients).
    v: Tensor,
}

// ── Optimizer state ────────────────────────────────────────────────────────

/// AdamW optimizer state.
///
/// Holds per-parameter moment buffers and a device-side step counter.
/// The step counter lives on the GPU so `adam_step_f32` can read it
/// without a D2H copy.
pub struct AdamW {
    /// Per-parameter moment buffers, in the same order as the params slice.
    moments: Vec<MomentBuffers>,
    /// Device-side step counter (1-element F32 tensor). Incremented each
    /// [`step`](AdamW::step) call via the `adam_tick_f32` kernel.
    step_counter: Tensor,
    /// Optimizer hyper-parameters.
    pub config: AdamConfig,
}

impl AdamW {
    /// Create a new AdamW optimizer for the given parameters.
    ///
    /// Allocates zero-filled `m` and `v` buffers (same shape as each param's
    /// weights) and a 1-element step counter on the device.
    ///
    /// # Errors
    ///
    /// Returns an error if device allocation fails.
    pub fn new(params: &[Param], config: AdamConfig) -> Result<Self, iara_tensor::TensorError> {
        let mut moments = Vec::with_capacity(params.len());
        for p in params {
            let shape = p.w.shape();
            let m = Tensor::zeros(shape, iara_tensor::DType::F32)?;
            let v = Tensor::zeros(shape, iara_tensor::DType::F32)?;
            moments.push(MomentBuffers { m, v });
        }
        let step_counter = Tensor::zeros(&[1], iara_tensor::DType::F32)?;
        Ok(Self {
            moments,
            config,
            step_counter,
        })
    }

    /// Current optimizer step (would require D2H to read).
    ///
    /// Returns the step counter tensor view for kernel dispatch.
    pub fn step_counter(&self) -> &Tensor {
        &self.step_counter
    }

    /// Perform one AdamW update step across all parameters.
    ///
    /// 1. Increments the device-side step counter via `adam_tick_f32`.
    /// 2. For each parameter, launches `adam_step_f32` which performs the
    ///    fused bias-corrected AdamW update with decoupled weight decay.
    ///
    /// An optional `lr_override` replaces `config.lr` for this step (useful
    /// for LR schedules).
    pub fn step(&mut self, params: &mut [Param], lr_override: Option<f32>, gpu: &mut GpuContext) {
        let lr = lr_override.unwrap_or(self.config.lr);
        let b1 = self.config.beta1;
        let b2 = self.config.beta2;
        let eps = self.config.eps;
        let wd = self.config.weight_decay;

        let step_ptr = GpuPtr(self.step_counter.as_f32_ptr_mut() as *mut c_void);

        // 1. Increment step counter: adam_tick_f32<<<1,1>>>(step_ptr)
        unsafe {
            gpu.adam_tick(step_ptr)
                .expect("adam_tick_f32 dispatch failed");
        }

        // 2. Per-parameter fused AdamW update.
        for (p, mom) in params.iter_mut().zip(self.moments.iter_mut()) {
            let n = p.w.len();
            let w_ptr = GpuPtr(p.w.as_f32_ptr_mut() as *mut c_void);
            let g_ptr = GpuPtr(p.g.as_f32_ptr() as *mut c_void);
            let m_ptr = GpuPtr(mom.m.as_f32_ptr_mut() as *mut c_void);
            let v_ptr = GpuPtr(mom.v.as_f32_ptr_mut() as *mut c_void);
            unsafe {
                gpu.adam_step(w_ptr, g_ptr, m_ptr, v_ptr, step_ptr, n, lr, b1, b2, eps, wd)
                    .expect("adam_step_f32 dispatch failed");
            }
        }
    }

    /// Zero all gradient tensors.
    ///
    /// Launches `fill_f32` on each parameter's gradient buffer, setting
    /// all elements to 0.0.
    pub fn zero_grad(&self, params: &mut [Param], gpu: &mut GpuContext) {
        for p in params.iter_mut() {
            let n = p.g.len();
            let g_ptr = GpuPtr(p.g.as_f32_ptr_mut() as *mut c_void);
            unsafe {
                gpu.fill_f32(g_ptr, 0.0, n)
                    .expect("fill_f32 (zero_grad) dispatch failed");
            }
        }
    }
}
