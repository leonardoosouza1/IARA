//! Normalization layers: LayerNorm and RMSNorm.
//! Dispatch forward/backward to iara-kernels via GpuContext.

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::{DType, TensorView};

use crate::param::Param;

fn vptr(v: TensorView<'_>) -> GpuPtr {
    GpuPtr(v.ptr() as *mut c_void)
}

fn pptr(p: &Param) -> GpuPtr {
    GpuPtr(p.weight().ptr() as *mut c_void)
}

fn gptr(p: &Param) -> GpuPtr {
    GpuPtr(p.grad().ptr() as *mut c_void)
}

/// LayerNorm: y = gain * (x - mean) / sqrt(var + eps) + bias.
///
/// Parameters: gain (weight) and bias, both shape `[d_model]`.
/// Forward stores mean and inverse-std for the backward pass.
pub struct LayerNorm {
    /// Gain parameter (multiplicative), shape [1, d_model].
    pub weight: Param,
    /// Bias parameter (additive), shape [1, d_model].
    pub bias: Param,
    /// Epsilon for numerical stability.
    pub eps: f32,
    /// Model dimension.
    pub d_model: usize,
}

impl LayerNorm {
    /// Create a new LayerNorm with ones for weight and zeros for bias.
    pub fn new(name: &str, d_model: usize, eps: f32, dtype: DType) -> Self {
        Self {
            weight: Param::ones(format!("{name}.weight"), &[1, d_model], dtype),
            bias: Param::new(format!("{name}.bias"), &[1, d_model], dtype),
            eps,
            d_model,
        }
    }

    /// Collect references to trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        vec![&self.weight, &self.bias]
    }

    /// Collect mutable references to trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        vec![&mut self.weight, &mut self.bias]
    }

    /// Forward pass: y = gain * (x - mean) / sqrt(var + eps) + bias.
    ///
    /// - `x`: input [N, d_model]
    /// - `y`: output [N, d_model] (pre-allocated)
    /// - `mean`: scratch [N] for per-row mean
    /// - `rstd`: scratch [N] for per-row inverse std
    pub fn forward(
        &self,
        gpu: &mut GpuContext,
        x: TensorView<'_>,
        y: TensorView<'_>,
        mean: TensorView<'_>,
        rstd: TensorView<'_>,
    ) {
        let rows = x.len() / self.d_model;
        unsafe {
            gpu.ln_fwd(
                vptr(x), vptr(y), pptr(&self.weight), pptr(&self.bias),
                vptr(mean), vptr(rstd), rows, self.d_model, self.eps,
            ).expect("LayerNorm::forward");
        }
    }

    /// Backward pass: compute dx and accumulate dweight, dbias.
    ///
    /// - `dy`: upstream gradient [N, d_model]
    /// - `x`: original input (from forward)
    /// - `mean`, `rstd`: saved statistics from forward
    /// - `dx`: output gradient [N, d_model]
    pub fn backward(
        &mut self,
        gpu: &mut GpuContext,
        dy: TensorView<'_>,
        x: TensorView<'_>,
        mean: TensorView<'_>,
        rstd: TensorView<'_>,
        dx: TensorView<'_>,
    ) {
        let rows = x.len() / self.d_model;
        let d = self.d_model;
        unsafe {
            gpu.ln_bwd(
                vptr(dy), vptr(x), vptr(mean), vptr(rstd), pptr(&self.weight),
                vptr(dx), vptr(dx), rows, d, false,
            ).expect("LayerNorm::backward: dx");
            gpu.norm_bwd_gb(
                vptr(dy), vptr(x), vptr(mean), vptr(rstd),
                gptr(&self.weight), gptr(&self.bias), rows, d,
            ).expect("LayerNorm::backward: dw/db");
        }
    }
}

/// RMSNorm: y = gain * x / sqrt(mean(x^2) + eps).
///
/// No centering (no mean subtraction), no bias. Used in LLaMA / Qwen style models.
pub struct RmsNorm {
    /// Gain parameter (multiplicative), shape [1, d_model].
    pub weight: Param,
    /// Epsilon for numerical stability.
    pub eps: f32,
    /// Model dimension.
    pub d_model: usize,
}

impl RmsNorm {
    /// Create a new RMSNorm with ones for weight.
    pub fn new(name: &str, d_model: usize, eps: f32, dtype: DType) -> Self {
        Self {
            weight: Param::ones(format!("{name}.weight"), &[1, d_model], dtype),
            eps,
            d_model,
        }
    }

    /// Create an inference-only RMSNorm (no grad/m/v to save VRAM).
    pub fn new_inference(name: &str, d_model: usize, eps: f32, dtype: DType) -> Self {
        Self {
            weight: Param::ones_inference_only(format!("{name}.weight"), &[1, d_model], dtype),
            eps,
            d_model,
        }
    }

    /// Return a GPU pointer to the weight (gain) buffer.
    pub fn weight_ptr(&self) -> GpuPtr {
        pptr(&self.weight)
    }

    /// Collect references to trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        vec![&self.weight]
    }

    /// Collect mutable references to trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        vec![&mut self.weight]
    }

    /// Forward pass: y = weight * x / rms(x).
    ///
    /// - `x`: input [N, d_model]
    /// - `y`: output [N, d_model] (pre-allocated)
    /// - `rstd`: scratch [N] for per-row inverse RMS
    pub fn forward(
        &self,
        gpu: &mut GpuContext,
        x: TensorView<'_>,
        y: TensorView<'_>,
        rstd: TensorView<'_>,
    ) {
        let rows = x.len() / self.d_model;
        unsafe {
            gpu.rms_norm_fwd(
                vptr(x), vptr(y), pptr(&self.weight), vptr(rstd),
                rows, self.d_model, self.eps,
            ).expect("RmsNorm::forward");
        }
    }

    /// Backward pass: compute dx and accumulate dweight.
    ///
    /// - `dy`: upstream gradient [N, d_model]
    /// - `x`: original input (from forward)
    /// - `rstd`: saved statistics from forward
    /// - `dx`: output gradient [N, d_model]
    pub fn backward(
        &mut self,
        gpu: &mut GpuContext,
        dy: TensorView<'_>,
        x: TensorView<'_>,
        rstd: TensorView<'_>,
        dx: TensorView<'_>,
    ) {
        let rows = x.len() / self.d_model;
        let d = self.d_model;
        unsafe {
            gpu.rms_norm_bwd(
                vptr(dy), vptr(x), pptr(&self.weight), vptr(rstd),
                vptr(dx), rows, d, false,
            ).expect("RmsNorm::backward: dx");
            // Accumulate weight (gain) gradient. RMSNorm has no mean and no bias,
            // so pass null pointers — the kernel handles this case.
            gpu.norm_bwd_gb(
                vptr(dy), vptr(x),
                GpuPtr::null(), // no mean for RMSNorm
                vptr(rstd),
                gptr(&self.weight),
                GpuPtr::null(), // no bias for RMSNorm
                rows, d,
            ).expect("RmsNorm::backward: dweight");
        }
    }
}
