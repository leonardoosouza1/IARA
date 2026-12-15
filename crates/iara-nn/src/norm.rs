//! Normalization layers: LayerNorm and RMSNorm.

use iara_tensor::{DType, TensorView};

use crate::param::Param;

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

    /// Forward pass dispatching to the iara-kernels LayerNorm kernel.
    ///
    /// - `x`: input [N, d_model]
    /// - `y`: output [N, d_model] (pre-allocated)
    /// - `mean`: scratch [N] for per-row mean
    /// - `rstd`: scratch [N] for per-row inverse std
    pub fn forward(
        &self,
        _x: TensorView<'_>,
        _y: TensorView<'_>,
        _mean: TensorView<'_>,
        _rstd: TensorView<'_>,
    ) {
        todo!("LayerNorm::forward: dispatch to iara-kernels norm::ln_fwd")
    }

    /// Backward pass dispatching to the iara-kernels LayerNorm backward kernel.
    ///
    /// - `dy`: upstream gradient [N, d_model]
    /// - `x`: original input (from forward)
    /// - `mean`, `rstd`: saved statistics from forward
    /// - `dx`: output gradient [N, d_model]
    ///
    /// Also accumulates dweight and dbias into the parameter gradient tensors.
    pub fn backward(
        &self,
        _dy: TensorView<'_>,
        _x: TensorView<'_>,
        _mean: TensorView<'_>,
        _rstd: TensorView<'_>,
        _dx: TensorView<'_>,
    ) {
        todo!("LayerNorm::backward: dispatch to iara-kernels norm::ln_bwd + accumulate dw, db")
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

    /// Collect references to trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        vec![&self.weight]
    }

    /// Forward pass dispatching to the iara-kernels RMSNorm kernel.
    ///
    /// - `x`: input [N, d_model]
    /// - `y`: output [N, d_model] (pre-allocated)
    /// - `rstd`: scratch [N] for per-row inverse RMS
    pub fn forward(
        &self,
        _x: TensorView<'_>,
        _y: TensorView<'_>,
        _rstd: TensorView<'_>,
    ) {
        todo!("RmsNorm::forward: dispatch to iara-kernels norm::rms_fwd")
    }

    /// Backward pass dispatching to the iara-kernels RMSNorm backward kernel.
    ///
    /// - `dy`: upstream gradient [N, d_model]
    /// - `x`: original input (from forward)
    /// - `rstd`: saved statistics from forward
    /// - `dx`: output gradient [N, d_model]
    ///
    /// Also accumulates dweight into the parameter gradient tensor.
    pub fn backward(
        &self,
        _dy: TensorView<'_>,
        _x: TensorView<'_>,
        _rstd: TensorView<'_>,
        _dx: TensorView<'_>,
    ) {
        todo!("RmsNorm::backward: dispatch to iara-kernels norm::rms_bwd + accumulate dw")
    }
}
