//! Activation function wrappers dispatching to iara-kernels.

use iara_tensor::TensorView;

/// Supported activation functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// GELU (Gaussian Error Linear Unit), erf variant.
    Gelu,
    /// SiLU / Swish: x * sigmoid(x).
    Silu,
    /// SwiGLU: SiLU(gate) * up (used in LLaMA/Qwen MLP).
    Swiglu,
}

/// Apply GELU activation in-place.
///
/// Dispatches to the iara-kernels GELU kernel. `pre_act` is saved for the backward.
/// - `x`: input/output tensor (overwritten with GELU(x))
/// - `pre_act`: scratch to save pre-activation values for backward
pub fn gelu_forward(_x: TensorView<'_>, _pre_act: TensorView<'_>) {
    todo!("gelu_forward: dispatch to iara-kernels activation::gelu_fwd")
}

/// GELU backward: dx = dy * gelu'(pre_act).
///
/// - `pre_act`: saved pre-activation values from forward
/// - `dy`: upstream gradient (overwritten with dx)
pub fn gelu_backward(_pre_act: TensorView<'_>, _dy: TensorView<'_>) {
    todo!("gelu_backward: dispatch to iara-kernels activation::gelu_bwd")
}

/// Apply SiLU activation in-place.
///
/// - `x`: input/output tensor (overwritten with SiLU(x))
/// - `pre_act`: scratch to save pre-activation values for backward
pub fn silu_forward(_x: TensorView<'_>, _pre_act: TensorView<'_>) {
    todo!("silu_forward: dispatch to iara-kernels activation::silu_fwd")
}

/// SiLU backward: dx = dy * silu'(pre_act).
///
/// - `pre_act`: saved pre-activation values from forward
/// - `dy`: upstream gradient (overwritten with dx)
pub fn silu_backward(_pre_act: TensorView<'_>, _dy: TensorView<'_>) {
    todo!("silu_backward: dispatch to iara-kernels activation::silu_bwd")
}

/// SwiGLU forward: out = SiLU(gate) * up.
///
/// - `gate`: gate input [N, d_ff] (overwritten with SiLU(gate))
/// - `up`: up-projection input [N, d_ff]
/// - `out`: output [N, d_ff]
/// - `pre_act`: scratch to save gate pre-activation
pub fn swiglu_forward(
    _gate: TensorView<'_>,
    _up: TensorView<'_>,
    _out: TensorView<'_>,
    _pre_act: TensorView<'_>,
) {
    todo!("swiglu_forward: dispatch to iara-kernels activation::swiglu_fwd")
}

/// SwiGLU backward.
///
/// - `dout`: upstream gradient [N, d_ff]
/// - `gate_pre_act`: saved gate pre-activation
/// - `up`: saved up-projection input
/// - `dgate`: output gradient for gate path [N, d_ff]
/// - `dup`: output gradient for up path [N, d_ff]
pub fn swiglu_backward(
    _dout: TensorView<'_>,
    _gate_pre_act: TensorView<'_>,
    _up: TensorView<'_>,
    _dgate: TensorView<'_>,
    _dup: TensorView<'_>,
) {
    todo!("swiglu_backward: dispatch to iara-kernels activation::swiglu_bwd")
}
