//! Activation function wrappers dispatching to iara-kernels via GpuContext.

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::TensorView;

/// Supported activation functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// GELU (Gaussian Error Linear Unit), tanh approximation.
    Gelu,
    /// SiLU / Swish: x * sigmoid(x).
    Silu,
    /// SwiGLU: SiLU(gate) * up (used in LLaMA/Qwen MLP).
    Swiglu,
}

fn vptr(v: TensorView<'_>) -> GpuPtr {
    GpuPtr(v.ptr() as *mut c_void)
}

/// Apply GELU activation: out = gelu(x). Saves pre-activation for backward.
///
/// - `x`: input [N] (read-only by kernel)
/// - `out`: output [N] (overwritten with gelu(x))
/// - `pre_act`: scratch [N] to save x for backward
pub fn gelu_forward(gpu: &mut GpuContext, x: TensorView<'_>, out: TensorView<'_>, pre_act: TensorView<'_>) {
    let n = x.len();
    let x_ptr = vptr(x);
    let out_ptr = vptr(out);
    let pre_ptr = vptr(pre_act);
    unsafe {
        gpu.copy_d2d(x_ptr, pre_ptr, n * 4).expect("gelu_fwd: save pre_act");
        gpu.gelu_fwd(x_ptr, out_ptr, n).expect("gelu_fwd: kernel");
    }
}

/// GELU backward: dx = dy * gelu'(pre_act).
pub fn gelu_backward(gpu: &mut GpuContext, pre_act: TensorView<'_>, dy: TensorView<'_>, dx: TensorView<'_>) {
    let n = dy.len();
    unsafe {
        gpu.gelu_bwd(vptr(pre_act), vptr(dy), vptr(dx), n).expect("gelu_bwd: kernel");
    }
}

/// Apply SiLU activation: out = x * sigmoid(x). Saves pre-activation for backward.
///
/// - `x`: input [N]
/// - `out`: output [N]
/// - `pre_act`: scratch [N] to save x for backward
pub fn silu_forward(gpu: &mut GpuContext, x: TensorView<'_>, out: TensorView<'_>, pre_act: TensorView<'_>) {
    let n = x.len();
    let x_ptr = vptr(x);
    let out_ptr = vptr(out);
    let pre_ptr = vptr(pre_act);
    unsafe {
        gpu.copy_d2d(x_ptr, pre_ptr, n * 4).expect("silu_fwd: save pre_act");
        gpu.silu_fwd(x_ptr, out_ptr, n).expect("silu_fwd: kernel");
    }
}

/// SiLU backward: dx = dy * silu'(pre_act).
pub fn silu_backward(gpu: &mut GpuContext, pre_act: TensorView<'_>, dy: TensorView<'_>, dx: TensorView<'_>) {
    let n = dy.len();
    unsafe {
        gpu.silu_bwd(vptr(pre_act), vptr(dy), vptr(dx), n).expect("silu_bwd: kernel");
    }
}

/// SwiGLU forward: out = SiLU(gate) * up.
///
/// Uses the fused kernel (`fused_swiglu_save`) that saves the gate
/// pre-activation and computes silu(gate)*up in a single launch,
/// eliminating a separate D2D copy.
///
/// - `gate`: gate input [N, d_ff]
/// - `up`: up-projection input [N, d_ff]
/// - `out`: output [N, d_ff]
/// - `pre_act`: scratch [N, d_ff] to save gate for backward
pub fn swiglu_forward(
    gpu: &mut GpuContext,
    gate: TensorView<'_>,
    up: TensorView<'_>,
    out: TensorView<'_>,
    pre_act: TensorView<'_>,
) {
    let n = gate.len();
    unsafe {
        gpu.fused_swiglu_save(vptr(gate), vptr(up), vptr(out), vptr(pre_act), n)
            .expect("fused_swiglu_save: kernel");
    }
}

/// SwiGLU backward: compute dgate and dup from dout.
///
/// - `dout`: upstream gradient [N, d_ff]
/// - `gate_pre_act`: saved gate pre-activation from forward
/// - `up`: saved up-projection from forward
/// - `dgate`: output gradient for gate path [N, d_ff]
/// - `dup`: output gradient for up path [N, d_ff]
pub fn swiglu_backward(
    gpu: &mut GpuContext,
    dout: TensorView<'_>,
    gate_pre_act: TensorView<'_>,
    up: TensorView<'_>,
    dgate: TensorView<'_>,
    dup: TensorView<'_>,
) {
    let n = dout.len();
    unsafe {
        gpu.swiglu_bwd(
            vptr(gate_pre_act), vptr(up), vptr(dout),
            vptr(dgate), vptr(dup), n,
        ).expect("swiglu_bwd: kernel");
    }
}
