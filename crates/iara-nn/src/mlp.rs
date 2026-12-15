//! MLP (feed-forward) blocks for transformer architectures.
//!
//! Two variants:
//! - Standard: Linear -> GELU -> Linear
//! - SwiGLU (LLaMA/Qwen): gate + up Linears -> SwiGLU -> down Linear

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::{DType, TensorView};

use crate::activation::{self, Activation};
use crate::linear::Linear;
use crate::param::Param;

/// Standard MLP block: fc1 -> activation -> fc2.
///
/// fc1 projects from d_model to d_ff, fc2 projects back from d_ff to d_model.
pub struct Mlp {
    /// Up-projection: [d_ff, d_model].
    pub fc1: Linear,
    /// Down-projection: [d_model, d_ff].
    pub fc2: Linear,
    /// Activation function between fc1 and fc2.
    pub activation: Activation,
    /// Model dimension.
    pub d_model: usize,
    /// Feed-forward intermediate dimension.
    pub d_ff: usize,
}

impl Mlp {
    /// Create a new standard MLP block.
    pub fn new(name: &str, d_model: usize, d_ff: usize, activation: Activation, bias: bool, dtype: DType) -> Self {
        Self {
            fc1: Linear::new(&format!("{name}.fc1"), d_model, d_ff, bias, dtype),
            fc2: Linear::new(&format!("{name}.fc2"), d_ff, d_model, bias, dtype),
            activation,
            d_model,
            d_ff,
        }
    }

    /// Collect references to all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        let mut ps = self.fc1.params();
        ps.extend(self.fc2.params());
        ps
    }

    /// Collect mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut ps = self.fc1.params_mut();
        ps.extend(self.fc2.params_mut());
        ps
    }

    /// Forward pass: fc1 -> activation -> fc2.
    ///
    /// - `x`: input [N, d_model]
    /// - `hidden`: scratch [N, d_ff] for intermediate activations
    /// - `pre_act`: scratch [N, d_ff] for pre-activation (saved for backward)
    /// - `out`: output [N, d_model]
    pub fn forward(
        &self,
        gpu: &mut GpuContext,
        x: TensorView<'_>,
        hidden: TensorView<'_>,
        pre_act: TensorView<'_>,
        out: TensorView<'_>,
    ) {
        self.fc1.forward(gpu, x, hidden);
        match self.activation {
            Activation::Gelu => activation::gelu_forward(gpu, hidden, hidden, pre_act),
            Activation::Silu => activation::silu_forward(gpu, hidden, hidden, pre_act),
            Activation::Swiglu => panic!("use SwigluMlp for SwiGLU activation"),
        }
        self.fc2.forward(gpu, hidden, out);
    }

    /// Backward pass.
    ///
    /// - `x`: original input from forward
    /// - `hidden`: activated hidden state from forward
    /// - `pre_act`: pre-activation values from forward
    /// - `dy`: upstream gradient [N, d_model]
    /// - `dx`: output gradient [N, d_model]
    /// - `d_hidden`: scratch [N, d_ff]
    pub fn backward(
        &self,
        gpu: &mut GpuContext,
        x: TensorView<'_>,
        hidden: TensorView<'_>,
        pre_act: TensorView<'_>,
        dy: TensorView<'_>,
        dx: TensorView<'_>,
        d_hidden: TensorView<'_>,
    ) {
        self.fc2.backward(gpu, hidden, dy, Some(d_hidden));
        match self.activation {
            Activation::Gelu => activation::gelu_backward(gpu, pre_act, d_hidden, d_hidden),
            Activation::Silu => activation::silu_backward(gpu, pre_act, d_hidden, d_hidden),
            Activation::Swiglu => panic!("use SwigluMlp for SwiGLU activation"),
        }
        self.fc1.backward(gpu, x, d_hidden, Some(dx));
    }
}

/// SwiGLU MLP block: gate_proj + up_proj -> SwiGLU -> down_proj.
///
/// Used in LLaMA, Qwen, Mistral. The intermediate dimension is typically 8/3 * d_model.
/// gate_proj and up_proj are [d_ff, d_model], down_proj is [d_model, d_ff].
pub struct SwigluMlp {
    /// Gate projection: [d_ff, d_model].
    pub gate_proj: Linear,
    /// Up projection: [d_ff, d_model].
    pub up_proj: Linear,
    /// Down projection: [d_model, d_ff].
    pub down_proj: Linear,
    /// Model dimension.
    pub d_model: usize,
    /// Feed-forward intermediate dimension.
    pub d_ff: usize,
}

impl SwigluMlp {
    /// Create a new SwiGLU MLP block.
    pub fn new(name: &str, d_model: usize, d_ff: usize, bias: bool, dtype: DType) -> Self {
        Self {
            gate_proj: Linear::new(&format!("{name}.gate_proj"), d_model, d_ff, bias, dtype),
            up_proj: Linear::new(&format!("{name}.up_proj"), d_model, d_ff, bias, dtype),
            down_proj: Linear::new(&format!("{name}.down_proj"), d_ff, d_model, bias, dtype),
            d_model,
            d_ff,
        }
    }

    /// Inference-only SwigluMlp (no grad/m/v to save VRAM).
    pub fn new_inference(name: &str, d_model: usize, d_ff: usize, bias: bool, dtype: DType) -> Self {
        Self {
            gate_proj: Linear::new_inference(&format!("{name}.gate_proj"), d_model, d_ff, bias, dtype),
            up_proj: Linear::new_inference(&format!("{name}.up_proj"), d_model, d_ff, bias, dtype),
            down_proj: Linear::new_inference(&format!("{name}.down_proj"), d_ff, d_model, bias, dtype),
            d_model,
            d_ff,
        }
    }

    /// Collect references to all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        let mut ps = self.gate_proj.params();
        ps.extend(self.up_proj.params());
        ps.extend(self.down_proj.params());
        ps
    }

    /// Collect mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut ps = self.gate_proj.params_mut();
        ps.extend(self.up_proj.params_mut());
        ps.extend(self.down_proj.params_mut());
        ps
    }

    /// Forward pass: gate + up -> SwiGLU -> down.
    ///
    /// - `x`: input [N, d_model]
    /// - `gate`: scratch [N, d_ff] for gate projection
    /// - `up`: scratch [N, d_ff] for up projection
    /// - `hidden`: scratch [N, d_ff] for SwiGLU output
    /// - `gate_pre_act`: scratch [N, d_ff] for saved gate pre-activation
    /// - `out`: output [N, d_model]
    pub fn forward(
        &self,
        gpu: &mut GpuContext,
        x: TensorView<'_>,
        gate: TensorView<'_>,
        up: TensorView<'_>,
        hidden: TensorView<'_>,
        gate_pre_act: TensorView<'_>,
        out: TensorView<'_>,
    ) {
        self.gate_proj.forward(gpu, x, gate);
        self.up_proj.forward(gpu, x, up);
        activation::swiglu_forward(gpu, gate, up, hidden, gate_pre_act);
        self.down_proj.forward(gpu, hidden, out);
    }

    /// Backward pass.
    ///
    /// - `x`: original input from forward
    /// - `gate_pre_act`: saved gate pre-activation
    /// - `up`: saved up-projection output
    /// - `hidden`: SwiGLU output from forward
    /// - `dy`: upstream gradient [N, d_model]
    /// - `dx`: output gradient [N, d_model]
    /// - `d_gate`: scratch [N, d_ff]
    /// - `d_up`: scratch [N, d_ff]
    /// - `d_hidden`: scratch [N, d_ff]
    pub fn backward(
        &self,
        gpu: &mut GpuContext,
        x: TensorView<'_>,
        gate_pre_act: TensorView<'_>,
        up: TensorView<'_>,
        hidden: TensorView<'_>,
        dy: TensorView<'_>,
        dx: TensorView<'_>,
        d_gate: TensorView<'_>,
        d_up: TensorView<'_>,
        d_hidden: TensorView<'_>,
    ) {
        self.down_proj.backward(gpu, hidden, dy, Some(d_hidden));
        activation::swiglu_backward(gpu, d_hidden, gate_pre_act, up, d_gate, d_up);
        self.gate_proj.backward(gpu, x, d_gate, Some(dx));
        // up_proj: compute dx_up into d_gate (reused as scratch — d_gate was consumed
        // by gate_proj.backward above). d_gate is [N, d_ff] which is >= [N, d_model],
        // so it has enough space for the dx output.
        self.up_proj.backward(gpu, x, d_up, Some(d_gate));
        // dx += dx_up: accumulate the up_proj's input gradient into dx.
        let n = x.len(); // N * d_model
        unsafe {
            gpu.add_f32(
                GpuPtr(dx.ptr() as *mut c_void),
                GpuPtr(d_gate.ptr() as *mut c_void),
                GpuPtr(dx.ptr() as *mut c_void),
                n,
            ).expect("SwigluMlp::backward: dx += dx_up");
        }
    }
}
