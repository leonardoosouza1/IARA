//! MLP (feed-forward) blocks for transformer architectures.
//!
//! Two variants:
//! - Standard: Linear -> GELU -> Linear
//! - SwiGLU (LLaMA/Qwen): gate + up Linears -> SwiGLU -> down Linear

use iara_tensor::{DType, TensorView};

use crate::activation::Activation;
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

    /// Forward pass: fc1 -> activation -> fc2.
    ///
    /// - `x`: input [N, d_model]
    /// - `hidden`: scratch [N, d_ff] for intermediate activations
    /// - `pre_act`: scratch [N, d_ff] for pre-activation (saved for backward)
    /// - `out`: output [N, d_model]
    pub fn forward(
        &self,
        _x: TensorView<'_>,
        _hidden: TensorView<'_>,
        _pre_act: TensorView<'_>,
        _out: TensorView<'_>,
    ) {
        // 1. hidden = x @ fc1.W^T + fc1.b     [N, d_ff]
        // 2. Save pre_act = hidden
        // 3. hidden = activation(hidden)
        // 4. out = hidden @ fc2.W^T + fc2.b    [N, d_model]
        todo!("Mlp::forward: fc1 + activation + fc2")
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
        _x: TensorView<'_>,
        _hidden: TensorView<'_>,
        _pre_act: TensorView<'_>,
        _dy: TensorView<'_>,
        _dx: TensorView<'_>,
        _d_hidden: TensorView<'_>,
    ) {
        // Reverse of forward:
        // 1. d_hidden = dy @ fc2.W -> dW_fc2 += dy^T @ hidden, db_fc2 += colsum(dy)
        // 2. d_hidden *= activation'(pre_act)
        // 3. dx = d_hidden @ fc1.W -> dW_fc1 += d_hidden^T @ x, db_fc1 += colsum(d_hidden)
        todo!("Mlp::backward: reverse fc2 + activation' + fc1")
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

    /// Collect references to all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        let mut ps = self.gate_proj.params();
        ps.extend(self.up_proj.params());
        ps.extend(self.down_proj.params());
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
        _x: TensorView<'_>,
        _gate: TensorView<'_>,
        _up: TensorView<'_>,
        _hidden: TensorView<'_>,
        _gate_pre_act: TensorView<'_>,
        _out: TensorView<'_>,
    ) {
        // 1. gate = x @ gate_proj.W^T + gate_proj.b    [N, d_ff]
        // 2. up   = x @ up_proj.W^T + up_proj.b        [N, d_ff]
        // 3. hidden = SiLU(gate) * up                   [N, d_ff]
        // 4. out  = hidden @ down_proj.W^T + down_proj.b [N, d_model]
        todo!("SwigluMlp::forward: gate + up + SwiGLU + down")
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
        _x: TensorView<'_>,
        _gate_pre_act: TensorView<'_>,
        _up: TensorView<'_>,
        _hidden: TensorView<'_>,
        _dy: TensorView<'_>,
        _dx: TensorView<'_>,
        _d_gate: TensorView<'_>,
        _d_up: TensorView<'_>,
        _d_hidden: TensorView<'_>,
    ) {
        // Reverse of forward:
        // 1. d_hidden = dy @ down_proj.W -> dW_down += dy^T @ hidden, db_down
        // 2. SwiGLU backward: d_gate, d_up from d_hidden
        // 3. dx  = d_gate @ gate_proj.W -> dW_gate += d_gate^T @ x, db_gate
        // 4. dx += d_up @ up_proj.W     -> dW_up += d_up^T @ x, db_up
        todo!("SwigluMlp::backward: reverse down + SwiGLU' + gate + up")
    }
}
