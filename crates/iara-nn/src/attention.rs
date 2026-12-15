//! Multi-head causal self-attention.
//!
//! Architecture: QKV projection (3 Linears or fused), scaled dot-product
//! with causal masking, output projection.

use iara_tensor::{DType, TensorView};

use crate::linear::Linear;
use crate::param::Param;

/// Multi-head causal self-attention block.
///
/// Projects input x into Q, K, V via a fused linear `[3 * d_model, d_model]`,
/// computes scaled dot-product attention with causal mask, then projects
/// back via an output linear `[d_model, d_model]`.
pub struct Attention {
    /// Fused QKV projection: W_qkv [3 * d_model, d_model], b_qkv [3 * d_model].
    pub qkv: Linear,
    /// Output projection: W_o [d_model, d_model], b_o [d_model].
    pub out_proj: Linear,
    /// Number of attention heads.
    pub n_heads: usize,
    /// Model dimension.
    pub d_model: usize,
    /// Head dimension (d_model / n_heads).
    pub d_head: usize,
}

impl Attention {
    /// Create a new attention block with zero-initialized parameters.
    pub fn new(name: &str, d_model: usize, n_heads: usize, bias: bool, dtype: DType) -> Self {
        assert_eq!(
            d_model % n_heads, 0,
            "d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        );
        let d_head = d_model / n_heads;
        Self {
            qkv: Linear::new(&format!("{name}.qkv"), d_model, 3 * d_model, bias, dtype),
            out_proj: Linear::new(&format!("{name}.proj"), d_model, d_model, bias, dtype),
            n_heads,
            d_model,
            d_head,
        }
    }

    /// Collect references to all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        let mut ps = self.qkv.params();
        ps.extend(self.out_proj.params());
        ps
    }

    /// Forward pass: multi-head causal self-attention.
    ///
    /// - `x`: input [N, d_model] where N = batch * seq_len
    /// - `qkv_buf`: scratch [N, 3 * d_model] for QKV projection
    /// - `attn_buf`: scratch [N, d_model] for attention output
    /// - `attn_scores`: scratch [batch * n_heads * seq_len, seq_len] for attention weights
    /// - `out`: output [N, d_model]
    /// - `batch`: number of sequences
    /// - `seq_len`: sequence length (for causal mask)
    pub fn forward(
        &self,
        _x: TensorView<'_>,
        _qkv_buf: TensorView<'_>,
        _attn_buf: TensorView<'_>,
        _attn_scores: TensorView<'_>,
        _out: TensorView<'_>,
        _batch: usize,
        _seq_len: usize,
    ) {
        // 1. QKV = x @ W_qkv^T + b_qkv                        [N, 3d]
        // 2. Reshape QKV as [B, T, 3, nh, hd] -> Q, K, V
        // 3. For each batch: batched GEMM Q @ K^T -> scores     [B*nh, T, T]
        // 4. Scale by 1/sqrt(d_head), apply causal mask, softmax
        // 5. Attn = scores @ V                                   [N, d]
        // 6. out = attn @ W_o^T + b_o                            [N, d]
        todo!("Attention::forward: QKV projection, scaled dot-product, causal mask, output projection")
    }

    /// Backward pass: compute gradients for all attention parameters and dx.
    ///
    /// - `x`: original input from forward
    /// - `qkv_buf`: saved QKV from forward
    /// - `attn_scores`: saved attention weights from forward
    /// - `dy`: upstream gradient [N, d_model]
    /// - `dx`: output gradient [N, d_model]
    /// - `d_qkv`: scratch [N, 3 * d_model]
    /// - `d_attn`: scratch [N, d_model]
    /// - `d_scores`: scratch [batch * n_heads * seq_len, seq_len]
    /// - `batch`: number of sequences
    /// - `seq_len`: sequence length
    pub fn backward(
        &self,
        _x: TensorView<'_>,
        _qkv_buf: TensorView<'_>,
        _attn_scores: TensorView<'_>,
        _dy: TensorView<'_>,
        _dx: TensorView<'_>,
        _d_qkv: TensorView<'_>,
        _d_attn: TensorView<'_>,
        _d_scores: TensorView<'_>,
        _batch: usize,
        _seq_len: usize,
    ) {
        // Reverse of forward:
        // 1. d_attn = dy @ W_o -> dW_o += dy^T @ attn, db_o += colsum(dy)
        // 2. d_scores = d_attn @ V^T (batched), dV = scores^T @ d_attn (batched)
        // 3. softmax backward (causal)
        // 4. dQ = d_scores @ K, dK = d_scores^T @ Q (batched)
        // 5. Pack dQ,dK,dV -> d_qkv
        // 6. dx = d_qkv @ W_qkv -> dW_qkv += d_qkv^T @ x, db_qkv += colsum(d_qkv)
        todo!("Attention::backward: reverse of forward with gradient accumulation")
    }
}
