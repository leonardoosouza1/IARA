//! Transformer block and model layout description.
//!
//! A transformer block is: LayerNorm/RMSNorm -> Attention -> residual ->
//! LayerNorm/RMSNorm -> MLP -> residual. The Layout struct describes
//! the shape of the full model (similar to d1-train40's Layout).

use iara_hip::dispatch::GpuPtr;
use iara_tensor::DType;

use crate::attention::Attention;
use crate::mlp::{Mlp, SwigluMlp};
use crate::norm::{LayerNorm, RmsNorm};
use crate::param::Param;

/// Vocabulary size constant for byte-level models.
pub const BYTE_VOCAB: usize = 256;

/// Describes the shape of a transformer model.
#[derive(Clone, Debug)]
pub struct Layout {
    /// Number of transformer layers.
    pub n_layers: usize,
    /// Model dimension (embedding / hidden size).
    pub d_model: usize,
    /// Number of query attention heads.
    pub n_heads: usize,
    /// Number of key/value attention heads for GQA.
    ///
    /// - `n_kv_heads == n_heads` -> standard MHA (backward compatible).
    /// - `n_kv_heads == 1` -> Multi-Query Attention (MQA).
    /// - `1 < n_kv_heads < n_heads` -> Grouped Query Attention (GQA).
    ///
    /// Must divide `n_heads` evenly.
    pub n_kv_heads: usize,
    /// Feed-forward intermediate dimension.
    pub d_ff: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Maximum context length.
    pub max_seq_len: usize,
}

impl Layout {
    /// Total number of trainable parameters (approximate).
    ///
    /// Accounts for GQA: K and V projections use `n_kv_heads` instead of `n_heads`.
    pub fn n_params(&self) -> usize {
        let d = self.d_model;
        let d_head = d / self.n_heads;
        let kv_dim = self.n_kv_heads * d_head;
        let v = self.vocab_size;
        let embed = v * d + self.max_seq_len * d; // tok + pos
        let per_layer = {
            // Q: [d, d] + bias [d]
            // K: [kv_dim, d] + bias [kv_dim]
            // V: [kv_dim, d] + bias [kv_dim]
            // Out: [d, d] + bias [d]
            let attn = d * d + d + kv_dim * d + kv_dim + kv_dim * d + kv_dim + d * d + d;
            let mlp = d * self.d_ff + self.d_ff + self.d_ff * d + d; // fc1 + fc2 (with bias)
            let norm = 2 * (d + d); // LN1 + LN2 (weight + bias each)
            attn + mlp + norm
        };
        let head = d + d + v * d + v; // final LN + head (with bias)
        embed + self.n_layers * per_layer + head
    }

    /// Head dimension (d_model / n_heads).
    pub fn d_head(&self) -> usize {
        assert_eq!(
            self.d_model % self.n_heads, 0,
            "d_model must be divisible by n_heads"
        );
        self.d_model / self.n_heads
    }
}

/// Normalization type used in a transformer block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormType {
    /// Standard LayerNorm (pre-LN architecture).
    LayerNorm,
    /// RMSNorm (LLaMA/Qwen style).
    RmsNorm,
}

/// MLP variant used in a transformer block.
pub enum MlpBlock {
    /// Standard MLP: fc1 -> GELU -> fc2.
    Standard(Mlp),
    /// SwiGLU MLP: gate + up -> SwiGLU -> down.
    Swiglu(SwigluMlp),
}

impl MlpBlock {
    /// Collect references to all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        match self {
            MlpBlock::Standard(m) => m.params(),
            MlpBlock::Swiglu(m) => m.params(),
        }
    }

    /// Collect mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        match self {
            MlpBlock::Standard(m) => m.params_mut(),
            MlpBlock::Swiglu(m) => m.params_mut(),
        }
    }
}

/// Pre-norm normalization layer (either LayerNorm or RMSNorm).
pub enum NormLayer {
    /// Standard LayerNorm.
    LN(LayerNorm),
    /// RMSNorm.
    RMS(RmsNorm),
}

impl NormLayer {
    /// Collect references to all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        match self {
            NormLayer::LN(ln) => ln.params(),
            NormLayer::RMS(rms) => rms.params(),
        }
    }

    /// Collect mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        match self {
            NormLayer::LN(ln) => ln.params_mut(),
            NormLayer::RMS(rms) => rms.params_mut(),
        }
    }

    /// If this is an RMSNorm, return `Some((weight_ptr, d_model, eps))` for fused dispatch.
    /// Returns `None` for LayerNorm (fused residual+norm only supports RMSNorm).
    pub fn rms_params(&self) -> Option<(GpuPtr, usize, f32)> {
        match self {
            NormLayer::RMS(rms) => Some((rms.weight_ptr(), rms.d_model, rms.eps)),
            NormLayer::LN(_) => None,
        }
    }
}

/// One transformer block: norm1 -> attention -> residual -> norm2 -> MLP -> residual.
pub struct TransformerBlock {
    /// Pre-attention normalization.
    pub norm1: NormLayer,
    /// Multi-head self-attention.
    pub attention: Attention,
    /// Pre-MLP normalization.
    pub norm2: NormLayer,
    /// Feed-forward block.
    pub mlp: MlpBlock,
    /// Layer index (0-based).
    pub layer_idx: usize,
}

impl TransformerBlock {
    /// Create a new pre-LN transformer block with standard MLP (GELU).
    ///
    /// `n_kv_heads` controls GQA: set equal to `n_heads` for standard MHA.
    pub fn new_preln(
        name: &str,
        layer_idx: usize,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: usize,
        norm_type: NormType,
        eps: f32,
        bias: bool,
        dtype: DType,
    ) -> Self {
        let make_norm = |suffix: &str| -> NormLayer {
            let norm_name = format!("{name}.{suffix}");
            match norm_type {
                NormType::LayerNorm => NormLayer::LN(LayerNorm::new(&norm_name, d_model, eps, dtype)),
                NormType::RmsNorm => NormLayer::RMS(RmsNorm::new(&norm_name, d_model, eps, dtype)),
            }
        };
        Self {
            norm1: make_norm("ln1"),
            attention: Attention::new(&format!("{name}.attn"), d_model, n_heads, n_kv_heads, bias, dtype),
            norm2: make_norm("ln2"),
            mlp: MlpBlock::Standard(Mlp::new(
                &format!("{name}.mlp"),
                d_model,
                d_ff,
                crate::activation::Activation::Gelu,
                bias,
                dtype,
            )),
            layer_idx,
        }
    }

    /// Create a new pre-RMSNorm transformer block with SwiGLU MLP (LLaMA/Qwen style).
    ///
    /// `n_kv_heads` controls GQA: set equal to `n_heads` for standard MHA.
    pub fn new_swiglu(
        name: &str,
        layer_idx: usize,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: usize,
        eps: f32,
        bias: bool,
        dtype: DType,
    ) -> Self {
        Self::new_swiglu_ex(name, layer_idx, d_model, n_heads, n_kv_heads, d_ff, eps, bias, dtype, false)
    }

    /// Create a SwiGLU block, optionally inference-only (no grad/m/v).
    pub fn new_swiglu_ex(
        name: &str,
        layer_idx: usize,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: usize,
        eps: f32,
        bias: bool,
        dtype: DType,
        inference_only: bool,
    ) -> Self {
        let make_norm = |suffix: &str| -> NormLayer {
            if inference_only {
                NormLayer::RMS(RmsNorm::new_inference(&format!("{name}.{suffix}"), d_model, eps, dtype))
            } else {
                NormLayer::RMS(RmsNorm::new(&format!("{name}.{suffix}"), d_model, eps, dtype))
            }
        };
        Self {
            norm1: make_norm("ln1"),
            attention: if inference_only {
                Attention::new_inference(&format!("{name}.attn"), d_model, n_heads, n_kv_heads, bias, dtype)
            } else {
                Attention::new(&format!("{name}.attn"), d_model, n_heads, n_kv_heads, bias, dtype)
            },
            norm2: make_norm("ln2"),
            mlp: if inference_only {
                MlpBlock::Swiglu(SwigluMlp::new_inference(&format!("{name}.mlp"), d_model, d_ff, bias, dtype))
            } else {
                MlpBlock::Swiglu(SwigluMlp::new(&format!("{name}.mlp"), d_model, d_ff, bias, dtype))
            },
            layer_idx,
        }
    }

    /// Collect references to all trainable parameters.
    pub fn params(&self) -> Vec<&Param> {
        let mut ps = self.norm1.params();
        ps.extend(self.attention.params());
        ps.extend(self.norm2.params());
        ps.extend(self.mlp.params());
        ps
    }

    /// Collect mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut ps = self.norm1.params_mut();
        ps.extend(self.attention.params_mut());
        ps.extend(self.norm2.params_mut());
        ps.extend(self.mlp.params_mut());
        ps
    }

    /// Block-level forward/backward is orchestrated by the training loop
    /// (`model.rs::forward_block_gpu` / `backward_block_gpu`) which manages
    /// scratch buffer allocation and residual connections directly.
    ///
    /// Individual layers (norm, attention, mlp) are called through their own
    /// GPU-dispatched methods. This struct serves as a parameter container.
    pub fn layer_count(&self) -> usize {
        1
    }
}
