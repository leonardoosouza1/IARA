//! BRASA F0 model: byte embedding + conv n-gram + transformer + byte prediction.
//!
//! The complete forward path:
//! 1. ByteEmbed: raw bytes → bit-aware embedding → project to d_model
//! 2. ConvNgram: causal convolutions capture local byte patterns
//! 3. N × TransformerBlock: standard attention + SwiGLU MLP (reused from iara-nn)
//! 4. Final RMSNorm + Linear → logits over 256 bytes
//!
//! All operations target GPU via iara-hip dispatch. The host-side code
//! here is the model's DAG; the actual compute happens in kernels.

use std::ffi::c_void;
use std::mem::size_of;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::{DType, Tensor, TensorView};
use iara_nn::param::Param;
use iara_nn::linear::Linear;
use iara_nn::norm::RmsNorm;
use iara_nn::transformer::{MlpBlock, NormLayer, TransformerBlock};

use crate::byte_embed::ByteEmbed;
use crate::conv_ngram::ConvNgram;
use crate::config::BrasaConfig;

/// BRASA F0 model.
///
/// A byte-level transformer with:
/// - Bit-aware embedding (256 lookup + 8 bit features)
/// - Causal conv n-gram front-end (k=3,5,7)
/// - Standard transformer blocks (RMSNorm + GQA + SwiGLU)
/// - Byte prediction head (256-way softmax)
pub struct BrasaModel {
    /// Model configuration.
    pub config: BrasaConfig,
    /// Bit-aware byte embedding layer.
    pub embed: ByteEmbed,
    /// Causal convolutional n-gram front-end.
    pub conv: ConvNgram,
    /// Transformer blocks (pre-RMSNorm + GQA attention + SwiGLU MLP).
    pub blocks: Vec<TransformerBlock>,
    /// Final RMSNorm before the output head.
    pub final_norm: RmsNorm,
    /// Output projection: d_model → 256 (byte logits).
    pub head: Linear,
}

impl BrasaModel {
    /// Create a new BRASA F0 model from configuration.
    ///
    /// All parameters are zero-initialized. Use `init_weights()` or
    /// load from checkpoint before training.
    pub fn new(config: BrasaConfig) -> Self {
        let dtype = DType::F32;

        let embed = ByteEmbed::new(&config);
        let conv = ConvNgram::new(&config);

        let blocks: Vec<TransformerBlock> = (0..config.n_layers)
            .map(|i| {
                TransformerBlock::new_swiglu(
                    &format!("brasa.layer.{i}"),
                    i,
                    config.d_model,
                    config.n_heads,
                    config.n_kv_heads,
                    config.d_ff,
                    config.norm_eps,
                    false, // no bias (LLaMA/Qwen style)
                    dtype,
                )
            })
            .collect();

        let final_norm = RmsNorm::new(
            "brasa.final_norm",
            config.d_model,
            config.norm_eps,
            dtype,
        );

        let head = Linear::new(
            "brasa.head",
            config.d_model,
            BrasaConfig::VOCAB_SIZE, // 256
            false, // no bias
            dtype,
        );

        Self { config, embed, conv, blocks, final_norm, head }
    }

    /// Total number of trainable parameters.
    pub fn n_params(&self) -> usize {
        self.config.approx_params()
    }

    /// Collect references to all trainable parameters (for optimizer).
    pub fn params(&self) -> Vec<&Param> {
        let mut p = Vec::new();

        // Embedding
        p.extend(self.embed.params());

        // Conv n-gram
        p.extend(self.conv.params());

        // Transformer blocks
        for block in &self.blocks {
            // norm1
            p.extend(block.norm1.params());
            // attention
            p.extend(block.attention.params());
            // norm2
            p.extend(block.norm2.params());
            // MLP
            p.extend(block.mlp.params());
        }

        // Final norm + head
        p.extend(self.final_norm.params());
        p.extend(self.head.params());

        p
    }

    /// Human-readable model summary.
    pub fn summary(&self) -> String {
        let p = self.n_params();
        let p_str = if p >= 1_000_000_000 {
            format!("{:.1}B", p as f64 / 1e9)
        } else if p >= 1_000_000 {
            format!("{:.1}M", p as f64 / 1e6)
        } else {
            format!("{p}")
        };

        format!(
            "BRASA F0: {} params | {} layers, d_model={}, n_heads={} (kv={}), d_ff={}\n\
             vocab=256 (bytes), max_seq={}, conv_kernels={:?}\n\
             byte_embed_dim={}, raw_embed_dim={}",
            p_str,
            self.config.n_layers,
            self.config.d_model,
            self.config.n_heads,
            self.config.n_kv_heads,
            self.config.d_ff,
            self.config.max_seq_len,
            self.config.conv_kernels,
            self.config.byte_embed_dim,
            self.config.raw_embed_dim(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_model_creation() {
        let config = BrasaConfig::tiny();
        let model = BrasaModel::new(config);
        assert_eq!(model.blocks.len(), 4);
        assert!(model.n_params() > 0);
    }

    #[test]
    fn model_params_collected() {
        let config = BrasaConfig::tiny();
        let model = BrasaModel::new(config);
        let params = model.params();
        assert!(!params.is_empty(), "should have trainable params");
        // At minimum: embed_table + pos_embed + proj + 3 convs + gate + 4 blocks + final_norm + head
        assert!(params.len() > 20, "expected >20 param groups, got {}", params.len());
    }

    #[test]
    fn model_summary_contains_brasa() {
        let model = BrasaModel::new(BrasaConfig::tiny());
        let s = model.summary();
        assert!(s.contains("BRASA F0"));
        assert!(s.contains("vocab=256"));
    }

    #[test]
    fn small_model_params_in_range() {
        let model = BrasaModel::new(BrasaConfig::small());
        let p = model.n_params();
        // Small BRASA should be around 40-80M
        assert!(p > 10_000_000, "expected >10M, got {p}");
        assert!(p < 200_000_000, "expected <200M, got {p}");
    }

    #[test]
    fn head_output_is_256() {
        let model = BrasaModel::new(BrasaConfig::tiny());
        assert_eq!(model.head.out_features(), BrasaConfig::VOCAB_SIZE);
        assert_eq!(model.head.out_features(), 256);
    }
}
