//! BRASA model configuration.

/// Configuration for a BRASA F0 model.
///
/// All byte-level: vocab is always 256, no tokenizer needed.
/// The transformer blocks reuse iara-nn's standard layers.
#[derive(Clone, Debug)]
pub struct BrasaConfig {
    /// Model hidden dimension. The byte embedding + bit features
    /// are projected to this size before entering the transformer.
    pub d_model: usize,
    /// Number of transformer layers.
    pub n_layers: usize,
    /// Number of query attention heads.
    pub n_heads: usize,
    /// Number of key-value heads (for GQA). Set equal to `n_heads` for MHA.
    pub n_kv_heads: usize,
    /// Feed-forward intermediate dimension (SwiGLU MLP).
    pub d_ff: usize,
    /// Maximum sequence length in bytes.
    pub max_seq_len: usize,
    /// Convolutional kernel sizes for the n-gram front-end.
    /// Default: [3, 5, 7] for tri/penta/hepta-gram capture.
    pub conv_kernels: Vec<usize>,
    /// RMSNorm epsilon.
    pub norm_eps: f32,
    /// Dimension of the byte embedding lookup table (before bit features).
    /// Default: 64. Combined with 8 bit features gives 72 -> projected to d_model.
    pub byte_embed_dim: usize,
    /// Blocks whose attention is replaced by a liquid layer (bit `i` = block `i`).
    pub liquid_layers: u64,
    /// Keep the liquid gates at their initial per-channel constants (control arm).
    pub liquid_frozen: bool,
    /// Start the liquid gates with random input weights (logit standard deviation
    /// about 1) instead of zero: they depend on the input from the first step.
    pub liquid_gate_random: bool,
}

impl BrasaConfig {
    /// Byte vocabulary size (always 256 — the whole point of BRASA).
    pub const VOCAB_SIZE: usize = 256;
    /// Number of bit features extracted per byte.
    pub const BIT_FEATURES: usize = 8;

    /// A tiny config for testing and debugging.
    pub fn tiny() -> Self {
        Self {
            d_model: 128,
            n_layers: 4,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 512,
            max_seq_len: 512,
            conv_kernels: vec![3, 5, 7],
            norm_eps: 1e-6,
            byte_embed_dim: 64,
            liquid_layers: 0,
            liquid_frozen: false,
            liquid_gate_random: false,
        }
    }

    /// A medium config for research on a single GPU (~9.4M params).
    pub fn medium() -> Self {
        Self {
            d_model: 256,
            n_layers: 8,
            n_heads: 8,
            n_kv_heads: 4,
            d_ff: 1024,
            max_seq_len: 1024,
            conv_kernels: vec![3, 5, 7],
            norm_eps: 1e-6,
            byte_embed_dim: 64,
            liquid_layers: 0,
            liquid_frozen: false,
            liquid_gate_random: false,
        }
    }

    /// A small config for real experiments on a single GPU.
    pub fn small() -> Self {
        Self {
            d_model: 512,
            n_layers: 12,
            n_heads: 8,
            n_kv_heads: 4,
            d_ff: 2048,
            max_seq_len: 2048,
            conv_kernels: vec![3, 5, 7],
            norm_eps: 1e-6,
            byte_embed_dim: 64,
            liquid_layers: 0,
            liquid_frozen: false,
            liquid_gate_random: false,
        }
    }

    /// Whether block `i` is a liquid layer.
    pub fn is_liquid(&self, i: usize) -> bool {
        i < 64 && self.liquid_layers >> i & 1 == 1
    }

    /// Number of channels S of a liquid layer.
    ///
    /// A liquid layer has four weight matrices and no other parameter: value
    /// `z`, output gate `g` and time gate `a`, `[S, d_model]` each, and output
    /// `[d_model, S]`. S is chosen so that the `4 * S * d_model` weights are
    /// exactly the `d_model * (2 * d_model + 2 * kv_dim)` of the attention it
    /// replaces (medium: S = 192, 196,608 weights). The gate bias `b` takes no
    /// extra parameter: the three input projections read a constant 1 in place of
    /// input channel 0, so column 0 of `a` is `b`.
    pub fn liquid_dim(&self) -> usize {
        (self.d_model + self.n_kv_heads * (self.d_model / self.n_heads)) / 2
    }

    /// Initial gate logit of liquid channel `s`: time constants from 1 to
    /// `max_seq_len` steps, log-uniform over the channels, `a = 1 - exp(-1 / tau)`.
    pub fn liquid_bias(&self, s: usize) -> f32 {
        let last = (self.liquid_dim() - 1).max(1) as f64;
        let tau = (self.max_seq_len as f64).powf(s as f64 / last);
        // logit(1 - e^-x) = ln(e^x - 1)
        (1.0 / tau).exp_m1().ln() as f32
    }

    /// Total input dimension after byte embedding + bit features.
    /// This is projected to `d_model` by the embedding layer.
    pub fn raw_embed_dim(&self) -> usize {
        self.byte_embed_dim + Self::BIT_FEATURES
    }

    /// Approximate total parameter count.
    pub fn approx_params(&self) -> usize {
        let d = self.d_model;
        let v = Self::VOCAB_SIZE;
        let d_head = d / self.n_heads;
        let kv_dim = self.n_kv_heads * d_head;

        // Byte embedding: 256 * byte_embed_dim + projection (raw_embed_dim -> d_model)
        let embed = v * self.byte_embed_dim + self.raw_embed_dim() * d;

        // Positional embedding
        let pos = self.max_seq_len * d;

        // Conv n-gram: each kernel k has weights [d_model, d_model, k] + bias
        let conv: usize = self.conv_kernels.iter()
            .map(|&k| d * d * k + d)
            .sum();
        // Conv gate projection: n_kernels * d_model -> d_model
        let conv_gate = self.conv_kernels.len() * d * d + d;

        // Per transformer layer (SwiGLU + GQA)
        let per_layer = {
            let attn = d * d + kv_dim * d + kv_dim * d + d * d; // Q + K + V + Out
            let mlp = d * self.d_ff * 3; // gate + up + down (SwiGLU)
            let norm = 2 * d; // 2x RMSNorm weights
            attn + mlp + norm
        };

        // Output head: RMSNorm + linear(d_model, 256)
        let head = d + d * v;

        embed + pos + conv + conv_gate + self.n_layers * per_layer + head
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_config_valid() {
        let c = BrasaConfig::tiny();
        assert_eq!(c.d_model % c.n_heads, 0);
        assert_eq!(c.n_heads % c.n_kv_heads, 0);
        assert!(c.approx_params() > 0);
    }

    #[test]
    fn small_config_params() {
        let c = BrasaConfig::small();
        let p = c.approx_params();
        // Small model should be in the tens of millions
        assert!(p > 10_000_000, "expected >10M params, got {p}");
        assert!(p < 200_000_000, "expected <200M params, got {p}");
    }

    #[test]
    fn vocab_is_256() {
        assert_eq!(BrasaConfig::VOCAB_SIZE, 256);
    }

    #[test]
    fn raw_embed_dim_correct() {
        let c = BrasaConfig::tiny();
        assert_eq!(c.raw_embed_dim(), 64 + 8);
    }
}
