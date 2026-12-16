//! Shapes of a Qwen2-style decoder and where every tensor lives in the
//! engine's flat parameter buffers.

use iara_train::HfModelConfig;

/// Architecture of a Qwen2-style model (RMSNorm, SwiGLU, RoPE, biased Q/K/V).
#[derive(Clone, Debug, PartialEq)]
pub struct Arch {
    /// Vocabulary size (rows of the embedding).
    pub vocab: usize,
    /// Model width.
    pub d: usize,
    /// MLP width.
    pub ff: usize,
    /// Number of blocks.
    pub layers: usize,
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub kv: usize,
    /// Largest position the model was trained with.
    pub max_seq: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// RoPE base.
    pub theta: f32,
    /// Output layer shares the embedding matrix.
    pub tied: bool,
}

impl Arch {
    /// Take the shapes from a parsed `config.json`.
    pub fn from_hf(c: &HfModelConfig) -> Result<Self, String> {
        if c.model_type != "qwen2" {
            return Err(format!("model_type '{}' is not supported (only qwen2)", c.model_type));
        }
        let a = Self {
            vocab: c.vocab_size, d: c.hidden_size, ff: c.intermediate_size, layers: c.num_hidden_layers,
            heads: c.num_attention_heads, kv: c.num_key_value_heads, max_seq: c.max_position_embeddings,
            eps: c.rms_norm_eps as f32, theta: c.rope_theta as f32, tied: c.tie_word_embeddings,
        };
        a.check()?;
        Ok(a)
    }

    /// Whether the kernels support these shapes.
    pub fn check(&self) -> Result<(), String> {
        let ok = self.d % self.heads == 0 && self.heads % self.kv == 0 && self.d % 4 == 0 && self.ff % 4 == 0
            && crate::model::FLASH.iter().any(|f| f.0 == self.dh());
        if ok { Ok(()) } else { Err(format!("unsupported shapes: {self:?}")) }
    }

    /// Head width.
    pub fn dh(&self) -> usize { self.d / self.heads }

    /// Width of the joint Q|K|V projection.
    pub fn ld(&self) -> usize { (self.heads + 2 * self.kv) * self.dh() }

    /// Elements of one block in the matrix buffer: qkv, o, gate|up, down.
    fn block_mats(&self) -> usize { self.ld() * self.d + self.d * self.d + 3 * self.ff * self.d }

    /// Elements of the matrix buffer.
    pub fn n_mat(&self) -> usize {
        self.vocab * self.d * if self.tied { 1 } else { 2 } + self.layers * self.block_mats()
    }

    /// Elements of the vector buffer (Q|K|V bias, two gains per block, final gain).
    pub fn n_vec(&self) -> usize { self.layers * (self.ld() + 2 * self.d) + self.d }

    /// Offset of the output matrix in the matrix buffer.
    pub fn head_off(&self) -> usize {
        if self.tied { 0 } else { self.vocab * self.d + self.layers * self.block_mats() }
    }

    /// Offset and `[rows, columns]` of projection group `site` of block `layer`.
    pub fn site(&self, layer: usize, site: usize) -> (usize, usize, usize) {
        let o = self.vocab * self.d + layer * self.block_mats();
        let (ld, d, ff) = (self.ld(), self.d, self.ff);
        match site {
            QKV => (o, ld, d),
            OUT => (o + ld * d, d, d),
            GATE_UP => (o + (ld + d) * d, 2 * ff, d),
            _ => (o + (ld + d + 2 * ff) * d, d, ff),
        }
    }

    /// Offsets in the vector buffer: Q|K|V bias, input norm, post-attention norm.
    pub fn vecs(&self, layer: usize) -> (usize, usize, usize) {
        let o = layer * (self.ld() + 2 * self.d);
        (o, o + self.ld(), o + self.ld() + self.d)
    }

    /// Offset of the final norm gain in the vector buffer.
    pub fn final_norm(&self) -> usize { self.layers * (self.ld() + 2 * self.d) }

    /// Rows of projection `p` (index into [`PROJ`]) inside its group:
    /// `(site, first row, rows)`.
    pub fn proj_rows(&self, p: usize) -> (usize, usize, usize) {
        let (q, k) = (self.d, self.kv * self.dh());
        match p {
            0 => (QKV, 0, q),
            1 => (QKV, q, k),
            2 => (QKV, q + k, k),
            3 => (OUT, 0, self.d),
            4 => (GATE_UP, 0, self.ff),
            5 => (GATE_UP, self.ff, self.ff),
            _ => (DOWN, 0, self.d),
        }
    }

    /// Every Hugging Face tensor of the model and its place.
    pub fn tensors(&self) -> Vec<TensorPlace> {
        let mut v = Vec::new();
        let mut put = |name: String, shape: Vec<usize>, vector: bool, off: usize| v.push(TensorPlace { name, shape, vector, off });
        put("model.embed_tokens.weight".into(), vec![self.vocab, self.d], false, 0);
        for l in 0..self.layers {
            let (b, n1, n2) = self.vecs(l);
            put(format!("model.layers.{l}.input_layernorm.weight"), vec![self.d], true, n1);
            put(format!("model.layers.{l}.post_attention_layernorm.weight"), vec![self.d], true, n2);
            for (p, name) in PROJ.iter().enumerate() {
                let (site, r0, rows) = self.proj_rows(p);
                let (o, _, k) = self.site(l, site);
                put(format!("model.layers.{l}.{}.weight", proj_path(name)), vec![rows, k], false, o + r0 * k);
                if site == QKV {
                    put(format!("model.layers.{l}.{}.bias", proj_path(name)), vec![rows], true, b + r0);
                }
            }
        }
        put("model.norm.weight".into(), vec![self.d], true, self.final_norm());
        if !self.tied {
            put("lm_head.weight".into(), vec![self.vocab, self.d], false, self.head_off());
        }
        v
    }
}

/// Projection groups of a block: each is ONE matrix product.
pub const QKV: usize = 0;
/// Attention output projection.
pub const OUT: usize = 1;
/// Joint gate and up projections.
pub const GATE_UP: usize = 2;
/// Down projection.
pub const DOWN: usize = 3;

/// Projections that can take a LoRA adapter, in group order.
pub const PROJ: [&str; 7] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

/// `self_attn.q_proj`, `mlp.up_proj`, ...
pub fn proj_path(name: &str) -> String {
    if matches!(name, "gate_proj" | "up_proj" | "down_proj") { format!("mlp.{name}") } else { format!("self_attn.{name}") }
}

/// A Hugging Face tensor and its offset in the matrix or vector buffer.
#[derive(Clone, Debug)]
pub struct TensorPlace {
    /// Hugging Face name.
    pub name: String,
    /// Shape.
    pub shape: Vec<usize>,
    /// In the vector buffer (else the matrix buffer).
    pub vector: bool,
    /// First element.
    pub off: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_places_tile_both_buffers() {
        for tied in [true, false] {
            let a = Arch { vocab: 100, d: 32, ff: 64, layers: 3, heads: 4, kv: 2, max_seq: 64, eps: 1e-6, theta: 1e4, tied };
            for vector in [false, true] {
                let mut t: Vec<(usize, usize)> = a.tensors().iter().filter(|t| t.vector == vector)
                    .map(|t| (t.off, t.shape.iter().product())).collect();
                t.sort();
                let mut end = 0;
                for (o, n) in t { assert_eq!(o, end); end += n; }
                assert_eq!(end, if vector { a.n_vec() } else { a.n_mat() });
            }
        }
    }
}
