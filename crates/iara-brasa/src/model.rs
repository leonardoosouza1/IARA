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

// ── Scratch buffers ─────────────────────────────────────────────────

/// Pre-allocated GPU scratch tensors for BRASA forward pass.
///
/// All shapes are for a single sequence (batch=1) of length `seq_len`.
/// Reused across forward calls when `seq_len` does not grow.
pub struct BrasaScratch {
    /// Maximum sequence length these buffers support.
    pub seq_len: usize,

    // ── ByteEmbed scratch ──────────────────────────────────────────
    /// Raw embedding (lookup + bits): `[seq_len, raw_dim]`.
    pub raw_embed: Tensor,
    /// Projection output: `[seq_len, d_model]`.
    pub proj_scratch: Tensor,

    // ── Hidden state ───────────────────────────────────────────────
    /// Current hidden state: `[seq_len, d_model]`.
    pub x: Tensor,
    /// Residual stream copy: `[seq_len, d_model]`.
    pub residual: Tensor,

    // ── Norm scratch ───────────────────────────────────────────────
    /// Norm output: `[seq_len, d_model]`.
    pub norm_out: Tensor,
    /// Per-row inverse RMS/std: `[seq_len]`.
    pub norm_rstd: Tensor,
    /// Per-row mean (for LayerNorm; unused by RMSNorm): `[seq_len]`.
    pub norm_mean: Tensor,

    // ── Conv n-gram scratch ────────────────────────────────────────
    /// Per-conv output: one `[seq_len, d_model]` per conv kernel.
    pub conv_scratches: Vec<Tensor>,
    /// Concatenated conv outputs: `[seq_len, n_kernels * d_model]`.
    pub conv_concat: Tensor,

    // ── Attention scratch ──────────────────────────────────────────
    /// Q projection: `[seq_len, n_heads * d_head]`.
    pub q_buf: Tensor,
    /// K projection (original KV dim): `[seq_len, n_kv_heads * d_head]`.
    pub k_buf: Tensor,
    /// V projection (original KV dim): `[seq_len, n_kv_heads * d_head]`.
    pub v_buf: Tensor,
    /// K expanded for GQA: `[seq_len, n_heads * d_head]`.
    pub k_exp: Tensor,
    /// V expanded for GQA: `[seq_len, n_heads * d_head]`.
    pub v_exp: Tensor,
    /// Attention output (before out_proj): `[seq_len, n_heads * d_head]`.
    pub attn_buf: Tensor,
    /// Attention score matrix: `[n_heads * seq_len, seq_len]`.
    pub attn_scores: Tensor,

    // ── MLP scratch ────────────────────────────────────────────────
    /// SwiGLU gate projection: `[seq_len, d_ff]`.
    pub mlp_gate: Tensor,
    /// SwiGLU up projection: `[seq_len, d_ff]`.
    pub mlp_up: Tensor,
    /// SwiGLU hidden (after activation): `[seq_len, d_ff]`.
    pub mlp_hidden: Tensor,
    /// SwiGLU gate pre-activation (saved for backward): `[seq_len, d_ff]`.
    pub mlp_gate_pre_act: Tensor,

    // ── Output ─────────────────────────────────────────────────────
    /// Logits: `[seq_len, 256]`.
    pub logits: Tensor,
}

impl BrasaScratch {
    /// Allocate all scratch tensors for a given config and sequence length.
    pub fn alloc(config: &BrasaConfig, seq_len: usize) -> Self {
        let d = config.d_model;
        let d_head = d / config.n_heads;
        let kv_dim = config.n_kv_heads * d_head;
        let q_dim = config.n_heads * d_head; // == d_model
        let ff = config.d_ff;
        let raw_dim = config.raw_embed_dim();
        let n_k = config.conv_kernels.len();
        let v = BrasaConfig::VOCAB_SIZE;
        let batch = 1usize;
        let scores_rows = batch * config.n_heads * seq_len;

        let z = |rows: usize, cols: usize| -> Tensor {
            Tensor::zeros(&[rows, cols], DType::F32)
                .unwrap_or_else(|e| panic!("BrasaScratch::alloc [{rows}, {cols}]: {e}"))
        };
        let z1 = |len: usize| -> Tensor {
            Tensor::zeros(&[len], DType::F32)
                .unwrap_or_else(|e| panic!("BrasaScratch::alloc [{len}]: {e}"))
        };

        let conv_scratches: Vec<Tensor> = (0..n_k)
            .map(|_| z(seq_len, d))
            .collect();

        Self {
            seq_len,
            raw_embed: z(seq_len, raw_dim),
            proj_scratch: z(seq_len, d),
            x: z(seq_len, d),
            residual: z(seq_len, d),
            norm_out: z(seq_len, d),
            norm_rstd: z1(seq_len),
            norm_mean: z1(seq_len),
            conv_scratches,
            conv_concat: z(seq_len, n_k * d),
            q_buf: z(seq_len, q_dim),
            k_buf: z(seq_len, kv_dim),
            v_buf: z(seq_len, kv_dim),
            k_exp: z(seq_len, q_dim),
            v_exp: z(seq_len, q_dim),
            attn_buf: z(seq_len, q_dim),
            attn_scores: z(scores_rows, seq_len),
            mlp_gate: z(seq_len, ff),
            mlp_up: z(seq_len, ff),
            mlp_hidden: z(seq_len, ff),
            mlp_gate_pre_act: z(seq_len, ff),
            logits: z(seq_len, v),
        }
    }

    /// Approximate VRAM usage in bytes.
    pub fn vram_bytes(&self) -> usize {
        let mut total = 0usize;
        // Helper: add size of each tensor
        total += self.raw_embed.size_bytes();
        total += self.proj_scratch.size_bytes();
        total += self.x.size_bytes();
        total += self.residual.size_bytes();
        total += self.norm_out.size_bytes();
        total += self.norm_rstd.size_bytes();
        total += self.norm_mean.size_bytes();
        for s in &self.conv_scratches {
            total += s.size_bytes();
        }
        total += self.conv_concat.size_bytes();
        total += self.q_buf.size_bytes();
        total += self.k_buf.size_bytes();
        total += self.v_buf.size_bytes();
        total += self.k_exp.size_bytes();
        total += self.v_exp.size_bytes();
        total += self.attn_buf.size_bytes();
        total += self.attn_scores.size_bytes();
        total += self.mlp_gate.size_bytes();
        total += self.mlp_up.size_bytes();
        total += self.mlp_hidden.size_bytes();
        total += self.mlp_gate_pre_act.size_bytes();
        total += self.logits.size_bytes();
        total
    }
}

// ── BRASA Model ─────────────────────────────────────────────────────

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
    /// Output projection: d_model -> 256 (byte logits).
    pub head: Linear,
    /// Pre-allocated GPU scratch buffers (lazily initialized).
    scratch: Option<BrasaScratch>,
    /// RoPE cosine cache on GPU: `[max_seq_len, d_head/2]`.
    rope_cos_dev: GpuPtr,
    /// RoPE sine cache on GPU: `[max_seq_len, d_head/2]`.
    rope_sin_dev: GpuPtr,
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

        Self {
            config,
            embed,
            conv,
            blocks,
            final_norm,
            head,
            scratch: None,
            rope_cos_dev: GpuPtr::null(),
            rope_sin_dev: GpuPtr::null(),
        }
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

    /// Initialize RoPE cos/sin caches and upload to GPU.
    ///
    /// Must be called before `forward_gpu`.
    /// `rope_base` is the RoPE frequency base (10000 for LLaMA-style).
    pub fn init_rope_cache(&mut self, rope_base: f32, gpu: &mut GpuContext) {
        let d_head = self.config.d_model / self.config.n_heads;
        let half_d = d_head / 2;
        let max_seq = self.config.max_seq_len;
        let total = max_seq * half_d;

        let mut cos_cache = vec![0.0f32; total];
        let mut sin_cache = vec![0.0f32; total];

        for p in 0..max_seq {
            for i in 0..half_d {
                let freq = (-(rope_base.ln()) * (2.0 * i as f32 / d_head as f32)).exp();
                let angle = p as f32 * freq;
                let idx = p * half_d + i;
                cos_cache[idx] = angle.cos();
                sin_cache[idx] = angle.sin();
            }
        }

        self.rope_cos_dev = gpu.alloc_f32(total).expect("BrasaModel: alloc rope cos");
        unsafe { gpu.copy_h2d(&cos_cache, self.rope_cos_dev).expect("H2D rope cos"); }
        self.rope_sin_dev = gpu.alloc_f32(total).expect("BrasaModel: alloc rope sin");
        unsafe { gpu.copy_h2d(&sin_cache, self.rope_sin_dev).expect("H2D rope sin"); }
    }

    /// Run the full GPU forward pass: bytes -> logits.
    ///
    /// Returns the logits as a flat `Vec<f32>` of shape `[seq_len, 256]`.
    ///
    /// # Steps
    ///
    /// 1. ByteEmbed: build raw embed on host, upload, project + pos add on GPU.
    /// 2. ConvNgram: causal conv front-end on GPU.
    /// 3. N x TransformerBlock: RMSNorm -> GQA attention -> residual -> RMSNorm -> SwiGLU -> residual.
    /// 4. Final RMSNorm -> head linear -> logits over 256 bytes.
    /// 5. D2H and return.
    ///
    /// Scratch buffers are allocated lazily and cached for reuse.
    pub fn forward_gpu(
        &mut self,
        input_bytes: &[u8],
        gpu: &mut GpuContext,
    ) -> Vec<f32> {
        let seq_len = input_bytes.len();
        let d = self.config.d_model;
        let n = seq_len; // batch=1

        // Lazily allocate scratch buffers.
        let need_alloc = match &self.scratch {
            Some(s) => s.seq_len < seq_len,
            None => true,
        };
        if need_alloc {
            self.scratch = Some(BrasaScratch::alloc(&self.config, seq_len));
        }
        let scratch = self.scratch.as_ref().unwrap();

        // ── 1. ByteEmbed: bytes -> d_model hidden state ─────────────
        self.embed.forward_gpu(
            input_bytes,
            scratch.raw_embed.view(),
            scratch.proj_scratch.view(),
            scratch.x.view(),
            seq_len,
            gpu,
        );

        // ── 2. ConvNgram: local byte patterns ───────────────────────
        // Save x into conv_input (the conv reads from x, writes to conv output,
        // then we overwrite x with the gated result).
        let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
        let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
        unsafe {
            gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                .expect("BrasaModel::forward_gpu: D2D save embed for conv");
        }

        self.conv.forward_gpu(
            scratch.residual.view(), // conv reads from saved embed
            &scratch.conv_scratches,
            scratch.conv_concat.view(),
            scratch.x.view(),       // conv gated output overwrites x
            seq_len,
            gpu,
        );

        // ── 3. Transformer block stack ──────────────────────────────
        let batch = 1usize;
        for block_idx in 0..self.blocks.len() {
            // norm1
            match &self.blocks[block_idx].norm1 {
                NormLayer::RMS(rms) => rms.forward(
                    gpu,
                    scratch.x.view(),
                    scratch.norm_out.view(),
                    scratch.norm_rstd.view(),
                ),
                NormLayer::LN(ln) => ln.forward(
                    gpu,
                    scratch.x.view(),
                    scratch.norm_out.view(),
                    scratch.norm_mean.view(),
                    scratch.norm_rstd.view(),
                ),
            }

            // Save residual.
            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                    .expect("D2D residual save");
            }

            // Attention.
            self.blocks[block_idx].attention.forward(
                scratch.norm_out.view(),
                scratch.q_buf.view(),
                scratch.k_buf.view(),
                scratch.v_buf.view(),
                scratch.k_exp.view(),
                scratch.v_exp.view(),
                scratch.attn_buf.view(),
                scratch.attn_scores.view(),
                scratch.x.view(),
                batch,
                seq_len,
                self.rope_cos_dev,
                self.rope_sin_dev,
                gpu,
            );

            // Residual add: x = attn_out + residual.
            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.add_f32(x_ptr, res_ptr, x_ptr, n * d)
                    .expect("residual add post-attn");
            }

            // norm2
            match &self.blocks[block_idx].norm2 {
                NormLayer::RMS(rms) => rms.forward(
                    gpu,
                    scratch.x.view(),
                    scratch.norm_out.view(),
                    scratch.norm_rstd.view(),
                ),
                NormLayer::LN(ln) => ln.forward(
                    gpu,
                    scratch.x.view(),
                    scratch.norm_out.view(),
                    scratch.norm_mean.view(),
                    scratch.norm_rstd.view(),
                ),
            }

            // Save residual for MLP.
            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                    .expect("D2D residual save mlp");
            }

            // MLP.
            match &self.blocks[block_idx].mlp {
                MlpBlock::Standard(mlp) => {
                    mlp.forward(
                        gpu,
                        scratch.norm_out.view(),
                        scratch.mlp_hidden.view(),
                        scratch.mlp_gate_pre_act.view(),
                        scratch.x.view(),
                    );
                }
                MlpBlock::Swiglu(mlp) => {
                    mlp.forward(
                        gpu,
                        scratch.norm_out.view(),
                        scratch.mlp_gate.view(),
                        scratch.mlp_up.view(),
                        scratch.mlp_hidden.view(),
                        scratch.mlp_gate_pre_act.view(),
                        scratch.x.view(),
                    );
                }
            }

            // Residual add: x = mlp_out + residual.
            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.add_f32(x_ptr, res_ptr, x_ptr, n * d)
                    .expect("residual add post-mlp");
            }
        }

        // ── 4. Final norm ───────────────────────────────────────────
        self.final_norm.forward(
            gpu,
            scratch.x.view(),
            scratch.norm_out.view(),
            scratch.norm_rstd.view(),
        );

        // ── 5. Output head: [seq_len, d_model] -> [seq_len, 256] ───
        self.head.forward(gpu, scratch.norm_out.view(), scratch.logits.view());

        // ── 6. D2H logits ───────────────────────────────────────────
        let logits_ptr = GpuPtr(scratch.logits.ptr() as *mut c_void);
        let total_logits = seq_len * BrasaConfig::VOCAB_SIZE;
        let mut logits_host = vec![0.0f32; total_logits];
        unsafe {
            gpu.copy_d2h(logits_ptr, &mut logits_host)
                .expect("BrasaModel::forward_gpu: D2H logits failed");
        }

        logits_host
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
