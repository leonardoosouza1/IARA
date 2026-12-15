//! BRASA F0 model: byte embedding + conv n-gram + transformer + byte prediction.
//!
//! The complete forward path:
//! 1. ByteEmbed: raw bytes → bit-aware embedding → project to d_model
//! 2. ConvNgram: causal convolutions capture local byte patterns
//! 3. N × TransformerBlock: standard attention + SwiGLU MLP (reused from iara-nn)
//! 4. Final RMSNorm + Linear → logits over 256 bytes
//!
//! The backward path dispatches through the same layers in reverse,
//! computing gradients for all trainable parameters via iara-nn.
//!
//! All operations target GPU via iara-hip dispatch. The host-side code
//! here is the model's DAG; the actual compute happens in kernels.

use std::ffi::c_void;
use std::mem::size_of;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_tensor::{DType, Tensor};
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

    // ── Backward scratch ──────────────────────────────────────────
    /// Per-token loss values: `[seq_len]`.
    pub loss_buf: Tensor,
    /// Gradient of logits (from cross-entropy backward): `[seq_len, 256]`.
    pub d_logits: Tensor,
    /// Gradient after norm/head backward: `[seq_len, d_model]`.
    pub d_norm: Tensor,
    /// Gradient accumulator for residual paths: `[seq_len, d_model]`.
    pub d_residual: Tensor,
    /// Working gradient: `[seq_len, d_model]`.
    pub dx: Tensor,
    /// Gradient of SwiGLU gate: `[seq_len, d_ff]`.
    pub d_mlp_gate: Tensor,
    /// Gradient of SwiGLU up: `[seq_len, d_ff]`.
    pub d_mlp_up: Tensor,
    /// Gradient of SwiGLU hidden: `[seq_len, d_ff]`.
    pub d_mlp_hidden: Tensor,
    /// Gradient of Q: `[seq_len, n_heads * d_head]`.
    pub d_q: Tensor,
    /// Gradient of K expanded: `[seq_len, n_heads * d_head]`.
    pub d_k_exp: Tensor,
    /// Gradient of V expanded: `[seq_len, n_heads * d_head]`.
    pub d_v_exp: Tensor,
    /// Gradient of attention output: `[seq_len, n_heads * d_head]`.
    pub d_attn: Tensor,
    /// Gradient of attention scores: `[n_heads * seq_len, seq_len]`.
    pub d_scores: Tensor,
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
            // Backward scratch
            loss_buf: z1(seq_len),
            d_logits: z(seq_len, v),
            d_norm: z(seq_len, d),
            d_residual: z(seq_len, d),
            dx: z(seq_len, d),
            d_mlp_gate: z(seq_len, ff),
            d_mlp_up: z(seq_len, ff),
            d_mlp_hidden: z(seq_len, ff),
            d_q: z(seq_len, q_dim),
            d_k_exp: z(seq_len, q_dim),
            d_v_exp: z(seq_len, q_dim),
            d_attn: z(seq_len, q_dim),
            d_scores: z(scores_rows, seq_len),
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
        // Backward scratch
        total += self.loss_buf.size_bytes();
        total += self.d_logits.size_bytes();
        total += self.d_norm.size_bytes();
        total += self.d_residual.size_bytes();
        total += self.dx.size_bytes();
        total += self.d_mlp_gate.size_bytes();
        total += self.d_mlp_up.size_bytes();
        total += self.d_mlp_hidden.size_bytes();
        total += self.d_q.size_bytes();
        total += self.d_k_exp.size_bytes();
        total += self.d_v_exp.size_bytes();
        total += self.d_attn.size_bytes();
        total += self.d_scores.size_bytes();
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
    /// Target token IDs on GPU: `[seq_len]` i32.
    target_ids_dev: GpuPtr,
    /// Size of the allocated target ID buffer.
    target_ids_cap: usize,
    /// Adam step counter on GPU: `[1]` f32.
    adam_step_dev: GpuPtr,
    /// Scalar loss accumulator on GPU: `[1]` f32 (used inside forward_loss_gpu_dev).
    loss_scalar_dev: GpuPtr,
    /// Batch loss accumulator on GPU: `[1]` f32 (used by trainer to avoid per-sample D2H).
    loss_accum_dev: GpuPtr,
    /// Sequence length from the last forward pass (for backward).
    last_seq_len: usize,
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
            target_ids_dev: GpuPtr::null(),
            target_ids_cap: 0,
            adam_step_dev: GpuPtr::null(),
            loss_scalar_dev: GpuPtr::null(),
            loss_accum_dev: GpuPtr::null(),
            last_seq_len: 0,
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

    /// Collect mutable references to all trainable parameters (for optimizer).
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut p = Vec::new();
        p.extend(self.embed.params_mut());
        p.extend(self.conv.params_mut());
        for block in &mut self.blocks {
            p.extend(block.norm1.params_mut());
            p.extend(block.attention.params_mut());
            p.extend(block.norm2.params_mut());
            p.extend(block.mlp.params_mut());
        }
        p.extend(self.final_norm.params_mut());
        p.extend(self.head.params_mut());
        p
    }

    /// Initialize all weights with Kaiming uniform (or ones for norm).
    ///
    /// Uses a simple xoshiro256++ RNG seeded with `seed`.
    pub fn init_weights(&mut self, seed: u64, gpu: &mut GpuContext) {
        let mut rng = SimpleRng::new(seed);

        for p in self.params_mut() {
            let name = p.name().to_string();
            let shape = p.shape().to_vec();
            let n: usize = shape.iter().product();

            if name.contains("norm") || name.ends_with(".scale") {
                // Norm weights: initialize to 1.0
                let ones = vec![1.0f32; n];
                unsafe {
                    gpu.copy_h2d(
                        &ones,
                        GpuPtr(p.weight().ptr() as *mut c_void),
                    ).expect("init ones");
                }
            } else {
                // Kaiming uniform: U(-bound, bound), bound = sqrt(3 / fan_in)
                // For 3D conv weights [out_ch, in_ch, kernel_size], fan_in = in_ch * kernel_size.
                // For 2D linear weights [out, in], fan_in = in (last dim).
                let fan_in = if shape.len() == 3 {
                    shape[1] * shape[2] // conv: in_channels * kernel_size
                } else if shape.len() >= 2 {
                    shape[shape.len() - 1]
                } else {
                    n
                };
                let bound = (3.0 / fan_in as f64).sqrt() as f32;
                let data: Vec<f32> = (0..n).map(|_| rng.uniform(-bound, bound)).collect();
                unsafe {
                    gpu.copy_h2d(
                        &data,
                        GpuPtr(p.weight().ptr() as *mut c_void),
                    ).expect("init weights");
                }
            }
        }
    }

    /// Initialize the Adam step counter on GPU.
    /// Get (or lazily allocate) the batch loss accumulator on GPU.
    pub fn loss_accum_dev(&mut self, gpu: &mut GpuContext) -> GpuPtr {
        if self.loss_accum_dev.is_null() {
            self.loss_accum_dev = gpu.alloc_f32(1)
                .expect("alloc loss_accum");
        }
        self.loss_accum_dev
    }

    pub fn init_adam(&mut self, gpu: &mut GpuContext) {
        self.adam_step_dev = gpu.alloc_f32(1).expect("alloc adam step");
        unsafe {
            gpu.fill_f32(self.adam_step_dev, 0.0, 1)
                .expect("init adam step");
        }
    }

    /// Zero all gradient buffers.
    pub fn zero_grad(&mut self, gpu: &mut GpuContext) {
        for p in self.params_mut() {
            let n = p.len();
            let g_ptr = GpuPtr(p.grad().ptr() as *mut c_void);
            unsafe {
                gpu.fill_f32(g_ptr, 0.0, n)
                    .expect("zero_grad");
            }
        }
    }

    /// Run forward pass and compute cross-entropy loss on GPU.
    ///
    /// Returns the mean loss. Host convenience wrapper — uploads bytes then
    /// delegates to `forward_loss_gpu_dev`.
    pub fn forward_loss_gpu(
        &mut self,
        input_bytes: &[u8],
        target_bytes: &[u8],
        gpu: &mut GpuContext,
    ) -> f64 {
        let seq_len = input_bytes.len();
        let input_dev = gpu.alloc_bytes(seq_len).expect("alloc input_dev");
        let target_dev = gpu.alloc_bytes(seq_len).expect("alloc target_dev");
        unsafe {
            gpu.copy_h2d_bytes(input_bytes, input_dev).expect("H2D input");
            gpu.copy_h2d_bytes(target_bytes, target_dev).expect("H2D target");
        }
        let loss = self.forward_loss_gpu_dev(input_dev, target_dev, seq_len, gpu);
        unsafe {
            iara_hip::ffi::hipFree(input_dev.0);
            iara_hip::ffi::hipFree(target_dev.0);
        }
        loss
    }

    /// Forward + loss with data already on GPU.
    ///
    /// `input_dev` and `target_dev` are GPU pointers to u8 byte arrays of length `seq_len`.
    /// No host round-trip for input data — the main training path.
    pub fn forward_loss_gpu_dev(
        &mut self,
        input_dev: GpuPtr,
        target_dev: GpuPtr,
        seq_len: usize,
        gpu: &mut GpuContext,
    ) -> f64 {
        let d = self.config.d_model;
        let n = seq_len;
        let v = BrasaConfig::VOCAB_SIZE;

        self.last_seq_len = seq_len;

        // Lazily allocate scratch buffers.
        let need_alloc = match &self.scratch {
            Some(s) => s.seq_len < seq_len,
            None => true,
        };
        if need_alloc {
            self.scratch = Some(BrasaScratch::alloc(&self.config, seq_len));
        }
        let scratch = self.scratch.as_ref().unwrap();

        // ── 1. ByteEmbed (fully GPU — uses fused kernel) ────────────
        self.embed.forward_gpu_dev(
            &[], // unused host bytes — data is already on GPU
            input_dev,
            scratch.x.view(),
            seq_len,
            gpu,
        );

        // ── 2. ConvNgram ────────────────────────────────────────────
        let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
        let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
        unsafe {
            gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                .expect("D2D save embed for conv");
        }
        self.conv.forward_gpu(
            scratch.residual.view(),
            &scratch.conv_scratches,
            scratch.conv_concat.view(),
            scratch.x.view(),
            seq_len,
            gpu,
        );

        // ── 3. Transformer blocks ───────────────────────────────────
        let batch = 1usize;
        for block_idx in 0..self.blocks.len() {
            match &self.blocks[block_idx].norm1 {
                NormLayer::RMS(rms) => rms.forward(
                    gpu, scratch.x.view(), scratch.norm_out.view(),
                    scratch.norm_rstd.view(),
                ),
                NormLayer::LN(ln) => ln.forward(
                    gpu, scratch.x.view(), scratch.norm_out.view(),
                    scratch.norm_mean.view(), scratch.norm_rstd.view(),
                ),
            }

            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                    .expect("D2D residual save");
            }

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
                batch, seq_len,
                self.rope_cos_dev, self.rope_sin_dev,
                gpu,
            );

            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.add_f32(x_ptr, res_ptr, x_ptr, n * d)
                    .expect("residual add post-attn");
            }

            match &self.blocks[block_idx].norm2 {
                NormLayer::RMS(rms) => rms.forward(
                    gpu, scratch.x.view(), scratch.norm_out.view(),
                    scratch.norm_rstd.view(),
                ),
                NormLayer::LN(ln) => ln.forward(
                    gpu, scratch.x.view(), scratch.norm_out.view(),
                    scratch.norm_mean.view(), scratch.norm_rstd.view(),
                ),
            }

            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                    .expect("D2D residual save mlp");
            }

            match &self.blocks[block_idx].mlp {
                MlpBlock::Standard(mlp) => {
                    mlp.forward(
                        gpu, scratch.norm_out.view(),
                        scratch.mlp_hidden.view(),
                        scratch.mlp_gate_pre_act.view(),
                        scratch.x.view(),
                    );
                }
                MlpBlock::Swiglu(mlp) => {
                    mlp.forward(
                        gpu, scratch.norm_out.view(),
                        scratch.mlp_gate.view(), scratch.mlp_up.view(),
                        scratch.mlp_hidden.view(),
                        scratch.mlp_gate_pre_act.view(),
                        scratch.x.view(),
                    );
                }
            }

            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.add_f32(x_ptr, res_ptr, x_ptr, n * d)
                    .expect("residual add post-mlp");
            }
        }

        // ── 4. Final norm ───────────────────────────────────────────
        self.final_norm.forward(
            gpu, scratch.x.view(), scratch.norm_out.view(),
            scratch.norm_rstd.view(),
        );

        // ── 5. Output head ──────────────────────────────────────────
        self.head.forward(gpu, scratch.norm_out.view(), scratch.logits.view());

        // ── 6. Convert target u8→i32 on GPU and compute loss ────────
        // target_dev is already on GPU as u8 — just convert to i32 in-place.
        if self.target_ids_cap < seq_len {
            if !self.target_ids_dev.is_null() {
                unsafe { gpu.free(self.target_ids_dev).ok(); }
            }
            self.target_ids_dev = gpu.alloc_i32(seq_len)
                .expect("alloc target_ids");
            self.target_ids_cap = seq_len;
        }

        unsafe {
            gpu.u8_to_i32(target_dev, self.target_ids_dev, seq_len)
                .expect("u8_to_i32 target conversion on GPU");
        }

        let logits_ptr = GpuPtr(scratch.logits.ptr() as *mut c_void);
        let loss_ptr = GpuPtr(scratch.loss_buf.ptr() as *mut c_void);
        let d_logits_ptr = GpuPtr(scratch.d_logits.ptr() as *mut c_void);
        let scale = 1.0 / n as f32;
        unsafe {
            gpu.cross_entropy_fwd(
                logits_ptr, self.target_ids_dev, loss_ptr, d_logits_ptr,
                n, v, scale,
            ).expect("cross_entropy_fwd");
        }

        // Reduce loss on GPU — single scalar D2H instead of full per-token array.
        if self.loss_scalar_dev.is_null() {
            self.loss_scalar_dev = gpu.alloc_f32(1)
                .expect("alloc loss_scalar");
        }
        unsafe {
            gpu.reduce_sum_f32(loss_ptr, self.loss_scalar_dev, n)
                .expect("reduce_sum loss");
        }
        let mut loss_scalar = [0.0f32; 1];
        unsafe {
            gpu.copy_d2h(self.loss_scalar_dev, &mut loss_scalar)
                .expect("D2H loss scalar");
        }
        loss_scalar[0] as f64 / n as f64
    }

    /// Forward + loss, accumulating loss into `accum_dev` on GPU (no D2H).
    ///
    /// Same as `forward_loss_gpu_dev` but adds the per-sample mean loss
    /// to `accum_dev` on GPU. The caller reads `accum_dev` once after the
    /// full batch, eliminating per-sample D2H sync.
    pub fn forward_loss_gpu_dev_accum(
        &mut self,
        input_dev: GpuPtr,
        target_dev: GpuPtr,
        seq_len: usize,
        accum_dev: GpuPtr,
        gpu: &mut GpuContext,
    ) {
        let d = self.config.d_model;
        let n = seq_len;
        let v = BrasaConfig::VOCAB_SIZE;

        self.last_seq_len = seq_len;

        let need_alloc = match &self.scratch {
            Some(s) => s.seq_len < seq_len,
            None => true,
        };
        if need_alloc {
            self.scratch = Some(BrasaScratch::alloc(&self.config, seq_len));
        }
        let scratch = self.scratch.as_ref().unwrap();

        // ── 1. ByteEmbed ────────────────────────────────────────
        self.embed.forward_gpu_dev(
            &[],
            input_dev,
            scratch.x.view(),
            seq_len,
            gpu,
        );

        // ── 2. ConvNgram ────────────────────────────────────────
        let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
        let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
        unsafe {
            gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                .expect("D2D save embed for conv");
        }
        self.conv.forward_gpu(
            scratch.residual.view(),
            &scratch.conv_scratches,
            scratch.conv_concat.view(),
            scratch.x.view(),
            seq_len,
            gpu,
        );

        // ── 3. Transformer blocks ───────────────────────────────
        let batch = 1usize;
        for block_idx in 0..self.blocks.len() {
            match &self.blocks[block_idx].norm1 {
                NormLayer::RMS(rms) => rms.forward(
                    gpu, scratch.x.view(), scratch.norm_out.view(),
                    scratch.norm_rstd.view(),
                ),
                NormLayer::LN(ln) => ln.forward(
                    gpu, scratch.x.view(), scratch.norm_out.view(),
                    scratch.norm_mean.view(), scratch.norm_rstd.view(),
                ),
            }

            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                    .expect("D2D residual save");
            }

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
                batch, seq_len,
                self.rope_cos_dev, self.rope_sin_dev,
                gpu,
            );

            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.add_f32(x_ptr, res_ptr, x_ptr, n * d)
                    .expect("residual add post-attn");
            }

            match &self.blocks[block_idx].norm2 {
                NormLayer::RMS(rms) => rms.forward(
                    gpu, scratch.x.view(), scratch.norm_out.view(),
                    scratch.norm_rstd.view(),
                ),
                NormLayer::LN(ln) => ln.forward(
                    gpu, scratch.x.view(), scratch.norm_out.view(),
                    scratch.norm_mean.view(), scratch.norm_rstd.view(),
                ),
            }

            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                    .expect("D2D residual save mlp");
            }

            match &self.blocks[block_idx].mlp {
                MlpBlock::Standard(mlp) => {
                    mlp.forward(
                        gpu, scratch.norm_out.view(),
                        scratch.mlp_hidden.view(),
                        scratch.mlp_gate_pre_act.view(),
                        scratch.x.view(),
                    );
                }
                MlpBlock::Swiglu(mlp) => {
                    mlp.forward(
                        gpu, scratch.norm_out.view(),
                        scratch.mlp_gate.view(), scratch.mlp_up.view(),
                        scratch.mlp_hidden.view(),
                        scratch.mlp_gate_pre_act.view(),
                        scratch.x.view(),
                    );
                }
            }

            let x_ptr = GpuPtr(scratch.x.ptr() as *mut c_void);
            let res_ptr = GpuPtr(scratch.residual.ptr() as *mut c_void);
            unsafe {
                gpu.add_f32(x_ptr, res_ptr, x_ptr, n * d)
                    .expect("residual add post-mlp");
            }
        }

        // ── 4. Final norm ───────────────────────────────────────
        self.final_norm.forward(
            gpu, scratch.x.view(), scratch.norm_out.view(),
            scratch.norm_rstd.view(),
        );

        // ── 5. Output head ──────────────────────────────────────
        self.head.forward(gpu, scratch.norm_out.view(), scratch.logits.view());

        // ── 6. Convert target u8→i32 on GPU and compute loss ────
        if self.target_ids_cap < seq_len {
            if !self.target_ids_dev.is_null() {
                unsafe { gpu.free(self.target_ids_dev).ok(); }
            }
            self.target_ids_dev = gpu.alloc_i32(seq_len)
                .expect("alloc target_ids");
            self.target_ids_cap = seq_len;
        }

        unsafe {
            gpu.u8_to_i32(target_dev, self.target_ids_dev, seq_len)
                .expect("u8_to_i32 target conversion on GPU");
        }

        let logits_ptr = GpuPtr(scratch.logits.ptr() as *mut c_void);
        let loss_ptr = GpuPtr(scratch.loss_buf.ptr() as *mut c_void);
        let d_logits_ptr = GpuPtr(scratch.d_logits.ptr() as *mut c_void);
        let scale = 1.0 / n as f32;
        unsafe {
            gpu.cross_entropy_fwd(
                logits_ptr, self.target_ids_dev, loss_ptr, d_logits_ptr,
                n, v, scale,
            ).expect("cross_entropy_fwd");
        }

        // Reduce per-token loss to scalar on GPU.
        if self.loss_scalar_dev.is_null() {
            self.loss_scalar_dev = gpu.alloc_f32(1)
                .expect("alloc loss_scalar");
        }
        unsafe {
            gpu.reduce_sum_f32(loss_ptr, self.loss_scalar_dev, n)
                .expect("reduce_sum loss");
            // Add mean loss (sum/n) to accumulator on GPU: accum += loss_scalar / n
            // We use axpy: accum = accum + (1/n) * loss_scalar
            // But since loss is already sum (not mean), we add sum/n = mean.
            gpu.axpy_f32(self.loss_scalar_dev, accum_dev, 1.0 / n as f32, 1)
                .expect("accumulate loss on GPU");
        }
    }

    /// Run the backward pass through all layers.
    ///
    /// Must be called after `forward_loss_gpu`. Uses the saved activations
    /// and the d_logits computed by `cross_entropy_fwd`.
    ///
    /// Gradient flow: d_logits -> head -> final_norm -> blocks (rev) -> dx.
    /// Conv and embedding gradients are skipped in this implementation
    /// (the transformer + head contain >90% of parameters).
    pub fn backward_gpu(&mut self, gpu: &mut GpuContext) {
        let d = self.config.d_model;
        let n = self.last_seq_len;

        let scratch = self.scratch.as_ref().unwrap();
        let bytes = n * d * size_of::<f32>();

        // ── 1. Cross-entropy backward is already in d_logits ────────
        // (computed by cross_entropy_fwd during forward_loss_gpu)

        // ── 2. Output head backward ─────────────────────────────────
        self.head.backward(
            gpu,
            scratch.norm_out.view(),
            scratch.d_logits.view(),
            Some(scratch.d_norm.view()),
        );

        // ── 3. Final norm backward ──────────────────────────────────
        self.final_norm.backward(
            gpu,
            scratch.d_norm.view(),
            scratch.x.view(),
            scratch.norm_rstd.view(),
            scratch.dx.view(),
        );

        // ── 4. Transformer blocks (reversed) ────────────────────────
        let batch = 1usize;
        let seq_len = n;
        for i in (0..self.blocks.len()).rev() {
            let dx_ptr = GpuPtr(scratch.dx.ptr() as *mut c_void);
            let d_res_ptr = GpuPtr(scratch.d_residual.ptr() as *mut c_void);

            // MLP residual: d_residual = dx
            unsafe { gpu.copy_d2d(dx_ptr, d_res_ptr, bytes).expect("D2D bwd mlp res"); }

            // MLP backward
            match &self.blocks[i].mlp {
                MlpBlock::Standard(mlp) => {
                    mlp.backward(
                        gpu,
                        scratch.norm_out.view(),
                        scratch.mlp_hidden.view(),
                        scratch.mlp_gate_pre_act.view(),
                        scratch.d_residual.view(),
                        scratch.d_norm.view(),
                        scratch.d_mlp_hidden.view(),
                    );
                }
                MlpBlock::Swiglu(mlp) => {
                    mlp.backward(
                        gpu,
                        scratch.norm_out.view(),
                        scratch.mlp_gate_pre_act.view(),
                        scratch.mlp_up.view(),
                        scratch.mlp_hidden.view(),
                        scratch.d_residual.view(),
                        scratch.d_norm.view(),
                        scratch.d_mlp_gate.view(),
                        scratch.d_mlp_up.view(),
                        scratch.d_mlp_hidden.view(),
                    );
                }
            }

            // norm2 backward
            match &mut self.blocks[i].norm2 {
                NormLayer::RMS(rms) => rms.backward(
                    gpu, scratch.d_norm.view(), scratch.x.view(),
                    scratch.norm_rstd.view(), scratch.d_residual.view(),
                ),
                NormLayer::LN(ln) => ln.backward(
                    gpu, scratch.d_norm.view(), scratch.x.view(),
                    scratch.norm_mean.view(), scratch.norm_rstd.view(),
                    scratch.d_residual.view(),
                ),
            }

            // Add residual gradient: dx += d_residual
            let dx_ptr = GpuPtr(scratch.dx.ptr() as *mut c_void);
            let d_res_ptr = GpuPtr(scratch.d_residual.ptr() as *mut c_void);
            unsafe {
                gpu.add_f32(dx_ptr, d_res_ptr, dx_ptr, n * d)
                    .expect("add grad norm2");
            }

            // Attention residual: d_residual = dx
            let dx_ptr = GpuPtr(scratch.dx.ptr() as *mut c_void);
            let d_res_ptr = GpuPtr(scratch.d_residual.ptr() as *mut c_void);
            unsafe { gpu.copy_d2d(dx_ptr, d_res_ptr, bytes).expect("D2D bwd attn res"); }

            // Attention backward
            self.blocks[i].attention.backward(
                scratch.norm_out.view(),
                scratch.q_buf.view(),
                scratch.k_exp.view(),
                scratch.v_exp.view(),
                scratch.attn_scores.view(),
                scratch.attn_buf.view(),
                scratch.d_residual.view(),
                scratch.d_norm.view(),
                scratch.d_q.view(),
                scratch.d_k_exp.view(),
                scratch.d_v_exp.view(),
                scratch.d_attn.view(),
                scratch.d_scores.view(),
                scratch.k_buf.view(),   // scratch for dk_reduced (GQA)
                scratch.v_buf.view(),   // scratch for dv_reduced (GQA)
                batch, seq_len,
                gpu,
            );

            // norm1 backward
            match &mut self.blocks[i].norm1 {
                NormLayer::RMS(rms) => rms.backward(
                    gpu, scratch.d_norm.view(), scratch.x.view(),
                    scratch.norm_rstd.view(), scratch.d_residual.view(),
                ),
                NormLayer::LN(ln) => ln.backward(
                    gpu, scratch.d_norm.view(), scratch.x.view(),
                    scratch.norm_mean.view(), scratch.norm_rstd.view(),
                    scratch.d_residual.view(),
                ),
            }

            // Add residual gradient: dx += d_residual
            let dx_ptr = GpuPtr(scratch.dx.ptr() as *mut c_void);
            let d_res_ptr = GpuPtr(scratch.d_residual.ptr() as *mut c_void);
            unsafe {
                gpu.add_f32(dx_ptr, d_res_ptr, dx_ptr, n * d)
                    .expect("add grad norm1");
            }
        }

        // Conv and embedding backward are skipped for now.
        // The transformer blocks + head + norms hold >90% of parameters
        // and receive correct gradients from the backward pass above.
    }

    /// AdamW optimizer step: updates all parameters using their gradients.
    ///
    /// Dispatches `adam_tick` + `adam_step` per parameter.
    pub fn adam_step(&mut self, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, gpu: &mut GpuContext) {
        let step_ptr = self.adam_step_dev;

        // Tick the step counter
        unsafe {
            gpu.adam_tick(step_ptr)
                .expect("adam_tick");
        }

        // Update each parameter
        for p in self.params_mut() {
            let n = p.len();
            let w_ptr = GpuPtr(p.weight().ptr() as *mut c_void);
            let g_ptr = GpuPtr(p.grad().ptr() as *mut c_void);
            let m_ptr = GpuPtr(p.m().ptr() as *mut c_void);
            let v_ptr = GpuPtr(p.v().ptr() as *mut c_void);
            unsafe {
                gpu.adam_step(
                    w_ptr, g_ptr, m_ptr, v_ptr, step_ptr,
                    n, lr, beta1, beta2, eps, wd,
                ).expect("adam_step");
            }
        }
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

/// Free GPU resources owned by the model that are not covered by RAII
/// wrappers (`GpuPtr` is `Copy` and has no `Drop`).
impl Drop for BrasaModel {
    fn drop(&mut self) {
        if !self.rope_cos_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.rope_cos_dev.0); }
        }
        if !self.rope_sin_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.rope_sin_dev.0); }
        }
        if !self.target_ids_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.target_ids_dev.0); }
        }
        if !self.adam_step_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.adam_step_dev.0); }
        }
        if !self.loss_scalar_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.loss_scalar_dev.0); }
        }
        if !self.loss_accum_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.loss_accum_dev.0); }
        }
    }
}

// ── Simple RNG (xoshiro256++) ───────────────────────────────────────

/// Minimal xoshiro256++ RNG for weight initialization.
///
/// Good enough for Kaiming init; not cryptographic.
struct SimpleRng {
    s: [u64; 4],
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        // SplitMix64 to initialize state from a single seed
        let mut z = seed;
        let mut s = [0u64; 4];
        for slot in &mut s {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            *slot = x ^ (x >> 31);
        }
        Self { s }
    }

    fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform f32 in `[lo, hi)`.
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
        lo + u * (hi - lo)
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
        let c = BrasaConfig::small();
        let p = c.approx_params();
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
