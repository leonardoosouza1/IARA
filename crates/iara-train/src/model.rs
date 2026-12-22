//! Full transformer model: embeddings + block stack + output head.
//!
//! [`TransformerModel`] wraps the iara-nn building blocks into a single
//! struct with [`forward`](TransformerModel::forward) (input tokens -> logits
//! -> cross-entropy loss) and [`backward`](TransformerModel::backward) (loss
//! gradients -> parameter gradients) methods.
//!
//! Scratch buffers are pre-allocated once at construction and reused every
//! training step.  The model never owns the optimizer state — that stays
//! in [`Trainer`](crate::Trainer).

use std::ffi::c_void;
use std::mem::size_of;

use iara_data::Batch;
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::ffi as hip_ffi;
use iara_nn::linear::Linear;
use iara_nn::param::Param;
use iara_nn::transformer::{Layout, MlpBlock, NormLayer, NormType, TransformerBlock};
use iara_nn::norm::{LayerNorm, RmsNorm};
use iara_tensor::{DType, Tensor, TensorBacking, TensorView};

// ── Scratch buffers ────────────────────────────────────────────────────

/// Pre-allocated GPU scratch tensors reused across training steps.
///
/// All shapes are for the *maximum* micro-batch that fits (B_max * T_max).
/// When a batch is smaller the same allocation is used via sub-views.
pub struct ModelBuffers {
    // ── Forward activations ──────────────────────────────────────────

    /// Hidden state: `[N, d_model]` where N = batch * seq_len.
    pub x: Tensor,
    /// Residual stream copy (for the add in residual connections).
    pub residual: Tensor,
    /// Norm output scratch: `[N, d_model]`.
    pub norm_out: Tensor,
    /// Per-row mean for LayerNorm: `[N]`.
    pub norm_mean: Tensor,
    /// Per-row inverse std (LayerNorm) or inverse RMS (RmsNorm): `[N]`.
    pub norm_rstd: Tensor,

    // ── Attention scratch ────────────────────────────────────────────

    /// Q projection output: `[N, n_heads * d_head]`.
    pub q_buf: Tensor,
    /// K projection output: `[N, n_kv_heads * d_head]`.
    pub k_buf: Tensor,
    /// V projection output: `[N, n_kv_heads * d_head]`.
    pub v_buf: Tensor,
    /// K expanded for GQA (repeat_kv): `[N, n_heads * d_head]`.
    pub k_exp: Tensor,
    /// V expanded for GQA (repeat_kv): `[N, n_heads * d_head]`.
    pub v_exp: Tensor,
    /// Attention output (before output projection): `[N, n_heads * d_head]`.
    pub attn_buf: Tensor,
    /// Attention score matrix: `[B * n_heads * T, T]`.
    pub attn_scores: Tensor,

    // ── MLP scratch ──────────────────────────────────────────────────

    /// MLP hidden activation: `[N, d_ff]`.
    pub mlp_hidden: Tensor,
    /// MLP pre-activation (saved for backward): `[N, d_ff]`.
    pub mlp_pre_act: Tensor,
    /// SwiGLU gate projection scratch: `[N, d_ff]`.
    pub mlp_gate: Tensor,
    /// SwiGLU up projection scratch: `[N, d_ff]`.
    pub mlp_up: Tensor,
    /// SwiGLU gate pre-activation (saved for backward): `[N, d_ff]`.
    pub mlp_gate_pre_act: Tensor,

    // ── Output head ──────────────────────────────────────────────────

    /// Logits: `[N, vocab_size]`.
    pub logits: Tensor,
    /// Per-token cross-entropy loss: `[N]`.
    pub loss_buf: Tensor,
    /// Scalar buffer for GPU-side loss reduction: `[1]`.
    pub loss_scalar: Tensor,

    // ── Backward gradient scratch ────────────────────────────────────

    /// Gradient flowing back through the hidden state: `[N, d_model]`.
    pub dx: Tensor,
    /// Residual gradient scratch: `[N, d_model]`.
    pub d_residual: Tensor,
    /// Norm backward scratch: `[N, d_model]`.
    pub d_norm: Tensor,
    /// dQ scratch: `[N, n_heads * d_head]`.
    pub d_q: Tensor,
    /// dK expanded scratch: `[N, n_heads * d_head]` (reduced to KV inside attention bwd).
    pub d_k: Tensor,
    /// dV expanded scratch: `[N, n_heads * d_head]` (reduced to KV inside attention bwd).
    pub d_v: Tensor,
    /// d_attn scratch: `[N, n_heads * d_head]`.
    pub d_attn: Tensor,
    /// d_scores scratch: `[B * n_heads * T, T]`.
    pub d_scores: Tensor,
    /// MLP backward hidden scratch: `[N, d_ff]`.
    pub d_mlp_hidden: Tensor,
    /// SwiGLU backward gate scratch: `[N, d_ff]`.
    pub d_mlp_gate: Tensor,
    /// SwiGLU backward up scratch: `[N, d_ff]`.
    pub d_mlp_up: Tensor,
    /// Logits gradient: `[N, vocab_size]`.
    pub d_logits: Tensor,
}

impl ModelBuffers {
    /// Allocate all scratch tensors for the given dimensions.
    ///
    /// `batch` and `seq_len` are explicit to avoid division-based inference
    /// of batch size from `n / max_seq_len` (which fails when seq_len < max_seq_len).
    fn alloc(
        batch: usize,
        seq_len: usize,
        layout: &Layout,
        dtype: DType,
    ) -> Self {
        let n = batch * seq_len;
        let d = layout.d_model;
        let d_head = layout.d_head();
        let kv_dim = layout.n_kv_heads * d_head;
        let q_dim = layout.n_heads * d_head; // == d_model
        let ff = layout.d_ff;
        let v = layout.vocab_size;
        let scores_rows = batch * layout.n_heads * seq_len;

        // Helper: allocate a 2D tensor; all todo!()s live inside Tensor::zeros.
        let z = |rows: usize, cols: usize| -> Tensor {
            Tensor::zeros(&[rows, cols], dtype)
                .unwrap_or_else(|e| panic!("ModelBuffers::alloc [{rows}, {cols}]: {e}"))
        };
        let z1 = |len: usize| -> Tensor {
            Tensor::zeros(&[len], dtype)
                .unwrap_or_else(|e| panic!("ModelBuffers::alloc [{len}]: {e}"))
        };

        Self {
            // Forward
            x:              z(n, d),
            residual:       z(n, d),
            norm_out:       z(n, d),
            norm_mean:      z1(n),
            norm_rstd:      z1(n),
            q_buf:          z(n, q_dim),
            k_buf:          z(n, kv_dim),
            v_buf:          z(n, kv_dim),
            k_exp:          z(n, q_dim),
            v_exp:          z(n, q_dim),
            attn_buf:       z(n, q_dim),
            attn_scores:    z(scores_rows, seq_len),
            mlp_hidden:     z(n, ff),
            mlp_pre_act:    z(n, ff),
            mlp_gate:       z(n, ff),
            mlp_up:         z(n, ff),
            mlp_gate_pre_act: z(n, ff),
            logits:         z(n, v),
            loss_buf:       z1(n),
            loss_scalar:    z1(1),
            // Backward
            dx:             z(n, d),
            d_residual:     z(n, d),
            d_norm:         z(n, d),
            d_q:            z(n, q_dim),
            d_k:            z(n, q_dim),
            d_v:            z(n, q_dim),
            d_attn:         z(n, q_dim),
            d_scores:       z(scores_rows, seq_len),
            d_mlp_hidden:   z(n, ff),
            d_mlp_gate:     z(n, ff),
            d_mlp_up:       z(n, ff),
            d_logits:       z(n, v),
        }
    }

    /// Allocate all scratch tensors from a [`VramPool`] (temporary region).
    ///
    /// Each tensor is backed by a pool slice — zero individual `hipMalloc`
    /// calls. The pool's temp region should be [`reset`](VramPool::reset)
    /// between forward passes to reclaim scratch space.
    ///
    /// # Panics
    ///
    /// Panics if the pool runs out of space.
    pub fn alloc_from_pool(
        pool: &iara_hip::pool::VramPool,
        batch: usize,
        seq_len: usize,
        layout: &Layout,
        dtype: DType,
    ) -> Self {
        let n = batch * seq_len;
        let d = layout.d_model;
        let d_head = layout.d_head();
        let kv_dim = layout.n_kv_heads * d_head;
        let q_dim = layout.n_heads * d_head;
        let ff = layout.d_ff;
        let v = layout.vocab_size;
        let scores_rows = batch * layout.n_heads * seq_len;

        let z = |rows: usize, cols: usize| -> Tensor {
            let count = rows * cols;
            match dtype {
                DType::F32 => {
                    let slice = pool.alloc::<f32>(count)
                        .unwrap_or_else(|e| panic!("ModelBuffers::alloc_from_pool [{rows},{cols}]: {e}"));
                    unsafe { Tensor::from_pool_ptr(slice.as_ptr() as *mut u8, vec![rows, cols], dtype) }
                }
                DType::BF16 => {
                    let slice = pool.alloc::<u16>(count)
                        .unwrap_or_else(|e| panic!("ModelBuffers::alloc_from_pool [{rows},{cols}]: {e}"));
                    unsafe { Tensor::from_pool_ptr(slice.as_ptr() as *mut u8, vec![rows, cols], dtype) }
                }
            }
        };
        let z1 = |len: usize| -> Tensor {
            match dtype {
                DType::F32 => {
                    let slice = pool.alloc::<f32>(len)
                        .unwrap_or_else(|e| panic!("ModelBuffers::alloc_from_pool [{len}]: {e}"));
                    unsafe { Tensor::from_pool_ptr(slice.as_ptr() as *mut u8, vec![len], dtype) }
                }
                DType::BF16 => {
                    let slice = pool.alloc::<u16>(len)
                        .unwrap_or_else(|e| panic!("ModelBuffers::alloc_from_pool [{len}]: {e}"));
                    unsafe { Tensor::from_pool_ptr(slice.as_ptr() as *mut u8, vec![len], dtype) }
                }
            }
        };

        Self {
            // Forward
            x:              z(n, d),
            residual:       z(n, d),
            norm_out:       z(n, d),
            norm_mean:      z1(n),
            norm_rstd:      z1(n),
            q_buf:          z(n, q_dim),
            k_buf:          z(n, kv_dim),
            v_buf:          z(n, kv_dim),
            k_exp:          z(n, q_dim),
            v_exp:          z(n, q_dim),
            attn_buf:       z(n, q_dim),
            attn_scores:    z(scores_rows, seq_len),
            mlp_hidden:     z(n, ff),
            mlp_pre_act:    z(n, ff),
            mlp_gate:       z(n, ff),
            mlp_up:         z(n, ff),
            mlp_gate_pre_act: z(n, ff),
            logits:         z(n, v),
            loss_buf:       z1(n),
            loss_scalar:    z1(1),
            // Backward
            dx:             z(n, d),
            d_residual:     z(n, d),
            d_norm:         z(n, d),
            d_q:            z(n, q_dim),
            d_k:            z(n, q_dim),
            d_v:            z(n, q_dim),
            d_attn:         z(n, q_dim),
            d_scores:       z(scores_rows, seq_len),
            d_mlp_hidden:   z(n, ff),
            d_mlp_gate:     z(n, ff),
            d_mlp_up:       z(n, ff),
            d_logits:       z(n, v),
        }
    }

    /// Total VRAM bytes needed by all scratch buffers for the given dimensions.
    ///
    /// Exactly what [`alloc_from_pool`](Self::alloc_from_pool) takes from the
    /// pool: the 32 tensors (20 forward, 12 backward) of [`alloc`](Self::alloc), each rounded up to the
    /// pool alignment.
    pub fn estimate_bytes(
        batch: usize,
        seq_len: usize,
        layout: &Layout,
        dtype: DType,
    ) -> usize {
        let n = batch * seq_len;
        let d = layout.d_model;
        let d_head = layout.d_head();
        let kv_dim = layout.n_kv_heads * d_head;
        let q_dim = layout.n_heads * d_head;
        let ff = layout.d_ff;
        let v = layout.vocab_size;
        let scores = batch * layout.n_heads * seq_len * seq_len;
        let el = dtype.size_of();
        let align = iara_hip::pool::ALIGN;
        // (elements, how many tensors of that size)
        let tensors = [
            // Forward: x, residual, norm_out | norm_mean, norm_rstd, loss_buf |
            // q_buf, k_exp, v_exp, attn_buf | k_buf, v_buf | attn_scores |
            // 5 MLP buffers | logits | loss_scalar
            (n * d, 3), (n, 3), (n * q_dim, 4), (n * kv_dim, 2), (scores, 1), (n * ff, 5), (n * v, 1), (1, 1),
            // Backward: dx, d_residual, d_norm | d_q, d_k, d_v, d_attn |
            // d_scores | 3 MLP gradients | d_logits
            (n * d, 3), (n * q_dim, 4), (scores, 1), (n * ff, 3), (n * v, 1),
        ];
        tensors.iter().map(|&(elems, count)| count * (elems * el).next_multiple_of(align)).sum()
    }
}

// ── KV cache ───────────────────────────────────────────────────────────

/// Per-layer KV cache for autoregressive decoding.
///
/// Stores K and V in KV-head space (n_kv_heads * d_head), NOT expanded for
/// GQA. Expansion happens inside the attention kernel at query time.
///
/// Layout per tensor: `[max_seq, n_kv_heads * d_head]` on GPU.
pub struct KvCache {
    /// K cache for each layer (GPU allocation).
    k: Vec<GpuPtr>,
    /// V cache for each layer (GPU allocation).
    v: Vec<GpuPtr>,
    /// Number of tokens currently cached (monotonically increases).
    pub current_len: usize,
    /// Leading positions whose keys and values exist in EVERY layer. An early
    /// exit advances `current_len` but writes only the layers below its cut;
    /// a full forward recomputes the positions from here.
    pub complete_len: usize,
    /// Maximum sequence length this cache supports.
    max_seq: usize,
    /// KV dimension: n_kv_heads * d_head.
    kv_dim: usize,
    /// Number of layers.
    n_layers: usize,
}

impl KvCache {
    /// Allocate KV cache for all layers.
    pub fn new(n_layers: usize, max_seq: usize, n_kv_heads: usize, d_head: usize, gpu: &mut GpuContext) -> Self {
        let kv_dim = n_kv_heads * d_head;
        let elems = max_seq * kv_dim;
        let mut k = Vec::with_capacity(n_layers);
        let mut v = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            k.push(gpu.alloc_f32(elems).expect("KvCache: alloc K"));
            v.push(gpu.alloc_f32(elems).expect("KvCache: alloc V"));
        }
        Self { k, v, current_len: 0, complete_len: 0, max_seq, kv_dim, n_layers }
    }

    /// Reset cache (new generation).
    pub fn reset(&mut self) {
        self.current_len = 0;
        self.complete_len = 0;
    }

    /// Before a forward through all layers: drop the positions an early exit
    /// left without keys and values in the layers above its cut.
    fn drop_partial(&mut self) {
        self.current_len = self.current_len.min(self.complete_len);
    }

    /// After a forward through all layers up to `len` tokens.
    fn set_complete(&mut self, len: usize) {
        self.current_len = len;
        self.complete_len = len;
    }

    /// VRAM used by this cache (bytes).
    pub fn vram_bytes(&self) -> usize {
        2 * self.n_layers * self.max_seq * self.kv_dim * size_of::<f32>()
    }
}

impl Drop for KvCache {
    fn drop(&mut self) {
        for &ptr in &self.k {
            if !ptr.is_null() {
                unsafe { hip_ffi::hipFree(ptr.0); }
            }
        }
        for &ptr in &self.v {
            if !ptr.is_null() {
                unsafe { hip_ffi::hipFree(ptr.0); }
            }
        }
    }
}

// ── Pointer helpers ─────────────────────────────────────────────────────

/// Convert an owned [`Tensor`]'s device pointer to a [`GpuPtr`] for dispatch.
#[inline]
fn gpu_ptr_of(tensor: &Tensor) -> GpuPtr {
    GpuPtr(tensor.ptr() as *mut c_void)
}

/// Convert a borrowed [`TensorView`]'s device pointer to a [`GpuPtr`] for dispatch.
#[inline]
fn view_gpu_ptr(view: TensorView<'_>) -> GpuPtr {
    GpuPtr(view.ptr() as *mut c_void)
}

// ── TransformerModel ────────────────────────────────────────────────────

/// Full transformer model: embedding -> N blocks -> norm -> head.
///
/// Owns all trainable parameters and the transformer block stack.
/// The [`forward`](Self::forward) method runs the complete forward pass
/// and returns the cross-entropy loss; [`backward`](Self::backward) runs
/// the reverse pass, accumulating gradients into every parameter.
pub struct TransformerModel {
    /// Token embedding weights: `[vocab_size, d_model]`.
    pub tok_embed: Param,
    /// Learned positional embedding: `[max_seq_len, d_model]`.
    pub pos_embed: Param,
    /// Transformer block stack (norm -> attn -> residual -> norm -> mlp -> residual).
    pub blocks: Vec<TransformerBlock>,
    /// Final layer norm applied after the last block.
    pub ln_f: NormLayer,
    /// Output projection (language model head): `[vocab_size, d_model]`.
    pub head: Linear,
    /// Model architecture description.
    pub layout: Layout,
    /// Pre-allocated scratch buffers.
    bufs: ModelBuffers,

    // ── Device-side batch buffers (lazily allocated) ─────────────────

    /// Device buffer for input token IDs: `[N]` as i32. Allocated on first forward call.
    input_ids_dev: GpuPtr,
    /// Device buffer for target token IDs: `[N]` as i32. Allocated on first forward call.
    target_ids_dev: GpuPtr,
    /// Capacity (in tokens) of the device ID buffers. Zero means not yet allocated.
    dev_buf_cap: usize,
    /// Actual batch size from the last forward pass, used by backward.
    last_batch: usize,
    /// Actual sequence length from the last forward pass, used by backward.
    last_seq_len: usize,
    /// Inference scratch buffers (lazily allocated for the right seq_len).
    infer_bufs: Option<(ModelBuffers, usize)>, // (bufs, seq_len they were alloc'd for)
    /// GPU device pointer for RoPE cosine cache: `[max_seq_len, d_head/2]`.
    rope_cos_dev: GpuPtr,
    /// GPU device pointer for RoPE sine cache: `[max_seq_len, d_head/2]`.
    rope_sin_dev: GpuPtr,
    /// KV cache for autoregressive decoding (lazily initialized).
    kv_cache: Option<KvCache>,
    /// GPU allocation for KV-cached attention scores: `[n_heads, kv_max_seq]`.
    /// Lazily allocated when KV cache is used.
    kv_scores_dev: GpuPtr,
    /// GPU allocation for argmax result: 1 i32 on device. Lazily allocated.
    argmax_dev: GpuPtr,
    /// Device pointer table for the fused Q/K/V decode GEMV (`gemv_multi_f32`):
    /// `[n_blocks*3]` weight ptrs, `[n_blocks*3]` bias ptrs, `[3]` output ptrs,
    /// `[3]` i32 row counts. Built lazily, rebuilt only if the scratch buffers move.
    qkv_table_dev: GpuPtr,
    /// Address of `q_buf` the table was built for (0 = not built).
    qkv_table_qbuf: usize,
    /// Reusable host-side logits buffer to avoid alloc per token.
    /// Size is vocab_size once allocated.
    logits_host_buf: Vec<f32>,
    /// Profile counter for inference decode steps.
    infer_profile_count: usize,

    // ── Activation checkpointing ────────────────────────────────────

    /// Per-block snapshots of the hidden state `x` at the INPUT of each
    /// transformer block, saved during forward for use by backward.
    /// Each tensor is `[N, d_model]` where N = batch * seq_len.
    /// Empty for inference-only models.
    saved_block_inputs: Vec<Tensor>,
}

impl TransformerModel {
    /// Build a model from a layout and pre-constructed blocks.
    ///
    /// `blocks` are moved in from the caller (usually [`Trainer::new`]).
    /// Embedding parameters are freshly allocated (the caller's `nn_params`
    /// remain the checkpoint-level flat list).
    ///
    /// `batch_size` and `seq_len` define the maximum micro-batch dimensions;
    /// scratch buffers are pre-allocated for `batch_size * seq_len` tokens.
    ///
    /// # Panics
    ///
    /// Panics if a scratch tensor cannot be allocated on the GPU.
    pub fn new(
        layout: Layout,
        blocks: Vec<TransformerBlock>,
        norm_type: NormType,
        eps: f32,
        bias: bool,
        dtype: DType,
        batch_size: usize,
        seq_len: usize,
    ) -> Self {
        Self::create(layout, blocks, norm_type, eps, bias, dtype, batch_size, seq_len, false)
    }

    /// Inference-only model (no grad/m/v — saves ~3× VRAM on parameters).
    pub fn new_inference(
        layout: Layout,
        blocks: Vec<TransformerBlock>,
        norm_type: NormType,
        eps: f32,
        bias: bool,
        dtype: DType,
    ) -> Self {
        Self::create(layout, blocks, norm_type, eps, bias, dtype, 1, 1, true)
    }

    fn create(
        layout: Layout,
        blocks: Vec<TransformerBlock>,
        norm_type: NormType,
        eps: f32,
        bias: bool,
        dtype: DType,
        batch_size: usize,
        seq_len: usize,
        inference_only: bool,
    ) -> Self {
        let d = layout.d_model;
        let v = layout.vocab_size;
        let t = layout.max_seq_len;

        let (tok_embed, pos_embed, ln_f, head) = if inference_only {
            let tok = Param::inference_only("tok_embed", &[v, d], dtype);
            let pos = Param::inference_only("pos_embed", &[t, d], dtype);
            let ln: NormLayer = match norm_type {
                NormType::LayerNorm => NormLayer::LN(LayerNorm::new("ln_f", d, eps, dtype)),
                NormType::RmsNorm  => NormLayer::RMS(RmsNorm::new_inference("ln_f", d, eps, dtype)),
            };
            let hd = Linear::new_inference("head", d, v, bias, dtype);
            (tok, pos, ln, hd)
        } else {
            let tok = Param::new("tok_embed", &[v, d], dtype);
            let pos = Param::new("pos_embed", &[t, d], dtype);
            let ln: NormLayer = match norm_type {
                NormType::LayerNorm => NormLayer::LN(LayerNorm::new("ln_f", d, eps, dtype)),
                NormType::RmsNorm  => NormLayer::RMS(RmsNorm::new("ln_f", d, eps, dtype)),
            };
            let hd = Linear::new("head", d, v, bias, dtype);
            (tok, pos, ln, hd)
        };

        // Scratch buffers for the maximum micro-batch.
        let bufs = ModelBuffers::alloc(batch_size, seq_len, &layout, dtype);

        // Activation checkpointing: one [N, d_model] snapshot per block to hold
        // the hidden state at the block's input. Only needed for training.
        let saved_block_inputs = if inference_only {
            Vec::new()
        } else {
            let n = batch_size * seq_len;
            let d = layout.d_model;
            (0..blocks.len())
                .map(|i| {
                    Tensor::zeros(&[n, d], dtype).unwrap_or_else(|e| {
                        panic!("saved_block_inputs[{i}] alloc [{n},{d}]: {e}")
                    })
                })
                .collect()
        };

        Self {
            tok_embed,
            pos_embed,
            blocks,
            ln_f,
            head,
            layout,
            bufs,
            input_ids_dev: GpuPtr::null(),
            target_ids_dev: GpuPtr::null(),
            dev_buf_cap: 0,
            last_batch: 0,
            last_seq_len: 0,
            infer_bufs: None,
            rope_cos_dev: GpuPtr::null(),
            rope_sin_dev: GpuPtr::null(),
            kv_cache: None,
            kv_scores_dev: GpuPtr::null(),
            argmax_dev: GpuPtr::null(),
            qkv_table_dev: GpuPtr::null(),
            qkv_table_qbuf: 0,
            infer_profile_count: 0,
            logits_host_buf: Vec::new(),
            saved_block_inputs,
        }
    }

    /// Precompute cos/sin cache for RoPE on CPU and upload to GPU.
    ///
    /// Must be called before the first forward/inference pass.
    /// `rope_base` is the base frequency (10000 for Llama, 1000000 for Qwen).
    pub fn init_rope_cache(&mut self, rope_base: f32, gpu: &mut GpuContext) {
        let d_head = self.layout.d_model / self.layout.n_heads;
        let half_d = d_head / 2;
        let max_seq = self.layout.max_seq_len;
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

        self.rope_cos_dev = gpu.alloc_f32(total).expect("alloc rope cos cache");
        unsafe { gpu.copy_h2d(&cos_cache, self.rope_cos_dev).expect("H2D rope cos"); }
        self.rope_sin_dev = gpu.alloc_f32(total).expect("alloc rope sin cache");
        unsafe { gpu.copy_h2d(&sin_cache, self.rope_sin_dev).expect("H2D rope sin"); }
    }

    /// Ensure device-side ID buffers are large enough for `n` tokens.
    fn ensure_id_buffers(&mut self, n: usize, gpu: &mut GpuContext) {
        if n <= self.dev_buf_cap {
            return;
        }
        // Free old buffers if they exist.
        if !self.input_ids_dev.is_null() {
            unsafe {
                let _ = gpu.free(self.input_ids_dev);
                let _ = gpu.free(self.target_ids_dev);
            }
        }
        self.input_ids_dev = gpu.alloc_i32(n).expect("alloc input_ids_dev");
        self.target_ids_dev = gpu.alloc_i32(n).expect("alloc target_ids_dev");
        self.dev_buf_cap = n;
    }

    // ── Forward pass ─────────────────────────────────────────────────

    /// Run the full forward pass: tokens -> logits -> cross-entropy loss.
    ///
    /// Returns the mean cross-entropy loss in **nats** (natural log units).
    ///
    /// # Steps
    ///
    /// 1. Upload `batch.input_ids` and `batch.target_ids` to the GPU.
    /// 2. Token embedding lookup + positional embedding add.
    /// 3. For each transformer block: pre-norm -> attention -> residual
    ///    -> pre-norm -> MLP -> residual.
    /// 4. Final layer norm.
    /// 5. Output projection (logits).
    /// 6. Cross-entropy loss against target tokens.
    pub fn forward(&mut self, batch: &Batch, gpu: &mut GpuContext) -> f64 {
        let b = batch.batch_size;
        let t = batch.seq_len;
        let n = b * t;

        // ── 1. Upload batch to GPU ───────────────────────────────────
        self.ensure_id_buffers(n, gpu);
        let ids_i32: Vec<i32> = batch.input_ids.iter().map(|&x| x as i32).collect();
        let tgt_i32: Vec<i32> = batch.target_ids.iter().map(|&x| x as i32).collect();
        unsafe {
            gpu.copy_h2d_i32(&ids_i32, self.input_ids_dev).expect("H2D input_ids");
            gpu.copy_h2d_i32(&tgt_i32, self.target_ids_dev).expect("H2D target_ids");
        }

        self.forward_loss_on_device(b, t, gpu);
        let scalar_ptr = gpu_ptr_of(&self.bufs.loss_scalar);
        let mut loss_scalar = [0.0f32; 1];
        unsafe { gpu.copy_d2h(scalar_ptr, &mut loss_scalar).expect("D2H loss scalar"); }
        loss_scalar[0] as f64 / n as f64
    }

    /// Training forward pass with token ids already on the device; no D2H.
    ///
    /// `input_dev` / `target_dev` hold `b * t` i32 token ids each (row-major
    /// `[b, t]`). They are copied device-to-device into the model's own id
    /// buffers (which `backward` reads), so the caller may reuse its buffers
    /// immediately. The SUM of the per-token cross-entropy (nats) is left in
    /// the device scalar [`loss_sum_dev`](Self::loss_sum_dev); `d_logits` is
    /// scaled by `1 / (b * t)` exactly as in [`forward`](Self::forward).
    ///
    /// The id buffers are allocated on the first call only (when `b * t`
    /// exceeds their capacity); later calls allocate nothing.
    pub fn forward_device(&mut self, input_dev: GpuPtr, target_dev: GpuPtr, b: usize, t: usize, gpu: &mut GpuContext) {
        let n = b * t;
        self.ensure_id_buffers(n, gpu);
        unsafe {
            gpu.copy_d2d(input_dev, self.input_ids_dev, n * size_of::<i32>()).expect("D2D input_ids");
            gpu.copy_d2d(target_dev, self.target_ids_dev, n * size_of::<i32>()).expect("D2D target_ids");
        }
        self.forward_loss_on_device(b, t, gpu);
    }

    /// Device scalar holding the summed cross-entropy of the last training
    /// forward (`forward` or `forward_device`). Valid until the next forward.
    pub fn loss_sum_dev(&self) -> GpuPtr {
        gpu_ptr_of(&self.bufs.loss_scalar)
    }

    /// Forward steps 2-7 on ids already in `input_ids_dev` / `target_ids_dev`:
    /// embeddings, blocks, final norm, head, fused cross-entropy (+ d_logits)
    /// and the on-device sum of the per-token losses into `loss_scalar`.
    fn forward_loss_on_device(&mut self, b: usize, t: usize, gpu: &mut GpuContext) {
        let n = b * t;
        let d = self.layout.d_model;
        let v = self.layout.vocab_size;

        self.last_batch = b;
        self.last_seq_len = t;

        // ── 2. Token + positional embedding ──────────────────────────
        let x_ptr = gpu_ptr_of(&self.bufs.x);
        let tok_w = gpu_ptr_of(self.tok_embed.weight());
        let pos_w = gpu_ptr_of(self.pos_embed.weight());
        // Position of flat row r is r % t (each sequence starts at 0, as in
        // RoPE and pos_embed_bwd). Using max_seq_len here gave sequences
        // b >= 1 wrong positions whenever t < max_seq_len.
        debug_assert!(t <= self.layout.max_seq_len);
        unsafe {
            gpu.embed_fwd(self.input_ids_dev, tok_w, pos_w, x_ptr, n, t, d)
                .expect("embed_fwd");
        }

        // ── 4. Transformer block stack ───────────────────────────────
        for i in 0..self.blocks.len() {
            // Activation checkpointing: snapshot x (block input) for backward.
            if !self.saved_block_inputs.is_empty() {
                let dst = gpu_ptr_of(&self.saved_block_inputs[i]);
                let src = gpu_ptr_of(&self.bufs.x);
                unsafe {
                    gpu.copy_d2d(src, dst, n * d * size_of::<f32>())
                        .expect("save block input for activation checkpoint");
                }
            }
            self.forward_block_gpu(i, b, t, n, d, gpu);
        }

        // ── 5. Final layer norm ──────────────────────────────────────
        self.forward_final_norm(n, gpu);

        // ── 6. Output projection (logits) ────────────────────────────
        // logits = norm_out @ head.weight^T + head.bias   [N, vocab_size]
        self.head.forward(gpu, self.bufs.norm_out.rows_view(0, n), self.bufs.logits.rows_view(0, n));

        // ── 7. Cross-entropy loss ────────────────────────────────────
        let logits_ptr = gpu_ptr_of(&self.bufs.logits);
        let loss_ptr = gpu_ptr_of(&self.bufs.loss_buf);
        let d_logits_ptr = gpu_ptr_of(&self.bufs.d_logits);
        let scale = 1.0 / n as f32;
        unsafe {
            gpu.cross_entropy_fwd(
                logits_ptr, self.target_ids_dev, loss_ptr, d_logits_ptr,
                n, v, scale,
            ).expect("cross_entropy_fwd");
        }

        // Reduce per-token losses on GPU into loss_scalar (no D2H here;
        // `forward` reads the scalar, `forward_device` leaves it on device).
        let scalar_ptr = gpu_ptr_of(&self.bufs.loss_scalar);
        unsafe {
            gpu.reduce_sum_f32(loss_ptr, scalar_ptr, n)
                .expect("reduce_sum loss");
        }
    }

    /// Run the forward pass for inference: tokens -> logits (no loss computation).
    ///
    /// Returns the logits for the last token in the sequence as a Vec<f32>
    /// of size `vocab_size`. Used by the inference server.
    ///
    /// Allocates separate inference scratch buffers sized exactly for
    /// `batch=1, seq_len=tokens.len()`. Buffers are cached and reused when
    /// the sequence length does not grow.
    pub fn forward_inference(&mut self, tokens: &[u32], gpu: &mut GpuContext) -> Vec<f32> {
        let b = 1usize;
        let t = tokens.len();
        let n = b * t;
        let d = self.layout.d_model;
        let v = self.layout.vocab_size;

        // (Re)allocate inference buffers if needed.
        let need_realloc = match &self.infer_bufs {
            Some((_, alloc_t)) => t > *alloc_t,
            None => true,
        };
        if need_realloc {
            let new_bufs = ModelBuffers::alloc(b, t, &self.layout, DType::F32);
            self.infer_bufs = Some((new_bufs, t));
        }

        // Upload token IDs to GPU (must happen before we borrow infer_bufs).
        self.ensure_id_buffers(n, gpu);
        let ids_i32: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
        unsafe {
            gpu.copy_h2d_i32(&ids_i32, self.input_ids_dev).expect("H2D input_ids");
        }

        // Token + positional embedding.
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        let x_ptr = gpu_ptr_of(&ibufs.x);
        let tok_w = gpu_ptr_of(self.tok_embed.weight());
        let pos_w = gpu_ptr_of(self.pos_embed.weight());
        let max_pos = self.layout.max_seq_len;
        unsafe {
            gpu.embed_fwd(self.input_ids_dev, tok_w, pos_w, x_ptr, n, max_pos, d)
                .expect("embed_fwd");
        }

        // Transformer block stack.
        for block_idx in 0..self.blocks.len() {
            let ibufs = &self.infer_bufs.as_ref().unwrap().0;
            let x_ptr = gpu_ptr_of(&ibufs.x);
            let res_ptr = gpu_ptr_of(&ibufs.residual);

            // ── norm1 + save residual (fused: 1 launch instead of 2) ─
            if let Some((w_ptr, _d, eps)) = self.blocks[block_idx].norm1.rms_params() {
                unsafe {
                    gpu.fused_rmsnorm_residual(
                        x_ptr, gpu_ptr_of(&ibufs.norm_out), res_ptr,
                        w_ptr, gpu_ptr_of(&ibufs.norm_rstd),
                        n, d, eps,
                    ).expect("fused_rmsnorm_residual norm1");
                }
            } else {
                match &self.blocks[block_idx].norm1 {
                    NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.view(), ibufs.norm_out.view(), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
                    NormLayer::RMS(_) => unreachable!(),
                }
                unsafe {
                    gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                        .expect("D2D residual save");
                }
            }

            // attention
            self.blocks[block_idx].attention.forward(
                ibufs.norm_out.view(),
                ibufs.q_buf.view(),
                ibufs.k_buf.view(),
                ibufs.v_buf.view(),
                ibufs.k_exp.view(),
                ibufs.v_exp.view(),
                ibufs.attn_buf.view(),
                ibufs.attn_scores.view(),
                ibufs.x.view(),
                b,
                t,
                self.rope_cos_dev,
                self.rope_sin_dev,
                gpu,
            );

            // ── post-attn add + norm2 + save residual (fused: 1 launch instead of 3) ─
            let ibufs = &self.infer_bufs.as_ref().unwrap().0;
            let x_ptr = gpu_ptr_of(&ibufs.x);
            let res_ptr = gpu_ptr_of(&ibufs.residual);
            if let Some((w_ptr, _d, eps)) = self.blocks[block_idx].norm2.rms_params() {
                unsafe {
                    gpu.fused_residual_add_rmsnorm(
                        x_ptr, res_ptr, res_ptr,
                        gpu_ptr_of(&ibufs.norm_out), w_ptr,
                        gpu_ptr_of(&ibufs.norm_rstd),
                        n, d, eps,
                    ).expect("fused_residual_add_rmsnorm post-attn");
                }
            } else {
                unsafe {
                    gpu.add_f32(x_ptr, res_ptr, x_ptr, n * d)
                        .expect("residual add post-attn");
                }
                match &self.blocks[block_idx].norm2 {
                    NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.view(), ibufs.norm_out.view(), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
                    NormLayer::RMS(_) => unreachable!(),
                }
                unsafe {
                    gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                        .expect("D2D residual save mlp");
                }
            }

            // MLP
            match &self.blocks[block_idx].mlp {
                MlpBlock::Standard(mlp) => {
                    mlp.forward(
                        gpu,
                        ibufs.norm_out.view(),
                        ibufs.mlp_hidden.view(),
                        ibufs.mlp_pre_act.view(),
                        ibufs.x.view(),
                    );
                }
                MlpBlock::Swiglu(mlp) => {
                    mlp.forward(
                        gpu,
                        ibufs.norm_out.view(),
                        ibufs.mlp_gate.view(),
                        ibufs.mlp_up.view(),
                        ibufs.mlp_hidden.view(),
                        ibufs.mlp_gate_pre_act.view(),
                        ibufs.x.view(),
                    );
                }
            }

            // residual add post-mlp
            let ibufs = &self.infer_bufs.as_ref().unwrap().0;
            let res_ptr = gpu_ptr_of(&ibufs.residual);
            unsafe {
                gpu.add_f32(gpu_ptr_of(&ibufs.x), res_ptr, gpu_ptr_of(&ibufs.x), n * d)
                    .expect("residual add post-mlp");
            }

        }

        // Final layer norm.
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        match &self.ln_f {
            NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.view(), ibufs.norm_out.view(), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
            NormLayer::RMS(rms) => rms.forward(gpu, ibufs.x.view(), ibufs.norm_out.view(), ibufs.norm_rstd.view()),
        }

        // Output projection: logits = norm_out @ head.weight^T.
        self.head.forward(gpu, ibufs.norm_out.view(), ibufs.logits.view());

        // D2H only the last token's logits (not the full n * vocab buffer).
        let last_offset = (n - 1) * v;
        let logits_ptr = gpu_ptr_of(&ibufs.logits);
        let logits_dev_last = GpuPtr(unsafe {
            (logits_ptr.0 as *mut f32).add(last_offset) as *mut c_void
        });
        let mut logits_host = vec![0.0f32; v];
        unsafe { gpu.copy_d2h(logits_dev_last, &mut logits_host).expect("D2H logits"); }

        logits_host
    }

    /// Initialize KV cache for autoregressive decoding.
    ///
    /// Must be called before `forward_inference_cached`. Allocates GPU memory
    /// for K/V tensors across all layers. For Qwen2.5-0.5B with max_seq=2048:
    /// 2 * 24 * 2048 * 128 * 4 bytes = 48 MB.
    pub fn init_kv_cache(&mut self, max_seq: usize, gpu: &mut GpuContext) {
        let d_head = self.layout.d_head();
        let cache = KvCache::new(
            self.blocks.len(),
            max_seq,
            self.layout.n_kv_heads,
            d_head,
            gpu,
        );
        eprintln!(
            "[iara-train] KV cache initialized: {} layers, max_seq={}, {:.1} MB VRAM",
            self.blocks.len(), max_seq,
            cache.vram_bytes() as f64 / (1024.0 * 1024.0),
        );
        self.kv_cache = Some(cache);
    }

    /// Pre-allocate inference scratch buffers from a [`VramPool`].
    ///
    /// When set, `forward_inference` and `forward_inference_cached` skip
    /// their lazy per-call `Tensor::zeros` allocation and use these
    /// pool-backed buffers instead. The pool must outlive the model.
    ///
    /// `max_new_tokens` is the largest number of *new* tokens per call
    /// (for prefill this equals the prompt length; for decode it is 1).
    pub fn init_infer_bufs_from_pool(
        &mut self,
        pool: &iara_hip::pool::VramPool,
        max_new_tokens: usize,
    ) {
        // During autoregressive decoding, forward_inference_cached only
        // processes 1 token at a time (except the initial prefill, which
        // falls back to per-tensor alloc). Cap scratch at a small seq_len
        // to avoid allocating a [max_seq, vocab_size] logits buffer (~1 GB)
        // that would exhaust the pool.
        let scratch_seq = max_new_tokens.min(64);
        let bufs = ModelBuffers::alloc_from_pool(
            pool, 1, scratch_seq, &self.layout, DType::F32,
        );
        let bytes = ModelBuffers::estimate_bytes(1, scratch_seq, &self.layout, DType::F32);
        eprintln!(
            "[iara-train] inference buffers from pool: scratch_seq={}, {:.1} MB",
            scratch_seq, bytes as f64 / (1024.0 * 1024.0),
        );
        self.infer_bufs = Some((bufs, scratch_seq));
    }

    /// Tokens the inference scratch buffers hold, and whether they live in the
    /// [`VramPool`](iara_hip::pool::VramPool) (`Pooled`) or in their own allocations.
    pub fn infer_bufs_state(&self) -> Option<(usize, TensorBacking)> {
        self.infer_bufs.as_ref().map(|(b, t)| (*t, b.x.backing()))
    }

    /// Pool-backed scratch buffers hold `cap` tokens. A longer piece of new
    /// tokens would replace them with ordinary allocations (forward AND backward
    /// buffers, gigabytes for a long prompt) that never return to the pool, so
    /// run the new tokens through all layers in pieces of `cap` until at most
    /// `cap` are left for the caller. No-op without pool buffers.
    fn prefill_in_pool_pieces(&mut self, all_tokens: &[u32], gpu: &mut GpuContext) {
        let Some(cap) = self.pool_piece() else { return };
        let mut done = self.kv_cache_len();
        while all_tokens.len() > done + cap {
            done += cap;
            self.forward_inference_cached_argmax(&all_tokens[..done], gpu);
        }
    }

    /// Pool-backed scratch buffers hold this many tokens (None: they may grow).
    fn pool_piece(&self) -> Option<usize> {
        match &self.infer_bufs {
            Some((b, cap)) if b.x.backing() == TensorBacking::Pooled => Some(*cap),
            _ => None,
        }
    }

    /// Reset KV cache for a new generation sequence.
    pub fn reset_kv_cache(&mut self) {
        if let Some(ref mut cache) = self.kv_cache {
            cache.reset();
        }
    }

    /// Cached forward inference: only process new tokens, reuse KV from previous steps.
    ///
    /// **Prefill** (cache empty): processes all tokens, fills KV cache.
    /// **Decode** (cache has content): processes only new tokens (usually 1).
    ///
    /// Returns logits for the **last** new token only.
    pub fn forward_inference_cached(
        &mut self,
        all_tokens: &[u32],
        gpu: &mut GpuContext,
    ) -> Vec<f32> {
        self.kv_cache.as_mut().expect("KV cache not initialized").drop_partial();
        self.prefill_in_pool_pieces(all_tokens, gpu);
        let cache = self.kv_cache.as_mut().expect("KV cache not initialized");
        let cache_len = cache.current_len;
        let total_len = all_tokens.len();
        let new_len = total_len - cache_len;
        assert!(new_len >= 1, "no new tokens");
        assert!(total_len <= cache.max_seq, "sequence exceeds KV cache max_seq");

        let new_tokens = &all_tokens[cache_len..];

        let b = 1usize;
        let d = self.layout.d_model;
        let v = self.layout.vocab_size;
        let d_head = self.layout.d_head();
        let n_heads = self.layout.n_heads;
        let n_kv_heads = self.layout.n_kv_heads;
        let kv_dim = n_kv_heads * d_head;
        let kv_len = total_len; // after appending new K/V

        // (Re)allocate inference buffers for the new_len tokens.
        let need_realloc = match &self.infer_bufs {
            Some((_, alloc_t)) => new_len > *alloc_t,
            None => true,
        };
        if need_realloc {
            let new_bufs = ModelBuffers::alloc(b, new_len, &self.layout, DType::F32);
            self.infer_bufs = Some((new_bufs, new_len));
        }

        // Upload only the new token IDs.
        self.ensure_id_buffers(new_len, gpu);
        let ids_i32: Vec<i32> = new_tokens.iter().map(|&x| x as i32).collect();
        unsafe {
            gpu.copy_h2d_i32(&ids_i32, self.input_ids_dev).expect("H2D input_ids");
        }

        // Token embedding (only new tokens) — pos_offset = cache_len so
        // positions are cache_len, cache_len+1, ... instead of 0, 1, ...
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        let x_ptr = gpu_ptr_of(&ibufs.x);
        let tok_w = gpu_ptr_of(self.tok_embed.weight());
        let pos_w = gpu_ptr_of(self.pos_embed.weight());
        let max_pos = self.layout.max_seq_len;
        unsafe {
            gpu.embed_fwd_offset(self.input_ids_dev, tok_w, pos_w, x_ptr, new_len, max_pos, d, cache_len)
                .expect("embed_fwd");
        }

        // Transformer block stack with KV caching.
        let n_blocks = self.blocks.len();
        for block_idx in 0..n_blocks {
            let ibufs = &self.infer_bufs.as_ref().unwrap().0;
            let n_new = b * new_len;
            let x_ptr = gpu_ptr_of(&ibufs.x);
            let res_ptr = gpu_ptr_of(&ibufs.residual);

            // norm1 + save residual. Block 0: fused_rmsnorm_residual (1 launch).
            // Block 1+: fused_residual_add_rmsnorm (add from prev MLP + norm, 1 launch).
            if block_idx > 0 {
                if let Some((w_ptr, _d, eps)) = self.blocks[block_idx].norm1.rms_params() {
                    unsafe {
                        gpu.fused_residual_add_rmsnorm(
                            x_ptr, res_ptr, res_ptr,
                            gpu_ptr_of(&ibufs.norm_out), w_ptr,
                            gpu_ptr_of(&ibufs.norm_rstd),
                            n_new, d, eps,
                        ).expect("fused pre-add + norm1");
                    }
                } else {
                    unsafe {
                        gpu.add_f32(x_ptr, res_ptr, x_ptr, n_new * d)
                            .expect("pre-add fallback");
                    }
                    match &self.blocks[block_idx].norm1 {
                        NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
                        NormLayer::RMS(_) => unreachable!(),
                    }
                    unsafe {
                        gpu.copy_d2d(x_ptr, res_ptr, n_new * d * size_of::<f32>())
                            .expect("D2D residual save");
                    }
                }
            } else if let Some((w_ptr, _d, eps)) = self.blocks[block_idx].norm1.rms_params() {
                unsafe {
                    gpu.fused_rmsnorm_residual(
                        x_ptr, gpu_ptr_of(&ibufs.norm_out), res_ptr,
                        w_ptr, gpu_ptr_of(&ibufs.norm_rstd),
                        n_new, d, eps,
                    ).expect("fused_rmsnorm_residual norm1");
                }
            } else {
                match &self.blocks[block_idx].norm1 {
                    NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
                    NormLayer::RMS(_) => unreachable!(),
                }
                unsafe {
                    gpu.copy_d2d(x_ptr, res_ptr, n_new * d * size_of::<f32>())
                        .expect("D2D residual save");
                }
            }

            // Q/K/V projections (only for new tokens)
            self.blocks[block_idx].attention.q_proj.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.q_buf.rows_view(0, b * new_len));
            self.blocks[block_idx].attention.k_proj.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.k_buf.rows_view(0, b * new_len));
            self.blocks[block_idx].attention.v_proj.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.v_buf.rows_view(0, b * new_len));

            // Apply RoPE with position offset = cache_len
            let cos_offset = GpuPtr(unsafe {
                (self.rope_cos_dev.0 as *mut f32).add(cache_len * d_head / 2) as *mut c_void
            });
            let sin_offset = GpuPtr(unsafe {
                (self.rope_sin_dev.0 as *mut f32).add(cache_len * d_head / 2) as *mut c_void
            });
            unsafe {
                gpu.rope_fwd(view_gpu_ptr(ibufs.q_buf.rows_view(0, b * new_len)), cos_offset, sin_offset,
                             b, new_len, n_heads, d_head)
                    .expect("Q RoPE");
                gpu.rope_fwd(view_gpu_ptr(ibufs.k_buf.rows_view(0, b * new_len)), cos_offset, sin_offset,
                             b, new_len, n_kv_heads, d_head)
                    .expect("K RoPE");
            }

            // Append new K/V to cache
            let cache = self.kv_cache.as_ref().unwrap();
            let k_cache_ptr = cache.k[block_idx];
            let v_cache_ptr = cache.v[block_idx];
            let append_offset = cache_len * kv_dim * size_of::<f32>();
            let append_bytes = new_len * kv_dim * size_of::<f32>();
            unsafe {
                gpu.copy_d2d(
                    view_gpu_ptr(ibufs.k_buf.rows_view(0, b * new_len)),
                    GpuPtr((k_cache_ptr.0 as *mut u8).add(append_offset) as *mut c_void),
                    append_bytes,
                ).expect("append K to cache");
                gpu.copy_d2d(
                    view_gpu_ptr(ibufs.v_buf.rows_view(0, b * new_len)),
                    GpuPtr((v_cache_ptr.0 as *mut u8).add(append_offset) as *mut c_void),
                    append_bytes,
                ).expect("append V to cache");
            }

            // KV-cached attention: Q=[new_len, d_model] vs K/V=[kv_len, kv_dim] from cache
            let scale = 1.0 / (d_head as f32).sqrt();
            let ibufs = &self.infer_bufs.as_ref().unwrap().0;

            if new_len == 1 {
                // Fused decode: Q·K->softmax->·V in one kernel, no score matrix.
                unsafe {
                    gpu.fused_attn_decode_f32(
                        view_gpu_ptr(ibufs.q_buf.rows_view(0, b * new_len)),
                        k_cache_ptr,
                        v_cache_ptr,
                        view_gpu_ptr(ibufs.attn_buf.rows_view(0, b * new_len)),
                        b, kv_len, d_head, n_heads, n_kv_heads, scale,
                    ).expect("fused_attn_decode");
                }
            } else {
                // Prefill: FlashAttention V2 — tiled online-softmax, O(n) memory,
                // native GQA. Causal offset is implicit: kv_offset = seq_kv - seq_q.
                unsafe {
                    gpu.flash_attn_prefill_f32(
                        view_gpu_ptr(ibufs.q_buf.rows_view(0, b * new_len)),
                        k_cache_ptr,
                        v_cache_ptr,
                        view_gpu_ptr(ibufs.attn_buf.rows_view(0, b * new_len)),
                        b, n_heads, n_kv_heads, new_len, kv_len, d_head,
                    ).expect("flash_attn_prefill");
                }
            }

            // Output projection
            self.blocks[block_idx].attention.out_proj.forward(gpu, ibufs.attn_buf.rows_view(0, b * new_len), ibufs.x.rows_view(0, b * new_len));

            // ── post-attn add + norm2 + save residual (fused: 1 launch instead of 3) ─
            let ibufs = &self.infer_bufs.as_ref().unwrap().0;
            let x_ptr = gpu_ptr_of(&ibufs.x);
            let res_ptr = gpu_ptr_of(&ibufs.residual);
            if let Some((w_ptr, _d, eps)) = self.blocks[block_idx].norm2.rms_params() {
                unsafe {
                    gpu.fused_residual_add_rmsnorm(
                        x_ptr, res_ptr, res_ptr,
                        gpu_ptr_of(&ibufs.norm_out), w_ptr,
                        gpu_ptr_of(&ibufs.norm_rstd),
                        n_new, d, eps,
                    ).expect("fused_residual_add_rmsnorm post-attn");
                }
            } else {
                unsafe {
                    gpu.add_f32(x_ptr, res_ptr, x_ptr, n_new * d)
                        .expect("residual add post-attn");
                }
                match &self.blocks[block_idx].norm2 {
                    NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
                    NormLayer::RMS(_) => unreachable!(),
                }
                unsafe {
                    gpu.copy_d2d(x_ptr, res_ptr, n_new * d * size_of::<f32>())
                        .expect("D2D residual save mlp");
                }
            }

            // MLP
            match &self.blocks[block_idx].mlp {
                MlpBlock::Standard(mlp) => {
                    mlp.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.mlp_hidden.rows_view(0, b * new_len),
                                ibufs.mlp_pre_act.rows_view(0, b * new_len), ibufs.x.rows_view(0, b * new_len));
                }
                MlpBlock::Swiglu(mlp) => {
                    mlp.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.mlp_gate.rows_view(0, b * new_len),
                                ibufs.mlp_up.rows_view(0, b * new_len), ibufs.mlp_hidden.rows_view(0, b * new_len),
                                ibufs.mlp_gate_pre_act.rows_view(0, b * new_len), ibufs.x.rows_view(0, b * new_len));
                }
            }

            // Post-MLP residual add deferred: fused into next block's norm1.
        }

        // Final post-MLP residual add (deferred from last block).
        {
            let n_new = b * new_len;
            let ibufs = &self.infer_bufs.as_ref().unwrap().0;
            unsafe {
                gpu.add_f32(gpu_ptr_of(&ibufs.x), gpu_ptr_of(&ibufs.residual),
                            gpu_ptr_of(&ibufs.x), n_new * d)
                    .expect("final residual add");
            }
        }

        // Update cache length.
        self.kv_cache.as_mut().unwrap().set_complete(total_len);

        // Final layer norm (only on new tokens — we only need the last one).
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        match &self.ln_f {
            NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
            NormLayer::RMS(rms) => rms.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_rstd.view()),
        }

        // Output projection: logits for all new tokens.
        // Only the last new token is consumed: project just that row (prefill
        // would otherwise run a [new_len, vocab] GEMM for unused rows).
        self.head.forward(gpu, ibufs.norm_out.rows_view(b * new_len - 1, 1), ibufs.logits.rows_view(0, 1));

        // D2H only the last new token's logits (not the full n_new * v buffer).
        let last_offset = 0usize; // head wrote only the last token, at row 0
        let logits_ptr = gpu_ptr_of(&ibufs.logits);
        let logits_dev_last = GpuPtr(unsafe {
            (logits_ptr.0 as *mut f32).add(last_offset) as *mut c_void
        });
        // Reuse host buffer to avoid alloc per token.
        if self.logits_host_buf.len() < v {
            self.logits_host_buf.resize(v, 0.0);
        }
        unsafe { gpu.copy_d2h(logits_dev_last, &mut self.logits_host_buf[..v]).expect("D2H logits"); }

        self.logits_host_buf[..v].to_vec()
    }

    /// GPU-only argmax for cached inference: runs the full forward pass but
    /// returns ONLY the token index (argmax of logits) without transferring the
    /// full vocab-size logits vector to the host.
    ///
    /// For greedy decoding this replaces `forward_inference_cached` + CPU argmax,
    /// eliminating a D2H of ~600 KB per token (for vocab_size=151936).
    /// Only 4 bytes (one i32) come back from the GPU.
    pub fn forward_inference_cached_argmax(
        &mut self,
        all_tokens: &[u32],
        gpu: &mut GpuContext,
    ) -> u32 {
        self.kv_cache.as_mut().expect("KV cache not initialized").drop_partial();
        self.prefill_in_pool_pieces(all_tokens, gpu);
        let cache = self.kv_cache.as_mut().expect("KV cache not initialized");
        let cache_len = cache.current_len;
        let total_len = all_tokens.len();
        let new_len = total_len - cache_len;
        assert!(new_len >= 1, "no new tokens");
        assert!(total_len <= cache.max_seq, "sequence exceeds KV cache max_seq");

        let new_tokens = &all_tokens[cache_len..];

        let b = 1usize;
        let d = self.layout.d_model;
        let v = self.layout.vocab_size;
        let d_head = self.layout.d_head();
        let n_heads = self.layout.n_heads;
        let n_kv_heads = self.layout.n_kv_heads;
        let kv_dim = n_kv_heads * d_head;
        let kv_len = total_len;

        // (Re)allocate inference buffers for the new_len tokens.
        let need_realloc = match &self.infer_bufs {
            Some((_, alloc_t)) => new_len > *alloc_t,
            None => true,
        };
        if need_realloc {
            let new_bufs = ModelBuffers::alloc(b, new_len, &self.layout, DType::F32);
            self.infer_bufs = Some((new_bufs, new_len));
        }

        // Profile counter: print timing every 10th decode token.
        self.infer_profile_count += 1;
        let do_profile = self.infer_profile_count >= 2 && self.infer_profile_count <= 4
            && new_len == 1;

        // Upload only the new token IDs.
        self.ensure_id_buffers(new_len, gpu);
        let ids_i32: Vec<i32> = new_tokens.iter().map(|&x| x as i32).collect();
        unsafe {
            gpu.copy_h2d_i32(&ids_i32, self.input_ids_dev).expect("H2D input_ids");
        }

        // Token embedding.
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        let x_ptr = gpu_ptr_of(&ibufs.x);
        let tok_w = gpu_ptr_of(self.tok_embed.weight());
        let pos_w = gpu_ptr_of(self.pos_embed.weight());
        let max_pos = self.layout.max_seq_len;
        unsafe {
            gpu.embed_fwd_offset(self.input_ids_dev, tok_w, pos_w, x_ptr, new_len, max_pos, d, cache_len)
                .expect("embed_fwd");
        }

        let t_blocks = if do_profile { gpu.synchronize().expect("sync"); Some(std::time::Instant::now()) } else { None };

        // Transformer block stack with KV caching.
        let n_blocks = self.blocks.len();
        for block_idx in 0..n_blocks {
            self.forward_cached_block(block_idx, b, new_len, d, d_head, n_heads,
                                       n_kv_heads, kv_dim, kv_len, cache_len,
                                       block_idx > 0, gpu);
        }

        if do_profile { gpu.synchronize().expect("sync"); }
        let blocks_ms = t_blocks.map(|t| t.elapsed().as_secs_f64() * 1000.0);

        // Final post-MLP residual add (deferred from last block).
        {
            let n_new = b * new_len;
            let ibufs = &self.infer_bufs.as_ref().unwrap().0;
            unsafe {
                gpu.add_f32(gpu_ptr_of(&ibufs.x), gpu_ptr_of(&ibufs.residual),
                            gpu_ptr_of(&ibufs.x), n_new * d)
                    .expect("final residual add");
            }
        }

        // Update cache length.
        self.kv_cache.as_mut().unwrap().set_complete(total_len);

        // Final layer norm.
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        match &self.ln_f {
            NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
            NormLayer::RMS(rms) => rms.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_rstd.view()),
        }

        let t_head = if do_profile { gpu.synchronize().expect("sync"); Some(std::time::Instant::now()) } else { None };

        // Output projection.
        // Only the last new token is consumed: project just that row (prefill
        // would otherwise run a [new_len, vocab] GEMM for unused rows).
        self.head.forward(gpu, ibufs.norm_out.rows_view(b * new_len - 1, 1), ibufs.logits.rows_view(0, 1));

        if do_profile { gpu.synchronize().expect("sync"); }
        let head_ms = t_head.map(|t| t.elapsed().as_secs_f64() * 1000.0);

        // GPU argmax on the last token's logits — no D2H of the full vocab vector.
        let last_offset = 0usize; // head wrote only the last token, at row 0
        let logits_ptr = gpu_ptr_of(&ibufs.logits);
        let logits_dev_last = GpuPtr(unsafe {
            (logits_ptr.0 as *mut f32).add(last_offset) as *mut c_void
        });

        // Lazily allocate the 1-element argmax result buffer on GPU.
        if self.argmax_dev.is_null() {
            self.argmax_dev = gpu.alloc_i32(1).expect("alloc argmax_dev");
        }

        unsafe {
            gpu.argmax_f32(logits_dev_last, self.argmax_dev, v).expect("argmax_f32");
        }

        // D2H just 1 i32 (4 bytes) instead of vocab_size * 4 bytes.
        let mut result = [0i32; 1];
        unsafe {
            gpu.copy_d2h_i32(self.argmax_dev, &mut result).expect("D2H argmax");
        }

        if let (Some(b_ms), Some(h_ms)) = (blocks_ms, head_ms) {
            let q4 = self.blocks[0].attention.q_proj.is_quantized();
            eprintln!("[profile] blocks={:.1}ms head={:.1}ms total={:.1}ms q4={} kv_len={}",
                      b_ms, h_ms, b_ms + h_ms, q4, kv_len);
        }

        result[0] as u32
    }

    /// Forward one transformer block (norm1 -> attn -> residual -> norm2 -> mlp -> residual).
    ///
    /// Uses block index to avoid borrow conflicts with `self.bufs`.
    fn forward_block_gpu(
        &mut self,
        block_idx: usize,
        batch: usize,
        seq_len: usize,
        n: usize,
        d: usize,
        gpu: &mut GpuContext,
    ) {
        let x_ptr = gpu_ptr_of(&self.bufs.x);
        let res_ptr = gpu_ptr_of(&self.bufs.residual);

        // ── norm1 + save residual ────────────────────────────────────
        // Fused: 1 launch instead of 2 (rms_norm_fwd + D2D copy).
        if let Some((w_ptr, _d, eps)) = self.blocks[block_idx].norm1.rms_params() {
            unsafe {
                gpu.fused_rmsnorm_residual(
                    x_ptr, gpu_ptr_of(&self.bufs.norm_out), res_ptr,
                    w_ptr, gpu_ptr_of(&self.bufs.norm_rstd),
                    n, d, eps,
                ).expect("fused_rmsnorm_residual norm1");
            }
        } else {
            // LayerNorm fallback: separate norm + D2D copy.
            let x_view = self.bufs.x.rows_view(0, n);
            match &self.blocks[block_idx].norm1 {
                NormLayer::LN(ln) => ln.forward(gpu, x_view, self.bufs.norm_out.rows_view(0, n), self.bufs.norm_mean.slice(0, n), self.bufs.norm_rstd.slice(0, n)),
                NormLayer::RMS(_) => unreachable!(),
            }
            unsafe {
                gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                    .expect("D2D residual save");
            }
        }

        // ── attention ────────────────────────────────────────────────
        self.blocks[block_idx].attention.forward(
            self.bufs.norm_out.rows_view(0, n),
            self.bufs.q_buf.rows_view(0, n),
            self.bufs.k_buf.rows_view(0, n),
            self.bufs.v_buf.rows_view(0, n),
            self.bufs.k_exp.rows_view(0, n),
            self.bufs.v_exp.rows_view(0, n),
            self.bufs.attn_buf.rows_view(0, n),
            self.bufs.attn_scores.view(),
            self.bufs.x.rows_view(0, n),   // attention output overwrites x
            batch,
            seq_len,
            self.rope_cos_dev,
            self.rope_sin_dev,
            gpu,
        );

        // ── post-attn add + norm2 + save residual for MLP ───────────
        // Fused: 1 launch instead of 3 (add + rms_norm_fwd + D2D copy).
        if let Some((w_ptr, _d, eps)) = self.blocks[block_idx].norm2.rms_params() {
            unsafe {
                gpu.fused_residual_add_rmsnorm(
                    gpu_ptr_of(&self.bufs.x), res_ptr, res_ptr,
                    gpu_ptr_of(&self.bufs.norm_out), w_ptr,
                    gpu_ptr_of(&self.bufs.norm_rstd),
                    n, d, eps,
                ).expect("fused_residual_add_rmsnorm post-attn");
            }
        } else {
            // LayerNorm fallback: separate add + norm + D2D copy.
            unsafe {
                gpu.add_f32(gpu_ptr_of(&self.bufs.x), res_ptr, gpu_ptr_of(&self.bufs.x), n * d)
                    .expect("residual add post-attn");
            }
            let x_view = self.bufs.x.rows_view(0, n);
            match &self.blocks[block_idx].norm2 {
                NormLayer::LN(ln) => ln.forward(gpu, x_view, self.bufs.norm_out.rows_view(0, n), self.bufs.norm_mean.slice(0, n), self.bufs.norm_rstd.slice(0, n)),
                NormLayer::RMS(_) => unreachable!(),
            }
            unsafe {
                gpu.copy_d2d(gpu_ptr_of(&self.bufs.x), res_ptr, n * d * size_of::<f32>())
                    .expect("D2D residual save mlp");
            }
        }

        // ── MLP ──────────────────────────────────────────────────────
        match &self.blocks[block_idx].mlp {
            MlpBlock::Standard(mlp) => {
                mlp.forward(
                    gpu,
                    self.bufs.norm_out.rows_view(0, n),
                    self.bufs.mlp_hidden.rows_view(0, n),
                    self.bufs.mlp_pre_act.rows_view(0, n),
                    self.bufs.x.rows_view(0, n), // MLP output overwrites x
                );
            }
            MlpBlock::Swiglu(mlp) => {
                mlp.forward(
                    gpu,
                    self.bufs.norm_out.rows_view(0, n),
                    self.bufs.mlp_gate.rows_view(0, n),
                    self.bufs.mlp_up.rows_view(0, n),
                    self.bufs.mlp_hidden.rows_view(0, n),
                    self.bufs.mlp_gate_pre_act.rows_view(0, n),
                    self.bufs.x.rows_view(0, n), // MLP output overwrites x
                );
            }
        }

        // ── residual add: x = mlp_out + residual ────────────────────
        unsafe {
            gpu.add_f32(gpu_ptr_of(&self.bufs.x), res_ptr, gpu_ptr_of(&self.bufs.x), n * d)
                .expect("residual add post-mlp");
        }
    }

    /// Forward the final layer norm (after all transformer blocks).
    fn forward_final_norm(&self, n: usize, gpu: &mut GpuContext) {
        let x_view = self.bufs.x.rows_view(0, n);
        let norm_out = self.bufs.norm_out.rows_view(0, n);
        let mean_view = self.bufs.norm_mean.slice(0, n);
        let rstd_view = self.bufs.norm_rstd.slice(0, n);
        match &self.ln_f {
            NormLayer::LN(ln) => ln.forward(gpu, x_view, norm_out, mean_view, rstd_view),
            NormLayer::RMS(rms) => rms.forward(gpu, x_view, norm_out, rstd_view),
        }
    }

    // ── Backward pass ────────────────────────────────────────────────

    /// Run the full backward pass, accumulating gradients into all parameters.
    ///
    /// Assumes [`forward`](Self::forward) was just called (scratch buffers
    /// contain the saved activations).  The batch dimensions are recovered
    /// from the last forward call's scratch buffer shapes.
    ///
    /// # Steps (reverse of forward)
    ///
    /// 1. Cross-entropy loss backward -> `d_logits`.
    /// 2. Output head backward -> `d_norm` + head weight/bias grads.
    /// 3. Final layer norm backward -> `dx`.
    /// 4. For each block (reversed): block backward -> parameter grads + `dx`.
    /// 5. Embedding gradients (tok_embed, pos_embed).
    pub fn backward(&mut self, gpu: &mut GpuContext) {
        let d = self.layout.d_model.max(1);
        let n = self.last_batch * self.last_seq_len;
        let v = self.layout.vocab_size;

        // ── 1. Cross-entropy backward ────────────────────────────────
        // d_logits was already computed by cross_entropy_fwd (fused softmax+CE).
        // It contains: scale * (softmax(logits) - one_hot(target)).
        // No separate backward dispatch needed — d_logits is ready.

        // ── 2. Output head backward ──────────────────────────────────
        self.head.backward(
            gpu,
            self.bufs.norm_out.rows_view(0, n),
            self.bufs.d_logits.rows_view(0, n),
            Some(self.bufs.d_norm.rows_view(0, n)),
        );

        // ── 3. Final layer norm backward ─────────────────────────────
        {
            let dy = self.bufs.d_norm.rows_view(0, n);
            let x_view = self.bufs.x.rows_view(0, n);
            let dx = self.bufs.dx.rows_view(0, n);
            let mean_view = self.bufs.norm_mean.slice(0, n);
            let rstd_view = self.bufs.norm_rstd.slice(0, n);
            match &mut self.ln_f {
                NormLayer::LN(ln) => ln.backward(gpu, dy, x_view, mean_view, rstd_view, dx),
                NormLayer::RMS(rms) => rms.backward(gpu, dy, x_view, rstd_view, dx),
            }
        }

        // ── 4. Transformer block stack (reversed) ────────────────────
        let seq_len = self.last_seq_len;
        let batch = self.last_batch;
        for i in (0..self.blocks.len()).rev() {
            self.backward_block_gpu(i, batch, seq_len, n, d, gpu);
        }

        // ── 5. Embedding gradients ───────────────────────────────────
        let dx_ptr = gpu_ptr_of(&self.bufs.dx);
        let d_tok = gpu_ptr_of(self.tok_embed.grad());
        let d_pos = gpu_ptr_of(self.pos_embed.grad());
        unsafe {
            gpu.embed_bwd(self.input_ids_dev, dx_ptr, d_tok, n, v, d)
                .expect("embed_bwd");
            // Accumulating variant: grads of every other parameter accumulate
            // across micro-batches, pos_embed must too.
            gpu.pos_embed_bwd_acc(dx_ptr, d_pos, batch, seq_len, d)
                .expect("pos_embed_bwd_acc");
        }
    }

    /// Backward through one transformer block (reverse of forward_block).
    ///
    /// Uses **activation checkpointing**: instead of storing all intermediate
    /// activations per block during forward, we save only the block input `x`
    /// and recompute the forward pass here to restore the scratch buffers.
    ///
    /// Two-phase recompute:
    /// 1. Full block forward (restores norm2 output, MLP buffers, attention
    ///    buffers, and `residual` = post-attn x for norm2 backward).
    /// 2. norm1-only recompute after norm2/MLP backward (restores norm1 output
    ///    and norm1 stats for attention + norm1 backward).
    fn backward_block_gpu(
        &mut self,
        block_idx: usize,
        batch: usize,
        seq_len: usize,
        n: usize,
        d: usize,
        gpu: &mut GpuContext,
    ) {
        let dx_ptr = gpu_ptr_of(&self.bufs.dx);
        let d_res_ptr = gpu_ptr_of(&self.bufs.d_residual);
        let bytes = n * d * size_of::<f32>();

        // ═══ Phase 1: Recompute full block forward ══════════════════
        // Restore x = saved block input, then run forward to fill all
        // scratch buffers with this block's activations.
        {
            let saved_ptr = gpu_ptr_of(&self.saved_block_inputs[block_idx]);
            let x_ptr_buf = gpu_ptr_of(&self.bufs.x);
            unsafe {
                gpu.copy_d2d(saved_ptr, x_ptr_buf, bytes)
                    .expect("restore block input for activation checkpoint");
            }
        }
        self.forward_block_gpu(block_idx, batch, seq_len, n, d, gpu);
        // After forward_block_gpu:
        //   norm_out      = norm2 output (MLP input)              ✓
        //   mlp_*         = MLP activations                       ✓
        //   q_buf, k_exp, v_exp, attn_scores, attn_buf = attn    ✓
        //   residual      = post-attention x (norm2 input)        ✓
        //   norm_mean/rstd = norm2 stats                          ✓
        //   x             = block output (NOT what we need later)
        //   norm1 output  = overwritten by norm2 in norm_out      ✗
        //   norm1 stats   = overwritten by norm2                  ✗

        // ── MLP residual backward: d_residual = dx (gradient splits) ─
        unsafe { gpu.copy_d2d(dx_ptr, d_res_ptr, bytes).expect("D2D bwd mlp res"); }

        // ── MLP backward ─────────────────────────────────────────────
        match &self.blocks[block_idx].mlp {
            MlpBlock::Standard(mlp) => {
                mlp.backward(
                    gpu,
                    self.bufs.norm_out.rows_view(0, n),
                    self.bufs.mlp_hidden.rows_view(0, n),
                    self.bufs.mlp_pre_act.rows_view(0, n),
                    self.bufs.d_residual.rows_view(0, n),
                    self.bufs.d_norm.rows_view(0, n),
                    self.bufs.d_mlp_hidden.rows_view(0, n),
                );
            }
            MlpBlock::Swiglu(mlp) => {
                mlp.backward(
                    gpu,
                    self.bufs.norm_out.rows_view(0, n),
                    self.bufs.mlp_gate_pre_act.rows_view(0, n),
                    self.bufs.mlp_up.rows_view(0, n),
                    self.bufs.mlp_hidden.rows_view(0, n),
                    self.bufs.d_residual.rows_view(0, n),
                    self.bufs.d_norm.rows_view(0, n),
                    self.bufs.d_mlp_gate.rows_view(0, n),
                    self.bufs.d_mlp_up.rows_view(0, n),
                    self.bufs.d_mlp_hidden.rows_view(0, n),
                );
            }
        }

        // ── norm2 backward ───────────────────────────────────────────
        // Use `residual` as x (the post-attention hidden state that was
        // the input to norm2), NOT `self.bufs.x` which now holds the
        // block output after the recompute.
        {
            let dy = self.bufs.d_norm.rows_view(0, n);
            let x_bwd = self.bufs.residual.rows_view(0, n); // norm2 input = post-attn x
            let dx_norm = self.bufs.d_residual.rows_view(0, n);
            let mean_view = self.bufs.norm_mean.slice(0, n);
            let rstd_view = self.bufs.norm_rstd.slice(0, n);
            match &mut self.blocks[block_idx].norm2 {
                NormLayer::LN(ln) => ln.backward(gpu, dy, x_bwd, mean_view, rstd_view, dx_norm),
                NormLayer::RMS(rms) => rms.backward(gpu, dy, x_bwd, rstd_view, dx_norm),
            }
        }

        // ── Add residual gradient from norm2 path: dx += d_residual ──
        unsafe {
            gpu.add_f32(dx_ptr, d_res_ptr, dx_ptr, n * d)
                .expect("add grad norm2");
        }

        // ── Attention backward: d_residual = dx (gradient splits) ────
        unsafe { gpu.copy_d2d(dx_ptr, d_res_ptr, bytes).expect("D2D bwd attn res"); }

        // ═══ Phase 2: Recompute norm1 only ══════════════════════════
        // Restore x = saved block input and run only norm1.forward to
        // get norm1 output (into norm_out) and norm1 stats (into
        // norm_mean/rstd). Attention buffers from Phase 1 are still valid.
        {
            let saved_ptr = gpu_ptr_of(&self.saved_block_inputs[block_idx]);
            let x_ptr_buf = gpu_ptr_of(&self.bufs.x);
            unsafe {
                gpu.copy_d2d(saved_ptr, x_ptr_buf, bytes)
                    .expect("restore block input for norm1 recompute");
            }
        }
        {
            let x_view = self.bufs.x.rows_view(0, n);
            let norm_out = self.bufs.norm_out.rows_view(0, n);
            let mean_view = self.bufs.norm_mean.slice(0, n);
            let rstd_view = self.bufs.norm_rstd.slice(0, n);
            match &self.blocks[block_idx].norm1 {
                NormLayer::LN(ln) => ln.forward(gpu, x_view, norm_out, mean_view, rstd_view),
                NormLayer::RMS(rms) => rms.forward(gpu, x_view, norm_out, rstd_view),
            }
        }
        // Now: norm_out = norm1 output, norm_mean/rstd = norm1 stats,
        //       x = block input (just restored), attention buffers = valid.

        // RoPE-aware backward: dQ/dK are rotated back to the projection
        // space with the same cos/sin caches used by the forward.
        let rope = Some((self.rope_cos_dev, self.rope_sin_dev));
        self.blocks[block_idx].attention.backward_with_rope(
            self.bufs.norm_out.rows_view(0, n),  // x (input to attention) = norm1 output
            self.bufs.q_buf.rows_view(0, n),     // saved Q (from Phase 1 recompute)
            self.bufs.k_exp.rows_view(0, n),     // saved K expanded
            self.bufs.v_exp.rows_view(0, n),     // saved V expanded
            self.bufs.attn_scores.view(),
            self.bufs.attn_buf.rows_view(0, n),  // saved attn output (before out_proj)
            self.bufs.d_residual.rows_view(0, n), // dy
            self.bufs.d_norm.rows_view(0, n),    // dx
            self.bufs.d_q.rows_view(0, n),
            self.bufs.d_k.rows_view(0, n),       // d_k_exp
            self.bufs.d_v.rows_view(0, n),       // d_v_exp
            self.bufs.d_attn.rows_view(0, n),
            self.bufs.d_scores.view(),
            self.bufs.k_buf.rows_view(0, n),     // scratch for dk_reduced (GQA) — free after Phase 1 recompute
            self.bufs.v_buf.rows_view(0, n),     // scratch for dv_reduced (GQA) — free after Phase 1 recompute
            batch,
            seq_len,
            rope,
            gpu,
        );

        // ── norm1 backward ───────────────────────────────────────────
        // x = block input (restored above), norm stats = norm1 stats.
        {
            let dy = self.bufs.d_norm.rows_view(0, n);
            let x_bwd = self.bufs.x.rows_view(0, n); // block input (just restored)
            let dx_norm = self.bufs.d_residual.rows_view(0, n);
            let mean_view = self.bufs.norm_mean.slice(0, n);
            let rstd_view = self.bufs.norm_rstd.slice(0, n);
            match &mut self.blocks[block_idx].norm1 {
                NormLayer::LN(ln) => ln.backward(gpu, dy, x_bwd, mean_view, rstd_view, dx_norm),
                NormLayer::RMS(rms) => rms.backward(gpu, dy, x_bwd, rstd_view, dx_norm),
            }
        }

        // ── Add residual gradient from norm1 path: dx += d_residual ──
        unsafe {
            gpu.add_f32(dx_ptr, d_res_ptr, dx_ptr, n * d)
                .expect("add grad norm1");
        }
    }

    // ── Speculative decoding: early-exit forward ─────────────────────

    /// Forward inference through only the first `n_layers` transformer blocks,
    /// then apply final norm + head to get logits. Uses the KV cache.
    ///
    /// This produces approximate logits at ~(n_layers/total_layers) of the cost.
    /// Used as the "draft model" in self-speculative decoding.
    ///
    /// Returns logits for the **last** new token only.
    pub fn forward_inference_early_exit(
        &mut self,
        all_tokens: &[u32],
        n_layers: usize,
        gpu: &mut GpuContext,
    ) -> Vec<f32> {
        if let Some(cap) = self.pool_piece() {
            // Keep the pool buffers (see `prefill_in_pool_pieces`).
            let mut done = self.kv_cache_len();
            while all_tokens.len() > done + cap {
                done += cap;
                self.forward_inference_early_exit(&all_tokens[..done], n_layers, gpu);
            }
        }
        let cache = self.kv_cache.as_mut().expect("KV cache not initialized");
        let cache_len = cache.current_len;
        let total_len = all_tokens.len();
        if total_len <= cache_len {
            return vec![0.0; self.layout.vocab_size];
        }
        let new_len = total_len - cache_len;
        assert!(total_len <= cache.max_seq, "sequence exceeds KV cache max_seq");
        let n_layers = n_layers.min(self.blocks.len());

        let new_tokens = &all_tokens[cache_len..];

        let b = 1usize;
        let d = self.layout.d_model;
        let v = self.layout.vocab_size;
        let d_head = self.layout.d_head();
        let n_heads = self.layout.n_heads;
        let n_kv_heads = self.layout.n_kv_heads;
        let kv_dim = n_kv_heads * d_head;
        let kv_len = total_len;

        let need_realloc = match &self.infer_bufs {
            Some((_, alloc_t)) => new_len > *alloc_t,
            None => true,
        };
        if need_realloc {
            let new_bufs = ModelBuffers::alloc(b, new_len, &self.layout, DType::F32);
            self.infer_bufs = Some((new_bufs, new_len));
        }

        self.ensure_id_buffers(new_len, gpu);
        let ids_i32: Vec<i32> = new_tokens.iter().map(|&x| x as i32).collect();
        unsafe {
            gpu.copy_h2d_i32(&ids_i32, self.input_ids_dev).expect("H2D input_ids");
        }

        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        let x_ptr = gpu_ptr_of(&ibufs.x);
        let tok_w = gpu_ptr_of(self.tok_embed.weight());
        let pos_w = gpu_ptr_of(self.pos_embed.weight());
        let max_pos = self.layout.max_seq_len;
        unsafe {
            gpu.embed_fwd_offset(self.input_ids_dev, tok_w, pos_w, x_ptr, new_len, max_pos, d, cache_len)
                .expect("embed_fwd");
        }

        // Run only the first n_layers blocks (with KV cache).
        for block_idx in 0..n_layers {
            self.forward_cached_block(block_idx, b, new_len, d, d_head, n_heads,
                                       n_kv_heads, kv_dim, kv_len, cache_len,
                                       block_idx > 0, gpu);
        }

        // Final post-MLP residual add (deferred from last block).
        {
            let n_new = b * new_len;
            let ibufs = &self.infer_bufs.as_ref().unwrap().0;
            unsafe {
                gpu.add_f32(gpu_ptr_of(&ibufs.x), gpu_ptr_of(&ibufs.residual),
                            gpu_ptr_of(&ibufs.x), n_new * d)
                    .expect("final residual add early-exit");
            }
        }

        // Update cache.current_len so the next early-exit call processes
        // only new tokens, not the ones we already cached. `complete_len` stays:
        // the layers above the cut have no keys and values for these positions.
        self.kv_cache.as_mut().unwrap().current_len = total_len;

        // Final norm + head on the early-exit hidden states.
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        match &self.ln_f {
            NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
            NormLayer::RMS(rms) => rms.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_rstd.view()),
        }
        self.head.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.logits.rows_view(0, b * new_len));

        // D2H only the last new token's logits (not the full n_new * v buffer).
        let n_new = b * new_len;
        let last_offset = (n_new - 1) * v;
        let logits_ptr = gpu_ptr_of(&ibufs.logits);
        let logits_dev_last = GpuPtr(unsafe {
            (logits_ptr.0 as *mut f32).add(last_offset) as *mut c_void
        });
        let mut logits_host = vec![0.0f32; v];
        unsafe { gpu.copy_d2h(logits_dev_last, &mut logits_host).expect("D2H logits"); }
        logits_host
    }

    /// Forward inference for validation: process multiple new tokens at once,
    /// returning logits for ALL new tokens (not just the last).
    ///
    /// Used by speculative decoding to validate N draft tokens in one pass.
    /// Returns `Vec<Vec<f32>>` where `[i]` is the logits after processing
    /// tokens[0..=cache_len+i], i.e. what the model predicts for position
    /// cache_len+i+1.
    pub fn forward_inference_validate(
        &mut self,
        all_tokens: &[u32],
        gpu: &mut GpuContext,
    ) -> Vec<Vec<f32>> {
        self.kv_cache.as_mut().expect("KV cache not initialized").drop_partial();
        if let Some(cap) = self.pool_piece() {
            // Keep the pool buffers (see `prefill_in_pool_pieces`): run the new
            // tokens in pieces of `cap`, every piece returning its logits.
            let start = self.kv_cache_len();
            if all_tokens.len() > start + cap {
                let mut out = Vec::with_capacity(all_tokens.len() - start);
                let mut done = start;
                while done < all_tokens.len() {
                    done = (done + cap).min(all_tokens.len());
                    out.extend(self.forward_inference_validate(&all_tokens[..done], gpu));
                }
                return out;
            }
        }
        let cache = self.kv_cache.as_mut().expect("KV cache not initialized");
        let cache_len = cache.current_len;
        let total_len = all_tokens.len();
        let new_len = total_len - cache_len;
        assert!(new_len >= 1, "no new tokens");
        assert!(total_len <= cache.max_seq, "sequence exceeds KV cache max_seq");

        let new_tokens = &all_tokens[cache_len..];

        let b = 1usize;
        let d = self.layout.d_model;
        let v = self.layout.vocab_size;
        let d_head = self.layout.d_head();
        let n_heads = self.layout.n_heads;
        let n_kv_heads = self.layout.n_kv_heads;
        let kv_dim = n_kv_heads * d_head;
        let kv_len = total_len;

        let need_realloc = match &self.infer_bufs {
            Some((_, alloc_t)) => new_len > *alloc_t,
            None => true,
        };
        if need_realloc {
            let new_bufs = ModelBuffers::alloc(b, new_len, &self.layout, DType::F32);
            self.infer_bufs = Some((new_bufs, new_len));
        }

        self.ensure_id_buffers(new_len, gpu);
        let ids_i32: Vec<i32> = new_tokens.iter().map(|&x| x as i32).collect();
        unsafe {
            gpu.copy_h2d_i32(&ids_i32, self.input_ids_dev).expect("H2D input_ids");
        }

        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        let x_ptr = gpu_ptr_of(&ibufs.x);
        let tok_w = gpu_ptr_of(self.tok_embed.weight());
        let pos_w = gpu_ptr_of(self.pos_embed.weight());
        let max_pos = self.layout.max_seq_len;
        unsafe {
            gpu.embed_fwd_offset(self.input_ids_dev, tok_w, pos_w, x_ptr, new_len, max_pos, d, cache_len)
                .expect("embed_fwd");
        }

        // All layers with KV cache.
        let n_blocks = self.blocks.len();
        for block_idx in 0..n_blocks {
            self.forward_cached_block(block_idx, b, new_len, d, d_head, n_heads,
                                       n_kv_heads, kv_dim, kv_len, cache_len,
                                       block_idx > 0, gpu);
        }

        // Final post-MLP residual add (deferred from last block).
        {
            let n_new = b * new_len;
            let ibufs = &self.infer_bufs.as_ref().unwrap().0;
            unsafe {
                gpu.add_f32(gpu_ptr_of(&ibufs.x), gpu_ptr_of(&ibufs.residual),
                            gpu_ptr_of(&ibufs.x), n_new * d)
                    .expect("final residual add");
            }
        }

        // Update cache length.
        self.kv_cache.as_mut().unwrap().set_complete(total_len);

        // Final norm + head on ALL new tokens.
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        match &self.ln_f {
            NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
            NormLayer::RMS(rms) => rms.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_rstd.view()),
        }
        self.head.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.logits.rows_view(0, b * new_len));

        // D2H all new tokens' logits and split into per-token vecs.
        let n_new = b * new_len;
        let mut logits_host = vec![0.0f32; n_new * v];
        let logits_ptr = gpu_ptr_of(&ibufs.logits);
        unsafe { gpu.copy_d2h(logits_ptr, &mut logits_host).expect("D2H logits"); }

        (0..new_len)
            .map(|i| logits_host[i * v..(i + 1) * v].to_vec())
            .collect()
    }

    /// Rewind the KV cache to a given length (discard entries after `len`).
    ///
    /// Used by speculative decoding when draft tokens are rejected.
    pub fn rewind_kv_cache(&mut self, len: usize) {
        if let Some(ref mut cache) = self.kv_cache {
            assert!(len <= cache.current_len, "cannot rewind forward");
            cache.current_len = len;
            cache.complete_len = cache.complete_len.min(len);
        }
    }

    /// Positions the KV cache holds (0 without a cache): the longest sequence
    /// a cached forward accepts.
    pub fn kv_capacity(&self) -> usize {
        self.kv_cache.as_ref().map_or(0, |c| c.max_seq)
    }

    /// Get the current KV cache length.
    pub fn kv_cache_len(&self) -> usize {
        self.kv_cache.as_ref().map_or(0, |c| c.current_len)
    }

    /// Build (once) the device pointer table used by the fused Q/K/V decode GEMV.
    ///
    /// Rebuilt only when the inference scratch buffers were reallocated (the
    /// output pointers would be stale). Not called per token in steady state.
    fn ensure_qkv_table(&mut self, gpu: &GpuContext) {
        let ibufs = &self.infer_bufs.as_ref().expect("infer_bufs").0;
        let q_ptr = gpu_ptr_of(&ibufs.q_buf).0 as usize;
        if !self.qkv_table_dev.is_null() && self.qkv_table_qbuf == q_ptr {
            return;
        }
        let n_blocks = self.blocks.len();
        let mut table: Vec<u8> = Vec::with_capacity(n_blocks * 6 * 8 + 3 * 8 + 3 * 4);
        for blk in &self.blocks {
            let a = &blk.attention;
            for l in [&a.q_proj, &a.k_proj, &a.v_proj] {
                let p = gpu_ptr_of(l.weight.weight()).0 as u64;
                table.extend_from_slice(&p.to_ne_bytes());
            }
        }
        for blk in &self.blocks {
            let a = &blk.attention;
            for l in [&a.q_proj, &a.k_proj, &a.v_proj] {
                let p = l.bias.as_ref().map_or(0u64, |b| gpu_ptr_of(b.weight()).0 as u64);
                table.extend_from_slice(&p.to_ne_bytes());
            }
        }
        for t in [&ibufs.q_buf, &ibufs.k_buf, &ibufs.v_buf] {
            table.extend_from_slice(&(gpu_ptr_of(t).0 as u64).to_ne_bytes());
        }
        let a = &self.blocks[0].attention;
        for l in [&a.q_proj, &a.k_proj, &a.v_proj] {
            table.extend_from_slice(&(l.out_features() as i32).to_ne_bytes());
        }
        if self.qkv_table_dev.is_null() {
            self.qkv_table_dev = gpu.alloc_bytes(table.len()).expect("alloc qkv table");
        }
        unsafe {
            gpu.copy_h2d_bytes(&table, self.qkv_table_dev).expect("upload qkv table");
        }
        self.qkv_table_qbuf = q_ptr;
    }

    /// Forward one cached block: norm → attn(Q/K/V + RoPE + KV cache) → residual → norm → MLP → residual.
    ///
    /// Extracted from `forward_inference_cached` to share between full and early-exit paths.
    /// Process one transformer block with KV caching.
    ///
    /// `needs_pre_add`: if true, fuses the pending post-MLP residual add from the
    /// previous block into this block's norm1 (saves 1 kernel launch per block).
    /// Block 0 passes false; blocks 1+ pass true.
    fn forward_cached_block(
        &mut self,
        block_idx: usize,
        b: usize,
        new_len: usize,
        d: usize,
        d_head: usize,
        n_heads: usize,
        n_kv_heads: usize,
        kv_dim: usize,
        kv_len: usize,
        cache_len: usize,
        needs_pre_add: bool,
        gpu: &mut GpuContext,
    ) {
        let n_new = b * new_len;
        let fuse_qkv = n_new == 1 && {
            let a = &self.blocks[block_idx].attention;
            !a.q_proj.is_quantized() && !a.k_proj.is_quantized() && !a.v_proj.is_quantized()
        };
        if fuse_qkv {
            self.ensure_qkv_table(gpu);
        }
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        let res_ptr = gpu_ptr_of(&ibufs.residual);

        if needs_pre_add {
            // Fused: add(x, residual) + norm + save residual — 1 launch instead of 2
            if let Some((w_ptr, _d, eps)) = self.blocks[block_idx].norm1.rms_params() {
                unsafe {
                    gpu.fused_residual_add_rmsnorm(
                        gpu_ptr_of(&ibufs.x), res_ptr, res_ptr,
                        gpu_ptr_of(&ibufs.norm_out), w_ptr,
                        gpu_ptr_of(&ibufs.norm_rstd),
                        n_new, d, eps,
                    ).expect("fused pre-add + norm1");
                }
            } else {
                unsafe {
                    gpu.add_f32(gpu_ptr_of(&ibufs.x), res_ptr, gpu_ptr_of(&ibufs.x), n_new * d)
                        .expect("pre-add fallback");
                }
                match &self.blocks[block_idx].norm1 {
                    NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
                    NormLayer::RMS(_) => unreachable!(),
                }
                unsafe {
                    gpu.copy_d2d(gpu_ptr_of(&ibufs.x), res_ptr, n_new * d * size_of::<f32>())
                        .expect("D2D residual save");
                }
            }
        } else {
            // Block 0: norm1 + save residual (fused: 1 launch instead of 2)
            if let Some((w_ptr, _d, eps)) = self.blocks[block_idx].norm1.rms_params() {
                unsafe {
                    gpu.fused_rmsnorm_residual(
                        gpu_ptr_of(&ibufs.x), gpu_ptr_of(&ibufs.norm_out), res_ptr,
                        w_ptr, gpu_ptr_of(&ibufs.norm_rstd),
                        n_new, d, eps,
                    ).expect("fused_rmsnorm_residual norm1");
                }
            } else {
                match &self.blocks[block_idx].norm1 {
                    NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
                    NormLayer::RMS(_) => unreachable!(),
                }
                unsafe {
                    gpu.copy_d2d(gpu_ptr_of(&ibufs.x), res_ptr, n_new * d * size_of::<f32>())
                        .expect("D2D residual save");
                }
            }
        }

        // Q/K/V projections
        if fuse_qkv {
            // Decode (1 row, F32): one gemv_multi_f32 launch for Q, K and V.
            let a = &self.blocks[block_idx].attention;
            let total_rows = a.q_proj.out_features() + a.k_proj.out_features() + a.v_proj.out_features();
            let n_blocks = self.blocks.len();
            let tbl = self.qkv_table_dev.0 as *mut u8;
            unsafe {
                let w_ptrs = GpuPtr(tbl.add(block_idx * 3 * 8) as *mut c_void);
                let b_ptrs = GpuPtr(tbl.add((n_blocks * 3 + block_idx * 3) * 8) as *mut c_void);
                let y_ptrs = GpuPtr(tbl.add(n_blocks * 6 * 8) as *mut c_void);
                let n_rows = GpuPtr(tbl.add(n_blocks * 6 * 8 + 3 * 8) as *mut c_void);
                gpu.gemv_multi_f32(gpu_ptr_of(&ibufs.norm_out), w_ptrs, b_ptrs, y_ptrs, n_rows,
                                   d, 3, total_rows)
                    .expect("fused QKV gemv_multi_f32");
            }
        } else {
            self.blocks[block_idx].attention.q_proj.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.q_buf.rows_view(0, b * new_len));
            self.blocks[block_idx].attention.k_proj.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.k_buf.rows_view(0, b * new_len));
            self.blocks[block_idx].attention.v_proj.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.v_buf.rows_view(0, b * new_len));
        }

        // RoPE with position offset
        let cos_offset = GpuPtr(unsafe {
            (self.rope_cos_dev.0 as *mut f32).add(cache_len * d_head / 2) as *mut c_void
        });
        let sin_offset = GpuPtr(unsafe {
            (self.rope_sin_dev.0 as *mut f32).add(cache_len * d_head / 2) as *mut c_void
        });
        unsafe {
            gpu.rope_fwd(view_gpu_ptr(ibufs.q_buf.rows_view(0, b * new_len)), cos_offset, sin_offset,
                         b, new_len, n_heads, d_head).expect("Q RoPE");
            gpu.rope_fwd(view_gpu_ptr(ibufs.k_buf.rows_view(0, b * new_len)), cos_offset, sin_offset,
                         b, new_len, n_kv_heads, d_head).expect("K RoPE");
        }

        // Append K/V to cache
        let cache = self.kv_cache.as_ref().unwrap();
        let k_cache_ptr = cache.k[block_idx];
        let v_cache_ptr = cache.v[block_idx];
        let append_offset = cache_len * kv_dim * size_of::<f32>();
        let append_bytes = new_len * kv_dim * size_of::<f32>();
        unsafe {
            gpu.copy_d2d(
                view_gpu_ptr(ibufs.k_buf.rows_view(0, b * new_len)),
                GpuPtr((k_cache_ptr.0 as *mut u8).add(append_offset) as *mut c_void),
                append_bytes,
            ).expect("append K to cache");
            gpu.copy_d2d(
                view_gpu_ptr(ibufs.v_buf.rows_view(0, b * new_len)),
                GpuPtr((v_cache_ptr.0 as *mut u8).add(append_offset) as *mut c_void),
                append_bytes,
            ).expect("append V to cache");
        }

        // KV-cached attention
        let scale = 1.0 / (d_head as f32).sqrt();
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;

        if new_len == 1 {
            // Fused decode: Q·K->softmax->·V in one kernel, no score matrix.
            unsafe {
                gpu.fused_attn_decode_f32(
                    view_gpu_ptr(ibufs.q_buf.rows_view(0, b * new_len)),
                    k_cache_ptr,
                    v_cache_ptr,
                    view_gpu_ptr(ibufs.attn_buf.rows_view(0, b * new_len)),
                    b, kv_len, d_head, n_heads, n_kv_heads, scale,
                ).expect("fused_attn_decode");
            }
        } else {
            // Prefill: FlashAttention V2 — tiled online-softmax, O(n) memory,
            // native GQA. Causal offset is implicit: kv_offset = seq_kv - seq_q.
            unsafe {
                gpu.flash_attn_prefill_f32(
                    view_gpu_ptr(ibufs.q_buf.rows_view(0, b * new_len)),
                    k_cache_ptr,
                    v_cache_ptr,
                    view_gpu_ptr(ibufs.attn_buf.rows_view(0, b * new_len)),
                    b, n_heads, n_kv_heads, new_len, kv_len, d_head,
                ).expect("flash_attn_prefill");
            }
        }

        // Output projection
        self.blocks[block_idx].attention.out_proj.forward(gpu, ibufs.attn_buf.rows_view(0, b * new_len), ibufs.x.rows_view(0, b * new_len));

        // post-attn add + norm2 + save residual (fused: 1 launch instead of 3)
        let ibufs = &self.infer_bufs.as_ref().unwrap().0;
        let res_ptr = gpu_ptr_of(&ibufs.residual);
        if let Some((w_ptr, _d, eps)) = self.blocks[block_idx].norm2.rms_params() {
            unsafe {
                gpu.fused_residual_add_rmsnorm(
                    gpu_ptr_of(&ibufs.x), res_ptr, res_ptr,
                    gpu_ptr_of(&ibufs.norm_out), w_ptr,
                    gpu_ptr_of(&ibufs.norm_rstd),
                    n_new, d, eps,
                ).expect("fused_residual_add_rmsnorm post-attn");
            }
        } else {
            unsafe {
                gpu.add_f32(gpu_ptr_of(&ibufs.x), res_ptr, gpu_ptr_of(&ibufs.x), n_new * d)
                    .expect("residual add post-attn");
            }
            match &self.blocks[block_idx].norm2 {
                NormLayer::LN(ln) => ln.forward(gpu, ibufs.x.rows_view(0, b * new_len), ibufs.norm_out.rows_view(0, b * new_len), ibufs.norm_mean.view(), ibufs.norm_rstd.view()),
                NormLayer::RMS(_) => unreachable!(),
            }
            unsafe {
                gpu.copy_d2d(gpu_ptr_of(&ibufs.x), res_ptr, n_new * d * size_of::<f32>())
                    .expect("D2D residual save mlp");
            }
        }

        // MLP
        match &self.blocks[block_idx].mlp {
            MlpBlock::Standard(mlp) => {
                mlp.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.mlp_hidden.rows_view(0, b * new_len),
                            ibufs.mlp_pre_act.rows_view(0, b * new_len), ibufs.x.rows_view(0, b * new_len));
            }
            MlpBlock::Swiglu(mlp) => {
                mlp.forward(gpu, ibufs.norm_out.rows_view(0, b * new_len), ibufs.mlp_gate.rows_view(0, b * new_len),
                            ibufs.mlp_up.rows_view(0, b * new_len), ibufs.mlp_hidden.rows_view(0, b * new_len),
                            ibufs.mlp_gate_pre_act.rows_view(0, b * new_len), ibufs.x.rows_view(0, b * new_len));
            }
        }

        // Post-MLP residual add is deferred: fused into next block's norm1
        // (needs_pre_add=true), or done by the caller after the last block.
    }

    // ── Parameter access ─────────────────────────────────────────────

    /// Collect references to all trainable parameters in model order.
    ///
    /// Order: tok_embed, pos_embed, (per-block params...), ln_f, head.
    pub fn params(&self) -> Vec<&Param> {
        let mut ps = Vec::new();
        ps.push(&self.tok_embed);
        ps.push(&self.pos_embed);
        for block in &self.blocks {
            ps.extend(block.params());
        }
        ps.extend(self.ln_f.params());
        ps.extend(self.head.params());
        ps
    }

    /// Collect mutable references to all trainable parameters.
    ///
    /// Order matches [`params`](Self::params).
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut ps: Vec<&mut Param> = Vec::new();
        ps.push(&mut self.tok_embed);
        ps.push(&mut self.pos_embed);
        for block in &mut self.blocks {
            // TransformerBlock fields are pub — walk them manually
            // because params() returns immutable refs.
            match &mut block.norm1 {
                NormLayer::LN(ln) => { ps.push(&mut ln.weight); ps.push(&mut ln.bias); }
                NormLayer::RMS(rms) => { ps.push(&mut rms.weight); }
            }
            ps.push(&mut block.attention.q_proj.weight);
            if let Some(ref mut b) = block.attention.q_proj.bias { ps.push(b); }
            ps.push(&mut block.attention.k_proj.weight);
            if let Some(ref mut b) = block.attention.k_proj.bias { ps.push(b); }
            ps.push(&mut block.attention.v_proj.weight);
            if let Some(ref mut b) = block.attention.v_proj.bias { ps.push(b); }
            ps.push(&mut block.attention.out_proj.weight);
            if let Some(ref mut b) = block.attention.out_proj.bias { ps.push(b); }
            match &mut block.norm2 {
                NormLayer::LN(ln) => { ps.push(&mut ln.weight); ps.push(&mut ln.bias); }
                NormLayer::RMS(rms) => { ps.push(&mut rms.weight); }
            }
            match &mut block.mlp {
                MlpBlock::Standard(mlp) => {
                    ps.push(&mut mlp.fc1.weight);
                    if let Some(ref mut b) = mlp.fc1.bias { ps.push(b); }
                    ps.push(&mut mlp.fc2.weight);
                    if let Some(ref mut b) = mlp.fc2.bias { ps.push(b); }
                }
                MlpBlock::Swiglu(mlp) => {
                    ps.push(&mut mlp.gate_proj.weight);
                    if let Some(ref mut b) = mlp.gate_proj.bias { ps.push(b); }
                    ps.push(&mut mlp.up_proj.weight);
                    if let Some(ref mut b) = mlp.up_proj.bias { ps.push(b); }
                    ps.push(&mut mlp.down_proj.weight);
                    if let Some(ref mut b) = mlp.down_proj.bias { ps.push(b); }
                }
            }
        }
        match &mut self.ln_f {
            NormLayer::LN(ln) => { ps.push(&mut ln.weight); ps.push(&mut ln.bias); }
            NormLayer::RMS(rms) => { ps.push(&mut rms.weight); }
        }
        ps.push(&mut self.head.weight);
        if let Some(ref mut b) = self.head.bias { ps.push(b); }
        ps
    }

    /// Total number of trainable parameters.
    pub fn n_params(&self) -> usize {
        self.params().iter().map(|p| p.len()).sum()
    }

    /// Borrow the model layout.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Load HuggingFace weights into the model's parameters.
    ///
    /// `weights` is the HashMap from [`HfLoader::load_weights`] with names
    /// already mapped to IARA convention (e.g. "embed.weight", "layers.0.attn.q.weight").
    /// Returns the number of parameters successfully loaded.
    pub fn load_hf_weights(&mut self, weights: &std::collections::HashMap<String, Vec<f32>>) -> usize {
        let mut loaded = 0;

        for param in self.params_mut() {
            let pname = param.name().to_string();

            // Map model param name → HfLoader key
            let hf_key = match pname.as_str() {
                "tok_embed" => "embed.weight".to_string(),
                "pos_embed" => continue, // Qwen uses RoPE, no learned pos embed
                "ln_f.weight" => "final_norm.weight".to_string(),
                "head.weight" => "lm_head.weight".to_string(),
                _ => {
                    // Layer params: "layer.{i}.X" → "layers.{i}.X"
                    // Renames: ln1→norm1, ln2→norm2,
                    //          q_proj→q, k_proj→k, v_proj→v, out_proj→out,
                    //          gate_proj→gate, up_proj→up, down_proj→down
                    if let Some(rest) = pname.strip_prefix("layer.") {
                        let mapped = rest
                            .replacen(".ln1.", ".norm1.", 1)
                            .replacen(".ln2.", ".norm2.", 1)
                            .replace(".q_proj.weight", ".q.weight")
                            .replace(".k_proj.weight", ".k.weight")
                            .replace(".v_proj.weight", ".v.weight")
                            .replace(".out_proj.weight", ".out.weight")
                            .replace(".q_proj.bias", ".q.bias")
                            .replace(".k_proj.bias", ".k.bias")
                            .replace(".v_proj.bias", ".v.bias")
                            .replace(".out_proj.bias", ".out.bias")
                            .replace(".gate_proj.", ".gate.")
                            .replace(".up_proj.", ".up.")
                            .replace(".down_proj.", ".down.");
                        format!("layers.{mapped}")
                    } else {
                        pname.clone()
                    }
                }
            };

            // For tied embeddings: lm_head.weight = embed.weight
            let data = weights.get(&hf_key).or_else(|| {
                if hf_key == "lm_head.weight" {
                    weights.get("embed.weight")
                } else {
                    None
                }
            });

            if let Some(data) = data {
                if data.len() == param.len() {
                    let _ = param.weight_mut().upload_f32(data);
                    loaded += 1;
                }
            }
        }
        loaded
    }

    /// Quantize all Linear weight matrices to Q4_0 for faster decode GEMV.
    ///
    /// For each Linear layer (attention projections + MLP), downloads the F32
    /// weight from GPU, quantizes to Q4_0, and uploads the packed bytes back.
    /// The F32 weight is kept for N>1 prefill GEMM; the Q4_0 is used for N=1
    /// decode GEMV (~2x throughput on memory-bandwidth-bound operations).
    ///
    /// Embedding and head layers are NOT quantized (they use gather/scatter, not GEMV).
    ///
    /// Returns (layers_quantized, total_q4_bytes).
    pub fn quantize_weights(&mut self, gpu: &GpuContext) -> (usize, usize) {
        let mut count = 0usize;
        let mut total_bytes = 0usize;

        for block in &mut self.blocks {
            // Attention projections: q, k, v, out.
            let attn_linears = [
                &mut block.attention.q_proj,
                &mut block.attention.k_proj,
                &mut block.attention.v_proj,
                &mut block.attention.out_proj,
            ];
            for linear in attn_linears {
                if let Some(bytes) = Self::quantize_linear_q4(linear, gpu) {
                    total_bytes += bytes;
                    count += 1;
                }
            }

            // MLP projections.
            match &mut block.mlp {
                MlpBlock::Standard(mlp) => {
                    for linear in [&mut mlp.fc1, &mut mlp.fc2] {
                        if let Some(bytes) = Self::quantize_linear_q4(linear, gpu) {
                            total_bytes += bytes;
                            count += 1;
                        }
                    }
                }
                MlpBlock::Swiglu(mlp) => {
                    for linear in [&mut mlp.gate_proj, &mut mlp.up_proj, &mut mlp.down_proj] {
                        if let Some(bytes) = Self::quantize_linear_q4(linear, gpu) {
                            total_bytes += bytes;
                            count += 1;
                        }
                    }
                }
            }
        }

        eprintln!(
            "[quantize] quantized {count} linear layers, {:.1} MB Q4_0 on GPU",
            total_bytes as f64 / (1024.0 * 1024.0),
        );
        (count, total_bytes)
    }

    /// Quantize a single Linear layer to Q4_0. Returns byte count or None if skipped.
    fn quantize_linear_q4(linear: &mut Linear, gpu: &GpuContext) -> Option<usize> {
        let k = linear.in_features();
        // Q4_0 requires in_features to be a multiple of 32.
        if k % 32 != 0 {
            return None;
        }
        let m = linear.out_features();
        let n_elements = m * k;

        // Download f32 weight from GPU.
        let f32_data = linear.weight.weight().to_host_f32()
            .expect("quantize_linear_q4: download failed");
        assert_eq!(f32_data.len(), n_elements);

        // Quantize.
        let q4_bytes = iara_ckpt::quantize_f32_to_q4_0(&f32_data);
        let byte_count = q4_bytes.len();

        // Upload to GPU.
        let dev_ptr = gpu.alloc_bytes(byte_count)
            .expect("quantize_linear_q4: GPU alloc failed");
        unsafe {
            gpu.copy_h2d_bytes(&q4_bytes, dev_ptr)
                .expect("quantize_linear_q4: copy failed");
        }

        linear.set_quant(dev_ptr, byte_count, iara_nn::QuantType::Q4_0, n_elements);
        Some(byte_count)
    }
}

/// Free GPU resources owned by the model that are not covered by RAII
/// wrappers (`GpuPtr` is `Copy` and has no `Drop`).
impl Drop for TransformerModel {
    fn drop(&mut self) {
        // RoPE caches.
        if !self.rope_cos_dev.is_null() {
            unsafe { hip_ffi::hipFree(self.rope_cos_dev.0); }
        }
        if !self.rope_sin_dev.is_null() {
            unsafe { hip_ffi::hipFree(self.rope_sin_dev.0); }
        }
        // Batch ID buffers.
        if !self.input_ids_dev.is_null() {
            unsafe { hip_ffi::hipFree(self.input_ids_dev.0); }
        }
        if !self.target_ids_dev.is_null() {
            unsafe { hip_ffi::hipFree(self.target_ids_dev.0); }
        }
        // KV-cached attention score buffer.
        if !self.kv_scores_dev.is_null() {
            unsafe { hip_ffi::hipFree(self.kv_scores_dev.0); }
        }
        // Argmax result buffer.
        if !self.argmax_dev.is_null() {
            unsafe { hip_ffi::hipFree(self.argmax_dev.0); }
        }
        // Fused Q/K/V pointer table.
        if !self.qkv_table_dev.is_null() {
            unsafe { hip_ffi::hipFree(self.qkv_table_dev.0); }
        }
        // Quantized weight buffers on GPU (not managed by Tensor RAII).
        fn free_linear_quant(linear: &mut Linear) {
            if let Some(ref q) = linear.quant {
                if !q.ptr.is_null() {
                    unsafe { hip_ffi::hipFree(q.ptr.0); }
                }
            }
            linear.quant = None;
        }
        for block in &mut self.blocks {
            free_linear_quant(&mut block.attention.q_proj);
            free_linear_quant(&mut block.attention.k_proj);
            free_linear_quant(&mut block.attention.v_proj);
            free_linear_quant(&mut block.attention.out_proj);
            match &mut block.mlp {
                MlpBlock::Standard(m) => {
                    free_linear_quant(&mut m.fc1);
                    free_linear_quant(&mut m.fc2);
                }
                MlpBlock::Swiglu(m) => {
                    free_linear_quant(&mut m.gate_proj);
                    free_linear_quant(&mut m.up_proj);
                    free_linear_quant(&mut m.down_proj);
                }
            }
        }
        free_linear_quant(&mut self.head);
        // KvCache is freed by its own Drop impl.
    }
}
