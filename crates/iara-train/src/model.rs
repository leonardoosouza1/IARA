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
use iara_nn::linear::Linear;
use iara_nn::param::Param;
use iara_nn::transformer::{Layout, MlpBlock, NormLayer, NormType, TransformerBlock};
use iara_nn::norm::{LayerNorm, RmsNorm};
use iara_tensor::{DType, Tensor, TensorView};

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
    /// `n` = `batch_size * seq_len` (the maximum micro-batch token count).
    fn alloc(
        n: usize,
        layout: &Layout,
        dtype: DType,
    ) -> Self {
        let d = layout.d_model;
        let d_head = layout.d_head();
        let kv_dim = layout.n_kv_heads * d_head;
        let q_dim = layout.n_heads * d_head; // == d_model
        let ff = layout.d_ff;
        let v = layout.vocab_size;
        let t = layout.max_seq_len;
        let b_max = n / t.max(1);
        let scores_rows = b_max * layout.n_heads * t;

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
            attn_scores:    z(scores_rows, t),
            mlp_hidden:     z(n, ff),
            mlp_pre_act:    z(n, ff),
            mlp_gate:       z(n, ff),
            mlp_up:         z(n, ff),
            mlp_gate_pre_act: z(n, ff),
            logits:         z(n, v),
            loss_buf:       z1(n),
            // Backward
            dx:             z(n, d),
            d_residual:     z(n, d),
            d_norm:         z(n, d),
            d_q:            z(n, q_dim),
            d_k:            z(n, q_dim),
            d_v:            z(n, q_dim),
            d_attn:         z(n, q_dim),
            d_scores:       z(scores_rows, t),
            d_mlp_hidden:   z(n, ff),
            d_mlp_gate:     z(n, ff),
            d_mlp_up:       z(n, ff),
            d_logits:       z(n, v),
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
    /// Panics if tensor allocation fails (which currently happens because
    /// `iara-hip` device allocation is not yet wired).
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
        let d = layout.d_model;
        let v = layout.vocab_size;
        let t = layout.max_seq_len;

        // Embedding parameters.
        let tok_embed = Param::new("tok_embed", &[v, d], dtype);
        let pos_embed = Param::new("pos_embed", &[t, d], dtype);

        // Final layer norm.
        let ln_f: NormLayer = match norm_type {
            NormType::LayerNorm => NormLayer::LN(LayerNorm::new("ln_f", d, eps, dtype)),
            NormType::RmsNorm  => NormLayer::RMS(RmsNorm::new("ln_f", d, eps, dtype)),
        };

        // Output head (linear projection to vocab).
        let head = Linear::new("head", d, v, bias, dtype);

        // Scratch buffers for the maximum micro-batch.
        let n = batch_size * seq_len;
        let bufs = ModelBuffers::alloc(n, &layout, dtype);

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
        }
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
        let d = self.layout.d_model;
        let v = self.layout.vocab_size;

        self.last_batch = b;
        self.last_seq_len = t;

        // ── 1. Upload batch to GPU ───────────────────────────────────
        self.ensure_id_buffers(n, gpu);
        let ids_i32: Vec<i32> = batch.input_ids.iter().map(|&x| x as i32).collect();
        let tgt_i32: Vec<i32> = batch.target_ids.iter().map(|&x| x as i32).collect();
        unsafe {
            gpu.copy_h2d_i32(&ids_i32, self.input_ids_dev).expect("H2D input_ids");
            gpu.copy_h2d_i32(&tgt_i32, self.target_ids_dev).expect("H2D target_ids");
        }

        // ── 2. Token + positional embedding ──────────────────────────
        let x_ptr = gpu_ptr_of(&self.bufs.x);
        let tok_w = gpu_ptr_of(self.tok_embed.weight());
        let pos_w = gpu_ptr_of(self.pos_embed.weight());
        let max_pos = self.layout.max_seq_len;
        unsafe {
            gpu.embed_fwd(self.input_ids_dev, tok_w, pos_w, x_ptr, n, max_pos, d)
                .expect("embed_fwd");
        }

        // ── 4. Transformer block stack ───────────────────────────────
        for i in 0..self.blocks.len() {
            self.forward_block_gpu(i, b, t, n, d, gpu);
        }

        // ── 5. Final layer norm ──────────────────────────────────────
        self.forward_final_norm(gpu);

        // ── 6. Output projection (logits) ────────────────────────────
        // logits = norm_out @ head.weight^T + head.bias   [N, vocab_size]
        self.head.forward(gpu, self.bufs.norm_out.view(), self.bufs.logits.view());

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

        // D2H the per-token losses and compute mean on host.
        let mut loss_host = vec![0.0f32; n];
        unsafe { gpu.copy_d2h(loss_ptr, &mut loss_host).expect("D2H loss"); }
        let total: f64 = loss_host.iter().map(|&x| x as f64).sum();
        total / n as f64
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
        let x_view = self.bufs.x.view();
        let norm_out = self.bufs.norm_out.view();
        let mean_view = self.bufs.norm_mean.view();
        let rstd_view = self.bufs.norm_rstd.view();

        // ── norm1 ────────────────────────────────────────────────────
        match &self.blocks[block_idx].norm1 {
            NormLayer::LN(ln) => ln.forward(gpu, x_view, norm_out, mean_view, rstd_view),
            NormLayer::RMS(rms) => rms.forward(gpu, x_view, norm_out, rstd_view),
        }

        // ── Save residual: residual = x (D2D copy) ──────────────────
        let x_ptr = gpu_ptr_of(&self.bufs.x);
        let res_ptr = gpu_ptr_of(&self.bufs.residual);
        unsafe {
            gpu.copy_d2d(x_ptr, res_ptr, n * d * size_of::<f32>())
                .expect("D2D residual save");
        }

        // ── attention ────────────────────────────────────────────────
        self.blocks[block_idx].attention.forward(
            self.bufs.norm_out.view(),
            self.bufs.q_buf.view(),
            self.bufs.k_buf.view(),
            self.bufs.v_buf.view(),
            self.bufs.k_exp.view(),
            self.bufs.v_exp.view(),
            self.bufs.attn_buf.view(),
            self.bufs.attn_scores.view(),
            self.bufs.x.view(),   // attention output overwrites x
            batch,
            seq_len,
            gpu,
        );

        // ── residual add: x = attn_out + residual ───────────────────
        unsafe {
            gpu.add_f32(gpu_ptr_of(&self.bufs.x), res_ptr, gpu_ptr_of(&self.bufs.x), n * d)
                .expect("residual add post-attn");
        }

        // ── norm2 ────────────────────────────────────────────────────
        let x_view = self.bufs.x.view();
        let norm_out = self.bufs.norm_out.view();
        let mean_view = self.bufs.norm_mean.view();
        let rstd_view = self.bufs.norm_rstd.view();
        match &self.blocks[block_idx].norm2 {
            NormLayer::LN(ln) => ln.forward(gpu, x_view, norm_out, mean_view, rstd_view),
            NormLayer::RMS(rms) => rms.forward(gpu, x_view, norm_out, rstd_view),
        }

        // ── Save residual for MLP path ──────────────────────────────
        unsafe {
            gpu.copy_d2d(gpu_ptr_of(&self.bufs.x), res_ptr, n * d * size_of::<f32>())
                .expect("D2D residual save mlp");
        }

        // ── MLP ──────────────────────────────────────────────────────
        match &self.blocks[block_idx].mlp {
            MlpBlock::Standard(mlp) => {
                mlp.forward(
                    gpu,
                    self.bufs.norm_out.view(),
                    self.bufs.mlp_hidden.view(),
                    self.bufs.mlp_pre_act.view(),
                    self.bufs.x.view(), // MLP output overwrites x
                );
            }
            MlpBlock::Swiglu(mlp) => {
                mlp.forward(
                    gpu,
                    self.bufs.norm_out.view(),
                    self.bufs.mlp_gate.view(),
                    self.bufs.mlp_up.view(),
                    self.bufs.mlp_hidden.view(),
                    self.bufs.mlp_gate_pre_act.view(),
                    self.bufs.x.view(), // MLP output overwrites x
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
    fn forward_final_norm(&self, gpu: &mut GpuContext) {
        let x_view = self.bufs.x.view();
        let norm_out = self.bufs.norm_out.view();
        let mean_view = self.bufs.norm_mean.view();
        let rstd_view = self.bufs.norm_rstd.view();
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
            self.bufs.norm_out.view(),
            self.bufs.d_logits.view(),
            Some(self.bufs.d_norm.view()),
        );

        // ── 3. Final layer norm backward ─────────────────────────────
        {
            let dy = self.bufs.d_norm.view();
            let x_view = self.bufs.x.view();
            let dx = self.bufs.dx.view();
            let mean_view = self.bufs.norm_mean.view();
            let rstd_view = self.bufs.norm_rstd.view();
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
        let max_pos = self.layout.max_seq_len;
        unsafe {
            gpu.embed_bwd(self.input_ids_dev, dx_ptr, d_tok, n, v, d)
                .expect("embed_bwd");
            gpu.pos_embed_bwd(dx_ptr, d_pos, batch, seq_len, max_pos, d)
                .expect("pos_embed_bwd");
        }
    }

    /// Backward through one transformer block (reverse of forward_block).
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

        // ── MLP residual backward: d_residual = dx (gradient splits) ─
        unsafe { gpu.copy_d2d(dx_ptr, d_res_ptr, bytes).expect("D2D bwd mlp res"); }

        // ── MLP backward ─────────────────────────────────────────────
        match &self.blocks[block_idx].mlp {
            MlpBlock::Standard(mlp) => {
                mlp.backward(
                    gpu,
                    self.bufs.norm_out.view(),
                    self.bufs.mlp_hidden.view(),
                    self.bufs.mlp_pre_act.view(),
                    self.bufs.d_residual.view(),
                    self.bufs.d_norm.view(),
                    self.bufs.d_mlp_hidden.view(),
                );
            }
            MlpBlock::Swiglu(mlp) => {
                mlp.backward(
                    gpu,
                    self.bufs.norm_out.view(),
                    self.bufs.mlp_gate_pre_act.view(),
                    self.bufs.mlp_up.view(),
                    self.bufs.mlp_hidden.view(),
                    self.bufs.d_residual.view(),
                    self.bufs.d_norm.view(),
                    self.bufs.d_mlp_gate.view(),
                    self.bufs.d_mlp_up.view(),
                    self.bufs.d_mlp_hidden.view(),
                );
            }
        }

        // ── norm2 backward ───────────────────────────────────────────
        {
            let dy = self.bufs.d_norm.view();
            let x_bwd = self.bufs.x.view();
            let dx_norm = self.bufs.d_residual.view();
            let mean_view = self.bufs.norm_mean.view();
            let rstd_view = self.bufs.norm_rstd.view();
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

        self.blocks[block_idx].attention.backward(
            self.bufs.norm_out.view(),  // x (input to attention)
            self.bufs.q_buf.view(),     // saved Q
            self.bufs.k_exp.view(),     // saved K expanded
            self.bufs.v_exp.view(),     // saved V expanded
            self.bufs.attn_scores.view(),
            self.bufs.attn_buf.view(),  // saved attn output (before out_proj)
            self.bufs.d_residual.view(), // dy
            self.bufs.d_norm.view(),    // dx
            self.bufs.d_q.view(),
            self.bufs.d_k.view(),       // d_k_exp
            self.bufs.d_v.view(),       // d_v_exp
            self.bufs.d_attn.view(),
            self.bufs.d_scores.view(),
            batch,
            seq_len,
            gpu,
        );

        // ── norm1 backward ───────────────────────────────────────────
        {
            let dy = self.bufs.d_norm.view();
            let x_bwd = self.bufs.x.view();
            let dx_norm = self.bufs.d_residual.view();
            let mean_view = self.bufs.norm_mean.view();
            let rstd_view = self.bufs.norm_rstd.view();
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
}
