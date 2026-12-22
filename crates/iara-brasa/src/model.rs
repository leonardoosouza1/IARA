//! BRASA F0 model: byte embedding + conv n-gram + transformer + byte prediction.
//!
//! The complete forward path:
//! 1. ByteEmbed: raw bytes → bit-aware embedding → project to d_model
//! 2. ConvNgram: causal convolutions capture local byte patterns
//! 3. N × TransformerBlock: standard attention + SwiGLU MLP (reused from iara-nn)
//! 4. Final RMSNorm + Linear → logits over 256 bytes
//!
//! The backward path dispatches through the same layers in reverse,
//! computing gradients for ALL trainable parameters: head, norms, every
//! transformer block (recomputed from its saved input), the conv gate, the
//! three causal convs and the byte embedding (projection incl. bit rows,
//! lookup table, positions). Checked against finite differences in
//! `tests/gpu_gradcheck.rs`.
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

    // ── Input-stage backward ──────────────────────────────────────
    /// Byte embedding output = conv input, kept for the conv backward: `[seq_len, d_model]`.
    pub embed_out: Tensor,
    /// Gradient of the interleaved conv concat: `[seq_len, n_kernels * d_model]`.
    pub d_concat: Tensor,
    /// Hidden state at the input of each transformer block (activation
    /// checkpoint; the block is recomputed in backward): `n_layers x [seq_len, d_model]`.
    pub block_inputs: Vec<Tensor>,
    /// norm1 output in recompute mode (kept apart from norm2): `[seq_len, d_model]`.
    pub norm1_out: Tensor,
    /// norm1 inverse RMS/std in recompute mode: `[seq_len]`.
    pub rstd1: Tensor,
    /// norm1 mean in recompute mode (LayerNorm only): `[seq_len]`.
    pub mean1: Tensor,
    /// Per-layer stored activations (training, no recompute). Lazily allocated.
    pub layer_acts: Option<Vec<LayerActs>>,
}

/// View of the first `n` rows of a single-sequence scratch tensor: `rows_view` for the 2-D `[capacity, cols]` tensors,
/// `slice` for the 1-D `[capacity]` ones (norm rstd/mean: a 1-D tensor's `view()` has ONE row, so `rows_view(0, n)`
/// panics for n >= 2). With n == capacity it is the same pointer and length as `view()`.
fn rv(t: &Tensor, n: usize) -> TensorView<'_> {
    if t.ndim() >= 2 { t.rows_view(0, n) } else { t.slice(0, n) }
}

impl BrasaScratch {
    /// Allocate all scratch tensors for a given config and sequence length.
    pub fn alloc(config: &BrasaConfig, seq_len: usize) -> Self {
        Self::alloc_with(config, seq_len, &|shape: &[usize]| Tensor::zeros(shape, DType::F32)
            .unwrap_or_else(|e| panic!("BrasaScratch::alloc {shape:?}: {e}")))
    }

    /// Build the scratch with `mk` making each tensor (tests build shape-only tensors without a GPU).
    fn alloc_with(config: &BrasaConfig, seq_len: usize, mk: &dyn Fn(&[usize]) -> Tensor) -> Self {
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

        let z = |rows: usize, cols: usize| -> Tensor { mk(&[rows, cols]) };
        let z1 = |len: usize| -> Tensor { mk(&[len]) };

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
            embed_out: z(seq_len, d),
            d_concat: z(seq_len, n_k * d),
            block_inputs: (0..config.n_layers).map(|_| z(seq_len, d)).collect(),
            norm1_out: z(seq_len, d),
            rstd1: z1(seq_len),
            mean1: z1(seq_len),
            layer_acts: None,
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
        total += self.embed_out.size_bytes();
        total += self.d_concat.size_bytes();
        if let Some(acts) = &self.layer_acts {
            total += acts.iter().map(|a| a.size_bytes()).sum::<usize>();
        }
        for t in &self.block_inputs {
            total += t.size_bytes();
        }
        total
    }
}

/// Per-layer activations kept from the training forward for the backward
/// (no recompute). Allocated lazily on the first training forward.
pub struct LayerActs {
    /// Post-attention hidden state (norm2 input): `[seq_len, d_model]`.
    pub resid: Tensor,
    /// norm1 output (attention input): `[seq_len, d_model]`.
    pub norm1_out: Tensor,
    /// norm1 per-row inverse RMS/std: `[seq_len]`.
    pub rstd1: Tensor,
    /// norm1 per-row mean (LayerNorm only): `[seq_len]`.
    pub mean1: Tensor,
    /// norm2 output (MLP input): `[seq_len, d_model]`.
    pub norm2_out: Tensor,
    /// norm2 per-row inverse RMS/std: `[seq_len]`.
    pub rstd2: Tensor,
    /// norm2 per-row mean (LayerNorm only): `[seq_len]`.
    pub mean2: Tensor,
    /// Rotated Q: `[seq_len, q_dim]`.
    pub q: Tensor,
    /// Rotated, expanded K: `[seq_len, q_dim]`.
    pub k_exp: Tensor,
    /// Expanded V: `[seq_len, q_dim]`.
    pub v_exp: Tensor,
    /// Attention probabilities: `[n_heads * seq_len, seq_len]`.
    pub scores: Tensor,
    /// Attention output before out_proj: `[seq_len, q_dim]`.
    pub attn: Tensor,
    /// SwiGLU gate pre-activation: `[seq_len, d_ff]`.
    pub gate_pre_act: Tensor,
    /// SwiGLU up projection: `[seq_len, d_ff]`.
    pub up: Tensor,
    /// SwiGLU hidden: `[seq_len, d_ff]`.
    pub hidden: Tensor,
}

impl LayerActs {
    fn alloc(config: &BrasaConfig, seq_len: usize) -> Self {
        Self::alloc_with(config, seq_len, &|shape: &[usize]| Tensor::zeros(shape, DType::F32)
            .unwrap_or_else(|e| panic!("LayerActs::alloc {shape:?}: {e}")))
    }

    fn alloc_with(config: &BrasaConfig, seq_len: usize, mk: &dyn Fn(&[usize]) -> Tensor) -> Self {
        let d = config.d_model;
        let q_dim = config.n_heads * (d / config.n_heads);
        let ff = config.d_ff;
        let z = |rows: usize, cols: usize| -> Tensor { mk(&[rows, cols]) };
        let z1 = |len: usize| -> Tensor { mk(&[len]) };
        Self {
            resid: z(seq_len, d),
            norm1_out: z(seq_len, d),
            rstd1: z1(seq_len),
            mean1: z1(seq_len),
            norm2_out: z(seq_len, d),
            rstd2: z1(seq_len),
            mean2: z1(seq_len),
            q: z(seq_len, q_dim),
            k_exp: z(seq_len, q_dim),
            v_exp: z(seq_len, q_dim),
            scores: z(config.n_heads * seq_len, seq_len),
            attn: z(seq_len, q_dim),
            gate_pre_act: z(seq_len, ff),
            up: z(seq_len, ff),
            hidden: z(seq_len, ff),
        }
    }

    fn size_bytes(&self) -> usize {
        [&self.resid, &self.norm1_out, &self.rstd1, &self.mean1, &self.norm2_out,
         &self.rstd2, &self.mean2, &self.q, &self.k_exp, &self.v_exp, &self.scores,
         &self.attn, &self.gate_pre_act, &self.up, &self.hidden]
            .iter().map(|t| t.size_bytes()).sum()
    }
}

/// Where a block's activations live.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BufMode {
    /// Inference/eval: everything in the shared scratch (nothing kept).
    Eval,
    /// Training, activation checkpointing: only the block input is kept per
    /// layer; the block is recomputed in backward into the shared scratch
    /// (with distinct norm1/norm2 buffers).
    Recompute,
    /// Training, stored activations: every buffer the backward needs is
    /// kept per layer (no recompute).
    Stored,
}

/// The buffers one block reads/writes (besides the shared `x`, `k_buf`,
/// `v_buf`, `mlp_gate`).
struct BlockBufs<'a> {
    x_in: &'a Tensor,
    resid: &'a Tensor,
    norm1: &'a Tensor,
    rstd1: &'a Tensor,
    mean1: &'a Tensor,
    norm2: &'a Tensor,
    rstd2: &'a Tensor,
    mean2: &'a Tensor,
    q: &'a Tensor,
    k_exp: &'a Tensor,
    v_exp: &'a Tensor,
    scores: &'a Tensor,
    attn: &'a Tensor,
    gate_pre_act: &'a Tensor,
    up: &'a Tensor,
    hidden: &'a Tensor,
}

impl BrasaScratch {
    /// Buffers of block `i` for a given storage mode.
    fn block_bufs(&self, i: usize, mode: BufMode) -> BlockBufs<'_> {
        match mode {
            BufMode::Eval | BufMode::Recompute => {
                let rec = mode == BufMode::Recompute;
                BlockBufs {
                    x_in: if rec { &self.block_inputs[i] } else { &self.residual },
                    resid: &self.residual,
                    norm1: if rec { &self.norm1_out } else { &self.norm_out },
                    rstd1: if rec { &self.rstd1 } else { &self.norm_rstd },
                    mean1: if rec { &self.mean1 } else { &self.norm_mean },
                    norm2: &self.norm_out,
                    rstd2: &self.norm_rstd,
                    mean2: &self.norm_mean,
                    q: &self.q_buf,
                    k_exp: &self.k_exp,
                    v_exp: &self.v_exp,
                    scores: &self.attn_scores,
                    attn: &self.attn_buf,
                    gate_pre_act: &self.mlp_gate_pre_act,
                    up: &self.mlp_up,
                    hidden: &self.mlp_hidden,
                }
            }
            BufMode::Stored => {
                let a = &self.layer_acts.as_ref().expect("layer activations not allocated")[i];
                BlockBufs {
                    x_in: &self.block_inputs[i],
                    resid: &a.resid,
                    norm1: &a.norm1_out,
                    rstd1: &a.rstd1,
                    mean1: &a.mean1,
                    norm2: &a.norm2_out,
                    rstd2: &a.rstd2,
                    mean2: &a.mean2,
                    q: &a.q,
                    k_exp: &a.k_exp,
                    v_exp: &a.v_exp,
                    scores: &a.scores,
                    attn: &a.attn,
                    gate_pre_act: &a.gate_pre_act,
                    up: &a.up,
                    hidden: &a.hidden,
                }
            }
        }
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
    /// Byte-addressed memories (`None` = plain BRASA).
    pub memory: Option<crate::memory::Memory>,
    /// Architecture pieces (`None` = plain BRASA).
    pub arch: Option<crate::arch::Arch>,
    /// Contiguous storage of every parameter (weights, grads, Adam moments).
    pub(crate) arena: crate::batched::ParamArena,
    /// Buffers of the whole-batch step (allocated by `ensure_batch`).
    pub(crate) batch: Option<crate::batched::BatchState>,
    /// Format of the matrix products of the whole-batch step (set before `ensure_batch`).
    pub precision: crate::precision::Precision,
    /// Run bf16 attention on the matrix cores where the build has them (default:
    /// yes, unless `IARA_NO_MFMA` is set; same formulas, other rounding).
    pub matrix_cores: bool,
    /// fp16 runs: attention scores from Q, K, V and dO rounded to fp16 and
    /// dotted two at a time (`flash_half_*`, head width 64, no matrix cores;
    /// weighted sums stay F32). Off by default: it changes the rounding.
    pub half_scores: bool,
    /// Run the F32 attention column backward in two launches (dV, then dK) where
    /// that avoids register spills (head width 64, 32-lane waves, shared KV
    /// heads). Same arithmetic, same bits (GPU test `col_split_matches_joint`).
    /// Default: yes, unless `IARA_NO_COL_SPLIT` is set.
    pub col_split: bool,
    /// Parts per matrix product of the whole-batch step (set before `ensure_batch`).
    pub gemm_plan: crate::gemm_plan::GemmPlan,
    /// Opt-in training kernels (`--fast-train-kernels`): RMSNorm backward with the
    /// column sums in registers and AdamW with 16-byte accesses. Off by default, so
    /// the default step launches the same kernels as before they were written. They
    /// gave the same bits in `gpu_fast_kernels` on gfx1030 / ROCm 7.2.1, but the
    /// whole-step equality is a property of the toolchain, checked per card.
    pub fast_train_kernels: bool,
    /// Counter of weight writes (optimizer steps, loads, initialisation): readers
    /// that keep derived copies of the weights (the fp16 copies of
    /// `cache::CachedGenerator`) refresh them when it changes.
    weights_version: std::sync::atomic::AtomicU64,
    /// Input of the last whole-batch forward (read by its backward).
    pub(crate) last_batch: Option<crate::batched::BatchInput>,
    /// Whether that forward weighted its samples.
    pub(crate) last_weighted: bool,
    /// Pre-allocated GPU scratch buffers (lazily initialized).
    scratch: Option<BrasaScratch>,
    /// RoPE cosine cache on GPU: `[max_seq_len, d_head/2]`.
    pub(crate) rope_cos_dev: GpuPtr,
    /// RoPE sine cache on GPU: `[max_seq_len, d_head/2]`.
    pub(crate) rope_sin_dev: GpuPtr,
    /// Frozen liquid gates: constant logits `[S]` (null = trained gates).
    pub(crate) liquid_const_dev: GpuPtr,
    /// Target token IDs on GPU: `[seq_len]` i32.
    target_ids_dev: GpuPtr,
    /// Size of the allocated target ID buffer.
    target_ids_cap: usize,
    /// Adam step counter on GPU: `[1]` f32.
    pub(crate) adam_step_dev: GpuPtr,
    /// Scalar loss accumulator on GPU: `[1]` f32 (used inside forward_loss_gpu_dev).
    loss_scalar_dev: GpuPtr,
    /// Batch loss accumulator on GPU: `[1]` f32 (used by trainer to avoid per-sample D2H).
    loss_accum_dev: GpuPtr,
    /// Sequence length from the last forward pass (for backward).
    last_seq_len: usize,
    /// When true (default), the training forward saves the activations the
    /// backward needs (embedding output, block inputs). Turned off for eval.
    grad_enabled: bool,
    /// Training memory mode: false (default) keeps every block activation
    /// (no recompute, ~50 MB/layer at medium); true keeps only block inputs
    /// and recomputes each block in backward (activation checkpointing).
    pub(crate) recompute_blocks: bool,
    /// Storage mode of the most recent forward (read by backward).
    last_mode: BufMode,
    /// Device pointer to the input bytes of the last forward (embedding backward).
    last_input_dev: GpuPtr,
    /// Model-owned input/target byte buffers for the host-input convenience
    /// path (`forward_loss_gpu`), so the input stays valid for backward.
    host_input_dev: GpuPtr,
    host_target_dev: GpuPtr,
    host_io_cap: usize,
    /// Gradient clipping: device table of grad pointers / lengths, partial
    /// sums, and `[norm, scale]` output. Built once on first use.
    clip_ptrs_dev: GpuPtr,
    clip_lens_dev: GpuPtr,
    clip_partial_dev: GpuPtr,
    clip_out_dev: GpuPtr,
    clip_n: usize,
}

/// Every trainable parameter in `BrasaModel::params()` order.
fn collect_params_mut<'a>(
    embed: &'a mut ByteEmbed,
    conv: &'a mut ConvNgram,
    blocks: &'a mut [TransformerBlock],
    final_norm: &'a mut RmsNorm,
    head: &'a mut Linear,
    memory: &'a mut Option<crate::memory::Memory>,
    arch: &'a mut Option<crate::arch::Arch>,
) -> Vec<&'a mut Param> {
    let mut p = Vec::new();
    p.extend(embed.params_mut());
    p.extend(conv.params_mut());
    for block in blocks {
        p.extend(block.norm1.params_mut());
        p.extend(block.attention.params_mut());
        p.extend(block.norm2.params_mut());
        p.extend(block.mlp.params_mut());
    }
    p.extend(final_norm.params_mut());
    p.extend(head.params_mut());
    if let Some(m) = memory { p.extend(m.params_mut()); }
    if let Some(a) = arch { p.extend(a.params_mut()); }
    p
}

/// Number of blocks for the multi-tensor gradient-norm reduction (fixed, so
/// the summation order is deterministic).
const CLIP_BLOCKS: u32 = 256;

impl BrasaModel {
    /// Create a new BRASA F0 model from configuration.
    ///
    /// All parameters are zero-initialized. Use `init_weights()` or
    /// load from checkpoint before training.
    pub fn new(config: BrasaConfig) -> Self {
        Self::with_memory(config, Default::default())
    }

    /// Same as [`new`](Self::new) with byte-addressed memories (whole-batch step only).
    pub fn with_memory(config: BrasaConfig, memory: crate::memory::MemoryConfig) -> Self {
        let dtype = DType::F32;

        let mut embed = ByteEmbed::new(&config);
        let mut conv = ConvNgram::new(&config);

        let mut blocks: Vec<TransformerBlock> = (0..config.n_layers)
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
        // Liquid layers take the place (and the exact parameter count) of the
        // attention: q|k|v hold z|g|a, see `BrasaConfig::liquid_dim`.
        for (i, block) in blocks.iter_mut().enumerate().filter(|(i, _)| config.is_liquid(*i)) {
            let (d, s) = (config.d_model, config.liquid_dim());
            let lin = |n: &str, i_f: usize, o_f: usize| Linear::new(&format!("brasa.layer.{i}.liquid.{n}"), i_f, o_f, false, dtype);
            let at = &mut block.attention;
            let before: usize = at.params().iter().map(|p| p.len()).sum();
            at.q_proj = lin("z_proj", d, s);
            at.k_proj = lin("g_proj", d, s);
            at.v_proj = lin("a_proj", d, s);
            at.out_proj = lin("out_proj", s, d);
            let after: usize = at.params().iter().map(|p| p.len()).sum();
            assert_eq!(before, after, "liquid layer {i}: {after} parameters, the attention has {before}");
        }

        let mut final_norm = RmsNorm::new(
            "brasa.final_norm",
            config.d_model,
            config.norm_eps,
            dtype,
        );

        let mut head = Linear::new(
            "brasa.head",
            config.d_model,
            BrasaConfig::VOCAB_SIZE, // 256
            false, // no bias
            dtype,
        );

        let mut memory = crate::memory::Memory::new(&config, memory);
        let mut arch = crate::arch::Arch::new(&config);

        // Contiguous parameter storage, in `params()` order.
        let arena = crate::batched::ParamArena::relocate(collect_params_mut(
            &mut embed, &mut conv, &mut blocks, &mut final_norm, &mut head, &mut memory, &mut arch,
        ));

        let model = Self {
            config,
            arena,
            memory,
            arch,
            batch: None,
            last_batch: None,
            last_weighted: false,
            precision: Default::default(),
            matrix_cores: std::env::var_os("IARA_NO_MFMA").is_none(),
            half_scores: false,
            col_split: std::env::var_os("IARA_NO_COL_SPLIT").is_none(),
            gemm_plan: crate::gemm_plan::GemmPlan::built_in(),
            fast_train_kernels: false,
            weights_version: std::sync::atomic::AtomicU64::new(0),
            embed,
            conv,
            blocks,
            final_norm,
            head,
            scratch: None,
            rope_cos_dev: GpuPtr::null(),
            rope_sin_dev: GpuPtr::null(),
            liquid_const_dev: GpuPtr::null(),
            target_ids_dev: GpuPtr::null(),
            target_ids_cap: 0,
            adam_step_dev: GpuPtr::null(),
            loss_scalar_dev: GpuPtr::null(),
            loss_accum_dev: GpuPtr::null(),
            last_seq_len: 0,
            grad_enabled: true,
            recompute_blocks: false,
            last_mode: BufMode::Eval,
            last_input_dev: GpuPtr::null(),
            host_input_dev: GpuPtr::null(),
            host_target_dev: GpuPtr::null(),
            host_io_cap: 0,
            clip_ptrs_dev: GpuPtr::null(),
            clip_lens_dev: GpuPtr::null(),
            clip_partial_dev: GpuPtr::null(),
            clip_out_dev: GpuPtr::null(),
            clip_n: 0,
        };
        model.check_arena();
        model
    }

    /// Enable/disable saving of backward activations in the training forward
    /// (`forward_loss_gpu_dev[_accum]`). Disable for held-out evaluation.
    pub fn set_grad_enabled(&mut self, enabled: bool) {
        self.grad_enabled = enabled;
    }

    /// Choose the training memory mode: `false` (default) stores every block
    /// activation (fastest backward); `true` stores only block inputs and
    /// recomputes each block in backward (less VRAM, ~one extra forward).
    /// Both give the same gradients up to float rounding.
    pub fn set_recompute_blocks(&mut self, recompute: bool) {
        self.recompute_blocks = recompute;
    }

    /// Total number of trainable parameters.
    pub fn n_params(&self) -> usize {
        if self.arch.is_some() { return self.params().iter().map(|p| p.len()).sum(); }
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
        if let Some(m) = &self.memory { p.extend(m.params()); }
        if let Some(a) = &self.arch { p.extend(a.params()); }

        p
    }

    /// Initialize RoPE cos/sin caches and upload to GPU.
    ///
    /// Must be called before `forward_gpu`.
    /// `rope_base` is the RoPE frequency base (10000 for LLaMA-style).
    pub fn init_rope_cache(&mut self, rope_base: f32, gpu: &mut GpuContext) {
        let d_head = self.config.d_model / self.config.n_heads;
        iara_contract::contract!(d_head.is_multiple_of(2) && d_head > 0, "RoPE needs an even head width, got {d_head}");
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

    /// Allocate what [`forward_gpu`](Self::forward_gpu) needs for inputs of up
    /// to `seq_len` bytes, so that no later call allocates or frees.
    pub fn reserve_forward(&mut self, seq_len: usize, gpu: &mut GpuContext) {
        if self.scratch.as_ref().is_none_or(|s| s.seq_len < seq_len) {
            self.scratch = Some(BrasaScratch::alloc(&self.config, seq_len));
        }
        self.reserve_host_io(seq_len, gpu);
    }

    /// Grow the device buffers that receive host input and target bytes.
    fn reserve_host_io(&mut self, seq_len: usize, gpu: &mut GpuContext) {
        if seq_len <= self.host_io_cap {
            return;
        }
        if !self.host_input_dev.is_null() {
            // SAFETY: allocated below by an earlier call, replaced right after.
            unsafe {
                gpu.free(self.host_input_dev).expect("free input_dev");
                gpu.free(self.host_target_dev).expect("free target_dev");
            }
        }
        self.host_input_dev = gpu.alloc_bytes(seq_len).expect("alloc input_dev");
        self.host_target_dev = gpu.alloc_bytes(seq_len).expect("alloc target_dev");
        self.host_io_cap = seq_len;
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
    /// Buffers grow to the longest input seen. A caller whose input grows step
    /// by step reserves the final length first
    /// ([`reserve_forward`](Self::reserve_forward)).
    pub fn forward_gpu(
        &mut self,
        input_bytes: &[u8],
        gpu: &mut GpuContext,
    ) -> Vec<f32> {
        assert!(self.arch.is_none(), "architecture pieces run on the whole-batch path only");
        let seq_len = input_bytes.len();
        self.reserve_forward(seq_len, gpu);
        unsafe { gpu.copy_h2d_bytes(input_bytes, self.host_input_dev).expect("H2D input"); }
        let scratch = self.scratch.as_ref().unwrap();

        // ── 1. ByteEmbed: bytes -> d_model hidden state ─────────────
        self.embed.forward_gpu_dev(self.host_input_dev, scratch.embed_out.view(), seq_len, gpu);

        // ── 2. ConvNgram: local byte patterns (embed_out -> x) ──────
        self.conv.forward_gpu(
            scratch.embed_out.view(),
            &scratch.conv_scratches,
            scratch.conv_concat.view(),
            scratch.x.view(),
            seq_len,
            gpu,
        );

        // ── 3. Transformer block stack (no activation saving) ───────
        for block_idx in 0..self.blocks.len() {
            self.forward_block(block_idx, seq_len, BufMode::Eval, gpu);
        }
        let scratch = self.scratch.as_ref().unwrap();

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
        collect_params_mut(&mut self.embed, &mut self.conv, &mut self.blocks, &mut self.final_norm, &mut self.head, &mut self.memory, &mut self.arch)
    }

    /// Initialize all weights with Kaiming uniform (or ones for norm).
    ///
    /// Uses a simple xoshiro256++ RNG seeded with `seed`.
    pub fn init_weights(&mut self, seed: u64, gpu: &mut GpuContext) {
        self.weights_changed();
        let mem_cfg = self.memory.as_ref().map(|m| m.cfg);
        let cfg = self.config.clone();
        let mut rng = SimpleRng::new(seed);
        let s = self.config.liquid_dim();
        let gate_random = self.config.liquid_gate_random;
        let liquid_bias: Vec<f32> = (0..s).map(|c| self.config.liquid_bias(c)).collect();
        if self.config.liquid_layers != 0 && self.config.liquid_frozen && self.liquid_const_dev.is_null() {
            self.liquid_const_dev = gpu.alloc_f32(s).expect("alloc liquid constants");
            unsafe { gpu.copy_h2d(&liquid_bias, self.liquid_const_dev).expect("H2D liquid constants"); }
        }

        for p in self.params_mut() {
            let name = p.name().to_string();
            let shape = p.shape().to_vec();
            let n: usize = shape.iter().product();
            if let Some(c) = mem_cfg.and_then(|c| crate::memory::Memory::constant_init(&c, &name)) {
                unsafe { gpu.copy_h2d(&vec![c; n], GpuPtr(p.weight().ptr() as *mut c_void)).expect("init memory parameter"); }
                continue;
            }

            if let Some(w) = crate::arch::Arch::init(&cfg, &name, n, &mut rng) {
                unsafe { gpu.copy_h2d(&w, GpuPtr(p.weight().ptr() as *mut c_void)).expect("init piece"); }
                continue;
            }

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
                let mut data: Vec<f32> = (0..n).map(|_| rng.uniform(-bound, bound)).collect();
                if name.ends_with("liquid.a_proj.weight") {
                    // The gate starts as a constant per channel: only the bias
                    // (column 0). The draws above keep every other parameter
                    // equal to the attention model of the same seed.
                    let d = shape[1];
                    if !gate_random { data.fill(0.0); }
                    for (row, b) in data.chunks_exact_mut(d).zip(&liquid_bias) { row[0] = *b; }
                }
                unsafe {
                    gpu.copy_h2d(
                        &data,
                        GpuPtr(p.weight().ptr() as *mut c_void),
                    ).expect("init weights");
                }
            }
        }
    }

    /// Load every weight found in a checkpoint (parameters and address
    /// tables). Returns the names of the tensors that the file does not have.
    ///
    /// A file with a tensor this model does not have, or with another type or
    /// shape, is refused before anything is loaded.
    pub fn load_weights(&mut self, path: &std::path::Path, gpu: &mut GpuContext) -> Result<Vec<String>, String> {
        let ckpt = iara_ckpt::SafetensorsFile::open(path).map_err(|e| format!("cannot open checkpoint: {e}"))?;
        let dev = |t: &Tensor| GpuPtr(t.ptr() as *mut c_void);
        let mut dst: Vec<(&str, &[usize], GpuPtr, usize)> = self.params().into_iter()
            .map(|p| (p.name(), p.shape(), dev(p.weight()), crate::resume::stored_len(p.shape()))).collect();
        if let Some(m) = &self.memory {
            if let Some(t) = &m.tables {
                dst.push((crate::memory::TABLE_NAME, t.table.shape(), dev(&t.table), t.table.len()));
                if m.cfg.keys_checked { dst.push((crate::memory::OWNER_NAME, t.owner.shape(), dev(&t.owner), t.owner.len())); }
            }
        }
        let model: Vec<(&str, &[usize])> = dst.iter().map(|d| (d.0, d.1)).collect();
        let missing = check_checkpoint(&model, &ckpt)?;
        for (name, _, ptr, len) in dst {
            let Ok(raw) = ckpt.tensor_data(name) else { continue };
            if raw.len() != len * 4 { return Err(format!("{name}: {} bytes in the file, {} expected", raw.len(), len * 4)); }
            if raw.is_empty() { continue; } // zero-element parameter: nothing to copy
            // SAFETY: an F32 tensor of `len` elements, checked above.
            // A load that fails half way has still written: count it before any `?`.
            self.weights_changed();
            unsafe { gpu.copy_h2d_bytes(raw, ptr).map_err(|e| format!("H2D {name}: {e}"))?; }
        }
        Ok(missing)
    }

    /// Count a write of the weights. Every optimizer step and load of this crate
    /// calls it; code that writes the weights some other way must call it too.
    pub fn weights_changed(&self) { self.weights_version.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }

    /// Number of weight writes so far (see [`weights_changed`](Self::weights_changed)).
    pub fn weights_version(&self) -> u64 { self.weights_version.load(std::sync::atomic::Ordering::Relaxed) }

    /// Get (or lazily allocate) the batch loss accumulator on GPU.
    pub fn loss_accum_dev(&mut self, gpu: &mut GpuContext) -> GpuPtr {
        if self.loss_accum_dev.is_null() {
            self.loss_accum_dev = gpu.alloc_f32(1)
                .expect("alloc loss_accum");
        }
        self.loss_accum_dev
    }

    /// Initialize the Adam step counter on GPU.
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
    /// Returns the mean loss. Host convenience wrapper — copies bytes into
    /// model-owned device buffers (kept valid for `backward_gpu`) then
    /// delegates to `forward_loss_gpu_dev`.
    pub fn forward_loss_gpu(
        &mut self,
        input_bytes: &[u8],
        target_bytes: &[u8],
        gpu: &mut GpuContext,
    ) -> f64 {
        let seq_len = input_bytes.len();
        self.reserve_host_io(seq_len, gpu);
        unsafe {
            gpu.copy_h2d_bytes(input_bytes, self.host_input_dev).expect("H2D input");
            gpu.copy_h2d_bytes(target_bytes, self.host_target_dev).expect("H2D target");
        }
        let (i, t) = (self.host_input_dev, self.host_target_dev);
        self.forward_loss_gpu_dev(i, t, seq_len, gpu)
    }

    /// One transformer block forward: reads the shared `x`, leaves the block
    /// output in `x`, and writes this block's activations into the buffers
    /// selected by `mode` (see [`BufMode`]).
    fn forward_block(&self, block_idx: usize, seq_len: usize, mode: BufMode, gpu: &mut GpuContext) {
        assert!(self.arch.is_none(), "architecture pieces run on the whole-batch path only");
        assert!(!self.config.is_liquid(block_idx), "liquid layers run on the whole-batch path only");
        let d = self.config.d_model;
        let n = seq_len; // batch=1
        let batch = 1usize;
        let scratch = self.scratch.as_ref().unwrap();
        let b = scratch.block_bufs(block_idx, mode);
        let p = |t: &Tensor| GpuPtr(t.ptr() as *mut c_void);
        let x_ptr = p(&scratch.x);

        // norm1 + save block input: fused into 1 launch (was 2)
        match &self.blocks[block_idx].norm1 {
            NormLayer::RMS(rms) => unsafe {
                gpu.fused_rmsnorm_residual(
                    x_ptr, p(b.norm1), p(b.x_in),
                    rms.weight_ptr(), p(b.rstd1),
                    n, d, rms.eps,
                ).expect("fused norm1+residual");
            },
            NormLayer::LN(ln) => {
                ln.forward(gpu, rv(&scratch.x, n), rv(&b.norm1, n), rv(&b.mean1, n), rv(&b.rstd1, n));
                unsafe {
                    gpu.copy_d2d(x_ptr, p(b.x_in), n * d * size_of::<f32>())
                        .expect("D2D residual save");
                }
            },
        }

        self.blocks[block_idx].attention.forward(
            rv(&b.norm1, n),
            rv(&b.q, n),
            rv(&scratch.k_buf, n),
            rv(&scratch.v_buf, n),
            rv(&b.k_exp, n),
            rv(&b.v_exp, n),
            rv(&b.attn, n),
            b.scores.view(),
            rv(&scratch.x, n),
            batch, seq_len,
            self.rope_cos_dev, self.rope_sin_dev,
            gpu,
        );

        // post-attn: add + norm2 + save residual: fused into 1 launch (was 3)
        match &self.blocks[block_idx].norm2 {
            NormLayer::RMS(rms) => unsafe {
                gpu.fused_residual_add_rmsnorm(
                    x_ptr, p(b.x_in), p(b.resid),
                    p(b.norm2), rms.weight_ptr(), p(b.rstd2),
                    n, d, rms.eps,
                ).expect("fused add+norm2+residual");
            },
            NormLayer::LN(ln) => {
                unsafe {
                    gpu.add_f32(x_ptr, p(b.x_in), x_ptr, n * d)
                        .expect("residual add post-attn");
                }
                ln.forward(gpu, rv(&scratch.x, n), rv(&b.norm2, n), rv(&b.mean2, n), rv(&b.rstd2, n));
                unsafe {
                    gpu.copy_d2d(x_ptr, p(b.resid), n * d * size_of::<f32>())
                        .expect("D2D residual save mlp");
                }
            },
        }

        match &self.blocks[block_idx].mlp {
            MlpBlock::Standard(mlp) => {
                mlp.forward(
                    gpu, rv(&b.norm2, n),
                    rv(&b.hidden, n),
                    rv(&b.gate_pre_act, n),
                    rv(&scratch.x, n),
                );
            }
            MlpBlock::Swiglu(mlp) => {
                mlp.forward(
                    gpu, rv(&b.norm2, n),
                    rv(&scratch.mlp_gate, n), rv(&b.up, n),
                    rv(&b.hidden, n),
                    rv(&b.gate_pre_act, n),
                    rv(&scratch.x, n),
                );
            }
        }

        unsafe {
            gpu.add_f32(x_ptr, p(b.resid), x_ptr, n * d)
                .expect("residual add post-mlp");
        }
    }

    /// Storage mode of the training/eval forward.
    fn train_mode(&self) -> BufMode {
        if !self.grad_enabled {
            BufMode::Eval
        } else if self.recompute_blocks {
            BufMode::Recompute
        } else {
            BufMode::Stored
        }
    }

    /// Training/eval forward from device bytes to logits (in scratch).
    ///
    /// When `grad_enabled`, keeps what `backward_gpu` needs: the input
    /// pointer, the embedding output (`embed_out`, always written because the
    /// conv reads it), every block input and (unless `recompute_blocks`)
    /// every block's activations.
    fn forward_trunk_dev(&mut self, input_dev: GpuPtr, seq_len: usize, gpu: &mut GpuContext) {
        self.last_seq_len = seq_len;
        // Every row tensor is viewed with its first n rows: the scratch keeps the capacity of the longest sequence
        // seen, and a full view would run (and, in backward, back-propagate) stale rows of an earlier longer one.
        let n = seq_len;
        self.last_input_dev = input_dev;

        let need_alloc = match &self.scratch {
            Some(s) => s.seq_len < seq_len,
            None => true,
        };
        if need_alloc {
            self.scratch = Some(BrasaScratch::alloc(&self.config, seq_len));
        }
        let mode = self.train_mode();
        self.last_mode = mode;
        if mode == BufMode::Stored {
            // One-time allocation (first training forward), never in steady state.
            let s = self.scratch.as_mut().unwrap();
            if s.layer_acts.is_none() {
                let cap = s.seq_len;
                s.layer_acts = Some((0..self.config.n_layers)
                    .map(|_| LayerActs::alloc(&self.config, cap))
                    .collect());
            }
        }

        {
            let scratch = self.scratch.as_ref().unwrap();
            // ── 1. ByteEmbed (fully GPU — uses fused kernel) ────────
            self.embed.forward_gpu_dev(input_dev, rv(&scratch.embed_out, n), seq_len, gpu);
            // ── 2. ConvNgram: embed_out -> x ────────────────────────
            self.conv.forward_gpu(
                rv(&scratch.embed_out, n),
                &scratch.conv_scratches,
                rv(&scratch.conv_concat, n),
                rv(&scratch.x, n),
                seq_len,
                gpu,
            );
        }

        // ── 3. Transformer blocks ───────────────────────────────────
        for block_idx in 0..self.blocks.len() {
            self.forward_block(block_idx, seq_len, mode, gpu);
        }

        // ── 4. Final norm + 5. Output head ──────────────────────────
        let scratch = self.scratch.as_ref().unwrap();
        self.final_norm.forward(
            gpu, rv(&scratch.x, n), rv(&scratch.norm_out, n),
            rv(&scratch.norm_rstd, n),
        );
        self.head.forward(gpu, rv(&scratch.norm_out, n), rv(&scratch.logits, n));
    }

    /// Cross-entropy (+ d_logits) of the logits in scratch against
    /// `target_dev`, and the per-token loss sum into `loss_scalar_dev`.
    fn loss_from_logits(&mut self, target_dev: GpuPtr, seq_len: usize, gpu: &mut GpuContext) {
        let n = seq_len;
        let v = BrasaConfig::VOCAB_SIZE;
        if self.target_ids_cap < seq_len {
            if !self.target_ids_dev.is_null() {
                unsafe { gpu.free(self.target_ids_dev).ok(); }
            }
            self.target_ids_dev = gpu.alloc_i32(seq_len)
                .expect("alloc target_ids");
            self.target_ids_cap = seq_len;
        }
        if self.loss_scalar_dev.is_null() {
            self.loss_scalar_dev = gpu.alloc_f32(1)
                .expect("alloc loss_scalar");
        }
        let scratch = self.scratch.as_ref().unwrap();
        let logits_ptr = GpuPtr(scratch.logits.ptr() as *mut c_void);
        let loss_ptr = GpuPtr(scratch.loss_buf.ptr() as *mut c_void);
        let d_logits_ptr = GpuPtr(scratch.d_logits.ptr() as *mut c_void);
        let scale = 1.0 / n as f32;
        unsafe {
            gpu.u8_to_i32(target_dev, self.target_ids_dev, seq_len)
                .expect("u8_to_i32 target conversion on GPU");
            gpu.cross_entropy_fwd(
                logits_ptr, self.target_ids_dev, loss_ptr, d_logits_ptr,
                n, v, scale,
            ).expect("cross_entropy_fwd");
            gpu.reduce_sum_f32(loss_ptr, self.loss_scalar_dev, n)
                .expect("reduce_sum loss");
        }
    }

    /// Forward + loss with data already on GPU.
    ///
    /// `input_dev` and `target_dev` are GPU pointers to u8 byte arrays of length `seq_len`.
    /// `input_dev` must stay valid until `backward_gpu`. One scalar D2H.
    pub fn forward_loss_gpu_dev(
        &mut self,
        input_dev: GpuPtr,
        target_dev: GpuPtr,
        seq_len: usize,
        gpu: &mut GpuContext,
    ) -> f64 {
        self.forward_trunk_dev(input_dev, seq_len, gpu);
        self.loss_from_logits(target_dev, seq_len, gpu);
        let mut loss_scalar = [0.0f32; 1];
        unsafe {
            gpu.copy_d2h(self.loss_scalar_dev, &mut loss_scalar)
                .expect("D2H loss scalar");
        }
        loss_scalar[0] as f64 / seq_len as f64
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
        self.forward_trunk_dev(input_dev, seq_len, gpu);
        self.loss_from_logits(target_dev, seq_len, gpu);
        unsafe {
            // accum += (per-token loss sum) / n = per-sample mean loss.
            gpu.axpy_f32(self.loss_scalar_dev, accum_dev, 1.0 / seq_len as f32, 1)
                .expect("accumulate loss on GPU");
        }
    }
    /// Read the last per-sample loss from GPU (1 D2H of 4 bytes).
    /// Returns the MEAN loss per token for the most recent forward pass.
    pub fn last_sample_loss(&self, gpu: &mut GpuContext) -> f32 {
        if self.loss_scalar_dev.is_null() {
            return 0.0;
        }
        let mut buf = [0.0f32; 1];
        unsafe {
            gpu.copy_d2h(self.loss_scalar_dev, &mut buf).expect("D2H loss scalar");
        }
        buf[0] / self.last_seq_len.max(1) as f32
    }

    /// Device pointer to the per-token loss SUM of the most recent forward
    /// (1 f32, written by `forward_loss_gpu_dev[_accum]`). Divide by the
    /// sequence length for the mean. Null before the first forward.
    pub fn last_loss_sum_dev(&self) -> GpuPtr {
        self.loss_scalar_dev
    }

    /// Multiply the backward seed (`d_logits` of the most recent forward) by
    /// the device scalar `w_dev[0]`. Because the backward pass is linear in
    /// `d_logits`, this scales exactly this sample's gradient contribution
    /// and nothing already accumulated. One kernel launch, no D2H.
    pub fn scale_backward_seed(&mut self, w_dev: GpuPtr, gpu: &mut GpuContext) {
        let n = self.last_seq_len * BrasaConfig::VOCAB_SIZE;
        let scratch = self.scratch.as_ref().expect("scale_backward_seed before forward");
        let d_logits_ptr = GpuPtr(scratch.d_logits.ptr() as *mut c_void);
        unsafe {
            gpu.scale_by_dev_scalar(d_logits_ptr, w_dev, n)
                .expect("scale backward seed");
        }
    }

    /// Run the backward pass through all layers.
    ///
    /// Must be called after `forward_loss_gpu[_dev[_accum]]` with grad
    /// enabled. Gradients ACCUMULATE into every parameter's grad buffer.
    ///
    /// Gradient flow: d_logits -> head -> final_norm -> blocks (rev, each
    /// read from stored per-layer activations, or recomputed from the saved
    /// block input when `recompute_blocks`) -> conv gate -> 3 causal convs ->
    /// byte embedding (projection incl. bit rows, lookup table, positions).
    pub fn backward_gpu(&mut self, gpu: &mut GpuContext) {
        let d = self.config.d_model;
        let n = self.last_seq_len;
        let bytes = n * d * size_of::<f32>();
        let batch = 1usize;
        let seq_len = n;

        // ── 1. Cross-entropy backward is already in d_logits ────────
        // ── 2. Output head + final norm backward ────────────────────
        {
            let scratch = self.scratch.as_ref().unwrap();
            self.head.backward(
                gpu,
                rv(&scratch.norm_out, n),
                rv(&scratch.d_logits, n),
                Some(rv(&scratch.d_norm, n)),
            );
            self.final_norm.backward(
                gpu,
                rv(&scratch.d_norm, n),
                rv(&scratch.x, n),
                rv(&scratch.norm_rstd, n),
                rv(&scratch.dx, n),
            );
        }

        // ── 3. Transformer blocks (reversed) ────────────────────────
        let mode = self.last_mode;
        assert!(mode != BufMode::Eval, "backward_gpu after a forward with grad disabled");
        for i in (0..self.blocks.len()).rev() {
            if mode == BufMode::Recompute {
                // Activation checkpointing: restore the block input and
                // recompute the block into the shared scratch.
                let (x_ptr, saved_ptr) = {
                    let s = self.scratch.as_ref().unwrap();
                    (GpuPtr(s.x.ptr() as *mut c_void), GpuPtr(s.block_inputs[i].ptr() as *mut c_void))
                };
                unsafe { gpu.copy_d2d(saved_ptr, x_ptr, bytes).expect("restore block input"); }
                self.forward_block(i, seq_len, BufMode::Recompute, gpu);
            }

            let scratch = self.scratch.as_ref().unwrap();
            let b = scratch.block_bufs(i, mode);
            let dx_ptr = GpuPtr(scratch.dx.ptr() as *mut c_void);
            let d_res_ptr = GpuPtr(scratch.d_residual.ptr() as *mut c_void);

            unsafe { gpu.copy_d2d(dx_ptr, d_res_ptr, bytes).expect("D2D bwd mlp res"); }
            match &self.blocks[i].mlp {
                MlpBlock::Standard(mlp) => {
                    mlp.backward(
                        gpu,
                        rv(&b.norm2, n),
                        rv(&b.hidden, n),
                        rv(&b.gate_pre_act, n),
                        rv(&scratch.d_residual, n),
                        rv(&scratch.d_norm, n),
                        rv(&scratch.d_mlp_hidden, n),
                    );
                }
                MlpBlock::Swiglu(mlp) => {
                    mlp.backward(
                        gpu,
                        rv(&b.norm2, n),
                        rv(&b.gate_pre_act, n),
                        rv(&b.up, n),
                        rv(&b.hidden, n),
                        rv(&scratch.d_residual, n),
                        rv(&scratch.d_norm, n),
                        rv(&scratch.d_mlp_gate, n),
                        rv(&scratch.d_mlp_up, n),
                        rv(&scratch.d_mlp_hidden, n),
                    );
                }
            }

            // norm2 backward: its input is the post-attention hidden state.
            match &mut self.blocks[i].norm2 {
                NormLayer::RMS(rms) => rms.backward(
                    gpu, rv(&scratch.d_norm, n), rv(&b.resid, n),
                    rv(&b.rstd2, n), rv(&scratch.d_residual, n),
                ),
                NormLayer::LN(ln) => ln.backward(
                    gpu, rv(&scratch.d_norm, n), rv(&b.resid, n),
                    rv(&b.mean2, n), rv(&b.rstd2, n),
                    rv(&scratch.d_residual, n),
                ),
            }
            unsafe {
                gpu.add_f32(dx_ptr, d_res_ptr, dx_ptr, n * d).expect("add grad norm2");
                gpu.copy_d2d(dx_ptr, d_res_ptr, bytes).expect("D2D bwd attn res");
            }

            self.blocks[i].attention.backward_with_rope(
                rv(&b.norm1, n),
                rv(&b.q, n),
                rv(&b.k_exp, n),
                rv(&b.v_exp, n),
                b.scores.view(),
                rv(&b.attn, n),
                rv(&scratch.d_residual, n),
                rv(&scratch.d_norm, n),
                rv(&scratch.d_q, n),
                rv(&scratch.d_k_exp, n),
                rv(&scratch.d_v_exp, n),
                rv(&scratch.d_attn, n),
                scratch.d_scores.view(),
                rv(&scratch.k_buf, n),   // scratch for dk_reduced (GQA)
                rv(&scratch.v_buf, n),   // scratch for dv_reduced (GQA)
                batch, seq_len,
                Some((self.rope_cos_dev, self.rope_sin_dev)),
                gpu,
            );

            // norm1 backward: its input is the block input.
            match &mut self.blocks[i].norm1 {
                NormLayer::RMS(rms) => rms.backward(
                    gpu, rv(&scratch.d_norm, n), rv(&b.x_in, n),
                    rv(&b.rstd1, n), rv(&scratch.d_residual, n),
                ),
                NormLayer::LN(ln) => ln.backward(
                    gpu, rv(&scratch.d_norm, n), rv(&b.x_in, n),
                    rv(&b.mean1, n), rv(&b.rstd1, n),
                    rv(&scratch.d_residual, n),
                ),
            }
            unsafe {
                gpu.add_f32(dx_ptr, d_res_ptr, dx_ptr, n * d).expect("add grad norm1");
            }
        }

        // ── 4. Conv gate (Linear 3d -> d, with bias) ────────────────
        // dx now holds d(block 0 input) = d(conv front output).
        let scratch = self.scratch.as_ref().unwrap();
        self.conv.gate.backward(
            gpu,
            rv(&scratch.conv_concat, n),
            rv(&scratch.dx, n),
            Some(rv(&scratch.d_concat, n)),
        );

        // ── 5. Three causal convs (de-interleave fused into the kernels) ─
        assert_eq!(self.conv.convs.len(), 3, "conv backward requires exactly 3 conv kernels");
        let c = &self.conv.convs;
        let gp = |p: &Param| GpuPtr(p.grad().ptr() as *mut c_void);
        let wp = |p: &Param| GpuPtr(p.weight().ptr() as *mut c_void);
        let ks = [c[0].kernel_size, c[1].kernel_size, c[2].kernel_size];
        let d_concat = GpuPtr(scratch.d_concat.ptr() as *mut c_void);
        let embed_out = GpuPtr(scratch.embed_out.ptr() as *mut c_void);
        // d(embedding output) goes to d_residual (free after the blocks).
        let d_embed = GpuPtr(scratch.d_residual.ptr() as *mut c_void);
        unsafe {
            gpu.conv3_bwd_wb(
                d_concat, embed_out,
                [gp(&c[0].weight), gp(&c[1].weight), gp(&c[2].weight)],
                [gp(&c[0].bias), gp(&c[1].bias), gp(&c[2].bias)],
                n, d, ks,
            ).expect("conv3_bwd_wb");
            gpu.conv3_bwd_dx(
                d_concat,
                [wp(&c[0].weight), wp(&c[1].weight), wp(&c[2].weight)],
                d_embed, n, d, ks,
            ).expect("conv3_bwd_dx");
        }

        // ── 6. Byte embedding: projection (lookup + bit rows), positions,
        //       then a deterministic scatter-add into the 256-row table.
        let e = &self.embed;
        let d_raw = GpuPtr(scratch.raw_embed.ptr() as *mut c_void); // [n, raw_dim] >= [n, E]
        unsafe {
            gpu.byte_embed_bwd(
                self.last_input_dev,
                wp(&e.embed_table),
                wp(&e.proj.weight),
                d_embed,
                gp(&e.proj.weight),
                gp(&e.pos_embed),
                d_raw,
                n, e.byte_embed_dim, e.byte_embed_dim + BrasaConfig::BIT_FEATURES, d,
            ).expect("byte_embed_bwd");
            gpu.byte_embed_scatter(
                self.last_input_dev, d_raw, gp(&e.embed_table), n, e.byte_embed_dim,
            ).expect("byte_embed_scatter");
        }
    }

    /// Global-norm gradient clipping over ALL parameters, on the device.
    ///
    /// One multi-tensor sum-of-squares launch, one reduction launch
    /// (`[norm, scale]` into a device buffer) and one multi-tensor scale
    /// launch (skipped on the device when `scale == 1`). No D2H. The
    /// pointer table is uploaded once. `max_norm <= 0` = no-op (no launch).
    pub fn clip_grad_norm(&mut self, max_norm: f32, gpu: &mut GpuContext) {
        if max_norm <= 0.0 {
            return;
        }
        if self.clip_n == 0 {
            let mut ptrs: Vec<u8> = Vec::new();
            let mut lens: Vec<i32> = Vec::new();
            for p in self.params() {
                ptrs.extend_from_slice(&(p.grad().ptr() as usize as u64).to_le_bytes());
                lens.push(i32::try_from(p.len()).expect("param too large for clip table"));
            }
            let n = lens.len();
            self.clip_ptrs_dev = gpu.alloc_bytes(n * 8).expect("alloc clip ptrs");
            self.clip_lens_dev = gpu.alloc_i32(n).expect("alloc clip lens");
            self.clip_partial_dev = gpu.alloc_f32(CLIP_BLOCKS as usize).expect("alloc clip partial");
            self.clip_out_dev = gpu.alloc_f32(2).expect("alloc clip out");
            unsafe {
                gpu.copy_h2d_bytes(&ptrs, self.clip_ptrs_dev).expect("H2D clip ptrs");
                gpu.copy_h2d_i32(&lens, self.clip_lens_dev).expect("H2D clip lens");
                gpu.fill_f32(self.clip_out_dev, 0.0, 2).expect("zero clip out");
            }
            self.clip_n = n;
        }
        unsafe {
            gpu.multi_sumsq_partial(
                self.clip_ptrs_dev, self.clip_lens_dev, self.clip_n,
                self.clip_partial_dev, CLIP_BLOCKS,
            ).expect("multi_sumsq_partial");
            gpu.clip_scale(self.clip_partial_dev, self.clip_out_dev, CLIP_BLOCKS, max_norm)
                .expect("clip_scale");
            gpu.multi_scale_dev(
                self.clip_ptrs_dev, self.clip_lens_dev, self.clip_n,
                self.clip_out_dev, CLIP_BLOCKS * 4,
            ).expect("multi_scale_dev");
        }
    }

    /// Pre-clip global gradient norm of the last `clip_grad_norm` call
    /// (one 4-byte D2H; call it only on logging steps). `None` if clipping
    /// was never run.
    pub fn last_grad_norm(&self, gpu: &mut GpuContext) -> Option<f32> {
        if self.clip_out_dev.is_null() {
            return None;
        }
        let mut buf = [0.0f32; 1];
        unsafe { gpu.copy_d2h(self.clip_out_dev, &mut buf).expect("D2H grad norm"); }
        Some(buf[0])
    }

    /// AdamW optimizer step: updates all parameters using their gradients.
    ///
    /// Dispatches `adam_tick` + `adam_step` per parameter.
    pub fn adam_step(&mut self, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, gpu: &mut GpuContext) {
        let step_ptr = self.adam_step_dev;
        self.weights_changed();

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

    /// AdamW step where some parameters use a per-row freeze mask.
    ///
    /// `masks[k] = (weight_ptr, mask_ptr, fan_in)`: the parameter whose weight
    /// pointer equals `weight_ptr` is updated with `adam_step_rowmask`, which
    /// leaves rows with `mask == 0` bit-identical (no momentum, no weight
    /// decay). All other parameters use the plain `adam_step` kernel, so the
    /// math for unmasked parameters is identical to [`adam_step`](Self::adam_step).
    pub fn adam_step_masked(
        &mut self,
        lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32,
        masks: &[(GpuPtr, GpuPtr, usize)],
        gpu: &mut GpuContext,
    ) {
        let step_ptr = self.adam_step_dev;
        self.weights_changed();
        unsafe {
            gpu.adam_tick(step_ptr).expect("adam_tick");
        }
        for p in self.params_mut() {
            let n = p.len();
            let w_ptr = GpuPtr(p.weight().ptr() as *mut c_void);
            let g_ptr = GpuPtr(p.grad().ptr() as *mut c_void);
            let m_ptr = GpuPtr(p.m().ptr() as *mut c_void);
            let v_ptr = GpuPtr(p.v().ptr() as *mut c_void);
            let found = masks.iter().find(|(w, _, _)| *w == w_ptr);
            unsafe {
                match found {
                    Some(&(_, mask_ptr, fan_in)) => gpu.adam_step_rowmask(
                        w_ptr, g_ptr, m_ptr, v_ptr, step_ptr, mask_ptr,
                        n, fan_in, lr, beta1, beta2, eps, wd,
                    ).expect("adam_step_rowmask"),
                    None => gpu.adam_step(
                        w_ptr, g_ptr, m_ptr, v_ptr, step_ptr,
                        n, lr, beta1, beta2, eps, wd,
                    ).expect("adam_step"),
                }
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

        let liquid = if self.config.liquid_layers == 0 { String::new() } else {
            let on: Vec<String> = (0..self.config.n_layers).filter(|&i| self.config.is_liquid(i)).map(|i| i.to_string()).collect();
            format!("liquid layers {} | S={} | {} weights each | gate {}\n", on.join(","), self.config.liquid_dim(),
                4 * self.config.liquid_dim() * self.config.d_model, if self.config.liquid_frozen { "frozen" } else if self.config.liquid_gate_random { "trained, random start" } else { "trained" })
        };
        let pieces = if self.arch.is_none() { String::new() } else {
            format!("pieces: {:?} | parallel liquid S={} tau={:?} | {p} parameters\n", self.config.arch, self.config.parallel_dim(), self.config.liquid_tau)
        };
        format!(
            "{liquid}{pieces}BRASA F0: {} params | {} layers, d_model={}, n_heads={} (kv={}), d_ff={}\n\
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
        for p in [
            self.host_input_dev, self.host_target_dev,
            self.clip_ptrs_dev, self.clip_lens_dev, self.clip_partial_dev, self.clip_out_dev,
        ] {
            if !p.is_null() {
                unsafe { iara_hip::ffi::hipFree(p.0); }
            }
        }
        if !self.rope_cos_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.rope_cos_dev.0); }
        }
        if !self.rope_sin_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.rope_sin_dev.0); }
        }
        if !self.target_ids_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.target_ids_dev.0); }
        }
        if !self.liquid_const_dev.is_null() {
            unsafe { iara_hip::ffi::hipFree(self.liquid_const_dev.0); }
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

/// Compare the tensors of a checkpoint with the model's `(name, shape)` list.
/// Returns the model's tensors that the file lacks; any other difference is an
/// error.
fn check_checkpoint(model: &[(&str, &[usize])], ckpt: &iara_ckpt::SafetensorsFile) -> Result<Vec<String>, String> {
    let mut names = ckpt.tensor_names();
    names.sort();
    let unknown: Vec<&String> = names.iter().filter(|n| !model.iter().any(|(m, _)| m == n)).collect();
    if let Some(first) = unknown.first() {
        return Err(format!("the checkpoint has {} tensors that this configuration does not have (first: {first})", unknown.len()));
    }
    let mut missing = Vec::new();
    for &(name, shape) in model {
        let Ok(info) = ckpt.tensor_info(name) else { missing.push(name.to_string()); continue };
        if info.dtype != iara_ckpt::SfDType::F32 {
            return Err(format!("{name}: type {} in the checkpoint, F32 expected", info.dtype.as_str()));
        }
        // The byte projection is stored as [raw_dim, d_model] (the order its
        // kernel reads), but most checkpoints label it [d_model, raw_dim], as
        // the parameter does. Same bytes under both labels: accept both, for
        // this tensor only.
        let relabelled = name == "brasa.embed_proj.weight" && info.shape.iter().rev().eq(shape);
        if info.shape != shape && !relabelled {
            return Err(format!("{name}: shape {:?} in the checkpoint, {shape:?} expected", info.shape));
        }
    }
    Ok(missing)
}

// ── Simple RNG (xoshiro256++) ───────────────────────────────────────

/// Minimal xoshiro256++ RNG for weight initialization.
///
/// Good enough for Kaiming init; not cryptographic.
pub struct SimpleRng {
    s: [u64; 4],
}

impl SimpleRng {
    /// Seed the generator (SplitMix64 expansion).
    pub fn new(seed: u64) -> Self {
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

    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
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

    /// Uniform f64 in `[0, 1)`, in steps of 2^-53.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform f32 in `[lo, hi)`.
    pub(crate) fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
        lo + u * (hi - lo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `check_checkpoint` on a file with the given `(name, dtype, shape)` list.
    fn check(test: &str, tensors: &[(&str, &str, &[usize])]) -> Result<Vec<String>, String> {
        let mut at = 0;
        let entries: Vec<String> = tensors.iter().map(|(name, dtype, shape)| {
            let start = at;
            at += shape.iter().product::<usize>() * if *dtype == "F32" { 4 } else { 2 };
            format!("\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape:?},\"data_offsets\":[{start},{at}]}}")
        }).collect();
        let header = format!("{{{}}}", entries.join(","));
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.resize(file.len() + at, 0);
        let path = crate::test_scratch().join(format!("brasa-{test}-{}.safetensors", std::process::id()));
        std::fs::write(&path, file).unwrap();
        let ckpt = iara_ckpt::SafetensorsFile::open(&path);
        std::fs::remove_file(&path).unwrap();
        let model: [(&str, &[usize]); 2] = [("brasa.embed_proj.weight", &[16, 12]), ("brasa.layer.0.w", &[4, 6])];
        check_checkpoint(&model, &ckpt.unwrap())
    }

    const PROJ: (&str, &str, &[usize]) = ("brasa.embed_proj.weight", "F32", &[16, 12]);
    const LAYER: (&str, &str, &[usize]) = ("brasa.layer.0.w", "F32", &[4, 6]);

    #[test]
    fn checkpoint_with_unknown_tensors_is_refused() {
        assert_eq!(check("same", &[PROJ, LAYER]), Ok(vec![]));
        assert_eq!(check("missing", &[PROJ]), Ok(vec!["brasa.layer.0.w".to_string()]));
        let e = check("extra", &[PROJ, LAYER, ("brasa.mem.b", "F32", &[2]), ("brasa.mem.a", "F32", &[2])]).unwrap_err();
        assert!(e.contains("2 tensors") && e.contains("first: brasa.mem.a"), "{e}");
    }

    #[test]
    fn checkpoint_type_and_shape_are_checked() {
        let e = check("dtype", &[PROJ, ("brasa.layer.0.w", "F16", &[4, 12])]).unwrap_err();
        assert!(e.contains("brasa.layer.0.w: type F16"), "{e}");
        // Same byte count, other shape.
        let e = check("shape", &[PROJ, ("brasa.layer.0.w", "F32", &[6, 4])]).unwrap_err();
        assert!(e.contains("brasa.layer.0.w: shape [6, 4]"), "{e}");
        // The byte projection is known under both labels, and no other.
        assert_eq!(check("label", &[("brasa.embed_proj.weight", "F32", &[12, 16]), LAYER]), Ok(vec![]));
        assert!(check("proj", &[("brasa.embed_proj.weight", "F32", &[8, 24]), LAYER]).is_err());
    }

    #[test]
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "allocates on the GPU: needs --features gpu-tests")]
    fn tiny_model_creation() {
        let config = BrasaConfig::tiny();
        let model = BrasaModel::new(config);
        assert_eq!(model.blocks.len(), 4);
        assert!(model.n_params() > 0);
    }

    #[test]
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "allocates on the GPU: needs --features gpu-tests")]
    fn model_params_collected() {
        let config = BrasaConfig::tiny();
        let model = BrasaModel::new(config);
        let params = model.params();
        assert!(!params.is_empty(), "should have trainable params");
        // At minimum: embed_table + pos_embed + proj + 3 convs + gate + 4 blocks + final_norm + head
        assert!(params.len() > 20, "expected >20 param groups, got {}", params.len());
    }

    #[test]
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "allocates on the GPU: needs --features gpu-tests")]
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
    #[cfg_attr(not(feature = "gpu-tests"), ignore = "allocates on the GPU: needs --features gpu-tests")]
    fn head_output_is_256() {
        let model = BrasaModel::new(BrasaConfig::tiny());
        assert_eq!(model.head.out_features(), BrasaConfig::VOCAB_SIZE);
        assert_eq!(model.head.out_features(), 256);
    }

    // ── Single-sequence row views without a GPU (2026-12-22) ──
    //
    // The single-sequence path (`forward_block`, `forward_trunk_dev`, `backward_gpu`) views each scratch
    // tensor with the CURRENT n rows through `rv`. Commit 0935ab1 used `rows_view(0, n)` on every tensor and
    // panicked on the 1-D norm statistics (`view()` of a 1-D tensor has one row). These tests build the
    // scratch from shape-only tensors (a non-null, never dereferenced pointer, pool backing so nothing is freed),
    // read every `rv(&X.F, n)` call out of this file and check each one for n = 1, 2, 33 and capacity.

    /// Shape-only scratch: tensors carry shapes but no device memory.
    fn shape_scratch(cfg: &BrasaConfig, cap: usize) -> BrasaScratch {
        let mk = |shape: &[usize]| -> Tensor {
            // SAFETY: the pointer is never dereferenced (only views are built) and Pooled backing never frees it.
            unsafe { Tensor::from_pool_ptr(std::ptr::NonNull::<f32>::dangling().as_ptr() as *mut u8, shape.to_vec(), DType::F32) }
        };
        let mut s = BrasaScratch::alloc_with(cfg, cap, &mk);
        s.layer_acts = Some((0..cfg.n_layers).map(|_| LayerActs::alloc_with(cfg, cap, &mk)).collect());
        s
    }

    /// Every `rv(&OWNER.FIELD, n)` in this file (OWNER is `scratch` or `b`).
    fn rv_calls() -> Vec<(String, String)> {
        let src = include_str!("model.rs");
        let mut out: Vec<(String, String)> = Vec::new();
        for (i, _) in src.match_indices("rv(&") {
            let rest = &src[i + 4..];
            let Some(end) = rest.find(", n)") else { continue };
            let expr = &rest[..end];
            if let Some((owner, field)) = expr.split_once('.') {
                if owner.chars().all(|c| c.is_ascii_lowercase()) && field.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    let p = (owner.to_string(), field.to_string());
                    if !out.contains(&p) { out.push(p); }
                }
            }
        }
        out
    }

    fn scratch_field<'a>(s: &'a BrasaScratch, f: &str) -> Option<&'a Tensor> {
        Some(match f {
            "x" => &s.x, "residual" => &s.residual, "norm_out" => &s.norm_out, "norm_rstd" => &s.norm_rstd,
            "norm_mean" => &s.norm_mean, "conv_concat" => &s.conv_concat, "q_buf" => &s.q_buf, "k_buf" => &s.k_buf,
            "v_buf" => &s.v_buf, "k_exp" => &s.k_exp, "v_exp" => &s.v_exp, "attn_buf" => &s.attn_buf,
            "mlp_gate" => &s.mlp_gate, "mlp_up" => &s.mlp_up, "mlp_hidden" => &s.mlp_hidden,
            "mlp_gate_pre_act" => &s.mlp_gate_pre_act, "logits" => &s.logits, "loss_buf" => &s.loss_buf,
            "d_logits" => &s.d_logits, "d_norm" => &s.d_norm, "d_residual" => &s.d_residual, "dx" => &s.dx,
            "d_mlp_gate" => &s.d_mlp_gate, "d_mlp_up" => &s.d_mlp_up, "d_mlp_hidden" => &s.d_mlp_hidden,
            "d_q" => &s.d_q, "d_k_exp" => &s.d_k_exp, "d_v_exp" => &s.d_v_exp, "d_attn" => &s.d_attn,
            "embed_out" => &s.embed_out, "d_concat" => &s.d_concat, "norm1_out" => &s.norm1_out,
            "rstd1" => &s.rstd1, "mean1" => &s.mean1, "raw_embed" => &s.raw_embed, "proj_scratch" => &s.proj_scratch,
            _ => return None,
        })
    }

    fn block_field<'a>(b: &BlockBufs<'a>, f: &str) -> Option<&'a Tensor> {
        Some(match f {
            "x_in" => b.x_in, "resid" => b.resid, "norm1" => b.norm1, "rstd1" => b.rstd1, "mean1" => b.mean1,
            "norm2" => b.norm2, "rstd2" => b.rstd2, "mean2" => b.mean2, "q" => b.q, "k_exp" => b.k_exp,
            "v_exp" => b.v_exp, "attn" => b.attn, "gate_pre_act" => b.gate_pre_act, "up" => b.up, "hidden" => b.hidden,
            _ => return None,
        })
    }

    /// The tensors every `rv` call can see, over all three buffer modes and every layer.
    fn rv_targets<'a>(s: &'a BrasaScratch, n_layers: usize) -> Vec<(String, &'a Tensor)> {
        let mut out = Vec::new();
        for (owner, field) in rv_calls() {
            match owner.as_str() {
                "scratch" => out.push((format!("scratch.{field}"),
                    scratch_field(s, &field).unwrap_or_else(|| panic!("rv(&scratch.{field}, n): add it to scratch_field")))),
                "b" => for mode in [BufMode::Eval, BufMode::Recompute, BufMode::Stored] {
                    for i in 0..n_layers {
                        let bb = s.block_bufs(i, mode);
                        out.push((format!("b.{field} {mode:?} layer {i}"),
                            block_field(&bb, &field).unwrap_or_else(|| panic!("rv(&b.{field}, n): add it to block_field"))));
                    }
                },
                o => panic!("rv(&{o}.{field}, n): unknown owner"),
            }
        }
        out
    }

    #[test]
    fn single_sequence_views_for_every_length() {
        let cfg = BrasaConfig { d_model: 32, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 64, max_seq_len: 64,
            byte_embed_dim: 8, ..BrasaConfig::tiny() };
        let cap = cfg.max_seq_len;
        let s = shape_scratch(&cfg, cap);
        let calls = rv_calls();
        assert!(calls.len() >= 30, "found only {} rv calls: the source scan is broken", calls.len());
        for name in ["norm_rstd", "rstd1", "mean1", "rstd2", "mean2"] {
            assert!(calls.iter().any(|c| c.1 == name), "{name}: no rv call found (the 1-D case is not covered)");
        }
        let targets = rv_targets(&s, cfg.n_layers);
        let mut one_d = 0;
        for (name, t) in &targets {
            assert_eq!(t.shape()[0], cap, "{name}: leading dim {:?} is not the sequence capacity", t.shape());
            let cols = if t.ndim() >= 2 { t.cols() } else { one_d += 1; 1 };
            for n in [1, 2, 33, cap] {
                let v = rv(t, n);
                assert_eq!(v.len(), n * cols, "{name} n={n}");
                assert_eq!(v.ptr(), t.ptr(), "{name} n={n}: the view must start at row 0");
                if t.ndim() >= 2 { assert_eq!((v.rows(), v.cols()), (n, cols), "{name} n={n}"); }
            }
            // n == capacity is exactly the old `view()` (same pointer, same length).
            assert_eq!(rv(t, cap).len(), t.view().len(), "{name}: capacity view differs from view()");
        }
        assert!(one_d > 0, "no 1-D tensor reached");
        // Nothing in the single-sequence path still calls rows_view with the current length directly.
        let src = include_str!("model.rs");
        let direct = src.matches(concat!(".rows_view", "(0, n)")).count();
        assert_eq!(direct, 1, "rows_view(0, n) must appear only inside rv (found {direct})");
    }

    /// Positive control: the 0935ab1 form (`rows_view(0, n)` on every tensor) panics on the 1-D norm statistics,
    /// so the test above would have caught it.
    #[test]
    fn old_form_panics_on_one_d_norm_stats() {
        let cfg = BrasaConfig { d_model: 32, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 64, max_seq_len: 64,
            byte_embed_dim: 8, ..BrasaConfig::tiny() };
        let s = shape_scratch(&cfg, cfg.max_seq_len);
        for t in [&s.norm_rstd, &s.norm_mean, &s.rstd1, &s.mean1] {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| { let _ = t.rows_view(0, 2); }));
            assert!(r.is_err(), "rows_view(0, 2) on a 1-D tensor should panic");
        }
    }
}
