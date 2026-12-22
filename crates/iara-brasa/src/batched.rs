//! Whole-batch BRASA training step.
//!
//! One forward and one backward for `[B, T]` at once: the number of kernel
//! launches does not depend on the batch size. Per-sample losses `[B]` and
//! per-sample backward weights `[B]` stay available on the device (stress arms).
//!
//! Differences from the per-sample reference path in `model.rs` (kept, and
//! compared against in `tests/gpu_batched.rs`):
//!
//! - Attention never materialises the `T x T` scores (`flash_train.hip`): the
//!   forward keeps one log-sum-exp per query and the backward recomputes the
//!   scores. Stored scores would cost `B*H*T*T*4` bytes per layer (256 MB per
//!   layer at B=8, H=8, T=1024).
//! - Q|K|V and gate|up are each ONE projection, because the parameters live in
//!   one contiguous arena ([`ParamArena`]). KV heads are indexed, not expanded.
//! - The three convs and the gate projection are linear, so they are folded
//!   into one `[C, L*C]` matrix per step and applied as a single GEMM to the
//!   causally unfolded embedding.
//! - Gradients are written, not accumulated, unless `accumulate` is set, so
//!   there is no zeroing pass.
//! - Normalisation, clipping and AdamW are flat passes over the arena.
//! - The matrix products run in concurrent parts chosen by `gemm_plan.rs`.
//!
//! Fusions that were measured and rejected (RX 6750 XT, medium model):
//! - projection + activation or RoPE in a hand-written GEMM: 1.9x to 3.4x slower
//!   than rocBLAS on the same products (B = 8);
//! - row and column attention backward in one launch: 1794 us vs 1514 us at
//!   B = 8, 8097 us vs 6204 us at B = 32.
//!
//! Every value that changes from step to step (learning rate, clip limit,
//! warm-up flag, corpus position) is read from the device block [`StepCtl`],
//! and every pointer is fixed, so the launch sequence of a step is constant.

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;
use iara_nn::param::Param;
use iara_nn::transformer::{MlpBlock, NormLayer};
use iara_tensor::{DType, Tensor};

use crate::arch::Enter;
use crate::config::BrasaConfig;
use crate::gemm_plan::{self, Parts};
use crate::model::BrasaModel;
use crate::precision::Precision;
use crate::side::{level_rows, RATIO};

const FLASH: &str = "flash_train";
const BATCH: &str = "brasa_batch";
pub(crate) const LIQUID: &str = "liquid";
pub(crate) const BLOCK: usize = 256;
/// Elements per block of the gradient-norm pass (fixed: deterministic sums).
const SUMSQ_CHUNK: usize = 8192;

/// f32 slots of one per-step record (`bb_loss_stress_f32` / `bb_opt_prepare`).
pub const STATE_WORDS: usize = 16;

/// Name of a kernel that exists per storage format.
macro_rules! kernel {
    ($prec:expr, $name:literal) => {
        match $prec {
            Precision::F32 => concat!($name, "_f32"),
            Precision::Fp16 => concat!($name, "_f16"),
            Precision::Bf16 => concat!($name, "_bf16"),
        }
    };
}

/// `p` advanced by `bytes`.
fn byte_off(p: GpuPtr, bytes: usize) -> GpuPtr {
    GpuPtr((p.0 as usize + bytes) as *mut c_void)
}

fn off(p: GpuPtr, floats: usize) -> GpuPtr {
    GpuPtr((p.0 as usize + floats * 4) as *mut c_void)
}

pub(crate) fn tp(t: &Tensor) -> GpuPtr {
    GpuPtr(t.ptr() as *mut c_void)
}

pub(crate) fn wp(p: &Param) -> GpuPtr {
    tp(p.weight())
}

pub(crate) fn gp(p: &Param) -> GpuPtr {
    tp(p.grad())
}

pub(crate) fn zeros(n: usize) -> Tensor {
    Tensor::zeros(&[n.max(1)], DType::F32).unwrap_or_else(|e| panic!("batched: alloc {n} floats: {e}"))
}

/// Blocks for a grid-stride kernel over `n` items, `per_thread` items each.
pub(crate) fn grid(n: usize, per_thread: usize) -> u32 {
    n.div_ceil(BLOCK * per_thread).max(1) as u32
}

// ── Parameter arena ─────────────────────────────────────────────────

/// All parameters of a model in four contiguous device buffers (weights,
/// gradients, Adam m, Adam v), in `BrasaModel::params()` order.
///
/// Must outlive the parameters that point into it (both are owned by
/// [`BrasaModel`]; parameter tensors are pool-backed and never free).
pub struct ParamArena {
    weights: Tensor,
    grads: Tensor,
    m: Tensor,
    v: Tensor,
    /// Elements per buffer.
    pub len: usize,
}

impl ParamArena {
    /// Move every parameter (weight, grad, m, v) into fresh contiguous buffers.
    pub fn relocate(mut params: Vec<&mut Param>) -> Self {
        // 16-byte alignment per tensor (float4 loads). Products of d_model are
        // multiples of 4, so neighbouring projections stay adjacent.
        let pad = |n: usize| n.next_multiple_of(4);
        let len: usize = params.iter().map(|p| pad(p.len())).sum();
        let arena = Self { weights: zeros(len), grads: zeros(len), m: zeros(len), v: zeros(len), len };
        let mut o = 0usize;
        for p in params.iter_mut() {
            assert_eq!(p.dtype(), DType::F32, "{}: the arena holds F32 parameters", p.name());
            let n = p.len();
            let shape = p.shape().to_vec();
            for (buf, which) in [(&arena.weights, 0), (&arena.grads, 1), (&arena.m, 2), (&arena.v, 3)] {
                let dst = off(tp(buf), o);
                let slot = match which {
                    0 => p.weight_mut(),
                    1 => p.grad_mut(),
                    2 => p.m_mut(),
                    _ => p.v_mut(),
                };
                unsafe {
                    iara_hip::error::hip_check(iara_hip::ffi::hipMemcpy(
                        dst.0, slot.ptr() as *const c_void, n * 4, iara_hip::ffi::HIP_MEMCPY_D2D,
                    )).expect("arena: copy parameter");
                    *slot = Tensor::from_pool_ptr(dst.0 as *mut u8, shape.clone(), DType::F32);
                }
            }
            o += pad(n);
        }
        arena
    }

    /// Weights, gradients, Adam m, Adam v (`len` floats each).
    pub(crate) fn buffers(&self) -> [GpuPtr; 4] {
        [tp(&self.weights), tp(&self.grads), tp(&self.m), tp(&self.v)]
    }

    /// Start of the contiguous gradient buffer (`len` floats).
    pub fn grads(&self) -> GpuPtr {
        tp(&self.grads)
    }
}

// ── Per-step control block ──────────────────────────────────────────

/// Values that change from step to step. One row of the device control table
/// (`BB_CTL_*` in `brasa_batch.hip`).
#[derive(Clone, Copy, Debug, Default)]
pub struct StepCtl {
    /// Learning rate of the step.
    pub lr: f32,
    /// Maximum global gradient norm (`<= 0` = no clipping).
    pub clip: f32,
    /// Stress warm-up flag.
    pub warmup: bool,
    /// First window of the batch in the input buffer (in units of `stride`).
    pub sample0: usize,
}

/// Batched form of the stress kernels' scalar arguments (constant over a run).
#[derive(Clone, Copy, Debug)]
pub struct StressArgs {
    /// `family | mode << 4 | norm << 8` (see `bb_loss_stress_f32`).
    pub code: i32,
    /// threshold / w_lo.
    pub p0: f32,
    /// min scale / w_hi.
    pub p1: f32,
    /// max scale.
    pub p2: f32,
    /// EMA coefficient.
    pub ema_alpha: f32,
    /// Gate factor.
    pub gate_factor: f32,
}

impl StressArgs {
    /// No stress: every sample has weight 1, gradients normalised by 1/B.
    pub const OFF: Self = Self { code: 0, p0: 0.0, p1: 0.0, p2: 0.0, ema_alpha: 0.0, gate_factor: 0.0 };

    /// Cohesion loss over pairs (real window, twin): see family 3 of the kernel.
    pub fn cohesion(lambda: f32, margin: f32) -> Self {
        Self { code: 3, p0: lambda, p1: margin, ..Self::OFF }
    }

    /// Whether the weights can differ from 1.
    fn weighted(&self) -> bool {
        self.code & 15 != 0
    }
}

/// Where a batch comes from: `input[(sample0 + b) * stride + t]`,
/// `target[(sample0 + b) * stride + t]` (device u8).
#[derive(Clone, Copy, Debug)]
pub struct BatchInput {
    /// Device input bytes.
    pub input: GpuPtr,
    /// Device target bytes (`input + 1` for windows of a corpus).
    pub target: GpuPtr,
    /// Distance between consecutive samples in bytes.
    pub stride: usize,
    /// Number of samples B.
    pub batch: usize,
    /// Sequence length T.
    pub seq_len: usize,
}

// ── Buffers ─────────────────────────────────────────────────────────

/// Activations of one block, `N = B*T` rows. `n1`, `n2`, `gu` and `hidden`
/// have the format of the matrix products, the rest is F32.
struct LayerBufs {
    n1: Tensor,
    rstd1: Tensor,
    /// Joint projection: `[q | k | v]`, or `[z | g | a]` in a liquid layer.
    qkv: Tensor,
    /// Attention: log-sum-exp `[B, H, T]`. Liquid: state h `[N, S]`.
    lse: Tensor,
    attn: Tensor,
    /// 16-bit modes: `attn` in the format of the products.
    attn_h: Tensor,
    resid: Tensor,
    n2: Tensor,
    rstd2: Tensor,
    gu: Tensor,
    hidden: Tensor,
}

/// Device buffers of the batched step. Allocated once for a `[B, T]`
/// capacity; smaller batches reuse them.
pub struct BatchState {
    cap_batch: usize,
    cap_seq: usize,
    recompute: bool,
    prec: Precision,

    // 16-bit modes only: copies in the format of the products of the weight
    // arena, the folded front matrix, dX and the Q|K|V product (shared by the
    // forward and backward), and the loss-scale block.
    weights_h: Tensor,
    folded_h: Tensor,
    pub(crate) dx_h: Tensor,
    qkv_h: Tensor,
    loss_scale: Tensor,

    // Front (batch independent).
    tab: Tensor,
    wall: Tensor,
    folded: Tensor,
    beff: Tensor,
    d_folded: Tensor,
    d_wall: Tensor,
    g_tab: Tensor,
    sdx: Tensor,

    // Forward.
    unfold: Tensor,
    pub(crate) tmp: Tensor,
    block_in: Vec<Tensor>,
    layers: Vec<LayerBufs>,
    x_final: Tensor,
    n_final: Tensor,
    rstd_final: Tensor,
    logits: Tensor,
    loss_rows: Tensor,
    sample_loss: Tensor,
    weights: Tensor,

    // Backward.
    d_logits: Tensor,
    pub(crate) dx: Tensor,
    pub(crate) dn: Tensor,
    d_qkv: Tensor,
    d_attn: Tensor,
    rdot: Tensor,
    d_gu: Tensor,
    d_hidden: Tensor,
    part: Tensor,
    seg_dst: GpuPtr,

    // Step control.
    window: usize,
    ctl_tab: GpuPtr,
    pub(crate) ctl: GpuPtr,
    counter: GpuPtr,
    mask_tab: Tensor,
    ref_tab: Tensor,
    state: Tensor,
    eval_state: Tensor,
    ring: Tensor,
    opt: Tensor,
    opt_part: Tensor,

    // GEMM plan of the full batch: parts per product, partial weight
    // gradients (offset of each product) and the chunk table that adds them up.
    plan_n: usize,
    plan: [[Parts; ROLES]; LEVELS],
    dw_parts: Tensor,
    dw_off: Vec<usize>,
    sum_tab: GpuPtr,
    sum_chunks: usize,
    /// Host staging for the control table (reused).
    ctl_host: Vec<i32>,
    /// Number of allocations before this one (see `batch_generation`).
    generation: u64,
}

impl Drop for BatchState {
    fn drop(&mut self) {
        for p in [self.seg_dst, self.ctl_tab, self.ctl, self.counter, self.sum_tab] {
            if !p.is_null() {
                unsafe { iara_hip::ffi::hipFree(p.0); }
            }
        }
    }
}

// Matrix products of the step, as indices into `Dims::parts`.
const QKV: usize = 0;
const OUT: usize = 1;
const GATE_UP: usize = 2;
const DOWN: usize = 3;
const FRONT: usize = 4;
const HEAD: usize = 5;
const LIQ_IN: usize = 6;
const LIQ_OUT: usize = 7;
/// Projection of the looked-up table rows.
const MEM: usize = 8;
/// Width of the looked-up rows of one position.
const MEM_WIDTH: usize = crate::memory::KEYS * crate::memory::ROW_DIM;
/// Architecture pieces (arch.rs): between two levels, and parallel liquid layers.
pub(crate) const SCALE_UP: usize = 9;
pub(crate) const SCALE_DOWN: usize = 10;
pub(crate) const PAR_IN: usize = 11;
pub(crate) const PAR_OUT: usize = 12;
/// Number of distinct matrix products.
const ROLES: usize = 13;
/// Levels of rows: bytes, words, phrases.
const LEVELS: usize = RATIO.len();

/// Elements per block of the partial-gradient sum.
const SUM_CHUNK: usize = 4096;

impl BatchState {
    /// Loss-scale block, or null in F32 runs.
    fn ls(&self, m: &Dims) -> GpuPtr {
        if m.prec == Precision::F32 { GpuPtr::null() } else { tp(&self.loss_scale) }
    }

    /// Where weight gradient `idx` is written and with which beta: straight
    /// into `grad`, or into its partial matrices when the product runs in parts.
    pub(crate) fn dw_target(&self, m: &Dims, idx: usize, grad: GpuPtr, beta: f32) -> (GpuPtr, f32) {
        match self.dw_off[idx] {
            usize::MAX => (grad, beta),
            // A 16-bit product never writes an F32 gradient directly.
            _ if !m.planned && m.prec == Precision::F32 => (grad, beta),
            o => (byte_off(tp(&self.dw_parts), o * m.prec.bytes()), 0.0),
        }
    }
}

/// Rows per block of the RMSNorm backward and the resulting block count.
///
/// One wave runs one block, row after row, so the count must fill the card: 1024
/// is enough for 40 compute units; 304 need several waves for each of their 1216
/// SIMD units. The count sets the order of the partial sums, hence fixed per target.
fn norm_chunks(n: usize) -> (usize, usize) {
    const BLOCKS: usize = if iara_kernels::WAVE_SIZE == 64 && iara_kernels::GPU_ARCH.as_bytes()[3] == b'9' { 8192 } else { 1024 };
    let chunk = n.div_ceil(BLOCKS).max(8);
    (chunk, n.div_ceil(chunk))
}

/// Attention head widths with an instantiated `flash_train` kernel set:
/// `(d_head, [forward, row backward, column backward]`
/// and the same three with a limited reach.
type FlashKernels = (usize, [&'static str; 3], [&'static str; 3]);
const FLASH_KERNELS: [FlashKernels; 4] = [
    (8, ["flash_train_fwd_dh8", "flash_train_bwd_row_dh8", "flash_train_bwd_col_dh8"],
        ["flash_train_fwd_dh8_local", "flash_train_bwd_row_dh8_local", "flash_train_bwd_col_dh8_local"]),
    (16, ["flash_train_fwd_dh16", "flash_train_bwd_row_dh16", "flash_train_bwd_col_dh16"],
        ["flash_train_fwd_dh16_local", "flash_train_bwd_row_dh16_local", "flash_train_bwd_col_dh16_local"]),
    (32, ["flash_train_fwd_dh32", "flash_train_bwd_row_dh32", "flash_train_bwd_col_dh32"],
        ["flash_train_fwd_dh32_local", "flash_train_bwd_row_dh32_local", "flash_train_bwd_col_dh32_local"]),
    (64, ["flash_train_fwd_dh64", "flash_train_bwd_row_dh64", "flash_train_bwd_col_dh64"],
        ["flash_train_fwd_dh64_local", "flash_train_bwd_row_dh64_local", "flash_train_bwd_col_dh64_local"]),
];

/// fp16-score attention kernels (head width 64): forward, row and column
/// backward, without and with a limited reach.
const HALF_SCORES: [[&str; 3]; 2] = [
    ["flash_half_fwd_dh64", "flash_half_bwd_row_dh64", "flash_half_bwd_col_dh64"],
    ["flash_half_fwd_dh64_local", "flash_half_bwd_row_dh64_local", "flash_half_bwd_col_dh64_local"],
];

/// The column backward of the F32 attention in two launches (dV, then dK), or
/// `None` for the joint kernel. With 32-lane waves (RDNA) a lane of the joint
/// kernel at head width 64 holds 256 floats and spills to scratch on every
/// query; the halves do not, and they write the same bits. Measured on an
/// RX 6750 XT at T = 4096: two query heads per KV head (177 M cfg) 36.8 -> 32.9 ms
/// per layer; one (medium V2 cfg) 71.6 -> 78.8 ms, so only shared KV heads split.
pub(crate) fn col_split(dh: usize, wave: usize, rep: usize, local: bool) -> Option<[&'static str; 2]> {
    (dh == 64 && wave == 32 && rep >= 2).then_some(if local {
        ["flash_train_bwd_col_dh64_local_dv", "flash_train_bwd_col_dh64_local_dk"]
    } else {
        ["flash_train_bwd_col_dh64_dv", "flash_train_bwd_col_dh64_dk"]
    })
}

/// bf16 attention on the matrix cores (`flash_mfma.hip`): head width, names of the
/// forward, row and column kernels, the same with a limited reach, and positions per wave of each.
type MfmaKernels = (usize, [&'static str; 3], [&'static str; 3], [usize; 3]);
const MFMA_KERNELS: [MfmaKernels; 2] = [
    (32, ["fm_fwd_dh32", "fm_bwd_row_dh32", "fm_bwd_col_dh32"],
        ["fm_fwd_dh32_local", "fm_bwd_row_dh32_local", "fm_bwd_col_dh32_local"], [64, 64, 64]),
    (64, ["fm_fwd_dh64", "fm_bwd_row_dh64", "fm_bwd_col_dh64"],
        ["fm_fwd_dh64_local", "fm_bwd_row_dh64_local", "fm_bwd_col_dh64_local"], [64, 64, 64]),
];
const MFMA: &str = "flash_mfma";

/// Whether the batched step supports this configuration (RMSNorm + SwiGLU
/// blocks, three convs, `d_head` in 8/16/32/64, `d_model` a multiple of 4).
pub fn batched_supported(c: &BrasaConfig) -> bool {
    c.conv_kernels.len() == 3
        && c.d_model % 4 == 0
        && c.d_model % c.n_heads == 0
        && c.d_ff % 4 == 0
        && FLASH_KERNELS.iter().any(|k| k.0 == c.d_model / c.n_heads)
}

/// The two bf16 layouts of the rotated Q|K|V inside the buffer of the F32 one.
fn mfma_layouts(m: &Dims, l: &LayerBufs) -> (GpuPtr, GpuPtr) {
    let p = tp(&l.qkv);
    (p, GpuPtr((p.0 as usize + 2 * m.n * m.ld) as *mut c_void))
}

/// Dimensions used by every launch of a step.
#[derive(Clone, Copy)]
pub(crate) struct Dims {
    pub(crate) b: usize,
    pub(crate) t: usize,
    pub(crate) n: usize,
    pub(crate) d: usize,
    pub(crate) h: usize,
    pub(crate) kv: usize,
    pub(crate) dh: usize,
    pub(crate) ff: usize,
    /// Number of lags of the folded front (largest conv kernel).
    pub(crate) l: usize,
    /// Conv kernel sizes packed as `k0 | k1 << 8 | k2 << 16`.
    pub(crate) ks: i32,
    /// Width of the joint Q|K|V projection.
    pub(crate) ld: usize,
    /// Channels of a liquid layer.
    pub(crate) s: usize,
    pub(crate) scale: f32,
    pub(crate) tiles: usize,
    pub(crate) wave: usize,
    /// Format of the matrix products and of the buffers around them.
    pub(crate) prec: Precision,
    /// Attention on the matrix cores, when this build, format and shape allow it.
    pub(crate) mfma: Option<&'static MfmaKernels>,
    /// fp16 attention scores (`flash_half_*`, see [`BrasaModel::half_scores`]).
    pub(crate) half_scores: bool,
    /// Concurrent parts of each matrix product (index: `QKV`, `OUT`, ...).
    pub(crate) parts: [Parts; ROLES],
    /// Level of the rows (0 = bytes) and positions a row attends to (0 = all).
    pub(crate) level: usize,
    pub(crate) win: usize,
    /// Rows per block and blocks of the RMSNorm backward: the same count on every
    /// level, so that one launch adds up the partial sums of all norms.
    pub(crate) chunk: usize,
    pub(crate) nb: usize,
    /// Whether `parts` follows the plan (batch of the planned size).
    pub(crate) planned: bool,
    /// `BrasaModel::fast_train_kernels`.
    pub(crate) fast: bool,
}

impl BrasaModel {
    /// Level of block `i`.
    pub(crate) fn level(&self, i: usize) -> usize { self.config.arch.level_of(i, self.blocks.len()) }

    fn dims(&self, batch: usize, seq_len: usize, gpu: &GpuContext) -> Dims { self.dims_at(0, batch, seq_len, gpu) }

    /// Dimensions on every level (only the first `coarse + 1` are used).
    fn all_dims(&self, batch: usize, seq_len: usize, gpu: &GpuContext) -> [Dims; LEVELS] {
        std::array::from_fn(|l| self.dims_at(l, batch, seq_len, gpu))
    }

    /// Dimensions of the rows of `level` for `batch` windows of `bytes` bytes.
    fn dims_at(&self, level: usize, batch: usize, bytes: usize, gpu: &GpuContext) -> Dims {
        let seq_len = level_rows(bytes, level);
        let c = &self.config;
        let dh = c.d_model / c.n_heads;
        let k = &c.conv_kernels;
        let wave = gpu.wave_size() as usize;
        let n = batch * seq_len;
        let plan = self.batch.as_ref().filter(|s| s.plan_n == batch * bytes).map(|s| s.plan[level]);
        let (chunk, nb) = norm_chunks(batch * bytes);
        Dims {
            b: batch, t: seq_len, n: batch * seq_len,
            d: c.d_model, h: c.n_heads, kv: c.n_kv_heads, dh, ff: c.d_ff,
            l: *k.iter().max().unwrap(),
            ks: (k[0] | k[1] << 8 | k[2] << 16) as i32,
            ld: (c.n_heads + 2 * c.n_kv_heads) * dh,
            s: c.liquid_dim(),
            scale: 1.0 / (dh as f32).sqrt(),
            tiles: seq_len.div_ceil(wave),
            wave,
            prec: self.precision,
            mfma: MFMA_KERNELS.iter().find(|k| k.0 == dh
                && self.precision == Precision::Bf16 && self.matrix_cores
                && iara_kernels::GPU_ARCH == "gfx942" && seq_len % 64 == 0),
            half_scores: self.half_scores && self.precision == Precision::Fp16 && dh == 64,
            parts: plan.unwrap_or([Parts::ONE; ROLES]),
            planned: plan.is_some(),
            fast: self.fast_train_kernels,
            level,
            win: if level == 0 && c.arch.coarse > 0 { c.arch.byte_window } else { 0 },
            chunk: if level == 0 { chunk } else { n.div_ceil(nb) }, nb,
        }
    }

    /// Weight shapes `[M, K]` of the step's matrix products over the batch:
    /// Q|K|V, attention output, gate|up, down, folded conv front, head, and with
    /// liquid layers their joint input and output projections.
    pub fn gemm_shapes(&self) -> Vec<(usize, usize)> {
        self.gemm_roles(0).into_iter().map(|(_, m, k)| (m, k)).collect()
    }

    /// Rows and weight shapes of the products of every level, for batches of
    /// `batch` windows of `seq_len` bytes.
    pub fn gemm_work(&self, batch: usize, seq_len: usize) -> Vec<(usize, Vec<(usize, usize)>)> {
        (0..=self.config.arch.coarse).map(|l| (batch * level_rows(seq_len, l),
            self.gemm_roles(l).into_iter().map(|(_, m, k)| (m, k)).collect())).collect()
    }

    /// `(index in Dims::parts, M, K)` of every product this model runs on `level`.
    fn gemm_roles(&self, level: usize) -> Vec<(usize, usize, usize)> {
        let c = &self.config;
        let d = c.d_model;
        let l = *c.conv_kernels.iter().max().unwrap_or(&1);
        let mut roles = vec![(QKV, (c.n_heads + 2 * c.n_kv_heads) * (d / c.n_heads), d), (OUT, d, d), (GATE_UP, 2 * c.d_ff, d),
            (DOWN, d, c.d_ff), (FRONT, d, l * d), (HEAD, BrasaConfig::VOCAB_SIZE, d)];
        if level > 0 {
            roles.truncate(4);
            roles.extend([(SCALE_UP, d, d), (SCALE_DOWN, d, d)]);
        }
        if (0..c.n_layers).any(|i| c.arch.liquid_parallel >> i & 1 == 1 && self.level(i) == level) {
            roles.extend([(PAR_IN, 3 * c.parallel_dim(), d), (PAR_OUT, d, c.parallel_dim())]);
        }
        if c.liquid_layers != 0 {
            roles.extend([(LIQ_IN, 3 * c.liquid_dim(), d), (LIQ_OUT, d, c.liquid_dim())]);
        }
        if level == 0 && self.memory.as_ref().is_some_and(|m| m.tables.is_some()) {
            roles.push((MEM, d, crate::memory::KEYS * crate::memory::ROW_DIM));
        }
        roles
    }

    /// Device bytes of the batched buffers for `[batch, seq_len]`, with stored
    /// activations (`recompute = false`) or activation checkpointing.
    pub fn batch_bytes(&self, batch: usize, seq_len: usize, recompute: bool) -> usize {
        let c = &self.config;
        let (d, ff) = (c.d_model, c.d_ff);
        let dh = d / c.n_heads;
        let ld = (c.n_heads + 2 * c.n_kv_heads) * dh;
        let l = *c.conv_kernels.iter().max().unwrap_or(&1);
        // Rows of stored activations and of block inputs, in units of bytes of the window.
        let levels: f64 = (0..c.n_layers).map(|i| 1.0 / RATIO[self.level(i)] as f64).sum();
        if c.arch.coarse > 0 {
            let layers = if recompute { 1.0 } else { levels };
            let (layer, layer_p) = ((2 * d + ld + c.n_heads + 2) as f64, (2 * d + 3 * ff) as f64);
            let (shared, shared_p) = ((3 * d + ld + c.n_heads + 2) as f64, (l * d + 3 * d + 2 * BrasaConfig::VOCAB_SIZE + 3 * ff) as f64);
            let copies = if self.precision == Precision::F32 { 0.0 } else { layers * d as f64 + (d + ld) as f64 };
            let per_row = 4.0 * (layer * layers + levels * d as f64 + shared) + self.precision.bytes() as f64 * (layer_p * layers + shared_p + copies);
            return (batch * seq_len) as usize * per_row.ceil() as usize
                + self.memory.as_ref().map_or(0, |m| m.batch_bytes(batch * seq_len, self.precision))
                + self.arch.as_ref().map_or(0, |a| a.bytes(d, batch, seq_len, 64, recompute, self.precision));
        }
        let layers = if recompute { 1 } else { c.n_layers };
        let v = BrasaConfig::VOCAB_SIZE;
        // Values per row: in F32, and in the format of the products.
        let (layer, layer_p) = (2 * d + ld + c.n_heads + 2, 2 * d + 3 * ff);
        let (shared, shared_p) = (3 * d + ld + c.n_heads + 2, l * d + 3 * d + 2 * v + 3 * ff);
        let copies = if self.precision == Precision::F32 { 0 } else { layers * d + d + ld };
        // Liquid blocks: wider projection and the state instead of the log-sum-exp.
        let liquid = (0..layers).filter(|&i| c.is_liquid(i)).count();
        let extra = liquid * (4 * c.liquid_dim()).saturating_sub(ld + c.n_heads);
        batch * seq_len * (4 * (layer * layers + extra + c.n_layers * d + shared)
            + self.precision.bytes() * (layer_p * layers + shared_p + copies))
            + self.memory.as_ref().map_or(0, |m| m.batch_bytes(batch * seq_len, self.precision))
            + self.arch.as_ref().map_or(0, |a| a.bytes(d, batch, seq_len, 64, recompute, self.precision))
    }

    /// Device bytes of the partial weight gradients that the GEMM plan needs
    /// for batches of `n` rows (not included in [`batch_bytes`](Self::batch_bytes)).
    pub fn plan_bytes(&self, n: usize) -> usize {
        (0..=self.config.arch.coarse).flat_map(|l| self.gemm_roles(l).into_iter().map(move |r| (l, r))).map(|(l, (role, m, k))| {
            let n = n / RATIO[l];
            let uses = (0..self.blocks.len()).filter(|&i| self.level(i) == l && match role {
                QKV | OUT => !self.config.is_liquid(i),
                LIQ_IN | LIQ_OUT => self.config.is_liquid(i),
                PAR_IN | PAR_OUT => self.config.arch.liquid_parallel >> i & 1 == 1,
                _ => true,
            }).count();
            let uses = match role { FRONT | MEM | SCALE_UP | SCALE_DOWN => 1, HEAD => 2, _ => uses };
            match self.gemm_plan.parts(self.precision, n, m, k).map_or(1, |p| p.dw) {
                1 if self.precision == Precision::F32 => 0,
                dw => (dw * m * k).saturating_mul(self.precision.bytes()).saturating_mul(uses),
            }
        }).fold(0, usize::saturating_add)
    }

    /// Whether `[batch, seq_len]` fits the 32-bit loop indices of the kernels
    /// (a loop variable may step a quarter past the element count).
    pub fn batch_indexable(&self, batch: usize, seq_len: usize) -> bool {
        let c = &self.config;
        let dh = c.d_model / c.n_heads;
        let widest = c.d_ff.max(c.d_model + 256).max((c.n_heads + c.n_kv_heads) * dh / 2);
        let items = (batch * seq_len).saturating_mul(widest).saturating_add(c.max_seq_len * c.d_model);
        items < i32::MAX as usize / 5 * 4 - (1 << 20)
    }

    /// Allocate the batched buffers for `[batch, seq_len]` and `window`
    /// steps of control data, if the current ones are too small.
    pub fn ensure_batch(&mut self, batch: usize, seq_len: usize, window: usize, gpu: &mut GpuContext) {
        if let Some(mem) = &mut self.memory { mem.ensure_format(batch * seq_len, self.precision); }
        let recompute = self.recompute_blocks;
        if let Some(s) = &self.batch {
            if s.cap_batch >= batch && s.cap_seq >= seq_len && s.window >= window && s.recompute == recompute && s.prec == self.precision {
                return;
            }
        }
        assert!(batched_supported(&self.config), "batched BRASA step: unsupported configuration {:?}", self.config);
        assert!(seq_len <= self.config.max_seq_len, "seq_len {seq_len} > max_seq_len {}", self.config.max_seq_len);
        assert!(self.batch_indexable(batch, seq_len), "batch {batch} x {seq_len} overflows the 32-bit kernel indices");
        let (b, t, w) = match &self.batch {
            Some(s) => (batch.max(s.cap_batch), seq_len.max(s.cap_seq), window.max(s.window)),
            None => (batch, seq_len, window.max(1)),
        };
        let generation = self.batch_generation() + 1;
        if let Some(a) = &mut self.arch { a.ensure(self.config.d_model, b, t, w, recompute, self.precision, gpu); }
        // The stress state survives a reallocation (EMA across a capacity change).
        let (carry, carry_ls) = match self.batch.take() {
            Some(old) => (Some(old.state.to_host_f32().expect("stress state D2H")),
                (old.prec == self.precision).then(|| old.loss_scale.to_host_f32().expect("loss scale D2H"))),
            None => (None, None),
        };

        let m = self.dims(b, t, gpu);
        let (n, d) = (m.n, m.d);
        let layers = self.config.n_layers;
        let prec = self.precision;
        // `len` values in the format of the products / the same, 16-bit modes only.
        let zp = |len: usize| zeros((len * prec.bytes()).div_ceil(4));
        let zh = |len: usize| if prec == Precision::F32 { zeros(1) } else { zp(len) };
        // Two norms per block, the final norm, those of the pieces, d(front output).
        let segs = 2 * layers + 2 + self.piece_norms().len();
        let rows: Vec<usize> = (0..layers).map(|i| b * level_rows(t, self.level(i))).collect();
        let max_parts = 1024usize.max(norm_chunks(n).1).min(n.div_ceil(8).max(1));
        let any_liquid = self.config.liquid_layers != 0;
        let ld_max = if any_liquid { m.ld.max(3 * m.s) } else { m.ld };
        let mk = |liquid: bool, n: usize| LayerBufs {
            n1: zp(n * d),
            rstd1: zeros(n),
            qkv: zeros(n * if liquid { ld_max } else { m.ld }),
            lse: zeros(if liquid { n * m.s.max(m.h) } else { n * m.h }),
            attn: zeros(n * d),
            attn_h: zh(n * d),
            resid: zeros(n * d),
            n2: zp(n * d),
            rstd2: zeros(n),
            gu: zp(n * 2 * m.ff),
            hidden: zp(n * m.ff),
        };
        let sdx = zeros(d);
        // Destination of every partial column sum: norm gains in block order,
        // then the final norm, then the scratch row for the front bias.
        let mut dst: Vec<u8> = Vec::with_capacity(segs * 8);
        for blk in &self.blocks {
            for nl in [&blk.norm1, &blk.norm2] {
                let NormLayer::RMS(r) = nl else { panic!("batched step needs RMSNorm") };
                dst.extend_from_slice(&(gp(&r.weight).0 as u64).to_le_bytes());
            }
        }
        dst.extend_from_slice(&(gp(&self.final_norm.weight).0 as u64).to_le_bytes());
        for p in self.piece_norms() { dst.extend_from_slice(&(p.0 as u64).to_le_bytes()); }
        dst.extend_from_slice(&(tp(&sdx).0 as u64).to_le_bytes());
        let seg_dst = gpu.alloc_bytes(dst.len()).expect("alloc segment table");
        unsafe { gpu.copy_h2d_bytes(&dst, seg_dst).expect("H2D segment table"); }
        let ctl_tab = gpu.alloc_i32(w * STATE_WORDS).expect("alloc ctl table");
        let ctl = gpu.alloc_i32(STATE_WORDS).expect("alloc ctl");
        let counter = gpu.alloc_i32(1).expect("alloc ctl counter");
        unsafe {
            gpu.copy_h2d_i32(&[0; STATE_WORDS], ctl).expect("zero ctl");
            gpu.copy_h2d_i32(&[0], counter).expect("zero counter");
        }
        let mut state = zeros(STATE_WORDS);
        if let Some(c) = carry {
            state.upload_f32(&c).expect("restore stress state");
        }
        // ── GEMM plan: partial weight gradients and their sum table ──
        let mut plan = [[Parts::ONE; ROLES]; LEVELS];
        let mut shapes = [(0, 0); ROLES];
        for l in 0..=self.config.arch.coarse {
            for (role, mm, kk) in self.gemm_roles(l) {
                plan[l][role] = self.gemm_plan.parts(prec, b * level_rows(t, l), mm, kk).unwrap_or(Parts::ONE);
                shapes[role] = (mm, kk);
            }
        }
        let g_tab = zeros(256 * d);
        let d_folded = zeros(d * m.l * d);
        // Same order as the `dw_target` indices used by the backward.
        let mut products = vec![(HEAD, gp(&self.head.weight), true, 0)];
        for (i, blk) in self.blocks.iter().enumerate() {
            let (inp, out) = if self.config.is_liquid(i) { (LIQ_IN, LIQ_OUT) } else { (QKV, OUT) };
            let MlpBlock::Swiglu(mlp) = &blk.mlp else { panic!("batched step needs SwiGLU") };
            let l = self.level(i);
            products.push((DOWN, gp(&mlp.down_proj.weight), true, l));
            products.push((GATE_UP, gp(&mlp.gate_proj.weight), true, l));
            products.push((out, gp(&blk.attention.out_proj.weight), true, l));
            products.push((inp, gp(&blk.attention.q_proj.weight), true, l));
        }
        products.push((FRONT, tp(&d_folded), false, 0));
        products.push((HEAD, tp(&g_tab), false, 0));
        if let Some(t) = self.memory.as_ref().and_then(|m| m.tables.as_ref()) {
            products.push((MEM, gp(&t.proj), true, 0));
        }
        // After the table projection of the memories: see `piece_product`.
        products.extend(self.piece_products().into_iter().map(|(r, g, l)| (r, g, true, l)));
        let mut dw_off = vec![usize::MAX; products.len()];
        let mut total = 0usize;
        for (slot, &(r, _, _, l)) in dw_off.iter_mut().zip(&products) {
            if plan[l][r].dw > 1 || prec != Precision::F32 {
                *slot = total;
                total += plan[l][r].dw * shapes[r].0 * shapes[r].1;
            }
        }
        let dw_parts = zp(total);
        let mut tab: Vec<u8> = Vec::new();
        let mut sum_chunks = 0usize;
        for (&o, &(r, dst, param, l)) in dw_off.iter().zip(&products) {
            if o == usize::MAX { continue; }
            let size = shapes[r].0 * shapes[r].1;
            for c in (0..size).step_by(SUM_CHUNK) {
                tab.extend_from_slice(&(byte_off(tp(&dw_parts), (o + c) * prec.bytes()).0 as u64).to_le_bytes());
                tab.extend_from_slice(&(off(dst, c).0 as u64).to_le_bytes());
                for v in [size, SUM_CHUNK.min(size - c), plan[l][r].dw, param as usize] {
                    tab.extend_from_slice(&(v as i32).to_le_bytes());
                }
                sum_chunks += 1;
            }
        }
        let sum_tab = if tab.is_empty() { GpuPtr::null() } else { gpu.alloc_bytes(tab.len()).expect("alloc sum table") };
        if !tab.is_empty() {
            unsafe { gpu.copy_h2d_bytes(&tab, sum_tab).expect("H2D sum table"); }
        }
        // The loss scale survives a reallocation like the stress state.
        let mut loss_scale = zeros(8);
        let ls = carry_ls.unwrap_or_else(|| {
            let s = prec.initial_scale();
            vec![s, 1.0 / s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        });
        loss_scale.upload_f32(&ls).expect("loss scale H2D");
        self.batch = Some(BatchState {
            cap_batch: b, cap_seq: t, recompute, prec,
            weights_h: zh(self.arena.len),
            folded_h: zh(d * m.l * d),
            dx_h: zh(n * d),
            qkv_h: zh(n * ld_max),
            loss_scale,
            tab: zeros(256 * d),
            wall: zeros(3 * d * m.l * d),
            folded: zeros(d * m.l * d),
            beff: zeros(d),
            d_folded,
            d_wall: zeros(3 * d * m.l * d),
            g_tab,
            sdx,
            unfold: zp(n * m.l * d),
            tmp: zp(n * d),
            block_in: rows.iter().map(|n| zeros(n * d)).collect(),
            layers: (0..if recompute { 1 } else { layers })
                .map(|i| if recompute { mk(any_liquid, n) } else { mk(self.config.is_liquid(i), rows[i]) }).collect(),
            x_final: zeros(n * d),
            n_final: zp(n * d),
            rstd_final: zeros(n),
            logits: zp(n * BrasaConfig::VOCAB_SIZE),
            loss_rows: zeros(n),
            sample_loss: zeros(b),
            weights: zeros(b),
            d_logits: zp(n * BrasaConfig::VOCAB_SIZE),
            dx: zeros(n * d),
            dn: zp(n * d),
            d_qkv: zeros(n * ld_max),
            d_attn: zeros(n * d),
            rdot: zeros(b * m.h * t),
            d_gu: zp(n * 2 * m.ff),
            d_hidden: zp(n * m.ff),
            part: zeros(segs * max_parts * d),
            seg_dst,
            window: w,
            ctl_tab, ctl, counter,
            mask_tab: zeros(w * b),
            ref_tab: zeros(w * b),
            state,
            eval_state: zeros(STATE_WORDS),
            ring: zeros(w * STATE_WORDS),
            opt: zeros(8),
            opt_part: zeros(self.arena.len.div_ceil(SUMSQ_CHUNK)),
            ctl_host: vec![0; w * STATE_WORDS],
            generation,
            plan_n: n,
            plan, dw_parts, dw_off, sum_tab, sum_chunks,
        });
    }

    /// Changes whenever the batched buffers are reallocated: device pointers
    /// taken under an older generation are no longer valid.
    pub fn batch_generation(&self) -> u64 {
        self.batch.as_ref().map_or(0, |s| s.generation)
    }

    pub(crate) fn bs(&self) -> &BatchState {
        self.batch.as_ref().expect("ensure_batch first")
    }

    /// Upload the control rows of the next `steps.len()` steps and rewind the
    /// device step counter. Optional `[steps, B]` tables: random-arm masks and
    /// S2 reference NLLs.
    pub fn begin_window(&mut self, steps: &[StepCtl], mask: Option<&[f32]>, ref_nll: Option<&[f32]>, gpu: &mut GpuContext) {
        let s = self.batch.as_mut().expect("ensure_batch first");
        assert!(steps.len() <= s.window, "window of {} steps > capacity {}", steps.len(), s.window);
        for (k, c) in steps.iter().enumerate() {
            let r = &mut s.ctl_host[k * STATE_WORDS..(k + 1) * STATE_WORDS];
            r[0] = c.lr.to_bits() as i32;
            r[1] = c.clip.to_bits() as i32;
            r[2] = c.warmup as i32;
            r[3] = k as i32;
            r[4] = i32::try_from(c.sample0).expect("corpus position overflows i32");
        }
        unsafe {
            gpu.copy_h2d_i32(&s.ctl_host[..steps.len() * STATE_WORDS], s.ctl_tab).expect("H2D ctl table");
            gpu.copy_h2d_i32(&[0], s.counter).expect("H2D ctl counter");
            if let Some(m) = mask { gpu.copy_h2d(m, tp(&s.mask_tab)).expect("H2D mask table"); }
            if let Some(r) = ref_nll { gpu.copy_h2d(r, tp(&s.ref_tab)).expect("H2D reference table"); }
        }
        // A new window: its steps have no block and copy tables until `upload_side`.
        if let Some(a) = &mut self.arch { a.begin_window(steps.len()); }
    }

    /// Records of the first `out.len() / STATE_WORDS` steps of the window
    /// (one device-to-host copy; waits for those steps to finish).
    pub fn read_window(&self, out: &mut [f32], gpu: &mut GpuContext) {
        unsafe { gpu.copy_d2h(tp(&self.bs().ring), out).expect("D2H step records"); }
    }

    /// Batch-independent preparation: control row (training only), byte
    /// table, lag-major conv weights, folded bias, then the folded matrix.
    fn prepare_front(&self, m: &Dims, training: bool, gpu: &mut GpuContext) {
        let s = self.bs();
        let e = &self.embed;
        let front = wp(&self.conv.convs[0].weight);
        let total = 256 * m.d + 3 * m.d * m.l * m.d;
        let ctl_tab = if training { s.ctl_tab } else { GpuPtr::null() };
        let mut a = Args::new()
            .ptr(ctl_tab.0).ptr(s.ctl.0).ptr(s.counter.0)
            .ptr(wp(&e.embed_table).0).ptr(wp(&e.proj.weight).0).ptr(tp(&s.tab).0)
            .ptr(front.0).ptr(tp(&s.wall).0).ptr(tp(&s.beff).0)
            .dim(e.byte_embed_dim).dim(m.d).i32(m.ks);
        unsafe {
            gpu.launch_module_kernel(BATCH, "bb_step_prepare", grid(total, 4), BLOCK as u32, 0, &mut a)
                .expect("bb_step_prepare");
            // folded [d, l*d] = Wg [d, 3d] @ Wall [3d, l*d]
            gpu.gemm_f32(wp(&self.conv.gate.weight), tp(&s.wall), tp(&s.folded),
                m.d, m.l * m.d, 3 * m.d, 1.0, 0.0, false, false).expect("fold conv front");
        }
        if m.prec != Precision::F32 {
            Self::narrow(m, tp(&s.folded), tp(&s.folded_h), m.d * m.l * m.d, gpu);
            Self::narrow(m, tp(&self.arena.weights), tp(&s.weights_h), self.arena.len, gpu);
        }
        self.fold_gains(m.prec, gpu);
    }

    /// 16-bit modes: copy `n` F32 values into the format of the products.
    fn narrow(m: &Dims, x: GpuPtr, y: GpuPtr, n: usize, gpu: &mut GpuContext) {
        let k = if m.prec == Precision::Fp16 { "bb_narrow_f16" } else { "bb_narrow_bf16" };
        let mut a = Args::new().ptr(x.0).ptr(y.0).dim(n);
        unsafe { gpu.launch_module_kernel(BATCH, k, grid(n, 4), BLOCK as u32, 0, &mut a).expect("bb_narrow"); }
    }

    /// Weight matrix `p` in the format of the products.
    pub(crate) fn mat(&self, prec: Precision, p: &Param) -> GpuPtr {
        if prec == Precision::F32 { return wp(p); }
        let bytes = wp(p).0 as usize - tp(&self.arena.weights).0 as usize;
        byte_off(tp(&self.bs().weights_h), bytes / 4 * prec.bytes())
    }

    /// `t` is the F32 buffer, `h` its copy for the products: the one to multiply.
    fn op(m: &Dims, t: &Tensor, h: &Tensor) -> GpuPtr {
        if m.prec == Precision::F32 { tp(t) } else { tp(h) }
    }

    fn unfold_embedding(&self, m: &Dims, io: &BatchInput, ctl: GpuPtr, gpu: &mut GpuContext) {
        let s = self.bs();
        let mut a = Args::new()
            .ptr(io.input.0).ptr(ctl.0).ptr(tp(&s.tab).0).ptr(if self.embed.use_pos { wp(&self.embed.pos_embed).0 } else { std::ptr::null_mut() })
            .ptr(tp(&s.unfold).0)
            .dim(m.b).dim(m.t).dim(io.stride).dim(m.d).dim(m.l);
        unsafe {
            gpu.launch_module_kernel(BATCH, kernel!(m.prec, "bb_embed_unfold"), grid(m.n * m.l * m.d / 4, 4), BLOCK as u32, 0, &mut a)
                .expect("bb_embed_unfold_f32");
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_norm(m: &Dims, a_in: GpuPtr, res: GpuPtr, res_rows: bool, sum: GpuPtr, y: GpuPtr, g: GpuPtr, rstd: GpuPtr,
                eps: f32, gpu: &mut GpuContext) {
        let mut a = Args::new()
            .ptr(a_in.0).ptr(res.0).i32(res_rows as i32).ptr(sum.0).ptr(y.0).ptr(g.0).ptr(rstd.0)
            .dim(m.n).dim(m.d).f32(eps);
        let g = m.n.div_ceil(BLOCK / m.wave) as u32;
        unsafe {
            gpu.launch_module_kernel(BATCH, kernel!(m.prec, "bb_add_rmsnorm"), g, BLOCK as u32, 0, &mut a)
                .expect("bb_add_rmsnorm_f32");
        }
    }

    /// What the last forward left in block `i`, one row per position: the joint
    /// projection (attention: rotated `[q | k | v]`) and the states of a liquid layer.
    pub(crate) fn block_rows(&self, i: usize) -> (GpuPtr, GpuPtr) { (tp(&self.lb(i).qkv), tp(&self.lb(i).lse)) }

    /// Conv front of the last forward (F32): bias `[D]`.
    pub(crate) fn front_bias(&self) -> GpuPtr { tp(&self.bs().beff) }

    /// Logits buffer of the last forward.
    pub(crate) fn logits_dev(&self) -> GpuPtr { tp(&self.bs().logits) }

    /// The conv front of the last forward as tables (F32): `by_byte [L, 256, D]`,
    /// the contribution of every byte value at every lag, and `by_row [T, D]`, that
    /// of the position table at every row (null without one). `input`: any
    /// `rows` bytes on the device; `rows` at most the capacity of the batch.
    pub(crate) fn front_tables(&self, by_byte: GpuPtr, by_row: GpuPtr, input: GpuPtr, rows: usize, gpu: &mut GpuContext) {
        let (s, m) = (self.bs(), self.dims(1, rows, gpu));
        let (d, ld) = (m.d, m.l * m.d);
        if !by_row.is_null() {
            // An embedding of zeros leaves the positions alone. `by_byte` is written below.
            unsafe { gpu.fill_f32(by_byte, 0.0, 256 * d).expect("zero byte table"); }
            let mut a = Args::new().ptr(input.0).ptr(std::ptr::null_mut::<c_void>()).ptr(by_byte.0).ptr(wp(&self.embed.pos_embed).0).ptr(tp(&s.unfold).0)
                .dim(1).dim(rows).dim(rows).dim(d).dim(m.l);
            unsafe {
                gpu.launch_module_kernel(BATCH, "bb_embed_unfold_f32", grid(rows * ld / 4, 4), BLOCK as u32, 0, &mut a).expect("bb_embed_unfold_f32");
                gpu.gemm_f32(tp(&s.unfold), tp(&s.folded), by_row, rows, d, ld, 1.0, 0.0, false, true).expect("position table of the front");
            }
        }
        for j in 0..m.l {
            unsafe {
                iara_hip::blas::sgemm_strided(gpu.blas(), false, true, 256, d as i32, d as i32, 1.0, 0.0,
                    tp(&s.tab).0 as *const f32, d as i32, off(tp(&s.folded), j * d).0 as *const f32, ld as i32,
                    off(by_byte, j * 256 * d).0 as *mut f32, d as i32).expect("byte table of the front");
            }
        }
    }

    /// Buffers of block `i` (shared by every block in recompute mode).
    fn lb(&self, i: usize) -> &LayerBufs {
        let s = self.bs();
        &s.layers[if s.recompute { 0 } else { i }]
    }

    pub(crate) fn rms<'a>(nl: &'a NormLayer) -> &'a iara_nn::norm::RmsNorm {
        match nl {
            NormLayer::RMS(r) => r,
            NormLayer::LN(_) => panic!("batched step needs RMSNorm"),
        }
    }

    fn launch_liquid(kernel: &'static str, blocks: usize, a: &mut Args, gpu: &mut GpuContext) {
        unsafe { gpu.launch_module_kernel(LIQUID, kernel, blocks as u32, BLOCK as u32, 0, a).expect(kernel); }
    }

    /// Liquid layer of block `i`: `n1` -> `[z | g | a]` -> state h and
    /// `y = h * silu(g)` -> `tmp`. Input channel 0 is a constant 1 (the biases).
    /// The state h is F32; in the 16-bit modes `qkv` and `attn_h` hold the
    /// 16-bit operands of the products and the scan computes in F32.
    fn liquid_forward(&self, i: usize, m: &Dims, gpu: &mut GpuContext) {
        let (s, l, at) = (self.bs(), self.lb(i), &self.blocks[i].attention);
        let mut a = Args::new().ptr(tp(&l.n1).0).dim(m.n).dim(m.d).f32(1.0);
        Self::launch_liquid(kernel!(m.prec, "liquid_set_channel0"), grid(m.n, 1) as usize, &mut a, gpu);
        unsafe { gemm_plan::fwd(gpu, m.prec, tp(&l.n1), self.mat(m.prec, &at.q_proj.weight), tp(&l.qkv), m.n, 3 * m.s, m.d, m.parts[LIQ_IN].fwd); }
        let mut a = Args::new()
            .ptr(tp(&l.qkv).0).ptr(self.liquid_const_dev.0).ptr(tp(&l.lse).0).ptr(Self::op(m, &l.attn, &l.attn_h).0)
            .dim(m.b).dim(m.t).dim(m.s);
        Self::launch_liquid(kernel!(m.prec, "liquid_fwd"), m.b * m.s.div_ceil(m.wave), &mut a, gpu);
        unsafe { gemm_plan::fwd(gpu, m.prec, Self::op(m, &l.attn, &l.attn_h), self.mat(m.prec, &at.out_proj.weight), tp(&s.tmp), m.n, m.d, m.s, m.parts[LIQ_OUT].fwd); }
    }

    /// Backward of [`liquid_forward`](Self::liquid_forward): `dx` -> weight
    /// gradients and `dn` (zero in the constant channel).
    fn liquid_backward(&self, i: usize, m: &Dims, beta: f32, gpu: &mut GpuContext) {
        let (s, l, at) = (self.bs(), self.lb(i), &self.blocks[i].attention);
        let (dx, dn) = (Self::op(m, &s.dx, &s.dx_h), tp(&s.dn));
        // 16-bit modes: dY goes through `dn` (free here) and d[z|g|a] through `qkv_h`.
        let (dy, d_in) = (Self::op(m, &s.d_attn, &s.dn), Self::op(m, &s.d_qkv, &s.qkv_h));
        unsafe {
            let (o, b) = s.dw_target(m, 4 * i + 3, gp(&at.out_proj.weight), beta);
            gemm_plan::dw(gpu, m.prec, dx, Self::op(m, &l.attn, &l.attn_h), o, m.n, m.d, m.s, m.parts[LIQ_OUT].dw, b);
            gemm_plan::dx(gpu, m.prec, dx, self.mat(m.prec, &at.out_proj.weight), dy, m.n, m.d, m.s, m.parts[LIQ_OUT].dx);
        }
        let mut a = Args::new()
            .ptr(tp(&l.qkv).0).ptr(self.liquid_const_dev.0).ptr(tp(&l.lse).0).ptr(dy.0)
            .ptr(d_in.0).dim(m.b).dim(m.t).dim(m.s);
        Self::launch_liquid(kernel!(m.prec, "liquid_bwd"), m.b * m.s.div_ceil(m.wave), &mut a, gpu);
        unsafe {
            let (o, b) = s.dw_target(m, 4 * i + 4, gp(&at.q_proj.weight), beta);
            gemm_plan::dw(gpu, m.prec, d_in, tp(&l.n1), o, m.n, 3 * m.s, m.d, m.parts[LIQ_IN].dw, b);
            gemm_plan::dx(gpu, m.prec, d_in, self.mat(m.prec, &at.q_proj.weight), dn, m.n, 3 * m.s, m.d, m.parts[LIQ_IN].dx);
        }
        let mut a = Args::new().ptr(dn.0).dim(m.n).dim(m.d).f32(0.0);
        Self::launch_liquid(kernel!(m.prec, "liquid_set_channel0"), grid(m.n, 1) as usize, &mut a, gpu);
    }

    /// Attention of one block on the matrix cores. The buffer of the rotated F32
    /// Q|K|V holds its two bf16 layouts instead: rows, then four positions side by side.
    fn mfma_forward(&self, m: &Dims, k: &MfmaKernels, l: &LayerBufs, gpu: &mut GpuContext) {
        let s = self.bs();
        let (xr, xt) = mfma_layouts(m, l);
        unsafe {
            let mut a = Args::new()
                .ptr(tp(&s.qkv_h).0).ptr(xr.0).ptr(xt.0).ptr(self.rope_cos_dev.0).ptr(self.rope_sin_dev.0)
                .dim(m.n).dim(m.t).dim(m.h).dim(m.kv).dim(m.dh);
            gpu.launch_module_kernel(MFMA, "fm_rope_pack", grid(m.n * m.ld / 8, 1), BLOCK as u32, 0, &mut a).expect("fm_rope_pack");
            let mut a = Args::new()
                .ptr(xr.0).ptr(xt.0).ptr(tp(&l.attn).0).ptr(tp(&l.attn_h).0).ptr(tp(&l.lse).0)
                .dim(m.b).dim(m.t).dim(m.h).dim(m.kv).f32(m.scale);
            let name = if m.win > 0 { a = a.dim(m.win); k.2[0] } else { k.1[0] };
            gpu.launch_module_kernel(MFMA, name, (m.n * m.h / k.3[0]) as u32, 64, 0, &mut a).expect("fm_fwd");
        }
    }

    /// Backward of [`mfma_forward`](Self::mfma_forward): from the bf16 gradient of
    /// the attention output in `dn` to the bf16 gradient of Q|K|V in `qkv_h`.
    fn mfma_backward(&self, m: &Dims, k: &MfmaKernels, l: &LayerBufs, gpu: &mut GpuContext) {
        let s = self.bs();
        let (xr, xt) = mfma_layouts(m, l);
        let (g, gt, dx) = (tp(&s.dn), tp(&s.d_attn), tp(&s.qkv_h));
        let (cos, sin) = (self.rope_cos_dev, self.rope_sin_dev);
        unsafe {
            let mut a = Args::new().ptr(g.0).ptr(gt.0).dim(m.n).dim(m.d);
            gpu.launch_module_kernel(MFMA, "fm_pack_rows", grid(m.n * m.d / 4, 1), BLOCK as u32, 0, &mut a).expect("fm_pack_rows");
            let mut a = Args::new()
                .ptr(xr.0).ptr(xt.0).ptr(tp(&l.attn).0).ptr(g.0).ptr(tp(&l.lse).0).ptr(tp(&s.rdot).0).ptr(dx.0).ptr(cos.0).ptr(sin.0)
                .dim(m.b).dim(m.t).dim(m.h).dim(m.kv).f32(m.scale);
            let name = if m.win > 0 { a = a.dim(m.win); k.2[1] } else { k.1[1] };
            gpu.launch_module_kernel(MFMA, name, (m.n * m.h / k.3[1]) as u32, 64, 0, &mut a).expect("fm_bwd_row");
            let mut a = Args::new()
                .ptr(xr.0).ptr(xt.0).ptr(g.0).ptr(gt.0).ptr(tp(&l.lse).0).ptr(tp(&s.rdot).0).ptr(dx.0).ptr(cos.0).ptr(sin.0)
                .dim(m.b).dim(m.t).dim(m.h).dim(m.kv).f32(m.scale);
            let name = if m.win > 0 { a = a.dim(m.win); k.2[2] } else { k.1[2] };
            gpu.launch_module_kernel(MFMA, name, (m.n * m.kv / k.3[2]) as u32, 64, 0, &mut a).expect("fm_bwd_col");
        }
    }

    /// Block `i`: `tmp` (+ the pending residual) -> `tmp`. With `replay`, the
    /// block input comes from `block_in[i]` and the last projection is skipped.
    fn block_forward(&self, i: usize, m: &Dims, replay: bool, gpu: &mut GpuContext) {
        let s = self.bs();
        let l = self.lb(i);
        let blk = &self.blocks[i];
        let (n1, n2) = (Self::rms(&blk.norm1), Self::rms(&blk.norm2));
        let null = GpuPtr::null();
        let x_in = tp(&s.block_in[i]);
        let tmp = tp(&s.tmp);
        let enter = self.config.arch.enter(i, self.blocks.len());
        let stored = replay || matches!(enter, Enter::Down(_));
        if stored && m.prec != Precision::F32 {
            // The stored block input is F32.
            Self::add_norm(m, null, x_in, true, null, tp(&l.n1), wp(&n1.weight), tp(&l.rstd1), n1.eps, gpu);
        } else if stored {
            Self::add_norm(m, x_in, null, true, null, tp(&l.n1), wp(&n1.weight), tp(&l.rstd1), n1.eps, gpu);
        } else {
            let (res, rows) = if let Enter::Up(l) = enter {
                (self.scale_means(l), true)
            } else if i > 0 {
                (tp(&self.lb(i - 1).resid), true)
            } else {
                // 16-bit modes: the table output and the front bias arrive as one F32 residual.
                match self.memory.as_ref().and_then(|x| x.front_residual()) {
                    Some(p) => (p, true),
                    None => (tp(&s.beff), false),
                }
            };
            Self::add_norm(m, tmp, res, rows, x_in, tp(&l.n1), wp(&n1.weight), tp(&l.rstd1), n1.eps, gpu);
        }
        let liquid = self.config.is_liquid(i);
        if liquid {
            self.liquid_forward(i, m, gpu);
        }
        let at = &blk.attention;
        if !liquid { unsafe {
            gemm_plan::fwd(gpu, m.prec, tp(&l.n1), self.mat(m.prec, &at.q_proj.weight), Self::op(m, &l.qkv, &s.qkv_h), m.n, m.ld, m.d, m.parts[QKV].fwd);
            if let Some(k) = m.mfma {
                self.mfma_forward(m, k, l, gpu);
            } else {
                let (rope, heads) = match m.prec {
                    Precision::F32 => ("bb_rope_qk_f32", m.h + m.kv),
                    Precision::Fp16 => ("bb_rope_qk_f16", m.h + 2 * m.kv),
                    Precision::Bf16 => ("bb_rope_qk_bf16", m.h + 2 * m.kv),
                };
                let mut a = Args::new();
                if m.prec != Precision::F32 { a = a.ptr(tp(&s.qkv_h).0); }
                let mut a = a
                    .ptr(tp(&l.qkv).0).ptr(self.rope_cos_dev.0).ptr(self.rope_sin_dev.0)
                    .dim(m.n).dim(m.t).dim(m.h).dim(m.kv).dim(m.dh);
                gpu.launch_module_kernel(BATCH, rope, grid(m.n * heads * m.dh / 2, 4), BLOCK as u32, 0, &mut a)
                    .expect("bb_rope_qk_f32");
                if m.half_scores {
                    // The rotated Q|K|V rounded to fp16; `qkv_h` is free once the rotation has read it.
                    Self::narrow(m, tp(&l.qkv), tp(&s.qkv_h), m.n * m.ld, gpu);
                    let mut a = Args::new()
                        .ptr(tp(&l.qkv).0).ptr(tp(&s.qkv_h).0).ptr(tp(&l.attn).0).ptr(tp(&l.lse).0)
                        .dim(m.b).dim(m.t).dim(m.h).dim(m.kv).f32(m.scale).dim(m.win);
                    gpu.launch_module_kernel(FLASH, HALF_SCORES[(m.win > 0) as usize][0], (m.b * m.h * m.tiles) as u32, m.wave as u32, 0, &mut a)
                        .expect("flash_half_fwd");
                } else {
                let mut a = Args::new()
                    .ptr(tp(&l.qkv).0).ptr(tp(&l.attn).0).ptr(tp(&l.lse).0)
                    .dim(m.b).dim(m.t).dim(m.h).dim(m.kv).f32(m.scale);
                let k = FLASH_KERNELS.iter().find(|k| k.0 == m.dh).unwrap();
                let name = if m.win > 0 { a = a.dim(m.win); k.2[0] } else { k.1[0] };
                gpu.launch_module_kernel(FLASH, name, (m.b * m.h * m.tiles) as u32, m.wave as u32, 0, &mut a)
                    .expect("flash_train_fwd");
                }
                if m.prec != Precision::F32 {
                    Self::narrow(m, tp(&l.attn), tp(&l.attn_h), m.n * m.d, gpu);
                }
            }
            gemm_plan::fwd(gpu, m.prec, Self::op(m, &l.attn, &l.attn_h), self.attention_out(m.prec, i), tmp, m.n, m.d, m.d, m.parts[OUT].fwd);
            self.parallel_forward(i, m, tp(&l.n1), gpu);
        } }
        Self::add_norm(m, tmp, x_in, true, tp(&l.resid), tp(&l.n2), wp(&n2.weight), tp(&l.rstd2), n2.eps, gpu);
        let MlpBlock::Swiglu(mlp) = &blk.mlp else { panic!("batched step needs SwiGLU") };
        unsafe {
            gemm_plan::fwd(gpu, m.prec, tp(&l.n2), self.mat(m.prec, &mlp.gate_proj.weight), tp(&l.gu), m.n, 2 * m.ff, m.d, m.parts[GATE_UP].fwd);
            let mut a = Args::new().ptr(tp(&l.gu).0).ptr(tp(&l.hidden).0).dim(m.n).dim(m.ff);
            gpu.launch_module_kernel(BATCH, kernel!(m.prec, "bb_swiglu"), grid(m.n * m.ff / 4, 4), BLOCK as u32, 0, &mut a)
                .expect("bb_swiglu_f32");
            if !replay {
                gemm_plan::fwd(gpu, m.prec, tp(&l.hidden), self.mat(m.prec, &mlp.down_proj.weight), tmp, m.n, m.d, m.ff, m.parts[DOWN].fwd);
            }
        }
    }

    /// Forward of a whole batch up to the per-sample losses and weights.
    ///
    /// `training`: take the next control row of the window, write `d_logits`
    /// and the step record. Otherwise (held-out evaluation) the sample mean
    /// losses are added to the evaluation accumulator and nothing is recorded.
    fn forward_impl(&mut self, io: &BatchInput, stress: &StressArgs, training: bool, gpu: &mut GpuContext) {
        let m = self.all_dims(io.batch, io.seq_len, gpu);
        self.last_batch = Some(*io);
        self.last_weighted = stress.weighted();
        self.prepare_front(&m[0], training, gpu);
        self.forward_body(&m, io, stress, training, gpu);
    }

    fn forward_body(&self, dims: &[Dims; LEVELS], io: &BatchInput, stress: &StressArgs, training: bool, gpu: &mut GpuContext) {
        let m = &dims[0];
        let s = self.bs();
        let null = GpuPtr::null();
        let ctl = if training { s.ctl } else { null };
        let side = self.arch.as_ref().map_or(null, |a| a.side_of(io, training));
        self.unfold_embedding(m, io, ctl, gpu);
        unsafe {
            gemm_plan::fwd(gpu, m.prec, tp(&s.unfold), Self::op(m, &s.folded, &s.folded_h), tp(&s.tmp), m.n, m.d, m.l * m.d, m.parts[FRONT].fwd);
        }
        if let Some((mem, t)) = self.memory.as_ref().and_then(|m| m.tables.as_ref().map(|t| (m, t))) {
            let step = if training { self.adam_step_dev } else { null };
            mem.look_up(io, ctl, step, gpu);
            let (h, y) = t.operands();
            unsafe { gemm_plan::fwd(gpu, m.prec, h, self.mat(m.prec, &t.proj), y, m.n, m.d, MEM_WIDTH, m.parts[MEM].fwd); }
            mem.add_to_front(m.n, tp(&s.tmp), tp(&s.beff), gpu);
        }
        for i in 0..self.blocks.len() {
            match self.config.arch.enter(i, self.blocks.len()) {
                Enter::Same => {}
                Enter::Up(l) => self.scale_up(l, &dims[l], &dims[l + 1], io.seq_len, tp(&self.lb(i - 1).resid), ctl, side, gpu),
                Enter::Down(l) => self.scale_down(l, &dims[l], &dims[l + 1], io.seq_len, tp(&self.lb(i - 1).resid), tp(&s.block_in[i]), ctl, side, gpu),
            }
            self.block_forward(i, &dims[self.level(i)], false, gpu);
        }
        let last = self.lb(self.blocks.len() - 1);
        Self::add_norm(m, tp(&s.tmp), tp(&last.resid), true, tp(&s.x_final), tp(&s.n_final),
            wp(&self.final_norm.weight), tp(&s.rstd_final), self.final_norm.eps, gpu);
        let v = BrasaConfig::VOCAB_SIZE;
        unsafe {
            gemm_plan::fwd(gpu, m.prec, tp(&s.n_final), self.mat(m.prec, &self.head.weight), tp(&s.logits), m.n, v, m.d, m.parts[HEAD].fwd);
            if let Some(mem) = &self.memory { mem.add_to_logits(io, ctl, tp(&s.n_final), tp(&s.logits), gpu); }
            let d_logits = if training { tp(&s.d_logits) } else { null };
            if self.arch.as_ref().is_some_and(|a| a.hippo.is_some()) {
                self.recall(m.prec, io, tp(&s.n_final), tp(&s.logits), ctl, side, tp(&s.loss_rows), d_logits, s.ls(m), m.wave, gpu);
            } else if let Some(gate) = self.arch.as_ref().and_then(|a| a.copy.as_ref()) {
                self.copier_mix(gate, m.prec, io, tp(&s.logits), ctl, side, tp(&s.loss_rows), d_logits, s.ls(m), m.wave, gpu);
            } else {
                let mut a = Args::new()
                    .ptr(tp(&s.logits).0).ptr(io.target.0).ptr(ctl.0).ptr(tp(&s.loss_rows).0).ptr(d_logits.0).ptr(s.ls(m).0)
                    .dim(m.n).dim(m.t).dim(io.stride).dim(v).f32(1.0 / m.t as f32);
                gpu.launch_module_kernel(BATCH, kernel!(m.prec, "bb_ce"), m.n.div_ceil(BLOCK / m.wave) as u32, BLOCK as u32, 0, &mut a)
                    .expect("bb_ce_f32");
            }
            let (state, ring, w, code) = if training {
                (tp(&s.state), tp(&s.ring), tp(&s.weights), stress.code)
            } else {
                (tp(&s.eval_state), null, null, 1 << 12)
            };
            let mut a = Args::new()
                .ptr(tp(&s.loss_rows).0).ptr(tp(&s.sample_loss).0).ptr(state.0).ptr(w.0)
                .ptr(tp(&s.mask_tab).0).ptr(tp(&s.ref_tab).0).ptr(ring.0).ptr(ctl.0)
                .dim(m.b).dim(m.t).i32(code).f32(stress.p0).f32(stress.p1).f32(stress.p2)
                .f32(stress.ema_alpha).f32(stress.gate_factor);
            gpu.launch_module_kernel(BATCH, "bb_loss_stress_f32", 1, BLOCK as u32, 0, &mut a)
                .expect("bb_loss_stress_f32");
            if training && stress.weighted() {
                let mut a = Args::new().ptr(tp(&s.d_logits).0).ptr(tp(&s.weights).0).dim(m.b).dim(m.t * v);
                gpu.launch_module_kernel(BATCH, kernel!(m.prec, "bb_scale_by_sample"), grid(m.n * v, 4), BLOCK as u32, 0, &mut a)
                    .expect("bb_scale_by_sample_f32");
            }
        }
        // The batch is answered and scored: the hippocampus may write from it now.
        self.memorise(io, training, ctl, side, tp(&s.loss_rows), gpu);
        // The batch is scored: its bytes may enter the counts now.
        if let (true, Some(mem)) = (training, &self.memory) {
            if !mem.frozen { mem.add_counts(io, ctl, gpu); }
        }
    }

    /// Training forward of the next step of the window.
    pub fn forward_batch(&mut self, io: &BatchInput, stress: &StressArgs, gpu: &mut GpuContext) {
        self.forward_impl(io, stress, true, gpu);
    }

    /// Sum over `n_windows` consecutive samples of the mean loss per sample,
    /// forward only, in batches of at most `batch`. One scalar D2H.
    pub fn eval_batches(&mut self, input: GpuPtr, target: GpuPtr, stride: usize, seq_len: usize,
                        n_windows: usize, batch: usize, gpu: &mut GpuContext) -> f32 {
        self.ensure_batch(batch.min(n_windows), seq_len, 1, gpu);
        unsafe { gpu.fill_f32(tp(&self.bs().eval_state), 0.0, STATE_WORDS).expect("zero eval state"); }
        let full = self.dims(batch, seq_len, gpu);
        self.prepare_front(&full, false, gpu);
        let mut k = 0;
        while k < n_windows {
            let b = batch.min(n_windows - k);
            let at = |p: GpuPtr| GpuPtr((p.0 as usize + k * stride) as *mut c_void);
            let io = BatchInput { input: at(input), target: at(target), stride, batch: b, seq_len };
            let m = self.all_dims(b, seq_len, gpu);
            self.forward_body(&m, &io, &StressArgs::OFF, false, gpu);
            k += b;
        }
        let mut out = [0.0f32; 1];
        unsafe { gpu.copy_d2h(tp(&self.bs().eval_state), &mut out).expect("D2H eval loss"); }
        out[0]
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm_backward(m: &Dims, dy: GpuPtr, x: GpuPtr, g: GpuPtr, rstd: GpuPtr, dx: GpuPtr, part: GpuPtr,
                     part_dx: GpuPtr, dx_h: GpuPtr, acc: bool, gpu: &mut GpuContext) {
        let (chunk, nb) = (m.chunk, m.nb);
        let mut a = Args::new()
            .ptr(dy.0).ptr(x.0).ptr(g.0).ptr(rstd.0).ptr(dx.0).ptr(part.0).ptr(part_dx.0).ptr(dx_h.0)
            .dim(m.n).dim(m.d).dim(chunk).i32(acc as i32);
        // Opt-in: rows of up to 32 * wave channels keep the column sums in registers
        // (same bits on gfx1030 / ROCm 7.2.1, no LDS). Off: the kernel of origin/main.
        let (name, lds) = if m.fast && m.d <= 32 * m.wave { (kernel!(m.prec, "bb_rmsnorm_bwd_reg"), 0) } else { (kernel!(m.prec, "bb_rmsnorm_bwd"), 2 * m.d * 4) };
        unsafe {
            gpu.launch_module_kernel(BATCH, name, nb as u32, m.wave as u32, lds as u32, &mut a).expect("bb_rmsnorm_bwd");
        }
    }

    /// Backward of the last [`forward_batch`](Self::forward_batch).
    ///
    /// Gradients of every parameter are written (or added to the existing
    /// ones when `accumulate`). They are sums over the batch of the weighted
    /// per-sample mean-loss gradients: the normalisation factor is applied by
    /// [`optimizer_step_batch`](Self::optimizer_step_batch).
    pub fn backward_batch(&mut self, accumulate: bool, gpu: &mut GpuContext) {
        let io = self.last_batch.expect("backward_batch before forward_batch");
        assert!(!accumulate || self.arch.is_none(), "gradient accumulation is not supported with architecture pieces");
        let dims = self.all_dims(io.batch, io.seq_len, gpu);
        let m = dims[0];
        let s = self.bs();
        let beta = if accumulate { 1.0 } else { 0.0 };
        let v = BrasaConfig::VOCAB_SIZE;
        let nl = self.blocks.len();
        let nb = m.nb;
        let d = m.d;
        let segs = 2 * nl + 2 + 2 * self.config.arch.coarse;
        let seg = |k: usize| off(tp(&s.part), k * nb * d);
        let side = self.arch.as_ref().map_or(GpuPtr::null(), |a| a.side_of(&io, true));
        let null = GpuPtr::null();
        let (dx, dn) = (tp(&s.dx), tp(&s.dn));
        let half = m.prec != Precision::F32;
        // dX as an operand of the products, and where its copy is written.
        let dxp = Self::op(&m, &s.dx, &s.dx_h);
        let dxh = if half { dxp } else { null };

        if self.arch.is_some() {
            self.copier_backward(&io, if self.last_weighted { tp(&s.weights) } else { null }, gpu);
            self.recall_backward(&io, if self.last_weighted { tp(&s.weights) } else { null }, gpu);
        }
        // ── Head and final norm ─────────────────────────────────────
        unsafe {
            let (o, b) = s.dw_target(&m, 0, gp(&self.head.weight), beta);
            gemm_plan::dw(gpu, m.prec, tp(&s.d_logits), tp(&s.n_final), o, m.n, v, m.d, m.parts[HEAD].dw, b);
            gemm_plan::dx(gpu, m.prec, tp(&s.d_logits), self.mat(m.prec, &self.head.weight), dn, m.n, v, m.d, m.parts[HEAD].dx);
        }
        if let Some(mem) = &self.memory { mem.logits_backward(m.n, tp(&s.d_logits), tp(&s.n_final), dn, accumulate, gpu); }
        Self::norm_backward(&m, dn, tp(&s.x_final), wp(&self.final_norm.weight), tp(&s.rstd_final), dx,
            seg(2 * nl), null, dxh, false, gpu);

        // ── Blocks, last to first ───────────────────────────────────
        for i in (0..nl).rev() {
            let m = dims[self.level(i)];
            let (dx, dxp, dxh) = self.level_dx(m.level, m.prec);
            if s.recompute {
                self.block_forward(i, &m, true, gpu);
            }
            let l = self.lb(i);
            let blk = &self.blocks[i];
            let (n1, n2) = (Self::rms(&blk.norm1), Self::rms(&blk.norm2));
            let MlpBlock::Swiglu(mlp) = &blk.mlp else { panic!("batched step needs SwiGLU") };
            unsafe {
                let (o, b) = s.dw_target(&m, 4 * i + 1, gp(&mlp.down_proj.weight), beta);
                gemm_plan::dw(gpu, m.prec, dxp, tp(&l.hidden), o, m.n, m.d, m.ff, m.parts[DOWN].dw, b);
                gemm_plan::dx(gpu, m.prec, dxp, self.mat(m.prec, &mlp.down_proj.weight), tp(&s.d_hidden), m.n, m.d, m.ff, m.parts[DOWN].dx);
                let mut a = Args::new().ptr(tp(&l.gu).0).ptr(tp(&s.d_hidden).0).ptr(tp(&s.d_gu).0).dim(m.n).dim(m.ff);
                gpu.launch_module_kernel(BATCH, kernel!(m.prec, "bb_swiglu_bwd"), grid(m.n * m.ff / 4, 4), BLOCK as u32, 0, &mut a)
                    .expect("bb_swiglu_bwd_f32");
                let (o, b) = s.dw_target(&m, 4 * i + 2, gp(&mlp.gate_proj.weight), beta);
                gemm_plan::dw(gpu, m.prec, tp(&s.d_gu), tp(&l.n2), o, m.n, 2 * m.ff, m.d, m.parts[GATE_UP].dw, b);
                gemm_plan::dx(gpu, m.prec, tp(&s.d_gu), self.mat(m.prec, &mlp.gate_proj.weight), dn, m.n, 2 * m.ff, m.d, m.parts[GATE_UP].dx);
            }
            Self::norm_backward(&m, dn, tp(&l.resid), wp(&n2.weight), tp(&l.rstd2), dx, seg(2 * i + 1), null, dxh, true, gpu);

            let at = &blk.attention;
            self.parallel_backward(i, &m, tp(&l.n1), dxp, gpu);
            let fk = FLASH_KERNELS.iter().find(|k| k.0 == m.dh).unwrap();
            if self.config.is_liquid(i) {
                self.liquid_backward(i, &m, beta, gpu);
            } else { unsafe {
                let (o, b) = s.dw_target(&m, 4 * i + 3, gp(&at.out_proj.weight), beta);
                gemm_plan::dw(gpu, m.prec, dxp, Self::op(&m, &l.attn, &l.attn_h), o, m.n, m.d, m.d, m.parts[OUT].dw, b);
                // 16-bit modes: through `dn`, which is free here, to the F32 input of the attention kernels.
                gemm_plan::dx(gpu, m.prec, dxp, self.attention_out(m.prec, i), if half { dn } else { tp(&s.d_attn) },
                    m.n, m.d, m.d, m.parts[OUT].dx);
                if let Some(k) = m.mfma {
                    self.mfma_backward(&m, k, l, gpu);
                } else {
                    if half {
                        let k = if m.prec == Precision::Fp16 { "bb_widen_f16" } else { "bb_widen_bf16" };
                        let mut a = Args::new().ptr(dn.0).ptr(tp(&s.d_attn).0).dim(m.n * m.d);
                        gpu.launch_module_kernel(BATCH, k, grid(m.n * m.d, 4), BLOCK as u32, 0, &mut a).expect("bb_widen");
                    }
                    if m.half_scores {
                        // fp16 rotated Q|K|V again (the forward's copy is gone); dO in fp16 is still in `dn`.
                        Self::narrow(&m, tp(&l.qkv), tp(&s.qkv_h), m.n * m.ld, gpu);
                        let names = HALF_SCORES[(m.win > 0) as usize];
                        let mut a = Args::new()
                            .ptr(tp(&l.qkv).0).ptr(tp(&s.qkv_h).0).ptr(tp(&l.attn).0).ptr(tp(&s.d_attn).0).ptr(dn.0)
                            .ptr(tp(&l.lse).0).ptr(tp(&s.rdot).0).ptr(tp(&s.d_qkv).0).ptr(self.rope_cos_dev.0).ptr(self.rope_sin_dev.0)
                            .dim(m.b).dim(m.t).dim(m.h).dim(m.kv).f32(m.scale).dim(m.win);
                        gpu.launch_module_kernel(FLASH, names[1], (m.b * m.h * m.tiles) as u32, m.wave as u32, 0, &mut a)
                            .expect("flash_half_bwd_row");
                        let mut a = Args::new()
                            .ptr(tp(&l.qkv).0).ptr(tp(&s.qkv_h).0).ptr(tp(&s.d_attn).0).ptr(dn.0)
                            .ptr(tp(&l.lse).0).ptr(tp(&s.rdot).0).ptr(tp(&s.d_qkv).0).ptr(self.rope_cos_dev.0).ptr(self.rope_sin_dev.0)
                            .dim(m.b).dim(m.t).dim(m.h).dim(m.kv).f32(m.scale).dim(m.win);
                        gpu.launch_module_kernel(FLASH, names[2], (m.b * m.kv * m.tiles) as u32, m.wave as u32, 0, &mut a)
                            .expect("flash_half_bwd_col");
                    } else {
                    let mut a = Args::new()
                        .ptr(tp(&l.qkv).0).ptr(tp(&l.attn).0).ptr(tp(&s.d_attn).0).ptr(tp(&l.lse).0)
                        .ptr(tp(&s.rdot).0).ptr(tp(&s.d_qkv).0).ptr(self.rope_cos_dev.0).ptr(self.rope_sin_dev.0)
                        .dim(m.b).dim(m.t).dim(m.h).dim(m.kv).f32(m.scale);
                    let name = if m.win > 0 { a = a.dim(m.win); fk.2[1] } else { fk.1[1] };
                    gpu.launch_module_kernel(FLASH, name, (m.b * m.h * m.tiles) as u32, m.wave as u32, 0, &mut a)
                        .expect("flash_train_bwd_row");
                    let mut a = Args::new()
                        .ptr(tp(&l.qkv).0).ptr(tp(&s.d_attn).0).ptr(tp(&l.lse).0).ptr(tp(&s.rdot).0)
                        .ptr(tp(&s.d_qkv).0).ptr(self.rope_cos_dev.0).ptr(self.rope_sin_dev.0)
                        .dim(m.b).dim(m.t).dim(m.h).dim(m.kv).f32(m.scale);
                    let grid_col = (m.b * m.kv * m.tiles) as u32;
                    if let Some(split) = col_split(m.dh, m.wave, m.h / m.kv, m.win > 0).filter(|_| self.col_split) {
                        // Both halves take the reach as their last argument.
                        a = a.dim(m.win);
                        for name in split {
                            gpu.launch_module_kernel(FLASH, name, grid_col, m.wave as u32, 0, &mut a)
                                .expect("flash_train_bwd_col (split)");
                        }
                    } else {
                        let name = if m.win > 0 { a = a.dim(m.win); fk.2[2] } else { fk.1[2] };
                        gpu.launch_module_kernel(FLASH, name, grid_col, m.wave as u32, 0, &mut a)
                            .expect("flash_train_bwd_col");
                    }
                    }
                    if half {
                        Self::narrow(&m, tp(&s.d_qkv), tp(&s.qkv_h), m.n * m.ld, gpu);
                    }
                }
                let d_qkv = Self::op(&m, &s.d_qkv, &s.qkv_h);
                let (o, b) = s.dw_target(&m, 4 * i + 4, gp(&at.q_proj.weight), beta);
                gemm_plan::dw(gpu, m.prec, d_qkv, tp(&l.n1), o, m.n, m.ld, m.d, m.parts[QKV].dw, b);
                gemm_plan::dx(gpu, m.prec, d_qkv, self.mat(m.prec, &at.q_proj.weight), dn, m.n, m.ld, m.d, m.parts[QKV].dx);
            } }
            self.parallel_join(i, &m, gpu);
            let part_dx = if i == 0 { seg(segs - 1) } else { null };
            Self::norm_backward(&m, dn, tp(&s.block_in[i]), wp(&n1.weight), tp(&l.rstd1), dx, seg(2 * i), part_dx, dxh, true, gpu);
            match self.config.arch.enter(i, nl) {
                Enter::Same => {}
                Enter::Down(l) => self.scale_down_backward(l, &dims[l], &dims[l + 1], io.seq_len, seg(2 * nl + 2 + 2 * l), side, gpu),
                Enter::Up(l) => self.scale_up_backward(l, &dims[l], &dims[l + 1], io.seq_len, seg(2 * nl + 1 + 2 * l), side, gpu),
            }
        }

        if let Some((mem, t)) = self.memory.as_ref().and_then(|m| m.tables.as_ref().map(|t| (m, t))) {
            mem.gate_backward(m.n, dx, accumulate, gpu);
            let (dy, dh) = t.gradients();
            unsafe {
                let (o, b) = s.dw_target(&m, 4 * nl + 3, gp(&t.proj), beta);
                gemm_plan::dw(gpu, m.prec, dy, t.operands().0, o, m.n, m.d, MEM_WIDTH, m.parts[MEM].dw, b);
                gemm_plan::dx(gpu, m.prec, dy, self.mat(m.prec, &t.proj), dh, m.n, m.d, MEM_WIDTH, m.parts[MEM].dx);
            }
            let ls = if half { tp(&s.loss_scale) } else { null };
            mem.table_backward(m.n, m.t, ls, gpu);
        }

        // ── Front: folded matrix, embedding, then the shared reductions ─
        let e = &self.embed;
        let acc = accumulate as i32;
        let lc = m.l * m.d;
        unsafe {
            let (o, _) = s.dw_target(&m, 4 * nl + 1, tp(&s.d_folded), 0.0);
            gemm_plan::dw(gpu, m.prec, dxp, tp(&s.unfold), o, m.n, m.d, lc, m.parts[FRONT].dw, 0.0);
            // The unfolded input is no longer needed: its buffer takes dU.
            gemm_plan::dx(gpu, m.prec, dxp, Self::op(&m, &s.folded, &s.folded_h), tp(&s.unfold), m.n, m.d, lc, m.parts[FRONT].dx);
            let max_seq = if e.use_pos { e.pos_embed.shape()[0] } else { 0 };
            let mut a = Args::new()
                .ptr(tp(&s.unfold).0).ptr(dn.0).ptr(gp(&e.pos_embed).0).ptr(tp(&s.d_logits).0)
                .ptr(io.input.0).ptr(s.ctl.0)
                .dim(m.b).dim(m.t).dim(max_seq).dim(io.stride).dim(m.d).dim(m.l).i32(acc);
            gpu.launch_module_kernel(BATCH, kernel!(m.prec, "bb_fold"), grid(m.n * m.d + max_seq * m.d + m.n * 256, 4), BLOCK as u32, 0, &mut a)
                .expect("bb_fold_f32");
            // Gradient per byte value: one-hot^T @ d(embedding).
            let (o, _) = s.dw_target(&m, 4 * nl + 2, tp(&s.g_tab), 0.0);
            gemm_plan::dw(gpu, m.prec, tp(&s.d_logits), dn, o, m.n, 256, m.d, m.parts[HEAD].dw, 0.0);
            // Partial weight gradients of every product -> gradients, one launch.
            // A 16-bit batch outside the plan ran every product as one part.
            if (m.planned || half) && s.sum_chunks > 0 {
                let mut a = Args::new().ptr(s.sum_tab.0).dim(if m.planned { i32::MAX as usize } else { 1 }).i32(acc);
                gpu.launch_module_kernel(BATCH, kernel!(m.prec, "bb_sum_parts"), s.sum_chunks as u32, BLOCK as u32, 0, &mut a)
                    .expect("bb_sum_parts_f32");
            }
            self.unfold_gain_gradients(gpu);
            gpu.gemm_f32(wp(&self.conv.gate.weight), tp(&s.d_folded), tp(&s.d_wall), 3 * m.d, lc, m.d, 1.0, 0.0, true, false)
                .expect("conv dW");
            gpu.gemm_f32(tp(&s.d_folded), tp(&s.wall), gp(&self.conv.gate.weight), m.d, 3 * m.d, lc, 1.0, beta, false, true)
                .expect("gate dW");
            let mut a = Args::new().ptr(tp(&s.part).0).ptr(s.seg_dst.0).dim(segs).dim(nb).dim(m.d).i32(acc);
            gpu.launch_module_kernel(BATCH, "bb_partial_reduce_f32", (segs * m.d).div_ceil(BLOCK / m.wave) as u32, BLOCK as u32, 0, &mut a)
                .expect("bb_partial_reduce_f32");
            let c0 = &self.conv.convs[0].weight;
            let mut a = Args::new()
                .ptr(wp(c0).0).ptr(gp(c0).0).ptr(tp(&s.d_wall).0).ptr(tp(&s.sdx).0)
                .ptr(wp(&e.embed_table).0).ptr(wp(&e.proj.weight).0).ptr(tp(&s.g_tab).0)
                .ptr(gp(&e.embed_table).0).ptr(gp(&e.proj.weight).0)
                .dim(e.byte_embed_dim).dim(m.d).i32(m.ks).i32(acc);
            let kk: usize = self.conv.convs.iter().map(|c| c.kernel_size).sum();
            let total = m.d * m.d * (kk + 3) + 4 * m.d + (e.byte_embed_dim + 8) * m.d + 256 * e.byte_embed_dim;
            gpu.launch_module_kernel(BATCH, "bb_front_finish", grid(total, 4), BLOCK as u32, 0, &mut a)
                .expect("bb_front_finish");
        }
    }

    /// Normalise (factor of the step record), clip and apply AdamW: three
    /// launches. Learning rate and clip limit come from the control row. A
    /// step in which no sample trained changes nothing. In the 16-bit modes the
    /// loss scale is removed here, and an overflow skips the step.
    pub fn optimizer_step_batch(&mut self, beta1: f32, beta2: f32, eps: f32, wd: f32, gpu: &mut GpuContext) {
        self.optimizer_range(0, self.arena.len, beta1, beta2, eps, wd, gpu);
        if let Some(mem) = &self.memory {
            let s = self.bs();
            mem.optimizer_step(tp(&s.opt), s.ctl, beta1, beta2, eps, gpu);
            let io = self.last_batch.expect("optimizer step before a forward");
            mem.update_owners(io.batch * io.seq_len, gpu);
            mem.add_seen(io.batch * io.seq_len, gpu);
        }
    }

    /// Backward and optimizer step of the count coefficient alone: every other
    /// parameter keeps its value (mixing fitted after training).
    pub fn mixer_step_batch(&mut self, beta1: f32, beta2: f32, eps: f32, wd: f32, gpu: &mut GpuContext) {
        let io = self.last_batch.expect("mixer_step_batch before forward_batch");
        let s = self.bs();
        let mem = self.memory.as_ref().expect("mixer_step_batch needs a memory");
        let c = mem.counts.as_ref().expect("mixer_step_batch needs the count memory");
        mem.logits_backward(io.batch * io.seq_len, tp(&s.d_logits), tp(&s.n_final), GpuPtr::null(), false, gpu);
        let at = (c.alpha_w.weight().ptr() as usize - self.arena.weights.ptr() as usize) / 4;
        self.optimizer_range(at, self.arena.len - at, beta1, beta2, eps, wd, gpu);
    }

    #[allow(clippy::too_many_arguments)]
    fn optimizer_range(&self, at: usize, len: usize, beta1: f32, beta2: f32, eps: f32, wd: f32, gpu: &mut GpuContext) {
        let s = self.bs();
        let ar = &self.arena;
        let np = len.div_ceil(SUMSQ_CHUNK);
        self.weights_changed();
        let ls = if s.prec == Precision::F32 { GpuPtr::null() } else { tp(&s.loss_scale) };
        unsafe {
            let mut a = Args::new().ptr(off(tp(&ar.grads), at).0).ptr(tp(&s.state).0).ptr(ls.0).ptr(tp(&s.opt_part).0).dim(len).dim(SUMSQ_CHUNK);
            gpu.launch_module_kernel(BATCH, "bb_flat_sumsq", np as u32, BLOCK as u32, 0, &mut a).expect("bb_flat_sumsq");
            let mut a = Args::new()
                .ptr(tp(&s.opt_part).0).ptr(tp(&s.state).0).ptr(s.ctl.0).ptr(self.adam_step_dev.0)
                .ptr(tp(&s.opt).0).ptr(tp(&s.ring).0).ptr(ls.0).dim(np).f32(beta1).f32(beta2).f32(wd)
                .i32(s.prec.grow_every()).f32(s.prec.max_scale());
            gpu.launch_module_kernel(BATCH, "bb_opt_prepare", 1, BLOCK as u32, 0, &mut a).expect("bb_opt_prepare");
            let mut a = Args::new()
                .ptr(off(tp(&ar.weights), at).0).ptr(off(tp(&ar.grads), at).0).ptr(off(tp(&ar.m), at).0).ptr(off(tp(&ar.v), at).0)
                .ptr(tp(&s.opt).0).dim(len).f32(beta1).f32(beta2).f32(eps);
            // Off (default): the scalar kernel of origin/main. Opt-in: 16-byte accesses when
            // the segment starts on a multiple of 4, else the same helper one element at a
            // time (`bb_adamw_one`), so a step never mixes the two roundings.
            let (name, blocks) = match (self.fast_train_kernels, at.is_multiple_of(4)) {
                (false, _) => ("bb_flat_adamw", grid(len, 16)),
                (true, true) => ("bb_flat_adamw4", grid(len.div_ceil(4), 4)),
                (true, false) => ("bb_flat_adamw1", grid(len, 16)),
            };
            gpu.launch_module_kernel(BATCH, name, blocks, BLOCK as u32, 0, &mut a).expect("bb_flat_adamw");
        }
    }

    /// Multiply the stored gradient by the step's normalisation factor (one
    /// launch). Only for consumers that read gradients from memory (Garimpo);
    /// F32 only, because it neither removes the loss scale nor checks overflow.
    pub fn normalise_grads_batch(&mut self, gpu: &mut GpuContext) {
        assert_eq!(self.precision, Precision::F32, "normalise_grads_batch needs F32 products");
        let factor = off(tp(&self.bs().state), 11);
        unsafe { gpu.scale_by_dev_scalar(self.arena.grads(), factor, self.arena.len).expect("normalise gradients"); }
    }

    /// Forward only, for measurements: per-sample loss sums stay on the device
    /// (read them with [`sample_losses`](Self::sample_losses)).
    pub fn forward_eval(&mut self, io: &BatchInput, gpu: &mut GpuContext) {
        self.ensure_batch(io.batch, io.seq_len, 1, gpu);
        let m = self.all_dims(io.batch, io.seq_len, gpu);
        self.prepare_front(&m[0], false, gpu);
        self.forward_body(&m, io, &StressArgs::OFF, false, gpu);
    }

    /// Logits of rows `first..first + count` of the last forward, row after row (one D2H in F32).
    pub fn logits_rows(&self, first: usize, count: usize, out: &mut [f32], gpu: &mut GpuContext) {
        let v = BrasaConfig::VOCAB_SIZE;
        let s = self.bs();
        if s.prec != Precision::F32 {
            for (k, o) in out[..count * v].chunks_exact_mut(v).enumerate() { self.logits_row(first + k, o, gpu) }
            return;
        }
        let at = byte_off(tp(&s.logits), first * v * 4);
        unsafe { gpu.copy_d2h(at, &mut out[..count * v]).expect("D2H logits rows"); }
    }

    /// Logits `[256]` of row `n = b * T + t` of the last forward (one D2H).
    pub fn logits_row(&self, n: usize, out: &mut [f32], gpu: &mut GpuContext) {
        let v = BrasaConfig::VOCAB_SIZE;
        let s = self.bs();
        let at = byte_off(tp(&s.logits), n * v * s.prec.bytes());
        if s.prec == Precision::F32 {
            unsafe { gpu.copy_d2h(at, &mut out[..v]).expect("D2H logits row"); }
            return;
        }
        // Two 16-bit values per float slot.
        let mut raw = [0.0f32; BrasaConfig::VOCAB_SIZE / 2];
        unsafe { gpu.copy_d2h(at, &mut raw).expect("D2H logits row"); }
        for (i, o) in out[..v].iter_mut().enumerate() {
            let h = (raw[i / 2].to_bits() >> (16 * (i % 2))) as u16;
            *o = s.prec.widen(h);
        }
    }

    /// Loss of every position and, if asked, the logits of the last position
    /// of one forward-only batch (evaluation tools: device-to-host copies).
    pub fn eval_rows(&mut self, io: &BatchInput, rows: &mut [f32], last_logits: Option<&mut [f32]>, gpu: &mut GpuContext) {
        self.ensure_batch(io.batch, io.seq_len, 1, gpu);
        let m = self.all_dims(io.batch, io.seq_len, gpu);
        self.prepare_front(&m[0], false, gpu);
        self.forward_body(&m, io, &StressArgs::OFF, false, gpu);
        let s = self.bs();
        unsafe {
            gpu.copy_d2h(tp(&s.loss_rows), &mut rows[..m[0].n]).expect("D2H loss rows");
        }
        if let Some(l) = last_logits { self.logits_row(m[0].n - 1, l, gpu); }
    }

    /// Forward-only batch, then `out[b] = sum_t weights[b * T + t] * loss(b, t)`
    /// for every sample, written to the device array `out` (`B` floats).
    /// `weights` is a device `[B, T]` F32 array (1 on the scored target bytes,
    /// 0 elsewhere scores a continuation by its total negative log-likelihood
    /// in nats). No device-to-host copy: the caller reads `out` once.
    pub fn weighted_losses(&mut self, io: &BatchInput, weights: GpuPtr, out: GpuPtr, gpu: &mut GpuContext) {
        self.forward_eval(io, gpu);
        let s = self.bs();
        let mut a = Args::new()
            .ptr(tp(&s.loss_rows).0).ptr(weights.0).ptr(out.0)
            .dim(io.batch).dim(io.seq_len);
        unsafe {
            gpu.launch_module_kernel(BATCH, "bb_weighted_sum_f32", io.batch as u32, BLOCK as u32, 0, &mut a)
                .expect("bb_weighted_sum_f32");
        }
    }

    /// Per-sample loss sums of the last batch (diagnostics: one D2H).
    pub fn sample_losses(&self, batch: usize) -> Vec<f32> {
        self.bs().sample_loss.to_host_f32().expect("D2H sample losses")[..batch].to_vec()
    }

    /// Loss of every row `b * T + t` of the last forward (diagnostics: one D2H).
    pub fn row_losses(&self, n: usize) -> Vec<f32> {
        self.bs().loss_rows.to_host_f32().expect("D2H row losses")[..n].to_vec()
    }

    /// Joint projection `[z | g | a logit]`, `n` rows of `3 * S`, of liquid
    /// block `i` in the last forward (diagnostics: one D2H).
    pub fn liquid_projection(&self, i: usize, n: usize) -> Vec<f32> {
        assert!(self.config.is_liquid(i) && !self.recompute_blocks, "block {i} keeps no liquid activations");
        self.lb(i).qkv.to_host_f32().expect("D2H liquid projection")[..n * 3 * self.config.liquid_dim()].to_vec()
    }

    /// Per-sample weights of the last batch (diagnostics: one D2H).
    pub fn sample_weights(&self, batch: usize) -> Vec<f32> {
        self.bs().weights.to_host_f32().expect("D2H sample weights")[..batch].to_vec()
    }

    /// `[scale, 1 / scale, steps since the last change, skipped steps]` of the
    /// 16-bit modes (diagnostics and tests: one D2H).
    pub fn loss_scale_state(&self) -> Vec<f32> {
        self.bs().loss_scale.to_host_f32().expect("D2H loss scale")[..4].to_vec()
    }

    /// Device blocks of the resumable state: Adam step `[1]`, loss scale `[8]`, stress `[16]`.
    pub(crate) fn scalar_blocks(&self) -> (GpuPtr, GpuPtr, GpuPtr) {
        (self.adam_step_dev, tp(&self.bs().loss_scale), tp(&self.bs().state))
    }

    /// Set the loss scale (tests). `scale` must be a power of two.
    pub fn set_loss_scale(&mut self, scale: f32) {
        let s = self.batch.as_mut().expect("ensure_batch first");
        s.loss_scale.upload_f32(&[scale, 1.0 / scale, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).expect("H2D loss scale");
    }

    /// Stress/step state on the device (diagnostics and tests).
    pub fn batch_state_dev(&self) -> GpuPtr {
        tp(&self.bs().state)
    }
}
