//! Whole-batch forward and backward of a Qwen2-style model, with LoRA
//! adapters on a frozen base or with every weight trainable.
//!
//! # One step
//!
//! ```text
//! forward(batch)            losses per token [B, T] + d(loss_n)/d(h_n), unweighted
//!   (optional)              a kernel reads `loss_rows_dev()`, writes `weights_dev()`
//! backward(accumulate)      weighted gradients of the trainable parameters
//! optimizer_step(..)        / sum of weights, clip, AdamW
//! ```
//!
//! The per-token weights are plain device memory, `[B, T]` F32, row-major,
//! entry `(b, t)` weighting the loss of predicting token `t + 1` of sample `b`.
//! `forward` fills them with 1, or with the loss mask of the data. The loss
//! that is optimised is `sum(w * l) / sum(w)`, also across accumulated
//! micro-batches. Changing them between the two calls is free for LoRA. With a
//! trainable output matrix set [`QwenModel::dynamic_weights`] first: the output
//! gradient is then formed in `backward` (one more pass over the logits).
//!
//! # Memory
//!
//! - Frozen weights have no gradient and no optimizer state.
//! - Logits exist for `logit_rows` rows at a time.
//! - `stored_layers` blocks keep their activations; the others keep only their
//!   input and are recomputed in the backward.
//! - Attention never materialises the `T x T` scores (`flash_ft.hip`).
//!
//! # F16
//!
//! With [`Precision::F16`] (LoRA only) the frozen matrices and every operand of
//! a matrix product are F16 (products are accumulated in F32 by rocBLAS); the
//! residual stream, attention, norms, losses and the optimizer stay F32, and
//! the adapters have F32 master copies. Gradients carry a scale
//! ([`GRAD_SCALE_F16`]) that the optimizer divides out and halves on overflow.

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::ffi;
use iara_hip::kernel::Args;
use iara_hip::memory::DeviceBuffer;
use iara_train::Rng;

use crate::arch::{Arch, DOWN, GATE_UP, OUT, PROJ, QKV};
use crate::half::{f16_to_f32, f32_to_f16};

const KERNELS: &str = "qwen_ft";
const ATTENTION: &str = "flash_ft";
const BLOCK: usize = 256;
/// Elements per block of the gradient-norm pass (fixed: deterministic sums).
const SUMSQ_CHUNK: usize = 8192;
/// Floats per step record, see `ft_opt_prepare`.
pub const RECORD: usize = 8;
/// Initial gradient scale with F16 matrix products. Scales 1 to 256 gave the
/// same gradient error on Qwen2.5-0.5B, so nothing is lost at the small end; 64
/// overflowed once in 200 steps.
pub const GRAD_SCALE_F16: f32 = 1.0;

/// Attention kernels per head width: `(d_head, waves per block, forward, row, column)`.
pub const FLASH: [(usize, usize, &str, &str, &str); 4] = [
    (8, 1, "flash_ft_fwd_dh8", "flash_ft_bwd_row_dh8", "flash_ft_bwd_col_dh8"),
    (32, 1, "flash_ft_fwd_dh32", "flash_ft_bwd_row_dh32", "flash_ft_bwd_col_dh32"),
    (64, 2, "flash_ft_fwd_dh64", "flash_ft_bwd_row_dh64", "flash_ft_bwd_col_dh64"),
    (128, 4, "flash_ft_fwd_dh128", "flash_ft_bwd_row_dh128", "flash_ft_bwd_col_dh128"),
];

/// Launch a kernel of `qwen_ft.hip`: name, blocks, block size, LDS bytes, arguments.
macro_rules! launch {
    ($gpu:expr, $name:expr, $grid:expr, $block:expr, $lds:expr, $args:expr) => {{
        let name: &'static str = $name;
        let mut a = $args;
        unsafe { $gpu.launch_module_kernel(KERNELS, name, $grid, $block as u32, $lds as u32, &mut a).expect(name) }
    }};
}

// ── Options ─────────────────────────────────────────────────────────

/// Element type of the matrix products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// Everything F32.
    F32,
    /// Matrix products in F16 (LoRA only).
    F16,
}

/// LoRA hyper-parameters. The adapter adds `alpha / rank * B @ A` to a weight.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraSpec {
    /// Rank of every adapter.
    pub rank: usize,
    /// Scale numerator.
    pub alpha: f32,
    /// Which of [`PROJ`] get an adapter.
    pub targets: [bool; 7],
}

impl LoraSpec {
    /// Parse a comma-separated list of projection names (`all`, `attn`, `mlp` allowed).
    pub fn parse_targets(list: &str) -> Result<[bool; 7], String> {
        let mut t = [false; 7];
        for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            match name {
                "all" => t = [true; 7],
                "attn" => t[..4].fill(true),
                "mlp" => t[4..].fill(true),
                _ => {
                    let i = PROJ.iter().position(|p| *p == name || p.strip_suffix("_proj") == Some(name))
                        .ok_or_else(|| format!("unknown projection '{name}' (known: {}, all, attn, mlp)", PROJ.join(", ")))?;
                    t[i] = true;
                }
            }
        }
        if t.contains(&true) { Ok(t) } else { Err("no LoRA target given".into()) }
    }

    /// Names of the chosen projections.
    pub fn target_names(&self) -> Vec<&'static str> {
        PROJ.iter().zip(self.targets).filter(|x| x.1).map(|x| *x.0).collect()
    }
}

/// What is trained.
#[derive(Clone, Debug, PartialEq)]
pub enum Method {
    /// Low-rank adapters on a frozen base.
    Lora(LoraSpec),
    /// Every weight, optionally without the embedding matrix.
    Full {
        /// Train the (tied) embedding too.
        train_embed: bool,
    },
    /// Nothing: a reference model that is only run forward.
    Frozen,
}

/// Everything that fixes the device memory of a model.
#[derive(Clone, Debug)]
pub struct Options {
    /// What is trained.
    pub method: Method,
    /// Element type of the matrix products.
    pub precision: Precision,
    /// Samples per micro-batch.
    pub batch: usize,
    /// Tokens per sample.
    pub seq: usize,
    /// Rows of logits computed at a time.
    pub logit_rows: usize,
    /// Blocks that keep their activations (`None`: as many as the budget allows).
    pub stored_layers: Option<usize>,
    /// Largest share of the card's memory that may be in use, everything included.
    pub budget: f64,
}

/// A micro-batch on the device: sample `b` reads `tok[starts[b] ..= starts[b] + T]`.
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    /// Token ids (i32).
    pub tok: GpuPtr,
    /// One byte per token, 0 = never a training target (null: all count).
    pub mask: GpuPtr,
    /// First token of each sample (i32, `[B]`).
    pub starts: GpuPtr,
    /// Samples.
    pub b: usize,
    /// Positions per sample.
    pub t: usize,
}

// ── Signals from a reference model ──────────────────────────────────

/// Per-token comparison with a reference model, `[B, T]` F32 each, in nats.
/// None of them depends on the token that actually follows.
pub struct Signals {
    kl: Buf,
    hs: Buf,
    hr: Buf,
    chosen: Buf,
    /// `[running mean, started, rows raised in this step, mean signal of this step]`.
    alarm: Buf,
}

impl Signals {
    /// Buffers for `rows` tokens per micro-batch.
    pub fn new(rows: usize) -> Result<Self, String> {
        Ok(Self { kl: alloc(4 * rows)?, hs: alloc(4 * rows)?, hr: alloc(4 * rows)?, chosen: alloc(4 * rows)?, alarm: alloc(16)? })
    }

    /// KL(reference || model).
    pub fn kl_dev(&self) -> GpuPtr { p(&self.kl) }

    /// Entropy of the model.
    pub fn model_entropy_dev(&self) -> GpuPtr { p(&self.hs) }

    /// Entropy of the reference.
    pub fn reference_entropy_dev(&self) -> GpuPtr { p(&self.hr) }

    /// Alarm state, see `ft_alarm_weights`.
    pub fn alarm_dev(&self) -> GpuPtr { p(&self.alarm) }

    /// Multiply by `gain` the weights of the tokens whose KL is above the
    /// running mean of earlier steps. Nothing is raised during warm-up.
    #[allow(clippy::too_many_arguments)]
    pub fn raise_alarmed(&self, m: &QwenModel, b: &Batch, gain: f32, alpha: f32, warmup: bool, first: bool, gpu: &mut GpuContext) {
        launch!(gpu, "ft_alarm_weights", 1, BLOCK, 0,
            Args::new().ptr(p(&self.kl).0).ptr(m.weights_dev().0).ptr(p(&self.alarm).0).dim(b.b * b.t)
                .f32(gain).f32(alpha).i32(warmup as i32).i32(first as i32));
    }

    /// Multiply by `gain` the weights of exactly `count` random tokens.
    pub fn raise_random(&self, m: &QwenModel, b: &Batch, gain: f32, count: usize, seed: u32, gpu: &mut GpuContext) {
        let n = b.b * b.t;
        launch!(gpu, "ft_random_rows", n.div_ceil(BLOCK / gpu.wave_size() as usize) as u32, BLOCK, 0,
            Args::new().ptr(m.weights_dev().0).ptr(p(&self.chosen).0).dim(n).dim(count).u32(seed));
        launch!(gpu, "ft_raise_rows", grid(n, 1), BLOCK, 0,
            Args::new().ptr(m.weights_dev().0).ptr(p(&self.chosen).0).dim(n).f32(gain));
    }
}

// ── Memory plan ─────────────────────────────────────────────────────

/// Device bytes by purpose. Computed before anything is allocated.
#[derive(Clone, Debug)]
pub struct MemoryPlan {
    /// Model weights.
    pub weights: usize,
    /// Trainable parameters that are not model weights, gradients, Adam moments.
    pub training: usize,
    /// Buffers shared by all blocks.
    pub shared: usize,
    /// Block inputs, kept for every block.
    pub inputs: usize,
    /// Activations of one stored block.
    pub per_stored: usize,
    /// Blocks with stored activations (at least one slot is always allocated).
    pub stored: usize,
}

impl MemoryPlan {
    /// Total bytes.
    pub fn total(&self) -> usize {
        self.weights + self.training + self.shared + self.inputs + self.per_stored * self.slots()
    }

    fn slots(&self) -> usize { self.stored.max(1) }

    /// One line in MiB.
    pub fn summary(&self) -> String {
        let m = |b: usize| b >> 20;
        format!("{} MiB = weights {} + optimizer and adapters {} + shared buffers {} + block inputs {} + activations {} ({} stored x {})",
            m(self.total()), m(self.weights), m(self.training), m(self.shared), m(self.inputs),
            m(self.per_stored * self.slots()), self.stored, m(self.per_stored))
    }

    fn new(a: &Arch, o: &Options, n_train: usize, r_max: usize) -> Self {
        let es = esize(o.precision);
        let full = matches!(o.method, Method::Full { .. });
        let n = o.batch * o.seq;
        let h_rows = n * a.heads;
        let (d, ld, f) = (a.d, a.ld(), a.ff);
        let half = o.precision == Precision::F16;
        // tmp, nrm, dn; hidden; z; dx, d_attn, x_final; d_qkv; rdot; rstd_final, loss, weights
        let mut shared = es * n * (3 * d + f + r_max) + 4 * n * (3 * d + ld + 3) + 4 * h_rows
            + es * o.logit_rows.min(n) * a.vocab + 4 * a.seq_table(o.seq);
        if half { shared += es * n * (ld + d); }
        if full { shared += 4 * part_blocks(n) * ld.max(d); }
        let frozen = o.method == Method::Frozen;
        // dn; dx, d_attn; d_qkv; rdot exist only for a backward.
        if frozen { shared -= es * n * d + 4 * n * (2 * d + ld) + 4 * h_rows; }
        Self {
            weights: es * a.n_mat() + 4 * a.n_vec(),
            training: if full { 12 * n_train } else { (16 + 1 + if half { 4 } else { 0 }) * n_train },
            shared,
            inputs: 4 * n * if frozen { 2 } else { a.layers } * (d + 1),
            per_stored: 4 * (n * (ld + 2 * d + 1) + h_rows) + es * n * 2 * f,
            stored: 0,
        }
    }
}

impl Arch {
    /// Elements of the two RoPE tables for `t` positions.
    fn seq_table(&self, t: usize) -> usize { t * self.dh() }
}

fn esize(p: Precision) -> usize { if p == Precision::F16 { 2 } else { 4 } }

/// Rows per block of the RMSNorm backward and the number of blocks.
fn norm_chunks(n: usize) -> (usize, usize) {
    let chunk = n.div_ceil(1024).max(4);
    (chunk, n.div_ceil(chunk))
}

fn part_blocks(n: usize) -> usize { norm_chunks(n).1 }

// ── Small device helpers ────────────────────────────────────────────

type Buf = DeviceBuffer<u8>;

fn alloc(bytes: usize) -> Result<Buf, String> {
    let b = Buf::alloc(bytes.max(16)).map_err(|e| format!("allocating {} MiB: {e}", bytes >> 20))?;
    let st = unsafe { ffi::hipMemset(b.as_ptr() as *mut c_void, 0, bytes.max(16)) };
    if st != 0 { return Err(format!("hipMemset failed: {st}")); }
    Ok(b)
}

fn p(b: &Buf) -> GpuPtr { GpuPtr(b.as_ptr() as *mut c_void) }

fn at(q: GpuPtr, bytes: usize) -> GpuPtr { GpuPtr((q.0 as usize + bytes) as *mut c_void) }

/// Blocks for a grid-stride kernel over `n` items, `per_thread` items each.
fn grid(n: usize, per_thread: usize) -> u32 { n.div_ceil(BLOCK * per_thread).max(1) as u32 }

// ── Parameters ──────────────────────────────────────────────────────

/// Adapter of one projection group: `A [r, K]` and `B [M, r]`, where `r` is
/// rank x number of targeted projections of the group. `B` is zero outside the
/// blocks (rows of projection i) x (rank columns i).
#[derive(Clone, Debug)]
struct Adapter {
    a: usize,
    b: usize,
    r: usize,
    /// `(index into PROJ, first row, rows)` per rank block.
    blocks: Vec<(usize, usize, usize)>,
}

#[derive(Clone, Debug)]
struct Site {
    w: usize,
    m: usize,
    k: usize,
    adapter: Option<Adapter>,
}

/// One LoRA factor pair as stored in the trainable buffer.
#[derive(Clone, Debug)]
pub struct AdapterTensor {
    /// Block index.
    pub layer: usize,
    /// Index into [`PROJ`].
    pub proj: usize,
    /// `[rank, in]` offset of A (row-major, contiguous).
    pub a: usize,
    /// Offset of the first element of B; rows are `b_stride` apart.
    pub b: usize,
    /// Elements between rows of B.
    pub b_stride: usize,
    /// Output features.
    pub out: usize,
    /// Input features.
    pub inp: usize,
}

struct LayerBufs {
    qkv: Buf,
    lse: Buf,
    attn: Buf,
    resid: Buf,
    rstd2: Buf,
    gu: Buf,
}

/// Model, trainable parameters, optimizer state and all work buffers.
pub struct QwenModel {
    /// Shapes.
    pub arch: Arch,
    /// Options it was built with.
    pub opts: Options,
    /// Planned device memory.
    pub plan: MemoryPlan,
    /// The caller changes the weights between `forward` and `backward`
    /// (only matters when the output matrix is trained).
    pub dynamic_weights: bool,
    half: bool,
    es: usize,
    sites: Vec<[Site; 4]>,

    // Weights: matrices (element type of the products), vectors (F32). In full
    // training both are one buffer.
    mats: Buf,
    vecs: Option<Buf>,

    // Trainable buffer: adapters, or the model weights from `train_from` on.
    n_train: usize,
    n_decay: usize,
    train_from: usize,
    adapters: Option<Buf>,
    adapters_half: Option<(Buf, Buf)>,
    grad: Buf,
    m: Buf,
    v: Buf,
    mask: Option<Buf>,
    sumsq: Buf,
    opt: Buf,
    step: Buf,
    state: Buf,
    eval_state: Buf,

    rope_cos: Buf,
    rope_sin: Buf,

    block_in: Vec<Buf>,
    rstd1: Vec<Buf>,
    slots: Vec<LayerBufs>,
    x_final: Buf,
    rstd_final: Buf,
    tmp: Buf,
    nrm: Buf,
    dn: Buf,
    hidden: Buf,
    z: Buf,
    qkv_half: Option<Buf>,
    attn_half: Option<Buf>,
    dx: Buf,
    d_attn: Buf,
    d_qkv: Buf,
    rdot: Buf,
    logits: Buf,
    loss_rows: Buf,
    weights: Buf,
    part: Option<Buf>,
    last: Option<Batch>,
}

impl QwenModel {
    /// Allocate a model with zero weights. Fails before allocating when the
    /// plan does not fit the memory budget.
    pub fn new(arch: Arch, opts: Options, gpu: &mut GpuContext) -> Result<Self, String> {
        arch.check()?;
        if opts.seq > arch.max_seq { return Err(format!("sequence length {} > {}", opts.seq, arch.max_seq)); }
        let half = opts.precision == Precision::F16;
        let es = esize(opts.precision);
        if half && matches!(opts.method, Method::Full { .. }) {
            return Err("F16 matrix products are only supported for LoRA".into());
        }
        let (n, d, ld, f) = (opts.batch * opts.seq, arch.d, arch.ld(), arch.ff);
        let rows = opts.logit_rows.min(n).max(1);

        // ── Trainable parameters ──
        let mut sites = Vec::with_capacity(arch.layers);
        let (mut len, mut r_max) = (0usize, 0usize);
        for l in 0..arch.layers {
            sites.push([QKV, OUT, GATE_UP, DOWN].map(|s| {
                let (w, m, k) = arch.site(l, s);
                let Method::Lora(spec) = &opts.method else { return Site { w, m, k, adapter: None } };
                let blocks: Vec<_> = (0..7).filter(|&p| spec.targets[p])
                    .map(|p| (p, arch.proj_rows(p))).filter(|x| x.1.0 == s).map(|(p, (_, r0, nr))| (p, r0, nr)).collect();
                if blocks.is_empty() { return Site { w, m, k, adapter: None }; }
                let r = spec.rank * blocks.len();
                r_max = r_max.max(r);
                let a = len;
                let b = a + (r * k).next_multiple_of(4);
                len = b + (m * r).next_multiple_of(4);
                Site { w, m, k, adapter: Some(Adapter { a, b, r, blocks }) }
            }));
        }
        let (n_train, n_decay, train_from) = match opts.method {
            Method::Lora(_) | Method::Frozen => (len, len, 0),
            Method::Full { train_embed } => {
                if !arch.tied && !train_embed { return Err("untied models: the embedding can only be trained together with the rest".into()); }
                let from = if train_embed { 0 } else { arch.vocab * d };
                (arch.n_mat() + arch.n_vec() - from, arch.n_mat() - from, from)
            }
        };

        // ── Memory plan ──
        let mut plan = MemoryPlan::new(&arch, &opts, n_train, r_max);
        let (free, total) = iara_hip::device::mem_info().map_err(|e| e.to_string())?;
        let allowed = ((total as f64 * opts.budget) as usize).saturating_sub(total - free);
        let frozen = opts.method == Method::Frozen;
        plan.stored = match opts.stored_layers {
            _ if frozen => 0,
            Some(s) => s.min(arch.layers),
            None => {
                let rest = allowed.saturating_sub(plan.weights + plan.training + plan.shared + plan.inputs);
                (rest / plan.per_stored).min(arch.layers)
            }
        };
        if plan.total() > allowed {
            return Err(format!("does not fit: needs {}; allowed {} MiB ({:.0} % of {} MiB minus {} MiB in use)",
                plan.summary(), allowed >> 20, opts.budget * 100.0, total >> 20, (total - free) >> 20));
        }

        // ── Buffers ──
        let full = matches!(opts.method, Method::Full { .. });
        let mats = alloc(if full { 4 * (arch.n_mat() + arch.n_vec()) } else { es * arch.n_mat() })?;
        let vecs = if full { None } else { Some(alloc(4 * arch.n_vec())?) };
        let adapters = if full { None } else { Some(alloc(4 * n_train)?) };
        let adapters_half = if half { Some((alloc(2 * n_train)?, alloc(2 * n_train)?)) } else { None };
        let mask = if full || frozen { None } else { Some(alloc(n_train)?) };
        // Rows of the buffers that only a backward uses, and block inputs kept.
        let (nb, kept) = if frozen { (0, arch.layers.min(2)) } else { (n, arch.layers) };
        let h_rows = 4 * n * arch.heads;
        let slot = || -> Result<LayerBufs, String> {
            Ok(LayerBufs {
                qkv: alloc(4 * n * ld)?, lse: alloc(h_rows)?, attn: alloc(4 * n * d)?,
                resid: alloc(4 * n * d)?, rstd2: alloc(4 * n)?, gu: alloc(es * n * 2 * f)?,
            })
        };
        let many = |k: usize, b: usize| (0..k).map(|_| alloc(b)).collect::<Result<Vec<_>, _>>();
        let mut model = Self {
            half, es, sites, mats, vecs, n_train, n_decay, train_from, adapters, adapters_half,
            grad: alloc(4 * n_train)?, m: alloc(4 * n_train)?, v: alloc(4 * n_train)?, mask,
            sumsq: alloc(4 * n_train.div_ceil(SUMSQ_CHUNK))?,
            opt: alloc(32)?, step: alloc(16)?, state: alloc(16)?, eval_state: alloc(16)?,
            rope_cos: alloc(2 * arch.seq_table(opts.seq))?, rope_sin: alloc(2 * arch.seq_table(opts.seq))?,
            block_in: many(kept, 4 * n * d)?, rstd1: many(kept, 4 * n)?,
            slots: (0..plan.slots()).map(|_| slot()).collect::<Result<_, _>>()?,
            x_final: alloc(4 * n * d)?, rstd_final: alloc(4 * n)?,
            tmp: alloc(es * n * d)?, nrm: alloc(es * n * d)?, dn: alloc(es * nb * d)?,
            hidden: alloc(es * n * f)?, z: alloc(es * n * r_max)?,
            qkv_half: if half { Some(alloc(2 * n * ld)?) } else { None },
            attn_half: if half { Some(alloc(2 * n * d)?) } else { None },
            dx: alloc(4 * nb * d)?, d_attn: alloc(4 * nb * d)?, d_qkv: alloc(4 * nb * ld)?, rdot: alloc(4 * nb * arch.heads)?,
            logits: alloc(es * rows * arch.vocab)?, loss_rows: alloc(4 * n)?, weights: alloc(4 * n)?,
            part: if full { Some(alloc(4 * part_blocks(n) * ld.max(d))?) } else { None },
            last: None, dynamic_weights: false, plan, arch, opts,
        };
        model.init_tables(gpu)?;
        Ok(model)
    }

    fn init_tables(&mut self, gpu: &mut GpuContext) -> Result<(), String> {
        // Same expression as the inference path (`init_rope_cache`).
        let (dh, half) = (self.arch.dh(), self.arch.dh() / 2);
        let t = self.opts.seq;
        let (mut c, mut s) = (vec![0.0f32; t * half], vec![0.0f32; t * half]);
        for pos in 0..t {
            for i in 0..half {
                let freq = (-(self.arch.theta.ln()) * (2.0 * i as f32 / dh as f32)).exp();
                let angle = pos as f32 * freq;
                c[pos * half + i] = angle.cos();
                s[pos * half + i] = angle.sin();
            }
        }
        let err = |e: iara_hip::error::HipError| e.to_string();
        unsafe {
            gpu.copy_h2d(&c, p(&self.rope_cos)).map_err(err)?;
            gpu.copy_h2d(&s, p(&self.rope_sin)).map_err(err)?;
            let scale = if self.half { GRAD_SCALE_F16 } else { 1.0 };
            gpu.copy_h2d(&[0.0, 0.0, scale, 0.0], p(&self.state)).map_err(err)?;
        }
        if let Some(mb) = &self.mask {
            let mut mask = vec![0u8; self.n_train];
            let rank = self.lora().expect("mask implies LoRA").rank;
            for s in self.sites.iter().flatten() {
                let Some(ad) = &s.adapter else { continue };
                mask[ad.a..ad.a + ad.r * s.k].fill(1);
                for (i, &(_, r0, nr)) in ad.blocks.iter().enumerate() {
                    for row in r0..r0 + nr {
                        let o = ad.b + row * ad.r + i * rank;
                        mask[o..o + rank].fill(1);
                    }
                }
            }
            unsafe { gpu.copy_h2d_bytes(&mask, p(mb)).map_err(err)?; }
        }
        Ok(())
    }

    /// LoRA hyper-parameters, if this is a LoRA model.
    pub fn lora(&self) -> Option<&LoraSpec> {
        match &self.opts.method { Method::Lora(s) => Some(s), _ => None }
    }

    /// Scale of the adapters (`alpha / rank`).
    fn lora_scale(&self) -> f32 { self.lora().map_or(0.0, |s| s.alpha / s.rank as f32) }

    /// Elements of the trainable buffer (structural zeros of B included).
    pub fn trainable_len(&self) -> usize { self.n_train }

    /// Trained parameters.
    pub fn trainable_params(&self) -> usize {
        match self.lora() {
            None => self.n_train,
            Some(s) => self.adapter_tensors().iter().map(|t| s.rank * (t.inp + t.out)).sum(),
        }
    }

    /// Every adapter pair and its place in the trainable buffer.
    pub fn adapter_tensors(&self) -> Vec<AdapterTensor> {
        let Some(rank) = self.lora().map(|s| s.rank) else { return Vec::new() };
        let mut v = Vec::new();
        for (layer, sites) in self.sites.iter().enumerate() {
            for s in sites {
                let Some(ad) = &s.adapter else { continue };
                for (i, &(proj, r0, out)) in ad.blocks.iter().enumerate() {
                    v.push(AdapterTensor {
                        layer, proj, a: ad.a + i * rank * s.k, b: ad.b + r0 * ad.r + i * rank,
                        b_stride: ad.r, out, inp: s.k,
                    });
                }
            }
        }
        v
    }

    /// Named ranges of the trainable buffer, for tests and diagnostics.
    pub fn groups(&self) -> Vec<(String, std::ops::Range<usize>)> {
        if self.lora().is_some() {
            return self.sites.iter().enumerate().flat_map(|(l, s)| {
                s.iter().zip(["qkv", "o", "gate_up", "down"]).filter_map(move |(s, n)| {
                    let a = s.adapter.as_ref()?;
                    Some([(format!("{l}.{n}.A"), a.a..a.a + a.r * s.k), (format!("{l}.{n}.B"), a.b..a.b + s.m * a.r)])
                }).flatten().collect::<Vec<_>>()
            }).collect();
        }
        self.arch.tensors().into_iter().filter_map(|t| {
            let o = t.off + if t.vector { self.arch.n_mat() } else { 0 };
            let o = o.checked_sub(self.train_from)?;
            Some((t.name, o..o + t.shape.iter().product::<usize>()))
        }).collect()
    }

    // ── Pointers ────────────────────────────────────────────────────

    fn mat(&self, off: usize) -> GpuPtr { at(p(&self.mats), off * self.es) }

    fn vec(&self, off: usize) -> GpuPtr {
        match &self.vecs {
            Some(v) => at(p(v), off * 4),
            None => at(p(&self.mats), (self.arch.n_mat() + off) * 4),
        }
    }

    /// Trainable parameters (F32 master copy).
    pub fn train_dev(&self) -> GpuPtr {
        match &self.adapters { Some(a) => p(a), None => at(p(&self.mats), self.train_from * 4) }
    }

    /// Adapter values used by the matrix products.
    fn adapter(&self, off: usize) -> GpuPtr {
        match &self.adapters_half { Some((w, _)) => at(p(w), off * 2), None => at(self.train_dev(), off * 4) }
    }

    /// Adapter gradients written by the matrix products.
    fn adapter_grad(&self, off: usize) -> GpuPtr {
        match &self.adapters_half { Some((_, g)) => at(p(g), off * 2), None => at(p(&self.grad), off * 4) }
    }

    /// Gradient of model element `off` (matrix offset, or `n_mat` + vector offset).
    fn weight_grad(&self, off: usize) -> GpuPtr { at(p(&self.grad), (off - self.train_from) * 4) }

    /// Set the gradient scale (a power of two; see `GRAD_SCALE_F16`).
    pub fn set_grad_scale(&mut self, scale: f32, gpu: &mut GpuContext) {
        unsafe { gpu.copy_h2d(&[scale], at(p(&self.state), 8)).expect("set gradient scale"); }
    }

    /// Per-token losses of the last forward, nats, F32 `[B, T]`.
    pub fn loss_rows_dev(&self) -> GpuPtr { p(&self.loss_rows) }

    /// Per-token weights read by the next backward, F32 `[B, T]`.
    pub fn weights_dev(&self) -> GpuPtr { p(&self.weights) }

    fn slot(&self, layer: usize) -> &LayerBufs {
        // The last `stored` blocks own a slot; the others share the slot that the
        // backward frees last. When nothing is stored there is one slot for all.
        let first = self.arch.layers - self.plan.stored;
        &self.slots[layer.saturating_sub(first)]
    }

    /// Whether the activations of `layer` are still in its slot after a forward.
    fn is_stored(&self, layer: usize) -> bool {
        let first = self.arch.layers - self.plan.stored;
        // With nothing stored the shared slot still holds the last block.
        layer >= first || (self.plan.stored == 0 && layer + 1 == self.arch.layers)
    }

    fn k(&self, f32_name: &'static str, f16_name: &'static str) -> &'static str {
        if self.half { f16_name } else { f32_name }
    }

    // ── Matrix products ─────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, a: GpuPtr, b: GpuPtr, c: GpuPtr, m: usize, n: usize, k: usize, alpha: f32, beta: f32,
            ta: bool, tb: bool, gpu: &mut GpuContext) {
        unsafe {
            if self.half {
                // Row slices where rocBLAS has a slow kernel for the whole product.
                let parts = if ta { 1 } else { crate::gemm_rules::slices(m, n, k) };
                let c_rows = m.div_ceil(parts);
                for r in (0..m).step_by(c_rows) {
                    gpu.gemm_f16(at(a, r * k * 2), b, at(c, r * n * 2), c_rows.min(m - r), n, k, alpha, beta, ta, tb).expect("GEMM F16");
                }
            } else {
                gpu.gemm_f32(a, b, c, m, n, k, alpha, beta, ta, tb).expect("GEMM F32");
            }
        }
    }

    /// `y = x @ (W + s B A)^T`, bias not included.
    fn site_forward(&self, s: &Site, x: GpuPtr, y: GpuPtr, n: usize, gpu: &mut GpuContext) {
        self.gemm(x, self.mat(s.w), y, n, s.m, s.k, 1.0, 0.0, false, true, gpu);
        if let Some(ad) = &s.adapter {
            let z = p(&self.z);
            self.gemm(x, self.adapter(ad.a), z, n, ad.r, s.k, 1.0, 0.0, false, true, gpu);
            self.gemm(z, self.adapter(ad.b), y, n, s.m, ad.r, self.lora_scale(), 1.0, false, true, gpu);
        }
    }

    /// Whether the input of this product is needed by the backward.
    fn needs_input(&self, s: &Site) -> bool {
        s.adapter.is_some() || self.lora().is_none()
    }

    /// Gradients of the trainable factors, then `dx = dy @ (W + s B A)`.
    /// `dx` may be the buffer of `x`, which is dead once the factors are done.
    #[allow(clippy::too_many_arguments)]
    fn site_backward(&self, s: &Site, x: GpuPtr, dy: GpuPtr, dx: Option<GpuPtr>, n: usize, acc: bool, gpu: &mut GpuContext) {
        let beta = if acc { 1.0 } else { 0.0 };
        if self.lora().is_none() {
            self.gemm(dy, x, self.weight_grad(s.w), s.m, s.k, n, 1.0, beta, true, false, gpu);
        }
        let z = p(&self.z);
        if let Some(ad) = &s.adapter {
            let scale = self.lora_scale();
            self.gemm(x, self.adapter(ad.a), z, n, ad.r, s.k, 1.0, 0.0, false, true, gpu);
            self.gemm(dy, z, self.adapter_grad(ad.b), s.m, ad.r, n, scale, beta, true, false, gpu);
            self.gemm(dy, self.adapter(ad.b), z, n, ad.r, s.m, scale, 0.0, false, false, gpu);
            self.gemm(z, x, self.adapter_grad(ad.a), ad.r, s.k, n, 1.0, beta, true, false, gpu);
        }
        let Some(dx) = dx else { return };
        self.gemm(dy, self.mat(s.w), dx, n, s.k, s.m, 1.0, 0.0, false, false, gpu);
        if let Some(ad) = &s.adapter {
            self.gemm(z, self.adapter(ad.a), dx, n, s.k, ad.r, 1.0, 1.0, false, false, gpu);
        }
    }

    // ── Vector kernels ──────────────────────────────────────────────

    #[allow(clippy::too_many_arguments)]
    fn add_norm(&self, a: GpuPtr, res: GpuPtr, sum: GpuPtr, y: GpuPtr, gain: GpuPtr, rstd: GpuPtr, n: usize, gpu: &mut GpuContext) {
        let waves = BLOCK / gpu.wave_size() as usize;
        launch!(gpu, self.k("ft_add_rmsnorm_f32", "ft_add_rmsnorm_f16"), n.div_ceil(waves) as u32, BLOCK, 0,
            Args::new().ptr(a.0).ptr(res.0).ptr(sum.0).ptr(y.0).ptr(gain.0).ptr(rstd.0).dim(n).dim(self.arch.d).f32(self.arch.eps));
    }

    fn renorm(&self, x: GpuPtr, rstd: GpuPtr, gain: GpuPtr, y: GpuPtr, n: usize, gpu: &mut GpuContext) {
        launch!(gpu, self.k("ft_renorm_f32", "ft_renorm_f16"), grid(n * self.arch.d, 16), BLOCK, 0,
            Args::new().ptr(x.0).ptr(rstd.0).ptr(gain.0).ptr(y.0).dim(n).dim(self.arch.d));
    }

    /// RMSNorm backward; the final norm (`last`) also applies the row weights.
    #[allow(clippy::too_many_arguments)]
    fn norm_backward(&self, dy: GpuPtr, x: GpuPtr, gain_off: usize, rstd: GpuPtr, last: bool, n: usize, acc: bool, gpu: &mut GpuContext) {
        let d = self.arch.d;
        let (chunk, nb) = norm_chunks(n);
        let part = self.part.as_ref().map_or(GpuPtr::null(), p);
        let (w, scale) = if last { (p(&self.weights), at(p(&self.state), 8)) } else { (GpuPtr::null(), GpuPtr::null()) };
        launch!(gpu, self.k("ft_rmsnorm_bwd_f32", "ft_rmsnorm_bwd_f16"), nb as u32, gpu.wave_size(), d * 4,
            Args::new().ptr(dy.0).ptr(x.0).ptr(self.vec(gain_off).0).ptr(rstd.0).ptr(w.0).ptr(scale.0)
                .ptr(p(&self.dx).0).ptr(part.0).dim(n).dim(d).dim(chunk).i32(!last as i32));
        if !part.is_null() { self.reduce_part(gain_off, nb, d, acc, gpu); }
    }

    /// Partial column sums -> gradient of the vector at `off`.
    fn reduce_part(&self, off: usize, nb: usize, width: usize, acc: bool, gpu: &mut GpuContext) {
        let waves = BLOCK / gpu.wave_size() as usize;
        let part = p(self.part.as_ref().expect("full training"));
        launch!(gpu, "ft_reduce_part", width.div_ceil(waves) as u32, BLOCK, 0,
            Args::new().ptr(part.0).ptr(self.weight_grad(self.arch.n_mat() + off).0).dim(nb).dim(width).i32(acc as i32));
    }

    /// F16 copy of an F32 buffer (`x` itself when the products are F32).
    fn narrow(&self, x: GpuPtr, into: GpuPtr, len: usize, gpu: &mut GpuContext) -> GpuPtr {
        if !self.half { return x; }
        launch!(gpu, "ft_f32_to_f16", grid(len, 16), BLOCK, 0, Args::new().ptr(x.0).ptr(into.0).dim(len));
        into
    }

    fn widen(&self, x: GpuPtr, into: GpuPtr, len: usize, gpu: &mut GpuContext) {
        launch!(gpu, "ft_f16_to_f32", grid(len, 16), BLOCK, 0, Args::new().ptr(x.0).ptr(into.0).dim(len));
    }

    fn swiglu(&self, gu: GpuPtr, n: usize, gpu: &mut GpuContext) {
        launch!(gpu, self.k("ft_swiglu_f32", "ft_swiglu_f16"), grid(n * self.arch.ff, 16), BLOCK, 0,
            Args::new().ptr(gu.0).ptr(p(&self.hidden).0).dim(n).dim(self.arch.ff));
    }

    // ── Forward ─────────────────────────────────────────────────────

    /// Block `i`. Input: `nrm` = norm1(block_in[i]). Output: everything the
    /// backward needs, and (unless `replay`) the input of the next block.
    fn block_forward(&self, i: usize, b: &Batch, replay: bool, gpu: &mut GpuContext) {
        let a = &self.arch;
        let n = b.b * b.t;
        let l = self.slot(i);
        let [qkv, out, gate_up, down] = &self.sites[i];
        let (bias, n1, n2) = a.vecs(i);
        // A frozen model keeps two block inputs and alternates between them.
        let keep = |i: usize| i % self.block_in.len();
        let (nrm, tmp, x_in) = (p(&self.nrm), p(&self.tmp), p(&self.block_in[keep(i)]));
        if replay { self.renorm(x_in, p(&self.rstd1[i]), self.vec(n1), nrm, n, gpu); }

        let raw = self.qkv_half.as_ref().map_or(p(&l.qkv), p);
        self.site_forward(qkv, nrm, raw, n, gpu);
        launch!(gpu, self.k("ft_bias_rope_f32", "ft_bias_rope_f16"), grid(n * a.ld() / 2, 16), BLOCK, 0,
            Args::new().ptr(raw.0).ptr(p(&l.qkv).0).ptr(self.vec(bias).0).ptr(p(&self.rope_cos).0).ptr(p(&self.rope_sin).0)
                .dim(n).dim(b.t).dim(a.heads).dim(a.kv).dim(a.dh()));
        self.attention(0, b, l, gpu);
        let attn = self.narrow(p(&l.attn), self.attn_half.as_ref().map_or(GpuPtr::null(), p), n * a.d, gpu);
        self.site_forward(out, attn, tmp, n, gpu);
        self.add_norm(tmp, x_in, p(&l.resid), nrm, self.vec(n2), p(&l.rstd2), n, gpu);
        self.site_forward(gate_up, nrm, p(&l.gu), n, gpu);
        if replay { return; }
        self.swiglu(p(&l.gu), n, gpu);
        self.site_forward(down, p(&self.hidden), tmp, n, gpu);
        let (sum, gain, rstd) = if i + 1 < a.layers {
            (p(&self.block_in[keep(i + 1)]), a.vecs(i + 1).1, p(&self.rstd1[keep(i + 1)]))
        } else {
            (p(&self.x_final), a.final_norm(), p(&self.rstd_final))
        };
        self.add_norm(tmp, p(&l.resid), sum, nrm, self.vec(gain), rstd, n, gpu);
    }

    /// Attention kernel `which`: 0 forward, 1 row backward, 2 column backward.
    fn attention(&self, which: usize, b: &Batch, l: &LayerBufs, gpu: &mut GpuContext) {
        let a = &self.arch;
        let f = FLASH.iter().find(|f| f.0 == a.dh()).expect("checked by Arch::check");
        let wave = gpu.wave_size() as usize;
        let (qkv, attn, lse) = (p(&l.qkv).0, p(&l.attn).0, p(&l.lse).0);
        let (d_attn, d_qkv, rdot) = (p(&self.d_attn).0, p(&self.d_qkv).0, p(&self.rdot).0);
        let (cos, sin) = (p(&self.rope_cos).0, p(&self.rope_sin).0);
        let (name, heads, args) = match which {
            0 => (f.2, a.heads, Args::new().ptr(qkv).ptr(attn).ptr(lse)),
            1 => (f.3, a.heads, Args::new().ptr(qkv).ptr(attn).ptr(d_attn).ptr(lse).ptr(rdot).ptr(d_qkv).ptr(cos).ptr(sin)),
            _ => (f.4, a.kv, Args::new().ptr(qkv).ptr(d_attn).ptr(lse).ptr(rdot).ptr(d_qkv).ptr(cos).ptr(sin)),
        };
        let mut args = args.dim(b.b).dim(b.t).dim(a.heads).dim(a.kv).f32(1.0 / (a.dh() as f32).sqrt());
        unsafe {
            gpu.launch_module_kernel(ATTENTION, name, (b.b * heads * b.t.div_ceil(wave)) as u32, (f.1 * wave) as u32, 0, &mut args)
                .expect(name);
        }
    }

    /// Logits slice by slice: losses, and optionally `d(l_n)/d(h_n)` (into
    /// `dn`, unweighted) and the weighted gradient of the output matrix.
    fn head_pass(&self, b: &Batch, dh: bool, de: bool, acc: bool, gpu: &mut GpuContext) {
        self.head_pass_with(b, dh, de, acc, None, gpu);
    }

    /// [`head_pass`](Self::head_pass) that also compares each slice with the
    /// logits of a reference model whose `body` has run on the same batch.
    fn head_pass_with(&self, b: &Batch, dh: bool, de: bool, acc: bool, reference: Option<(&QwenModel, &Signals)>, gpu: &mut GpuContext) {
        let a = &self.arch;
        let (n, d, v) = (b.b * b.t, a.d, a.vocab);
        let rows = self.opts.logit_rows.min(self.opts.batch * self.opts.seq);
        let waves = BLOCK / gpu.wave_size() as usize;
        let (w, lg) = (self.mat(a.head_off()), p(&self.logits));
        if de {
            launch!(gpu, "ft_scale_rows", grid(n * d, 4), BLOCK, 0,
                Args::new().ptr(p(&self.nrm).0).ptr(p(&self.weights).0).ptr(p(&self.tmp).0).dim(n).dim(d));
        }
        for r0 in (0..n).step_by(rows) {
            let r = rows.min(n - r0);
            let row = |q: &Buf| at(p(q), r0 * d * self.es);
            self.gemm(row(&self.nrm), w, lg, r, v, d, 1.0, 0.0, false, true, gpu);
            if let Some((m, s)) = reference {
                let rd = m.arch.d;
                m.gemm(at(p(&m.nrm), r0 * rd * m.es), m.mat(m.arch.head_off()), p(&m.logits), r, v, rd, 1.0, 0.0, false, true, gpu);
                launch!(gpu, self.k("ft_signal_f32", "ft_signal_f16"), r.div_ceil(waves) as u32, BLOCK, 0,
                    Args::new().ptr(lg.0).ptr(p(&m.logits).0).ptr(p(&s.kl).0).ptr(p(&s.hs).0).ptr(p(&s.hr).0).dim(r0).dim(r).dim(v));
            }
            launch!(gpu, self.k("ft_ce_f32", "ft_ce_f16"), r.div_ceil(waves) as u32, BLOCK, 0,
                Args::new().ptr(lg.0).ptr(b.tok.0).ptr(b.starts.0).ptr(p(&self.loss_rows).0)
                    .dim(r0).dim(r).dim(b.t).dim(v).i32((dh || de) as i32));
            if dh { self.gemm(lg, w, row(&self.dn), r, d, v, 1.0, 0.0, false, false, gpu); }
            if de {
                let beta = if acc || r0 > 0 { 1.0 } else { 0.0 };
                self.gemm(lg, row(&self.tmp), self.weight_grad(a.head_off()), v, d, r, 1.0, beta, true, false, gpu);
            }
        }
    }

    fn trains_head(&self) -> bool { matches!(self.opts.method, Method::Full { train_embed: true }) }

    /// Everything up to the final norm (`nrm`).
    fn body(&self, b: &Batch, gpu: &mut GpuContext) {
        assert!(b.b * b.t <= self.opts.batch * self.opts.seq && b.t <= self.opts.seq, "batch {}x{} exceeds the buffers", b.b, b.t);
        let (a, n) = (&self.arch, b.b * b.t);
        launch!(gpu, self.k("ft_embed_f32", "ft_embed_f16"), grid(n * a.d, 4), BLOCK, 0,
            Args::new().ptr(b.tok.0).ptr(b.starts.0).ptr(self.mat(0).0).ptr(p(&self.tmp).0).dim(n).dim(b.t).dim(a.d));
        self.add_norm(p(&self.tmp), GpuPtr::null(), p(&self.block_in[0]), p(&self.nrm), self.vec(a.vecs(0).1), p(&self.rstd1[0]), n, gpu);
        for i in 0..a.layers { self.block_forward(i, b, false, gpu); }
    }

    fn fill_default_weights(&self, b: &Batch, gpu: &mut GpuContext) {
        let n = b.b * b.t;
        launch!(gpu, "ft_default_weights", grid(n, 1), BLOCK, 0,
            Args::new().ptr(b.mask.0).ptr(b.starts.0).ptr(p(&self.weights).0).dim(n).dim(b.t));
    }

    fn loss_stats(&self, state: &Buf, n: usize, acc: bool, gpu: &mut GpuContext) {
        launch!(gpu, "ft_loss_stats", 1, BLOCK, 0,
            Args::new().ptr(p(&self.loss_rows).0).ptr(p(&self.weights).0).ptr(p(state).0).dim(n).i32(acc as i32));
    }

    /// Training forward: per-token losses, default weights, output gradient.
    /// `accumulate` must be the value given to the following `backward`.
    pub fn forward(&mut self, b: &Batch, accumulate: bool, gpu: &mut GpuContext) {
        self.last = Some(*b);
        self.body(b, gpu);
        self.fill_default_weights(b, gpu);
        let de = self.trains_head();
        if de && self.dynamic_weights { self.head_pass(b, false, false, false, gpu); } else { self.head_pass(b, true, de, accumulate, gpu); }
    }

    /// Training forward that also fills `signals` by running `reference` on the
    /// same batch.
    pub fn forward_with_reference(&mut self, b: &Batch, accumulate: bool, reference: &QwenModel, signals: &Signals, gpu: &mut GpuContext) {
        self.check_reference(reference);
        self.last = Some(*b);
        reference.body(b, gpu);
        self.body(b, gpu);
        self.fill_default_weights(b, gpu);
        let defer = self.trains_head() && self.dynamic_weights;
        self.head_pass_with(b, !defer, self.trains_head() && !defer, accumulate, Some((reference, signals)), gpu);
    }

    /// Per-token losses and signals of a batch without any training
    /// (diagnostics: read `loss_rows_dev` and `signals` afterwards).
    pub fn compare(&mut self, b: &Batch, reference: Option<(&QwenModel, &Signals)>, gpu: &mut GpuContext) {
        if let Some((r, _)) = reference {
            self.check_reference(r);
            r.body(b, gpu);
        }
        self.body(b, gpu);
        self.head_pass_with(b, false, false, false, reference, gpu);
    }

    fn check_reference(&self, r: &QwenModel) {
        assert!(r.arch.vocab == self.arch.vocab && r.half == self.half && r.opts.logit_rows == self.opts.logit_rows
            && r.opts.batch * r.opts.seq >= self.opts.batch * self.opts.seq,
            "the reference must share vocabulary, element type and batch shape with the model");
    }

    /// Reset the held-out loss accumulator.
    pub fn eval_begin(&mut self, gpu: &mut GpuContext) {
        unsafe { gpu.copy_h2d(&[0.0; 4], p(&self.eval_state)).expect("reset evaluation"); }
    }

    /// Add the masked losses of a batch to the held-out accumulator.
    pub fn eval_batch(&mut self, b: &Batch, gpu: &mut GpuContext) {
        self.body(b, gpu);
        self.fill_default_weights(b, gpu);
        self.head_pass(b, false, false, false, gpu);
        self.loss_stats(&self.eval_state, b.b * b.t, true, gpu);
    }

    /// `(sum of losses, number of tokens)` since `eval_begin` (one copy to the host).
    pub fn eval_end(&self, gpu: &mut GpuContext) -> (f64, f64) {
        let mut s = [0.0f32; 2];
        unsafe { gpu.copy_d2h(p(&self.eval_state), &mut s).expect("read evaluation"); }
        (s[0] as f64, s[1] as f64)
    }

    /// Logits of every position of one sequence, `[T, V]` (diagnostics: copies to the host).
    pub fn logits_host(&mut self, ids: &[u32], gpu: &mut GpuContext) -> Result<Vec<f32>, String> {
        let (t, v, d) = (ids.len(), self.arch.vocab, self.arch.d);
        let tok: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
        let dev = alloc(4 * t + 16)?;
        let mut out = vec![0.0f32; t * v];
        unsafe {
            gpu.copy_h2d_i32(&tok, at(p(&dev), 16)).map_err(|e| e.to_string())?;
            let b = Batch { tok: at(p(&dev), 16), mask: GpuPtr::null(), starts: p(&dev), b: 1, t };
            self.body(&b, gpu);
            let rows = self.opts.logit_rows.min(self.opts.batch * self.opts.seq);
            for r0 in (0..t).step_by(rows) {
                let r = rows.min(t - r0);
                self.gemm(at(p(&self.nrm), r0 * d * self.es), self.mat(self.arch.head_off()), p(&self.logits), r, v, d, 1.0, 0.0, false, true, gpu);
                self.read_products(p(&self.logits), &mut out[r0 * v..(r0 + r) * v], gpu)?;
            }
        }
        Ok(out)
    }

    /// Copy product-typed device elements to host F32.
    fn read_products(&self, src: GpuPtr, out: &mut [f32], gpu: &mut GpuContext) -> Result<(), String> {
        if !self.half { return unsafe { gpu.copy_d2h(src, out).map_err(|e| e.to_string()) }; }
        let mut raw = vec![0u16; out.len()];
        unsafe { iara_hip::memory::hip_d2h(&mut raw, src.0 as *const u16).map_err(|e| e.to_string())?; }
        for (o, r) in out.iter_mut().zip(raw) { *o = f16_to_f32(r); }
        Ok(())
    }

    // ── Backward ────────────────────────────────────────────────────

    /// Backward of the last `forward`, using the weights that are now in
    /// [`weights_dev`](Self::weights_dev). Gradients are written, or added to the
    /// existing ones when `accumulate`.
    pub fn backward(&mut self, accumulate: bool, gpu: &mut GpuContext) {
        let b = self.last.take().expect("backward needs a forward");
        let (a, n, acc) = (&self.arch, b.b * b.t, accumulate);
        let (d, full) = (a.d, self.lora().is_none());
        let (dn, dx, tmp, nrm, hidden) = (p(&self.dn), p(&self.dx), p(&self.tmp), p(&self.nrm), p(&self.hidden));
        if self.trains_head() && self.dynamic_weights { self.head_pass(&b, true, true, acc, gpu); }
        self.loss_stats(&self.state, n, acc, gpu);
        self.norm_backward(dn, p(&self.x_final), a.final_norm(), p(&self.rstd_final), true, n, acc, gpu);

        for i in (0..a.layers).rev() {
            if !self.is_stored(i) { self.block_forward(i, &b, true, gpu); }
            let l = self.slot(i);
            let [qkv, out, gate_up, down] = &self.sites[i];
            let (bias, n1, n2) = a.vecs(i);

            // MLP. `gu` turns into its own gradient in place.
            if self.needs_input(down) { self.swiglu(p(&l.gu), n, gpu); }
            let dy = self.narrow(dx, tmp, n * d, gpu);
            self.site_backward(down, hidden, dy, Some(hidden), n, acc, gpu);
            launch!(gpu, self.k("ft_swiglu_bwd_f32", "ft_swiglu_bwd_f16"), grid(n * a.ff, 16), BLOCK, 0,
                Args::new().ptr(p(&l.gu).0).ptr(hidden.0).dim(n).dim(a.ff));
            if self.needs_input(gate_up) { self.renorm(p(&l.resid), p(&l.rstd2), self.vec(n2), nrm, n, gpu); }
            self.site_backward(gate_up, nrm, p(&l.gu), Some(dn), n, acc, gpu);
            self.norm_backward(dn, p(&l.resid), n2, p(&l.rstd2), false, n, acc, gpu);

            // Attention.
            let dy = self.narrow(dx, tmp, n * d, gpu);
            match &self.attn_half {
                Some(h) => {
                    if self.needs_input(out) { self.narrow(p(&l.attn), p(h), n * d, gpu); }
                    self.site_backward(out, p(h), dy, Some(p(h)), n, acc, gpu);
                    self.widen(p(h), p(&self.d_attn), n * d, gpu);
                }
                None => self.site_backward(out, p(&l.attn), dy, Some(p(&self.d_attn)), n, acc, gpu),
            }
            self.attention(1, &b, l, gpu);
            self.attention(2, &b, l, gpu);
            if let Some(part) = &self.part {
                let (chunk, nb) = norm_chunks(n);
                launch!(gpu, "ft_colsum_part", nb as u32, gpu.wave_size(), a.ld() * 4,
                    Args::new().ptr(p(&self.d_qkv).0).ptr(p(part).0).dim(n).dim(a.ld()).dim(chunk));
                self.reduce_part(bias, nb, a.ld(), acc, gpu);
            }
            // Nothing below block 0 is trained by LoRA.
            let stop = i == 0 && !full;
            if stop && qkv.adapter.is_none() { break; }
            let dy = self.narrow(p(&self.d_qkv), self.qkv_half.as_ref().map_or(GpuPtr::null(), p), n * a.ld(), gpu);
            if self.needs_input(qkv) { self.renorm(p(&self.block_in[i]), p(&self.rstd1[i]), self.vec(n1), nrm, n, gpu); }
            self.site_backward(qkv, nrm, dy, if stop { None } else { Some(dn) }, n, acc, gpu);
            if !stop { self.norm_backward(dn, p(&self.block_in[i]), n1, p(&self.rstd1[i]), false, n, acc, gpu); }
        }

        if self.trains_head() {
            let ge = self.weight_grad(0);
            if !a.tied && !acc { unsafe { gpu.fill_f32(ge, 0.0, a.vocab * d).expect("clear embedding gradient"); } }
            launch!(gpu, "ft_embed_bwd", n.div_ceil(BLOCK / gpu.wave_size() as usize) as u32, BLOCK, 0,
                Args::new().ptr(b.tok.0).ptr(b.starts.0).ptr(dx.0).ptr(ge.0).dim(n).dim(b.t).dim(d));
        }
    }

    // ── Optimizer ───────────────────────────────────────────────────

    /// Divide by the sum of weights, clip to `clip` (<= 0: no clipping) and
    /// apply AdamW. The step record goes to `record` (device, [`RECORD`] floats).
    pub fn optimizer_step(&mut self, lr: f32, clip: f32, wd: f32, record: GpuPtr, gpu: &mut GpuContext) {
        const BETAS: (f32, f32, f32) = (0.9, 0.999, 1e-8);
        let (b1, b2, eps) = BETAS;
        let n = self.n_train;
        self.gather_grads(gpu);
        let mask = self.mask.as_ref().map_or(GpuPtr::null(), p);
        let np = n.div_ceil(SUMSQ_CHUNK);
        launch!(gpu, "ft_flat_sumsq", np as u32, BLOCK, 0,
            Args::new().ptr(p(&self.grad).0).ptr(mask.0).ptr(p(&self.sumsq).0).dim(n).dim(SUMSQ_CHUNK));
        launch!(gpu, "ft_opt_prepare", 1, BLOCK, 0,
            Args::new().ptr(p(&self.sumsq).0).ptr(p(&self.state).0).ptr(p(&self.step).0).ptr(p(&self.opt).0).ptr(record.0)
                .dim(np).f32(lr).f32(clip).f32(b1).f32(b2).f32(wd));
        launch!(gpu, "ft_flat_adamw", grid(n, 16), BLOCK, 0,
            Args::new().ptr(self.train_dev().0).ptr(p(&self.grad).0).ptr(p(&self.m).0).ptr(p(&self.v).0)
                .ptr(mask.0).ptr(p(&self.opt).0).dim(n).dim(self.n_decay).f32(b1).f32(b2).f32(eps));
        self.sync_adapters(gpu);
    }

    /// Bring the F16 adapter gradients into the F32 gradient buffer.
    fn gather_grads(&self, gpu: &mut GpuContext) {
        if let Some((_, g)) = &self.adapters_half { self.widen(p(g), p(&self.grad), self.n_train, gpu); }
    }

    /// Refresh the F16 copies of the adapters from their F32 master.
    fn sync_adapters(&self, gpu: &mut GpuContext) {
        if let Some((w, _)) = &self.adapters_half { self.narrow(self.train_dev(), p(w), self.n_train, gpu); }
    }

    // ── Host access (start-up, saving, tests) ───────────────────────

    /// Write model elements (F32 on the host) at `off` of the matrix or vector buffer.
    pub fn upload_weights(&mut self, vector: bool, off: usize, data: &[f32], gpu: &mut GpuContext) -> Result<(), String> {
        let err = |e: iara_hip::error::HipError| e.to_string();
        if vector || !self.half {
            let dst = if vector { self.vec(off) } else { self.mat(off) };
            return unsafe { gpu.copy_h2d(data, dst).map_err(err) };
        }
        let bits: Vec<u16> = data.iter().map(|&v| f32_to_f16(v)).collect();
        if let Some(i) = bits.iter().position(|b| b & 0x7c00 == 0x7c00) {
            return Err(format!("weight {} does not fit in F16", data[i]));
        }
        unsafe { gpu.copy_h2d_u16(&bits, self.mat(off)).map_err(err) }
    }

    /// Read model elements as F32 (without adapters).
    pub fn read_weights(&self, vector: bool, off: usize, out: &mut [f32], gpu: &mut GpuContext) -> Result<(), String> {
        if vector { return unsafe { gpu.copy_d2h(self.vec(off), out).map_err(|e| e.to_string()) }; }
        self.read_products(self.mat(off), out, gpu)
    }

    /// Read the whole trainable buffer.
    pub fn read_trainable(&self, gpu: &mut GpuContext) -> Result<Vec<f32>, String> {
        let mut v = vec![0.0; self.n_train];
        unsafe { gpu.copy_d2h(self.train_dev(), &mut v).map_err(|e| e.to_string())?; }
        Ok(v)
    }

    /// Replace the whole trainable buffer.
    pub fn write_trainable(&mut self, data: &[f32], gpu: &mut GpuContext) -> Result<(), String> {
        assert_eq!(data.len(), self.n_train);
        unsafe { gpu.copy_h2d(data, self.train_dev()).map_err(|e| e.to_string())?; }
        self.sync_adapters(gpu);
        Ok(())
    }

    /// Gradient of the mean weighted loss (scales removed, structural zeros cleared).
    pub fn read_grads(&self, gpu: &mut GpuContext) -> Result<Vec<f32>, String> {
        self.gather_grads(gpu);
        let (mut g, mut s) = (vec![0.0; self.n_train], [0.0f32; 4]);
        let mut mask = vec![1u8; self.n_train];
        unsafe {
            gpu.copy_d2h(p(&self.grad), &mut g).map_err(|e| e.to_string())?;
            gpu.copy_d2h(p(&self.state), &mut s).map_err(|e| e.to_string())?;
            if let Some(m) = &self.mask { iara_hip::memory::hip_d2h(&mut mask, m.as_ptr()).map_err(|e| e.to_string())?; }
        }
        let f = 1.0 / (s[1] * s[2]);
        for (g, m) in g.iter_mut().zip(mask) { *g *= f * m as f32; }
        Ok(g)
    }

    /// `(sum of w * l, sum of w)` of the last backward.
    pub fn read_loss(&self, gpu: &mut GpuContext) -> (f64, f64) {
        let mut s = [0.0f32; 2];
        unsafe { gpu.copy_d2h(p(&self.state), &mut s).expect("read loss"); }
        (s[0] as f64, s[1] as f64)
    }

    /// Initial adapters: A uniform in +-1/sqrt(inputs) (the usual Kaiming rule
    /// with a = sqrt(5)), B zero, so the adapted model starts equal to the base.
    pub fn init_adapters(&mut self, seed: u64, gpu: &mut GpuContext) -> Result<(), String> {
        let Some(rank) = self.lora().map(|s| s.rank) else { return Ok(()) };
        let mut rng = Rng::new(seed);
        let mut w = vec![0.0f32; self.n_train];
        for t in self.adapter_tensors() {
            let bound = 1.0 / (t.inp as f64).sqrt();
            for x in &mut w[t.a..t.a + rank * t.inp] {
                let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
                *x = ((2.0 * u - 1.0) * bound) as f32;
            }
        }
        self.write_trainable(&w, gpu)
    }

    /// `alpha / rank * B @ A` of one adapter, `[out, in]`, computed on the device.
    pub fn adapter_delta(&self, t: &AdapterTensor, gpu: &mut GpuContext) -> Result<Vec<f32>, String> {
        let rank = self.lora().expect("LoRA model").rank;
        let dev = alloc(4 * t.out * t.inp)?;
        let w = self.train_dev();
        let mut out = vec![0.0f32; t.out * t.inp];
        unsafe {
            iara_hip::blas::sgemm_strided(gpu.blas(), false, false, t.out as i32, t.inp as i32, rank as i32,
                self.lora_scale(), 0.0, at(w, t.b * 4).0 as *const f32, t.b_stride as i32,
                at(w, t.a * 4).0 as *const f32, t.inp as i32, dev.as_ptr() as *mut f32, t.inp as i32).map_err(|e| e.to_string())?;
            gpu.copy_d2h(p(&dev), &mut out).map_err(|e| e.to_string())?;
        }
        Ok(out)
    }
}
