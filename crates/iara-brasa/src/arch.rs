//! Architecture pieces on top of F0 (`config::ArchConfig`), each off by
//! default. Their parameters follow those of the base model in the arena, so
//! the base model keeps its layout and its random initial values.
//!
//! The host tables they read (copy candidates, block boundaries) come from
//! `side.rs`. Training uploads one batch per step of the window
//! ([`BrasaModel::upload_side`]); everything that only reads the model puts its
//! bytes on the device with [`BrasaModel::upload_windows`], which prepares the
//! tables of the same bytes.

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;
use iara_nn::param::Param;
use iara_tensor::{DType, Tensor};

use crate::batched::{gp, grid, tp, wp, zeros, BatchInput, Dims, BLOCK, LIQUID, PAR_IN, PAR_OUT, SCALE_DOWN, SCALE_UP};
use crate::config::{ArchConfig, BrasaConfig, Copier, Cut};
use crate::gemm_plan;
use crate::model::{BrasaModel, SimpleRng};
use crate::precision::Precision;
use crate::side::{self, level_rows, Finder, Layout, RATIO};

const ARCH: &str = "brasa_arch";
/// Parameters of the copier's gate (`CP_PARAMS`): w1 [8, 5] | b1 [8] | w2 [8] | b2.
pub const COPY_PARAMS: usize = 8 * 5 + 8 + 8 + 1;
/// Floats per row of the copier's record (`CP_REC`).
const COPY_REC: usize = 16;
/// Blocks of the partial gradient sums of the copier.
const COPY_PARTS: usize = 1024;
/// Gate logit of the untrained copier: about 12 % of the output.
const COPY_BIAS: f32 = -2.0;

/// Launch a kernel of `brasa_arch.hip`.
pub(crate) fn launch(name: &'static str, blocks: u32, threads: usize, a: &mut Args, gpu: &mut GpuContext) {
    // SAFETY: the callers pass the kernel's signature (checked by the loader
    // against the compiled one) and buffers sized by `ensure_batch`.
    unsafe { gpu.launch_module_kernel(ARCH, name, blocks, threads as u32, 0, a) }.unwrap_or_else(|e| panic!("{name}: {e}"));
}

/// Device tables of a run of windows that sit at `bytes` on the device.
struct SideSet { bytes: usize, stride: usize, t: usize, windows: usize, dev: GpuPtr, cap: usize }

/// The way between level `l` and level `l + 1`:
///
/// ```text
/// up:   block = up @ n[last row of the block] + mean of n over the block,  n = RMSNorm(rows)
/// down: row  += down @ RMSNorm(last block closed at or before the row)
/// ```
pub struct ScaleLink {
    pub(crate) up: Param,
    pub(crate) up_norm: Param,
    pub(crate) down: Param,
    pub(crate) down_norm: Param,
    // Forward activations: rows before `up`, gathered rows, blocks before `down`.
    pub(crate) x: Tensor,
    pub(crate) rstd_x: Tensor,
    last: Tensor,
    mean: Tensor,
    y: Tensor,
    rstd_y: Tensor,
    pub(crate) n_y: Tensor,
    /// Gradient of the blocks, and its copy in the format of the products.
    dx: Tensor,
    dx_h: Tensor,
    /// Transient of the backward.
    work: Tensor,
}

/// Liquid layer next to the attention of one block (kernels `liquid_par_*`).
pub struct ParallelLiquid {
    /// `[z | g | a]` projection, `[3 S, d]`.
    pub(crate) input: Param,
    /// Bias of the time gate `a`: one time constant per channel at the start.
    pub(crate) bias: Param,
    /// `[d, S]`.
    output: Param,
    /// Gain per output channel of the attention and of the liquid layer.
    gain_attn: Param,
    gain_liquid: Param,
    /// Both output matrices with their gains folded in (format of the products).
    folded_attn: Tensor,
    pub(crate) folded_liquid: Tensor,
}

/// Activations of one parallel liquid layer.
struct LiquidBufs { zga: Tensor, h: Tensor, y: Tensor }

/// Pieces of a model: parameters and device buffers.
pub struct Arch {
    /// Which pieces are on.
    pub cfg: ArchConfig,
    /// Gate of the copier.
    pub copy: Option<Param>,
    /// One per level above the bytes.
    pub links: Vec<ScaleLink>,
    /// Per block.
    pub liquid: Vec<Option<ParallelLiquid>>,
    /// Table of the adaptive and random boundaries.
    pub surprise: Option<std::sync::Arc<crate::surprise::SurpriseTable>>,
    /// Memory of block states.
    pub hippo: Option<crate::hippo::Hippocampus>,
    channels: usize,
    // Copier: per-row records and partial sums.
    pub(crate) record: Tensor,
    copy_part: Tensor,
    // Parallel liquid layers: activations per block (one set in recompute mode),
    // then the transients of the backward, shared by all blocks.
    liquid_bufs: Vec<Option<LiquidBufs>>,
    d_out: Tensor,
    d_zga: Tensor,
    d_in: Tensor,
    d_bias: Tensor,
    // Tables of the training window: `window * B` records.
    train: GpuPtr,
    train_cap: usize,
    /// Records uploaded for each step of the current training window (`upload_side`),
    /// 0 = none; reset by `begin_window` and by a reallocation of `train`.
    train_rows: Vec<usize>,
    sets: Vec<SideSet>,
    host: Vec<u16>,
    finder: Option<Finder>,
    /// Text of which the hippocampus may hold nothing.
    pub held_out: Option<std::sync::Arc<crate::hippo::HeldOut>>,
}

impl Drop for Arch {
    fn drop(&mut self) {
        for p in self.sets.iter().map(|s| s.dev).chain([self.train]) {
            if !p.is_null() { unsafe { iara_hip::ffi::hipFree(p.0); } }
        }
    }
}

/// `len` values in the format of the products.
fn zeros_in(prec: Precision, len: usize) -> Tensor { zeros((len * prec.bytes()).div_ceil(4)) }

/// What happens before block `i`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Enter {
    /// Same level as the block before.
    Same,
    /// From level `l` to `l + 1`.
    Up(usize),
    /// From level `l + 1` back to `l`.
    Down(usize),
}

impl ArchConfig {
    pub(crate) fn enter(&self, i: usize, n: usize) -> Enter {
        let (a, b) = (if i == 0 { 0 } else { self.level_of(i - 1, n) }, self.level_of(i, n));
        match a.cmp(&b) {
            std::cmp::Ordering::Equal => Enter::Same,
            std::cmp::Ordering::Less => Enter::Up(a),
            std::cmp::Ordering::Greater => Enter::Down(b),
        }
    }
}

impl Arch {
    /// Pieces that `c` asks for, `None` if all are off.
    pub fn new(c: &BrasaConfig) -> Option<Self> {
        if !c.arch.enabled() { return None; }
        c.arch.check(c.n_layers, c.max_seq_len).unwrap_or_else(|e| panic!("architecture pieces: {e}"));
        assert!(c.arch.liquid_parallel & c.liquid_layers == 0, "a block has its liquid layer either next to the attention or in its place");
        let (d, s) = (c.d_model, c.parallel_dim());
        let param = |name: String, shape: &[usize]| Param::new(name, shape, DType::F32);
        Some(Self {
            cfg: c.arch,
            copy: (c.arch.copier != Copier::Off).then(|| param("brasa.copy.gate".into(), &[COPY_PARAMS])),
            links: (0..c.arch.coarse).map(|l| ScaleLink {
                up: param(format!("brasa.scale.{l}.up"), &[d, d]),
                up_norm: param(format!("brasa.scale.{l}.up_norm"), &[d]),
                down: param(format!("brasa.scale.{l}.down"), &[d, d]),
                down_norm: param(format!("brasa.scale.{l}.down_norm"), &[d]),
                x: zeros(1), rstd_x: zeros(1), last: zeros(1), mean: zeros(1),
                y: zeros(1), rstd_y: zeros(1), n_y: zeros(1), dx: zeros(1), dx_h: zeros(1), work: zeros(1),
            }).collect(),
            liquid: (0..c.n_layers).map(|i| (c.arch.liquid_parallel >> i & 1 == 1).then(|| ParallelLiquid {
                input: param(format!("brasa.layer.{i}.parallel.in"), &[3 * s, d]),
                bias: param(format!("brasa.layer.{i}.parallel.bias"), &[s]),
                output: param(format!("brasa.layer.{i}.parallel.out"), &[d, s]),
                gain_attn: param(format!("brasa.layer.{i}.parallel.gain_attn"), &[d]),
                gain_liquid: param(format!("brasa.layer.{i}.parallel.gain_liquid"), &[d]),
                folded_attn: zeros(1), folded_liquid: zeros(1),
            })).collect(),
            surprise: (c.arch.cut != Cut::Fixed).then(|| std::sync::Arc::new(
                crate::surprise::SurpriseTable::load(std::path::Path::new(&c.surprise_table)).unwrap_or_else(|e| panic!("architecture pieces: {e}")))),
            hippo: crate::hippo::Hippocampus::new(&c.arch),
            channels: s,
            record: zeros(1), copy_part: zeros(1),
            liquid_bufs: Vec::new(), d_out: zeros(1), d_zga: zeros(1), d_in: zeros(1), d_bias: zeros(1),
            train: GpuPtr::null(), train_cap: 0, train_rows: Vec::new(), sets: Vec::new(), host: Vec::new(), finder: None, held_out: None,
        })
    }

    /// Trainable parameters, in arena order.
    pub fn params(&self) -> Vec<&Param> {
        let mut p: Vec<&Param> = self.copy.iter().chain(self.hippo.iter().map(|h| &h.gate)).collect();
        for k in &self.links { p.extend([&k.up, &k.up_norm, &k.down, &k.down_norm]); }
        for q in self.liquid.iter().flatten() { p.extend([&q.input, &q.bias, &q.output, &q.gain_attn, &q.gain_liquid]); }
        p
    }

    /// See [`params`](Self::params).
    pub fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut p: Vec<&mut Param> = self.copy.iter_mut().chain(self.hippo.iter_mut().map(|h| &mut h.gate)).collect();
        for k in &mut self.links { p.extend([&mut k.up, &mut k.up_norm, &mut k.down, &mut k.down_norm]); }
        for q in self.liquid.iter_mut().flatten() { p.extend([&mut q.input, &mut q.bias, &mut q.output, &mut q.gain_attn, &mut q.gain_liquid]); }
        p
    }

    /// Initial values of parameter `name`, or `None` for the common rule
    /// (norms 1, matrices uniform by fan-in).
    pub(crate) fn init(c: &BrasaConfig, name: &str, n: usize, rng: &mut SimpleRng) -> Option<Vec<f32>> {
        if name == "brasa.copy.gate" {
            // Small random hidden weights, no hidden bias, output bias COPY_BIAS.
            let mut w: Vec<f32> = (0..n).map(|_| rng.uniform(-0.5, 0.5)).collect();
            w[40..48].fill(0.0);
            w[n - 1] = COPY_BIAS;
            return Some(w);
        }
        if name == "brasa.hippo.gate" { return Some(crate::hippo::initial_gate(rng)); }
        let (block, what) = name.strip_prefix("brasa.layer.")?.split_once(".parallel.")?;
        match what {
            "bias" => {
                let bytes = RATIO[c.arch.level_of(block.parse().ok()?, c.n_layers)];
                Some((0..n).map(|s| c.liquid_bias_at(s, n, bytes)).collect())
            }
            "gain_attn" | "gain_liquid" => Some(vec![1.0; n]),
            _ => None,
        }
    }

    pub(crate) fn layout(&self, t: usize) -> Layout { Layout::new(&self.cfg, t) }

    /// Device buffers for batches of `b` windows of `t` bytes; `window` batches of training tables.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure(&mut self, d: usize, b: usize, t: usize, window: usize, recompute: bool, prec: Precision, gpu: &mut GpuContext) {
        if self.copy.is_some() {
            self.record = zeros(b * t * COPY_REC);
            self.copy_part = zeros(COPY_PARTS * COPY_PARAMS);
        }
        if let Some(h) = &mut self.hippo { h.ensure(b, t, gpu); }
        let half = |len: usize| if prec == Precision::F32 { zeros(1) } else { zeros_in(prec, len) };
        for (l, k) in self.links.iter_mut().enumerate() {
            let (n0, n1) = (b * level_rows(t, l), b * level_rows(t, l + 1));
            (k.x, k.rstd_x) = (zeros(n0 * d), zeros(n0));
            (k.last, k.mean) = (zeros_in(prec, n1 * d), zeros(n1 * d));
            (k.y, k.rstd_y, k.n_y) = (zeros(n1 * d), zeros(n1), zeros_in(prec, n1 * d));
            (k.dx, k.dx_h, k.work) = (zeros(n1 * d), half(n1 * d), zeros_in(prec, n1 * d));
        }
        let (s, n) = (self.channels, self.liquid.len());
        if self.cfg.liquid_parallel != 0 {
            let widest = (0..n).filter(|&i| self.liquid[i].is_some()).map(|i| level_rows(t, self.cfg.level_of(i, n))).max().unwrap_or(1) * b;
            let bufs = |rows: usize| Some(LiquidBufs { zga: zeros_in(prec, rows * 3 * s), h: zeros(rows * s), y: zeros_in(prec, rows * s) });
            self.liquid_bufs = if recompute { vec![bufs(widest)] } else {
                (0..n).map(|i| self.liquid[i].as_ref().and_then(|_| bufs(b * level_rows(t, self.cfg.level_of(i, n))))).collect()
            };
            (self.d_out, self.d_zga, self.d_in) = (zeros_in(prec, widest * s), zeros_in(prec, widest * 3 * s), zeros_in(prec, widest * d));
            self.d_bias = zeros(b * s);
            for q in self.liquid.iter_mut().flatten() {
                (q.folded_attn, q.folded_liquid) = (zeros_in(prec, d * d), zeros_in(prec, d * s));
            }
        }
        let need = window * b * self.layout(t).len() * 2;
        if need > self.train_cap {
            if !self.train.is_null() { unsafe { gpu.free(self.train).expect("free side tables"); } }
            self.train = gpu.alloc_bytes(need).expect("alloc side tables");
            self.train_cap = need;
            // The new buffer holds whatever the device left there: no step has tables.
            self.train_rows.clear();
        }
    }

    /// A training window of `steps` steps begins: none has tables yet.
    pub(crate) fn begin_window(&mut self, steps: usize) { self.train_rows = vec![0; steps]; }

    /// Device bytes of [`ensure`](Self::ensure).
    pub(crate) fn bytes(&self, d: usize, b: usize, t: usize, window: usize, recompute: bool, prec: Precision) -> usize {
        let p = prec.bytes();
        let copy = self.copy.as_ref().map_or(0, |_| b * t * COPY_REC * 4);
        let links: usize = (0..self.links.len()).map(|l| b * level_rows(t, l) * (d + 1) * 4 + b * level_rows(t, l + 1) * (d * (3 * 4 + 4 * p) + 4)).sum();
        let (s, n) = (self.channels, self.liquid.len());
        let rows = (0..n).filter(|&i| self.liquid[i].is_some()).map(|i| b * level_rows(t, self.cfg.level_of(i, n)));
        let widest = rows.clone().max().unwrap_or(0);
        let stored = if recompute { widest } else { rows.sum() };
        let hippo = self.hippo.as_ref().map_or(0, |h| h.bytes(b, t));
        copy + hippo + links + stored * s * (4 * p + 4) + widest * p * (4 * s + d) + window * b * self.layout(t).len() * 2
    }

    /// Tables of the batch `io`: the training window's with `ctl`, else those
    /// prepared with the bytes.
    pub(crate) fn side_of(&self, io: &BatchInput, training: bool) -> GpuPtr {
        let len = self.layout(io.seq_len).len();
        if len == 0 { return GpuPtr::null(); }
        if training {
            // Contract: the kernels index rows with these u16 tables; tables never
            // uploaded are stale or uninitialised device memory (out-of-bounds access).
            if let Err(e) = check_train_tables(&self.train_rows, io.batch * len, self.train_cap) { panic!("{e}"); }
            return self.train;
        }
        let at = io.input.0 as usize;
        for s in &self.sets {
            if s.stride != io.stride || s.t != io.seq_len || at < s.bytes || (at - s.bytes) % s.stride != 0 { continue; }
            let k = (at - s.bytes) / s.stride;
            if k + io.batch <= s.windows { return GpuPtr((s.dev.0 as usize + k * len * 2) as *mut c_void); }
        }
        panic!("no block and copy tables for this batch: put its bytes on the device with upload_windows");
    }
}

/// Whether every step of the training window has its block and copy tables:
/// `rows[i]` records uploaded for step `i` (0 = none), `need` records per step
/// (`batch * Layout::len`), all within `cap` bytes of the device buffer.
pub(crate) fn check_train_tables(rows: &[usize], need: usize, cap: usize) -> Result<(), String> {
    if rows.is_empty() {
        return Err("training step of a model with block or copy tables: no window (begin_window, then upload_side for every step)".into());
    }
    if rows.len() * need * 2 > cap {
        return Err(format!("training window of {} steps x {need} records exceeds the {cap} bytes of side tables (ensure_batch with this batch and window)", rows.len()));
    }
    for (i, &r) in rows.iter().enumerate() {
        if r == 0 {
            return Err(format!("training step {i} of the window has no block and copy tables: upload_side({i}, ..) after begin_window"));
        }
        if r != need {
            return Err(format!("training step {i}: {r} table records uploaded, the batch needs {need}"));
        }
    }
    Ok(())
}

impl BrasaModel {
    /// Copy `bytes` to `dev` (`batch` windows of `seq_len` bytes every `stride`
    /// bytes) and prepare the tables that the architecture pieces read for them.
    /// For every forward that is not a training step.
    pub fn upload_windows(&mut self, bytes: &[u8], dev: GpuPtr, stride: usize, batch: usize, seq_len: usize, gpu: &mut GpuContext) -> Result<(), String> {
        // SAFETY: the caller allocated `dev` for these bytes.
        unsafe { gpu.copy_h2d_bytes(bytes, dev).map_err(|e| format!("H2D windows: {e}"))?; }
        let max = self.config.max_seq_len;
        let Some(a) = &mut self.arch else { return Ok(()) };
        let len = a.layout(seq_len).len();
        if len == 0 { return Ok(()); }
        if a.host.len() < batch * len { a.host.resize(batch * len, 0); }
        let table = a.surprise.clone();
        let f = a.finder.get_or_insert_with(|| Finder::with_table(max, table));
        f.held_out = a.held_out.clone();
        side::fill(&a.cfg, bytes, stride, batch, seq_len, f, &mut a.host);
        let need = batch * len * 2;
        let k = a.sets.iter().position(|s| s.bytes == dev.0 as usize).unwrap_or_else(|| {
            a.sets.push(SideSet { bytes: dev.0 as usize, stride: 0, t: 0, windows: 0, dev: GpuPtr::null(), cap: 0 });
            a.sets.len() - 1
        });
        let s = &mut a.sets[k];
        if need > s.cap {
            if !s.dev.is_null() { unsafe { gpu.free(s.dev).map_err(|e| e.to_string())?; } }
            // Room for longer texts of the same batch: generation grows its window.
            let cap = need.max(batch * Layout::new(&a.cfg, max).len() * 2);
            s.dev = gpu.alloc_bytes(cap).map_err(|e| format!("alloc side tables: {e}"))?;
            s.cap = cap;
        }
        (s.stride, s.t, s.windows) = (stride, seq_len, batch);
        upload(&a.host[..batch * len], s.dev, gpu)
    }

    /// Forget the tables prepared for `dev` (before its memory is freed).
    pub fn forget_windows(&mut self, dev: GpuPtr, gpu: &mut GpuContext) {
        let Some(a) = &mut self.arch else { return };
        if let Some(k) = a.sets.iter().position(|s| s.bytes == dev.0 as usize) {
            let s = a.sets.swap_remove(k);
            if !s.dev.is_null() { unsafe { gpu.free(s.dev).expect("free side tables"); } }
        }
    }

    /// `u16` values per window that a training step of `seq_len` bytes reads.
    pub fn side_len(&self, seq_len: usize) -> usize {
        self.arch.as_ref().map_or(0, |a| a.layout(seq_len).len())
    }

    /// Upload the tables of step `slot` of the window (`batch` records).
    pub fn upload_side(&mut self, slot: usize, records: &[u16], gpu: &mut GpuContext) -> Result<(), String> {
        let a = self.arch.as_mut().ok_or("no architecture pieces in this model")?;
        if slot >= a.train_rows.len() {
            return Err(format!("upload_side: step {slot} is outside the window of {} steps (begin_window first)", a.train_rows.len()));
        }
        let at = slot * records.len() * 2;
        assert!(at + records.len() * 2 <= a.train_cap, "side tables of step {slot} exceed the window");
        upload(records, GpuPtr((a.train.0 as usize + at) as *mut c_void), gpu)?;
        a.train_rows[slot] = records.len();
        Ok(())
    }

    /// Output distribution and loss of the copier, in place of `bb_ce`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copier_mix(&self, gate: &Param, prec: Precision, io: &BatchInput, logits: GpuPtr, ctl: GpuPtr, side: GpuPtr,
                             loss_rows: GpuPtr, d_logits: GpuPtr, ls: GpuPtr, wave: usize, gpu: &mut GpuContext) {
        let a = self.arch.as_ref().expect("copier");
        let (n, t) = (io.batch * io.seq_len, io.seq_len);
        let mut args = Args::new()
            .ptr(logits.0).ptr(io.target.0).ptr(ctl.0).ptr(side.0).ptr(wp(gate).0).ptr(loss_rows.0).ptr(d_logits.0)
            .ptr(tp(&a.record).0).ptr(ls.0).dim(io.batch).dim(t).dim(io.stride).dim(a.layout(t).len()).f32(1.0 / t as f32);
        if a.cfg.copier.is_residual() {
            let mut args = Args::new()
                .ptr(logits.0).ptr(io.target.0).ptr(ctl.0).ptr(side.0).ptr(loss_rows.0).ptr(d_logits.0)
                .ptr(tp(&a.record).0).ptr(ls.0).dim(io.batch).dim(t).dim(io.stride).dim(a.layout(t).len())
                .f32(1.0 / t as f32).f32(a.cfg.bank_alpha_milli as f32 / 1000.0);
            launch(by_format(prec, ["bk_res_f32", "bk_res_f16", "bk_res_bf16"]), n.div_ceil(BLOCK / wave) as u32, BLOCK, &mut args, gpu);
            return;
        }
        let names = if a.cfg.copier.is_bank() { ["bk_mix_f32", "bk_mix_f16", "bk_mix_bf16"] } else { ["cp_mix_f32", "cp_mix_f16", "cp_mix_bf16"] };
        launch(by_format(prec, names), n.div_ceil(BLOCK / wave) as u32, BLOCK, &mut args, gpu);
    }

    /// Gradient of the copier's gate from the records of the last forward.
    pub(crate) fn copier_backward(&self, io: &BatchInput, sample_weights: GpuPtr, gpu: &mut GpuContext) {
        let Some((a, gate)) = self.arch.as_ref().and_then(|a| a.copy.as_ref().map(|g| (a, g))) else { return };
        let n = io.batch * io.seq_len;
        let chunk = n.div_ceil(COPY_PARTS);
        let nb = n.div_ceil(chunk);
        let mut args = Args::new().ptr(tp(&a.record).0).ptr(wp(gate).0).ptr(sample_weights.0).ptr(tp(&a.copy_part).0)
            .dim(n).dim(io.seq_len).dim(chunk);
        launch("cp_grad_part", nb as u32, 64, &mut args, gpu);
        let mut args = Args::new().ptr(tp(&a.copy_part).0).ptr(gp(gate).0).dim(nb);
        launch("cp_grad_sum", 1, 64, &mut args, gpu);
    }

    // ── Scales ──────────────────────────────────────────────────────

    /// Arguments shared by the kernels between level `l` and `l + 1`:
    /// `B, R0, R1, D, record length, closed, end`.
    fn link_args(&self, a: Args, l: usize, m0: &Dims, m1: &Dims, seq_len: usize) -> Args {
        let lay = self.arch.as_ref().expect("scales").layout(seq_len);
        let (closed, end) = lay.level(l);
        a.dim(m0.b).dim(m0.t).dim(m1.t).dim(m0.d).dim(lay.len()).dim(closed).dim(end)
    }

    /// Rows of level `l` (`tmp` + `resid`) to blocks of level `l + 1`: leaves the
    /// projected part in `tmp`; the means are the residual of the next block.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scale_up(&self, l: usize, m0: &Dims, m1: &Dims, seq_len: usize, resid: GpuPtr, ctl: GpuPtr, side: GpuPtr, gpu: &mut GpuContext) {
        let (s, k) = (self.bs(), &self.arch.as_ref().expect("scales").links[l]);
        // `dn` belongs to the backward and is free here.
        let (tmp, normed) = (tp(&s.tmp), tp(&s.dn));
        Self::add_norm(m0, tmp, resid, true, tp(&k.x), normed, wp(&k.up_norm), tp(&k.rstd_x), self.config.norm_eps, gpu);
        let a = Args::new().ptr(normed.0).ptr(ctl.0).ptr(side.0).ptr(tp(&k.last).0).ptr(tp(&k.mean).0);
        let mut a = self.link_args(a, l, m0, m1, seq_len);
        launch(by_format(m0.prec, ["ar_up_f32", "ar_up_f16", "ar_up_bf16"]), grid(m1.n * m1.d, 4), BLOCK, &mut a, gpu);
        unsafe { gemm_plan::fwd(gpu, m1.prec, tp(&k.last), self.mat(m1.prec, &k.up), tmp, m1.n, m1.d, m1.d, m1.parts[SCALE_UP].fwd); }
    }

    /// Residual of the first block of level `l + 1`.
    pub(crate) fn scale_means(&self, l: usize) -> GpuPtr { tp(&self.arch.as_ref().expect("scales").links[l].mean) }

    /// Blocks of level `l + 1` (`tmp` + `resid`) back to the rows of level `l`, into `out` (F32).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scale_down(&self, l: usize, m0: &Dims, m1: &Dims, seq_len: usize, resid: GpuPtr, out: GpuPtr, ctl: GpuPtr, side: GpuPtr, gpu: &mut GpuContext) {
        let (s, k) = (self.bs(), &self.arch.as_ref().expect("scales").links[l]);
        let tmp = tp(&s.tmp);
        Self::add_norm(m1, tmp, resid, true, tp(&k.y), tp(&k.n_y), wp(&k.down_norm), tp(&k.rstd_y), self.config.norm_eps, gpu);
        unsafe { gemm_plan::fwd(gpu, m1.prec, tp(&k.n_y), self.mat(m1.prec, &k.down), tmp, m1.n, m1.d, m1.d, m1.parts[SCALE_DOWN].fwd); }
        let lay = self.arch.as_ref().expect("scales").layout(seq_len);
        let mut a = Args::new().ptr(tp(&k.x).0).ptr(tmp.0).ptr(ctl.0).ptr(side.0).ptr(out.0)
            .dim(m0.b).dim(m0.t).dim(m1.t).dim(m0.d).dim(lay.len()).dim(lay.level(l).0);
        launch(by_format(m0.prec, ["ar_down_f32", "ar_down_f16", "ar_down_bf16"]), grid(m0.n * m0.d, 4), BLOCK, &mut a, gpu);
    }

    /// Gradient of the rows of level `l`: F32, operand of the products, copy to write (null in F32 runs).
    pub(crate) fn level_dx(&self, l: usize, prec: Precision) -> (GpuPtr, GpuPtr, GpuPtr) {
        let (x, h) = match l {
            0 => (&self.bs().dx, &self.bs().dx_h),
            _ => { let k = &self.arch.as_ref().expect("scales").links[l - 1]; (&k.dx, &k.dx_h) }
        };
        if prec == Precision::F32 { (tp(x), tp(x), GpuPtr::null()) } else { (tp(x), tp(h), tp(h)) }
    }

    /// Backward of [`scale_down`](Self::scale_down): gradient of the rows (kept: it
    /// is also that of `x`) to the gradient of the blocks. `part`: partial gain sums.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scale_down_backward(&self, l: usize, m0: &Dims, m1: &Dims, seq_len: usize, part: GpuPtr, side: GpuPtr, gpu: &mut GpuContext) {
        let (s, k) = (self.bs(), &self.arch.as_ref().expect("scales").links[l]);
        let (dy, dn) = (tp(&s.dn), tp(&k.work));
        let a = Args::new().ptr(self.level_dx(l, m0.prec).0.0).ptr(s.ctl.0).ptr(side.0).ptr(dy.0);
        let mut a = self.link_args(a, l, m0, m1, seq_len);
        launch(by_format(m0.prec, ["ar_down_bwd_f32", "ar_down_bwd_f16", "ar_down_bwd_bf16"]), grid(m1.n * m1.d, 4), BLOCK, &mut a, gpu);
        unsafe {
            let (o, b) = s.dw_target(m1, self.piece_product(2 * l + 1), gp(&k.down), 0.0);
            gemm_plan::dw(gpu, m1.prec, dy, tp(&k.n_y), o, m1.n, m1.d, m1.d, m1.parts[SCALE_DOWN].dw, b);
            gemm_plan::dx(gpu, m1.prec, dy, self.mat(m1.prec, &k.down), dn, m1.n, m1.d, m1.d, m1.parts[SCALE_DOWN].dx);
        }
        let (dx, _, dxh) = self.level_dx(l + 1, m1.prec);
        Self::norm_backward(m1, dn, tp(&k.y), wp(&k.down_norm), tp(&k.rstd_y), dx, part, GpuPtr::null(), dxh, false, gpu);
    }

    /// Backward of [`scale_up`](Self::scale_up): adds to the gradient of the rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scale_up_backward(&self, l: usize, m0: &Dims, m1: &Dims, seq_len: usize, part: GpuPtr, side: GpuPtr, gpu: &mut GpuContext) {
        let (s, k) = (self.bs(), &self.arch.as_ref().expect("scales").links[l]);
        let (d_mean, d_up, _) = self.level_dx(l + 1, m1.prec);
        let (d_last, dn) = (tp(&k.work), tp(&s.dn));
        unsafe {
            let (o, b) = s.dw_target(m1, self.piece_product(2 * l), gp(&k.up), 0.0);
            gemm_plan::dw(gpu, m1.prec, d_up, tp(&k.last), o, m1.n, m1.d, m1.d, m1.parts[SCALE_UP].dw, b);
            gemm_plan::dx(gpu, m1.prec, d_up, self.mat(m1.prec, &k.up), d_last, m1.n, m1.d, m1.d, m1.parts[SCALE_UP].dx);
        }
        let a = Args::new().ptr(d_last.0).ptr(d_mean.0).ptr(s.ctl.0).ptr(side.0).ptr(dn.0);
        let mut a = self.link_args(a, l, m0, m1, seq_len);
        launch(by_format(m0.prec, ["ar_up_bwd_f32", "ar_up_bwd_f16", "ar_up_bwd_bf16"]), grid(m0.n * m0.d, 4), BLOCK, &mut a, gpu);
        let (dx, _, dxh) = self.level_dx(l, m0.prec);
        Self::norm_backward(m0, dn, tp(&k.x), wp(&k.up_norm), tp(&k.rstd_x), dx, part, GpuPtr::null(), dxh, true, gpu);
    }

    // ── Weight gradients of the pieces ──────────────────────────────

    /// Index of product `j` of the pieces among the step's weight gradients:
    /// up and down of every level, then input and output of every parallel liquid layer.
    fn piece_product(&self, j: usize) -> usize {
        // After the head, the blocks, the front, the byte gradient and the table projection of the memories.
        let table = self.memory.as_ref().is_some_and(|m| m.tables.is_some()) as usize;
        4 * self.blocks.len() + 3 + table + j
    }

    /// `(role, gradient, level)` of every product of the pieces, in `piece_product` order.
    pub(crate) fn piece_products(&self) -> Vec<(usize, GpuPtr, usize)> {
        let Some(a) = &self.arch else { return Vec::new() };
        let mut v = Vec::new();
        for (l, k) in a.links.iter().enumerate() { v.extend([(SCALE_UP, gp(&k.up), l + 1), (SCALE_DOWN, gp(&k.down), l + 1)]); }
        for (i, q) in a.liquid.iter().enumerate() {
            let Some(q) = q else { continue };
            let l = a.cfg.level_of(i, a.liquid.len());
            v.extend([(PAR_IN, gp(&q.input), l), (PAR_OUT, gp(&q.output), l)]);
        }
        v
    }

    /// Gains of the norms of the pieces (one partial-sum segment each).
    pub(crate) fn piece_norms(&self) -> Vec<GpuPtr> {
        self.arch.iter().flat_map(|a| &a.links).flat_map(|k| [gp(&k.up_norm), gp(&k.down_norm)]).collect()
    }

    // ── Liquid layer next to the attention ──────────────────────────

    /// The parallel liquid layer of block `i` and its activations.
    fn parallel(&self, i: usize) -> Option<(&Arch, &ParallelLiquid)> {
        let a = self.arch.as_ref()?;
        Some((a, a.liquid.get(i)?.as_ref()?))
    }

    /// States `[rows, S]` that the last forward left in the parallel liquid layer of block `i`.
    pub(crate) fn parallel_states(&self, i: usize) -> GpuPtr { tp(&self.liquid_bufs(i).h) }

    fn liquid_bufs(&self, i: usize) -> &LiquidBufs {
        let a = self.arch.as_ref().expect("parallel liquid");
        a.liquid_bufs[if a.liquid_bufs.len() == 1 { 0 } else { i }].as_ref().expect("parallel liquid buffers")
    }

    /// Output matrix of the attention of block `i`, gain included.
    pub(crate) fn attention_out(&self, prec: Precision, i: usize) -> GpuPtr {
        match self.parallel(i) {
            Some((_, q)) => tp(&q.folded_attn),
            None => self.mat(prec, &self.blocks[i].attention.out_proj.weight),
        }
    }

    /// Once per step: fold the gains into the output matrices.
    pub(crate) fn fold_gains(&self, prec: Precision, gpu: &mut GpuContext) {
        let (d, Some(a)) = (self.config.d_model, &self.arch) else { return };
        for (q, blk) in a.liquid.iter().zip(&self.blocks) {
            let Some(q) = q else { continue };
            let mut args = Args::new().ptr(wp(&blk.attention.out_proj.weight).0).ptr(wp(&q.gain_attn).0).ptr(tp(&q.folded_attn).0)
                .ptr(wp(&q.output).0).ptr(wp(&q.gain_liquid).0).ptr(tp(&q.folded_liquid).0).dim(d).dim(d).dim(a.channels);
            launch(by_format(prec, ["ar_fold_gains_f32", "ar_fold_gains_f16", "ar_fold_gains_bf16"]), grid(d * (d + a.channels), 1), BLOCK, &mut args, gpu);
        }
    }

    /// After the weight gradients are summed: undo the folding.
    pub(crate) fn unfold_gain_gradients(&self, gpu: &mut GpuContext) {
        let (d, Some(a)) = (self.config.d_model, &self.arch) else { return };
        for (q, blk) in a.liquid.iter().zip(&self.blocks) {
            let Some(q) = q else { continue };
            let w = &blk.attention.out_proj.weight;
            let mut args = Args::new().ptr(wp(w).0).ptr(wp(&q.gain_attn).0).ptr(gp(w).0).ptr(gp(&q.gain_attn).0)
                .ptr(wp(&q.output).0).ptr(wp(&q.gain_liquid).0).ptr(gp(&q.output).0).ptr(gp(&q.gain_liquid).0)
                .dim(d).dim(d).dim(a.channels);
            launch("ar_gain_grad", (2 * d).div_ceil(BLOCK / gpu.wave_size() as usize) as u32, BLOCK, &mut args, gpu);
        }
    }

    fn add_into(m: &Dims, x: GpuPtr, y: GpuPtr, gpu: &mut GpuContext) {
        let mut a = Args::new().ptr(x.0).ptr(y.0).dim(m.n * m.d);
        launch(by_format(m.prec, ["ar_add_f32", "ar_add_f16", "ar_add_bf16"]), grid(m.n * m.d, 4), BLOCK, &mut a, gpu);
    }

    /// Add the liquid layer of block `i`, read from `n1`, to the attention output in `tmp`.
    pub(crate) fn parallel_forward(&self, i: usize, m: &Dims, n1: GpuPtr, gpu: &mut GpuContext) {
        let Some((a, q)) = self.parallel(i) else { return };
        let (s, c, l) = (self.bs(), a.channels, self.liquid_bufs(i));
        // `dn` belongs to the backward and is free here, also while a block is recomputed.
        let (tmp, out) = (tp(&s.tmp), tp(&s.dn));
        unsafe { gemm_plan::fwd(gpu, m.prec, n1, self.mat(m.prec, &q.input), tp(&l.zga), m.n, 3 * c, m.d, m.parts[PAR_IN].fwd); }
        let mut args = Args::new().ptr(tp(&l.zga).0).ptr(wp(&q.bias).0).ptr(tp(&l.h).0).ptr(tp(&l.y).0).dim(m.b).dim(m.t).dim(c);
        scan(by_format(m.prec, ["liquid_par_fwd_f32", "liquid_par_fwd_f16", "liquid_par_fwd_bf16"]), m, c, &mut args, gpu);
        unsafe { gemm_plan::fwd(gpu, m.prec, tp(&l.y), tp(&q.folded_liquid), out, m.n, m.d, c, m.parts[PAR_OUT].fwd); }
        Self::add_into(m, tmp, out, gpu);
    }

    /// Weight gradients of the liquid layer of block `i`, and its part of the
    /// gradient of `n1` (kept aside until [`parallel_join`](Self::parallel_join)).
    pub(crate) fn parallel_backward(&self, i: usize, m: &Dims, n1: GpuPtr, dxp: GpuPtr, gpu: &mut GpuContext) {
        let Some((a, q)) = self.parallel(i) else { return };
        let (s, c, l) = (self.bs(), a.channels, self.liquid_bufs(i));
        let rank = (a.cfg.liquid_parallel & ((1u64 << i) - 1)).count_ones() as usize;
        let j = self.piece_product(2 * a.links.len() + 2 * rank);
        let (dy, dz) = (tp(&a.d_out), tp(&a.d_zga));
        unsafe {
            let (o, b) = s.dw_target(m, j + 1, gp(&q.output), 0.0);
            gemm_plan::dw(gpu, m.prec, dxp, tp(&l.y), o, m.n, m.d, c, m.parts[PAR_OUT].dw, b);
            gemm_plan::dx(gpu, m.prec, dxp, tp(&q.folded_liquid), dy, m.n, m.d, c, m.parts[PAR_OUT].dx);
        }
        let mut args = Args::new().ptr(tp(&l.zga).0).ptr(wp(&q.bias).0).ptr(tp(&l.h).0).ptr(dy.0).ptr(dz.0).ptr(tp(&a.d_bias).0)
            .dim(m.b).dim(m.t).dim(c);
        scan(by_format(m.prec, ["liquid_par_bwd_f32", "liquid_par_bwd_f16", "liquid_par_bwd_bf16"]), m, c, &mut args, gpu);
        let mut args = Args::new().ptr(tp(&a.d_bias).0).ptr(gp(&q.bias).0).dim(m.b).dim(c);
        launch("ar_sum_rows", grid(c, 1), BLOCK, &mut args, gpu);
        unsafe {
            let (o, b) = s.dw_target(m, j, gp(&q.input), 0.0);
            gemm_plan::dw(gpu, m.prec, dz, n1, o, m.n, 3 * c, m.d, m.parts[PAR_IN].dw, b);
            gemm_plan::dx(gpu, m.prec, dz, self.mat(m.prec, &q.input), tp(&a.d_in), m.n, 3 * c, m.d, m.parts[PAR_IN].dx);
        }
    }

    /// `dn` of the attention += that of the liquid layer.
    pub(crate) fn parallel_join(&self, i: usize, m: &Dims, gpu: &mut GpuContext) {
        let Some((a, _)) = self.parallel(i) else { return };
        Self::add_into(m, tp(&self.bs().dn), tp(&a.d_in), gpu);
    }
}

/// Launch a scan of `liquid.hip` over `c` channels.
fn scan(name: &'static str, m: &Dims, c: usize, a: &mut Args, gpu: &mut GpuContext) {
    // SAFETY: as `launch`.
    unsafe { gpu.launch_module_kernel(LIQUID, name, (m.b * c.div_ceil(m.wave)) as u32, BLOCK as u32, 0, a) }.unwrap_or_else(|e| panic!("{name}: {e}"));
}

pub(crate) fn by_format(prec: Precision, names: [&'static str; 3]) -> &'static str {
    match prec { Precision::F32 => names[0], Precision::Fp16 => names[1], Precision::Bf16 => names[2] }
}

fn upload(x: &[u16], dev: GpuPtr, gpu: &mut GpuContext) -> Result<(), String> {
    // SAFETY: plain u16 values, read as bytes; `dev` was sized by the callers.
    unsafe {
        let bytes = std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x));
        gpu.copy_h2d_bytes(bytes, dev).map_err(|e| format!("H2D side tables: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ArchConfig, Copier};
    use crate::side::Layout;

    /// The contract that stopped a GPU page fault (tests trained without their tables): a training
    /// step of a model with tables runs only when every step of its window has them,
    /// in the size of its batch, inside the device buffer.
    #[test]
    fn training_steps_need_their_tables() {
        let need = 2 * Layout::new(&ArchConfig { coarse: 1, copier: Copier::On, ..ArchConfig::default() }, 256).len();
        assert!(need > 0);
        let cap = 3 * need * 2;
        assert!(check_train_tables(&[need, need, need], need, cap).is_ok());
        assert!(check_train_tables(&[], need, cap).unwrap_err().contains("begin_window"));
        let e = check_train_tables(&[need, 0, need], need, cap).unwrap_err();
        assert!(e.contains("step 1") && e.contains("upload_side(1"), "{e}");
        assert!(check_train_tables(&[need, need / 2, need], need, cap).unwrap_err().contains("needs"));
        assert!(check_train_tables(&[need; 4], need, cap).unwrap_err().contains("exceeds"));
        // Models without tables never get here (`side_of` returns null for len 0).
        assert!(Layout::new(&ArchConfig { liquid_parallel: 0b111, ..ArchConfig::default() }, 256).is_empty());
    }
}
