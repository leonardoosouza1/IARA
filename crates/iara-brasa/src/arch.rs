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

use crate::batched::{gp, grid, tp, wp, zeros, BatchInput, BLOCK};
use crate::config::{ArchConfig, BrasaConfig, Copier};
use crate::model::{BrasaModel, SimpleRng};
use crate::precision::Precision;
use crate::side::{self, Finder, Layout};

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
fn launch(name: &'static str, blocks: u32, threads: usize, a: &mut Args, gpu: &mut GpuContext) {
    // SAFETY: the callers pass the kernel's signature (checked by the loader
    // against the compiled one) and buffers sized by `ensure_batch`.
    unsafe { gpu.launch_module_kernel(ARCH, name, blocks, threads as u32, 0, a) }.unwrap_or_else(|e| panic!("{name}: {e}"));
}

/// Device tables of a run of windows that sit at `bytes` on the device.
struct SideSet { bytes: usize, stride: usize, t: usize, windows: usize, dev: GpuPtr, cap: usize }

/// Pieces of a model: parameters and device buffers.
pub struct Arch {
    /// Which pieces are on.
    pub cfg: ArchConfig,
    /// Gate of the copier.
    pub copy: Option<Param>,
    // Copier: per-row records and partial sums.
    record: Tensor,
    copy_part: Tensor,
    // Tables of the training window: `window * B` records.
    train: GpuPtr,
    train_cap: usize,
    sets: Vec<SideSet>,
    host: Vec<u16>,
    finder: Option<Finder>,
}

impl Drop for Arch {
    fn drop(&mut self) {
        for p in self.sets.iter().map(|s| s.dev).chain([self.train]) {
            if !p.is_null() { unsafe { iara_hip::ffi::hipFree(p.0); } }
        }
    }
}

impl Arch {
    /// Pieces that `c` asks for, `None` if all are off.
    pub fn new(c: &BrasaConfig) -> Option<Self> {
        if !c.arch.enabled() { return None; }
        c.arch.check(c.n_layers, c.max_seq_len).unwrap_or_else(|e| panic!("architecture pieces: {e}"));
        Some(Self {
            cfg: c.arch,
            copy: (c.arch.copier != Copier::Off).then(|| Param::new("brasa.copy.gate", &[COPY_PARAMS], DType::F32)),
            record: zeros(1), copy_part: zeros(1),
            train: GpuPtr::null(), train_cap: 0, sets: Vec::new(), host: Vec::new(), finder: None,
        })
    }

    /// Trainable parameters, in arena order.
    pub fn params(&self) -> Vec<&Param> { self.copy.iter().collect() }

    /// See [`params`](Self::params).
    pub fn params_mut(&mut self) -> Vec<&mut Param> { self.copy.iter_mut().collect() }

    /// Initial values of parameter `name`, or `None` for the common rule.
    pub(crate) fn init(&self, name: &str, n: usize, rng: &mut SimpleRng) -> Option<Vec<f32>> {
        match name {
            "brasa.copy.gate" => {
                // Small random hidden weights, no hidden bias, output bias COPY_BIAS.
                let mut w: Vec<f32> = (0..n).map(|_| rng.uniform(-0.5, 0.5)).collect();
                w[40..48].fill(0.0);
                w[n - 1] = COPY_BIAS;
                Some(w)
            }
            _ => None,
        }
    }

    fn layout(&self, t: usize) -> Layout { Layout::new(&self.cfg, t) }

    /// Device buffers for `n` rows; `window` batches of `b` training tables.
    pub(crate) fn ensure(&mut self, b: usize, t: usize, window: usize, gpu: &mut GpuContext) {
        if self.copy.is_some() {
            self.record = zeros(b * t * COPY_REC);
            self.copy_part = zeros(COPY_PARTS * COPY_PARAMS);
        }
        let need = window * b * self.layout(t).len() * 2;
        if need > self.train_cap {
            if !self.train.is_null() { unsafe { gpu.free(self.train).expect("free side tables"); } }
            self.train = gpu.alloc_bytes(need).expect("alloc side tables");
            self.train_cap = need;
        }
    }

    /// Device bytes of [`ensure`](Self::ensure).
    pub(crate) fn bytes(&self, b: usize, t: usize, window: usize) -> usize {
        self.copy.as_ref().map_or(0, |_| b * t * COPY_REC * 4) + window * b * self.layout(t).len() * 2
    }

    /// Tables of the batch `io`: the training window's with `ctl`, else those
    /// prepared with the bytes.
    pub(crate) fn side_of(&self, io: &BatchInput, training: bool) -> GpuPtr {
        let len = self.layout(io.seq_len).len();
        if len == 0 { return GpuPtr::null(); }
        if training { return self.train; }
        let at = io.input.0 as usize;
        for s in &self.sets {
            if s.stride != io.stride || s.t != io.seq_len || at < s.bytes || (at - s.bytes) % s.stride != 0 { continue; }
            let k = (at - s.bytes) / s.stride;
            if k + io.batch <= s.windows { return GpuPtr((s.dev.0 as usize + k * len * 2) as *mut c_void); }
        }
        panic!("no block and copy tables for this batch: put its bytes on the device with upload_windows");
    }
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
        let f = a.finder.get_or_insert_with(|| Finder::new(max));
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
        let a = self.arch.as_ref().ok_or("no architecture pieces in this model")?;
        let at = slot * records.len() * 2;
        assert!(at + records.len() * 2 <= a.train_cap, "side tables of step {slot} exceed the window");
        upload(records, GpuPtr((a.train.0 as usize + at) as *mut c_void), gpu)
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
        launch(by_format(prec, ["cp_mix_f32", "cp_mix_f16", "cp_mix_bf16"]), n.div_ceil(BLOCK / wave) as u32, BLOCK, &mut args, gpu);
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
}

fn by_format(prec: Precision, names: [&'static str; 3]) -> &'static str {
    match prec { Precision::F32 => names[0], Precision::Fp16 => names[1], Precision::Bf16 => names[2] }
}

fn upload(x: &[u16], dev: GpuPtr, gpu: &mut GpuContext) -> Result<(), String> {
    // SAFETY: plain u16 values, read as bytes; `dev` was sized by the callers.
    unsafe {
        let bytes = std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x));
        gpu.copy_h2d_bytes(bytes, dev).map_err(|e| format!("H2D side tables: {e}"))
    }
}
