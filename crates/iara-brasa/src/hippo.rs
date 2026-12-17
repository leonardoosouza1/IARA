//! Hippocampus: a memory outside the window, in device memory.
//!
//! An entry is a pair: the state of the model at the end of a block, and the 16
//! bytes that followed. Every block of a batch looks up its 8 nearest entries
//! (brute force over all of them), and their bytes enter the output through a
//! small learned gate, like the copier's: the model asks when it is not sure.
//! No gradient goes through the lookup.
//!
//! Only three calls write, always after the batch has been answered and scored:
//!
//! - the training step, from the training batch;
//! - [`BrasaModel::fill_memory`], from training text, for evaluation;
//! - [`BrasaModel::read_and_write`], from the very text being read (a separate
//!   measurement: bytes already seen help later windows), which starts empty and
//!   leaves the memory empty.
//!
//! Training windows that share a passage with the held-out texts ([`HeldOut`]) are
//! never written by the first two. Every other reader, the trainer's validation included, leaves it as it is.
//! Stress CHOOSES what is written and never scales anything; a passage already
//! held takes no new place, its count goes up (habituation).

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;
use iara_nn::param::Param;
use iara_tensor::{DType, Tensor};

use crate::arch::by_format;
use crate::batched::{gp, grid, tp, wp, zeros, BatchInput, BLOCK};
use crate::config::{ArchConfig, Hippo};
use crate::model::{BrasaModel, SimpleRng};
use crate::precision::Precision;
use crate::side::level_rows;

const MODULE: &str = "brasa_hippo";
/// Key bytes, entries found, search parts, bytes kept, most writes per step
/// (`HP_D`, `HP_K`, `HP_PARTS`, `HP_V`, `HP_LIST`).
const D: usize = 64;
const K: usize = 8;
const PARTS: usize = 8;
const V: usize = 16;
const LIST: usize = 4096;
/// Gate weights: w1 [8, 6] | b1 [8] | w2 [8] | b2 | beta | gamma (`HP_PARAMS`).
pub const GATE: usize = 67;
/// Floats per row of the record (`HP_REC`), blocks of the partial sums.
const REC: usize = 20;
const GRAD_PARTS: usize = 1024;
/// `i32` counters in device memory.
const COUNTERS: usize = 16;
/// Device bytes per entry.
pub const ENTRY: usize = D + V + 4;
/// Step of the running centre of the states.
const CENTRE_RATE: f32 = 0.01;

/// Gate of an untrained memory: rarely open, similarity counts, repetition does not yet.
pub(crate) fn initial_gate(rng: &mut SimpleRng) -> Vec<f32> {
    let mut w: Vec<f32> = (0..GATE).map(|_| rng.uniform(-0.5, 0.5)).collect();
    w[48..56].fill(0.0);
    (w[64], w[65], w[66]) = (-2.0, 10.0, 0.0);
    w
}

/// The memory and its buffers.
pub struct Hippocampus {
    /// Weights of the gate.
    pub gate: Param,
    mode: Hippo,
    entries: usize,
    stress: f32,
    // Entries: allocated once, with the first batch.
    keys: GpuPtr,
    vals: GpuPtr,
    count: GpuPtr,
    state: Tensor,
    centre: Tensor,
    // Per block row of the batch.
    proj: Tensor,
    end: Tensor,
    key: Tensor,
    near: Tensor,
    found: Tensor,
    surprise: Tensor,
    flag: Tensor,
    hash: Tensor,
    list: Tensor,
    // Per byte row.
    record: Tensor,
    part: Tensor,
    /// Forward-only batches write too (set by the two evaluation writers).
    writing: bool,
    /// Writes per step of the random choice (< 0: as many as stress would pick).
    quota: i32,
    /// Control: every entry answers with the bytes of another one.
    pub shuffled: bool,
    /// Keep the entries found by the last batch (finite differences need a fixed lookup).
    pub hold_lookup: bool,
}

impl Drop for Hippocampus {
    fn drop(&mut self) {
        for p in [self.keys, self.vals, self.count] {
            if !p.is_null() { unsafe { iara_hip::ffi::hipFree(p.0); } }
        }
    }
}

/// What the memory holds and has done.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HippoCounters {
    /// Entries held.
    pub held: usize,
    /// Entries ever written.
    pub written: usize,
    /// Passages met again (count raised instead of a new entry).
    pub known: usize,
    /// Written by the last batch.
    pub last: usize,
    /// Blocks that could have been written.
    pub blocks: usize,
    /// Surprising enough, but more than fit in one step (the least surprising ones).
    pub dropped: usize,
}

fn launch(name: &'static str, blocks: usize, threads: usize, a: &mut Args, gpu: &mut GpuContext) {
    // SAFETY: the callers pass the kernel's signature (checked by the loader
    // against the compiled one) and buffers sized by `ensure`.
    unsafe { gpu.launch_module_kernel(MODULE, name, blocks as u32, threads as u32, 0, a) }.unwrap_or_else(|e| panic!("{name}: {e}"));
}

impl Hippocampus {
    pub(crate) fn new(c: &ArchConfig) -> Option<Self> {
        (c.hippo != Hippo::Off).then(|| Self {
            gate: Param::new("brasa.hippo.gate", &[GATE], DType::F32),
            mode: c.hippo, entries: c.hippo_entries, stress: c.hippo_stress as f32 / 1000.0,
            keys: GpuPtr::null(), vals: GpuPtr::null(), count: GpuPtr::null(), state: zeros(COUNTERS), centre: zeros(D),
            proj: zeros(1), end: zeros(1), key: zeros(1), near: zeros(1), found: zeros(1), surprise: zeros(1), flag: zeros(1),
            hash: zeros(1), list: zeros(1), record: zeros(1), part: zeros(1),
            writing: false, quota: -1, shuffled: false, hold_lookup: false,
        })
    }

    pub(crate) fn ensure(&mut self, b: usize, t: usize, gpu: &mut GpuContext) {
        if self.keys.is_null() {
            let mut get = |each: usize| gpu.alloc_bytes(self.entries * each).unwrap_or_else(|e| panic!("hippocampus of {} entries: {e}", self.entries));
            (self.keys, self.vals, self.count) = (get(D), get(V), get(4));
        }
        let nb = b * level_rows(t, 1);
        (self.proj, self.end, self.key) = (zeros(nb * D), zeros(nb), zeros(nb * D / 4));
        (self.near, self.found) = (zeros(nb * PARTS * K * 2), zeros(nb * K * 2));
        (self.surprise, self.flag, self.hash, self.list) = (zeros(nb), zeros(nb), zeros(nb), zeros(LIST));
        (self.record, self.part) = (zeros(b * t * REC), zeros(GRAD_PARTS * GATE));
    }

    /// Device bytes of [`ensure`](Self::ensure), entries included.
    pub(crate) fn bytes(&self, b: usize, t: usize) -> usize {
        self.entries * ENTRY + 4 * (b * level_rows(t, 1) * (D + 1 + D / 4 + (PARTS + 1) * K * 2 + 3) + b * t * REC + GRAD_PARTS * GATE)
    }

    /// Forget every entry, the counters and the centre.
    pub fn clear(&mut self, gpu: &mut GpuContext) {
        unsafe {
            gpu.copy_h2d_i32(&[0; COUNTERS], tp(&self.state)).expect("clear hippocampus");
            gpu.copy_h2d(&[0.0; D], tp(&self.centre)).expect("clear hippocampus");
        }
    }

    /// Change how it chooses what to write.
    pub fn set_mode(&mut self, mode: Hippo) { self.mode = mode; }

    /// Counters (one device-to-host copy).
    pub fn counters(&self, gpu: &mut GpuContext) -> HippoCounters {
        let mut c = [0i32; COUNTERS];
        unsafe { gpu.copy_d2h_i32(tp(&self.state), &mut c).expect("D2H hippocampus counters"); }
        HippoCounters { held: c[1] as usize, written: c[2] as usize, known: c[3] as usize, last: c[4] as usize, blocks: c[7] as usize, dropped: c[8] as usize }
    }

    /// Entry `i` as (bytes that followed, times met); diagnostics.
    pub fn entry(&self, i: usize, gpu: &mut GpuContext) -> ([u8; V], u32) {
        let at = |p: GpuPtr, n: usize| GpuPtr((p.0 as usize + i * n) as *mut c_void);
        let (mut v, mut c) = ([0i32; V / 4], [0i32; 1]);
        unsafe {
            gpu.copy_d2h_i32(at(self.vals, V), &mut v).expect("D2H entry");
            gpu.copy_d2h_i32(at(self.count, 4), &mut c).expect("D2H entry");
        }
        let mut out = [0u8; V];
        for (o, w) in out.chunks_exact_mut(4).zip(v) { o.copy_from_slice(&w.to_le_bytes()); }
        (out, c[0] as u32)
    }
}

impl BrasaModel {
    fn hippo(&self) -> Option<&Hippocampus> { self.arch.as_ref()?.hippo.as_ref() }

    /// The hippocampus of this model.
    pub fn hippo_mut(&mut self) -> Option<&mut Hippocampus> { self.arch.as_mut()?.hippo.as_mut() }

    /// Look up every block of the batch and mix what is found (and the copier) into
    /// the output distribution; losses and their gradient, in place of `bb_ce`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn recall(&self, prec: Precision, io: &BatchInput, states: GpuPtr, logits: GpuPtr, ctl: GpuPtr, side: GpuPtr,
                         loss_rows: GpuPtr, d_logits: GpuPtr, ls: GpuPtr, wave: usize, gpu: &mut GpuContext) {
        let (Some(a), Some(h)) = (&self.arch, self.hippo()) else { return };
        let (b, t, m) = (io.batch, io.seq_len, level_rows(io.seq_len, 1));
        let nb = b * m;
        let lay = a.layout(t);
        let (closed, end) = lay.level(0);
        if !h.hold_lookup {
            let mut x = Args::new().ptr(states.0).ptr(ctl.0).ptr(side.0).ptr(tp(&h.proj).0).ptr(tp(&h.end).0)
                .dim(b).dim(t).dim(m).dim(self.config.d_model).dim(lay.len()).dim(closed).dim(end);
            launch(by_format(prec, ["hp_project_f32", "hp_project_f16", "hp_project_bf16"]), grid(nb * D, 1) as usize, BLOCK, &mut x, gpu);
            if !d_logits.is_null() || h.writing {
                self.centre(h, nb, true, gpu);
                let mut x = Args::new().ptr(tp(&h.state).0);
                launch("hp_centred", 1, BLOCK, &mut x, gpu);
            }
            let mut x = Args::new().ptr(tp(&h.proj).0).ptr(tp(&h.end).0).ptr(tp(&h.centre).0).ptr(tp(&h.key).0).dim(nb);
            launch("hp_keys", nb.div_ceil(BLOCK / wave), BLOCK, &mut x, gpu);
            let mut x = Args::new().ptr(tp(&h.key).0).ptr(tp(&h.end).0).ptr(h.keys.0).ptr(tp(&h.state).0).ptr(tp(&h.near).0).dim(nb);
            launch("hp_search", (nb * PARTS).div_ceil(BLOCK), BLOCK, &mut x, gpu);
            let mut x = Args::new().ptr(tp(&h.near).0).ptr(tp(&h.found).0).dim(nb);
            launch("hp_merge", nb.div_ceil(BLOCK), BLOCK, &mut x, gpu);
        }
        let copier = a.copy.as_ref().map_or(GpuPtr::null(), wp);
        let mut x = Args::new().ptr(logits.0).ptr(io.input.0).ptr(io.target.0).ptr(ctl.0).ptr(side.0).ptr(tp(&h.found).0).ptr(tp(&h.end).0)
            .ptr(h.vals.0).ptr(h.count.0).ptr(tp(&h.state).0).ptr(wp(&h.gate).0).ptr(copier.0).ptr(loss_rows.0).ptr(d_logits.0)
            .ptr(tp(&h.record).0).ptr(tp(&a.record).0).ptr(ls.0)
            .dim(b).dim(t).dim(m).dim(io.stride).dim(lay.len()).dim(closed).dim(end).i32(h.shuffled as i32).f32(1.0 / t as f32);
        launch(by_format(prec, ["hp_mix_f32", "hp_mix_f16", "hp_mix_bf16"]), (b * t).div_ceil(BLOCK / wave), BLOCK, &mut x, gpu);
    }

    fn centre(&self, h: &Hippocampus, nb: usize, first: bool, gpu: &mut GpuContext) {
        let mut x = Args::new().ptr(tp(&h.proj).0).ptr(tp(&h.end).0).ptr(tp(&h.state).0).ptr(tp(&h.centre).0)
            .dim(nb).i32(first as i32).f32(CENTRE_RATE);
        launch("hp_centre", 1, BLOCK, &mut x, gpu);
    }

    /// Gradient of the gate.
    pub(crate) fn recall_backward(&self, io: &BatchInput, sample_weights: GpuPtr, gpu: &mut GpuContext) {
        let Some(h) = self.hippo() else { return };
        let n = io.batch * io.seq_len;
        let chunk = n.div_ceil(GRAD_PARTS);
        let mut x = Args::new().ptr(tp(&h.record).0).ptr(wp(&h.gate).0).ptr(sample_weights.0).ptr(tp(&h.part).0).dim(n).dim(io.seq_len).dim(chunk);
        launch("hp_grad_part", n.div_ceil(chunk), 128, &mut x, gpu);
        let mut x = Args::new().ptr(tp(&h.part).0).ptr(gp(&h.gate).0).dim(n.div_ceil(chunk));
        launch("hp_grad_sum", 1, 128, &mut x, gpu);
    }

    /// Write from the batch that was just answered and scored.
    pub(crate) fn memorise(&self, io: &BatchInput, training: bool, ctl: GpuPtr, side: GpuPtr, loss_rows: GpuPtr, gpu: &mut GpuContext) {
        let Some(h) = self.hippo().filter(|h| (training || h.writing) && !h.hold_lookup) else { return };
        let (b, t, m) = (io.batch, io.seq_len, level_rows(io.seq_len, 1));
        let nb = b * m;
        let rec = self.side_len(t);
        let mut x = Args::new().ptr(io.input.0).ptr(ctl.0).ptr(side.0).ptr(tp(&h.end).0).ptr(tp(&h.found).0).ptr(h.vals.0).ptr(h.count.0)
            .ptr(loss_rows.0).ptr(tp(&h.surprise).0).ptr(tp(&h.flag).0).ptr(tp(&h.hash).0).dim(b).dim(t).dim(m).dim(io.stride).dim(rec);
        launch("hp_judge", nb.div_ceil(BLOCK), BLOCK, &mut x, gpu);
        let mut x = Args::new().ptr(tp(&h.surprise).0).ptr(tp(&h.flag).0).ptr(tp(&h.hash).0).ptr(tp(&h.state).0).ptr(tp(&h.list).0)
            .dim(nb).i32((h.mode == Hippo::Random) as i32).i32(h.quota).dim(h.entries).f32(h.stress);
        launch("hp_select", 1, BLOCK, &mut x, gpu);
        let mut x = Args::new().ptr(tp(&h.list).0).ptr(tp(&h.state).0).ptr(tp(&h.key).0).ptr(tp(&h.end).0).ptr(io.input.0).ptr(ctl.0)
            .ptr(h.keys.0).ptr(h.vals.0).ptr(h.count.0).dim(m).dim(io.stride).dim(h.entries);
        launch("hp_write", LIST / BLOCK, BLOCK, &mut x, gpu);
        let mut x = Args::new().ptr(tp(&h.flag).0).ptr(tp(&h.state).0).dim(nb).dim(h.entries);
        launch("hp_commit", 1, BLOCK, &mut x, gpu);
        self.centre(h, nb, false, gpu);
    }

    /// One line about the memory, if there is one.
    pub fn hippo_stats(&self, gpu: &mut GpuContext) -> Option<String> {
        let h = self.hippo()?;
        let c = h.counters(gpu);
        Some(format!("hippocampus: {} of {} entries held | written {} of {} passages | {} met again | {} did not fit", c.held, h.entries, c.written, c.blocks, c.known, c.dropped))
    }

    /// Fill the empty memory from TRAINING text with the current weights, in batches of
    /// `batch` windows. Windows that share a passage with `held_out` (see
    /// [`HeldOut`]) are skipped. `quota`: writes per batch of a random memory.
    /// Returns the writes of every batch and the windows skipped.
    pub fn fill_memory(&mut self, text: &[u8], held_out: &HeldOut, batch: usize, quota: Option<&[i32]>, gpu: &mut GpuContext) -> Result<(Vec<i32>, usize), String> {
        let t = self.config.max_seq_len;
        self.hippo_mut().ok_or("no hippocampus in this model")?.clear(gpu);
        self.ensure_batch(batch, t, 1, gpu);
        let dev = gpu.alloc_bytes(batch * (t + 1)).map_err(|e| format!("alloc windows: {e}"))?;
        let mut buf = Vec::with_capacity(batch * (t + 1));
        let (mut writes, mut skipped) = (Vec::new(), 0);
        let mut r = Ok(());
        for w in text.chunks_exact(t + 1) {
            if held_out.shares(w) { skipped += 1; continue; }
            buf.extend_from_slice(w);
            if buf.len() < batch * (t + 1) { continue; }
            let k = writes.len();
            let h = self.hippo_mut().expect("hippocampus");
            h.quota = quota.map_or(-1, |q| q.get(k).copied().unwrap_or(0));
            r = self.forward_writing(&buf, dev, batch, gpu);
            if r.is_err() { break; }
            writes.push(self.hippo_mut().expect("hippocampus").counters(gpu).last as i32);
            buf.clear();
        }
        self.hippo_mut().expect("hippocampus").quota = -1;
        self.forget_windows(dev, gpu);
        unsafe { gpu.free(dev).map_err(|e| e.to_string())?; }
        r.map(|()| (writes, skipped))
    }

    fn forward_writing(&mut self, windows: &[u8], dev: GpuPtr, batch: usize, gpu: &mut GpuContext) -> Result<(), String> {
        let t = self.config.max_seq_len;
        self.upload_windows(windows, dev, t + 1, batch, t, gpu)?;
        let target = GpuPtr((dev.0 as usize + 1) as *mut c_void);
        self.hippo_mut().expect("hippocampus").writing = true;
        self.forward_eval(&BatchInput { input: dev, target, stride: t + 1, batch, seq_len: t }, gpu);
        self.hippo_mut().expect("hippocampus").writing = false;
        Ok(())
    }

    /// Loss (nats) of every predicted byte of `text` read window by window, where each
    /// window is written to the memory after it is scored. Starts and ends with an
    /// empty memory: nothing of `text` stays.
    pub fn read_and_write(&mut self, text: &[u8], gpu: &mut GpuContext) -> Result<Vec<f32>, String> {
        let t = self.config.max_seq_len;
        self.hippo_mut().ok_or("no hippocampus in this model")?.clear(gpu);
        self.ensure_batch(1, t, 1, gpu);
        let dev = gpu.alloc_bytes(t + 1).map_err(|e| format!("alloc window: {e}"))?;
        let mut out = Vec::with_capacity(text.len());
        let mut r = Ok(());
        for w in text.chunks_exact(t + 1) {
            r = self.forward_writing(w, dev, 1, gpu);
            if r.is_err() { break; }
            out.extend(self.row_losses(t));
        }
        self.hippo_mut().expect("hippocampus").clear(gpu);
        self.forget_windows(dev, gpu);
        unsafe { gpu.free(dev).map_err(|e| e.to_string())?; }
        r.map(|()| out)
    }
}

/// Every passage of [`HeldOut::LEN`] bytes of the held-out texts, to keep them out of a memory.
pub struct HeldOut { seen: std::collections::HashSet<u64> }

impl HeldOut {
    /// Bytes that must agree for a passage to count as shared.
    pub const LEN: usize = 64;
    const MUL: u64 = 0x9E37_79B9_7F4A_7C15;

    /// Index `texts`.
    pub fn new(texts: &[&[u8]]) -> Self {
        let mut seen = std::collections::HashSet::new();
        for t in texts { Self::each(t, Self::LEN, |h| { seen.insert(h); false }); }
        Self { seen }
    }

    /// Rolling hash of every passage, until `f` returns true.
    fn each(x: &[u8], len: usize, mut f: impl FnMut(u64) -> bool) -> bool {
        let top = (1..len).fold(1u64, |p, _| p.wrapping_mul(Self::MUL));
        let mut h = 0u64;
        for (i, &b) in x.iter().enumerate() {
            if i >= len { h = h.wrapping_sub((x[i - len] as u64 + 1).wrapping_mul(top)); }
            h = h.wrapping_mul(Self::MUL).wrapping_add(b as u64 + 1);
            if i + 1 >= len && f(h) { return true; }
        }
        false
    }

    /// Whether `x` contains one of the passages.
    pub fn shares(&self, x: &[u8]) -> bool { !self.seen.is_empty() && Self::each(x, Self::LEN, |h| self.seen.contains(&h)) }
}

/// For every byte of the `held` texts: 1 if it lies inside a passage of `len` bytes that
/// also occurs in `text`, read in one pass.
pub fn shared_bytes(held: &[&[u8]], len: usize, mut text: impl std::io::Read) -> std::io::Result<Vec<Vec<u8>>> {
    // A small table of bits answers almost every lookup; the list confirms.
    let bit = |h: u64| ((h ^ h >> 32).wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 36) as usize;
    let mut bits = vec![0u64; 1 << 22];
    let mut known = Vec::new();
    for x in held { HeldOut::each(x, len, |h| { bits[bit(h) / 64] |= 1 << (bit(h) % 64); known.push(h); false }); }
    known.sort_unstable();
    known.dedup();
    let mut met = vec![false; known.len()];
    // Pieces overlap by len - 1 bytes, so that every passage lies in one of them.
    let mut piece = Vec::new();
    loop {
        let keep = piece.len().min(len - 1);
        piece.drain(..piece.len() - keep);
        if std::io::Read::read_to_end(&mut std::io::Read::take(&mut text, 16 << 20), &mut piece)? == 0 { break; }
        HeldOut::each(&piece, len, |h| {
            if bits[bit(h) / 64] >> (bit(h) % 64) & 1 == 1 { if let Ok(k) = known.binary_search(&h) { met[k] = true; } }
            false
        });
    }
    Ok(held.iter().map(|x| {
        let mut mark = vec![0u8; x.len()];
        // Last byte of the passage, and the first byte not marked yet.
        let (mut end, mut open) = (len - 1, 0usize);
        HeldOut::each(x, len, |h| {
            if known.binary_search(&h).is_ok_and(|k| met[k]) {
                mark[(end + 1 - len).max(open)..=end].fill(1);
                open = end + 1;
            }
            end += 1;
            false
        });
        mark
    }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_out_passages_are_found_anywhere() {
        let held: Vec<u8> = (0..500u32).map(|i| (i * i % 251) as u8).collect();
        let h = HeldOut::new(&[&held]);
        let mut x = vec![b'a'; 300];
        assert!(!h.shares(&x));
        x[111..175].copy_from_slice(&held[37..101]);
        assert!(h.shares(&x));
        x[111] ^= 1;
        assert!(!h.shares(&x));
        assert!(!HeldOut::new(&[]).shares(&held));
    }

    /// Against a direct search.
    #[test]
    fn shared_bytes_match_a_direct_search() {
        let mut r = SimpleRng::new(3);
        let mut draw = |n: usize| -> Vec<u8> { (0..n).map(|_| b'a' + (r.next_u64() >> 40) as u8 % 3).collect() };
        let (mut text, held) = (draw(40_000), draw(3_000));
        text[9_000..9_040].copy_from_slice(&held[100..140]);
        text[39_980..].copy_from_slice(&held[2_980..]);
        for len in [8usize, 9, 12, 32] {
            let mut want = vec![0u8; held.len()];
            for i in 0..=held.len() - len { if text.windows(len).any(|w| *w == held[i..i + len]) { want[i..i + len].fill(1); } }
            assert_eq!(shared_bytes(&[&held, b"zzz"], len, &text[..]).unwrap(), [want, vec![0; 3]], "{len}");
        }
    }
}
