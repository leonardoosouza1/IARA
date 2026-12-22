//! Fused launches of the cached step and the byte picked on the device
//! (`DecodeOptions::fused`, `DecodeOptions::device_pick`; kernels `bd_fused` and
//! `bd_pick` of brasa_decode.hip).
//!
//! The device reads the step from a description (`BdStepDesc` followed by one
//! `BdBlockDesc` per block) uploaded once, and again only when a pointer in it
//! changes (new batch buffers, new fp16 copies). Nothing here allocates or copies
//! per byte except what the caller asks to read back.

use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;
use iara_nn::transformer::MlpBlock;

use super::{
    fused_unsupported, rms, run_threads, CachedGenerator, Fused, Kept, Sampler, BYTES, DESC_WORDS, BLOCK_WORDS,
    FUSED_RETRIES, FUSED_STATIC_LDS, LDS_LIMIT, MAX_LAGS, ON, OPEN, ROW, SEQ, ST_FUSED, ST_HOST_PICK, ST_PICK,
    SYNC_BAD, SYNC_FAIL, SYNC_HUNG, SYNC_INJECT, SYNC_WORDS, at,
};
use crate::batched::{tp, wp, zeros, BLOCK};
use crate::config::BrasaConfig;
use crate::generate::{pick_top_k, uniform24};
use crate::model::BrasaModel;
use crate::precision::Precision;
use crate::side::level_rows;

const V: usize = BrasaConfig::VOCAB_SIZE;

/// Product flags of `BdBlockDesc::half`.
const H_QKV: u64 = 1;
const H_OUT: u64 = 2;
const H_LIN: u64 = 4;
const H_FOLD: u64 = 8;
const H_GLU: u64 = 16;
const H_DOWN: u64 = 32;

fn pair(lo: i32, hi: i32) -> u64 { lo as u32 as u64 | (hi as u32 as u64) << 32 }
fn fpair(lo: f32, hi: f32) -> u64 { lo.to_bits() as u64 | (hi.to_bits() as u64) << 32 }

impl CachedGenerator {
    /// The matrix a product of inner size `k` reads, and whether it is the fp16 copy:
    /// the choice of `product`.
    fn weight(&self, w: GpuPtr, k: usize) -> (GpuPtr, bool) {
        match &self.half {
            Some(h) if self.options.half_weights && k.is_multiple_of(8) => h.of(w).map_or((w, false), |c| (c, true)),
            _ => (w, false),
        }
    }

    /// Dynamic LDS of `bd_fused`: the scores of the cached rows and the normalised input.
    fn fused_lds(model: &BrasaModel) -> usize {
        let c = &model.config;
        (level_rows(c.max_seq_len, 0) + c.d_model) * 4
    }

    /// Fill and upload the description of the step.
    fn build_desc(&mut self, model: &BrasaModel, gpu: &mut GpuContext) {
        if let Some(why) = fused_unsupported(model, self.used) { panic!("fused step: {why}"); }
        let c = &model.config;
        let (d, h, kv) = (c.d_model, c.n_heads, c.n_kv_heads);
        let dh = d / h;
        let r = level_rows(c.max_seq_len, 0);
        let s = if c.liquid_layers != 0 { c.liquid_dim() } else { 0 };
        let sp = if c.arch.liquid_parallel != 0 { c.parallel_dim() } else { 0 };
        // Size checks of every buffer the kernel touches, against the pieces of `new`.
        let joint = ((h + 2 * kv) * dh).max(3 * s.max(sp));
        let mixed = d.max(s.max(sp));
        assert!(joint >= (h + 2 * kv) * dh && joint >= 3 * s && joint >= 3 * sp, "joint rows");
        assert!(mixed >= d && mixed >= s && mixed >= sp, "mixed rows");
        assert!(self.width == d && self.slots == 1, "one sequence of width d");
        assert!(Self::fused_lds(model) + FUSED_STATIC_LDS <= LDS_LIMIT, "LDS of bd_fused");
        assert!([8, 16, 32, 64].contains(&dh) && d % 4 == 0 && c.d_ff % 4 == 0 && s % 4 == 0 && sp % 4 == 0, "shapes");
        let lags = *c.conv_kernels.iter().max().expect("conv kernels");
        assert!(lags <= MAX_LAGS, "lags");

        let (head, head_half) = self.weight(wp(&model.head.weight), d);
        let mut w: Vec<u64> = vec![
            self.ctl.0 as u64, model.front_bias().0 as u64, self.by_byte.0 as u64, self.by_row.0 as u64, self.x[0].0 as u64,
            self.joint.0 as u64, self.joint2.0 as u64, self.mixed.0 as u64, self.mixed2.0 as u64, self.hidden.0 as u64,
            self.out.0 as u64, model.rope_cos_dev.0 as u64, model.rope_sin_dev.0 as u64, wp(&model.final_norm.weight).0 as u64,
            head.0 as u64, self.sync.0 as u64,
            pair(model.blocks.len() as i32, d as i32), pair(h as i32, kv as i32), pair(dh as i32, r as i32),
            pair(c.d_ff as i32, s as i32), pair(sp as i32, lags as i32), pair(head_half as i32, 0),
            fpair(c.norm_eps, model.final_norm.eps), fpair(1.0 / (dh as f32).sqrt(), 0.0),
        ];
        assert_eq!(w.len(), DESC_WORDS);
        for (i, (blk, kept)) in model.blocks.iter().zip(&self.kept).enumerate() {
            let at = &blk.attention;
            let MlpBlock::Swiglu(mlp) = &blk.mlp else { panic!("cached step needs SwiGLU") };
            let mut flags = 0u64;
            let mut take = |p: GpuPtr, k: usize, flag: u64| {
                let (q, half) = self.weight(p, k);
                if half { flags |= flag; }
                q.0 as u64
            };
            let (wqkv, wout, wlin, wfold, bias, keys, values, state, kind);
            match *kept {
                Kept::Liquid(hs) => {
                    wqkv = take(wp(&at.q_proj.weight), d, H_QKV);
                    wout = take(wp(&at.out_proj.weight), s, H_OUT);
                    (wlin, wfold, bias) = (0, 0, model.liquid_const_dev.0 as u64);
                    (keys, values, state, kind) = (0, 0, hs.0 as u64, 1);
                }
                Kept::Attention { keys: k, values: v, parallel } => {
                    wqkv = take(wp(&at.q_proj.weight), d, H_QKV);
                    wout = take(model.attention_out(Precision::F32, i), d, H_OUT);
                    match (parallel, model.arch.as_ref().and_then(|a| a.liquid[i].as_ref())) {
                        (Some(hs), Some(q)) => {
                            wlin = take(wp(&q.input), d, H_LIN);
                            wfold = take(tp(&q.folded_liquid), sp, H_FOLD);
                            (bias, state) = (wp(&q.bias).0 as u64, hs.0 as u64);
                        }
                        _ => (wlin, wfold, bias, state) = (0, 0, 0, 0),
                    }
                    (keys, values, kind) = (k.0 as u64, v.0 as u64, 0);
                }
            }
            let wglu = take(wp(&mlp.gate_proj.weight), d, H_GLU);
            let wdown = take(wp(&mlp.down_proj.weight), c.d_ff, H_DOWN);
            let block = [wqkv, wout, wlin, wfold, bias, wglu, wdown, rms(&blk.norm1).0 as u64, rms(&blk.norm2).0 as u64,
                keys, values, state, pair(kind, flags as i32), 0];
            assert_eq!(block.len(), BLOCK_WORDS);
            w.extend_from_slice(&block);
        }
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        if self.desc.as_ref().is_none_or(|t| t.len() * 4 < bytes.len()) { self.desc = Some(zeros(bytes.len().div_ceil(4))); }
        // SAFETY: the buffer holds at least `bytes.len()` bytes.
        unsafe { gpu.copy_h2d_bytes(&bytes, tp(self.desc.as_ref().expect("desc"))).expect("H2D step description"); }
        self.desc_host = w;
        self.desc_dirty = false;
    }

    /// Fused launches of one step.
    pub(super) fn launches_per_step(&self, model: &BrasaModel) -> usize {
        match self.options.fused { Fused::Off => 0, Fused::Block => model.blocks.len(), Fused::Step => 1 }
    }

    /// Fused launches `from ..` of one step (`ctl` on the device).
    pub(super) fn fused_launches(&mut self, model: &BrasaModel, from: usize, gpu: &mut GpuContext) {
        if self.desc_dirty || self.desc.is_none() { self.build_desc(model, gpu); }
        // Host-side checks before every launch: the description matches this model and
        // the LDS the launch asks for is what the checks of `build_desc` allowed.
        let nb = model.blocks.len();
        let lds = Self::fused_lds(model);
        assert!(self.desc_host.len() == DESC_WORDS + nb * BLOCK_WORDS && lds + FUSED_STATIC_LDS <= LDS_LIMIT, "fused step description");
        assert!(model.config.max_seq_len.is_multiple_of(4), "the fused step needs a window that is a multiple of 4");
        let desc = tp(self.desc.as_ref().expect("desc"));
        for op in from..self.launches_per_step(model) {
            let (first, last, front, head) = match self.options.fused {
                Fused::Block => (op, op + 1, op == 0, op + 1 == nb),
                _ => (0, nb, true, true),
            };
            if self.inject_count > 0 {
                if self.inject_skip > 0 { self.inject_skip -= 1; } else {
                    // Test hook only (never set outside `inject_cancels`): one H2D of one word.
                    // SAFETY: word SYNC_INJECT of the sync block, inside `out`'s piece.
                    unsafe { gpu.copy_h2d(&[f32::from_bits(self.inject_count)], at(self.sync, SYNC_INJECT)).expect("H2D inject count"); }
                    (self.inject_count, self.inject_armed) = (0, true);
                }
            }
            let cancel = self.inject_armed;
            if std::mem::take(&mut self.inject_hung) {
                // Test hook only: one H2D of one word.
                // SAFETY: word SYNC_HUNG of the sync block, inside `out`'s piece.
                unsafe { gpu.copy_h2d(&[f32::from_bits(1)], at(self.sync, SYNC_HUNG)).expect("H2D hung word"); }
            }
            let mut a = Args::new().ptr(desc.0).i32(first as i32).i32(last as i32).i32(front as i32).i32(head as i32)
                .u32(self.serial).i32(cancel as i32);
            run_threads("bd_fused", self.groups, BLOCK, lds, &mut a, gpu);
            self.serial = self.serial.wrapping_add(1);
        }
    }

    /// Block where the separate kernels take over a step whose fused launch `op` was cancelled.
    fn block_of(&self, op: usize) -> usize { self.block_of_mode(self.options.fused, op) }

    fn block_of_mode(&self, mode: Fused, op: usize) -> usize { if mode == Fused::Block { op } else { 0 } }

    /// The breaker: after FUSED_RETRIES + 1 cancels of one step in a row (the launch's workgroups
    /// cannot all be resident, e.g. a grid larger than the card holds), the generator runs the
    /// separate kernels from then on, until the next `set_options`. Without it every later step
    /// would pay the same cancels again.
    fn trip(&mut self) {
        if self.options.fused != Fused::Off {
            self.tripped = Some(self.options.fused);
            self.options.fused = Fused::Off;
        }
    }

    /// The fused mode the breaker turned off, if it did.
    pub fn fused_tripped(&self) -> Option<Fused> { self.tripped }

    /// Zero the barrier records and the cancel word after a cancelled launch (the NaN,
    /// pick-count and hung words stay).
    fn zero_sync(&self, gpu: &mut GpuContext) {
        // SAFETY: the first SYNC_FAIL + 1 words of the sync block, after the logits.
        unsafe { gpu.fill_f32(self.sync, 0.0, SYNC_FAIL + 1).expect("zero sync words"); }
    }

    /// Zero every sync word.
    fn clear_sync(&self, gpu: &mut GpuContext) {
        // SAFETY: SYNC_WORDS words after the logits, inside `out`'s piece.
        unsafe { gpu.fill_f32(self.sync, 0.0, SYNC_WORDS).expect("clear sync words"); }
    }

    /// The device state of slot 0 no longer matches the host (half-done step, bytes picked
    /// past an error): forget the text, so the next call must start it again.
    fn abandon(&mut self, gpu: &mut GpuContext) {
        self.clear_sync(gpu);
        let seq = &mut self.sequences[0];
        seq.restart();
        seq.read = 0;
    }

    /// After the fused launches of a step whose first serial was `first`: read the logits and
    /// the sync words, and act as [`sync_action`] says. A cancelled launch is repeated from
    /// where it stopped; after FUSED_RETRIES cancels the separate kernels finish the step (as
    /// the quantized engine does). A stage wait that timed out (HUNG) left the step half done:
    /// the slot is rebuilt from its bytes by one window pass (as a window rebuild does; its
    /// logits are those of the F32 forward) and the breaker is opened. No panic.
    pub(super) fn read_fused(&mut self, model: &mut BrasaModel, mut first: u32, gpu: &mut GpuContext) {
        let mut attempts = 0;
        loop {
            // SAFETY: `out` holds V logits and then the sync words.
            unsafe { gpu.copy_d2h(self.out, &mut self.logits[..V + SYNC_WORDS]).expect("D2H logits"); }
            let words = (self.logits[V + SYNC_FAIL].to_bits(), self.logits[V + SYNC_HUNG].to_bits());
            match sync_action(words.0, words.1, first, self.launches_per_step(model), attempts) {
                SyncAction::Done => return,
                SyncAction::Hung => {
                    self.hangs += 1;
                    self.trip();
                    self.rebuild_slot(model, gpu);
                    return;
                }
                SyncAction::Retry(op) => {
                    self.retries += 1;
                    self.zero_sync(gpu);
                    attempts += 1;
                    first = self.serial.wrapping_sub(op as u32);
                    self.fused_launches(model, op, gpu);
                }
                SyncAction::Fallback(op) => {
                    self.retries += 1;
                    self.zero_sync(gpu);
                    self.fallbacks += 1;
                    let block = self.block_of(op);
                    // Breaker: this generator stops launching the fused step.
                    self.trip();
                    self.kernels_from(model, block, gpu);
                }
            }
        }
    }

    /// Slot 0 again from the bytes it holds (they include the byte of the current step): clear
    /// the sync words and run one window pass. `read` is kept.
    fn rebuild_slot(&mut self, model: &mut BrasaModel, gpu: &mut GpuContext) {
        self.clear_sync(gpu);
        let len = self.sequences[0].context.len();
        let (window, seq) = (&mut self.window, &self.sequences[0]);
        window[..len].copy_from_slice(&seq.context);
        self.window_pass(model, 0, len, false, gpu);
    }

    /// Stage waits that timed out on the host-pick path, each recovered by a window pass.
    pub fn fused_hangs(&self) -> u64 { self.hangs }

    /// Test hook: the next fused launch starts with the HUNG word already set, so its
    /// workgroups leave at their first stage wait, as after a real timeout.
    pub fn inject_hang(&mut self) { self.inject_hung = true; }

    /// Bring `serial` back near 0 long before it can reach u32::MAX, at the start of a step or
    /// of a device run (never inside one: `first` and the cancelled position are differences of
    /// serials). The parity is kept: launch s uses barrier record s & 1, which launch s - 1
    /// zeroed, so the next serial must have the parity of the one the last launch prepared.
    /// Without it a launch with serial u32::MAX that is cancelled writes FAIL = serial + 1 = 0
    /// and the cancel is not seen. (Skipping only the value u32::MAX would break the parity.)
    pub(super) fn settle_serial(&mut self) { self.serial = settled_serial(self.serial); }

    /// Record of slot 0 for the byte it read last (`step` builds the same one; one level,
    /// no copier).
    fn last_record(&mut self) {
        let seq = &self.sequences[0];
        let n = seq.context.len();
        let r = &mut self.record[..SEQ];
        r.fill(0);
        r[ROW] = n as i32 - 1;
        (r[ROW + 1], r[ROW + 2]) = (seq.blocks.words as i32 - 1, seq.blocks.phrases as i32 - 1);
        r[ON] = 1;
        (r[OPEN], r[OPEN + 1]) = (seq.blocks.open as i32 + 1, seq.blocks.in_phrase as i32 + 1);
        for j in 0..MAX_LAGS { r[BYTES + j] = if j < n { seq.context[n - 1 - j] as i32 } else { -1 }; }
    }

    /// Launch `bd_pick` for byte `slot` of the picked buffer, uniform number `index`.
    fn launch_pick(&self, slot: usize, index: u64, k: usize, inv_t: f32, seed: u64, gpu: &mut GpuContext) {
        assert!(slot < self.picked_host.len() && (1..=V).contains(&k), "pick {slot} of {}, k {k}", self.picked_host.len());
        let mut a = Args::new().ptr(self.ctl.0).ptr(self.out.0).ptr(self.sync.0).ptr(self.picked.0).i32(slot as i32).i32(k as i32)
            .f32(inv_t).u32(seed as u32).u32((seed >> 32) as u32).u32(index as u32).u32((index >> 32) as u32);
        run_threads("bd_pick", 1, BLOCK, 0, &mut a, gpu);
    }

    /// Go back `k` bytes in slot 0 (bytes the device read past a stop string): one window
    /// pass over the context without them.
    fn rewind(&mut self, model: &mut BrasaModel, k: usize, gpu: &mut GpuContext) {
        let keep = self.sequences[0].context.len() - k;
        let read = self.sequences[0].read - k;
        let (window, seq) = (&mut self.window, &self.sequences[0]);
        window[..keep].copy_from_slice(&seq.context[..keep]);
        self.window_pass(model, 0, keep, false, gpu);
        self.sequences[0].read = read;
    }

    /// Generate up to `n` bytes of slot 0 after what it has read, appending them to `out`.
    /// Byte number `first_index + i` uses the uniform number `uniform24(seed, first_index + i)`.
    /// Ends early, with `Ok(true)`, right after the first byte that completes one of `stops`
    /// (the stop string is in `out`; the caller removes it); the slot has then read exactly
    /// the bytes in `out`.
    ///
    /// Without `device_pick`: each byte is picked on the host from the logits ([`pick_top_k`])
    /// and read with [`step`](Self::step). With it: the device picks every byte and feeds it
    /// to the next step; the host waits once per run of up to a window of bytes (64 bytes
    /// when there are stop strings; bytes read past a stop are undone by one window pass),
    /// and once more when the window is full, to rebuild it.
    ///
    /// An error (NaN or +inf among the logits, a stage barrier that timed out) leaves the
    /// slot without a text: start it again.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(&mut self, model: &mut BrasaModel, n: usize, sampler: &Sampler, first_index: u64, stops: &[&[u8]],
                    out: &mut Vec<u8>, gpu: &mut GpuContext) -> Result<bool, String> {
        assert_eq!(self.used, 1, "generate is for one sequence");
        assert!(!self.sequences[0].context.is_empty(), "start the text first");
        let k = sampler.top_k.clamp(1, V);
        if k > 1 && !(sampler.temperature > 0.0 && sampler.temperature.is_finite()) {
            return Err(format!("temperature {} with top-k {k}", sampler.temperature));
        }
        let inv_t = if k == 1 { 1.0 } else { 1.0 / sampler.temperature };
        out.reserve(n);
        if !self.options.device_pick {
            for i in 0..n {
                self.mark(None, gpu);
                let b = pick_top_k(self.logits(0), k, inv_t, uniform24(sampler.seed, first_index + i as u64))?;
                self.mark(Some(ST_HOST_PICK), gpu);
                out.push(b);
                self.step(model, &[Some(b)], gpu);
                if stop_end(out, out.len() - 1, stops).is_some() { return Ok(true); }
            }
            return Ok(false);
        }
        let t = self.window.len();
        let mut i = 0usize;
        while i < n {
            let len = self.sequences[0].context.len();
            let index = first_index + i as u64;
            if len == t {
                // Full window: the byte is picked on the device, the host rebuilds the slot.
                self.launch_pick(0, index, k, inv_t, sampler.seed, gpu);
                let mut b = [0i32; 1];
                // SAFETY: one i32 of the picked buffer.
                unsafe { gpu.copy_d2h_i32(self.picked, &mut b).expect("D2H picked byte"); }
                self.check_bad(gpu)?;
                out.push(b[0] as u8);
                self.step(model, &[Some(b[0] as u8)], gpu);
                i += 1;
                if stop_end(out, out.len() - 1, stops).is_some() { return Ok(true); }
                continue;
            }
            let chunk = (n - i).min(t - len).min(if stops.is_empty() { RUN_CAP } else { STOP_CHUNK });
            self.last_record();
            // SAFETY: `ctl` holds one record.
            unsafe { gpu.copy_h2d_i32(&self.record[..SEQ], self.ctl).expect("H2D step record"); }
            if self.half_stale(model, false) { self.refresh_half(model, false, gpu); }
            self.on = [true, false, false];
            self.settle_serial();
            let mut run = RunControl::new(chunk, self.launches_per_step(model).max(1));
            run.mode_before_trip = self.options.fused;
            let mut first = self.serial;
            loop {
                for j in run.round() {
                    match std::mem::replace(&mut run.resume, Resume::None) {
                        // Finish the step of byte j after a cancelled launch: its pick has run.
                        Resume::Fused(op) => self.fused_launches(model, op, gpu),
                        Resume::Separate(block) => self.kernels_from(model, block, gpu),
                        Resume::None => {
                            self.mark(None, gpu);
                            self.launch_pick(j, index + j as u64, k, inv_t, sampler.seed, gpu);
                            self.mark(Some(ST_PICK), gpu);
                            if self.options.fused == Fused::Off { self.kernels(model, gpu); } else {
                                self.fused_launches(model, 0, gpu);
                                self.mark(Some(ST_FUSED), gpu);
                            }
                            self.diag.borrow_mut().steps += 1;
                        }
                    }
                }
                // SAFETY: SYNC_WORDS words after the logits.
                unsafe { gpu.copy_d2h(self.sync, &mut self.logits[V..V + SYNC_WORDS]).expect("D2H sync words"); }
                if self.logits[V + SYNC_HUNG].to_bits() != 0 {
                    // The launches after the timed-out one in this run (at most RUN_CAP bytes,
                    // STOP_CHUNK with stop strings) still ran: a barrier that is already met
                    // and `bd_pick` do not look at HUNG. They stay inside the buffers (ROW is
                    // bounded by the run) and their bytes are dropped here with the text; the
                    // cost is bounded by the run, about 0.3 s at most at 177 M.
                    self.hangs += 1;
                    self.abandon(gpu);
                    return Err("fused step: a stage barrier waited more than 100 ms; start the text again".into());
                }
                let fail = self.logits[V + SYNC_FAIL].to_bits();
                if fail == 0 {
                    if run.succeeded() { break; }
                    continue;
                }
                let at = fail.wrapping_sub(1).wrapping_sub(first) as usize;
                assert!(at < chunk * run.per, "cancelled serial outside this run");
                self.retries += 1;
                self.zero_sync(gpu);
                // Byte j alone is finished next (a fused retry or the separate kernels); the
                // bytes after it, which did nothing behind the failed launch, follow in one round.
                let (j, op) = run.cancelled(at);
                match run.resume {
                    Resume::Fused(_) => first = self.serial.wrapping_sub(at as u32),
                    _ => {
                        self.fallbacks += 1;
                        // Breaker: this generator stops launching the fused step.
                        self.trip();
                        run.resume = Resume::Separate(self.block_of_mode(run.mode_before_trip, op));
                        first = self.serial.wrapping_sub(((j + 1) * run.per) as u32);
                    }
                }
            }
            self.check_bad(gpu)?;
            // SAFETY: `chunk` <= t i32 of the picked buffer.
            unsafe { gpu.copy_d2h_i32(self.picked, &mut self.picked_host[..chunk]).expect("D2H picked bytes"); }
            let from = out.len();
            for jj in 0..chunk {
                let b = self.picked_host[jj] as u8;
                debug_assert!(self.picked_host[jj] >= 0, "byte {jj} of the run was not picked");
                let seq = &mut self.sequences[0];
                seq.push(b, &model.config);
                seq.read += 1;
                out.push(b);
            }
            i += chunk;
            if let Some(e) = stop_end(out, from, stops) {
                let past = out.len() - e;
                out.truncate(e);
                if past > 0 { self.rewind(model, past, gpu); }
                return Ok(true);
            }
        }
        // Keep the host copy of the logits current (one copy per call, not per byte).
        // SAFETY: V logits of slot 0.
        unsafe { gpu.copy_d2h(self.out, &mut self.logits[..V]).expect("D2H logits"); }
        Ok(false)
    }

    /// Test hook: `bd_pick` alone on `logits` (they overwrite the device logits of slot 0, so
    /// start the text again afterwards). Byte number `index` of `sampler`'s stream.
    pub fn pick_on_device(&mut self, logits: &[f32], sampler: &Sampler, index: u64, gpu: &mut GpuContext) -> Result<u8, String> {
        assert!(logits.len() == V && self.used == 1, "256 logits, one sequence");
        let k = sampler.top_k.clamp(1, V);
        if k > 1 && !(sampler.temperature > 0.0 && sampler.temperature.is_finite()) {
            return Err(format!("temperature {} with top-k {k}", sampler.temperature));
        }
        let inv_t = if k == 1 { 1.0 } else { 1.0 / sampler.temperature };
        // SAFETY: `out` holds V logits; the record buffer holds SEQ ints.
        unsafe {
            gpu.copy_h2d(logits, self.out).expect("H2D logits");
            gpu.copy_h2d_i32(&self.record[..SEQ], self.ctl).expect("H2D record");
        }
        self.clear_sync(gpu);
        self.launch_pick(0, index, k, inv_t, sampler.seed, gpu);
        let mut b = [0i32; 1];
        // SAFETY: one i32 of the picked buffer.
        unsafe { gpu.copy_d2h_i32(self.picked, &mut b).expect("D2H picked byte"); }
        self.check_bad(gpu)?;
        Ok(b[0] as u8)
    }

    /// A picked logit was NaN or +inf (`generate::draw` refuses those): the device has read
    /// bytes the host will not keep, so the text is abandoned and the call fails.
    fn check_bad(&mut self, gpu: &mut GpuContext) -> Result<(), String> {
        // SAFETY: SYNC_WORDS words after the logits.
        unsafe { gpu.copy_d2h(self.sync, &mut self.logits[V..V + SYNC_WORDS]).expect("D2H sync words"); }
        if self.logits[V + SYNC_BAD].to_bits() != 0 {
            self.abandon(gpu);
            return Err("the model returned NaN or +inf among the logits; start the text again".into());
        }
        Ok(())
    }
}

/// What the host does after reading the sync words of a step (host-pick path).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SyncAction {
    /// No cancel, no timeout: the logits are the step's.
    Done,
    /// A stage wait timed out: rebuild the slot, open the breaker.
    Hung,
    /// Launch `op` of the step was cancelled: launch again from it.
    Retry(usize),
    /// Launch `op` was cancelled FUSED_RETRIES + 1 times: the separate kernels finish.
    Fallback(usize),
}

/// The decision of `read_fused` from the FAIL and HUNG words, the step's first serial, its
/// launches and the retries done.
pub(crate) fn sync_action(fail: u32, hung: u32, first: u32, per: usize, attempts: usize) -> SyncAction {
    if hung != 0 { return SyncAction::Hung; }
    if fail == 0 { return SyncAction::Done; }
    let op = fail.wrapping_sub(1).wrapping_sub(first) as usize;
    assert!(op < per, "cancelled serial outside this step");
    if attempts < FUSED_RETRIES { SyncAction::Retry(op) } else { SyncAction::Fallback(op) }
}

/// Serials at or above this go back near 0 (`settle_serial`). A run launches at most
/// RUN_CAP x (blocks + 1) x (FUSED_RETRIES + 1) serials, far below the 2^20 margin.
const SERIAL_LIMIT: u32 = u32::MAX - (1 << 20);

/// `s`, or `s & 1` (same parity) once it reaches SERIAL_LIMIT.
pub(crate) fn settled_serial(s: u32) -> u32 { if s >= SERIAL_LIMIT { s & 1 } else { s } }

/// How the device loop of `generate` goes on after a cancelled launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Resume {
    None,
    Fused(usize),
    Separate(usize),
}

/// Most bytes the device generates between two looks of the host. It bounds what a cancelled
/// launch wastes: every launch after it in the same run does nothing, so up to two launches
/// per remaining byte are spent; one sync per 256 bytes costs about 30 us.
const RUN_CAP: usize = 256;

/// Which bytes of a device run are launched next, and how a cancelled launch is recovered.
///
/// A round launches bytes `j0..end`. A cancel at byte `j` makes the next round byte `j` alone
/// (the cancelled step finished by a fused retry, or after FUSED_RETRIES retries by the
/// separate kernels); the round after that is `j + 1..chunk`. So retries never launch the
/// tail of the run again: launches grow linearly with the run, not with its square (the
/// first version relaunched the whole tail on every retry: 6 x the run per byte at 80
/// workgroups, which never all became resident).
pub(crate) struct RunControl {
    chunk: usize,
    pub(crate) per: usize,
    j0: usize,
    end: usize,
    attempts: usize,
    last_j: usize,
    pub(crate) resume: Resume,
    /// Fused mode of the run (the breaker may change the generator's afterwards).
    pub(crate) mode_before_trip: Fused,
}

impl RunControl {
    pub(crate) fn new(chunk: usize, per: usize) -> Self {
        Self { chunk, per, j0: 0, end: chunk, attempts: 0, last_j: usize::MAX, resume: Resume::None, mode_before_trip: Fused::Off }
    }

    /// Bytes of the next round.
    pub(crate) fn round(&self) -> std::ops::Range<usize> { self.j0..self.end }

    /// The round ended without a cancel: true when the run is done.
    pub(crate) fn succeeded(&mut self) -> bool {
        if self.end == self.chunk { return true; }
        (self.j0, self.end) = (self.end, self.chunk);
        false
    }

    /// Launch `at` of the run (byte `at / per`, launch `at % per`) was cancelled: the byte and
    /// launch; `resume` says how byte j goes on.
    pub(crate) fn cancelled(&mut self, at: usize) -> (usize, usize) {
        let (j, op) = (at / self.per, at % self.per);
        if j != self.last_j { (self.attempts, self.last_j) = (0, j); }
        self.resume = if self.attempts < FUSED_RETRIES { self.attempts += 1; Resume::Fused(op) } else { Resume::Separate(op) };
        (self.j0, self.end) = (j, j + 1);
        (j, op)
    }
}

/// Bytes the device reads between two looks at the stop strings.
const STOP_CHUNK: usize = 64;

/// End (exclusive) of the first stop string in `out` that ends at index `from` or later.
pub fn stop_end(out: &[u8], from: usize, stops: &[&[u8]]) -> Option<usize> {
    (from..out.len()).find(|&p| stops.iter().any(|s| !s.is_empty() && s.len() <= p + 1 && &out[p + 1 - s.len()..=p] == *s)).map(|p| p + 1)
}

#[cfg(test)]
mod tests {
    use super::stop_end;
    use crate::cache::fused_config_unsupported;
    use crate::config::BrasaConfig;

    #[test]
    fn stop_strings_end_at_their_last_byte() {
        let stops: [&[u8]; 2] = [b"\n\n", b"R:"];
        assert_eq!(stop_end(b"abc\n\nxyz", 0, &stops), Some(5));
        assert_eq!(stop_end(b"abc\n\nxyz", 5, &stops), None);
        // A stop that straddles the bytes before `from` still counts when it ends after it.
        assert_eq!(stop_end(b"abcR:", 4, &stops), Some(5));
        assert_eq!(stop_end(b"abc", 0, &stops), None);
        assert_eq!(stop_end(b"abc", 0, &[]), None);
        assert_eq!(stop_end(b"R", 0, &stops), None);
    }

    /// Drive `RunControl` as `generate` does against a device whose fused launches cancel as
    /// `cancels(byte, op, try)` says, and count launches: pick + `per` fused per byte; a fused
    /// retry from its launch on; after the first fallback the breaker is open and a byte is
    /// pick + 1 (its separate kernels counted as one).
    fn simulate(chunk: usize, per: usize, cancels: impl Fn(usize, usize, usize) -> bool) -> (usize, usize) {
        use super::{Resume, RunControl};
        let mut run = RunControl::new(chunk, per);
        let (mut launches, mut fallbacks, mut tries) = (0, 0, std::collections::HashMap::new());
        let mut tripped = false;
        loop {
            let mut fail = None;
            for j in run.round() {
                let ops = match std::mem::replace(&mut run.resume, Resume::None) {
                    Resume::Fused(op) => op..per,
                    Resume::Separate(_) => { launches += 1; 0..0 }
                    Resume::None if tripped => { launches += 2; 0..0 }
                    Resume::None => { launches += 1; 0..per }
                };
                for op in ops {
                    launches += 1;
                    if fail.is_some() { continue; }
                    let t = tries.entry((j, op)).or_insert(0usize);
                    *t += 1;
                    if cancels(j, op, *t) { fail = Some(j * per + op); }
                }
            }
            match fail {
                None => if run.succeeded() { break; },
                Some(at) => {
                    run.cancelled(at);
                    if matches!(run.resume, Resume::Separate(_)) { fallbacks += 1; tripped = true; }
                }
            }
        }
        (launches, fallbacks)
    }

    #[test]
    fn sync_words_decide_retry_fallback_and_hang_without_panicking() {
        use super::{sync_action, SyncAction};
        let first = 1000;
        assert_eq!(sync_action(0, 0, first, 12, 0), SyncAction::Done);
        // HUNG wins over everything and is an action, not a panic.
        assert_eq!(sync_action(0, 1, first, 12, 0), SyncAction::Hung);
        assert_eq!(sync_action(first + 4, 1, first, 12, 3), SyncAction::Hung);
        // FAIL = serial + 1 of the cancelled launch.
        assert_eq!(sync_action(first + 1 + 3, 0, first, 12, 0), SyncAction::Retry(3));
        assert_eq!(sync_action(first + 1 + 3, 0, first, 12, 5), SyncAction::Fallback(3));
        // Across the wrap of the serial.
        assert_eq!(sync_action(2u32.wrapping_add(1), 0, u32::MAX - 1, 12, 0), SyncAction::Retry(4));
    }

    #[test]
    fn serial_never_reaches_the_value_that_hides_a_cancel() {
        use super::{settled_serial, SERIAL_LIMIT};
        assert_eq!(settled_serial(5), 5);
        assert_eq!(settled_serial(SERIAL_LIMIT - 1), SERIAL_LIMIT - 1);
        for s in [SERIAL_LIMIT, SERIAL_LIMIT + 1, u32::MAX - 1, u32::MAX] {
            let t = settled_serial(s);
            assert!(t <= 1 && t & 1 == s & 1, "{s} -> {t}");
        }
        // A whole run from a settled serial: the largest run (RUN_CAP bytes, 64 blocks, every
        // launch retried) never makes FAIL = serial + 1 wrap to 0.
        let worst = (super::RUN_CAP * 65 * 6) as u32;
        let s = settled_serial(SERIAL_LIMIT - 1);
        assert!(s.checked_add(worst).and_then(|e| e.checked_add(1)).is_some());
    }

    #[test]
    fn cancels_cost_linear_launches_not_quadratic() {
        for &(chunk, per) in &[(256, 1), (2048, 1), (300, 12)] {
            let clean = simulate(chunk, per, |_, _, _| false).0;
            assert_eq!(clean, chunk * (per + 1));
            // One natural cancel at byte 5: the tail is launched once more, nothing else.
            let (once, f) = simulate(chunk, per, |j, op, t| j == 5 && op == 0 && t == 1);
            assert!(once <= clean + (chunk - 5) * (per + 1) + 1 && f == 0, "{chunk} {per}: {once}");
            // A launch that never fits (every try cancels, e.g. 80 workgroups on a 40-CU card): one
            // round of no-ops, 5 retries of byte 0 alone, one fallback, then the separate
            // kernels. The first version paid 6 x the tail on EVERY byte (1,666 launches per
            // byte at 256 bytes, 12,418 at 2,048).
            let (never, f) = simulate(chunk, per, |_, _, _| true);
            assert_eq!(f, 1, "one fallback, then the breaker");
            let bound = chunk * (per + 1) + 5 * per + 1 + 2 * chunk;
            println!("chunk {chunk} per {per}: clean {clean}, one cancel {once}, never fits {never} (bound {bound})");
            assert!(never <= bound, "{chunk} {per}: {never} > {bound}");
        }
    }

    #[test]
    fn fused_step_refuses_windows_that_are_not_a_multiple_of_4() {
        let base = BrasaConfig { d_model: 64, n_layers: 3, n_heads: 4, n_kv_heads: 2, d_ff: 96, max_seq_len: 256, ..BrasaConfig::tiny() };
        assert_eq!(fused_config_unsupported(&base), None);
        for t in [254, 255, 257, 1023] {
            let why = fused_config_unsupported(&BrasaConfig { max_seq_len: t, ..base.clone() }).expect("refused");
            assert!(why.contains("multiple of 4"), "{t}: {why}");
        }
        // Heads the attention has no kernel for.
        assert!(fused_config_unsupported(&BrasaConfig { n_heads: 2, n_kv_heads: 1, d_model: 256, ..base.clone() }).is_some());
    }
}
