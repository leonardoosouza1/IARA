//! The whole engine against the whole-model CPU oracle (`tests/oracle/mod.rs`):
//! logits of the full forward (f32, fp16, bf16), byte-by-byte cached generation,
//! gradients of every tensor after one backward, weights after three training
//! steps, negative controls through this same comparison code, the trainer's
//! applied schedule and decay, the initialisation, and the logits of a real
//! checkpoint. Every tolerance comes from `oracle::tol_*` (accumulated operations
//! x unit roundoff, derived in docs/BRASA-ORACLE.md), fixed before any run.
//!
//! One test per process: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_oracle -- --exact <name> --test-threads 1`
#![cfg(feature = "gpu-tests")]
#![allow(unexpected_cfgs)]

mod oracle;

use std::ffi::c_void;

use iara_brasa::batched::{BatchInput, StepCtl, StressArgs};
use iara_brasa::cache::CachedGenerator;
use iara_brasa::config::ArchConfig;
use iara_brasa::precision::Precision;
use iara_brasa::side::{fill, Finder};
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use oracle::*;

/// Windows per batch.
const B: usize = 2;

fn ctx() -> GpuContext { GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu") }

/// Configurations of every kind the oracle covers. Ten small ones (d 32, 4 heads of
/// 8, 2 KV heads, T 128) and two with head size 64 and T 512 (d 128, 2 heads, 1 KV
/// head), the second shaped like the trained 177 M model (liquid next to every
/// attention, rotary only) with two scales on top.
fn cases() -> Vec<(&'static str, Cfg)> {
    let base = Cfg { d: 32, layers: 3, heads: 4, kv: 2, ff: 48, t_max: 128, e: 8, ..Cfg::defaults() };
    let two = Cfg { coarse: 1, in_blocks: 1, out_blocks: 1, window: 64, pos_table: false, layers: 4, ..base.clone() };
    let three = Cfg { coarse: 2, phrase_blocks: 1, layers: 5, ..two.clone() };
    let wide = Cfg { d: 128, heads: 2, kv: 1, ff: 192, t_max: 512, e: 16, pos_table: false, ..base.clone() };
    vec![
        ("base, position table", base.clone()),
        ("base, rotary only", Cfg { pos_table: false, ..base.clone() }),
        ("liquid in place", Cfg { inplace: 0b010, ..base.clone() }),
        ("liquid in place, frozen", Cfg { inplace: 0b101, frozen: true, tau: (2, 64), ..base.clone() }),
        ("liquid parallel", Cfg { par: 0b111, pos_table: false, tau: (8, 2048), ..base.clone() }),
        ("two scales", two.clone()),
        ("two scales, table, wide bytes", Cfg { window: 0, pos_table: true, layers: 3, ..two.clone() }),
        ("three scales", three.clone()),
        ("two scales, liquid parallel", Cfg { par: 0b1111, tau: (8, 2048), ..two.clone() }),
        ("three scales, liquid parallel", Cfg { par: 0b11111, tau: (8, 2048), ..three }),
        ("head 64, T 512, liquid parallel", Cfg { par: 0b111, tau: (8, 2048), ..wide.clone() }),
        ("head 64, T 512, two scales, liquid", Cfg { coarse: 1, in_blocks: 1, out_blocks: 1, window: 256, layers: 4, par: 0b1111, tau: (8, 2048), ..wide }),
    ]
}

/// The engine configuration of an oracle configuration.
fn engine_cfg(c: &Cfg) -> BrasaConfig {
    BrasaConfig {
        d_model: c.d, n_layers: c.layers, n_heads: c.heads, n_kv_heads: c.kv, d_ff: c.ff, max_seq_len: c.t_max,
        conv_kernels: vec![3, 5, 7], norm_eps: c.eps as f32, byte_embed_dim: c.e,
        liquid_layers: c.inplace, liquid_frozen: c.frozen, liquid_gate_random: false, liquid_channels: c.channels, liquid_tau: c.tau,
        arch: ArchConfig {
            coarse: c.coarse, in_blocks: c.in_blocks, out_blocks: c.out_blocks, phrase_blocks: c.phrase_blocks,
            byte_window: c.window, no_positions: !c.pos_table, liquid_parallel: c.par, ..ArchConfig::default()
        },
        ..BrasaConfig::tiny()
    }
}

/// Engine model holding exactly the oracle's weights (every name and length must match).
fn engine(o: &Model, prec: Precision, gpu: &mut GpuContext) -> BrasaModel {
    let mut m = BrasaModel::new(engine_cfg(&o.cfg));
    m.init_weights(1, gpu); // frozen gate constants and buffers outside the parameters
    m.init_rope_cache(ROPE_BASE as f32, gpu);
    m.init_adam(gpu);
    m.precision = prec;
    let want = o.cfg.params();
    let params = m.params();
    assert_eq!(params.len(), want.len(), "engine has {} tensors, oracle {}", params.len(), want.len());
    for p in &params {
        let v: Vec<f32> = o.w.get(p.name()).iter().map(|x| *x as f32).collect();
        assert_eq!(v.len(), p.weight().len(), "{}", p.name());
        unsafe { gpu.copy_h2d(&v, GpuPtr(p.weight().ptr() as *mut c_void)).unwrap(); }
    }
    drop(params);
    m.weights_changed();
    m
}

/// The deliberate mistake of the negative controls: rows 0 and 1 of block 1's K
/// projection exchanged in the ENGINE (two dimensions of the keys swapped).
fn break_engine(m: &mut BrasaModel, gpu: &mut GpuContext) {
    let p = m.params().into_iter().find(|p| p.name() == "brasa.layer.1.attn.k_proj.weight").expect("block 1 has an attention");
    let d = p.shape()[1];
    let mut w = p.weight().to_host_f32().unwrap();
    let (a, b) = w.split_at_mut(d);
    a.swap_with_slice(&mut b[..d]);
    unsafe { gpu.copy_h2d(&w, GpuPtr(p.weight().ptr() as *mut c_void)).unwrap(); }
    m.weights_changed();
}

fn windows(seed: u64, n: usize, t: usize) -> Vec<u8> { text(n * (t + 1), seed) }

fn io(dev: GpuPtr, b: usize, t: usize) -> BatchInput {
    BatchInput { input: dev, target: GpuPtr((dev.0 as usize + 1) as *mut c_void), stride: t + 1, batch: b, seq_len: t }
}

fn pair(bytes: &[u8], s: usize, t: usize) -> (Vec<u8>, Vec<u8>) {
    (bytes[s * (t + 1)..s * (t + 1) + t].to_vec(), bytes[s * (t + 1) + 1..(s + 1) * (t + 1)].to_vec())
}

fn half_unit(p: Precision) -> f64 {
    match p { Precision::F32 => 0.0, Precision::Fp16 => U16, Precision::Bf16 => UBF16 }
}

/// Upload windows and the block tables of one training step, as the trainer does.
fn upload_step(m: &mut BrasaModel, bytes: &[u8], dev: GpuPtr, t: usize, ctl: StepCtl, gpu: &mut GpuContext) {
    unsafe { gpu.copy_h2d_bytes(bytes, dev).unwrap(); }
    m.begin_window(&[ctl], None, None, gpu);
    if m.side_len(t) > 0 {
        let mut out = vec![0u16; B * m.side_len(t)];
        let mut f = Finder::with_table(t, None);
        fill(&m.config.arch, bytes, t + 1, B, t, &mut f, &mut out);
        m.upload_side(0, &out, gpu).unwrap();
    }
}

/// Logits of B windows: (largest row gap, mean row gap, rows whose top-1 differs).
fn logits_gap(o: &Model, m: &mut BrasaModel, bytes: &[u8], gpu: &mut GpuContext) -> (f64, f64, usize) {
    let t = o.cfg.t_max;
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    m.ensure_batch(B, t, 1, gpu);
    m.upload_windows(bytes, dev, t + 1, B, t, gpu).unwrap();
    m.forward_eval(&io(dev, B, t), gpu);
    let mut got = vec![0f32; B * t * 256];
    m.logits_rows(0, B * t, &mut got, gpu);
    m.forget_windows(dev, gpu);
    unsafe { gpu.free(dev).unwrap(); }
    let (mut worst, mut mean, mut miss) = (0.0f64, 0.0f64, 0usize);
    for s in 0..B {
        let (x, _) = pair(bytes, s, t);
        let (want, _) = o.forward(&x, false);
        for r in 0..t {
            let g: Vec<f64> = got[(s * t + r) * 256..][..256].iter().map(|v| *v as f64).collect();
            let w = &want[r * 256..(r + 1) * 256];
            let e = row_gap(&g, w);
            worst = worst.max(e);
            mean += e / (B * t) as f64;
            if argmax(&g) != argmax(w) { miss += 1; }
        }
    }
    (worst, mean, miss)
}

/// Oracle gradient (sum over the B windows of each window's mean-loss gradient) and loss.
fn oracle_grads(o: &Model, bytes: &[u8]) -> (Grads, f64) {
    let t = o.cfg.t_max;
    let mut want = Grads::new();
    let mut loss = 0.0;
    for s in 0..B {
        let (x, y) = pair(bytes, s, t);
        let (l, g) = o.grads(&x, &y);
        loss += l / B as f64;
        for (k, v) in g { match want.get_mut(&k) { Some(a) => a.iter_mut().zip(&v).for_each(|(a, b)| *a += b), None => { want.insert(k, v); } } }
    }
    (want, loss)
}

/// One batched backward as the trainer runs it: (worst tensor error, its name, engine loss).
fn grads_gap(want: &Grads, m: &mut BrasaModel, bytes: &[u8], t: usize, gpu: &mut GpuContext) -> (f64, String, f64) {
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    m.ensure_batch(B, t, 1, gpu);
    upload_step(m, bytes, dev, t, StepCtl::default(), gpu);
    let scale = if m.precision == Precision::F32 { 1.0 } else { m.loss_scale_state()[0] as f64 };
    m.forward_batch(&io(dev, B, t), &StressArgs::OFF, gpu);
    m.backward_batch(false, gpu);
    let gl = m.sample_losses(B).iter().map(|x| *x as f64 / t as f64).sum::<f64>() / B as f64;
    unsafe { gpu.free(dev).unwrap(); }
    let all = want.values().flatten().map(|v| v * v).sum::<f64>().sqrt();
    let mut worst = (0.0f64, String::new());
    for p in m.params() {
        let got: Vec<f64> = p.grad().to_host_f32().unwrap().iter().map(|v| *v as f64 / scale).collect();
        let (d, n) = l2_diff(&got, &want[p.name()]);
        let e = d / n.max(1e-3 * all);
        if e > worst.0 || !e.is_finite() { worst = (e, p.name().to_string()); }
    }
    (worst.0, worst.1, gl)
}

/// Cached generation over `bytes`, compared with the oracle at every step (or at
/// `every`-th step and at each step right after a rebuild): (worst gap, checked, top-1 misses, rebuilds).
fn cache_gap(o: &Model, m: &mut BrasaModel, bytes: &[u8], every: usize, gpu: &mut GpuContext) -> (f64, usize, usize, u64) {
    let mut g = CachedGenerator::new(m, 1, gpu).unwrap();
    let (mut worst, mut checked, mut miss) = (0.0f64, 0usize, 0usize);
    let mut last_len = 0usize;
    for n in 1..=bytes.len() {
        let got: Vec<f64> = g.next_logits(m, &bytes[..n], gpu).iter().map(|v| *v as f64).collect();
        let context = g.context(0).to_vec();
        assert!(bytes[..n].ends_with(&context) && !context.is_empty(), "context");
        let rebuilt = context.len() < last_len;
        last_len = context.len();
        if n % every != 0 && !rebuilt && n != bytes.len() { continue; }
        let (want, _) = o.forward(&context, false);
        let w = &want[(context.len() - 1) * 256..];
        worst = worst.max(row_gap(&got, w));
        if argmax(&got) != argmax(w) { miss += 1; }
        checked += 1;
    }
    let r = g.rebuilds();
    g.free(m, gpu);
    (worst, checked, miss, r)
}

fn emu_of(p: Precision) -> Option<Half> {
    match p { Precision::F32 => None, Precision::Fp16 => Some(Half::F16), Precision::Bf16 => Some(Half::Bf16) }
}

/// Logits of `B` windows against the oracle. f32: the worst-case and the
/// probabilistic bound (Higham and Mary 2019). 16-bit: against the oracle with the engine's
/// rounding emulated (`forward16`, Frobenius bound `tol_emu16`) where the
/// emulation covers the configuration; the comparison with the unrounded oracle
/// is printed as information there, and stays the assertion (worst-case bound)
/// only for configurations the emulation does not cover (scales, in-place liquid).
fn logits_against_oracle(prec: Precision) {
    let mut gpu = ctx();
    let mut bad = Vec::new();
    for (name, cfg) in cases() {
        let t = cfg.t_max;
        let o = Model::random(cfg.clone(), 21);
        let mut m = engine(&o, prec, &mut gpu);
        let bytes = windows(5, B, t);
        let got = engine_logits(&mut m, &bytes, t, &mut gpu);
        let want: Vec<f64> = (0..B).flat_map(|s| o.forward(&pair(&bytes, s, t).0, false).0).collect();
        let (worst, miss) = (max_row_gap(&got, &want), top1_misses(&got, &want));
        let tol = tol_logits_u(&cfg, t, half_unit(prec));
        let emulable = cfg.coarse == 0 && cfg.inplace == 0;
        match emu_of(prec) {
            None => {
                let tp = tol_logits_prob(&cfg, t, got.len());
                let ok = worst <= tol && worst <= tp;
                println!("f32  {name:<36} max {worst:.2e} tolerance worst-case {tol:.2e} probabilistic {tp:.2e} ({:.0}x the gap) top-1 differs at {miss}/{} {}",
                    tp / worst.max(1e-300), B * t, if ok { "ok" } else { "ABOVE TOLERANCE" });
                if !ok { bad.push(format!("{name}: {worst:.2e} > min({tol:.2e}, {tp:.2e})")); }
            }
            Some(f) if emulable => {
                let emu: Vec<f64> = (0..B).flat_map(|s| o.forward16(&pair(&bytes, s, t).0, f)).collect();
                let (fe, fx) = (frob_rel(&got, &emu), frob_rel(&got, &want));
                let te = tol_emu16(frob_rel(&emu, &want), tol_logits_prob(&cfg, t, got.len()));
                let ok = fe <= te;
                println!("{:<4} {name:<36} against emulated: Frobenius {fe:.2e} (tolerance {te:.2e}); against f64 (information): Frobenius {fx:.2e}, max row {worst:.2e}, top-1 differs at {miss}/{} {}",
                    f.name(), B * t, if ok { "ok" } else { "ABOVE TOLERANCE" });
                if !ok { bad.push(format!("{name}: emulated Frobenius {fe:.2e} > {te:.2e}")); }
            }
            Some(f) => {
                let ok = worst <= tol;
                println!("{:<4} {name:<36} (not emulated: scales / in-place liquid) max {worst:.2e} worst-case tolerance {tol:.2e} top-1 differs at {miss}/{} {}",
                    f.name(), B * t, if ok { "ok" } else { "ABOVE TOLERANCE" });
                if !ok { bad.push(format!("{name}: {worst:.2e} > {tol:.2e}")); }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// Engine logits of the `B` windows in `bytes` (rows of 256, widened to f64).
fn engine_logits(m: &mut BrasaModel, bytes: &[u8], t: usize, gpu: &mut GpuContext) -> Vec<f64> {
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    m.ensure_batch(B, t, 1, gpu);
    m.upload_windows(bytes, dev, t + 1, B, t, gpu).unwrap();
    m.forward_eval(&io(dev, B, t), gpu);
    let mut got = vec![0f32; B * t * 256];
    m.logits_rows(0, B * t, &mut got, gpu);
    m.forget_windows(dev, gpu);
    unsafe { gpu.free(dev).unwrap(); }
    got.into_iter().map(|v| v as f64).collect()
}

fn top1_misses(a: &[f64], b: &[f64]) -> usize {
    a.chunks(256).zip(b.chunks(256)).filter(|(x, y)| argmax(x) != argmax(y)).count()
}

#[test]
fn logits_f32() { logits_against_oracle(Precision::F32); }

#[test]
fn logits_fp16() { logits_against_oracle(Precision::Fp16); }

/// bf16 products with f32 sums (the 177 M model's training precision; emulated on RDNA2,
/// and without the MFMA attention, which exists only on gfx942).
#[test]
fn logits_bf16() { logits_against_oracle(Precision::Bf16); }

/// Cached generation, byte by byte from the first byte through two or more window
/// rebuilds: each step equals the oracle's forward of the generator's context
/// (every step for T 128; every 25th step and every step after a rebuild for T 512).
#[test]
fn cached_generation() {
    let mut gpu = ctx();
    let mut bad = Vec::new();
    for (name, cfg) in cases() {
        let t = cfg.t_max;
        let o = Model::random(cfg.clone(), 22);
        let mut m = engine(&o, Precision::F32, &mut gpu);
        let bytes = text(t * 2 + t / 3, 8);
        let (worst, checked, miss, rebuilds) = cache_gap(&o, &mut m, &bytes, if t > 128 { 25 } else { 1 }, &mut gpu);
        let tol = tol_logits(&cfg, t, false);
        let ok = worst <= tol;
        println!("{name:<36} {} bytes, {checked} checked, {rebuilds} rebuilds, max {worst:.2e} tolerance {tol:.2e} top-1 differs at {miss} {}",
            bytes.len(), if ok { "ok" } else { "ABOVE TOLERANCE" });
        if !ok { bad.push(format!("{name}: {worst:.2e} > {tol:.2e}")); }
        assert!(rebuilds >= 2, "{name}: the window never filled");
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// Gradient of every tensor after one batched backward (as the trainer runs it):
/// f32 with stored and recomputed blocks, fp16, and bf16 for the head-64 cases.
#[test]
fn gradients() {
    let mut gpu = ctx();
    let mut bad = Vec::new();
    for (name, cfg) in cases() {
        let t = cfg.t_max;
        let bytes = windows(6, B, t);
        let o = Model::random(cfg.clone(), 23);
        let (want, loss) = oracle_grads(&o, &bytes);
        let mut runs = vec![(Precision::F32, false), (Precision::F32, true), (Precision::Fp16, false)];
        if t > 128 { runs.push((Precision::Bf16, false)); }
        for (prec, recompute) in runs {
            let mut m = engine(&o, prec, &mut gpu);
            m.set_recompute_blocks(recompute);
            let (worst, which, gl) = grads_gap(&want, &mut m, &bytes, t, &mut gpu);
            let tol = tol_grads_u(&cfg, B, t, half_unit(prec));
            let ok = worst <= tol;
            println!("{:<4} recompute={recompute:<5} {name:<36} loss oracle {loss:.6} engine {gl:.6} worst tensor {which} {worst:.2e} tolerance {tol:.2e} {}",
                prec.name(), if ok { "ok" } else { "ABOVE TOLERANCE" });
            if !ok { bad.push(format!("{} {recompute} {name}: {which} {worst:.2e} > {tol:.2e}", prec.name())); }
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// Negative controls THROUGH the comparison code above: the engine gets a
/// deliberate mistake (two key dimensions of block 1 exchanged) and the same
/// functions that pass the healthy engine must report it above tolerance, for the
/// logits, the gradients and the cached generation, at T 128 and at head size 64.
#[test]
fn negative_controls() {
    let mut gpu = ctx();
    let picks = [0usize, 11];
    let mut missed = Vec::new();
    for (name, cfg) in picks.iter().map(|&i| cases().swap_remove(i)) {
        let t = cfg.t_max;
        let o = Model::random(cfg.clone(), 25);
        let tl = tol_logits(&cfg, t, false);
        let tg = tol_grads(&cfg, B, t, false);
        // Healthy engine first: the same calls pass.
        let mut m = engine(&o, Precision::F32, &mut gpu);
        let bytes = windows(9, B, t);
        let (ok_l, _, _) = logits_gap(&o, &mut m, &bytes, &mut gpu);
        let (want, _) = oracle_grads(&o, &bytes);
        let (ok_g, _, _) = grads_gap(&want, &mut m, &bytes, t, &mut gpu);
        assert!(ok_l <= tl && ok_g <= tg, "{name}: the healthy engine fails ({ok_l:.2e}, {ok_g:.2e})");
        // Broken engine.
        let mut m = engine(&o, Precision::F32, &mut gpu);
        break_engine(&mut m, &mut gpu);
        let (bl, _, miss) = logits_gap(&o, &mut m, &bytes, &mut gpu);
        let (bg, which, _) = grads_gap(&want, &mut m, &bytes, t, &mut gpu);
        let stream = text(t + t / 2, 10);
        let (bc, _, _, _) = cache_gap(&o, &mut m, &stream, if t > 128 { 25 } else { 1 }, &mut gpu);
        println!("{name:<36} broken engine: logits {bl:.2e} ({:.0}x tolerance, top-1 differs at {miss}) | gradients {bg:.2e} at {which} ({:.0}x) | cache {bc:.2e} ({:.0}x) | healthy {ok_l:.2e} / {ok_g:.2e}",
            bl / tl, bg / tg, bc / tl);
        for (what, v, tol) in [("logits", bl, tl), ("gradients", bg, tg), ("cache", bc, tl)] {
            if !(v > tol) { missed.push(format!("{name}: {what} {v:.2e} <= {tol:.2e}")); }
        }
    }
    assert!(missed.is_empty(), "a deliberate engine mistake passed the comparison: {missed:?}");
}

/// Weights after three training steps (cosine schedule with warm-up, clip, weight
/// decay), each step on new windows, against the oracle's steps. Both sides take the
/// learning rate from the engine's `lr_value` here; the trainer's own call site is
/// checked by `trainer_applies_documented_schedule_and_decay`.
///
/// Bound per element (derived in docs/BRASA-ORACLE.md): with the gradient tolerance
/// `tg`, an element whose oracle gradient is at least `10 tg |g_tensor|` at every
/// step has a relative gradient error `eps <= tg (|g_tensor| / |g| + 1)` (the `+1`
/// for the clip scale), and its Adam update `u = m^ / sqrt(v^)` moves by at most
/// `2 eps A / (1 - eps)` with `A = sum w_s |g_s| / sqrt(sum w'_s g_s^2)`; any other
/// element by at most `2 C` with `C = sqrt(sum w_s^2 / w'_s)` (Cauchy-Schwarz).
#[test]
fn three_steps() {
    use iara_brasa::trainer::lr_value;
    use iara_brasa::LrSchedule;
    let mut gpu = ctx();
    let (lr0, warm, total, clip, wd) = (2e-3f32, 2u64, 3u64, 1.0f32, 0.01f32);
    let mut bad = Vec::new();
    let picks = [0usize, 2, 3, 4, 7, 9, 11];
    for (name, cfg) in picks.iter().map(|&i| cases().swap_remove(i)) {
        let t = cfg.t_max;
        let all = windows(7, 3 * B, t);
        let dev = gpu.alloc_bytes(B * (t + 1)).unwrap();
        let mut o = Model::random(cfg.clone(), 24);
        let mut m = engine(&o, Precision::F32, &mut gpu);
        m.ensure_batch(B, t, 1, &mut gpu);
        let tg = tol_grads(&cfg, B, t, false);
        let mut adam = Adam::default();
        // Per element: (all steps determined, bound of a determined element, bound otherwise, largest eps so far).
        let mut track: std::collections::BTreeMap<String, Vec<(bool, f64, f64, f64)>> = Default::default();
        let (b1, b2) = (0.9f32 as f64, 0.999f32 as f64);
        let mut hist: std::collections::BTreeMap<String, Vec<Vec<f64>>> = Default::default();
        let mut etas = Vec::new();
        for k in 0..3u64 {
            let lr = lr_value(LrSchedule::Cosine, lr0, lr0 * 0.01, warm, total, k);
            let bytes = &all[k as usize * B * (t + 1)..(k as usize + 1) * B * (t + 1)];
            upload_step(&mut m, bytes, dev, t, StepCtl { lr, clip, ..Default::default() }, &mut gpu);
            m.forward_batch(&io(dev, B, t), &StressArgs::OFF, &mut gpu);
            m.backward_batch(false, &mut gpu);
            m.optimizer_step_batch(0.9, 0.999, 1e-8, wd, &mut gpu);
            let batch: Vec<(Vec<u8>, Vec<u8>)> = (0..B).map(|s| pair(bytes, s, t)).collect();
            let r = o.step(&batch, lr as f64, clip as f64, wd as f64, &mut adam);
            etas.push(lr as f64 / (1.0 - b1.powi(k as i32 + 1)));
            for (n, g) in &r.grads {
                let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
                let h = hist.entry(n.clone()).or_default();
                h.push(g.iter().map(|v| v / B as f64 * r.clip_scale).collect());
                let tr = track.entry(n.clone()).or_insert_with(|| vec![(true, 0.0, 0.0, 0.0); g.len()]);
                let st = h.len();
                // Weights of m^ and v^ over the steps so far.
                let w: Vec<f64> = (0..st).map(|s| (1.0 - b1) * b1.powi((st - 1 - s) as i32) / (1.0 - b1.powi(st as i32))).collect();
                let w2: Vec<f64> = (0..st).map(|s| (1.0 - b2) * b2.powi((st - 1 - s) as i32) / (1.0 - b2.powi(st as i32))).collect();
                let c = (0..st).map(|s| w[s] * w[s] / w2[s]).sum::<f64>().sqrt();
                let eta = lr as f64 / (1.0 - b1.powi(st as i32));
                for i in 0..g.len() {
                    let det = g[i].abs() >= 10.0 * tg * norm;
                    let eps = if det { tg * (norm / g[i].abs() + 1.0) } else { 1.0 };
                    let num: f64 = (0..st).map(|s| w[s] * h[s][i].abs()).sum();
                    let den: f64 = (0..st).map(|s| w2[s] * h[s][i] * h[s][i]).sum::<f64>().sqrt();
                    let a = if den > 0.0 { num / den } else { 0.0 };
                    let e = &mut tr[i];
                    e.0 &= det;
                    // u of this step reads every gradient so far: the largest error counts.
                    e.3 = e.3.max(eps);
                    e.1 += eta * 2.0 * e.3 * a / (1.0 - e.3.min(0.5));
                    e.2 += eta * 2.0 * c;
                }
            }
        }
        unsafe { gpu.free(dev).unwrap(); }
        let Source::Mem(map) = &o.w else { unreachable!() };
        let (mut det_n, mut other_n, mut worst_det, mut worst_other) = (0usize, 0usize, 0.0f64, 0.0f64);
        let mut worst_at = String::new();
        let mut fails = Vec::new();
        for p in m.params() {
            let got = p.weight().to_host_f32().unwrap();
            let want = &map[p.name()].1;
            let tr = &track[p.name()];
            for i in 0..got.len() {
                let d = (got[i] as f64 - want[i]).abs();
                let floor = 4.0 * U32 * want[i].abs() + 8.0 * U32 * etas.iter().sum::<f64>();
                let (bound, det) = if tr[i].0 { (tr[i].1 + floor, true) } else { (tr[i].2 + floor, false) };
                if det {
                    det_n += 1;
                    if d / bound > worst_det { worst_det = d / bound; worst_at = format!("{}[{i}] diff {d:.2e} bound {bound:.2e}", p.name()); }
                } else { other_n += 1; worst_other = worst_other.max(d / bound); }
                if d > bound && fails.len() < 5 { fails.push(format!("{}[{i}] differs by {d:.2e}, bound {bound:.2e} (determined {det})", p.name())); }
            }
        }
        let ok = fails.is_empty();
        println!("{name:<36} determined {det_n} worst/bound {worst_det:.2e} ({worst_at}) | others {other_n} worst/bound {worst_other:.2e} {}",
            if ok { "ok" } else { "ABOVE BOUND" });
        for f in &fails { println!("    {f}"); }
        if !ok { bad.push(format!("{name}: {fails:?}")); }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// The learning rate and the weight decay the TRAINER actually applies (not its
/// `lr_value`), read back from its weights and Adam moments over five real steps,
/// against the documented rule (docs/BRASA-ORACLE.md section 2.1: warm-up from `lr_min`, cosine
/// to `lr_min` over `total_steps - warmup`; decay `1 - lr wd` on every
/// parameter). Per tensor and step, `p_k - p_{k-1} = -lr wd_t p_{k-1} - lr u_k`
/// with `u_k = m_k / (1 - b1^k) / (sqrt(v_k) / sqrt(1 - b2^k) + eps)` known from
/// the moments; a two-unknown least-squares fit gives `lr` and `wd_t`.
/// Tolerance: the f32 rounding of each difference is about `2 u |p|` against a
/// step of `lr |u|` ~ 1e-2, so the fitted lr is good to ~1e-5 relative; we allow
/// 1e-3. The decay term is `lr wd |p|` ~ 1e-3 |p| against `2 u |p|`, good to ~1e-4;
/// we allow 2 %.
#[test]
fn trainer_applies_documented_schedule_and_decay() {
    use iara_brasa::{BrasaTrainConfig, BrasaTrainer, LrSchedule};
    let mut gpu = ctx();
    let scratch = std::path::PathBuf::from(std::env::var("IARA_SCRATCH").unwrap_or_else(|_| env!("CARGO_TARGET_TMPDIR").to_string())).join("oracle-trainer");
    std::fs::create_dir_all(&scratch).unwrap();
    let cfg = cases().swap_remove(9); // three scales, liquid parallel: norms, gains, biases, links
    let t = cfg.1.t_max;
    std::fs::write(scratch.join("text"), text(40 * (t + 1), 31)).unwrap();
    let (lr, lr_min, warm, total, wd, seed) = (1e-2f32, 1e-4f32, 3u64, 6u64, 0.1f32, 5u64);
    let run = |steps: u64, gpu: &mut GpuContext| -> Vec<(String, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mut c = BrasaTrainConfig::tiny_test(scratch.join("text"));
        c.model = engine_cfg(&cfg.1);
        (c.batch_size, c.lr, c.lr_min, c.warmup_steps, c.schedule, c.weight_decay, c.seed) = (B, lr, lr_min, warm, LrSchedule::Cosine, wd, seed);
        (c.total_steps, c.max_steps, c.max_grad_norm, c.ckpt_dir, c.save_final, c.log_every) = (Some(total), Some(steps), 1.0, scratch.join("ckpt"), false, 1000);
        let mut tr = BrasaTrainer::new(c);
        tr.train(gpu).unwrap();
        assert_eq!(tr.step(), steps);
        tr.model().params().iter().map(|p| (p.name().to_string(), p.weight().to_host_f32().unwrap(), p.m().to_host_f32().unwrap(), p.v().to_host_f32().unwrap())).collect()
    };
    // Weights before the first step: the trainer initialises with its seed.
    let mut m0 = BrasaModel::new(engine_cfg(&cfg.1));
    m0.init_weights(seed, &mut gpu);
    let mut prev: Vec<Vec<f32>> = m0.params().iter().map(|p| p.weight().to_host_f32().unwrap()).collect();
    drop(m0);
    let (b1, b2, eps) = (0.9f32 as f64, 0.999f32 as f64, 1e-8f32 as f64);
    let mut bad = Vec::new();
    for k in 1..=5u64 {
        let now = run(k, &mut gpu);
        let doc = lr_cosine(lr as f64, lr_min as f64, warm, total, k - 1);
        let mut fitted = Vec::new();
        for (i, (name, w, m, v)) in now.iter().enumerate() {
            let (mut spp, mut spu, mut suu, mut spd, mut sud) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for j in 0..w.len() {
                let p = prev[i][j] as f64;
                let u = (m[j] as f64 / (1.0 - b1.powi(k as i32))) / ((v[j] as f64).sqrt() / (1.0 - b2.powi(k as i32)).sqrt() + eps);
                let dp = w[j] as f64 - p;
                spp += p * p; spu += p * u; suu += u * u; spd += p * dp; sud += u * dp;
            }
            // dp = -c p - a u: normal equations.
            let det = spp * suu - spu * spu;
            if det <= 0.0 || suu == 0.0 { continue; }
            let c = -(spd * suu - sud * spu) / det;
            let a = -(sud * spp - spd * spu) / det;
            fitted.push((name.clone(), a, c / a));
        }
        let lr_spread = fitted.iter().map(|f| (f.1 / doc - 1.0).abs()).fold(0.0, f64::max);
        let wd_bad: Vec<String> = fitted.iter().filter(|f| (f.2 / wd as f64 - 1.0).abs() > 0.02).map(|f| format!("{} wd {:.4}", f.0, f.2)).collect();
        let lr_med = { let mut x: Vec<f64> = fitted.iter().map(|f| f.1).collect(); x.sort_by(|a, b| a.total_cmp(b)); x[x.len() / 2] };
        println!("step {k}: documented lr {doc:.6e}, applied (median of {} tensors) {lr_med:.6e}, largest relative gap {lr_spread:.1e}; tensors whose decay is not {wd}: {}",
            fitted.len(), wd_bad.len());
        for wbad in wd_bad.iter().take(8) { println!("    {wbad}"); }
        if lr_spread > 1e-3 { bad.push(format!("step {k}: lr gap {lr_spread:.1e}")); }
        if !wd_bad.is_empty() { bad.push(format!("step {k}: decay differs on {} tensors", wd_bad.len())); }
        prev = now.into_iter().map(|x| x.1).collect();
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// Initialisation against the documented rule, before anything is overwritten
/// (docs/BRASA-ORACLE.md section 4.8, liquid layer forms A and B): RMSNorm gains 1;
/// parallel gains 1; parallel gate bias `ln(e^{1/tau_s} - 1)`, tau log-uniform from
/// `tau_min` to `tau_max` over the channels, divided by 4 / 32 on word / phrase
/// blocks; in-place gate weights 0 except column 0 = that bias; everything else
/// uniform in `+-sqrt(3 / fan_in)` (fan_in = last dimension, `in * k` for convs):
/// every value inside the bound, mean within `5 sigma / sqrt(n)`, standard deviation
/// within `5 * 0.45 / sqrt(n)` relative of `bound / sqrt 3`.
///
/// With today's default (`--norm-init current`), predicted from the code before
/// the run (model.rs: the "norm" test is on the NAME, and block norms are called
/// `ln1` / `ln2`): the block norm gains get the uniform draw, not 1. The test
/// asserts that exactly those tensors differ, so any further divergence shows up.
#[test]
fn initialisation_matches_documented_rule() {
    check_initialisation("current (default)", &|_| {}, false);
}

/// The option `--norm-init ones` (on a working branch): the block norm gains
/// must start at 1 and everything else must still follow the rule. This code does
/// not depend on that branch at build time: the test compiles only with
/// `RUSTFLAGS="--cfg iara_norm_init"`, which the merge of the two branches turns
/// on (TODO at the merge: drop the cfg).
#[cfg(iara_norm_init)]
#[test]
fn initialisation_with_norm_init_ones() {
    check_initialisation("ones", &|m| m.set_norm_init(iara_brasa::param_groups::NormInit::Ones), true);
}

/// `configure` runs before `init_weights`; `ones`: the block norm gains must be 1.
fn check_initialisation(label: &str, configure: &dyn Fn(&mut BrasaModel), ones: bool) {
    let mut gpu = ctx();
    let picks = [0usize, 3, 9, 11];
    let mut unexpected = Vec::new();
    let mut seen_divergent = Vec::new();
    for (name, cfg) in picks.iter().map(|&i| cases().swap_remove(i)) {
        let mut m = BrasaModel::new(engine_cfg(&cfg));
        configure(&mut m);
        m.init_weights(77, &mut gpu);
        let doc_bias = |s: usize, n: usize, r: f64, tau: (usize, usize)| -> f64 {
            let tmin = tau.0.max(1) as f64 / r;
            let tmax = if tau.1 == 0 { cfg.t_max } else { tau.1 } as f64 / r;
            // The model notes do not state it: the code keeps the shortest time constant at 1 step or more.
            let lo = tmin.max(1.0);
            let tau = lo * (tmax / lo).max(1.0).powf(s as f64 / (n.max(2) - 1) as f64);
            ((1.0 / tau).exp() - 1.0).ln()
        };
        for p in m.params() {
            let n = p.name().to_string();
            let shape = p.shape().to_vec();
            let w: Vec<f64> = p.weight().to_host_f32().unwrap().iter().map(|v| *v as f64).collect();
            let is_norm = n.ends_with("ln1.weight") || n.ends_with("ln2.weight") || n.ends_with("final_norm.weight") || n.ends_with("_norm");
            let verdict: Result<(), String> = if is_norm || n.contains("parallel.gain_") {
                let off = w.iter().filter(|v| **v != 1.0).count();
                if off == 0 { Ok(()) } else { Err(format!("{off}/{} values are not 1 (range {:.3}..{:.3})", w.len(), w.iter().cloned().fold(f64::INFINITY, f64::min), w.iter().cloned().fold(f64::NEG_INFINITY, f64::max))) }
            } else if n.ends_with("parallel.bias") {
                let block: usize = n.split('.').nth(2).unwrap().parse().unwrap();
                let r = RATIO[cfg.level(block)] as f64;
                let worst = (0..w.len()).map(|s| (w[s] - doc_bias(s, w.len(), r, cfg.tau)).abs()).fold(0.0, f64::max);
                if worst <= 1e-5 { Ok(()) } else { Err(format!("bias differs from the documented spread by {worst:.2e}")) }
            } else if n.ends_with("liquid.a_proj.weight") {
                let d = shape[1];
                let worst = (0..w.len()).map(|i| {
                    let want = if i % d == 0 { doc_bias(i / d, w.len() / d, 1.0, cfg.tau) } else { 0.0 };
                    (w[i] - want).abs()
                }).fold(0.0, f64::max);
                if worst <= 1e-5 { Ok(()) } else { Err(format!("gate weights differ from 0 / bias by {worst:.2e}")) }
            } else {
                let fan = if shape.len() == 3 { shape[1] * shape[2] } else { *shape.last().unwrap() };
                let bound = (3.0 / fan as f64).sqrt();
                let len = w.len() as f64;
                let mean = w.iter().sum::<f64>() / len;
                let sd = (w.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / len).sqrt();
                let sigma = bound / 3f64.sqrt();
                let outside = w.iter().filter(|v| v.abs() > bound * (1.0 + 1e-6)).count();
                if outside > 0 { Err(format!("{outside} values outside +-{bound:.4}")) }
                else if mean.abs() > 5.0 * sigma / len.sqrt() { Err(format!("mean {mean:.2e} (sigma/sqrt n {:.2e})", sigma / len.sqrt())) }
                else if (sd / sigma - 1.0).abs() > 5.0 * 0.45 / len.sqrt() { Err(format!("std {sd:.4e} against {sigma:.4e}")) }
                else { Ok(()) }
            };
            let predicted = !ones && (n.ends_with("ln1.weight") || n.ends_with("ln2.weight"));
            match (verdict, predicted) {
                (Ok(()), false) => {}
                (Err(e), true) => seen_divergent.push(format!("{name}: {n}: {e}")),
                (Ok(()), true) => unexpected.push(format!("{name}: {n} now follows the documented rule (the predicted divergence is gone: update this test)")),
                (Err(e), false) => unexpected.push(format!("{name}: {n}: {e}")),
            }
        }
    }
    println!("norm init {label}: block norm gains not initialised to 1 as documented in {} tensors{}", seen_divergent.len(), if seen_divergent.is_empty() { "" } else { " (the defect of docs/BRASA-ORACLE.md section 4.8; option --norm-init ones on a working branch)" });
    for s in seen_divergent.iter().take(6) { println!("    {s}"); }
    for u in &unexpected { println!("UNEXPECTED {u}"); }
    assert!(unexpected.is_empty(), "{unexpected:?}");
}

// ── The real checkpoint ──

struct Real { ck: String, cf: String, out: std::path::PathBuf, cfg: Cfg, x: Vec<u8> }

fn real() -> Real {
    let ck = std::env::var("IARA_ORACLE_CKPT").expect("IARA_ORACLE_CKPT is not set: this test cannot run");
    let cf = std::fs::read_to_string(std::env::var("IARA_ORACLE_CFG").expect("IARA_ORACLE_CFG is not set: this test cannot run")).unwrap();
    let out = std::path::PathBuf::from(std::env::var("IARA_ORACLE_OUT").expect("IARA_ORACLE_OUT is not set: this test cannot run"));
    let x = prompt256();
    assert_eq!(std::fs::read(out.join("prompt.bin")).unwrap(), x, "oracle logits of another prompt");
    let cfg = Cfg::from_json(&cf).unwrap();
    Real { ck, cf, out, cfg, x }
}

fn read_f64(p: &std::path::Path) -> Vec<f64> {
    let raw = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e} (run oracle_cpu real_model_oracle_logits and real_model_reference_files first)", p.display()));
    raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn real_engine(r: &Real, prec: Precision, eps: Option<f32>, gpu: &mut GpuContext) -> BrasaModel {
    let mut c = BrasaConfig::from_json(&r.cf).unwrap();
    if let Some(e) = eps { c.norm_eps = e; }
    let mut m = BrasaModel::new(c);
    m.init_weights(1, gpu);
    m.init_rope_cache(ROPE_BASE as f32, gpu);
    let missing = m.load_weights(std::path::Path::new(&r.ck), gpu).unwrap();
    assert!(missing.is_empty(), "{missing:?}");
    m.precision = prec;
    m.ensure_batch(1, r.x.len(), 1, gpu);
    m
}

fn real_logits(m: &mut BrasaModel, x: &[u8], gpu: &mut GpuContext) -> Vec<f64> {
    let t = x.len();
    let dev = gpu.alloc_bytes(t + 1).unwrap();
    m.upload_windows(x, dev, t, 1, t, gpu).unwrap();
    m.forward_eval(&BatchInput { input: dev, target: dev, stride: t, batch: 1, seq_len: t }, gpu);
    let mut got = vec![0f32; t * 256];
    m.logits_rows(0, t, &mut got, gpu);
    m.forget_windows(dev, gpu);
    unsafe { gpu.free(dev).unwrap(); }
    got.into_iter().map(|v| v as f64).collect()
}

/// How one precision is judged on the real model: the reference logits, the
/// metric, its tolerance and the per-value bound behind the top-1 allowance.
struct Judge { prec: Precision, reference: Vec<f64>, frob: bool, tol: f64, elem: f64, label: String }

fn judges(r: &Real) -> Vec<Judge> {
    let t = r.x.len();
    let mut v = Vec::new();
    let tp = tol_logits_prob(&r.cfg, t, t * 256);
    v.push(Judge { prec: Precision::F32, reference: read_f64(&r.out.join("oracle-logits.f64")), frob: false, tol: tp, elem: tp,
        label: "max row gap against the f64 oracle, probabilistic bound".into() });
    let exact = read_f64(&r.out.join("oracle-logits.f64"));
    for (p, f) in [(Precision::Fp16, Half::F16), (Precision::Bf16, Half::Bf16)] {
        let emu = read_f64(&r.out.join(format!("oracle-logits-{}emu.f64", f.name())));
        let (tol, elem) = (tol_emu16(frob_rel(&emu, &exact), tp), tol_emu16(max_row_gap(&emu, &exact), tp));
        v.push(Judge { prec: p, reference: emu, frob: true, tol, elem,
            label: format!("Frobenius against the oracle with {} rounding emulated", f.name()) });
    }
    v
}

impl Judge {
    fn metric(&self, got: &[f64]) -> f64 { if self.frob { frob_rel(got, &self.reference) } else { max_row_gap(got, &self.reference) } }
    /// (agree, positions excused as near-ties, disagreements outside them). A position
    /// is excused when the reference's first and second byte are within twice the
    /// per-value bound times the row maximum, whatever the engine answers there.
    fn top1(&self, got: &[f64]) -> (usize, usize, usize) {
        let (mut agree, mut excused, mut wrong) = (0, 0, 0);
        for (g, w) in got.chunks(256).zip(self.reference.chunks(256)) {
            let mut s = w.to_vec();
            s.sort_by(|a, b| b.total_cmp(a));
            let scale = w.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let tie = s[0] - s[1] <= 2.0 * self.elem * scale;
            let same = argmax(g) == argmax(w);
            if same { agree += 1; }
            if tie { excused += 1; } else if !same { wrong += 1; }
        }
        (agree, excused, wrong)
    }
}

/// The real checkpoint (`IARA_ORACLE_CKPT`, `IARA_ORACLE_CFG`) on the fixed
/// 256-byte prompt, f32 / fp16 / bf16, against the oracle files in
/// `IARA_ORACLE_OUT`. f32: max row gap against the f64 oracle under the
/// probabilistic bound. fp16 / bf16: Frobenius against the oracle with the
/// engine's rounding emulated, under `tol_emu16`; the gap to the unrounded oracle
/// is information. Top-1: counted at every position; positions where the
/// reference's own margin is within the per-value bound are excused and counted;
/// a disagreement anywhere else fails. If every position is excused, the run says
/// that top-1 is not tested in that precision.
#[test]
fn real_model_logits() {
    let r = real();
    let t = r.x.len();
    let exact = read_f64(&r.out.join("oracle-logits.f64"));
    let mut gpu = ctx();
    let mut report = String::new();
    let mut bad = Vec::new();
    for j in judges(&r) {
        let mut m = real_engine(&r, j.prec, None, &mut gpu);
        let got = real_logits(&mut m, &r.x, &mut gpu);
        drop(m);
        let g = j.metric(&got);
        let (agree, excused, wrong) = j.top1(&got);
        let ok = g <= j.tol && wrong == 0;
        let top = if excused == t { "top-1 NOT TESTED in this precision (every position is a near-tie within the bound)".to_string() }
            else { format!("top-1 tested at {}/{t} positions, disagreements there {wrong}", t - excused) };
        println!("real model {}: {} {g:.2e} (tolerance {:.2e}); against f64 (information) max row {:.2e}, Frobenius {:.2e}; top-1 agrees at {agree}/{t}, excused as near-ties {excused}/{t}; {top} {}",
            j.prec.name(), j.label, j.tol, max_row_gap(&got, &exact), frob_rel(&got, &exact), if ok { "ok" } else { "FAILED" });
        if !ok { bad.push(format!("{}: {g:.2e} vs {:.2e}, top-1 disagreements outside near-ties {wrong}", j.prec.name(), j.tol)); }
        for p in 0..t {
            let (gr, wr, rr) = (&got[p * 256..][..256], &exact[p * 256..][..256], &j.reference[p * 256..][..256]);
            let abs_max = gr.iter().zip(wr).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            let abs_mean = gr.iter().zip(wr).map(|(a, b)| (a - b).abs()).sum::<f64>() / 256.0;
            let mut s = rr.to_vec();
            s.sort_by(|a, b| b.total_cmp(a));
            let scale = rr.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            report += &format!("{}\t{p}\t{abs_max:.6e}\t{abs_mean:.6e}\t{:.6e}\t{:.6e}\t{}\t{}\t{}\t{}\t{:.4e}\t{}\n", j.prec.name(), row_gap(gr, wr), row_gap(gr, rr),
                argmax(wr), argmax(rr), argmax(gr), (argmax(gr) == argmax(rr)) as u8, s[0] - s[1], (s[0] - s[1] <= 2.0 * j.elem * scale) as u8);
        }
    }
    std::fs::write(r.out.join("per-position.tsv"), format!("precision\tposition\tmax_abs_vs_f64\tmean_abs_vs_f64\tmax_rel_row_vs_f64\tmax_rel_row_vs_reference\ttop1_f64\ttop1_reference\ttop1_engine\tagree_reference\treference_margin\texcused\n{report}")).unwrap();
    assert!(bad.is_empty(), "{bad:?}");
}

/// Permanent negative control on the REAL model, through the comparison above:
/// each mistake of `Mistake::battery` (K rows swapped, head masked in the first /
/// middle / last block, MLP skipped, liquid branch dropped, queries one position
/// ahead, norm epsilon) is planted in the engine and judged in f32, fp16 and bf16.
/// A mistake "should be visible" in a precision when its effect on the f64 oracle
/// (`mistakes.tsv`, same metric) is at least twice the tolerance: then a healthy
/// engine plus the mistake is necessarily above the tolerance. The test fails if
/// such a mistake is missed, or if the healthy engine fails.
#[test]
fn real_model_planted_mistakes() {
    let r = real();
    let effects: Vec<(String, f64, f64)> = std::fs::read_to_string(r.out.join("mistakes.tsv")).expect("run oracle_cpu real_model_reference_files first")
        .lines().skip(1).map(|l| { let f: Vec<&str> = l.split('\t').collect(); (f[0].to_string(), f[1].parse().unwrap(), f[2].parse().unwrap()) }).collect();
    let battery = Mistake::battery(&r.cfg);
    assert_eq!(battery.len(), effects.len(), "mistakes.tsv is of another battery");
    let mut gpu = ctx();
    let mut tsv = String::from("precision\tmistake\toracle_effect\ttolerance\tshould_be_visible\tengine_gap\tmultiple_of_tolerance\ttop1_disagreements_outside_ties\tcaught\n");
    let mut missed = Vec::new();
    for j in judges(&r) {
        let mut m = real_engine(&r, j.prec, None, &mut gpu);
        let healthy = j.metric(&real_logits(&mut m, &r.x, &mut gpu));
        println!("{} healthy engine: {healthy:.2e} (tolerance {:.2e}) {}", j.prec.name(), j.tol, if healthy <= j.tol { "ok" } else { "ABOVE TOLERANCE" });
        assert!(healthy <= j.tol, "{}: the healthy engine is above the tolerance", j.prec.name());
        for (k, eff) in battery.iter().zip(&effects) {
            assert_eq!(k.name(), eff.0);
            let got = if let Mistake::Eps(e) = k {
                let mut me = real_engine(&r, j.prec, Some(*e as f32), &mut gpu);
                let g = real_logits(&mut me, &r.x, &mut gpu);
                drop(me);
                g
            } else {
                let saved = plant(&mut m, k, &r.cfg, &mut gpu);
                let g = real_logits(&mut m, &r.x, &mut gpu);
                restore(&mut m, saved, &mut gpu);
                g
            };
            let effect = if j.frob { eff.2 } else { eff.1 };
            let visible = effect >= 2.0 * j.tol;
            let gap = j.metric(&got);
            let (_, _, wrong) = j.top1(&got);
            let caught = gap > j.tol || wrong > 0;
            println!("{:<4} {:<36} oracle effect {effect:.2e} ({}) | engine {gap:.2e} = {:.2}x tolerance, top-1 disagreements outside ties {wrong} | {}{}",
                j.prec.name(), k.name(), if visible { "should be visible" } else { "below 2x tolerance" }, gap / j.tol,
                if caught { "CAUGHT" } else { "missed" }, if visible && !caught { "  <-- FAILURE" } else { "" });
            tsv += &format!("{}\t{}\t{effect:.4e}\t{:.4e}\t{}\t{gap:.4e}\t{:.3}\t{wrong}\t{}\n", j.prec.name(), k.name(), j.tol, visible as u8, gap / j.tol, caught as u8);
            if visible && !caught { missed.push(format!("{} {}", j.prec.name(), k.name())); }
        }
        // The healthy engine again after every restore.
        let again = j.metric(&real_logits(&mut m, &r.x, &mut gpu));
        assert!((again - healthy).abs() <= 1e-12 + 1e-6 * healthy, "{}: restore changed the engine ({healthy:.3e} -> {again:.3e})", j.prec.name());
    }
    std::fs::write(r.out.join("mistakes-gpu.tsv"), tsv).unwrap();
    assert!(missed.is_empty(), "mistakes that should be visible were missed: {missed:?}");
}

/// Plant `k` in the engine (same values as the oracle's `Mistake::plant`); returns the originals.
fn plant(m: &mut BrasaModel, k: &Mistake, c: &Cfg, gpu: &mut GpuContext) -> Vec<(String, Vec<f32>)> {
    let mut saved = Vec::new();
    for name in k.tensors() {
        let p = m.params().into_iter().find(|p| p.name() == name).unwrap_or_else(|| panic!("engine has no {name}"));
        let orig = p.weight().to_host_f32().unwrap();
        let w: Vec<f64> = orig.iter().map(|v| *v as f64).collect();
        let new: Vec<f32> = k.apply(c, &w).iter().map(|v| *v as f32).collect();
        unsafe { gpu.copy_h2d(&new, GpuPtr(p.weight().ptr() as *mut c_void)).unwrap(); }
        saved.push((name, orig));
    }
    m.weights_changed();
    saved
}

fn restore(m: &mut BrasaModel, saved: Vec<(String, Vec<f32>)>, gpu: &mut GpuContext) {
    for (name, v) in saved {
        let p = m.params().into_iter().find(|p| p.name() == name).unwrap();
        unsafe { gpu.copy_h2d(&v, GpuPtr(p.weight().ptr() as *mut c_void)).unwrap(); }
    }
    m.weights_changed();
}

/// The engine (f32) against the hand-computed anchor (docs/BRASA-ORACLE.md section 2.5):
/// the three non-zero logits and the zeros, within the worst-case f32 bound of the
/// anchor's chain relative to the row maximum.
#[test]
fn anchor_engine_matches_the_hand_computation() {
    let mut gpu = ctx();
    let o = anchor_model();
    let mut m = engine(&o, Precision::F32, &mut gpu);
    let t = ANCHOR_BYTES.len();
    m.ensure_batch(1, t, 1, &mut gpu);
    let got = real_logits(&mut m, ANCHOR_BYTES, &mut gpu);
    let tol = tol_logits(&o.cfg, t, false);
    let mut worst = 0.0f64;
    for p in 0..t {
        let want: Vec<f64> = (0..256).map(|b| ANCHOR_LOGITS.iter().find(|x| x.0 == p && x.1 == b).map_or(0.0, |x| x.2)).collect();
        worst = worst.max(row_gap(&got[p * 256..][..256], &want));
        println!("position {p}: engine [97] {:.9} [98] {:.9}, by hand [97] {:.9} [98] {:.9}", got[p * 256 + 97], got[p * 256 + 98], want[97], want[98]);
    }
    println!("anchor: largest row gap {worst:.2e}, tolerance {tol:.2e} {}", if worst <= tol { "ok" } else { "ABOVE TOLERANCE" });
    assert!(worst <= tol);
}
