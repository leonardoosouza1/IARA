//! Whole-batch training step against the per-sample reference path and
//! against finite differences.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_batched -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::ffi::c_void;

use iara_brasa::batched::{BatchInput, StepCtl, StressArgs};
use iara_brasa::model::SimpleRng;
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::{GpuContext, GpuPtr};

/// The test corpus: any UTF-8 text of 5 MB or more, named by `IARA_TEST_TEXT`.
fn corpus_path() -> String { std::env::var("IARA_TEST_TEXT").expect("set IARA_TEST_TEXT to a text file of 5 MB or more") }

fn ctx() -> GpuContext {
    GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu")
}

fn tiny_cfg() -> BrasaConfig {
    BrasaConfig {
        d_model: 32, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 64, max_seq_len: 24,
        conv_kernels: vec![3, 5, 7], norm_eps: 1e-6, byte_embed_dim: 8,
        liquid_layers: 0, liquid_frozen: false, liquid_gate_random: false, ..BrasaConfig::tiny()
    }
}

fn model(cfg: BrasaConfig, gpu: &mut GpuContext) -> BrasaModel {
    let mut m = BrasaModel::new(cfg);
    m.init_weights(7, gpu);
    m.init_rope_cache(10000.0, gpu);
    m.init_adam(gpu);
    m
}

/// Windows of `t + 1` bytes of the corpus on the device.
fn windows(b: usize, t: usize, gpu: &mut GpuContext) -> (Vec<u8>, GpuPtr) {
    let data = std::fs::read(corpus_path()).expect("corpus");
    let bytes = data[..b * (t + 1)].to_vec();
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    unsafe { gpu.copy_h2d_bytes(&bytes, dev).unwrap(); }
    (bytes, dev)
}

fn io(dev: GpuPtr, b: usize, t: usize) -> BatchInput {
    BatchInput { input: dev, target: GpuPtr((dev.0 as usize + 1) as *mut c_void), stride: t + 1, batch: b, seq_len: t }
}

fn named_grads(m: &BrasaModel) -> Vec<(String, Vec<f32>)> {
    m.params().iter().map(|p| (p.name().to_string(), p.grad().to_host_f32().unwrap())).collect()
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let num = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>().sqrt();
    let den = b.iter().map(|y| (*y as f64).powi(2)).sum::<f64>().sqrt();
    num / den.max(1e-30)
}

/// Per-sample reference: one forward/backward per window, gradients summed.
fn reference(m: &mut BrasaModel, dev: GpuPtr, b: usize, t: usize, gpu: &mut GpuContext) -> (Vec<(String, Vec<f32>)>, Vec<f64>) {
    m.zero_grad(gpu);
    let mut losses = Vec::new();
    for s in 0..b {
        let at = |o: usize| GpuPtr((dev.0 as usize + s * (t + 1) + o) as *mut c_void);
        losses.push(m.forward_loss_gpu_dev(at(0), at(1), t, gpu));
        m.backward_gpu(gpu);
    }
    (named_grads(m), losses)
}

fn batched(m: &mut BrasaModel, dev: GpuPtr, b: usize, t: usize, gpu: &mut GpuContext) -> (Vec<(String, Vec<f32>)>, Vec<f64>) {
    m.ensure_batch(b, t, 1, gpu);
    m.begin_window(&[StepCtl::default()], None, None, gpu);
    m.forward_batch(&io(dev, b, t), &StressArgs::OFF, gpu);
    m.backward_batch(false, gpu);
    let l = m.sample_losses(b).iter().map(|x| *x as f64 / t as f64).collect();
    (named_grads(m), l)
}

fn compare(cfg: BrasaConfig, b: usize, t: usize, recompute: bool, tol: f64) {
    compare_plan(cfg, b, t, recompute, tol, None)
}

/// Same comparison with a forced number of parts for every matrix product.
fn compare_plan(cfg: BrasaConfig, b: usize, t: usize, recompute: bool, tol: f64, parts: Option<[usize; 3]>) {
    let mut gpu = ctx();
    let (_, dev) = windows(b, t, &mut gpu);
    let mut m = model(cfg, &mut gpu);
    let (g0, l0) = reference(&mut m, dev, b, t, &mut gpu);
    m.set_recompute_blocks(recompute);
    if let Some([f, x, w]) = parts {
        let text: String = m.gemm_shapes().iter()
            .map(|s| format!("{} {} {} {} {f} {x} {w}\n", iara_kernels::GPU_ARCH, b * t, s.0, s.1)).collect();
        m.gemm_plan = iara_brasa::gemm_plan::GemmPlan::parse(&text).unwrap();
    }
    let (g1, l1) = batched(&mut m, dev, b, t, &mut gpu);
    let dl = l0.iter().zip(&l1).map(|(a, b)| (a - b).abs() / a).fold(0.0, f64::max);
    let (all0, all1): (Vec<f32>, Vec<f32>) = (
        g0.iter().flat_map(|x| x.1.clone()).collect(), g1.iter().flat_map(|x| x.1.clone()).collect());
    let mut worst: Vec<(f64, &str)> = g0.iter().zip(&g1).map(|(a, b)| (rel(&b.1, &a.1), a.0.as_str())).collect();
    worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("B={b} T={t} recompute={recompute} parts={parts:?}: max rel loss error {dl:.2e}, gradient rel L2 error {:.2e}", rel(&all1, &all0));
    for w in worst.iter().take(5) { println!("    {:<34} {:.2e}", w.1, w.0); }
    assert!(dl < 1e-5, "per-sample losses differ: {dl:.2e}");
    assert!(worst[0].0 < tol, "{} differs by {:.2e}", worst[0].1, worst[0].0);
}

#[test]
fn batched_matches_per_sample_tiny() {
    for (b, t) in [(1, 16), (3, 16), (5, 24), (4, 7)] {
        compare(tiny_cfg(), b, t, false, 2e-4);
    }
    compare(tiny_cfg(), 3, 16, true, 2e-4);
    compare_plan(tiny_cfg(), 3, 16, false, 2e-4, Some([2, 4, 8]));
    compare_plan(tiny_cfg(), 3, 16, true, 2e-4, Some([8, 2, 2]));
}

#[test]
fn batched_matches_per_sample_medium() {
    compare(BrasaConfig::medium(), 4, 1024, false, 2e-4);
    compare_plan(BrasaConfig::medium(), 4, 1024, false, 2e-4, Some([4, 2, 16]));
}

/// Finite differences of the batched forward loss for every parameter group, B = 3.
#[test]
fn batched_gradcheck_all_parameter_groups() {
    gradcheck(tiny_cfg(), 3, 16, false);
}

fn gradcheck(cfg: BrasaConfig, b: usize, t: usize, open_gates: bool) {
    let mut gpu = ctx();
    let (bytes, dev) = windows(b, t, &mut gpu);
    for recompute in [false, true] {
        let mut m = model(cfg.clone(), &mut gpu);
        if open_gates { randomise_gates(&mut m, &mut gpu); }
        m.set_recompute_blocks(recompute);
        let (grads, _) = batched(&mut m, dev, b, t, &mut gpu);
        let ptrs: Vec<(usize, Vec<f32>)> = m.params().iter()
            .map(|p| (p.weight().ptr() as usize, p.weight().to_host_f32().unwrap())).collect();
        let tgt = GpuPtr((dev.0 as usize + 1) as *mut c_void);
        let mut rng = SimpleRng::new(12345);
        let mut bad = Vec::new();
        println!("{:<34} {:>4} {:>11} {:>11} {:>9}", "param", "n", "|analytic|", "|fd|", "relL2");
        for ((name, g), (wptr, w)) in grads.iter().zip(&ptrs) {
            let n = w.len();
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&x, &y| g[y].abs().partial_cmp(&g[x].abs()).unwrap());
            let mut coords: Vec<usize> = idx.iter().take(8.min(n)).copied().collect();
            coords.extend((0..24.min(n)).map(|_| (rng.next_u64() % n as u64) as usize));
            if name == "brasa.byte_embed" {
                coords.extend(bytes.iter().take(8).enumerate().map(|(k, &v)| v as usize * 8 + k % 8));
            }
            coords.sort_unstable();
            coords.dedup();
            // The f32 loss puts a floor of about 6e-5 under the difference, whatever
            // the gradient: a group over the limit is measured again with a step 4x
            // larger (noise / 4). A wrong gradient fails both.
            for eps in [5e-2f32, 2e-1] {
            let (mut num, mut sf, mut sa) = (0.0f64, 0.0f64, 0.0f64);
            for &i in &coords {
                let mut at = |gpu: &mut GpuContext, v: f32| {
                    let p = GpuPtr((wptr + i * 4) as *mut c_void);
                    unsafe { gpu.copy_h2d(&[v], p).unwrap(); }
                    m.eval_batches(dev, tgt, t + 1, t, b, b, gpu) as f64
                };
                let lp = at(&mut gpu, w[i] + eps);
                let lm = at(&mut gpu, w[i] - eps);
                at(&mut gpu, w[i]);
                let fd = (lp - lm) / (2.0 * eps as f64);
                num += (fd - g[i] as f64).powi(2);
                sf += fd * fd;
                sa += (g[i] as f64).powi(2);
            }
            let r = num.sqrt() / sf.max(sa).sqrt().max(1e-12);
            println!("{name:<34} {:>4} {:>11.4e} {:>11.4e} {r:>9.2e} eps {eps}", coords.len(), sa.sqrt(), sf.sqrt());
            if sf.sqrt() < 1e-7 || (sa > 0.0 && r <= 3e-2) { break; }
            if eps > 0.1 { bad.push(format!("{name} {r:.2e}")); }
            }
        }
        assert!(bad.is_empty(), "batched gradient check failed: {bad:?}");
    }
}

// ── Liquid layers ───────────────────────────────────────────────────

fn liquid_cfg(frozen: bool) -> BrasaConfig {
    BrasaConfig { liquid_layers: 0b10, liquid_frozen: frozen, ..tiny_cfg() }
}

/// Give the time gates input weights (they start at zero) so that every term
/// of their backward is exercised away from the initial constants.
fn randomise_gates(m: &mut BrasaModel, gpu: &mut GpuContext) {
    let mut rng = SimpleRng::new(99);
    for p in m.params_mut() {
        if !p.name().ends_with("liquid.a_proj.weight") { continue; }
        let w: Vec<f32> = p.weight().to_host_f32().unwrap().iter()
            .map(|b| b + (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 * 0.6 - 0.3).collect();
        unsafe { gpu.copy_h2d(&w, GpuPtr(p.weight().ptr() as *mut c_void)).unwrap(); }
    }
}

/// Every parameter group, B = 3, T = 23 (not a power of two, not a multiple of the time chunks).
#[test]
fn liquid_gradcheck_all_parameter_groups() {
    gradcheck(liquid_cfg(false), 3, 23, false);
    gradcheck(liquid_cfg(false), 3, 23, true);
    gradcheck(BrasaConfig { liquid_layers: 0b11, ..tiny_cfg() }, 5, 19, true);
}

/// Frozen gates: no gradient for the gate weights, correct ones for the rest.
#[test]
fn liquid_frozen_gradcheck() {
    gradcheck(liquid_cfg(true), 3, 23, false);
    let mut gpu = ctx();
    let (_, dev) = windows(3, 23, &mut gpu);
    let mut m = model(liquid_cfg(true), &mut gpu);
    let (g, _) = batched(&mut m, dev, 3, 23, &mut gpu);
    let gate = g.iter().find(|x| x.0.ends_with("liquid.a_proj.weight")).unwrap();
    assert!(gate.1.iter().all(|v| *v == 0.0));
    // At the start the trained-gate model computes the same function.
    let mut free = model(liquid_cfg(false), &mut gpu);
    assert_eq!(batched(&mut m, dev, 3, 23, &mut gpu).1, batched(&mut free, dev, 3, 23, &mut gpu).1);
}

/// Same parameter count as the attention model, same initial values outside
/// the gates, and bit-identical gradients on a second run.
#[test]
fn liquid_count_init_and_determinism() {
    let mut gpu = ctx();
    let cfg = BrasaConfig { liquid_layers: 0b1010_1010, ..BrasaConfig::medium() };
    let mut m = model(cfg, &mut gpu);
    let base = model(BrasaConfig::medium(), &mut gpu);
    let count = |m: &BrasaModel| m.params().iter().map(|p| p.len()).sum::<usize>();
    assert_eq!(count(&m), count(&base));
    assert_eq!(count(&m), m.n_params());
    let (mut same, mut liquid) = (0, 0);
    for (a, b) in m.params().iter().zip(base.params()) {
        if a.name().contains("liquid") { liquid += a.len(); continue; }
        assert_eq!(a.name(), b.name());
        assert!(a.weight().to_host_f32().unwrap() == b.weight().to_host_f32().unwrap(), "{}", a.name());
        same += a.len();
    }
    println!("liquid weights {liquid} (4 x 196608), shared initial weights {same}");
    assert_eq!(liquid, 4 * 196_608);
    let (b, t) = (8, 1024);
    let (_, dev) = windows(b, t, &mut gpu);
    randomise_gates(&mut m, &mut gpu);
    let (g0, l0) = batched(&mut m, dev, b, t, &mut gpu);
    let (g1, l1) = batched(&mut m, dev, b, t, &mut gpu);
    assert_eq!(l0, l1);
    let diff: usize = g0.iter().zip(&g1).map(|(x, y)| x.1.iter().zip(&y.1).filter(|(p, q)| p.to_bits() != q.to_bits()).count()).sum();
    assert_eq!(diff, 0, "{diff} gradient floats differ between identical runs");
}

/// A batch gives every sample the loss it has alone (no state leaks between samples).
#[test]
fn liquid_batch_matches_single_samples() {
    let mut gpu = ctx();
    let (b, t) = (3, 23);
    let (_, dev) = windows(b, t, &mut gpu);
    let mut m = model(liquid_cfg(false), &mut gpu);
    randomise_gates(&mut m, &mut gpu);
    let (_, all) = batched(&mut m, dev, b, t, &mut gpu);
    for s in 0..b {
        let at = GpuPtr((dev.0 as usize + s * (t + 1)) as *mut c_void);
        let (_, one) = batched(&mut m, at, 1, t, &mut gpu);
        assert!((one[0] - all[s]).abs() / all[s] < 1e-5, "sample {s}: {} vs {}", one[0], all[s]);
    }
}

// ── Cohesion loss ───────────────────────────────────────────────────

/// Pairs [2 real | 2 twins], T = 23: device weights equal the formula, and the
/// gradient of (1/T) * sum(D_real + lambda * softplus(m - (D_twin - D_real)))
/// matches finite differences for every parameter group.
#[test]
fn cohesion_gradcheck() {
    let (r, t) = (2usize, 23usize);
    let (lambda, margin) = (0.7f64, 1.5f64);
    for liquid_layers in [0, 0b10] {
        let mut gpu = ctx();
        let (_, dev) = windows(2 * r, t, &mut gpu);
        let mut m = model(BrasaConfig { liquid_layers, ..tiny_cfg() }, &mut gpu);
        let stress = StressArgs::cohesion(lambda as f32, margin as f32);
        m.ensure_batch(2 * r, t, 1, &mut gpu);
        m.begin_window(&[StepCtl::default()], None, None, &mut gpu);
        m.forward_batch(&io(dev, 2 * r, t), &stress, &mut gpu);
        m.backward_batch(false, &mut gpu);
        let (l, w) = (m.sample_losses(2 * r), m.sample_weights(2 * r));
        for s in 0..r {
            let g = 1.0 / (1.0 + ((l[r + s] - l[s]) as f64 - margin).exp());
            println!("pair {s}: gap {:.4} g {g:.4} weights {:.4} {:.4}", l[r + s] - l[s], w[s], w[r + s]);
            assert!((w[s] as f64 - 1.0 - lambda * g).abs() < 1e-5 && (w[r + s] as f64 + lambda * g).abs() < 1e-5);
        }
        let grads = named_grads(&m);
        let ptrs: Vec<(usize, Vec<f32>)> = m.params().iter()
            .map(|p| (p.weight().ptr() as usize, p.weight().to_host_f32().unwrap())).collect();
        let eps = 5e-2f32;
        let mut rng = SimpleRng::new(4321);
        let mut bad = Vec::new();
        for ((name, g), (wptr, w)) in grads.iter().zip(&ptrs) {
            let n = w.len();
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&x, &y| g[y].abs().partial_cmp(&g[x].abs()).unwrap());
            let mut coords: Vec<usize> = idx.iter().take(8.min(n)).copied().collect();
            coords.extend((0..16.min(n)).map(|_| (rng.next_u64() % n as u64) as usize));
            coords.sort_unstable();
            coords.dedup();
            let (mut num, mut sf, mut sa) = (0.0f64, 0.0f64, 0.0f64);
            for &i in &coords {
                let mut at = |v: f32| {
                    unsafe { gpu.copy_h2d(&[v], GpuPtr((wptr + i * 4) as *mut c_void)).unwrap(); }
                    m.forward_eval(&io(dev, 2 * r, t), &mut gpu);
                    let l = m.sample_losses(2 * r);
                    (0..r).map(|s| {
                        let (real, twin) = (l[s] as f64, l[r + s] as f64);
                        (real + lambda * (margin - (twin - real)).exp().ln_1p()) / t as f64
                    }).sum::<f64>()
                };
                let fd = (at(w[i] + eps) - at(w[i] - eps)) / (2.0 * eps as f64);
                at(w[i]);
                num += (fd - g[i] as f64).powi(2);
                sf += fd * fd;
                sa += (g[i] as f64).powi(2);
            }
            let rr = num.sqrt() / sf.max(sa).sqrt().max(1e-12);
            println!("{name:<34} {:>4} {:>11.4e} {:>11.4e} {rr:>9.2e}", coords.len(), sa.sqrt(), sf.sqrt());
            if sf.sqrt() >= 1e-7 && (sa == 0.0 || rr > 3e-2) { bad.push(format!("{name} {rr:.2e}")); }
        }
        assert!(bad.is_empty(), "cohesion gradient check failed: {bad:?}");
    }
}

/// The chunked scan kernel against the plain recurrence on the host (f64),
/// for lengths that do not divide into the time chunks and for long memories.
#[test]
fn liquid_scan_matches_plain_recurrence() {
    let mut gpu = ctx();
    for (b, t, s, frozen) in [(3usize, 23usize, 24usize, false), (1, 5, 24, false), (2, 1000, 192, false), (2, 1024, 192, true)] {
        let cfg = BrasaConfig::medium();
        let mut rng = SimpleRng::new(17);
        let mut u = || (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
        let bias: Vec<f32> = (0..s).map(|c| cfg.liquid_bias(c * 191 / (s - 1))).collect();
        let x: Vec<f32> = (0..b * t).flat_map(|_| (0..3 * s).map(|c| u() + if c >= 2 * s { bias[c - 2 * s] } else { 0.0 }).collect::<Vec<_>>()).collect();
        let n = b * t * s;
        let dev = |len: usize, gpu: &mut GpuContext| gpu.alloc_f32(len).unwrap();
        let (xd, hd, yd, cd) = (dev(x.len(), &mut gpu), dev(n, &mut gpu), dev(n, &mut gpu), dev(s, &mut gpu));
        let (mut h, mut y) = (vec![0.0f32; n], vec![0.0f32; n]);
        unsafe {
            gpu.copy_h2d(&x, xd).unwrap();
            gpu.copy_h2d(&bias, cd).unwrap();
            let gate = if frozen { cd } else { GpuPtr::null() };
            let mut a = iara_hip::kernel::Args::new().ptr(xd.0).ptr(gate.0).ptr(hd.0).ptr(yd.0).dim(b).dim(t).dim(s);
            gpu.launch_module_kernel("liquid", "liquid_fwd_f32", (b * s.div_ceil(iara_kernels::WAVE_SIZE as usize)) as u32, 256, 0, &mut a).unwrap();
            gpu.copy_d2h(hd, &mut h).unwrap();
            gpu.copy_d2h(yd, &mut y).unwrap();
        }
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        let (mut eh, mut ey) = (0.0f64, 0.0f64);
        for k in 0..b {
            for c in 0..s {
                let mut state = 0.0f64;
                for i in 0..t {
                    let row = &x[(k * t + i) * 3 * s..];
                    let gate = sig(if frozen { bias[c] } else { row[2 * s + c] } as f64);
                    state = (1.0 - gate) * state + gate * row[c] as f64;
                    let g = row[s + c] as f64;
                    let o = (k * t + i) * s + c;
                    eh = eh.max((h[o] as f64 - state).abs());
                    ey = ey.max((y[o] as f64 - state * g * sig(g)).abs());
                }
            }
        }
        println!("B={b} T={t} S={s} frozen={frozen}: max abs error h {eh:.2e} y {ey:.2e}");
        assert!(eh < 2e-6 && ey < 2e-6);
        unsafe { for p in [xd, hd, yd, cd] { gpu.free(p).unwrap(); } }
    }
}

/// No future leak: changing every byte after position k leaves the logits up
/// to k bit-identical, and changes the ones after it.
#[test]
fn liquid_is_causal() {
    let mut gpu = ctx();
    let (b, t) = (2usize, 200usize);
    let cfg = BrasaConfig { max_seq_len: t, liquid_layers: 0b11, ..tiny_cfg() };
    let (bytes, dev) = windows(b, t, &mut gpu);
    let mut m = model(cfg, &mut gpu);
    randomise_gates(&mut m, &mut gpu);
    let logits = |bytes: &[u8], m: &mut BrasaModel, gpu: &mut GpuContext| -> Vec<Vec<f32>> {
        unsafe { gpu.copy_h2d_bytes(bytes, dev).unwrap(); }
        m.forward_eval(&io(dev, b, t), gpu);
        (0..b * t).map(|n| { let mut r = vec![0.0; 256]; m.logits_row(n, &mut r, gpu); r }).collect()
    };
    let base = logits(&bytes, &mut m, &mut gpu);
    for k in [0usize, 24, 25, 99, 198] {
        let mut other = bytes.clone();
        for s in 0..b { for x in &mut other[s * (t + 1) + k + 1..(s + 1) * (t + 1)] { *x ^= 0x15; } }
        let got = logits(&other, &mut m, &mut gpu);
        for s in 0..b {
            for i in 0..t {
                let same = got[s * t + i] == base[s * t + i];
                assert_eq!(same, i <= k, "sample {s}, position {i}, bytes changed after {k}");
            }
        }
    }
}

/// All blocks liquid, and gates with a random start: every parameter group.
#[test]
fn liquid_all_blocks_and_random_gates_gradcheck() {
    gradcheck(BrasaConfig { liquid_layers: 0b11, ..tiny_cfg() }, 3, 23, false);
    gradcheck(BrasaConfig { liquid_layers: 0b11, liquid_gate_random: true, ..tiny_cfg() }, 3, 23, false);
}

/// Odd batch sizes of the real model, with and without a GEMM plan. Such sizes
/// are not in the built-in table.
#[test]
fn odd_batch_sizes_match_per_sample() {
    for (b, parts) in [(1, None), (1, Some([32, 16, 32])), (3, None), (3, Some([4, 32, 8])),
                       (5, Some([2, 8, 16])), (7, None), (7, Some([8, 1, 32]))] {
        compare_plan(BrasaConfig::medium(), b, 1024, false, 2e-4, parts);
    }
}

/// A planned batch, then a smaller one accumulated on top (the short last batch
/// of an epoch runs outside the plan): the sum of all per-sample gradients.
#[test]
fn planned_batch_plus_partial_batch_accumulate() {
    let (b, rest, t) = (4usize, 3usize, 1024usize);
    let mut gpu = ctx();
    let (_, dev) = windows(b + rest, t, &mut gpu);
    let mut m = model(BrasaConfig::medium(), &mut gpu);
    let (g0, _) = reference(&mut m, dev, b + rest, t, &mut gpu);
    let text: String = m.gemm_shapes().iter()
        .map(|s| format!("{} {} {} {} 2 4 16\n", iara_kernels::GPU_ARCH, b * t, s.0, s.1)).collect();
    m.gemm_plan = iara_brasa::gemm_plan::GemmPlan::parse(&text).unwrap();
    assert!(m.plan_bytes(b * t) > 0 && m.plan_bytes(rest * t) == 0);
    m.ensure_batch(b, t, 2, &mut gpu);
    let second = GpuPtr((dev.0 as usize + b * (t + 1)) as *mut c_void);
    for (first_pass, (p, n)) in [(true, (dev, b)), (false, (second, rest)), (false, (dev, b)), (false, (second, rest))] {
        m.begin_window(&[StepCtl::default()], None, None, &mut gpu);
        m.forward_batch(&io(p, n, t), &StressArgs::OFF, &mut gpu);
        m.backward_batch(!first_pass, &mut gpu);
    }
    // Every sample was accumulated twice.
    for ((name, r), (_, g)) in g0.iter().zip(&named_grads(&m)) {
        let half: Vec<f32> = g.iter().map(|x| x * 0.5).collect();
        assert!(rel(&half, r) < 2e-4, "{name}: {:.2e}", rel(&half, r));
    }
}
