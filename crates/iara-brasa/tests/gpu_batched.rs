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

const DATA: &str = "/media/llm-data/datasets/gigaverbo-v2/brasa-e1-5mb.txt";

fn ctx() -> GpuContext {
    GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu")
}

fn tiny_cfg() -> BrasaConfig {
    BrasaConfig {
        d_model: 32, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 64, max_seq_len: 24,
        conv_kernels: vec![3, 5, 7], norm_eps: 1e-6, byte_embed_dim: 8,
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
    let data = std::fs::read(DATA).expect("corpus");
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
    let (b, t) = (3, 16);
    let mut gpu = ctx();
    let (bytes, dev) = windows(b, t, &mut gpu);
    for recompute in [false, true] {
        let mut m = model(tiny_cfg(), &mut gpu);
        m.set_recompute_blocks(recompute);
        let (grads, _) = batched(&mut m, dev, b, t, &mut gpu);
        let ptrs: Vec<(usize, Vec<f32>)> = m.params().iter()
            .map(|p| (p.weight().ptr() as usize, p.weight().to_host_f32().unwrap())).collect();
        let tgt = GpuPtr((dev.0 as usize + 1) as *mut c_void);
        let mut rng = SimpleRng::new(12345);
        let eps = 5e-2f32;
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
            println!("{name:<34} {:>4} {:>11.4e} {:>11.4e} {r:>9.2e}", coords.len(), sa.sqrt(), sf.sqrt());
            if sf.sqrt() >= 1e-7 && (sa == 0.0 || r > 3e-2) { bad.push(format!("{name} {r:.2e}")); }
        }
        assert!(bad.is_empty(), "batched gradient check failed: {bad:?}");
    }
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
