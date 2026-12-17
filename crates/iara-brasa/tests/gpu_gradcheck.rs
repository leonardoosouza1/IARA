//! GPU gradient check for the full BRASA model.
//!
//! Compares the analytic gradient of every parameter tensor (from the real
//! GPU `backward_gpu`) against central finite differences of the real GPU
//! forward loss, on a tiny configuration. A second test checks that the
//! input stage (embedding + conv front) changes over 20 real training steps
//! by more than a uniform weight-decay factor.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_gradcheck -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::ffi::c_void;

use iara_brasa::{BrasaConfig, BrasaModel, BrasaTrainConfig, BrasaTrainer};
use iara_brasa::model::SimpleRng;
use iara_hip::dispatch::{GpuContext, GpuPtr};

/// The test corpus: any UTF-8 text of 5 MB or more, named by `IARA_TEST_TEXT`.
fn corpus_path() -> String { std::env::var("IARA_TEST_TEXT").expect("set IARA_TEST_TEXT to a text file of 5 MB or more") }

fn tiny_cfg() -> BrasaConfig {
    BrasaConfig {
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 64,
        max_seq_len: 24,
        conv_kernels: vec![3, 5, 7],
        norm_eps: 1e-6,
        byte_embed_dim: 8,
        liquid_layers: 0, liquid_frozen: false, liquid_gate_random: false, ..BrasaConfig::tiny()
    }
}

/// Write one f32 into a device buffer at element `idx`.
fn poke(gpu: &mut GpuContext, base: *mut u8, idx: usize, v: f32) {
    let p = GpuPtr((base as usize + idx * 4) as *mut c_void);
    unsafe { gpu.copy_h2d(&[v], p).expect("poke"); }
}

struct GroupReport {
    name: String,
    an_norm: f64,
    fd_norm: f64,
    rel_l2: f64,
    max_rel_top: f64,
    checked: usize,
}

fn run_gradcheck(input: &[u8], target: &[u8], recompute: bool) -> Vec<GroupReport> {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut model = BrasaModel::new(tiny_cfg());
    model.init_weights(7, &mut gpu);
    model.init_rope_cache(10000.0, &mut gpu);
    model.set_recompute_blocks(recompute);
    println!("mode: {}", if recompute { "recompute" } else { "stored activations" });

    model.zero_grad(&mut gpu);
    let base_loss = model.forward_loss_gpu(input, target, &mut gpu);
    model.backward_gpu(&mut gpu);
    gpu.synchronize().unwrap();
    println!("base loss {base_loss:.6}");

    // Snapshot names, pointers and analytic grads.
    let mut groups: Vec<(String, *mut u8, Vec<f32>, Vec<f32>)> = Vec::new();
    for p in model.params() {
        let g = p.grad().to_host_f32().expect("grad d2h");
        let w = p.weight().to_host_f32().expect("weight d2h");
        groups.push((p.name().to_string(), p.weight().ptr(), w, g));
    }

    let eps: f32 = std::env::var("GRADCHECK_EPS").ok().and_then(|s| s.parse().ok()).unwrap_or(5e-2);
    let mut rng = SimpleRng::new(12345);
    let mut out = Vec::new();
    for (name, wptr, w, g) in &groups {
        let n = w.len();
        // Coordinates: the 8 largest |analytic| plus 24 random ones.
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| g[b].abs().partial_cmp(&g[a].abs()).unwrap());
        let mut coords: Vec<usize> = idx.iter().take(8.min(n)).copied().collect();
        for _ in 0..24.min(n) {
            coords.push((rng.next_u64() % n as u64) as usize);
        }
        // Byte embedding: also check rows of bytes that occur in the input.
        if name == "brasa.byte_embed" {
            let dim = n / 256;
            for (k, &b) in input.iter().enumerate().take(8) {
                coords.push(b as usize * dim + k % dim);
            }
        }
        coords.sort_unstable();
        coords.dedup();

        let mut an = Vec::new();
        let mut fd = Vec::new();
        for &i in &coords {
            let w0 = w[i];
            poke(&mut gpu, *wptr, i, w0 + eps);
            let lp = model.forward_loss_gpu(input, target, &mut gpu);
            poke(&mut gpu, *wptr, i, w0 - eps);
            let lm = model.forward_loss_gpu(input, target, &mut gpu);
            poke(&mut gpu, *wptr, i, w0);
            fd.push((lp - lm) / (2.0 * eps as f64));
            an.push(g[i] as f64);
        }
        let fd_norm = fd.iter().map(|x| x * x).sum::<f64>().sqrt();
        let an_norm = an.iter().map(|x| x * x).sum::<f64>().sqrt();
        let diff = an.iter().zip(&fd).map(|(a, f)| (a - f).powi(2)).sum::<f64>().sqrt();
        let rel_l2 = diff / fd_norm.max(an_norm).max(1e-12);
        let fmax = fd.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let mut max_rel_top = 0.0f64;
        for (a, f) in an.iter().zip(&fd) {
            if f.abs() >= 0.1 * fmax && fmax > 0.0 {
                max_rel_top = max_rel_top.max((a - f).abs() / f.abs().max(a.abs()));
            }
        }
        out.push(GroupReport {
            name: name.clone(), an_norm, fd_norm, rel_l2, max_rel_top, checked: coords.len(),
        });
    }
    println!("{:<34} {:>4} {:>11} {:>11} {:>9} {:>9}", "param", "n", "|analytic|", "|fd|", "relL2", "maxrel");
    for r in &out {
        println!("{:<34} {:>4} {:>11.4e} {:>11.4e} {:>9.2e} {:>9.2e}",
            r.name, r.checked, r.an_norm, r.fd_norm, r.rel_l2, r.max_rel_top);
    }
    out
}

fn sample_text() -> (Vec<u8>, Vec<u8>) {
    // Repeated bytes ('a', ' ', 's') and a 2-byte UTF-8 char exercise the
    // deterministic scatter-add of the embedding gradient.
    let s = "a casa da avó é sua, sim".as_bytes();
    let t = 16usize;
    (s[..t].to_vec(), s[1..t + 1].to_vec())
}

fn check_report(rep: &[GroupReport]) {
    let mut bad = Vec::new();
    for r in rep {
        if r.fd_norm < 1e-7 {
            continue; // parameter that the sampled loss does not depend on
        }
        if r.an_norm == 0.0 || r.rel_l2 > 3e-2 {
            bad.push(format!("{} (relL2 {:.2e}, |an| {:.2e})", r.name, r.rel_l2, r.an_norm));
        }
    }
    assert!(bad.is_empty(), "gradient check failed for: {bad:?}");
}

/// Default training mode: per-layer stored activations.
#[test]
fn gradcheck_all_parameter_groups() {
    let (input, target) = sample_text();
    check_report(&run_gradcheck(&input, &target, false));
}

/// Activation-checkpointing mode: blocks recomputed in backward.
#[test]
fn gradcheck_all_parameter_groups_recompute() {
    let (input, target) = sample_text();
    check_report(&run_gradcheck(&input, &target, true));
}

/// Stored and recomputed activations give the same gradient (float rounding only).
#[test]
fn stored_and_recompute_agree() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let (input, target) = sample_text();
    let mut out = Vec::new();
    for rec in [false, true] {
        let mut model = BrasaModel::new(tiny_cfg());
        model.init_weights(7, &mut gpu);
        model.init_rope_cache(10000.0, &mut gpu);
        model.set_recompute_blocks(rec);
        model.zero_grad(&mut gpu);
        model.forward_loss_gpu(&input, &target, &mut gpu);
        model.backward_gpu(&mut gpu);
        out.push(all_grads(&model));
    }
    let num = out[0].iter().zip(&out[1]).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
    let den = out[1].iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
    println!("stored vs recompute: rel L2 {:.3e}", num / den);
    assert!(num / den < 1e-5);
}

/// Ratio test: if a parameter gets no gradient, AdamW only multiplies it by
/// (1 - lr*wd) each step, so w_final / w_init is the same for every element.
#[test]
fn input_stage_trains_beyond_weight_decay() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut cfg = BrasaTrainConfig::tiny_test(corpus_path());
    cfg.model.max_seq_len = 128;
    cfg.batch_size = 2;
    cfg.max_steps = Some(20);
    cfg.log_every = 0;
    cfg.lr = 1e-3;
    cfg.weight_decay = 0.1;

    let mut init = BrasaModel::new(cfg.model.clone());
    init.init_weights(cfg.seed, &mut gpu);
    let init_w: Vec<(String, Vec<f32>)> = init.params().iter()
        .map(|p| (p.name().to_string(), p.weight().to_host_f32().unwrap()))
        .collect();

    let mut tr = BrasaTrainer::new(cfg);
    tr.train(&mut gpu).expect("train");

    let mut frozen = Vec::new();
    println!("{:<34} {:>12} {:>12}", "param", "ratio std", "max |dw|");
    for (p, (name, w0)) in tr.model().params().iter().zip(&init_w) {
        let w1 = p.weight().to_host_f32().unwrap();
        let ratios: Vec<f64> = w0.iter().zip(&w1)
            .filter(|(a, _)| a.abs() > 1e-3)
            .map(|(a, b)| *b as f64 / *a as f64)
            .collect();
        let mean = ratios.iter().sum::<f64>() / ratios.len().max(1) as f64;
        let std = (ratios.iter().map(|r| (r - mean).powi(2)).sum::<f64>()
            / ratios.len().max(1) as f64).sqrt();
        let maxd = w0.iter().zip(&w1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("{name:<34} {std:>12.3e} {maxd:>12.3e}");
        if std < 1e-6 {
            frozen.push(name.clone());
        }
    }
    assert!(frozen.is_empty(), "parameters changed only by weight decay: {frozen:?}");
}

fn all_grads(model: &BrasaModel) -> Vec<f32> {
    let mut g = Vec::new();
    for p in model.params() {
        g.extend_from_slice(&p.grad().to_host_f32().unwrap());
    }
    g
}

/// Global-norm clipping: device norm equals the host f64 norm; clipping to
/// half the norm halves every element; a limit above the norm and a limit
/// of 0 leave the gradient bit-identical.
#[test]
fn clip_grad_norm_matches_host() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut model = BrasaModel::new(tiny_cfg());
    model.init_weights(7, &mut gpu);
    model.init_rope_cache(10000.0, &mut gpu);
    let (input, target) = sample_text();
    model.zero_grad(&mut gpu);
    model.forward_loss_gpu(&input, &target, &mut gpu);
    model.backward_gpu(&mut gpu);
    let g0 = all_grads(&model);
    let host_norm = g0.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();

    model.clip_grad_norm(0.0, &mut gpu);
    assert!(all_grads(&model).iter().zip(&g0).all(|(a, b)| a.to_bits() == b.to_bits()));

    model.clip_grad_norm((host_norm * 10.0) as f32, &mut gpu);
    let dev_norm = model.last_grad_norm(&mut gpu).unwrap() as f64;
    println!("grad norm host {host_norm:.6e} device {dev_norm:.6e}");
    assert!((dev_norm - host_norm).abs() / host_norm < 1e-5);
    assert!(all_grads(&model).iter().zip(&g0).all(|(a, b)| a.to_bits() == b.to_bits()));

    let limit = (host_norm * 0.5) as f32;
    model.clip_grad_norm(limit, &mut gpu);
    let g1 = all_grads(&model);
    let n1 = g1.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    println!("after clip to {limit:.6e}: norm {n1:.6e}");
    assert!((n1 - limit as f64).abs() / (limit as f64) < 1e-4);
    let ratio = limit as f64 / (host_norm + 1e-6);
    for (a, b) in g1.iter().zip(&g0) {
        assert!((*a as f64 - *b as f64 * ratio).abs() <= 1e-6 * b.abs() as f64 + 1e-12);
    }
}

/// The embedding scatter-add is deterministic: two identical backward
/// passes give bit-identical gradients for every parameter.
#[test]
fn backward_is_deterministic() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut model = BrasaModel::new(tiny_cfg());
    model.init_weights(7, &mut gpu);
    model.init_rope_cache(10000.0, &mut gpu);
    let (input, target) = sample_text();
    let mut runs = Vec::new();
    for _ in 0..2 {
        model.zero_grad(&mut gpu);
        model.forward_loss_gpu(&input, &target, &mut gpu);
        model.backward_gpu(&mut gpu);
        runs.push(all_grads(&model));
    }
    let diff = runs[0].iter().zip(&runs[1]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(diff, 0, "{diff} gradient floats differ between identical runs");
}
