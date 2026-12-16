//! GPU gradient check for the `iara-train` [`TransformerModel`].
//!
//! Compares the analytic gradient of every parameter tensor (from the real
//! GPU `backward`) against central finite differences of the real GPU
//! forward loss, on tiny configurations with random weights:
//!
//! - `qwen`: RMSNorm + SwiGLU + biases + GQA (n_heads 4, n_kv_heads 2), RoPE.
//! - `ln`:   LayerNorm + GELU MLP + biases + GQA (what `Trainer::new` builds).
//! - `mha`:  RMSNorm + SwiGLU + biases, n_kv_heads == n_heads.
//! - `short`: the `qwen` model allocated for batch 2 but fed a batch of 1
//!   after a full batch (the data loader yields a partial last batch).
//!
//! Run: `cargo test -p iara-train --features gpu-tests --release --test gpu_gradcheck -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::ffi::c_void;

use iara_data::Batch;
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_nn::transformer::{Layout, NormType};
use iara_tensor::DType;
use iara_train::{create_blocks, Rng, TransformerModel};

const BATCH: usize = 2;
const SEQ: usize = 8;

#[derive(Clone, Copy)]
struct Variant {
    norm: NormType,
    n_kv_heads: usize,
}

fn layout(v: Variant) -> Layout {
    Layout {
        n_layers: 2,
        d_model: 32,
        n_heads: 4,
        n_kv_heads: v.n_kv_heads,
        d_ff: 48,
        vocab_size: 40,
        max_seq_len: 12,
    }
}

/// Build a model with deterministic random weights on the GPU.
fn build(v: Variant, gpu: &mut GpuContext) -> TransformerModel {
    let lay = layout(v);
    let blocks = create_blocks(&lay, v.norm, 1e-5, true, DType::F32);
    let mut model = TransformerModel::new(lay, blocks, v.norm, 1e-5, true, DType::F32, BATCH, SEQ);
    model.init_rope_cache(10000.0, gpu);
    let mut rng = Rng::new(7);
    for p in model.params_mut() {
        let name = p.name().to_string();
        let shape = p.shape().to_vec();
        let n = p.len();
        let fan_in = if shape.len() == 2 { shape[1] } else { n };
        let data: Vec<f32> = if name.contains("ln") {
            if name.ends_with("bias") {
                (0..n).map(|_| rng.uniform(0.1)).collect()
            } else {
                (0..n).map(|_| 1.0 + rng.uniform(0.2)).collect()
            }
        } else if name.ends_with("bias") {
            (0..n).map(|_| rng.uniform(0.2)).collect()
        } else if name == "tok_embed" || name == "pos_embed" {
            (0..n).map(|_| rng.uniform(1.0)).collect()
        } else {
            let bound = 1.5 / (fan_in as f64).sqrt();
            (0..n).map(|_| rng.uniform(bound)).collect()
        };
        p.weight_mut().upload_f32(&data).expect("upload weight");
    }
    gpu.synchronize().unwrap();
    model
}

fn make_batch(batch: usize, seed: u64, vocab: usize) -> Batch {
    let mut rng = Rng::new(seed);
    let n = batch * SEQ;
    let toks: Vec<u32> = (0..n + 1).map(|_| (rng.next_u64() % vocab as u64) as u32).collect();
    Batch {
        input_ids: toks[..n].to_vec(),
        target_ids: toks[1..n + 1].to_vec(),
        seq_len: SEQ,
        batch_size: batch,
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

fn zero_grads(model: &mut TransformerModel) {
    for p in model.params_mut() {
        p.zero_grad();
    }
}

/// `warm`: run one full-size forward+backward first (stale scratch rows),
/// then check with `batch` sequences.
fn run_gradcheck(label: &str, v: Variant, batch: usize, warm: bool) -> Vec<GroupReport> {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut model = build(v, &mut gpu);
    let vocab = model.layout.vocab_size;
    if warm {
        let full = make_batch(BATCH, 99, vocab);
        model.forward(&full, &mut gpu);
        model.backward(&mut gpu);
    }
    let b = make_batch(batch, 3, vocab);

    zero_grads(&mut model);
    let base_loss = model.forward(&b, &mut gpu);
    model.backward(&mut gpu);
    gpu.synchronize().unwrap();
    println!("== {label}: batch {batch}, base loss {base_loss:.6}");

    let mut groups: Vec<(String, *mut u8, Vec<f32>, Vec<f32>)> = Vec::new();
    for p in model.params() {
        let g = p.grad().to_host_f32().expect("grad d2h");
        let w = p.weight().to_host_f32().expect("weight d2h");
        groups.push((p.name().to_string(), p.weight().ptr(), w, g));
    }

    let eps: f32 = std::env::var("GRADCHECK_EPS").ok().and_then(|s| s.parse().ok()).unwrap_or(1e-2);
    let mut rng = Rng::new(12345);
    let mut out = Vec::new();
    for (name, wptr, w, g) in &groups {
        let n = w.len();
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| g[b].abs().partial_cmp(&g[a].abs()).unwrap());
        let mut coords: Vec<usize> = idx.iter().take(8.min(n)).copied().collect();
        for _ in 0..24.min(n) {
            coords.push((rng.next_u64() % n as u64) as usize);
        }
        // Embedding rows: also coordinates of tokens/positions that occur.
        let d = model.layout.d_model;
        if name == "tok_embed" {
            for (k, &t) in b.input_ids.iter().enumerate().take(8) {
                coords.push(t as usize * d + (k * 5) % d);
            }
        }
        if name == "pos_embed" {
            for p in 0..SEQ {
                coords.push(p * d + (p * 7) % d);
            }
        }
        coords.sort_unstable();
        coords.dedup();

        let mut an = Vec::new();
        let mut fd = Vec::new();
        for &i in &coords {
            let w0 = w[i];
            poke(&mut gpu, *wptr, i, w0 + eps);
            let lp = model.forward(&b, &mut gpu);
            poke(&mut gpu, *wptr, i, w0 - eps);
            let lm = model.forward(&b, &mut gpu);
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
        out.push(GroupReport { name: name.clone(), an_norm, fd_norm, rel_l2, max_rel_top, checked: coords.len() });
    }
    println!("{:<30} {:>4} {:>11} {:>11} {:>9} {:>9}", "param", "n", "|analytic|", "|fd|", "relL2", "maxrel");
    for r in &out {
        println!("{:<30} {:>4} {:>11.4e} {:>11.4e} {:>9.2e} {:>9.2e}",
            r.name, r.checked, r.an_norm, r.fd_norm, r.rel_l2, r.max_rel_top);
    }
    out
}

fn check_report(rep: &[GroupReport]) {
    let mut bad = Vec::new();
    for r in rep {
        if r.fd_norm < 1e-6 && r.an_norm < 1e-6 {
            continue; // parameter that the sampled loss does not depend on
        }
        if r.rel_l2 > 3e-2 {
            bad.push(format!("{} (relL2 {:.2e}, |an| {:.2e}, |fd| {:.2e})", r.name, r.rel_l2, r.an_norm, r.fd_norm));
        }
    }
    assert!(bad.is_empty(), "gradient check failed for: {bad:?}");
}

const QWEN: Variant = Variant { norm: NormType::RmsNorm, n_kv_heads: 2 };
const LN: Variant = Variant { norm: NormType::LayerNorm, n_kv_heads: 2 };
const MHA: Variant = Variant { norm: NormType::RmsNorm, n_kv_heads: 4 };

/// Qwen-style: RMSNorm + SwiGLU + QKV biases + GQA + RoPE.
#[test]
fn gradcheck_qwen_style_gqa() {
    check_report(&run_gradcheck("qwen (rms+swiglu+gqa)", QWEN, BATCH, false));
}

/// LayerNorm + GELU MLP + biases + GQA (the `Trainer::new` architecture).
#[test]
fn gradcheck_layernorm_gqa() {
    check_report(&run_gradcheck("ln (layernorm+gelu+gqa)", LN, BATCH, false));
}

/// Multi-head attention path (n_kv_heads == n_heads).
#[test]
fn gradcheck_qwen_style_mha() {
    check_report(&run_gradcheck("mha (rms+swiglu)", MHA, BATCH, false));
}

/// Partial last batch after a full batch: stale scratch rows must not leak
/// into the gradient.
#[test]
fn gradcheck_partial_batch_after_full() {
    check_report(&run_gradcheck("short (batch 1 after batch 2)", QWEN, 1, true));
}

/// Gradient accumulation: two forward+backward passes without zeroing give
/// exactly twice the single-pass gradient for every parameter tensor
/// (the trainer relies on this for `grad_accum_steps > 1`).
#[test]
fn backward_accumulates_into_every_param() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let mut model = build(QWEN, &mut gpu);
    let b = make_batch(BATCH, 3, model.layout.vocab_size);
    zero_grads(&mut model);
    model.forward(&b, &mut gpu);
    model.backward(&mut gpu);
    let once: Vec<Vec<f32>> = model.params().iter().map(|p| p.grad().to_host_f32().unwrap()).collect();
    model.forward(&b, &mut gpu);
    model.backward(&mut gpu);
    let mut bad = Vec::new();
    for (p, g1) in model.params().iter().zip(&once) {
        let g2 = p.grad().to_host_f32().unwrap();
        let num = g2.iter().zip(g1).map(|(a, b)| ((*a as f64) - 2.0 * (*b as f64)).powi(2)).sum::<f64>().sqrt();
        let den = g1.iter().map(|b| (2.0 * *b as f64).powi(2)).sum::<f64>().sqrt().max(1e-12);
        if num / den > 1e-5 {
            bad.push(format!("{} (rel {:.2e})", p.name(), num / den));
        }
    }
    assert!(bad.is_empty(), "gradients not accumulated: {bad:?}");
}
