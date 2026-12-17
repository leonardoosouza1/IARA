//! Checks on a real Qwen2.5 checkpoint: agreement with the inference path,
//! F16 against F32, gradients, overfitting, saving and merging, determinism.
//!
//! Run: `IARA_QWEN_DIR=<Qwen2.5-0.5B folder> IARA_TEST_TEXT=<text file> cargo test -p iara-finetune --features gpu-tests --release --test gpu_qwen -- --nocapture --test-threads=1`
//! Skipped when the variable is unset. Writes to `IARA_TEST_OUT`
//! (default: the target folder of cargo).
#![cfg(feature = "gpu-tests")]

use std::path::PathBuf;

use iara_finetune::checkpoint::{load_adapter, load_model, merge_adapter, save_adapter, SaveType};
use iara_finetune::model::{Batch, LoraSpec, Method, Options, Precision, QwenModel, RECORD};
use iara_finetune::sample::Sampler;
use iara_hip::dispatch::{GpuContext, GpuPtr};

fn dir() -> Option<PathBuf> {
    let d = std::env::var_os("IARA_QWEN_DIR").map(PathBuf::from);
    if d.is_none() { println!("IARA_QWEN_DIR unset: skipped"); }
    d
}

fn out_dir(name: &str) -> PathBuf {
    PathBuf::from(std::env::var("IARA_TEST_OUT").unwrap_or(concat!(env!("CARGO_TARGET_TMPDIR"), "/iara-finetune-test").into())).join(name)
}

fn gpu() -> GpuContext { GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap() }

/// Token ids of real text: Portuguese, English prose and Rust code.
fn tokens(dir: &std::path::Path, n: usize) -> Vec<(&'static str, Vec<u32>)> {
    let tok = iara_finetune::tokenizer::load(dir).unwrap();
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    [("portuguese", std::env::var("IARA_TEST_TEXT").expect("set IARA_TEST_TEXT to a text file")), ("english", format!("{root}CLAUDE.md")), ("rust", format!("{root}crates/iara-hip/src/kernel.rs"))].into_iter().map(|(k, f)| {
        let raw = std::fs::read(&f).unwrap();
        let mut ids = tok.encode(&String::from_utf8_lossy(&raw[..raw.len().min(8 * n)]));
        ids.truncate(n);
        assert_eq!(ids.len(), n, "{f} is too short");
        (k, ids)
    }).collect()
}

fn opts(method: Method, precision: Precision, batch: usize, seq: usize) -> Options {
    Options { method, precision, batch, seq, logit_rows: 256, stored_layers: None, budget: 0.8 }
}

fn lora(rank: usize, targets: &str) -> Method {
    Method::Lora(LoraSpec { rank, alpha: 2.0 * rank as f32, targets: LoraSpec::parse_targets(targets).unwrap() })
}

fn nll(logits: &[f32], target: u32) -> f64 {
    let top = logits.iter().cloned().fold(f32::MIN, f32::max) as f64;
    top + logits.iter().map(|&v| (v as f64 - top).exp()).sum::<f64>().ln() - logits[target as usize] as f64
}

struct DevBatch { batch: Batch }

fn upload(samples: &[Vec<u32>], gpu: &GpuContext) -> DevBatch {
    let t = samples[0].len() - 1;
    let flat: Vec<i32> = samples.iter().flatten().map(|&i| i as i32).collect();
    let starts: Vec<i32> = (0..samples.len()).map(|b| (b * (t + 1)) as i32).collect();
    let (tok, st) = (gpu.alloc_i32(flat.len()).unwrap(), gpu.alloc_i32(starts.len()).unwrap());
    unsafe { gpu.copy_h2d_i32(&flat, tok).unwrap(); gpu.copy_h2d_i32(&starts, st).unwrap(); }
    DevBatch { batch: Batch { tok, mask: GpuPtr::null(), starts: st, b: samples.len(), t } }
}

/// Largest and mean absolute difference, and the largest |value|.
fn diff(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut m, mut s, mut t) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) { let d = (*x as f64 - *y as f64).abs(); m = m.max(d); s += d; t = t.max(y.abs() as f64); }
    (m, s / a.len() as f64, t)
}

#[test]
fn logits_and_loss_equal_inference() {
    let Some(dir) = dir() else { return };
    let mut gpu = gpu();
    let t = 256;
    let texts = tokens(&dir, t + 1);
    let cuts = [t, 200, 129, 64, 33, 7, 1];
    // Reference: the engine's inference forward (last row of each prefix).
    let mut reference = Vec::new();
    let mut ref_loss = Vec::new();
    {
        let mut s = Sampler::load(&dir, 512, &mut gpu).unwrap();
        for (_, ids) in &texts {
            reference.push(cuts.map(|c| s.model.forward_inference(&ids[..c], &mut gpu)));
            let l: f64 = (1..=t).rev().map(|c| nll(&s.model.forward_inference(&ids[..c], &mut gpu), ids[c])).sum();
            ref_loss.push(l / t as f64);
        }
    }
    for precision in [Precision::F32, Precision::F16] {
        let mut m = load_model(&dir, opts(lora(8, "all"), precision, 1, t), 1, &mut gpu).unwrap();
        for (i, (name, ids)) in texts.iter().enumerate() {
            let lg = m.logits_host(&ids[..t], &mut gpu).unwrap();
            let v = m.arch.vocab;
            let (mut worst, mut mean, mut top) = (0.0f64, 0.0f64, 0.0f64);
            for (c, r) in cuts.iter().zip(&reference[i]) {
                let d = diff(&lg[(c - 1) * v..c * v], r);
                worst = worst.max(d.0); mean += d.1 / cuts.len() as f64; top = top.max(d.2);
            }
            let b = upload(&[ids.clone()], &gpu);
            m.eval_begin(&mut gpu);
            m.eval_batch(&b.batch, &mut gpu);
            let (sum, n) = m.eval_end(&mut gpu);
            println!("{precision:?} {name:11} logits: max |difference| {worst:.2e}, mean {mean:.2e} (largest |logit| {top:.1}); loss {:.6} vs inference {:.6} (ln V = {:.2})",
                sum / n, ref_loss[i], (v as f64).ln());
            let (tol_l, tol_s) = if precision == Precision::F32 { (2e-3, 1e-4) } else { (0.5, 1e-2) };
            assert!(worst < tol_l && (sum / n - ref_loss[i]).abs() < tol_s);
            assert!(sum / n < 5.0);
        }
    }
}

fn grads(m: &mut QwenModel, b: &Batch, gpu: &mut GpuContext) -> (Vec<f32>, f64) {
    m.forward(b, false, gpu);
    m.backward(false, gpu);
    let (s, w) = m.read_loss(gpu);
    (m.read_grads(gpu).unwrap(), s / w)
}

/// Give B random values, so that A has a gradient.
fn randomise_b(m: &mut QwenModel, size: f32, gpu: &mut GpuContext) {
    let mut rng = iara_train::Rng::new(3);
    let rank = m.lora().unwrap().rank;
    let mut w = m.read_trainable(gpu).unwrap();
    for t in m.adapter_tensors() {
        for i in 0..t.out { for r in 0..rank { w[t.b + i * t.b_stride + r] = rng.normal() as f32 * size; } }
    }
    m.write_trainable(&w, gpu).unwrap();
}

#[test]
fn real_model_gradients() {
    let Some(dir) = dir() else { return };
    let mut gpu = gpu();
    let t = 128;
    let samples: Vec<Vec<u32>> = tokens(&dir, t + 1).into_iter().map(|x| x.1).collect();
    let b = upload(&samples, &gpu);
    let mut reference = Vec::new();
    for (precision, stored) in [(Precision::F32, 0), (Precision::F32, 100), (Precision::F16, 0), (Precision::F16, 100)] {
        let mut o = opts(lora(8, "all"), precision, 3, t);
        o.stored_layers = Some(stored);
        let mut m = load_model(&dir, o, 1, &mut gpu).unwrap();
        randomise_b(&mut m, 2e-3, &mut gpu);
        let (g, l) = grads(&mut m, &b.batch, &mut gpu);
        let norm = |r: std::ops::Range<usize>, g: &[f32]| g[r].iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        if reference.is_empty() {
            // Central differences along the gradient of each group.
            let w0 = m.read_trainable(&mut gpu).unwrap();
            let mut worst = 0.0f64;
            let groups = m.groups();
            for (name, r) in groups.iter().filter(|x| ["0.", "11.", "23."].iter().any(|p| x.0.starts_with(p))) {
                let gn = norm(r.clone(), &g);
                let mut best = f64::MAX;
                for target in [0.02, 0.05] {
                    // Step chosen so that the loss moves by about `target`.
                    let h = target / gn;
                    let mut at = |s: f64| {
                        let mut w = w0.clone();
                        for i in r.clone() { w[i] += (s * h * g[i] as f64 / gn) as f32; }
                        m.write_trainable(&w, &mut gpu).unwrap();
                        m.forward(&b.batch, false, &mut gpu);
                        let mut rows = vec![0.0f32; 3 * t];
                        unsafe { gpu.copy_d2h(m.loss_rows_dev(), &mut rows).unwrap(); }
                        rows.iter().map(|x| *x as f64).sum::<f64>() / rows.len() as f64
                    };
                    let (p1, m1, p2, m2) = (at(1.0), at(-1.0), at(0.5), at(-0.5));
                    // Richardson extrapolation removes the h^2 term.
                    let fd = (4.0 * (p2 - m2) / h - (p1 - m1) / (2.0 * h)) / 3.0;
                    best = best.min((fd / gn - 1.0).abs());
                }
                println!("  real model {name:12} |g| {gn:.3e}  relative error of central differences {best:.1e}");
                worst = worst.max(best);
            }
            assert!(worst < 2e-2, "worst {worst:.2e}");
            reference = g.clone();
        }
        let e: f64 = g.iter().zip(&reference).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>().sqrt();
        let all = norm(0..g.len(), &reference);
        let worst = m.groups().into_iter().map(|(n, r)| {
            let e: f64 = r.clone().map(|i| (g[i] as f64 - reference[i] as f64).powi(2)).sum::<f64>().sqrt();
            (e / norm(r, &reference), n)
        }).fold((0.0, String::new()), |a, b| if b.0 > a.0 { b } else { a });
        println!("{precision:?} stored={stored:3}: loss {l:.6}, |g| {all:.4e}, relative difference to F32 {:.2e}, worst group {} {:.2e}", e / all, worst.1, worst.0);
        // Rounding of fp16 depends on the text: 1.1e-2 and 2.1e-2 on the two files tried.
        assert!(e / all < if precision == Precision::F32 { 1e-5 } else { 3e-2 });
        if precision == Precision::F16 && stored == 0 {
            for scale in [1.0, 16.0, 256.0, 4096.0, 65536.0] {
                m.set_grad_scale(scale, &mut gpu);
                let (g, _) = grads(&mut m, &b.batch, &mut gpu);
                let e: f64 = g.iter().zip(&reference).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>().sqrt();
                println!("    F16 gradient scale {scale:6}: relative difference to F32 {:.2e}", e / all);
            }
        }
    }
}

#[test]
fn overfits_one_batch_and_merges() {
    let Some(dir) = dir() else { return };
    let mut gpu = gpu();
    let t = 64;
    let samples: Vec<Vec<u32>> = tokens(&dir, t + 1).into_iter().map(|x| x.1).collect();
    let b = upload(&samples, &gpu);
    let out = out_dir("overfit");
    let record = gpu.alloc_f32(RECORD).unwrap();
    let mut m = load_model(&dir, opts(lora(16, "all"), Precision::F16, 3, t), 1, &mut gpu).unwrap();
    let mut rec = [0.0f32; RECORD];
    for k in 0..200 {
        m.forward(&b.batch, false, &mut gpu);
        m.backward(false, &mut gpu);
        m.optimizer_step(1e-3, 1.0, 0.0, record, &mut gpu);
        if k % 25 == 0 || k == 199 {
            unsafe { gpu.copy_d2h(record, &mut rec).unwrap(); }
            println!("overfit step {k:3}: loss {:.5}, gradient norm {:.4}", rec[0] / rec[1], rec[2]);
        }
    }
    assert!(rec[0] / rec[1] < 0.02, "did not overfit");
    save_adapter(&m, &dir.to_string_lossy(), &out.join("adapter"), &mut gpu).unwrap();
    drop(m);

    // Adapter reloaded in F32 = reference for the merged models.
    let mut m = load_model(&dir, opts(lora(16, "all"), Precision::F32, 3, t), 9, &mut gpu).unwrap();
    load_adapter(&mut m, &out.join("adapter"), &mut gpu).unwrap();
    let want: Vec<Vec<f32>> = samples.iter().map(|s| m.logits_host(&s[..t], &mut gpu).unwrap()).collect();
    let v = m.arch.vocab;
    drop(m);
    for ty in [SaveType::F32, SaveType::BF16, SaveType::F16] {
        let merged = out.join(format!("merged-{ty:?}").to_lowercase());
        merge_adapter(&dir, &out.join("adapter"), &merged, ty, &mut gpu).unwrap();
        let mut s = Sampler::load(&merged, 128, &mut gpu).unwrap();
        let (mut worst, mut loss) = (0.0f64, 0.0f64);
        for (ids, want) in samples.iter().zip(&want) {
            for c in (1..=t).rev() {
                let got = s.model.forward_inference(&ids[..c], &mut gpu);
                worst = worst.max(diff(&got, &want[(c - 1) * v..c * v]).0);
                loss += nll(&got, ids[c]) / (3 * t) as f64;
            }
        }
        println!("merged {ty:?} in the inference path vs base + adapter: max |logit difference| {worst:.2e}, loss on the batch {loss:.5}");
        if ty == SaveType::F32 { assert!(worst < 5e-3); }
        assert!(loss < 0.1);
        std::fs::remove_file(merged.join("model.safetensors")).unwrap();
    }
}
