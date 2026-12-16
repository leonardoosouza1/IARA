//! Signals from a reference model and the two token weightings, against the
//! same quantities computed on the host in F64. Tiny random models.
//!
//! Run: `cargo test -p iara-finetune --features gpu-tests --release --test gpu_signal -- --nocapture`
#![cfg(feature = "gpu-tests")]

use iara_finetune::arch::Arch;
use iara_finetune::model::{Batch, LoraSpec, Method, Options, Precision, QwenModel, Signals};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_train::Rng;

const B: usize = 3;
const T: usize = 37;

fn model(d: usize, layers: usize, method: Method, precision: Precision, seed: u64, gpu: &mut GpuContext) -> QwenModel {
    let arch = Arch { vocab: 61, d, ff: 2 * d, layers, heads: d / 8, kv: 2, max_seq: 64, eps: 1e-6, theta: 1e4, tied: true };
    let opts = Options { method, precision, batch: B, seq: T, logit_rows: 17, stored_layers: None, budget: 0.95 };
    let mut m = QwenModel::new(arch.clone(), opts, gpu).unwrap();
    let mut rng = Rng::new(seed);
    let mats: Vec<f32> = (0..arch.n_mat()).map(|_| (rng.normal() * 0.2) as f32).collect();
    let vecs: Vec<f32> = (0..arch.n_vec()).map(|_| (0.8 + 0.2 * rng.normal()) as f32).collect();
    m.upload_weights(false, 0, &mats, gpu).unwrap();
    m.upload_weights(true, 0, &vecs, gpu).unwrap();
    m.init_adapters(seed, gpu).unwrap();
    m
}

fn read(p: GpuPtr, n: usize, gpu: &GpuContext) -> Vec<f32> {
    let mut v = vec![0.0; n];
    unsafe { gpu.copy_d2h(p, &mut v).unwrap(); }
    v
}

fn log_probs(logits: &[f32]) -> Vec<f64> {
    let top = logits.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let z = logits.iter().map(|&x| (x as f64 - top).exp()).sum::<f64>().ln();
    logits.iter().map(|&x| x as f64 - top - z).collect()
}

#[test]
fn signals_and_weights_match_the_host() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).unwrap();
    let mut rng = Rng::new(5);
    let tok: Vec<i32> = (0..B * (T + 1)).map(|_| (rng.next_u64() % 61) as i32).collect();
    let starts: Vec<i32> = (0..B).map(|b| (b * (T + 1)) as i32).collect();
    let mask: Vec<u8> = tok.iter().map(|_| (rng.next_u64() % 5 != 0) as u8).collect();
    let (dt, ds, dm) = (gpu.alloc_i32(tok.len()).unwrap(), gpu.alloc_i32(B).unwrap(), gpu.alloc_bytes(mask.len()).unwrap());
    unsafe {
        gpu.copy_h2d_i32(&tok, dt).unwrap();
        gpu.copy_h2d_i32(&starts, ds).unwrap();
        gpu.copy_h2d_bytes(&mask, dm).unwrap();
    }
    let batch = Batch { tok: dt, mask: dm, starts: ds, b: B, t: T };
    let n = B * T;
    let spec = LoraSpec { rank: 2, alpha: 4.0, targets: [true; 7] };

    for (precision, tol) in [(Precision::F32, 2e-6), (Precision::F16, 5e-3)] {
        let mut m = model(32, 2, Method::Lora(spec.clone()), precision, 1, &mut gpu);
        // Another width and depth, as with a larger model of the same family.
        let mut r = model(48, 3, Method::Frozen, precision, 2, &mut gpu);
        let s = Signals::new(n).unwrap();
        // Host values from the logits of both models.
        let mut want = [Vec::new(), Vec::new(), Vec::new()];
        for b in 0..B {
            let ids: Vec<u32> = tok[b * (T + 1)..][..T].iter().map(|&i| i as u32).collect();
            let (ls, lr) = (m.logits_host(&ids, &mut gpu).unwrap(), r.logits_host(&ids, &mut gpu).unwrap());
            for t in 0..T {
                let (p, q) = (log_probs(&ls[t * 61..][..61]), log_probs(&lr[t * 61..][..61]));
                want[0].push(q.iter().zip(&p).map(|(q, p)| q.exp() * (q - p)).sum::<f64>());
                want[1].push(-p.iter().map(|p| p.exp() * p).sum::<f64>());
                want[2].push(-q.iter().map(|q| q.exp() * q).sum::<f64>());
            }
        }
        let plain = { m.forward(&batch, false, &mut gpu); read(m.loss_rows_dev(), n, &gpu) };

        // Alarm, three steps: warm-up, then two with a running threshold.
        let base: Vec<f32> = (0..n).map(|i| mask[starts[i / T] as usize + i % T + 1] as f32).collect();
        let live = base.iter().filter(|w| **w > 0.0).count();
        let mut mean_kl = 0.0;
        for (i, (kl, w)) in want[0].iter().zip(&base).enumerate() { if *w > 0.0 { mean_kl += kl / live as f64; } assert!(*kl >= 0.0, "row {i}"); }
        for step in 0..3 {
            m.forward_with_reference(&batch, false, &r, &s, &mut gpu);
            assert_eq!(read(m.loss_rows_dev(), n, &gpu), plain, "the comparison must not change the losses");
            let kl = read(s.kl_dev(), n, &gpu);
            if step == 0 {
                for (name, got, want) in [("KL", kl.clone(), &want[0]), ("entropy of the model", read(s.model_entropy_dev(), n, &gpu), &want[1]),
                                          ("entropy of the reference", read(s.reference_entropy_dev(), n, &gpu), &want[2])] {
                    let worst = got.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
                    println!("{precision:?} {name}: mean {:.4}, largest error {worst:.1e}", want.iter().sum::<f64>() / n as f64);
                    assert!(worst < tol, "{name}");
                }
            }
            s.raise_alarmed(&m, &batch, 2.0, 0.1, step == 0, true, &mut gpu);
            let w = read(m.weights_dev(), n, &gpu);
            let state = read(s.alarm_dev(), 4, &gpu);
            // The batch repeats, so the running mean stays the mean of the step.
            let thr = state[0];
            assert!((thr as f64 - mean_kl).abs() < tol.max(1e-5), "running mean {thr} vs {mean_kl}");
            let mut raised = 0;
            for i in 0..n {
                let up = step > 0 && base[i] > 0.0 && kl[i] as f64 > mean_kl;
                // Skip values at the threshold itself.
                if (kl[i] as f64 - mean_kl).abs() > 1e-4 { assert_eq!(w[i], base[i] * if up { 2.0 } else { 1.0 }, "row {i}"); }
                raised += (w[i] == 2.0) as usize;
            }
            assert_eq!(state[2] as usize, raised);
            if step == 2 { println!("{precision:?} alarm: {raised} of {live} tokens raised"); assert!(raised > 0 && raised < live); }
            m.backward(false, &mut gpu);
            let (_, sw) = m.read_loss(&mut gpu);
            assert_eq!(sw as usize, live + raised);
        }

        // Random control: exactly `count` tokens, never a masked one, another draw per seed.
        let mut draws = Vec::new();
        for (count, seed) in [(0, 1), (1, 1), (40, 1), (40, 2), (live, 3)] {
            m.forward(&batch, false, &mut gpu);
            s.raise_random(&m, &batch, 2.0, count, seed, &mut gpu);
            let w = read(m.weights_dev(), n, &gpu);
            assert!(w.iter().zip(&base).all(|(w, b)| *w == *b || *w == 2.0 * *b && *b > 0.0));
            assert_eq!(w.iter().filter(|w| **w == 2.0).count(), count);
            draws.push(w);
        }
        assert_ne!(draws[2], draws[3]);
    }
}
