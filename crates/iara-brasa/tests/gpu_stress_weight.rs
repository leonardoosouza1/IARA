//! GPU test: per-sample stress weights affect only their own sample.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_stress_weight -- --nocapture`
#![cfg(feature = "gpu-tests")]

use iara_brasa::stress::StressMode;
use iara_brasa::{BrasaTrainConfig, BrasaTrainer};
use iara_hip::dispatch::GpuContext;

/// The test corpus: any UTF-8 text of 5 MB or more, named by `IARA_TEST_TEXT`.
fn corpus_path() -> String { std::env::var("IARA_TEST_TEXT").expect("set IARA_TEST_TEXT to a text file of 5 MB or more") }
const L: usize = 128;

fn batch2() -> (Vec<u8>, Vec<u8>) {
    let raw = std::fs::read(corpus_path()).expect("dataset file");
    let w = L + 1;
    let mut input = Vec::new();
    let mut target = Vec::new();
    for s in 0..2 {
        // Two different regions so the two samples have different losses.
        let off = s * 1_000_000;
        input.extend_from_slice(&raw[off..off + L]);
        target.extend_from_slice(&raw[off + 1..off + w]);
    }
    (input, target)
}

fn trainer(mode: StressMode, thr: f32, max: f32) -> BrasaTrainer {
    let mut cfg = BrasaTrainConfig::tiny_test("/dev/null");
    cfg.batch_size = 2;
    cfg.stress_mode = mode;
    cfg.stress_threshold = thr;
    cfg.stress_max_scale = max;
    BrasaTrainer::new(cfg)
}

fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        num += (*x as f64 - *y as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn per_sample_weight_is_isolated() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let (input, target) = batch2();

    // Random arm with explicit masks isolates each sample's gradient.
    let mut tr = trainer(StressMode::Random, 1.0, 1.0);
    let (g10, w10) = tr.debug_accumulate(&input, &target, 2, L, Some(&[1.0, 0.0]), false, &mut gpu);
    let (g01, w01) = tr.debug_accumulate(&input, &target, 2, L, Some(&[0.0, 1.0]), false, &mut gpu);
    let (g11, _) = tr.debug_accumulate(&input, &target, 2, L, Some(&[1.0, 1.0]), true, &mut gpu);
    assert_eq!(w10, vec![1.0, 0.0]);
    assert_eq!(w01, vec![0.0, 1.0]);
    let norm0: f64 = g10.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let norm1: f64 = g01.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    println!("|g0|={norm0:.6e} |g1|={norm1:.6e}");
    assert!(norm0 > 0.0 && norm1 > 0.0, "sample gradients must be non-zero");
    let sum: Vec<f32> = g10.iter().zip(&g01).map(|(a, b)| a + b).collect();
    let e_sum = rel_err(&g11, &sum);
    println!("mask[1,1] (one call) vs g0+g1: rel err {e_sum:.3e}");
    assert!(e_sum < 1e-5);

    // Baseline (no stress) must be bit-identical to weight 1 for every sample.
    let mut tb = trainer(StressMode::Off, 1.0, 1.0);
    let (g_off, _) = tb.debug_accumulate(&input, &target, 2, L, None, true, &mut gpu);
    let diff = g_off.iter().zip(&g11).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    println!("baseline vs all-weights-1: {diff} differing floats of {}", g_off.len());
    assert_eq!(diff, 0);

    // Scale arm: G = w0*g0 + w1*g1 with w_s = clamp(loss_s/thr, 0.1, max).
    let mut ts = trainer(StressMode::Scale, 10.0, 3.0);
    let (_, ws) = ts.debug_accumulate(&input, &target, 2, L, None, false, &mut gpu);
    let (g_s, _) = ts.debug_accumulate(&input, &target, 2, L, None, true, &mut gpu);
    println!("scale weights w0={:.6} w1={:.6}", ws[0], ws[1]);
    let expect: Vec<f32> = g10.iter().zip(&g01).map(|(a, b)| ws[0] * a + ws[1] * b).collect();
    // The old bug multiplied the accumulated gradient: sample 0 got w0*w1.
    let bug: Vec<f32> = g10.iter().zip(&g01).map(|(a, b)| ws[0] * ws[1] * a + ws[1] * b).collect();
    let e_ok = rel_err(&g_s, &expect);
    let e_bug = rel_err(&g_s, &bug);
    println!("scale: rel err vs w0*g0+w1*g1 = {e_ok:.3e}; vs old-bug formula = {e_bug:.3e}");
    assert!(e_ok < 1e-5);
    assert!((ws[1] - 1.0).abs() > 0.05, "w1 must differ from 1 for the check to discriminate");
    assert!(e_bug > 1e-2);
}
