//! Real-GPU tests of the `iara train` loop ([`Trainer`]).
//!
//! - `overfit_one_sequence`: positive control. A tiny model trained on a
//!   single fixed 64-token sequence of random bytes must drive the training
//!   loss from ~ln(256) to near zero.
//! - `same_seed_same_curve_and_checkpoint_roundtrip`: two runs with the same
//!   seed give a bit-identical loss curve; a checkpoint reloaded into a fresh
//!   trainer gives a bit-identical held-out loss, and resumed training
//!   matches the uninterrupted run step for step.
//!
//! Data and checkpoints go under `$IARA_TEST_DIR` (default
//! `/media/llm-data/scratch/iara-train-tests`).
//!
//! Run: `cargo test -p iara-train --features gpu-tests --release --test gpu_train -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::path::PathBuf;

use iara_train::{Rng, TrainConfig, Trainer};

fn test_dir(name: &str) -> PathBuf {
    let base = std::env::var("IARA_TEST_DIR").unwrap_or_else(|_| "/media/llm-data/scratch/iara-train-tests".into());
    let d = PathBuf::from(base).join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("create test dir");
    d
}

fn write_random_bytes(path: &PathBuf, n: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    let data: Vec<u8> = (0..n).map(|_| 32 + (rng.next_u64() % 64) as u8).collect();
    std::fs::write(path, data).expect("write data");
}

fn config(data: &PathBuf, out: &PathBuf, max_steps: u64, seed: u64, extra_data: &str) -> TrainConfig {
    let toml = format!(r#"
[model]
n_layers = 2
d_model = 64
n_heads = 4
n_kv_heads = 2
d_ff = 128
vocab_size = 256
max_seq_len = 64

[optimizer]
lr = 0.003
beta1 = 0.9
beta2 = 0.999
eps = 0.00000001
weight_decay = 0.01

[lr_schedule]
warmup_steps = 10
total_steps = 200
lr_max = 0.003
lr_min = 0.0003

[data]
dataset_path = "{}"
batch_size = 4
seq_len = 32
format = "bytes"
{extra_data}

[training]
epochs = 1
max_steps = {max_steps}
grad_accum_steps = 2
grad_clip_norm = 1.0
checkpoint_every_steps = 0
log_every_steps = 1
seed = {seed}
out_dir = "{}"

[hardware]
gpu_arch = "gfx1030"
mixed_precision = false
"#, data.display(), out.display());
    TrainConfig::from_toml(&toml).expect("config")
}

#[test]
fn overfit_one_sequence() {
    let dir = test_dir("overfit");
    let data = dir.join("seq33.bin");
    // seq_len + 1 bytes: the only window is the whole file, every row of
    // every batch is the same sequence.
    write_random_bytes(&data, 33, 5);
    let mut cfg = config(&data, &dir.join("ckpt"), 200, 1, "");
    cfg.training.grad_accum_steps = 1;
    cfg.optimizer.weight_decay = 0.0;
    let mut tr = Trainer::new(cfg).expect("trainer");
    tr.train().expect("train");
    let h = tr.history();
    let first = h.first().unwrap().train_loss;
    let last = h.last().unwrap().train_loss;
    for r in h.iter().filter(|r| r.step % 20 == 0 || r.step == 1) {
        println!("overfit step {:4} loss {:.6} gnorm {:.4}", r.step, r.train_loss, r.grad_norm);
    }
    assert!(h.iter().all(|r| r.train_loss.is_finite()), "non-finite loss");
    assert!(first > 4.5, "first loss {first} should be near ln(256) = 5.545");
    assert!(last < 0.05, "overfit failed: final loss {last}");
    drop(tr);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn same_seed_same_curve_and_checkpoint_roundtrip() {
    let dir = test_dir("determinism");
    let data = dir.join("train.bin");
    let val = dir.join("val.bin");
    write_random_bytes(&data, 4000, 11);
    write_random_bytes(&val, 700, 12);
    let val_line = format!("val_path = \"{}\"", val.display());

    // Run A: 40 steps, checkpoint at 20.
    let mut a_cfg = config(&data, &dir.join("a"), 40, 3, &val_line);
    a_cfg.training.checkpoint_every_steps = 20;
    let mut a = Trainer::new(a_cfg).expect("trainer a");
    a.train().expect("train a");
    let a_curve: Vec<f64> = a.history().iter().map(|r| r.train_loss).collect();
    let a_val_end = a.val_history().last().unwrap().1;
    drop(a);

    // Run B: same seed, separate output.
    let mut b = Trainer::new(config(&data, &dir.join("b"), 40, 3, &val_line)).expect("trainer b");
    b.train().expect("train b");
    let b_curve: Vec<f64> = b.history().iter().map(|r| r.train_loss).collect();
    drop(b);
    assert_eq!(a_curve.len(), 40);
    let identical = a_curve.iter().zip(&b_curve).all(|(x, y)| x.to_bits() == y.to_bits());
    println!("same seed: curve bit-identical = {identical} (A[0]={:.6} A[39]={:.6})", a_curve[0], a_curve[39]);
    assert!(identical, "same seed gave different curves:\nA {a_curve:?}\nB {b_curve:?}");

    // Reload the final checkpoint of A into a fresh trainer: same held-out loss.
    let ck40 = dir.join("a").join("step_000040.safetensors");
    let mut r = Trainer::resume(config(&data, &dir.join("r"), 40, 3, &val_line), &ck40).expect("resume");
    assert_eq!(r.global_step(), 40);
    let r_val = r.evaluate_val().expect("eval").unwrap();
    println!("held-out loss: end of run {a_val_end:.9}, reloaded {r_val:.9}");
    assert_eq!(a_val_end.to_bits(), r_val.to_bits(), "reloaded held-out loss differs");
    drop(r);

    // Resume from step 20 and continue to 40: must match A's steps 21..40.
    let ck20 = dir.join("a").join("step_000020.safetensors");
    let mut c = Trainer::resume(config(&data, &dir.join("c"), 40, 3, &val_line), &ck20).expect("resume 20");
    c.train().expect("train c");
    let c_curve: Vec<f64> = c.history().iter().map(|r| r.train_loss).collect();
    assert_eq!(c_curve.len(), 20);
    let cont = c_curve.iter().zip(&a_curve[20..]).all(|(x, y)| x.to_bits() == y.to_bits());
    println!("resume@20: steps 21..40 bit-identical to uninterrupted run = {cont}");
    assert!(cont, "resumed curve differs:\nA {:?}\nC {c_curve:?}", &a_curve[20..]);
    drop(c);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Host copy of every parameter of the trainer's model, by name.
fn weights(tr: &Trainer) -> Vec<(String, Vec<f32>)> {
    tr.model().params().iter()
        .map(|p| (p.name().to_string(), p.weight().to_host_f32().expect("weight to host")))
        .collect()
}

/// Norm gains and all biases must be exempt from weight decay: one step with
/// a large decay and one with none (same seed, same gradients) must leave
/// them bit-identical, while every other tensor must differ.
#[test]
fn weight_decay_skips_norms_and_biases() {
    let dir = test_dir("decay");
    let data = dir.join("train.bin");
    write_random_bytes(&data, 4000, 21);
    let run = |wd: f32, sub: &str| {
        let mut cfg = config(&data, &dir.join(sub), 1, 4, "");
        cfg.optimizer.weight_decay = wd;
        let mut tr = Trainer::new(cfg).expect("trainer");
        tr.train().expect("train");
        weights(&tr)
    };
    let none = run(0.0, "wd0");
    let heavy = run(10.0, "wd10");
    let (mut exempt, mut decayed) = (0, 0);
    let mut wrong = Vec::new();
    for ((name, a), (_, b)) in none.iter().zip(&heavy) {
        let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let want_exempt = name.ends_with(".bias") || name.contains("ln");
        if same { exempt += 1 } else { decayed += 1 }
        if same != want_exempt {
            wrong.push(name.clone());
        }
    }
    println!("weight decay: {decayed} tensors decayed, {exempt} exempt, wrong: {wrong:?}");
    assert!(wrong.is_empty(), "wrong decay treatment: {wrong:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// 2 micro-batches of 4 must train like 1 batch of 8 (the sampler draws the
/// same 8 windows), with the clip active: this fails if gradients are not
/// averaged or are clipped before averaging.
#[test]
fn accumulation_matches_big_batch() {
    let dir = test_dir("accum");
    let data = dir.join("train.bin");
    write_random_bytes(&data, 4000, 31);
    let run = |batch: usize, accum: u32, sub: &str| {
        let mut cfg = config(&data, &dir.join(sub), 20, 6, "");
        cfg.data.batch_size = batch;
        cfg.training.grad_accum_steps = accum;
        cfg.training.grad_clip_norm = 0.5;
        let mut tr = Trainer::new(cfg).expect("trainer");
        tr.train().expect("train");
        tr.history().to_vec()
    };
    let big = run(8, 1, "big");
    let acc = run(4, 2, "acc");
    let mut worst_loss = 0.0f64;
    let mut worst_norm = 0.0f64;
    for (x, y) in big.iter().zip(&acc) {
        worst_loss = worst_loss.max((x.train_loss - y.train_loss).abs() / x.train_loss);
        worst_norm = worst_norm.max(((x.grad_norm - y.grad_norm).abs() / x.grad_norm) as f64);
    }
    let clipped = big.iter().filter(|r| r.grad_norm > 0.5).count();
    println!("accum 2x4 vs 1x8: worst relative diff loss {worst_loss:.2e}, grad norm {worst_norm:.2e}; clip active in {clipped}/20 steps");
    assert!(clipped > 0, "the clip never activated, the test proves nothing about its order");
    assert!(worst_loss < 1e-3 && worst_norm < 1e-2, "accumulation differs from the big batch");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Evaluating the held-out set after every step must not change training.
#[test]
fn evaluation_leaves_training_untouched() {
    let dir = test_dir("evalpure");
    let data = dir.join("train.bin");
    let val = dir.join("val.bin");
    write_random_bytes(&data, 4000, 41);
    write_random_bytes(&val, 700, 42);
    let run = |val_every: Option<u64>, sub: &str| {
        let extra = if val_every.is_some() { format!("val_path = \"{}\"", val.display()) } else { String::new() };
        let mut cfg = config(&data, &dir.join(sub), 15, 8, &extra);
        cfg.training.val_every = val_every.unwrap_or(0);
        let mut tr = Trainer::new(cfg).expect("trainer");
        tr.train().expect("train");
        (tr.val_history().len(), weights(&tr))
    };
    let (n_none, w_none) = run(None, "none");
    let (n_every, w_every) = run(Some(1), "every");
    assert_eq!((n_none, n_every), (0, 16));
    let same = w_none.iter().zip(&w_every)
        .all(|((_, a), (_, b))| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
    println!("evaluation after every step: final weights bit-identical = {same}");
    assert!(same, "evaluation changed the training result");

    // An explicit evaluation (what `--eval-only` runs) writes no file.
    let out = dir.join("evalonly");
    let extra = format!("val_path = \"{}\"", val.display());
    let mut tr = Trainer::new(config(&data, &out, 15, 8, &extra)).expect("trainer");
    tr.evaluate_val().expect("eval").expect("loss");
    assert!(!out.exists(), "evaluate_val wrote into the run directory");
    drop(tr);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Held-out sets that cannot measure generalization are refused.
#[test]
fn bad_held_out_sets_are_refused() {
    let dir = test_dir("badval");
    let data = dir.join("train.bin");
    write_random_bytes(&data, 4000, 51);
    let same = format!("val_path = \"{}\"", dir.join(".").join("train.bin").display());
    assert!(Trainer::new(config(&data, &dir.join("a"), 1, 1, &same)).is_err(), "val_path == dataset_path accepted");
    // 0.5 % of 4000 = 20 tokens < one 33-token window.
    assert!(Trainer::new(config(&data, &dir.join("b"), 1, 1, "val_fraction = 0.005")).is_err(), "unusably short held-out set accepted");
    let mut mp = config(&data, &dir.join("c"), 1, 1, "");
    mp.hardware.mixed_precision = true;
    assert!(Trainer::new(mp).is_err(), "mixed_precision = true accepted but not implemented");
    let _ = std::fs::remove_dir_all(&dir);
}
