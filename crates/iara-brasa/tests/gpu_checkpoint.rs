//! A training run must leave its model on disk, or fail.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_checkpoint -- --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::path::{Path, PathBuf};

use iara_brasa::config::Hippo;
use iara_brasa::generate::Generator;
use iara_brasa::{BrasaModel, BrasaTrainConfig, BrasaTrainer};
use iara_hip::dispatch::GpuContext;

const TEXT: &[u8] = include_bytes!("../../../docs/ARCHITECTURE.md");

fn ctx() -> GpuContext { GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu") }

/// An empty folder for one test, with its training text.
fn folder(name: &str, text: &[u8]) -> (PathBuf, BrasaTrainConfig) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("iara-ckpt-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("text"), text).unwrap();
    let mut c = BrasaTrainConfig::tiny_test(dir.join("text"));
    c.ckpt_dir = dir.join("out");
    c.save_final = true;
    (dir, c)
}

fn train(c: &BrasaTrainConfig, gpu: &mut GpuContext) -> Result<(), String> { BrasaTrainer::new(c.clone()).train(gpu).map(|_| ()) }

fn saved(dir: &Path, step: u64) -> Vec<u8> { std::fs::read(dir.join(format!("brasa-step-{step}.safetensors"))).unwrap() }

#[test]
fn the_last_step_is_saved_and_can_be_loaded() {
    let mut gpu = ctx();
    let (dir, mut c) = folder("final", TEXT);
    c.max_steps = Some(3);
    train(&c, &mut gpu).unwrap();
    let mut m = BrasaModel::new(c.model.clone());
    m.init_weights(7, &mut gpu);
    m.init_rope_cache(10000.0, &mut gpu);
    assert!(m.load_weights(&c.ckpt_dir.join("brasa-step-3.safetensors"), &mut gpu).unwrap().is_empty());
    let mut g = Generator::new(&mut m, &mut gpu);
    assert!(g.next_logits(&mut m, b"IARA", &mut gpu).iter().all(|x| x.is_finite()));
    g.free(&mut m, &mut gpu);
    // Without `save_final` nothing is written.
    let (quiet, mut c) = folder("quiet", TEXT);
    (c.max_steps, c.save_final) = (Some(1), false);
    train(&c, &mut gpu).unwrap();
    assert!(!c.ckpt_dir.exists());
    for d in [dir, quiet] { std::fs::remove_dir_all(d).unwrap(); }
}

#[test]
fn a_resumed_run_ends_with_the_same_weights() {
    let mut gpu = ctx();
    let (dir, mut c) = folder("resume", TEXT);
    c.max_steps = Some(6);
    train(&c, &mut gpu).unwrap();
    let whole = saved(&c.ckpt_dir, 6);
    c.ckpt_dir = dir.join("halves");
    c.max_steps = Some(3);
    train(&c, &mut gpu).unwrap();
    assert_ne!(saved(&c.ckpt_dir, 3), whole);
    c.resume = Some(c.ckpt_dir.clone());
    c.max_steps = Some(6);
    train(&c, &mut gpu).unwrap();
    assert!(saved(&c.ckpt_dir, 6) == whole, "the resumed run differs");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_run_that_cannot_save_is_an_error() {
    let mut gpu = ctx();
    let (dir, mut c) = folder("unwritable", TEXT);
    // Known before the first step: the output is a file.
    std::fs::write(&c.ckpt_dir, "x").unwrap();
    assert!(train(&c, &mut gpu).unwrap_err().contains("cannot write checkpoints"));
    // Known only at the write: a folder sits where the file goes.
    c.ckpt_dir = dir.join("blocked");
    c.max_steps = Some(2);
    std::fs::create_dir_all(c.ckpt_dir.join("brasa-step-2.state.tmp")).unwrap();
    assert!(train(&c, &mut gpu).unwrap_err().contains("CHECKPOINT FAILED"));
    // A failed one in the middle does not stop the run.
    c.ckpt_dir = dir.join("middle");
    (c.ckpt_every, c.max_steps) = (2, Some(3));
    std::fs::create_dir_all(c.ckpt_dir.join("brasa-step-2.state.tmp")).unwrap();
    train(&c, &mut gpu).unwrap();
    assert!(!saved(&c.ckpt_dir, 3).is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn texts_shorter_than_a_window_are_errors() {
    let mut gpu = ctx();
    let (dir, mut c) = folder("short", &TEXT[..512]);
    assert!(train(&c, &mut gpu).unwrap_err().contains("nothing to train on"));
    c.val_path = Some(c.data_path.clone());
    c.data_path = dir.join("long");
    std::fs::write(&c.data_path, TEXT).unwrap();
    assert!(train(&c, &mut gpu).unwrap_err().contains("held-out text"));
    std::fs::remove_dir_all(dir).unwrap();
}

/// The hippocampus must not write windows of any held-out text, `extra_val` included.
#[test]
fn the_extra_held_out_text_stays_out_of_the_hippocampus() {
    let mut gpu = ctx();
    let (dir, mut c) = folder("heldout", TEXT);
    (c.max_steps, c.save_final) = (Some(2), false);
    (c.model.arch.hippo, c.model.arch.hippo_entries, c.model.arch.hippo_stress) = (Hippo::Stress, 1 << 12, 0);
    let written = |c: &BrasaTrainConfig, gpu: &mut GpuContext| {
        let mut t = BrasaTrainer::new(c.clone());
        t.train(gpu).unwrap();
        t.model().hippo_stats(gpu).unwrap()
    };
    assert!(!written(&c, &mut gpu).contains("written 0 "));
    c.extra_val = Some(c.data_path.clone());
    let w = written(&c, &mut gpu);
    assert!(w.contains("written 0 "), "{w}");
    std::fs::remove_dir_all(dir).unwrap();
}
