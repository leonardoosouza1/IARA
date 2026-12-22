//! A training run must leave its model on disk, or fail.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_checkpoint -- --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::path::{Path, PathBuf};

use iara_brasa::config::Hippo;
use iara_brasa::generate::Generator;
use iara_brasa::{BrasaModel, BrasaTrainConfig, BrasaTrainer, LrSchedule};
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
fn a_resumed_wsd_plateau_ends_with_the_same_weights() {
    let mut gpu = ctx();
    let (dir, mut c) = folder("wsd-plateau", TEXT);
    c.schedule = LrSchedule::Wsd { decay_from: None, decay_steps: 0 };
    c.warmup_steps = 2;
    c.max_steps = Some(6);
    train(&c, &mut gpu).unwrap();
    let whole = saved(&c.ckpt_dir, 6);
    c.ckpt_dir = dir.join("halves");
    c.max_steps = Some(3);
    train(&c, &mut gpu).unwrap();
    c.resume = Some(c.ckpt_dir.clone());
    c.max_steps = Some(6);
    train(&c, &mut gpu).unwrap();
    assert!(saved(&c.ckpt_dir, 6) == whole, "the resumed plateau differs");
    // A cosine run cannot continue a WSD state.
    let mut cos = c.clone();
    (cos.schedule, cos.max_steps) = (LrSchedule::Cosine, Some(7));
    assert!(train(&cos, &mut gpu).unwrap_err().contains("schedule"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_decay_branch_from_a_plateau_checkpoint_equals_the_whole_run() {
    let mut gpu = ctx();
    let (dir, mut c) = folder("wsd-branch", TEXT);
    c.warmup_steps = 2;
    // The whole run: plateau to step 4, then a 3-step decay; it ends by itself at step 7.
    c.schedule = LrSchedule::Wsd { decay_from: Some(4), decay_steps: 3 };
    train(&c, &mut gpu).unwrap();
    let whole = saved(&c.ckpt_dir, 7);
    assert!(!c.ckpt_dir.join("brasa-step-8.safetensors").exists());
    // A plateau run stopped at step 4, then the decay as a branch into another folder.
    let plateau_dir = dir.join("plateau");
    c.ckpt_dir = plateau_dir.clone();
    (c.schedule, c.max_steps) = (LrSchedule::Wsd { decay_from: None, decay_steps: 0 }, Some(4));
    train(&c, &mut gpu).unwrap();
    assert_ne!(saved(&plateau_dir, 4), whole);
    let mut b = c.clone();
    (b.resume, b.ckpt_dir, b.max_steps) = (Some(plateau_dir.clone()), dir.join("branch"), None);
    b.schedule = LrSchedule::Wsd { decay_from: Some(4), decay_steps: 3 };
    train(&b, &mut gpu).unwrap();
    assert!(saved(&b.ckpt_dir, 7) == whole, "the decay branch differs from the whole run");
    // A decay that would start before the checkpoint step is refused; the plateau folder is untouched.
    b.ckpt_dir = dir.join("bad");
    b.schedule = LrSchedule::Wsd { decay_from: Some(3), decay_steps: 3 };
    assert!(train(&b, &mut gpu).unwrap_err().contains("decay-from-step"));
    assert!(saved(&plateau_dir, 4) != whole);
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
