//! Architecture pieces (copier, liquid layer next to the attention, scales):
//! gradients against finite differences, no look-ahead, evaluation and
//! generation equal to training, 16-bit modes against F32.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_arch -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::ffi::c_void;

use iara_brasa::batched::{BatchInput, StepCtl, StressArgs};
use iara_brasa::config::{ArchConfig, Copier, Cut, Hippo};
use iara_brasa::hippo::{HeldOut, HippoCounters};
use iara_brasa::gemm_plan::GemmPlan;
use iara_brasa::generate::Generator;
use iara_brasa::model::SimpleRng;
use iara_brasa::precision::Precision;
use iara_brasa::side::{fill, Finder, Layout, NO_BLOCK};
use iara_brasa::{BrasaConfig, BrasaModel, KeyKind, MemoryConfig};
use iara_hip::dispatch::{GpuContext, GpuPtr};

fn ctx() -> GpuContext {
    GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu")
}

fn base() -> BrasaConfig {
    BrasaConfig {
        d_model: 32, n_layers: 3, n_heads: 4, n_kv_heads: 4, d_ff: 48, max_seq_len: 192,
        conv_kernels: vec![3, 5, 7], norm_eps: 1e-6, byte_embed_dim: 8,
        liquid_layers: 0, liquid_channels: 8, liquid_tau: (2, 64), ..BrasaConfig::tiny()
    }
}

/// Surprise table of the test text, written once.
fn table() -> String {
    static FILE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    FILE.get_or_init(|| {
        let p = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("brasa-arch-test-{}.bin", std::process::id()));
        iara_brasa::surprise::SurpriseTable::build(&text(1 << 18, 77), 192).save(&p).unwrap();
        p.to_str().unwrap().to_string()
    }).clone()
}

fn arch(a: ArchConfig, layers: usize) -> BrasaConfig {
    BrasaConfig { n_layers: layers, arch: a, surprise_table: if a.cut == Cut::Fixed { String::new() } else { table() }, ..base() }
}

/// Every piece alone, then together.
fn cases() -> Vec<(&'static str, BrasaConfig)> {
    let none = ArchConfig::default();
    let two = ArchConfig { coarse: 1, in_blocks: 1, out_blocks: 1, byte_window: 64, no_positions: true, ..none };
    let three = ArchConfig { coarse: 2, phrase_blocks: 1, ..two };
    vec![
        ("no position table", arch(ArchConfig { no_positions: true, ..none }, 2)),
        ("copier", arch(ArchConfig { copier: Copier::On, ..none }, 2)),
        ("copier, shuffled", arch(ArchConfig { copier: Copier::Shuffled, ..none }, 2)),
        ("liquid, all blocks", arch(ArchConfig { liquid_parallel: 0b11, ..none }, 2)),
        ("liquid, one block", arch(ArchConfig { liquid_parallel: 0b10, ..none }, 2)),
        ("two scales", arch(two, 3)),
        ("two scales, position table, wide bytes", arch(ArchConfig { byte_window: 0, no_positions: false, ..two }, 3)),
        ("two scales, two word blocks", arch(two, 4)),
        ("three scales", arch(three, 5)),
        ("two scales, adaptive", arch(ArchConfig { cut: Cut::Adaptive, ..two }, 3)),
        ("two scales, random cuts", arch(ArchConfig { cut: Cut::Random, ..two }, 3)),
        ("three scales, adaptive, copier", arch(ArchConfig { cut: Cut::Adaptive, copier: Copier::On, ..three }, 5)),
        ("hippocampus", arch(hippo(none), 2)),
        ("hippocampus, copier, adaptive scales", arch(ArchConfig { copier: Copier::On, cut: Cut::Adaptive, ..hippo(two) }, 3)),
        ("two scales, copier, liquid", arch(ArchConfig { copier: Copier::On, liquid_parallel: 0b1111, ..two }, 4)),
        ("three scales, copier, some liquid", arch(ArchConfig { copier: Copier::On, liquid_parallel: 0b10101, ..three }, 5)),
    ].into_iter().chain(bank_cases()).collect()
}

/// Without `BANK`: say that the bank cases were skipped, and fail when
/// `IARA_REQUIRE_BANK=1` (a suite that must test the bank cannot pass without it).
fn no_bank<T>() -> Vec<T> {
    assert!(std::env::var("IARA_REQUIRE_BANK").map_or(true, |v| v != "1"), "IARA_REQUIRE_BANK=1 but BANK is not set");
    println!("SKIP bank cases: BANK is not set");
    Vec::new()
}

/// Copier over the byte bank, when `BANK` names a container (`byte_memory build`).
fn bank_cases() -> Vec<(&'static str, BrasaConfig)> {
    let Ok(path) = std::env::var("BANK") else { return no_bank() };
    iara_brasa::bank_mix::set_bank(std::path::Path::new(&path), 4).expect("bank");
    let none = ArchConfig::default();
    vec![
        ("bank residual", arch(ArchConfig { copier: Copier::Bank, bank_alpha_milli: 1000, ..none }, 2)),
        ("bank residual, alpha 0.3, lagged control", arch(ArchConfig { copier: Copier::BankShifted, bank_alpha_milli: 300, bank_lag: 64, ..none }, 2)),
        ("bank residual, liquid", arch(ArchConfig { copier: Copier::Bank, bank_alpha_milli: 1000, liquid_parallel: 0b11, ..none }, 2)),
        ("bank mix", arch(ArchConfig { copier: Copier::BankMix, ..none }, 2)),
    ]
}

/// A small hippocampus that writes every new passage.
fn hippo(a: ArchConfig) -> ArchConfig { ArchConfig { hippo: Hippo::Stress, hippo_entries: 4096, hippo_stress: -100_000, ..a } }

/// Address tables by words between pins and the count memory. Full trust: with trust by evidence a row
/// is read only after its address was met, and every pass changes that (tests/gpu_memory.rs covers it).
fn memories() -> MemoryConfig {
    MemoryConfig { keys: KeyKind::Words, counts: true,
        table_lr_mult: 10.0, gate_init: 0.7, alpha_init: 0.3, ..Default::default() }
}

/// The pieces together with the memories of `memory.rs`, as in the recipes of the joint battery.
fn together() -> Vec<(&'static str, BrasaConfig, Option<MemoryConfig>)> {
    let none = ArchConfig::default();
    let two = ArchConfig { coarse: 1, in_blocks: 1, out_blocks: 1, byte_window: 64, no_positions: true, ..none };
    let joint = ArchConfig { cut: Cut::Adaptive, liquid_parallel: 0b111, ..two };
    let mut v = vec![
        ("memories, liquid", arch(ArchConfig { liquid_parallel: 0b11, no_positions: true, ..none }, 2), Some(memories())),
        ("two scales, adaptive, liquid, memories", arch(joint, 3), Some(memories())),
        ("two scales, adaptive, liquid, hippocampus, memories", arch(hippo(joint), 3), Some(memories())),
    ];
    // The bank copier with every other piece it may run with (the WSD + bank recipe used at larger sizes).
    if let Ok(path) = std::env::var("BANK") {
        iara_brasa::bank_mix::set_bank(std::path::Path::new(&path), 4).expect("bank");
        v.push(("bank residual, two scales, adaptive, liquid, memories",
            arch(ArchConfig { copier: Copier::Bank, bank_alpha_milli: 1000, ..joint }, 3), Some(memories())));
    } else {
        no_bank::<()>();
    }
    v
}

/// Every case of [`cases`] and of [`together`].
fn all_cases() -> Vec<(&'static str, BrasaConfig, Option<MemoryConfig>)> {
    cases().into_iter().map(|(n, c)| (n, c, None)).chain(together()).collect()
}

/// Entries of the very text that is read afterwards, and of another one.
fn fill_from(m: &mut BrasaModel, bytes: &[u8], dev: GpuPtr, b: usize, t: usize, gpu: &mut GpuContext) {
    if m.hippo_mut().is_none() { return; }
    train(m, &text(b * (t + 1), 123), dev, b, t, gpu);
    train(m, bytes, dev, b, t, gpu);
    train(m, bytes, dev, b, t, gpu);
}

/// Text with many repeated words and phrases of irregular length.
fn text(n: usize, seed: u64) -> Vec<u8> {
    let words = ["casa ", "gato, ", "o ", "menina ", "foi. ", "correr\n", "paralelepipedoscopio ", "1, 2, ", "a\u{e7}\u{e3}o "];
    let mut rng = SimpleRng::new(seed);
    let mut out = Vec::new();
    while out.len() < n { out.extend_from_slice(words[(rng.next_u64() >> 33) as usize % words.len()].as_bytes()); }
    out.truncate(n);
    out
}

fn uniform(rng: &mut SimpleRng, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32)
}

fn io(dev: GpuPtr, b: usize, t: usize) -> BatchInput {
    BatchInput { input: dev, target: GpuPtr((dev.0 as usize + 1) as *mut c_void), stride: t + 1, batch: b, seq_len: t }
}

/// A model whose new weights are away from their special initial values.
fn model(cfg: &BrasaConfig, gpu: &mut GpuContext) -> BrasaModel { model_with(cfg, None, gpu) }

/// The same with memories: random table rows and coefficient, counts of another text, frozen.
fn model_with(cfg: &BrasaConfig, memory: Option<MemoryConfig>, gpu: &mut GpuContext) -> BrasaModel {
    let mut m = model_plain(cfg, memory, gpu);
    if memory.is_none() { return m; }
    let mut rng = SimpleRng::new(41);
    let tab = m.memory.as_ref().unwrap().tables.as_ref().unwrap().table.ptr();
    let n = (iara_brasa::memory::KEYS << iara_brasa::memory::LOG2_ROWS) * iara_brasa::memory::ROW_DIM;
    let w: Vec<f32> = (0..n).map(|_| uniform(&mut rng, -0.5, 0.5)).collect();
    unsafe { gpu.copy_h2d(&w, GpuPtr(tab as *mut c_void)).unwrap(); }
    let alpha = m.memory.as_ref().unwrap().counts.as_ref().unwrap().alpha_w.weight().ptr();
    let w: Vec<f32> = (0..32).map(|_| uniform(&mut rng, -0.1, 0.1)).collect();
    unsafe { gpu.copy_h2d(&w, GpuPtr(alpha as *mut c_void)).unwrap(); }
    let file = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("brasa-arch-counts-{}.bin", std::process::id()));
    std::fs::write(&file, text(200 * (cfg.max_seq_len + 1), 31)).unwrap();
    m.build_counts(&file, 4, gpu).unwrap();
    std::fs::remove_file(&file).unwrap();
    m
}

fn model_plain(cfg: &BrasaConfig, memory: Option<MemoryConfig>, gpu: &mut GpuContext) -> BrasaModel {
    let mut m = BrasaModel::with_memory(cfg.clone(), memory.unwrap_or_default());
    m.init_weights(7, gpu);
    m.init_rope_cache(10000.0, gpu);
    m.init_adam(gpu);
    let mut rng = SimpleRng::new(99);
    for p in m.params_mut() {
        let name = p.name().to_string();
        if !(name.contains("parallel.gain") || name.contains("parallel.bias") || name.contains("scale.") && name.ends_with("norm") || name.contains("copy.gate") || name.contains("hippo.gate")) { continue; }
        let mut w: Vec<f32> = p.weight().to_host_f32().unwrap().iter().map(|x| x + uniform(&mut rng, -0.2, 0.2)).collect();
        // A gate that is neither shut nor open.
        if name.contains("copy.gate") { *w.last_mut().unwrap() = -0.5; }
        if name.contains("hippo.gate") { (w[64], w[66]) = (-0.5, 0.4); }
        unsafe { gpu.copy_h2d(&w, GpuPtr(p.weight().ptr() as *mut c_void)).unwrap(); }
    }
    m
}

/// Tables of `b` windows as the trainer prepares them.
fn records(m: &BrasaModel, bytes: &[u8], b: usize, t: usize) -> Vec<u16> {
    let mut out = vec![0u16; b * m.side_len(t)];
    let mut f = Finder::with_table(t, m.arch.as_ref().and_then(|a| a.surprise.clone()));
    f.held_out = m.arch.as_ref().and_then(|a| a.held_out.clone());
    fill(&m.config.arch, bytes, t + 1, b, t, &mut f, &mut out);
    out
}

/// Training forward and backward of one step; losses per sample, gradients.
fn train(m: &mut BrasaModel, bytes: &[u8], dev: GpuPtr, b: usize, t: usize, gpu: &mut GpuContext) -> (Vec<f32>, Vec<(String, Vec<f32>)>) {
    m.ensure_batch(b, t, 1, gpu);
    unsafe { gpu.copy_h2d_bytes(bytes, dev).unwrap(); }
    m.begin_window(&[StepCtl::default()], None, None, gpu);
    if m.side_len(t) > 0 { let r = records(m, bytes, b, t); m.upload_side(0, &r, gpu).unwrap(); }
    m.forward_batch(&io(dev, b, t), &StressArgs::OFF, gpu);
    m.backward_batch(false, gpu);
    (m.sample_losses(b), m.params().iter().map(|p| (p.name().to_string(), p.grad().to_host_f32().unwrap())).collect())
}

/// Directional check of every parameter: along its gradient, along the gradient
/// with a part of its signs turned, along a random direction over all
/// coordinates, and over those whose gradient is exactly zero.
#[test]
fn gradients_match_finite_differences() {
    let mut gpu = ctx();
    let only = std::env::var("CASE").unwrap_or_default();
    for (name, cfg, memory) in all_cases().into_iter().filter(|c| c.0.contains(&only)) {
        for (b, t, recompute) in [(3usize, 64usize, false), (2, 100, true)] {
            let bytes = text(b * (t + 1), 5);
            let dev = gpu.alloc_bytes(bytes.len()).unwrap();
            let mut m = model_with(&cfg, memory, &mut gpu);
            m.set_recompute_blocks(recompute);
            fill_from(&mut m, &bytes, dev, b, t, &mut gpu);
            // The lookup is a constant of the backward: keep it fixed for the differences too.
            m.upload_windows(&bytes, dev, t + 1, b, t, &mut gpu).unwrap();
            m.forward_eval(&io(dev, b, t), &mut gpu);
            if let Some(h) = m.hippo_mut() { h.hold_lookup = true; }
            // Table gradients add up until an optimizer step: keep only those of the step below.
            let before = m.memory.as_ref().filter(|x| x.tables.is_some()).map(|x| x.debug_table_grad());
            let (_, mut grads) = train(&mut m, &bytes, dev, b, t, &mut gpu);
            m.upload_windows(&bytes, dev, t + 1, b, t, &mut gpu).unwrap();
            let mut ptrs: Vec<(GpuPtr, Vec<f32>)> = m.params().iter().map(|p| (GpuPtr(p.weight().ptr() as *mut c_void), p.weight().to_host_f32().unwrap())).collect();
            // The address tables live outside the parameter list.
            if let Some(t) = m.memory.as_ref().and_then(|x| x.tables.as_ref()) {
                let mut g = m.memory.as_ref().unwrap().debug_table_grad();
                for (x, y) in g.iter_mut().zip(before.as_deref().unwrap_or(&[])) { *x -= y; }
                grads.push(("brasa.mem.table".into(), g));
                ptrs.push((GpuPtr(t.table.ptr() as *mut c_void), t.table.to_host_f32().unwrap()));
            }
            let target = io(dev, b, t).target;
            let mut rng = SimpleRng::new(1);
            let mut bad = Vec::new();
            let mut worst = (0.0f64, String::new());
            for ((pname, g), (ptr, w)) in grads.iter().zip(&ptrs) {
                let norm = g.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
                // The residual bank copier has no trained parameter: its unused gate gets no gradient.
                if cfg.arch.copier.is_residual() && pname.contains("copy.gate") { assert_eq!(norm, 0.0); continue; }
                assert!(norm.is_finite() && norm > 0.0, "{name}: {pname} has gradient norm {norm}");
                let zeros = g.iter().filter(|x| **x == 0.0).count();
                for kind in 0..4 {
                    if kind == 3 && zeros == 0 { continue; }
                    let dir: Vec<f32> = g.iter().map(|x| {
                        let u = uniform(&mut rng, -1.0, 1.0);
                        match kind {
                            0 => x / norm as f32,
                            1 => x / norm as f32 * if u < -0.4 { -1.0 } else { 1.0 },
                            2 => u.signum() / (g.len() as f32).sqrt(),
                            _ => if *x == 0.0 { u.signum() / (zeros as f32).sqrt() } else { 0.0 },
                        }
                    }).collect();
                    let want: f64 = g.iter().zip(&dir).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let mut best = f64::INFINITY;
                    for eps in [3e-2f32, 1e-1, 1e-2, 3e-1] {
                        let mut at = |s: f32| {
                            let v: Vec<f32> = w.iter().zip(&dir).map(|(w, d)| w + s * d).collect();
                            unsafe { gpu.copy_h2d(&v, *ptr).unwrap(); }
                            m.eval_batches(dev, target, t + 1, t, b, b, &mut gpu) as f64
                        };
                        let fd = (at(eps) - at(-eps)) / (2.0 * eps as f64);
                        at(0.0);
                        // A random direction sees 1 / sqrt(n) of the gradient; 3e-5 is the noise of the f32 loss.
                        let size = if kind < 2 { norm } else { norm / (g.len() as f64).sqrt() * 10.0 + 1e-3 };
                        best = best.min((fd - want).abs() / size.max(1e-4));
                        if best < 1e-2 { break; }
                    }
                    if best > worst.0 { worst = (best, pname.clone()); }
                    if best > 2e-2 { bad.push(format!("{pname} {best:.2e} (|g| {norm:.2e})")); }
                }
            }
            println!("{name} | B={b} T={t} recompute={recompute} | {} parameters | worst {} {:.1e}", grads.len(), worst.1, worst.0);
            assert!(bad.is_empty(), "{name}: {bad:?}");
            m.forget_windows(dev, &mut gpu);
            unsafe { gpu.free(dev).unwrap(); }
        }
    }
}

fn logits(m: &mut BrasaModel, bytes: &[u8], dev: GpuPtr, b: usize, t: usize, gpu: &mut GpuContext) -> Vec<Vec<f32>> {
    m.upload_windows(bytes, dev, t + 1, b, t, gpu).unwrap();
    m.forward_eval(&io(dev, b, t), gpu);
    (0..b * t).map(|n| { let mut r = vec![0.0; 256]; m.logits_row(n, &mut r, gpu); r }).collect()
}

/// Changing bytes after `k` (one of them, or all) leaves the logits up to `k`
/// bit-identical. Word and phrase ends are among the changed bytes.
#[test]
fn no_look_ahead() {
    let mut gpu = ctx();
    let (b, t) = (2usize, 192usize);
    let bytes = text(b * (t + 1), 11);
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    for (name, cfg, memory) in all_cases() {
        let mut m = model_with(&cfg, memory, &mut gpu);
        fill_from(&mut m, &bytes, dev, b, t, &mut gpu);
        let before = logits(&mut m, &bytes, dev, b, t, &mut gpu);
        let mut later = 0;
        for k in [0usize, 1, 5, 6, 7, 31, 32, 63, 64, 65, 90, 127, 128, 150, 190] {
            for (all, new) in [(false, b' '), (false, b'x'), (false, b'.'), (true, 0)] {
                let mut other = bytes.clone();
                for s in 0..b {
                    let w = &mut other[s * (t + 1)..(s + 1) * (t + 1)];
                    if all { for x in &mut w[k + 1..] { *x ^= 0x15; } } else { w[k + 1] = new; }
                }
                let got = logits(&mut m, &other, dev, b, t, &mut gpu);
                for s in 0..b {
                    for i in 0..=k { assert!(got[s * t + i] == before[s * t + i], "{name}: bytes after {k} changed, logits of position {i} moved"); }
                    later += (k + 1..t).filter(|i| got[s * t + i] != before[s * t + i]).count();
                }
            }
        }
        println!("{name}: no look-ahead ({later} later rows moved)");
        assert!(later > 1000);
        m.forget_windows(dev, &mut gpu);
    }
}

/// The same windows cost the same in training, in evaluation and in generation,
/// and an upper level really reaches the bytes behind the byte window.
#[test]
fn evaluation_and_generation_equal_training() {
    let mut gpu = ctx();
    let (b, t) = (3usize, 192usize);
    let bytes = text(b * (t + 1), 3);
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    for (name, cfg) in cases() {
        let mut m = model(&cfg, &mut gpu);
        fill_from(&mut m, &bytes, dev, b, t, &mut gpu);
        let all = logits(&mut m, &bytes, dev, b, t, &mut gpu);
        let (loss, rows) = (m.sample_losses(b), m.row_losses(b * t));
        let mut worst = 0.0f64;
        let mut generator = Generator::new(&mut m, &mut gpu);
        for s in 0..b {
            for n in [1usize, 2, 17, 64, 127, 128, 129, 191, 192] {
                let w = &bytes[s * (t + 1)..];
                let l = generator.next_logits(&mut m, &w[..n], &mut gpu);
                let top = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let z = l.iter().map(|&x| (x as f64 - top).exp()).sum::<f64>().ln() + top;
                worst = worst.max((z - l[w[n] as usize] as f64 - rows[s * t + n - 1] as f64).abs());
                let same = l.iter().zip(&all[s * t + n - 1]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(same < 2e-4, "{name}: generation logits differ by {same} at {n}");
            }
        }
        generator.free(&mut m, &mut gpu);
        // Last: a training step writes to the hippocampus once it has answered.
        assert!(train(&mut m, &bytes, dev, b, t, &mut gpu).0 == loss, "{name}: evaluation differs from training");
        assert!(m.row_losses(b * t) == rows, "{name}: rows differ");
        println!("{name}: loss {:.4}, generation against training {worst:.1e} nats", loss[0] / t as f32);
        assert!(worst < 1e-4, "{name}: {worst}");
        m.forget_windows(dev, &mut gpu);
    }
}

/// Every step of a window reads its own tables, also with a smaller last batch.
#[test]
fn steps_of_a_window_read_their_own_tables() {
    let mut gpu = ctx();
    let (b, t) = (2usize, 64usize);
    let (_, cfg) = cases().pop().unwrap();
    let bytes = text(3 * b * (t + 1), 21);
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    let mut m = model(&cfg, &mut gpu);
    m.ensure_batch(b, t, 3, &mut gpu);
    unsafe { gpu.copy_h2d_bytes(&bytes, dev).unwrap(); }
    for n in [b, 1] {
        let ctl: Vec<StepCtl> = (0..3).map(|i| StepCtl { sample0: i * n, ..StepCtl::default() }).collect();
        m.begin_window(&ctl, None, None, &mut gpu);
        for i in 0..3 { let r = records(&m, &bytes[i * n * (t + 1)..], n, t); m.upload_side(i, &r, &mut gpu).unwrap(); }
        let mut got = Vec::new();
        for _ in 0..3 {
            m.forward_batch(&io(dev, n, t), &StressArgs::OFF, &mut gpu);
            got.extend(m.sample_losses(n));
            m.backward_batch(false, &mut gpu);
            m.optimizer_step_batch(0.9, 0.999, 1e-8, 0.0, &mut gpu);   // learning rate 0: moves to the next step
        }
        let d2 = gpu.alloc_bytes(bytes.len()).unwrap();
        m.upload_windows(&bytes, d2, t + 1, 3 * n, t, &mut gpu).unwrap();
        for i in 0..3 {
            let mut x = io(GpuPtr((d2.0 as usize + i * n * (t + 1)) as *mut c_void), n, t);
            x.target = GpuPtr((x.input.0 as usize + 1) as *mut c_void);
            m.forward_eval(&x, &mut gpu);
            assert_eq!(m.sample_losses(n), got[i * n..(i + 1) * n], "step {i}, batch {n}");
        }
        m.forget_windows(d2, &mut gpu);
        unsafe { gpu.free(d2).unwrap(); }
    }
}

/// 16-bit products against F32 ones. On CDNA3 the bf16 runs use the matrix-core attention.
#[test]
fn sixteen_bit_gradients_agree_with_f32() {
    let mut gpu = ctx();
    let (b, t) = (2usize, 512usize);
    let bytes = text(b * (t + 1), 8);
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    let two = ArchConfig { coarse: 1, in_blocks: 1, out_blocks: 1, byte_window: 128, no_positions: true, ..ArchConfig::default() };
    let mut list = vec![
        ("copier", ArchConfig { copier: Copier::On, ..ArchConfig::default() }, None),
        ("liquid", ArchConfig { liquid_parallel: 0b111, ..ArchConfig::default() }, None),
        ("two scales", two, None),
        ("all", ArchConfig { copier: Copier::On, liquid_parallel: 0b111, ..two }, None),
        ("three scales", ArchConfig { coarse: 2, phrase_blocks: 1, ..two }, None),
        // The table projection takes a product slot before those of the pieces.
        ("liquid, memories", ArchConfig { liquid_parallel: 0b111, no_positions: true, ..ArchConfig::default() }, Some(memories())),
        ("two scales, adaptive, liquid, memories", ArchConfig { cut: Cut::Adaptive, liquid_parallel: 0b111, ..two }, Some(memories())),
    ];
    // The bank residual in fp16 and bf16 (bf16 is the MI300X format of the rented runs).
    if let Ok(path) = std::env::var("BANK") {
        iara_brasa::bank_mix::set_bank(std::path::Path::new(&path), 4).expect("bank");
        list.push(("bank residual, liquid", ArchConfig { copier: Copier::Bank, bank_alpha_milli: 1000, liquid_parallel: 0b111, ..ArchConfig::default() }, None));
    } else {
        no_bank::<()>();
    }
    for (name, a, memory) in list {
        let cfg = BrasaConfig { d_model: 128, n_heads: 2, n_kv_heads: 2, d_ff: 256, max_seq_len: t, liquid_channels: 64, ..arch(a, 3 + 2 * (a.coarse > 1) as usize) };
        let mut m = model_with(&cfg, memory, &mut gpu);
        let (l0, g0) = train(&mut m, &bytes, dev, b, t, &mut gpu);
        for (prec, planned) in [(Precision::Fp16, false), (Precision::Fp16, true), (Precision::Bf16, true)] {
            m.precision = prec;
            m.gemm_plan = if !planned { GemmPlan::default() } else {
                GemmPlan::parse(&m.gemm_work(b, t).iter().flat_map(|(n, s)| s.iter().map(move |s|
                    format!("{}/{} {n} {} {} 2 4 8\n", iara_kernels::GPU_ARCH, prec.name(), s.0, s.1))).collect::<String>()).unwrap()
            };
            m.ensure_batch(b, t, 1, &mut gpu);
            m.set_loss_scale(4096.0);
            let (l1, g1) = train(&mut m, &bytes, dev, b, t, &mut gpu);
            let dl = l0.iter().zip(&l1).map(|(x, y)| ((x - y) / x).abs()).fold(0.0, f32::max);
            let err = |x: &[f32], y: &[f32]| {
                let (d, n) = x.iter().zip(y).fold((0.0f64, 0.0f64), |s, (p, q)| (s.0 + (*p as f64 / 4096.0 - *q as f64).powi(2), s.1 + (*q as f64).powi(2)));
                (d / n).sqrt()
            };
            let mut each: Vec<(f64, &str)> = g1.iter().zip(&g0).map(|(x, y)| (err(&x.1, &y.1), x.0.as_str())).collect();
            each.sort_by(|a, b| b.0.total_cmp(&a.0));
            println!("{name} {} planned={planned}: loss {dl:.1e}, gradients median {:.1e}, worst {:.1e} {}", prec.name(), each[each.len() / 2].0, each[0].0, each[0].1);
            let tol = if prec == Precision::Bf16 { 0.15 } else { 4e-2 };
            assert!(dl < 5e-3 && each[0].0 < tol, "{name} {}", prec.name());
        }
        m.precision = Precision::F32;
    }
}

fn hippo_model(a: ArchConfig, prec: Precision, gpu: &mut GpuContext) -> BrasaModel {
    let mut m = model(&arch(a, 2), gpu);
    m.precision = prec;
    m
}

fn counters(m: &mut BrasaModel, gpu: &mut GpuContext) -> HippoCounters { m.hippo_mut().unwrap().counters(gpu) }

/// A passage is held once: meeting it again raises its count. Full memories drop the
/// oldest entries. Readers never write.
#[test]
fn hippocampus_holds_every_passage_once() {
    let mut gpu = ctx();
    let (b, t) = (4usize, 192usize);
    let bytes = text(b * (t + 1), 31);
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    for prec in [Precision::F32, Precision::Fp16, Precision::Bf16] {
        let mut m = hippo_model(hippo(ArchConfig::default()), prec, &mut gpu);
        // Distinct passages: the 8 bytes before and after every block end that 16 bytes follow.
        let rec = records(&m, &bytes, b, t);
        let len = m.side_len(t);
        let mut distinct = std::collections::HashSet::new();
        let mut after = std::collections::HashSet::new();
        let mut blocks = 0;
        for s in 0..b {
            let w = &bytes[s * (t + 1)..][..t + 1];
            for &e in rec[s * len + t..][..t / 4].iter().filter(|e| **e != u16::MAX && **e as usize + 16 <= t) {
                let e = e as usize;
                blocks += 1;
                let head: Vec<u16> = (0..8).map(|q| if e + q >= 7 { w[e + q - 7] as u16 } else { 256 }).collect();
                distinct.insert((head, w[e + 1..e + 9].to_vec()));
                after.insert(w[e + 1..e + 17].to_vec());
            }
        }
        train(&mut m, &bytes, dev, b, t, &mut gpu);
        let c = counters(&mut m, &mut gpu);
        assert_eq!(c, HippoCounters { held: distinct.len(), written: distinct.len(), known: 0, last: distinct.len(), blocks, dropped: 0 }, "{}", prec.name());
        let mut met = 0;
        for i in 0..c.held {
            let (v, n) = m.hippo_mut().unwrap().entry(i, &mut gpu);
            assert!(after.contains(&v.to_vec()) && n == 1, "entry {i}: {v:?} x {n}");
        }
        // The weights did not change: every passage is recognised.
        train(&mut m, &bytes, dev, b, t, &mut gpu);
        let d = counters(&mut m, &mut gpu);
        assert_eq!((d.held, d.known, d.last), (c.held, blocks, 0), "{}", prec.name());
        for i in 0..d.held { met += m.hippo_mut().unwrap().entry(i, &mut gpu).1 as usize; }
        assert_eq!(met, d.held + blocks);
        // Reading, validation and generation leave it as it is.
        m.upload_windows(&bytes, dev, t + 1, b, t, &mut gpu).unwrap();
        m.eval_batches(dev, io(dev, b, t).target, t + 1, t, b, b, &mut gpu);
        let mut g = Generator::new(&mut m, &mut gpu);
        g.next_logits(&mut m, &bytes[..50], &mut gpu);
        g.free(&mut m, &mut gpu);
        assert_eq!(counters(&mut m, &mut gpu), d);
        m.forget_windows(dev, &mut gpu);
        println!("{}: {blocks} blocks, {} distinct passages, held once", prec.name(), c.held);
    }
    let mut m = hippo_model(ArchConfig { hippo_entries: 50, ..hippo(ArchConfig::default()) }, Precision::F32, &mut gpu);
    for s in 0..4 { train(&mut m, &text(b * (t + 1), 200 + s), dev, b, t, &mut gpu); }
    let c = counters(&mut m, &mut gpu);
    assert!(c.held == 50 && c.last <= 50 && c.written > 50, "{c:?}");
}

/// Stress writes what surprised most; the random control writes as many, others.
#[test]
fn hippocampus_controls() {
    let mut gpu = ctx();
    let (b, t) = (4usize, 192usize);
    let train_text = text(4 * b * (t + 1), 41);
    let held = text(6 * (t + 1), 42);
    let dev = gpu.alloc_bytes(held.len()).unwrap();
    let none = HeldOut::new(&[]);
    let cfg = |mode| ArchConfig { hippo: mode, hippo_stress: 700, ..hippo(ArchConfig::default()) };
    let loss = |m: &mut BrasaModel, gpu: &mut GpuContext| -> f32 {
        m.upload_windows(&held, dev, t + 1, 6, t, gpu).unwrap();
        m.eval_batches(dev, io(dev, 6, t).target, t + 1, t, 6, 6, gpu)
    };
    let mut m = hippo_model(cfg(Hippo::Stress), Precision::F32, &mut gpu);
    let empty = loss(&mut m, &mut gpu);
    // An empty memory gives the model without one.
    let mut plain = model(&arch(ArchConfig { no_positions: false, copier: Copier::Off, liquid_parallel: 0, ..ArchConfig::default() }, 2), &mut gpu);
    let base = loss(&mut plain, &mut gpu);
    assert!((empty - base).abs() < 1e-5 * base, "{empty} against {base}");
    let (writes, skipped) = m.fill_memory(&train_text, &none, b, None, &mut gpu).unwrap();
    let full = loss(&mut m, &mut gpu);
    let c = counters(&mut m, &mut gpu);
    assert!(skipped == 0 && writes.len() == 4 && writes[0] > 0 && c.written < c.blocks / 2, "{writes:?} {c:?}");
    m.hippo_mut().unwrap().shuffled = true;
    let shuffled = loss(&mut m, &mut gpu);
    let mut r = hippo_model(cfg(Hippo::Random), Precision::F32, &mut gpu);
    let (w2, _) = r.fill_memory(&train_text, &none, b, Some(&writes), &mut gpu).unwrap();
    let random = loss(&mut r, &mut gpu);
    assert_eq!(writes, w2, "the random control wrote another number");
    println!("untrained gate: empty {empty:.4}, filled {full:.4}, shuffled {shuffled:.4}, random writes {random:.4} | writes {writes:?}");
    assert!(full != empty && shuffled != full && random != full);
    // Its own choice writes as many as stress would pick from the same batch.
    let one = &train_text[..b * (t + 1)];
    let mut a = hippo_model(cfg(Hippo::Stress), Precision::F32, &mut gpu);
    let mut z = hippo_model(cfg(Hippo::Random), Precision::F32, &mut gpu);
    train(&mut a, one, dev, b, t, &mut gpu);
    train(&mut z, one, dev, b, t, &mut gpu);
    assert_eq!(counters(&mut a, &mut gpu).last, counters(&mut z, &mut gpu).last);
    // Windows that share a passage with held-out text stay out.
    let known = HeldOut::new(&[&train_text[10..90]]);
    let (w, skipped) = m.fill_memory(&train_text, &known, b, None, &mut gpu).unwrap();
    assert!(skipped >= 1 && w.len() == 3, "{skipped} skipped, {} batches", w.len());
    // The same holds for the writes of a training step: window 1 is barred, the others are not.
    let mut a = hippo_model(hippo(ArchConfig::default()), Precision::F32, &mut gpu);
    train(&mut a, one, dev, b, t, &mut gpu);
    let all = counters(&mut a, &mut gpu).blocks;
    let mut z = hippo_model(hippo(ArchConfig::default()), Precision::F32, &mut gpu);
    // The last 64 bytes of the window, its final target included.
    z.arch.as_mut().unwrap().held_out = Some(std::sync::Arc::new(HeldOut::new(&[&one[2 * (t + 1) - 64..2 * (t + 1)]])));
    train(&mut z, one, dev, b, t, &mut gpu);
    let rec = records(&z, one, b, t);
    let mine = rec[z.side_len(t) + t..][..t / 4].iter().filter(|e| **e != u16::MAX && **e as usize + 16 <= t).count();
    assert_eq!(counters(&mut z, &mut gpu).blocks + mine, all, "the barred window was written");
    // Writing from the text being read helps later windows only, and leaves nothing.
    m.hippo_mut().unwrap().shuffled = false;
    let twice = [&held[..2 * (t + 1)], &held[..2 * (t + 1)]].concat();
    let rows = m.read_and_write(&twice, &mut gpu).unwrap();
    let part = |k: usize| rows[k * t..(k + 1) * t].iter().sum::<f32>() / t as f32;
    plain.upload_windows(&held, dev, t + 1, 6, t, &mut gpu).unwrap();
    plain.forward_eval(&io(dev, 6, t), &mut gpu);
    assert!((part(0) - plain.sample_losses(1)[0] / t as f32).abs() < 1e-4, "the first window saw a memory");
    assert!(part(2) < part(0) && part(3) < part(1), "{} {} {} {}", part(0), part(1), part(2), part(3));
    assert_eq!(counters(&mut m, &mut gpu), HippoCounters::default());
}

/// A sentence that closes exactly at byte `k`: whatever follows moves nothing up to `k`,
/// and whatever happens at `k` moves nothing before it. The same check must notice tables
/// that show the sentence to the words one step too early.
#[test]
fn sentences_do_not_leak_at_their_last_byte() {
    let mut gpu = ctx();
    let (b, t) = (2usize, 256usize);
    let dev = gpu.alloc_bytes(b * (t + 1)).unwrap();
    let mut checked = 0;
    for (name, cfg) in cases().into_iter().filter(|c| c.1.arch.coarse == 2) {
        let cfg = BrasaConfig { max_seq_len: t, ..cfg };
        let mut m = model(&cfg, &mut gpu);
        let lay = Layout::new(&cfg.arch, t);
        let ((_, e0), (c1, e1)) = (lay.level(0), lay.level(1));
        for seed in [61, 62] {
            let bytes = text(b * (t + 1), seed);
            // (window, last byte, last word) of every sentence.
            let ends = |rec: &[u16]| -> Vec<(usize, usize, usize)> {
                (0..b).flat_map(|s| {
                    let r = &rec[s * lay.len()..][..lay.len()];
                    r[e1..e1 + t / 32].iter().filter(|w| **w != NO_BLOCK).map(|w| (s, r[e0 + *w as usize] as usize, *w as usize)).collect::<Vec<_>>()
                }).collect()
            };
            let rec = records(&m, &bytes, b, t);
            let all = ends(&rec);
            if cfg.arch.cut == Cut::Fixed {
                for (s, k, _) in &all { assert!(b".!?\n".contains(&bytes[s * (t + 1) + k]), "{name}: a sentence ends in byte {k}"); }
            }
            let before = logits(&mut m, &bytes, dev, b, t, &mut gpu);
            for &(s, k, _) in &all {
                for (at, new) in [(k + 1, b'x'), (k + 1, b'.'), (k + 1, b' '), (k, b'x'), (k, b','), (k, b' ')] {
                    let mut other = bytes.clone();
                    other[s * (t + 1) + at] = new;
                    let got = logits(&mut m, &other, dev, b, t, &mut gpu);
                    for i in 0..at { assert!(got[s * t + i] == before[s * t + i], "{name}: byte {at} changed, logits of position {i} moved"); }
                    checked += 1;
                }
            }
            // Tables that leak on purpose.
            let mut rows = |x: &[u8], early: bool, gpu: &mut GpuContext| {
                let mut r = records(&m, x, b, t);
                if early {
                    for (s, _, w) in ends(&r) { if w > 0 { r[s * lay.len() + c1 + w - 1] += 1; } }
                }
                m.ensure_batch(b, t, 1, gpu);
                unsafe { gpu.copy_h2d_bytes(x, dev).unwrap(); }
                m.begin_window(&[StepCtl::default()], None, None, gpu);
                m.upload_side(0, &r, gpu).unwrap();
                m.forward_batch(&io(dev, b, t), &StressArgs::OFF, gpu);
                m.row_losses(b * t)
            };
            let mut seen = [0usize; 2];
            for early in [false, true] {
                let base = rows(&bytes, early, &mut gpu);
                for &(s, k, _) in all.iter().filter(|e| cfg.arch.cut == Cut::Fixed && e.1 > 2) {
                    // The byte before the stop belongs to the sentence's last word: same cuts, another sentence.
                    let mut other = bytes.clone();
                    let x = &mut other[s * (t + 1) + k - 1];
                    if !x.is_ascii_alphabetic() { continue; }
                    *x = if *x == b'a' { b'e' } else { b'a' };
                    let got = rows(&other, early, &mut gpu);
                    // Row i also depends on its target, byte i + 1.
                    seen[early as usize] += (0..k - 2).filter(|i| got[s * t + i] != base[s * t + i]).count();
                }
            }
            if cfg.arch.cut == Cut::Fixed { assert!(seen[0] == 0 && seen[1] > 0, "{name}: {seen:?} rows moved without and with the leak"); }
            println!("{name}: {} sentences, rows moved by a leak on purpose {}, without it {}", all.len(), seen[1], seen[0]);
        }
    }
    println!("{checked} changes around sentence ends");
    assert!(checked > 60);
}

/// More surprising passages than one step can write: the most surprising ones are kept,
/// wherever they stand in the batch, and the others are counted.
#[test]
fn hippocampus_keeps_the_most_surprising() {
    const LIST: usize = 4096;
    let mut gpu = ctx();
    let (b, t) = (8usize, 4096usize);
    // Irregular words without repeats.
    let mut rng = SimpleRng::new(77);
    let bytes: Vec<u8> = (0..b * (t + 1)).map(|_| { let v = (rng.next_u64() >> 40) as usize % 34; if v < 26 { b'a' + v as u8 } else { b' ' } }).collect();
    let dev = gpu.alloc_bytes(bytes.len()).unwrap();
    let a = ArchConfig { hippo_entries: 1 << 14, ..hippo(ArchConfig::default()) };
    let mut m = model(&BrasaConfig { max_seq_len: t, ..arch(a, 1) }, &mut gpu);
    train(&mut m, &bytes, dev, b, t, &mut gpu);
    let (rows, rec, len) = (m.row_losses(b * t), records(&m, &bytes, b, t), m.side_len(t));
    let mut all: Vec<(f32, [u8; 16])> = Vec::new();
    for s in 0..b {
        for &e in rec[s * len + t..][..t / 4].iter().filter(|e| **e != NO_BLOCK && **e as usize + 16 <= t) {
            let (e, w) = (e as usize, &bytes[s * (t + 1)..][..t + 1]);
            all.push((rows[s * t + e..s * t + e + 16].iter().sum::<f32>() / 16.0, w[e + 1..e + 17].try_into().unwrap()));
        }
    }
    all.sort_by(|x, y| y.0.total_cmp(&x.0));
    let c = counters(&mut m, &mut gpu);
    println!("{} passages, {c:?}", all.len());
    assert!(all.len() > LIST + 500 && c.blocks == all.len() && c.held + c.dropped == all.len() && c.held <= LIST && c.held > LIST - 8, "{c:?}");
    let limit = all[c.held - 1].0 - 1e-5;
    let surprise: std::collections::HashMap<[u8; 16], f32> = all.iter().map(|x| (x.1, x.0)).collect();
    for i in 0..c.held {
        let (v, _) = m.hippo_mut().unwrap().entry(i, &mut gpu);
        assert!(surprise[&v] >= limit, "entry {i} is less surprising than one that was dropped");
    }
}
