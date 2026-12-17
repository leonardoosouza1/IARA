//! Generation from cached state against the forward of the whole window.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_cache -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use iara_brasa::batched::BatchInput;
use iara_brasa::cache::{unsupported, CachedGenerator};
use iara_brasa::config::{ArchConfig, Copier, Cut, Hippo};
use iara_brasa::generate::Generator;
use iara_brasa::model::SimpleRng;
use iara_brasa::precision::Precision;
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::{GpuContext, GpuPtr};

/// Counts the heap allocations of the process.
struct Counting;
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
// SAFETY: forwards to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { ALLOCATIONS.fetch_add(1, Ordering::Relaxed); unsafe { System.alloc(l) } }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { unsafe { System.dealloc(p, l) } }
}
#[global_allocator]
static HEAP: Counting = Counting;

const T: usize = 256;

fn free_vram() -> usize {
    let (mut free, mut total) = (0, 0);
    unsafe { iara_hip::error::hip_check(iara_hip::ffi::hipMemGetInfo(&mut free, &mut total)).unwrap(); }
    free
}

fn ctx() -> GpuContext { GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu") }

fn cases() -> Vec<(&'static str, BrasaConfig)> {
    let base = BrasaConfig {
        d_model: 64, n_layers: 3, n_heads: 4, n_kv_heads: 2, d_ff: 96, max_seq_len: T, byte_embed_dim: 8,
        liquid_channels: 24, liquid_tau: (2, 64), ..BrasaConfig::tiny()
    };
    let none = ArchConfig::default();
    let arch = |a: ArchConfig, n_layers: usize| BrasaConfig { n_layers, arch: a, ..base.clone() };
    let two = ArchConfig { coarse: 1, in_blocks: 1, out_blocks: 1, byte_window: 64, no_positions: true, ..none };
    let three = ArchConfig { coarse: 2, phrase_blocks: 1, ..two };
    let copy = Copier::On;
    vec![
        ("base, position table", base.clone()),
        ("base, rotary only", arch(ArchConfig { no_positions: true, ..none }, 3)),
        // In place the parameter count fixes the channels.
        ("liquid in place", BrasaConfig { liquid_layers: 0b010, liquid_channels: 0, ..base.clone() }),
        ("liquid in place, frozen gates", BrasaConfig { liquid_layers: 0b101, liquid_channels: 0, liquid_frozen: true, ..base.clone() }),
        ("liquid parallel", arch(ArchConfig { liquid_parallel: 0b111, ..none }, 3)),
        ("copier", arch(ArchConfig { copier: copy, ..none }, 3)),
        ("copier, shuffled", arch(ArchConfig { copier: Copier::Shuffled, ..none }, 3)),
        ("two scales", arch(two, 4)),
        ("two scales, position table, wide bytes", arch(ArchConfig { byte_window: 0, no_positions: false, ..two }, 3)),
        ("three scales", arch(three, 5)),
        ("two scales, copier, liquid", arch(ArchConfig { copier: copy, liquid_parallel: 0b1111, ..two }, 4)),
        ("three scales, copier, liquid", arch(ArchConfig { copier: copy, liquid_parallel: 0b11111, ..three }, 5)),
    ]
}

fn model(cfg: &BrasaConfig, gpu: &mut GpuContext) -> BrasaModel {
    let mut m = BrasaModel::new(cfg.clone());
    m.init_weights(11, gpu);
    m.init_rope_cache(10000.0, gpu);
    m
}

/// Words and phrases of irregular length with many repeats.
fn text(n: usize, seed: u64) -> Vec<u8> {
    let words = ["casa ", "gato, ", "o ", "menina ", "foi. ", "correr\n", "paralelepipedoscopio ", "1, 2, ", "a\u{e7}\u{e3}o "];
    let mut rng = SimpleRng::new(seed);
    let mut out = Vec::new();
    while out.len() < n { out.extend_from_slice(words[(rng.next_u64() >> 33) as usize % words.len()].as_bytes()); }
    out.truncate(n);
    out
}

/// Every row of the forward over `context`.
fn full(m: &mut BrasaModel, context: &[u8], dev: GpuPtr, gpu: &mut GpuContext) -> Vec<Vec<f32>> {
    let t = context.len();
    m.upload_windows(context, dev, t, 1, t, gpu).unwrap();
    m.forward_eval(&BatchInput { input: dev, target: dev, stride: t, batch: 1, seq_len: t }, gpu);
    (0..t).map(|i| { let mut r = vec![0.0; 256]; m.logits_row(i, &mut r, gpu); r }).collect()
}

fn gap(got: &[f32], want: &[f32]) -> f64 {
    let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs())) as f64;
    assert!(scale > 0.0 && got.iter().all(|x| x.is_finite()));
    got.iter().zip(want).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max) / scale
}

fn top(x: &[f32]) -> usize { (0..256).fold(0, |b, i| if x[i] > x[b] { i } else { b }) }

/// Rows of one slot since its last window pass, checked when the window ends.
#[derive(Default)]
struct Trail { rows: Vec<(usize, Vec<f32>)>, worst: f64, checked: usize }

impl Trail {
    fn check(&mut self, m: &mut BrasaModel, context: &[u8], dev: GpuPtr, gpu: &mut GpuContext) {
        if self.rows.is_empty() { return; }
        let want = full(m, context, dev, gpu);
        for (n, got) in self.rows.drain(..) { self.worst = self.worst.max(gap(&got, &want[n - 1])); self.checked += 1; }
    }
}

/// Every configuration, 700 bytes of text, three windows.
#[test]
fn every_byte_equals_the_full_forward() {
    let mut gpu = ctx();
    let dev = gpu.alloc_bytes(T).unwrap();
    let bytes = text(740, 5);
    for (name, cfg) in cases() {
        let mut m = model(&cfg, &mut gpu);
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
        let mut trail = Trail::default();
        let mut before = Vec::new();
        for n in 40..=bytes.len() {
            let got = g.next_logits(&mut m, &bytes[..n], &mut gpu).to_vec();
            let context = g.context(0).to_vec();
            assert!(bytes[..n].ends_with(&context));
            if context.len() < before.len() { trail.check(&mut m, &before, dev, &mut gpu); }
            trail.rows.push((context.len(), got));
            before = context;
        }
        trail.check(&mut m, &before, dev, &mut gpu);
        println!("{name}: {} bytes, {} rebuilds, largest relative difference {:.1e}", trail.checked, g.rebuilds(), trail.worst);
        assert!(trail.checked == 701 && g.rebuilds() >= 3 && trail.worst < 1e-4, "{name}");
        m.forget_windows(dev, &mut gpu);
        g.free(&mut m, &mut gpu);
    }
}

/// The check above can fail: one wrong byte in the context moves the logits.
#[test]
fn a_wrong_byte_is_noticed() {
    let mut gpu = ctx();
    let dev = gpu.alloc_bytes(T).unwrap();
    for (name, cfg) in cases() {
        let mut m = model(&cfg, &mut gpu);
        let mut bytes = text(200, 6);
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
        for n in 30..=200 { g.next_logits(&mut m, &bytes[..n], &mut gpu); }
        bytes[197] ^= 1;
        let d = gap(g.logits(0), &full(&mut m, &bytes, dev, &mut gpu)[199]);
        assert!(d > 1e-3, "{name}: {d}");
        m.forget_windows(dev, &mut gpu);
        g.free(&mut m, &mut gpu);
    }
}

/// Greedy text equals that of the sliding generator until the window is full.
#[test]
fn greedy_text_equals_the_whole_window_path() {
    let mut gpu = ctx();
    for (name, cfg) in cases() {
        let mut m = model(&cfg, &mut gpu);
        let prompt = text(30, 9);
        let mut texts = [prompt.clone(), prompt];
        let mut old = Generator::new(&mut m, &mut gpu);
        let mut new = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
        while texts[0].len() < T {
            let a = top(old.next_logits(&mut m, &texts[0], &mut gpu));
            let b = top(new.next_logits(&mut m, &texts[1], &mut gpu));
            texts[0].push(a as u8);
            texts[1].push(b as u8);
            assert_eq!(a, b, "{name}: byte {}", texts[0].len());
        }
        old.free(&mut m, &mut gpu);
        new.free(&mut m, &mut gpu);
    }
}

/// Sequences of different lengths that start, pause and fill their windows at different times.
#[test]
fn sequences_do_not_disturb_each_other() {
    let mut gpu = ctx();
    let dev = gpu.alloc_bytes(T).unwrap();
    for used in [3usize, 6] {
        for (name, cfg) in cases() {
            let mut m = model(&cfg, &mut gpu);
            let mut g = CachedGenerator::new(&mut m, used, &mut gpu).unwrap();
            let texts: Vec<Vec<u8>> = (0..used).map(|s| text(500, 40 + s as u64)).collect();
            let mut read: Vec<usize> = (0..used).map(|s| [5, 250, 77, 1, 256, 130][s]).collect();
            let mut trails: Vec<Trail> = (0..used).map(|_| Trail::default()).collect();
            let mut before: Vec<Vec<u8>> = Vec::new();
            for s in 0..used {
                let l = g.start(&mut m, s, &texts[s][..read[s]], &mut gpu).to_vec();
                trails[s].rows.push((read[s], l));
                before.push(g.context(s).to_vec());
            }
            let mut rng = SimpleRng::new(3);
            for _ in 0..220 {
                let bytes: Vec<Option<u8>> = (0..used).map(|s| (rng.next_f64() < 0.8).then(|| texts[s][read[s]])).collect();
                let kept: Vec<Vec<f32>> = (0..used).map(|s| g.logits(s).to_vec()).collect();
                g.step(&mut m, &bytes, &mut gpu);
                for s in 0..used {
                    if bytes[s].is_none() { assert_eq!(g.logits(s), kept[s], "{name}: slot {s} sat out"); continue; }
                    read[s] += 1;
                    let context = g.context(s).to_vec();
                    if context.len() < before[s].len() { trails[s].check(&mut m, &before[s], dev, &mut gpu); }
                    trails[s].rows.push((context.len(), g.logits(s).to_vec()));
                    before[s] = context;
                }
            }
            for s in 0..used { trails[s].check(&mut m, &before[s], dev, &mut gpu); }
            let worst = trails.iter().map(|t| t.worst).fold(0.0, f64::max);
            println!("{used} sequences, {name}: {} rows, {} rebuilds, {worst:.1e}", trails.iter().map(|t| t.checked).sum::<usize>(), g.rebuilds());
            assert!(worst < 1e-4 && g.rebuilds() >= 1);
            m.forget_windows(dev, &mut gpu);
            g.free(&mut m, &mut gpu);
        }
    }
}

/// A step allocates nothing on the heap, and the buffers of the model stay.
#[test]
fn steps_do_not_allocate() {
    let mut gpu = ctx();
    let bytes = text(200, 8);
    for (name, cfg) in cases() {
        let mut m = model(&cfg, &mut gpu);
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
        let buffers = m.batch_generation();
        // The first steps load their kernels.
        for n in 100..140 { g.next_logits(&mut m, &bytes[..n], &mut gpu); }
        let (heap, vram) = (ALLOCATIONS.load(Ordering::Relaxed), free_vram());
        for n in 140..200 { g.next_logits(&mut m, &bytes[..n], &mut gpu); }
        let heap = ALLOCATIONS.load(Ordering::Relaxed) - heap;
        println!("{name}: {heap} heap allocations in 60 steps");
        assert!(heap == 0 && free_vram() == vram && m.batch_generation() == buffers, "{name}");
        g.free(&mut m, &mut gpu);
    }
}

#[test]
fn other_configurations_are_refused_with_a_reason() {
    let mut gpu = ctx();
    let base = cases().remove(0).1;
    let mut refused = |cfg: BrasaConfig, set: fn(&mut BrasaModel), why: &str| {
        let mut m = BrasaModel::new(cfg);
        set(&mut m);
        let got = CachedGenerator::new(&mut m, 1, &mut gpu).err().expect("refused");
        assert!(got.contains(why) && unsupported(&m) == Some(got.clone()), "{got}");
    };
    refused(BrasaConfig { arch: ArchConfig { hippo: Hippo::Stress, hippo_entries: 64, ..Default::default() }, ..base.clone() }, |_| {}, "hippocampus");
    refused(base.clone(), |m| m.precision = Precision::Fp16, "F32");
    refused(base.clone(), |m| m.set_recompute_blocks(true), "recompute");
    refused(BrasaConfig { n_heads: 16, n_kv_heads: 16, ..base.clone() }, |_| {}, "whole-batch");
    let file = std::env::temp_dir().join(format!("brasa-cache-test-{}.bin", std::process::id()));
    iara_brasa::surprise::SurpriseTable::build(&text(1 << 16, 77), T).save(&file).unwrap();
    let cut = ArchConfig { coarse: 1, in_blocks: 1, out_blocks: 1, cut: Cut::Adaptive, ..Default::default() };
    refused(BrasaConfig { arch: cut, surprise_table: file.to_str().unwrap().into(), ..base }, |_| {}, "boundaries");
}
