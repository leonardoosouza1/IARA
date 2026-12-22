//! Fused step and device pick of the cached generator (`DecodeOptions::fused`,
//! `DecodeOptions::device_pick`) against the separate kernels and the host rule.
//! New kernels: run one test per process (`--test-threads 1 --exact <name>`).
//!
//! The fused step must give the separate kernels' logits bit for bit (same helpers, same
//! order), and those are checked against the whole-window forward in gpu_cache.rs; here the
//! fused logits are also checked against the whole-window forward directly.

#![cfg(feature = "gpu-tests")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use iara_brasa::batched::BatchInput;
use iara_brasa::cache::{fused_unsupported, CachedGenerator, DecodeOptions, Fused, Sampler};
use iara_brasa::config::ArchConfig;
use iara_brasa::generate::{pick_top_k, uniform24};
use iara_brasa::model::SimpleRng;
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::GpuContext;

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

fn ctx() -> GpuContext { GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu") }


/// The configurations of gpu_cache.rs that the fused step accepts (one level, no copier).
fn cases() -> Vec<(&'static str, BrasaConfig)> {
    let base = BrasaConfig {
        d_model: 64, n_layers: 3, n_heads: 4, n_kv_heads: 2, d_ff: 96, max_seq_len: T, byte_embed_dim: 8,
        liquid_channels: 24, liquid_tau: (2, 64), ..BrasaConfig::tiny()
    };
    let none = ArchConfig::default();
    let arch = |a: ArchConfig| BrasaConfig { arch: a, ..base.clone() };
    vec![
        ("base, position table", base.clone()),
        ("base, rotary only", arch(ArchConfig { no_positions: true, ..none })),
        ("liquid in place", BrasaConfig { liquid_layers: 0b010, liquid_channels: 0, ..base.clone() }),
        ("liquid in place, frozen gates", BrasaConfig { liquid_layers: 0b101, liquid_channels: 0, liquid_frozen: true, ..base.clone() }),
        ("liquid parallel", arch(ArchConfig { liquid_parallel: 0b111, ..none })),
        ("wide heads, liquid parallel", BrasaConfig { d_model: 128, n_heads: 2, n_kv_heads: 1, arch: ArchConfig { liquid_parallel: 0b011, ..none }, ..base.clone() }),
        // Head widths 8 and 32 (the others are 16 and 64): the same template, now proven.
        ("heads of 8", BrasaConfig { n_heads: 8, n_kv_heads: 4, ..base.clone() }),
        ("heads of 32, liquid parallel", BrasaConfig { n_heads: 2, n_kv_heads: 1, arch: ArchConfig { liquid_parallel: 0b101, ..none }, ..base.clone() }),
    ]
}

fn model(cfg: &BrasaConfig, gpu: &mut GpuContext) -> BrasaModel {
    let mut m = BrasaModel::new(cfg.clone());
    m.init_weights(11, gpu);
    m.init_rope_cache(10000.0, gpu);
    m
}

fn text(n: usize, seed: u64) -> Vec<u8> {
    let words = ["casa ", "gato, ", "o ", "menina ", "foi. ", "correr\n", "paralelepipedoscopio ", "1, 2, ", "a\u{e7}\u{e3}o "];
    let mut rng = SimpleRng::new(seed);
    let mut out = Vec::new();
    while out.len() < n { out.extend_from_slice(words[(rng.next_u64() >> 33) as usize % words.len()].as_bytes()); }
    out.truncate(n);
    out
}

fn options(half: bool, fused: Fused, pick: bool) -> DecodeOptions {
    DecodeOptions { half_weights: half, fused, device_pick: pick, ..DecodeOptions::default() }
}

/// Logits of every byte of `bytes[40..]` (two rebuilds on the way), and the generator's retries.
fn run_with(m: &mut BrasaModel, o: DecodeOptions, bytes: &[u8], gpu: &mut GpuContext) -> (Vec<Vec<f32>>, u64) {
    let mut g = CachedGenerator::new(m, 1, gpu).unwrap();
    g.set_options(m, o, gpu);
    let rows = (40..=bytes.len()).map(|n| g.next_logits(m, &bytes[..n], gpu).to_vec()).collect();
    let retries = g.fused_retries();
    g.free(m, gpu);
    (rows, retries)
}

fn same_bits(a: &[Vec<f32>], b: &[Vec<f32>]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x.iter().zip(y).any(|(p, q)| p.to_bits() != q.to_bits()))
}

/// Kernel against the host: `bd_pick` gives the byte of `pick_top_k` (greedy, top-k,
/// ties, -0 against +0, large and tiny temperatures), and refuses NaN.
#[test]
fn device_pick_matches_the_host_rule() {
    let mut gpu = ctx();
    let cfg = &cases()[0].1;
    let mut m = model(cfg, &mut gpu);
    let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
    g.set_options(&m, options(false, Fused::Off, true), &mut gpu);
    g.start(&mut m, 0, b"abc", &mut gpu);
    let mut rng = SimpleRng::new(21);
    let (mut equal, mut total, mut greedy_equal, mut greedy) = (0, 0, 0, 0);
    for case in 0..3000u64 {
        let spread = [0.5, 4.0, 20.0][case as usize % 3];
        let mut l: Vec<f32> = (0..256).map(|_| ((rng.next_f64() - 0.5) * spread) as f32).collect();
        if case % 7 == 0 { l[9] = 50.0; l[200] = 50.0; }
        if case % 11 == 0 { l.iter_mut().for_each(|x| *x = -1.0); l[90] = -0.0; l[60] = 0.0; }
        if case % 13 == 0 { l.iter_mut().for_each(|x| *x = (*x * 4.0).round() / 4.0); }
        let k = [1usize, 2, 5, 40, 256][case as usize % 5];
        let temperature = [1.0f32, 0.7, 0.05, 3.0][(case / 5) as usize % 4];
        let s = Sampler { top_k: k, temperature, seed: 77 + case % 3 };
        let want = pick_top_k(&l, k, 1.0 / temperature, uniform24(s.seed, case * 1_000_003)).unwrap();
        let got = g.pick_on_device(&l, &s, case * 1_000_003, &mut gpu).unwrap();
        if k == 1 { greedy += 1; greedy_equal += (got == want) as usize; } else { total += 1; equal += (got == want) as usize; }
    }
    let mut bad = vec![0.0f32; 256];
    bad[5] = f32::NAN;
    assert!(g.pick_on_device(&bad, &Sampler::GREEDY, 0, &mut gpu).is_err(), "NaN must be refused");
    println!("greedy {greedy_equal}/{greedy} equal, sampled {equal}/{total} equal");
    assert_eq!(greedy_equal, greedy);
    // expf on the device and on the host may differ in the last place: allow a few boundary cases.
    assert!(equal * 1000 >= total * 998, "sampled {equal}/{total}");
    g.free(&mut m, &mut gpu);
}

/// Fused per block and per step: the logits of 701 bytes (three windows) equal those of the
/// separate kernels bit for bit, in F32 and with fp16 weights, and the whole-window forward.
#[test]
fn fused_steps_equal_separate_kernels_bit_for_bit() {
    let mut gpu = ctx();
    let bytes = text(740, 5);
    let dev = gpu.alloc_bytes(T).unwrap();
    for (name, cfg) in cases() {
        let mut m = model(&cfg, &mut gpu);
        assert!(fused_unsupported(&m, 1).is_none(), "{name}");
        for half in [false, true] {
            let reference = run_with(&mut m, options(half, Fused::Off, false), &bytes, &mut gpu).0;
            for fused in [Fused::Block, Fused::Step] {
                let (rows, retries) = run_with(&mut m, options(half, fused, false), &bytes, &mut gpu);
                let diff = same_bits(&reference, &rows);
                println!("{name}, half {half}, {fused:?}: {} rows, first different row {diff:?}, retries {retries}", rows.len());
                assert!(diff.is_none(), "{name}, half {half}, {fused:?}");
            }
        }
        // Directly against the whole-window forward, at the end of the text (last window).
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
        g.set_options(&m, options(false, Fused::Step, false), &mut gpu);
        for n in 40..=bytes.len() { g.next_logits(&mut m, &bytes[..n], &mut gpu); }
        let context = g.context(0).to_vec();
        let got = g.logits(0).to_vec();
        let t = context.len();
        m.upload_windows(&context, dev, t, 1, t, &mut gpu).unwrap();
        m.forward_eval(&BatchInput { input: dev, target: dev, stride: t, batch: 1, seq_len: t }, &mut gpu);
        let mut want = vec![0.0f32; 256];
        m.logits_row(t - 1, &mut want, &mut gpu);
        let scale = want.iter().fold(0.0f32, |a, x| a.max(x.abs())) as f64;
        let gap = got.iter().zip(&want).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max) / scale;
        println!("{name}: fused step against the whole window, relative {gap:.1e}");
        assert!(gap < 1e-4, "{name}");
        m.forget_windows(dev, &mut gpu);
        g.free(&mut m, &mut gpu);
    }
}

/// `generate` with the byte picked on the device writes the same text as the host pick,
/// over 600 bytes = more than two windows of 256 (so every comparison runs past at least
/// two window rebuilds), for every launch mode:
/// - greedy: every mode equal byte for byte;
/// - sampled: the host-pick modes equal each other byte for byte, and the device-pick modes
///   (which share the device `expf`) equal each other byte for byte; host against device
///   is reported (they may part at a float-rounding boundary of the draw).
/// No mode allocates on the heap in the counted run, which crosses rebuilds, and the
/// model's batch buffers stay where they were.
#[test]
fn device_generation_equals_host_generation() {
    let mut gpu = ctx();
    let prompt = text(60, 9);
    let n = 600;
    for (name, cfg) in cases() {
        let mut m = model(&cfg, &mut gpu);
        let sampled = Sampler { top_k: 20, temperature: 0.8, seed: 5 };
        for sampler in [Sampler::GREEDY, sampled] {
            let mut texts = Vec::new();
            for (fused, pick) in [(Fused::Off, false), (Fused::Step, false), (Fused::Off, true), (Fused::Block, true), (Fused::Step, true)] {
                let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
                g.set_options(&m, options(true, fused, pick), &mut gpu);
                g.start(&mut m, 0, &prompt, &mut gpu);
                let mut out = Vec::with_capacity(2 * n);
                // A first run loads the kernels and crosses one rebuild; the second is counted.
                g.generate(&mut m, 200, &sampler, 0, &[], &mut out, &mut gpu).unwrap();
                let (heap, buffers, rebuilds) = (ALLOCATIONS.load(Ordering::Relaxed), m.batch_generation(), g.rebuilds());
                g.generate(&mut m, n, &sampler, 200, &[], &mut out, &mut gpu).unwrap();
                let heap = ALLOCATIONS.load(Ordering::Relaxed) - heap;
                let counted_rebuilds = g.rebuilds() - rebuilds;
                println!("{name}, k {}, {fused:?} pick {pick}: {heap} heap allocations over {n} bytes with {counted_rebuilds} rebuilds",
                    sampler.top_k);
                assert!(heap == 0 && m.batch_generation() == buffers && counted_rebuilds >= 2, "{name} {fused:?} pick {pick}");
                assert!([&prompt[..], &out[..]].concat().ends_with(g.context(0)), "{name}: host context");
                texts.push(((fused, pick), out, g.fused_retries()));
                g.free(&mut m, &mut gpu);
            }
            let host = &texts[0].1;
            let device = &texts[2].1;
            for (mode, out, retries) in &texts {
                let same_as = if mode.1 { device } else { host };
                let diff = same_as.iter().zip(out).position(|(a, b)| a != b);
                let vs_host = host.iter().zip(out).position(|(a, b)| a != b);
                println!("{name}, k {}: {mode:?}: {} bytes, {retries} retries, first difference with its group {diff:?}, with the host pick {vs_host:?}",
                    sampler.top_k, out.len());
                assert!(diff.is_none() && out.len() == 800, "{name} {mode:?}");
                if sampler.top_k == 1 { assert!(vs_host.is_none(), "{name} {mode:?}: greedy"); }
            }
        }
    }
}

/// A cancelled fused launch (forced by the test hook) is repeated from where it stopped, and
/// after repeated cancels the separate kernels finish the step: the logits stay equal bit for
/// bit, on the host-pick path (`step`) and on the device-pick path (`generate`).
#[test]
fn cancelled_launches_resume_or_fall_back() {
    let mut gpu = ctx();
    let bytes = text(500, 14);
    let (name, cfg) = cases().remove(4);
    let mut m = model(&cfg, &mut gpu);
    let reference = run_with(&mut m, options(true, Fused::Off, false), &bytes, &mut gpu).0;
    // FUSED_RETRIES is 5: 1 cancel is repeated, 6 in a row fall back.
    for fused in [Fused::Block, Fused::Step] {
        for (skip, count) in [(0u32, 1u32), (2, 1), (5, 6), (1, 20)] {
            let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
            g.set_options(&m, options(true, fused, false), &mut gpu);
            let mut rows = Vec::new();
            for n in 40..=bytes.len() {
                if n == 150 { g.inject_cancels(skip, count); }
                rows.push(g.next_logits(&mut m, &bytes[..n], &mut gpu).to_vec());
            }
            let (retries, fallbacks) = (g.fused_retries(), g.fused_fallbacks());
            let diff = same_bits(&reference, &rows);
            println!("{name}, {fused:?}, cancel {count} after {skip}: retries {retries} (forced {count}, natural {}), fallbacks {fallbacks}, first different row {diff:?}",
                retries.saturating_sub(count as u64));
            assert!(diff.is_none(), "{fused:?} {skip} {count}: data");
            check_counts(retries, fallbacks, g.fused_tripped(), count);
            g.free(&mut m, &mut gpu);
        }
        // Device pick: the same cancels in the middle of a run of bytes.
        let prompt = text(60, 2);
        let mut want = Vec::new();
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
        g.set_options(&m, options(true, Fused::Off, true), &mut gpu);
        g.start(&mut m, 0, &prompt, &mut gpu);
        g.generate(&mut m, 300, &Sampler::GREEDY, 0, &[], &mut want, &mut gpu).unwrap();
        g.free(&mut m, &mut gpu);
        for (skip, count) in [(40u32, 1u32), (40, 6), (3, 13)] {
            let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
            g.set_options(&m, options(true, fused, true), &mut gpu);
            g.start(&mut m, 0, &prompt, &mut gpu);
            g.inject_cancels(skip, count);
            let mut got = Vec::new();
            g.generate(&mut m, 300, &Sampler::GREEDY, 0, &[], &mut got, &mut gpu).unwrap();
            let (retries, fallbacks) = (g.fused_retries(), g.fused_fallbacks());
            let diff = want.iter().zip(&got).position(|(a, b)| a != b);
            println!("{name}, {fused:?} device pick, cancel {count} after {skip}: retries {retries} (forced {count}, natural {}), fallbacks {fallbacks}, bytes {} want {}, first different byte {diff:?}",
                retries.saturating_sub(count as u64), got.len(), want.len());
            assert!(got == want, "{fused:?} {skip} {count}: data");
            check_counts(retries, fallbacks, g.fused_tripped(), count);
            g.free(&mut m, &mut gpu);
        }
    }
}

/// Counters after `count` forced cancels. The home card also cancels a few launches by itself
/// (the desktop shares it), so natural cancels may come on top: every forced cancel is
/// counted (each one reaches its handshake), 6 in a row (FUSED_RETRIES + 1) force a fallback,
/// and with fewer a fallback is allowed only if natural cancels made up the difference.
/// After 6 cancels of one step the breaker stops fused launches, so forced cancels past the
/// 6th are never used: at least min(count, 6) retries, and with count > 5 exactly one fallback
/// (the breaker is open after it) and the fused mode tripped.
fn check_counts(retries: u64, fallbacks: u64, tripped: Option<Fused>, count: u32) {
    let count = count as u64;
    assert!(retries >= count.min(6), "retries {retries} < forced {}", count.min(6));
    if count > 5 { assert!(fallbacks == 1 && tripped.is_some(), "{count} forced cancels: fallbacks {fallbacks}, tripped {tripped:?}"); }
    else { assert!(fallbacks <= 1 && (fallbacks == 0 || retries >= 6), "fallback {fallbacks} with only {retries} cancels"); }
}

/// A grid that can never be all resident (4,096 workgroups): the first step is cancelled 6
/// times, falls back once, and the breaker sends every later step to the separate kernels:
/// the text equals the default path's and the launches per byte stay those of the separate
/// kernels (the first version relaunched the whole run on every retry of every byte).
#[test]
fn a_grid_that_cannot_be_resident_trips_the_breaker() {
    let mut gpu = ctx();
    let (name, cfg) = cases().remove(0);
    let mut m = model(&cfg, &mut gpu);
    let prompt = text(60, 3);
    let n = 180;
    let mut texts = Vec::new();
    for groups in [0u16, 4096] {
        let fused = if groups == 0 { Fused::Off } else { Fused::Step };
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
        g.set_options(&m, DecodeOptions { groups, ..options(true, fused, true) }, &mut gpu);
        g.start(&mut m, 0, &prompt, &mut gpu);
        gpu.synchronize().unwrap();
        iara_hip::kernel::reset_launch_count();
        let mut out = Vec::new();
        g.generate(&mut m, n, &Sampler::GREEDY, 0, &[], &mut out, &mut gpu).unwrap();
        gpu.synchronize().unwrap();
        let launches = iara_hip::kernel::launch_count();
        println!("{name}, groups {groups}: {launches} launches for {n} bytes, retries {}, fallbacks {}, tripped {:?}",
            g.fused_retries(), g.fused_fallbacks(), g.fused_tripped());
        texts.push((out, launches, g.fused_retries(), g.fused_fallbacks(), g.fused_tripped()));
        g.free(&mut m, &mut gpu);
    }
    let (want, base, ..) = &texts[0];
    let (got, launches, retries, fallbacks, tripped) = &texts[1];
    assert_eq!(got, want, "text");
    assert!(*retries >= 6 && *fallbacks == 1 && *tripped == Some(Fused::Step));
    // One run of no-ops (2 per byte) and 5 single retries on top of the separate kernels.
    assert!(*launches <= base + 2 * n as u64 + 16, "{launches} launches against {base}");
}

/// A stage wait that times out on the host-pick path (forced: the HUNG word is set before a
/// launch) does not panic: the slot is rebuilt by a window pass, the breaker opens, and the
/// logits and the rest of the text match a run without the timeout (the window pass is the
/// F32 forward, so F32 weights here: the default path's rows equal it, gpu_cache.rs).
#[test]
fn a_timed_out_stage_wait_rebuilds_the_slot_without_panicking() {
    let mut gpu = ctx();
    let bytes = text(300, 21);
    for (name, cfg) in [cases().remove(0), cases().remove(4)] {
        let mut m = model(&cfg, &mut gpu);
        let reference = run_with(&mut m, options(false, Fused::Off, false), &bytes, &mut gpu).0;
        for fused in [Fused::Block, Fused::Step] {
            let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
            g.set_options(&m, options(false, fused, false), &mut gpu);
            let mut rows = Vec::new();
            for n in 40..=bytes.len() {
                if n == 120 { g.inject_hang(); }
                rows.push(g.next_logits(&mut m, &bytes[..n], &mut gpu).to_vec());
            }
            let worst = reference.iter().zip(&rows).flat_map(|(a, b)| a.iter().zip(b)).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("{name}, {fused:?}: hangs {}, tripped {:?}, first different row {:?}, largest difference {worst:e}",
                g.fused_hangs(), g.fused_tripped(), same_bits(&reference, &rows));
            assert!(g.fused_hangs() == 1 && g.fused_tripped() == Some(fused), "{name} {fused:?}");
            // Rows before the timeout are bit-equal; the rebuilt row is the F32 forward's,
            // which the separate kernels match to float rounding.
            assert!(same_bits(&reference, &rows).is_none_or(|r| r >= 120 - 40) && worst < 1e-3, "{name} {fused:?}");
            g.free(&mut m, &mut gpu);
        }
    }
}

/// NaN logits: both paths fail with an error, and the device path forgets the text (the
/// device read bytes the host does not keep), so the next call must start it again.
#[test]
fn nan_logits_fail_and_drop_the_text() {
    let mut gpu = ctx();
    let (_, cfg) = cases().remove(0);
    let mut m = model(&cfg, &mut gpu);
    m.final_norm.weight.weight_mut().upload_f32(&vec![f32::NAN; cfg.d_model]).unwrap();
    for (fused, pick) in [(Fused::Off, false), (Fused::Off, true), (Fused::Step, true)] {
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
        g.set_options(&m, options(false, fused, pick), &mut gpu);
        g.start(&mut m, 0, b"abc", &mut gpu);
        let mut out = Vec::new();
        let e = g.generate(&mut m, 20, &Sampler::GREEDY, 0, &[], &mut out, &mut gpu).unwrap_err();
        println!("{fused:?} pick {pick}: {e}; context left {}", g.context(0).len());
        if pick { assert!(g.context(0).is_empty() && out.is_empty(), "{fused:?}"); }
        g.free(&mut m, &mut gpu);
    }
}

/// Stop strings: generation ends right after the first stop, the slot has read exactly the
/// bytes returned (the device path undoes what it read past the stop), and the next bytes
/// equal those of a text started over from the same bytes.
#[test]
fn stop_strings_end_generation_at_the_same_byte() {
    let mut gpu = ctx();
    let (name, cfg) = cases().remove(4);
    let mut m = model(&cfg, &mut gpu);
    let prompt = text(60, 4);
    // The stop is a piece of the greedy text itself, so it is met.
    let mut free_run = Vec::new();
    let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
    g.start(&mut m, 0, &prompt, &mut gpu);
    g.generate(&mut m, 300, &Sampler::GREEDY, 0, &[], &mut free_run, &mut gpu).unwrap();
    g.free(&mut m, &mut gpu);
    let stop = free_run[100..103].to_vec();
    let end = (0..free_run.len()).find(|&p| p + 1 >= 3 && free_run[p + 1 - 3..=p] == stop[..]).unwrap() + 1;
    for (fused, pick) in [(Fused::Off, false), (Fused::Off, true), (Fused::Step, true)] {
        let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
        g.set_options(&m, options(false, fused, pick), &mut gpu);
        g.start(&mut m, 0, &prompt, &mut gpu);
        let mut out = Vec::new();
        let stopped = g.generate(&mut m, 300, &Sampler::GREEDY, 0, &[&stop], &mut out, &mut gpu).unwrap();
        assert!(stopped && out == free_run[..end], "{name} {fused:?} pick {pick}: {} bytes, want {end}", out.len());
        assert!([&prompt[..], &out[..]].concat().ends_with(g.context(0)));
        // Going on gives the free run's next bytes.
        let mut more = Vec::new();
        g.generate(&mut m, 40, &Sampler::GREEDY, 0, &[], &mut more, &mut gpu).unwrap();
        println!("{name}, {fused:?} pick {pick}: stopped after {} bytes, next 40 equal {}", out.len(), more == free_run[end..end + 40]);
        assert_eq!(more, free_run[end..end + 40]);
        g.free(&mut m, &mut gpu);
    }
}

/// Windows that are not a multiple of 4 are refused before any launch.
#[test]
fn odd_windows_are_refused() {
    let mut gpu = ctx();
    let cfg = BrasaConfig { max_seq_len: 254, ..cases().remove(0).1 };
    let mut m = model(&cfg, &mut gpu);
    let why = fused_unsupported(&m, 1).expect("refused");
    assert!(why.contains("multiple of 4"), "{why}");
    let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| g.set_options(&m, options(false, Fused::Step, false), &mut gpu)));
    assert!(refused.is_err());
    println!("window 254: {why}");
}

/// The diagnostic mode changes no logit and accounts for the step's time.
#[test]
fn diagnose_times_stages_without_changing_logits() {
    let mut gpu = ctx();
    let bytes = text(300, 3);
    let (name, cfg) = cases().remove(4);
    let mut m = model(&cfg, &mut gpu);
    let plain = run_with(&mut m, options(false, Fused::Off, false), &bytes, &mut gpu).0;
    let mut g = CachedGenerator::new(&mut m, 1, &mut gpu).unwrap();
    g.set_options(&m, DecodeOptions { diagnose: true, ..DecodeOptions::default() }, &mut gpu);
    let timed: Vec<Vec<f32>> = (40..=bytes.len()).map(|n| g.next_logits(&mut m, &bytes[..n], &mut gpu).to_vec()).collect();
    let (seconds, steps) = g.stages();
    println!("{name}: {steps} steps, stage seconds {seconds:?}");
    assert!(same_bits(&plain, &timed).is_none() && steps > 200 && seconds[3] > 0.0 && seconds[5] > 0.0);
    g.free(&mut m, &mut gpu);
}
