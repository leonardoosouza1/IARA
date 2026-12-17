//! The batched stress kernel (`bb_loss_stress_f32`) against the per-sample
//! kernels it replaces (bit for bit, every mode, many steps) and against the
//! CPU formula of the S2 gate; plus determinism and launch-count checks of
//! the whole batched step.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_batched_stress -- --nocapture --test-threads=1`
#![cfg(feature = "gpu-tests")]

use std::ffi::c_void;

use iara_brasa::batched::{BatchInput, StepCtl, StressArgs};
use iara_brasa::model::SimpleRng;
use iara_brasa::stress::{s2_weight_reference, StressMode};
use iara_brasa::{BrasaConfig, BrasaModel};
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::kernel::Args;

/// The test corpus: any UTF-8 text of 5 MB or more, named by `IARA_TEST_TEXT`.
fn corpus_path() -> String { std::env::var("IARA_TEST_TEXT").expect("set IARA_TEST_TEXT to a text file of 5 MB or more") }

fn ctx() -> GpuContext {
    GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu")
}

fn read(gpu: &GpuContext, p: GpuPtr, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    unsafe { gpu.copy_d2h(p, &mut v).unwrap(); }
    v
}

/// One mode over 12 steps of B = 8 samples of T = 1024 random token losses.
/// Returns (gated or trained samples, samples) after warm-up.
fn run_mode(gpu: &mut GpuContext, mode: StressMode, gate_factor: f32, warmup: usize, seed: u64) -> usize {
    const B: usize = 8;
    const T: usize = 1024;
    let (alpha, thr, max) = (0.2f32, 2.0f32, 3.0f32);
    let inv_n = 1.0 / T as f32;
    let (w_lo, w_hi) = mode.s2_weights(2.0);
    let (family, p0, p1, p2) = if mode.is_s2() { (2, w_lo, w_hi, 0.0) } else { (1, thr, 0.1, max) };
    let f = |g: &GpuContext, n: usize| g.alloc_f32(n).unwrap();
    let (rows, one, st_a, st_b, w, mask, refd, ring, sums) =
        (f(gpu, B * T), f(gpu, 1), f(gpu, 16), f(gpu, 16), f(gpu, B), f(gpu, B), f(gpu, B), f(gpu, 16), f(gpu, B));
    let ctl = gpu.alloc_i32(16).unwrap();
    let mut cpu = [0.0f32; 16];
    unsafe {
        gpu.fill_f32(st_a, 0.0, 16).unwrap();
        gpu.fill_f32(st_b, 0.0, 16).unwrap();
    }
    let mut rng = SimpleRng::new(seed);
    let mut uni = move || (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
    let mut hits = 0usize;
    for step in 0..12 {
        let warm = step < warmup;
        let mut losses = vec![0.0f32; B * T];
        let (mut refs, mut masks) = ([0.0f32; B], [0.0f32; B]);
        for s in 0..B {
            let level = 3.5 - 0.1 * step as f32 + 1.5 * uni();
            for t in 0..T { losses[s * T + t] = level * 2.0 * uni(); }
            refs[s] = 1.0 + 2.0 * uni();
            masks[s] = if uni() < 0.4 { 1.0 } else { 0.0 };
        }
        unsafe {
            gpu.copy_h2d(&losses, rows).unwrap();
            gpu.copy_h2d(&refs, refd).unwrap();
            gpu.copy_h2d(&masks, mask).unwrap();
            gpu.fill_f32(st_a, 0.0, 2).unwrap();
            let mut c = [0i32; 16];
            c[2] = warm as i32;
            gpu.copy_h2d_i32(&c, ctl).unwrap();
        }
        // Per-sample path, exactly the calls of the old trainer.
        let mut w_old = Vec::new();
        let mut sums_old = Vec::new();
        for s in 0..B {
            let r = GpuPtr((rows.0 as usize + s * T * 4) as *mut c_void);
            unsafe {
                gpu.reduce_sum_f32(r, one, T).unwrap();
                gpu.axpy_f32(one, st_a, inv_n, 1).unwrap();
                if mode.is_s2() {
                    gpu.stress_s2_weight(one, st_a, mask, refd, s, B, mode.kernel_code(), inv_n,
                        w_lo, w_hi, alpha, gate_factor, warm).unwrap();
                } else {
                    gpu.stress_sample_weight(one, st_a, mask, s, mode.kernel_code(), inv_n,
                        thr, 0.1, max, alpha, gate_factor, warm).unwrap();
                }
            }
            w_old.push(read(gpu, st_a, 3)[2]);
            sums_old.push(read(gpu, one, 1)[0]);
        }
        // CPU formula of the S2 gate on the same loss sums, from the same state.
        if mode.is_s2() {
            cpu[0] = 0.0;
            cpu[1] = 0.0;
        }
        // Batched kernel: one launch.
        let code = family | mode.kernel_code() << 4;
        let mut a = Args::new()
            .ptr(rows.0).ptr(sums.0).ptr(st_b.0).ptr(w.0).ptr(mask.0).ptr(refd.0).ptr(ring.0).ptr(ctl.0)
            .dim(B).dim(T).i32(code).f32(p0).f32(p1).f32(p2).f32(alpha).f32(gate_factor);
        unsafe { gpu.launch_module_kernel("brasa_batch", "bb_loss_stress_f32", 1, 256, 0, &mut a).unwrap(); }
        let (a_st, b_st, w_new, sums_new) = (read(gpu, st_a, 11), read(gpu, st_b, 16), read(gpu, w, B), read(gpu, sums, B));
        for s in 0..B {
            assert_eq!(sums_old[s].to_bits(), sums_new[s].to_bits(), "{mode:?} step {step} loss sum {s}");
            assert_eq!(w_old[s].to_bits(), w_new[s].to_bits(), "{mode:?} step {step} weight {s}: {} vs {}", w_old[s], w_new[s]);
        }
        for i in 0..11 {
            assert_eq!(a_st[i].to_bits(), b_st[i].to_bits(), "{mode:?} step {step} slot {i}: old {} new {}", a_st[i], b_st[i]);
        }
        assert_eq!(read(gpu, ring, 12), b_st[..12].to_vec());
        if mode.is_s2() {
            for s in 0..B {
                let wc = s2_weight_reference(&mut cpu, sums_new[s], refs[s], masks[s], s, B, mode.kernel_code(), inv_n,
                    w_lo, w_hi, alpha, gate_factor, warm);
                assert_eq!(wc, w_new[s], "{mode:?} step {step} sample {s}: CPU formula {wc}, GPU {}", w_new[s]);
            }
            for i in [1usize, 2, 8, 9, 10] { assert_eq!(cpu[i], b_st[i], "{mode:?} step {step} slot {i}"); }
            for i in [6usize, 7] {
                assert!((cpu[i] - b_st[i]).abs() <= 2e-6 * cpu[i].abs().max(1.0), "{mode:?} step {step} slot {i}: cpu {} gpu {}", cpu[i], b_st[i]);
            }
            cpu.copy_from_slice(&b_st); // same inputs for the next step's decisions
        }
        if !warm { hits += if mode.is_s2() { b_st[9] } else { b_st[1] } as usize; }
    }
    for p in [rows, one, st_a, st_b, w, mask, refd, ring, sums, ctl] {
        unsafe { iara_hip::ffi::hipFree(p.0); }
    }
    hits
}

#[test]
fn batched_stress_equals_per_sample_kernels() {
    let mut gpu = ctx();
    for (mode, factor, warm, seed) in [
        (StressMode::Scale, 1.0, 0, 1), (StressMode::Select, 1.0, 2, 2), (StressMode::Select, 1.05, 0, 3),
        (StressMode::Random, 1.0, 0, 4), (StressMode::S2Weight, 1.0, 2, 5), (StressMode::S2Select, 1.2, 0, 6),
        (StressMode::S2WeightRandom, 1.0, 0, 7), (StressMode::S2SelectRandom, 1.0, 1, 8),
    ] {
        let hits = run_mode(&mut gpu, mode, factor, warm, seed);
        println!("{mode:?}: {hits}/{} samples gated/trained after warm-up, all slots equal", (12 - warm) * 8);
        assert!(hits > 0, "{mode:?} must select some samples");
    }
}

fn tiny_cfg() -> BrasaConfig {
    BrasaConfig {
        d_model: 64, n_layers: 2, n_heads: 4, n_kv_heads: 2, d_ff: 128, max_seq_len: 128,
        conv_kernels: vec![3, 5, 7], norm_eps: 1e-6, byte_embed_dim: 16,
        liquid_layers: 0, liquid_frozen: false, liquid_gate_random: false, ..BrasaConfig::tiny()
    }
}

/// `steps` training steps at batch `b`; returns the final weights and kernel
/// launches per step (GEMM calls are constant by construction and not counted).
fn train_steps(b: usize, steps: usize, gpu: &mut GpuContext) -> (Vec<u32>, f64) {
    let cfg = tiny_cfg();
    let t = cfg.max_seq_len;
    let data = std::fs::read(corpus_path()).unwrap();
    let n = steps * b * (t + 1);
    let dev = gpu.alloc_bytes(n).unwrap();
    unsafe { gpu.copy_h2d_bytes(&data[..n], dev).unwrap(); }
    let mut m = BrasaModel::new(cfg);
    m.init_weights(3, gpu);
    m.init_rope_cache(10000.0, gpu);
    m.init_adam(gpu);
    m.ensure_batch(b, t, steps, gpu);
    let ctl: Vec<StepCtl> = (0..steps)
        .map(|k| StepCtl { lr: 1e-3, clip: 1.0, warmup: false, sample0: k * b }).collect();
    m.begin_window(&ctl, None, None, gpu);
    let io = BatchInput { input: dev, target: GpuPtr((dev.0 as usize + 1) as *mut c_void), stride: t + 1, batch: b, seq_len: t };
    iara_hip::reset_launch_count();
    for _ in 0..steps {
        m.forward_batch(&io, &StressArgs::OFF, gpu);
        m.backward_batch(false, gpu);
        m.optimizer_step_batch(0.9, 0.999, 1e-8, 0.01, gpu);
    }
    let launches = iara_hip::launch_count() as f64 / steps as f64;
    let w = m.params().iter().flat_map(|p| p.weight().to_host_f32().unwrap()).map(f32::to_bits).collect();
    unsafe { iara_hip::ffi::hipFree(dev.0); }
    (w, launches)
}

#[test]
fn batched_training_is_deterministic() {
    let mut gpu = ctx();
    let (a, _) = train_steps(6, 8, &mut gpu);
    let (b, _) = train_steps(6, 8, &mut gpu);
    let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    println!("{diff} of {} weights differ between two identical 8-step runs", a.len());
    assert_eq!(diff, 0);
}

#[test]
fn launch_count_does_not_depend_on_batch() {
    let mut gpu = ctx();
    let l: Vec<f64> = [1, 2, 16, 64].iter().map(|&b| train_steps(b, 2, &mut gpu).1).collect();
    println!("kernel launches per step (GEMM calls excluded) for B = 1, 2, 16, 64: {l:?}");
    assert!(l.iter().all(|x| *x == l[0]), "launches depend on the batch size: {l:?}");
}
