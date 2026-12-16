//! GPU test: `stress_s2_weight_f32` matches its CPU reference
//! (`iara_brasa::stress::s2_weight_reference`) bit for bit, sample by sample,
//! over several steps, in gate and random modes.
//!
//! Run: `cargo test -p iara-brasa --features gpu-tests --release --test gpu_stress_s2 -- --nocapture`
#![cfg(feature = "gpu-tests")]

use iara_brasa::model::SimpleRng;
use iara_brasa::stress::s2_weight_reference;
use iara_hip::dispatch::GpuContext;

#[allow(clippy::too_many_arguments)]
fn run_case(gpu: &mut GpuContext, mode: i32, w_lo: f32, w_hi: f32, gate_factor: f32, warmup_steps: usize, seed: u64) -> usize {
    const B: usize = 8;
    const STEPS: usize = 12;
    let inv_n = 1.0 / 1024.0;
    let alpha = 0.2;
    let state = gpu.alloc_f32(16).unwrap();
    let loss = gpu.alloc_f32(1).unwrap();
    let mask = gpu.alloc_f32(B).unwrap();
    let refd = gpu.alloc_f32(B).unwrap();
    unsafe { gpu.fill_f32(state, 0.0, 16).unwrap(); }
    let mut cpu = [0.0f32; 16];
    let mut rng = SimpleRng::new(seed);
    let mut uni = move || (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
    let mut n_gated_total = 0usize;
    for step in 0..STEPS {
        // Host zeroes [0..2) at every step, as the trainer does.
        unsafe { gpu.fill_f32(state, 0.0, 2).unwrap(); }
        cpu[0] = 0.0;
        cpu[1] = 0.0;
        let mut refs = [0.0f32; B];
        let mut masks = [0.0f32; B];
        for s in 0..B {
            refs[s] = 1.0 + 2.0 * uni();
            masks[s] = if uni() < 0.4 { 1.0 } else { 0.0 };
        }
        unsafe {
            gpu.copy_h2d(&refs, refd).unwrap();
            gpu.copy_h2d(&masks, mask).unwrap();
        }
        let warm = step < warmup_steps;
        for s in 0..B {
            // Per-token loss sum of a 1024-byte window; drifts down over steps.
            let ls = 1024.0 * (3.5 - 0.1 * step as f32 + 1.5 * uni());
            unsafe {
                gpu.copy_h2d(&[ls], loss).unwrap();
                gpu.stress_s2_weight(loss, state, mask, refd, s, B, mode, inv_n,
                    w_lo, w_hi, alpha, gate_factor, warm).unwrap();
            }
            let w_cpu = s2_weight_reference(&mut cpu, ls, refs[s], masks[s], s, B, mode, inv_n,
                w_lo, w_hi, alpha, gate_factor, warm);
            let mut g = [0.0f32; 16];
            unsafe { gpu.copy_d2h(state, &mut g).unwrap(); }
            // Weights and counters ([1], [2], [8], [9], [10]) exact; the float
            // slots [6] (signal sum) and [7] (EMA) within 1e-6 relative (hipcc
            // contracts a*b+c into FMA, 1 ulp apart from the CPU). The CPU state
            // is then resynchronised to the GPU so every decision is compared
            // on identical inputs.
            for i in [1usize, 2, 8, 9, 10] {
                assert_eq!(g[i].to_bits(), cpu[i].to_bits(),
                    "mode {mode} step {step} sample {s} slot {i}: gpu {} cpu {}", g[i], cpu[i]);
            }
            for i in [6usize, 7] {
                let tol = 1e-6 * cpu[i].abs().max(1.0);
                assert!((g[i] - cpu[i]).abs() <= tol,
                    "mode {mode} step {step} sample {s} slot {i}: gpu {} cpu {}", g[i], cpu[i]);
            }
            assert_eq!(g[2], w_cpu);
            cpu.copy_from_slice(&g);
        }
        n_gated_total += cpu[9] as usize;
        println!("mode {mode} step {step}: gated {} trained {} wsum {} ema {:.5}", cpu[9], cpu[1], cpu[10], cpu[7]);
    }
    for p in [state, loss, mask, refd] {
        unsafe { iara_hip::ffi::hipFree(p.0); }
    }
    n_gated_total
}

#[test]
fn s2_kernel_matches_cpu_reference() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    // Gate mode, weight arm, warm-up 2 steps, gate factor 1.
    let g1 = run_case(&mut gpu, 0, 1.0, 2.0, 1.0, 2, 1);
    // Gate mode, select arm, no warm-up, gate factor 1.2 (signal partly negative).
    let g2 = run_case(&mut gpu, 0, 0.0, 1.0, 1.2, 0, 2);
    // Random mode (mask), weight arm.
    let g3 = run_case(&mut gpu, 1, 1.0, 2.0, 1.0, 0, 3);
    assert!(g1 > 0 && g2 > 0 && g3 > 0, "every case must gate some samples ({g1}, {g2}, {g3})");
}
