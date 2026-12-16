//! A step recorded once and replayed must give the same bits as issuing every
//! kernel on every step, with per-step values read from device memory.
//!
//! Run: `cargo test -p iara-kernels --features gpu-tests --release --test gpu_recorded_step -- --nocapture`
#![cfg(feature = "gpu-tests")]

use iara_hip::{GpuContext, GpuPtr, Result};
use std::time::Instant;

const N: usize = 256; // batch rows
const D: usize = 64; // features
const STEPS: usize = 50;

/// HIP rejects synchronisation and host copies of every thread while one thread
/// records, so the tests of this file take turns.
static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn my_turn() -> std::sync::MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

fn context() -> GpuContext {
    // As a training program does (no effect once the runtime is loaded).
    iara_hip::device::sleep_between_submissions();
    GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("GPU context")
}

/// Deterministic pseudo-random floats in [-1, 1).
fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// Device buffers of a small linear-regression training step.
struct Model {
    x: GpuPtr,
    target: GpuPtr,
    w: GpuPtr,
    y: GpuPtr,
    grad: GpuPtr,
    w_prev: GpuPtr,
    /// [0] = minus learning rate / batch, uploaded once per step.
    scalars: GpuPtr,
    /// Step counter, advanced on the device.
    counter: GpuPtr,
}

impl Model {
    fn new(gpu: &mut GpuContext) -> Self {
        let a = |n| gpu.alloc_f32(n).unwrap();
        let m = Model {
            x: a(N * D), target: a(N * D), w: a(D * D), y: a(N * D),
            grad: a(D * D), w_prev: a(D * D), scalars: a(1), counter: a(1),
        };
        unsafe {
            gpu.copy_h2d(&noise(7, D * D), m.w).unwrap();
            gpu.copy_h2d(&[0.0], m.counter).unwrap();
        }
        m
    }

    /// Per-step host work: new batch, new learning rate. Fixed pointers.
    fn upload(&self, step: usize, gpu: &GpuContext) {
        let lr = 0.1 / (1.0 + step as f32);
        unsafe {
            gpu.copy_h2d(&noise(100 + step as u64, N * D), self.x).unwrap();
            gpu.copy_h2d(&noise(900 + step as u64, N * D), self.target).unwrap();
            gpu.copy_h2d(&[-lr / N as f32], self.scalars).unwrap();
        }
    }

    /// The GPU part: hipBLAS, kernels, a memset and a device copy.
    fn step(&self, gpu: &mut GpuContext) -> Result<()> {
        unsafe {
            gpu.copy_d2d(self.w, self.w_prev, D * D * 4)?;
            iara_hip::error::hip_check(iara_hip::ffi::hipMemset(self.grad.0, 0, D * D * 4))?;
            gpu.gemm_f32(self.x, self.w, self.y, N, D, D, 1.0, 0.0, false, false)?;
            gpu.axpy_f32(self.target, self.y, -1.0, N * D)?;
            gpu.gemm_f32(self.x, self.y, self.grad, D, D, N, 1.0, 1.0, true, false)?;
            gpu.scale_by_dev_scalar(self.grad, self.scalars, D * D)?;
            gpu.add_f32(self.w, self.grad, self.w, D * D)?;
            gpu.adam_tick(self.counter)
        }
    }

    fn result(&self, gpu: &GpuContext) -> Vec<u32> {
        let mut w = vec![0.0; D * D];
        let mut prev = vec![0.0; D * D];
        let mut c = [0.0];
        unsafe {
            gpu.copy_d2h(self.w, &mut w).unwrap();
            gpu.copy_d2h(self.w_prev, &mut prev).unwrap();
            gpu.copy_d2h(self.counter, &mut c).unwrap();
        }
        w.iter().chain(&prev).chain(&c).map(|v| v.to_bits()).collect()
    }
}

#[test]
fn replay_matches_eager_bit_for_bit() {
    let _turn = my_turn();
    let mut gpu = context();

    let eager = Model::new(&mut gpu);
    for s in 0..STEPS {
        eager.upload(s, &gpu);
        eager.step(&mut gpu).unwrap();
    }
    let want = eager.result(&gpu);

    let replayed = Model::new(&mut gpu);
    let initial = replayed.result(&gpu);
    let (step, ()) = unsafe { gpu.record_step(|gpu| replayed.step(gpu)).unwrap() };
    assert_eq!(step.kernels(), 4);
    let after_record = replayed.result(&gpu);
    assert_eq!(initial[..D * D], after_record[..D * D], "recording must not execute the step");
    for s in 0..STEPS {
        replayed.upload(s, &gpu);
        unsafe { step.replay().unwrap() };
    }
    let got = replayed.result(&gpu);

    assert_ne!(want[..D * D], initial[..D * D], "the step must change the weights");
    assert_eq!(f32::from_bits(*got.last().unwrap()), STEPS as f32, "device step counter");
    assert_eq!(want, got, "replayed steps differ from eager steps");
}

#[test]
fn host_operations_are_refused_by_name() {
    let _turn = my_turn();
    let mut gpu = context();
    let m = Model::new(&mut gpu);
    let mut host = [0.0f32];
    let e = unsafe { gpu.record_step(|gpu| gpu.copy_d2h(m.scalars, &mut host)) }
        .err().expect("a host copy cannot be recorded");
    assert!(e.to_string().contains("[copy D2H]"), "{e}");
    // An ignored failure is still reported.
    let e = unsafe { gpu.record_step(|gpu| { gpu.alloc_f32(4).ok(); m.step(gpu) }) }
        .err().expect("an allocation cannot be recorded");
    assert!(e.to_string().contains("hipMalloc"), "{e}");
    // The context is back to normal.
    gpu.alloc_f32(4).unwrap();
    m.upload(0, &gpu);
    m.step(&mut gpu).unwrap();
}

/// CPU seconds (user + system) used so far by all threads of this process.
fn cpu_seconds() -> f64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap();
    let f: Vec<&str> = s[s.rfind(')').unwrap() + 2..].split(' ').collect();
    (f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap()) / 100.0
}

/// Not a pass/fail check: prints the host cost of eager launches and replay.
#[test]
fn replay_cost() {
    let _turn = my_turn();
    let mut gpu = context();
    let n = 1 << 16;
    let (x, y) = (gpu.alloc_f32(n).unwrap(), gpu.alloc_f32(n).unwrap());
    unsafe {
        gpu.fill_f32(x, 1.0, n).unwrap();
        gpu.fill_f32(y, 0.0, n).unwrap();
    }
    let mut total = 0usize;
    println!("{:>8} {:>8} {:>14} {:>13} {:>7}", "kernels", "mode", "host us/step", "wall us/step", "CPU %");
    for kernels in [100usize, 300, 1500] {
        let body = |gpu: &mut GpuContext| {
            (0..kernels).try_for_each(|_| unsafe { gpu.axpy_f32(x, y, 1.0, n) })
        };
        let (step, ()) = unsafe { gpu.record_step(body).unwrap() };
        assert_eq!(step.kernels(), kernels as u64);
        let steps = 600_000 / kernels;
        for replay in [false, true] {
            let (cpu, start) = (cpu_seconds(), Instant::now());
            let mut host = 0.0;
            for _ in 0..steps {
                let t = Instant::now();
                if replay { unsafe { step.replay().unwrap() } } else { body(&mut gpu).unwrap() }
                host += t.elapsed().as_secs_f64();
                gpu.synchronize().unwrap();
            }
            let wall = start.elapsed().as_secs_f64();
            println!("{kernels:>8} {:>8} {:>14.1} {:>13.1} {:>7.1}", if replay { "replay" } else { "eager" },
                host / steps as f64 * 1e6, wall / steps as f64 * 1e6, (cpu_seconds() - cpu) / wall * 100.0);
            total += kernels * steps;
        }
    }
    let mut first = [0.0f32];
    unsafe { gpu.copy_d2h(y, &mut first).unwrap() };
    assert_eq!(first[0], total as f32, "every recorded kernel must run exactly once per replay");
}
