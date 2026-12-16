//! GEMM throughput on the matrix shapes of a Qwen2.5 training step, F32 and F16.
//!
//! Run: `cargo run --release -p iara-finetune --example gemm_bench -- [d] [ff] [vocab]`
use std::ffi::c_void;
use std::time::Instant;

use iara_hip::blas::sgemm_strided_batched;
use iara_hip::dispatch::{GpuContext, GpuPtr};
use iara_hip::ffi;

fn time(gpu: &GpuContext, mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    for rep in 0..4 {
        gpu.synchronize().unwrap();
        let t = Instant::now();
        f();
        f();
        gpu.synchronize().unwrap();
        if rep > 0 { best = best.min(t.elapsed().as_secs_f64() / 2.0); }
    }
    best
}

/// Row-major GEMM with any element type (hipBLAS sees A and B swapped).
#[allow(clippy::too_many_arguments)]
unsafe fn ex(gpu: &GpuContext, ta: bool, tb: bool, m: usize, n: usize, k: usize, a: GpuPtr, lda: usize, b: GpuPtr, ldb: usize, c: GpuPtr, ldc: usize, ty: i32, cty: i32) {
    let op = |t: bool| if t { ffi::HIPBLAS_OP_T } else { ffi::HIPBLAS_OP_N };
    let (one, zero) = (1.0f32, 0.0f32);
    let st = unsafe {
        ffi::hipblasGemmEx(gpu.blas().as_raw(), op(tb), op(ta), n as i32, m as i32, k as i32,
            &one as *const f32 as *const c_void, b.0, ty, ldb as i32, a.0, ty, lda as i32,
            &zero as *const f32 as *const c_void, c.0, cty, ldc as i32,
            ffi::HIPBLAS_COMPUTE_32F, ffi::HIPBLAS_GEMM_DEFAULT)
    };
    if st != 0 { panic!("status {st}"); }
}

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let (d, ff, v) = (a.first().copied().unwrap_or(896), a.get(1).copied().unwrap_or(4864), a.get(2).copied().unwrap_or(151936));
    let gpu = GpuContext::new(0, &[], iara_kernels::WAVE_SIZE).unwrap();
    let alloc = |n: usize| { let p = gpu.alloc_f32(n).unwrap(); unsafe { ffi::hipMemset(p.0, 0x3c, n * 4); } p };
    let w = alloc(v * d);
    let nmax = 8192;
    let x = alloc(nmax * 2 * ff.max(d));
    let y = alloc((nmax * 2 * ff.max(d)).max(1024 * v));
    let (f32t, f16t) = (ffi::HIP_R_32F, ffi::HIP_R_16F);
    for n in [2048usize, 4096, 8192] {
        for (name, m, k) in [("gate_up", 2 * ff, d), ("down", d, ff), ("qkv", d + d / 7 * 2, d), ("lora_r16", 16, d)] {
            let gf = 2.0 * (n * m * k) as f64 / 1e12;
            for (dir, mm, kk, tb) in [("fwd", m, k, true), ("dx", k, m, false)] {
                print!("N={n:5} {name:9} {dir:3}");
                for p in [1usize, 2, 4, 8] {
                    let c = n / p;
                    let t = time(&gpu, || unsafe {
                        sgemm_strided_batched(gpu.blas(), false, tb, c as i32, mm as i32, kk as i32, 1.0, 0.0,
                            x.0 as *const f32, kk as i32, (c * kk) as i64, w.0 as *const f32, k as i32, 0,
                            y.0 as *mut f32, mm as i32, (c * mm) as i64, p as i32).unwrap();
                    });
                    print!("  f32 p{p} {:6.2}", gf / t);
                }
                let t = time(&gpu, || unsafe { ex(&gpu, false, tb, n, mm, kk, x, kk, w, k, y, mm, f16t, f16t) });
                print!("  | f16->f16 {:6.2}", gf / t);
                for p in [2usize, 4, 8] {
                    let c = n / p;
                    let at = |q: GpuPtr, e: usize| GpuPtr((q.0 as usize + e * 2) as *mut c_void);
                    let t = time(&gpu, || for i in 0..p { unsafe { ex(&gpu, false, tb, c, mm, kk, at(x, i * c * kk), kk, w, k, at(y, i * c * mm), mm, f16t, f16t) } });
                    print!("  f16 x{p} {:6.2}", gf / t);
                }
                println!(" TFLOPS");
            }
            // Weight gradient dW[m, k] = dY^T X.
            print!("N={n:5} {name:9} dw ");
            for p in [1usize, 2, 4, 8] {
                if p * m * k > nmax * 2 * ff { continue; }
                let c = n / p;
                let t = time(&gpu, || unsafe {
                    sgemm_strided_batched(gpu.blas(), true, false, m as i32, k as i32, c as i32, 1.0, 0.0,
                        x.0 as *const f32, m as i32, (c * m) as i64, w.0 as *const f32, k as i32, (c * k) as i64,
                        y.0 as *mut f32, k as i32, (m * k) as i64, p as i32).unwrap();
                });
                print!("  f32 p{p} {:6.2}", gf / t);
            }
            println!(" TFLOPS");
        }
    }
    for r in [128usize, 256, 512, 1024] {
        let gf = 2.0 * (r * v * d) as f64 / 1e12;
        let t = time(&gpu, || unsafe { ex(&gpu, false, true, r, v, d, x, d, w, d, y, v, f32t, f32t) });
        let t2 = time(&gpu, || unsafe { ex(&gpu, false, false, r, d, v, y, v, w, d, x, d, f32t, f32t) });
        let t5 = time(&gpu, || unsafe { ex(&gpu, true, false, v, d, r, y, v, x, d, w, d, f32t, f32t) });
        let t3 = time(&gpu, || unsafe { ex(&gpu, false, true, r, v, d, x, d, w, d, y, v, f16t, f16t) });
        let t4 = time(&gpu, || unsafe { ex(&gpu, false, false, r, d, v, y, v, w, d, x, d, f16t, f16t) });
        println!("head R={r:4}: f32 logits {:5.2} dh {:5.2} dE {:5.2} | f16 logits {:5.2} dh {:5.2} TFLOPS", gf / t, gf / t2, gf / t5, gf / t3, gf / t4);
    }
}
