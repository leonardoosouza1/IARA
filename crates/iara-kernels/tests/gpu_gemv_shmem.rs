//! `gemv_shmem_f32` at the sizes `Linear::forward` calls it with (k up to 5120,
//! above the 4096 its old comment named) against an f64 CPU oracle, and the
//! host-side LDS check that refuses k > 16384 before any launch.
//!
//! `cargo test -p iara-kernels --features gpu-tests --release --test gpu_gemv_shmem -- --test-threads 1`
#![cfg(feature = "gpu-tests")]

use iara_hip::dispatch::{GpuContext, GpuPtr};

fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

#[test]
fn gemv_shmem_matches_the_oracle_up_to_k_5120_and_refuses_too_large_k() {
    let mut gpu = GpuContext::new(0, iara_kernels::MODULES, iara_kernels::WAVE_SIZE).expect("gpu");
    let n = 96usize;
    for k in [896usize, 4096, 4864, 5120] {
        let (x, w, bias) = (values(k, 1), values(n * k, 2), values(n, 3));
        let (dx, dw, db, dy) = (gpu.alloc_f32(k).unwrap(), gpu.alloc_f32(n * k).unwrap(), gpu.alloc_f32(n).unwrap(), gpu.alloc_f32(n).unwrap());
        let mut y = vec![0f32; n];
        unsafe {
            gpu.copy_h2d(&x, dx).unwrap();
            gpu.copy_h2d(&w, dw).unwrap();
            gpu.copy_h2d(&bias, db).unwrap();
            gpu.gemv_shmem_f32(dx, dw, db, dy, n, k).expect("launch");
            gpu.synchronize().unwrap();
            gpu.copy_d2h(dy, &mut y).unwrap();
        }
        let mut worst = 0f64;
        for r in 0..n {
            let want: f64 = bias[r] as f64 + (0..k).map(|j| w[r * k + j] as f64 * x[j] as f64).sum::<f64>();
            worst = worst.max((y[r] as f64 - want).abs());
        }
        println!("RESULT gemv_shmem k={k} max_abs_err={worst:.3e}");
        assert!(worst < 1e-3, "k={k}: max abs error {worst:.3e}");
        unsafe {
            for p in [dx, dw, db, dy] {
                gpu.free(p).unwrap();
            }
        }
    }

    // 16385 floats do not fit the 64 KB of LDS: refused before any launch.
    iara_hip::reset_launch_count();
    let null = GpuPtr(std::ptr::null_mut());
    let refused = unsafe { gpu.gemv_shmem_f32(null, null, null, null, 4, 16_385) };
    assert!(refused.is_err(), "k=16385 was not refused");
    assert_eq!(iara_hip::launch_count(), 0, "a refused call launched a kernel");
}
