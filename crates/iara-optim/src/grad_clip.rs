//! Gradient clipping by global L2 norm.
//!
//! Uses the two-phase pipeline from `iara-kernels/adam.hip`:
//!
//! 1. `sumsq_partial_f32` — block-level partial sums of squared gradients.
//! 2. `clip_scale_f32` — reduce partials, compute global norm, and derive a
//!    scale factor `min(1, max_norm / (norm + 1e-6))`.
//!
//! The scale factor is computed on the device; the functions of this file still
//! copy the partial sums and the norm back to the host (one D2H per parameter
//! plus one for the result).

use std::ffi::c_void;

use iara_hip::dispatch::{GpuContext, GpuPtr};

use crate::adam::Param;

/// Number of thread blocks used for the partial sumsq reduction.
///
/// Must be fixed (deterministic) — the `clip_scale_f32` kernel sums exactly
/// `NUM_PARTIAL_BLOCKS` values.
const NUM_PARTIAL_BLOCKS: u32 = 128;

/// Compute the global L2 norm of all gradients.
///
/// Returns the scalar norm value (requires a D2H copy of the result).
///
/// For each parameter, launches `sumsq_partial_f32` into a shared partial
/// buffer, then sums partials host-side across parameters, writes the total
/// back, and runs `clip_scale_f32` to get the final norm.
pub fn global_norm(params: &[Param], gpu: &mut GpuContext) -> f32 {
    let partial = gpu.alloc_f32(NUM_PARTIAL_BLOCKS as usize)
        .expect("alloc partial buffer");
    let out = gpu.alloc_f32(2).expect("alloc clip output buffer");

    let mut total_partials = vec![0.0f32; NUM_PARTIAL_BLOCKS as usize];

    for p in params {
        let n = p.g.len();
        if n == 0 { continue; }
        let g_ptr = GpuPtr(p.g.as_f32_ptr() as *mut c_void);

        unsafe {
            gpu.fill_f32(partial, 0.0, NUM_PARTIAL_BLOCKS as usize)
                .expect("zero partial buffer");
            gpu.sumsq_partial(g_ptr, partial, n, NUM_PARTIAL_BLOCKS)
                .expect("sumsq_partial_f32 dispatch");
        }

        let mut part_host = vec![0.0f32; NUM_PARTIAL_BLOCKS as usize];
        unsafe {
            gpu.copy_d2h(partial, &mut part_host).expect("D2H partial");
        }
        for (t, h) in total_partials.iter_mut().zip(part_host.iter()) {
            *t += h;
        }
    }

    // Write accumulated partials back to device and run clip_scale with clip=0 (norm only).
    unsafe {
        gpu.copy_h2d(&total_partials, partial).expect("H2D total partials");
        gpu.clip_scale(partial, out, NUM_PARTIAL_BLOCKS, 0.0)
            .expect("clip_scale_f32 dispatch");
    }

    let mut result = [0.0f32; 2];
    unsafe { gpu.copy_d2h(out, &mut result).expect("D2H norm result"); }
    unsafe {
        let _ = gpu.free(partial);
        let _ = gpu.free(out);
    }
    result[0]
}

/// Clip all gradients by global norm if the norm exceeds `max_norm`.
///
/// Launches the sumsq -> clip_scale pipeline. If the global norm is at most
/// `max_norm`, gradients are left untouched. Otherwise, each gradient element
/// is scaled by `max_norm / (norm + 1e-6)`.
///
/// Returns the global gradient norm (before clipping).
pub fn clip_by_global_norm(params: &mut [Param], max_norm: f32, gpu: &mut GpuContext) -> f32 {
    let partial = gpu.alloc_f32(NUM_PARTIAL_BLOCKS as usize)
        .expect("alloc partial buffer");
    let out = gpu.alloc_f32(2).expect("alloc clip output buffer");

    let mut total_partials = vec![0.0f32; NUM_PARTIAL_BLOCKS as usize];

    for p in params.iter() {
        let n = p.g.len();
        if n == 0 { continue; }
        let g_ptr = GpuPtr(p.g.as_f32_ptr() as *mut c_void);

        unsafe {
            gpu.fill_f32(partial, 0.0, NUM_PARTIAL_BLOCKS as usize)
                .expect("zero partial buffer");
            gpu.sumsq_partial(g_ptr, partial, n, NUM_PARTIAL_BLOCKS)
                .expect("sumsq_partial_f32 dispatch");
        }

        let mut part_host = vec![0.0f32; NUM_PARTIAL_BLOCKS as usize];
        unsafe {
            gpu.copy_d2h(partial, &mut part_host).expect("D2H partial");
        }
        for (t, h) in total_partials.iter_mut().zip(part_host.iter()) {
            *t += h;
        }
    }

    unsafe {
        gpu.copy_h2d(&total_partials, partial).expect("H2D total partials");
        gpu.clip_scale(partial, out, NUM_PARTIAL_BLOCKS, max_norm)
            .expect("clip_scale_f32 dispatch");
    }

    let mut result = [0.0f32; 2];
    unsafe { gpu.copy_d2h(out, &mut result).expect("D2H clip result"); }

    let norm = result[0];
    let scale = result[1];

    // If scale < 1.0, the norm exceeded max_norm. Scale each gradient in-place.
    if scale < 1.0 {
        for p in params.iter_mut() {
            let n = p.g.len();
            if n == 0 { continue; }
            let g_ptr = GpuPtr(p.g.as_f32_ptr_mut() as *mut c_void);
            unsafe {
                gpu.scale_f32(g_ptr, g_ptr, scale, n)
                    .expect("scale_f32 (grad clip) dispatch");
            }
        }
    }

    unsafe {
        let _ = gpu.free(partial);
        let _ = gpu.free(out);
    }
    norm
}
