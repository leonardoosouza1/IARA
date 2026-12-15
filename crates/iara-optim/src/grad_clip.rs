//! Gradient clipping by global L2 norm.
//!
//! Uses the two-phase pipeline from `iara-kernels/adam.hip`:
//!
//! 1. `sumsq_partial_f32` — block-level partial sums of squared gradients.
//! 2. `clip_scale_f32` — reduce partials, compute global norm, and derive a
//!    scale factor `min(1, max_norm / (norm + 1e-6))`.
//!
//! The resulting scale factor is stored on the device and can be fed directly
//! into `adamw_f32` (the host-computed variant) without a D2H copy.

use crate::adam::Param;

/// Number of thread blocks used for the partial sumsq reduction.
///
/// Must be fixed (deterministic) — the `clip_scale_f32` kernel sums exactly
/// `NUM_PARTIAL_BLOCKS` values.
const NUM_PARTIAL_BLOCKS: u32 = 128;

/// Block size for the sumsq reduction kernel.
const BLOCK_SIZE: u32 = 256;

/// Compute the global L2 norm of all gradients.
///
/// Returns the scalar norm value (requires a D2H copy of the result).
///
/// Internally launches `sumsq_partial_f32` once per parameter, accumulating
/// partial sums in a device buffer, then `clip_scale_f32` to reduce them
/// and compute `sqrt(sum)`.
pub fn global_norm(params: &[Param]) -> f32 {
    let _ = (params, NUM_PARTIAL_BLOCKS, BLOCK_SIZE);
    // Pipeline:
    // 1. Allocate partial buffer: DeviceBuffer<f32>::alloc(NUM_PARTIAL_BLOCKS)
    // 2. Zero the partial buffer
    // 3. For each param:
    //      sumsq_partial_f32<<<NUM_PARTIAL_BLOCKS, BLOCK_SIZE>>>(
    //          p.g.as_f32_ptr(), partial.as_mut_ptr(), p.g.len() as i32
    //      )
    //    Note: partials accumulate across params (need to add, not overwrite).
    //    Option A: zero partials once, launch sumsq per param, sum on host.
    //    Option B: flatten all grads into one contiguous buffer (expensive).
    //    Going with A: accumulate host-side partial sums.
    //
    // 4. Allocate output buffer: DeviceBuffer<f32>::alloc(2)
    //      clip_scale_f32<<<1, 1024>>>(partial.ptr, out.ptr, NUM_PARTIAL_BLOCKS, 0.0)
    //      (clip=0 means just compute norm, scale=1.0 always)
    //
    // 5. D2H copy out[0] = norm
    todo!("global_norm: sumsq_partial_f32 + clip_scale_f32 kernel dispatch")
}

/// Clip all gradients by global norm if the norm exceeds `max_norm`.
///
/// Launches the sumsq -> clip_scale pipeline. If the global norm is at most
/// `max_norm`, gradients are left untouched. Otherwise, each gradient element
/// is scaled by `max_norm / (norm + 1e-6)`.
///
/// Returns the global gradient norm (before clipping).
pub fn clip_by_global_norm(params: &mut [Param], max_norm: f32) -> f32 {
    let _ = (params, max_norm, NUM_PARTIAL_BLOCKS, BLOCK_SIZE);
    // Pipeline:
    // 1. sumsq_partial_f32 for each param's gradient
    // 2. clip_scale_f32 with clip = max_norm → out[0]=norm, out[1]=scale
    // 3. If scale < 1.0, scale each gradient:
    //      scale_f32<<<grid, block>>>(p.g.ptr, p.g.ptr, scale, n)
    //    OR: pass out (which contains the scale at [1]) into adamw_f32 later.
    //
    // For the standalone API, apply the scale immediately:
    //   for each param:
    //     scale_f32<<<grid, 256>>>(g.ptr, g.ptr, scale, n)
    //
    // Return norm (D2H copy of out[0]).
    todo!("clip_by_global_norm: sumsq + clip_scale + scale kernel dispatch")
}

/// Compute clip scale factor on the device without applying it.
///
/// Returns a device buffer where `[0] = norm` and `[1] = scale factor`.
/// This can be passed directly to `adamw_f32`'s `gs` argument for a fully
/// fused clip + update (no extra D2H round-trip).
///
/// Used internally by training loops that prefer the fused
/// `clip_scale -> adamw_f32` path.
pub fn clip_scale_on_device(params: &[Param], max_norm: f32) {
    let _ = (params, max_norm, NUM_PARTIAL_BLOCKS, BLOCK_SIZE);
    // Pipeline:
    // 1. sumsq_partial_f32 per param → partial buffer
    // 2. clip_scale_f32<<<1, 1024>>>(partial, out, n_partials, max_norm)
    // 3. Return the DeviceBuffer<f32> (len=2)
    todo!("clip_scale_on_device: sumsq + clip_scale kernel dispatch")
}
