// fused.hip — Fused kernels that eliminate kernel-launch overhead.
//
// Each fusion replaces 2-3 sequential launches with a single kernel,
// saving ~5-10 μs per eliminated launch on AMD GPUs. In a 24-layer
// transformer this adds up to 100+ launches eliminated per forward pass.
//
// All kernels: one block per row, 256 threads, deterministic.
#include "common.h"

// ═══════════════════════════════════════════════════════════════════
// 1. fused_rmsnorm_residual_f32
//
// Replaces: rms_norm_fwd(x → norm_out) + copy_d2d(x → residual)
// Into: one kernel that reads x once, writes both norm_out and residual.
//
// Used at the start of block 0 (before attention), where there is
// no prior residual to add — just norm + save.
//
// residual[r,:] = x[r,:]
// norm_out[r,:] = x[r,:] * rsqrt(mean(x[r,:]^2) + eps) * g[:]
// rstd_out[r]   = rsqrt(mean(x[r,:]^2) + eps)
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ __launch_bounds__(256, 4)
void fused_rmsnorm_residual_f32(
    const float* __restrict__ x,
    float* __restrict__ norm_out,
    float* __restrict__ residual,
    const float* __restrict__ g,
    float* __restrict__ rstd_out,
    int rows, int D, float eps)
{
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * D;

    // Pass 1: sum of squares for RMS
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        ss += v * v;
    }
    float ms = block_sum_f32(ss, sh) / (float)D;
    float rs = rsqrtf(ms + eps);

    // Pass 2: write normalized output AND copy residual
    float* nr = norm_out + (size_t)row * D;
    float* rr = residual + (size_t)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        rr[d] = v;              // save residual (was a separate D2D copy)
        nr[d] = v * rs * g[d];  // normalized output
    }

    if (threadIdx.x == 0) rstd_out[row] = rs;
}

// Vectorized variant (float4 loads/stores).
extern "C" __global__ __launch_bounds__(256, 4)
void fused_rmsnorm_residual_f32_v4(
    const float* __restrict__ x,
    float* __restrict__ norm_out,
    float* __restrict__ residual,
    const float* __restrict__ g,
    float* __restrict__ rstd_out,
    int rows, int D, float eps)
{
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * D;
    int D4 = D & ~3;

    // Pass 1: sum of squares — vectorized
    float ss = 0.f;
    for (int d = threadIdx.x * 4; d < D4; d += blockDim.x * 4) {
        float4 vx = load_float4(xr + d);
        ss += vx.x*vx.x + vx.y*vx.y + vx.z*vx.z + vx.w*vx.w;
    }
    for (int d = D4 + threadIdx.x; d < D; d += blockDim.x) ss += xr[d] * xr[d];
    float ms = block_sum_f32(ss, sh) / (float)D;
    float rs = rsqrtf(ms + eps);

    // Pass 2: write normalized output AND residual — vectorized
    float* nr = norm_out + (size_t)row * D;
    float* rr = residual + (size_t)row * D;
    for (int d = threadIdx.x * 4; d < D4; d += blockDim.x * 4) {
        float4 vx = load_float4(xr + d);
        float4 vg = load_float4(g + d);
        store_float4(rr + d, vx);  // residual = x
        float4 vn = {vx.x * rs * vg.x, vx.y * rs * vg.y,
                     vx.z * rs * vg.z, vx.w * rs * vg.w};
        store_float4(nr + d, vn);
    }
    for (int d = D4 + threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        rr[d] = v;
        nr[d] = v * rs * g[d];
    }

    if (threadIdx.x == 0) rstd_out[row] = rs;
}

// ═══════════════════════════════════════════════════════════════════
// 2. fused_residual_add_rmsnorm_f32
//
// Replaces: add_f32(x, residual, x) + rms_norm_fwd(x, norm_out) + copy_d2d(x, residual)
// Into: one kernel that does all three in a single pass.
//
// This is the dominant pattern in transformer forward passes:
// - After attention: x = attn_out + residual, then norm2(x), save residual for MLP
// - After MLP: x = mlp_out + residual, then norm1(x) of next block, save residual
//
// x[r,:] = x[r,:] + residual_in[r,:]           (residual add)
// residual_out[r,:] = x[r,:]                    (save for next connection)
// norm_out[r,:] = x[r,:] * rstd * g[:]          (RMSNorm)
// rstd_out[r] = rsqrt(mean(x_new^2) + eps)
//
// NOTE: residual_in and residual_out may point to the same buffer (they do
// in model.rs — both are self.bufs.residual). This is safe because we read
// residual_in and write residual_out for the same element in the same thread.
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ __launch_bounds__(256, 4)
void fused_residual_add_rmsnorm_f32(
    float* __restrict__ x,
    const float* __restrict__ residual_in,
    float* __restrict__ residual_out,
    float* __restrict__ norm_out,
    const float* __restrict__ g,
    float* __restrict__ rstd_out,
    int rows, int D, float eps)
{
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= rows) return;
    float* xr = x + (size_t)row * D;
    const float* ri = residual_in + (size_t)row * D;

    // Pass 1: add residual and compute sum of squares for RMS
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d] + ri[d];
        xr[d] = v;    // write back x = x + residual
        ss += v * v;
    }
    float ms = block_sum_f32(ss, sh) / (float)D;
    float rs = rsqrtf(ms + eps);

    // Pass 2: write normalized output AND save residual
    float* nr = norm_out + (size_t)row * D;
    float* ro = residual_out + (size_t)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        ro[d] = v;              // save new residual
        nr[d] = v * rs * g[d];  // normalized output
    }

    if (threadIdx.x == 0) rstd_out[row] = rs;
}

// Vectorized variant (float4).
extern "C" __global__ __launch_bounds__(256, 4)
void fused_residual_add_rmsnorm_f32_v4(
    float* __restrict__ x,
    const float* __restrict__ residual_in,
    float* __restrict__ residual_out,
    float* __restrict__ norm_out,
    const float* __restrict__ g,
    float* __restrict__ rstd_out,
    int rows, int D, float eps)
{
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= rows) return;
    float* xr = x + (size_t)row * D;
    const float* ri = residual_in + (size_t)row * D;
    int D4 = D & ~3;

    // Pass 1: add residual + sum of squares — vectorized
    float ss = 0.f;
    for (int d = threadIdx.x * 4; d < D4; d += blockDim.x * 4) {
        float4 vx = load_float4(xr + d);
        float4 vr = load_float4(ri + d);
        float4 vs = {vx.x + vr.x, vx.y + vr.y, vx.z + vr.z, vx.w + vr.w};
        store_float4(xr + d, vs);
        ss += vs.x*vs.x + vs.y*vs.y + vs.z*vs.z + vs.w*vs.w;
    }
    for (int d = D4 + threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d] + ri[d];
        xr[d] = v;
        ss += v * v;
    }
    float ms = block_sum_f32(ss, sh) / (float)D;
    float rs = rsqrtf(ms + eps);

    // Pass 2: normalize + save residual — vectorized
    float* nr = norm_out + (size_t)row * D;
    float* ro = residual_out + (size_t)row * D;
    for (int d = threadIdx.x * 4; d < D4; d += blockDim.x * 4) {
        float4 vx = load_float4(xr + d);
        float4 vg = load_float4(g + d);
        store_float4(ro + d, vx);  // save residual
        float4 vn = {vx.x * rs * vg.x, vx.y * rs * vg.y,
                     vx.z * rs * vg.z, vx.w * rs * vg.w};
        store_float4(nr + d, vn);
    }
    for (int d = D4 + threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        ro[d] = v;
        nr[d] = v * rs * g[d];
    }

    if (threadIdx.x == 0) rstd_out[row] = rs;
}

// ═══════════════════════════════════════════════════════════════════
// 3. fused_residual_add_f32
//
// Replaces: add_f32(x, residual, x) only.
// Used for the final residual add after the last MLP block (no subsequent norm).
// This is a simple element-wise add, same as add_f32 but reads x in-place.
// Keeping it here documents the pattern; model.rs can still use add_f32.
// ═══════════════════════════════════════════════════════════════════

// ═══════════════════════════════════════════════════════════════════
// 4. fused_swiglu_f32
//
// Replaces: copy_d2d(gate → pre_act) + swiglu_fwd(gate, up → out)
// Into: one kernel that saves gate pre-activation AND computes silu(gate)*up.
//
// pre_act[i] = gate[i]                (save for backward)
// out[i] = silu(gate[i]) * up[i]      (SwiGLU activation)
//
// Saves 1 launch per MLP block × 24 layers = 24 launches.
// ═══════════════════════════════════════════════════════════════════
extern "C" __global__ __launch_bounds__(256, 4)
void fused_swiglu_save_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    float* __restrict__ pre_act,
    int n)
{
    GS_LOOP(i, n) {
        float g = gate[i];
        pre_act[i] = g;                        // save gate for backward
        float s = 1.f / (1.f + expf(-g));
        out[i] = g * s * up[i];                // silu(gate) * up
    }
}

// Vectorized variant.
extern "C" __global__ __launch_bounds__(256, 4)
void fused_swiglu_save_f32_v4(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    float* __restrict__ pre_act,
    int n)
{
    int n4 = n & ~3;
    GS_LOOP_VEC4(i, n4) {
        float4 vg = load_float4(gate + i);
        float4 vu = load_float4(up + i);
        store_float4(pre_act + i, vg);  // save gate
        float s0 = 1.f / (1.f + expf(-vg.x));
        float s1 = 1.f / (1.f + expf(-vg.y));
        float s2 = 1.f / (1.f + expf(-vg.z));
        float s3 = 1.f / (1.f + expf(-vg.w));
        store_float4(out + i, {vg.x*s0*vu.x, vg.y*s1*vu.y,
                               vg.z*s2*vu.z, vg.w*s3*vu.w});
    }
    GS_LOOP(i, n) {
        if (i >= n4) {
            float g = gate[i];
            pre_act[i] = g;
            float s = 1.f / (1.f + expf(-g));
            out[i] = g * s * up[i];
        }
    }
}
