// adam.hip — AdamW optimizer: fused update, gradient clipping (sumsq + clip
// + update), step counter, and anchor pull.
//
// Two AdamW variants:
//   adam_step_f32  — device-side step counter, computes bias corrections internally
//   adamw_f32      — host-computed bias corrections, gradient scale from clip_scale
//
// Gradient clipping pipeline: sumsq_partial_f32 -> clip_scale_f32 -> adamw_f32
// Deterministic: fixed summation order in reductions.
#include "common.h"

// ---- Step counter (lives on device) ----
extern "C" __global__ void adam_tick_f32(float* step) {
    if (blockIdx.x == 0 && threadIdx.x == 0) step[0] += 1.f;
}

// ---- AdamW with device-side step counter ----
// Math (PyTorch AdamW, non-amsgrad):
//   t = step[0]; bc1 = 1 - b1^t; bc2 = 1 - b2^t
//   p *= (1 - lr * wd)
//   m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g^2
//   p -= (lr/bc1) * m / (sqrt(v)/sqrt(bc2) + eps)
extern "C" __global__ void adam_step_f32(float* __restrict__ p, const float* __restrict__ g,
                                         float* __restrict__ m, float* __restrict__ v,
                                         const float* __restrict__ step, int n,
                                         float lr, float b1, float b2, float eps, float wd) {
    float t         = step[0];
    float bc1       = 1.f - powf(b1, t);
    float bc2       = 1.f - powf(b2, t);
    float step_size = lr / bc1;
    float sbc2      = sqrtf(bc2);
    float decay     = 1.f - lr * wd;
    GS_LOOP(i, n) {
        float gi = g[i];
        float mi = b1 * m[i] + (1.f - b1) * gi;
        float vi = b2 * v[i] + (1.f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        p[i] = p[i] * decay - step_size * mi / (sqrtf(vi) / sbc2 + eps);
    }
}

// ---- AdamW with host-computed corrections and gradient scale ----
// gs[1] = gradient scale factor (from clip_scale_f32).
// step_size = lr / (1 - b1^t), sbc2 = sqrt(1 - b2^t), decay = 1 - lr * wd.
extern "C" __global__ void adamw_f32(float* __restrict__ p, const float* __restrict__ g,
                                     float* __restrict__ m, float* __restrict__ v,
                                     const float* __restrict__ gs, int n,
                                     float step_size, float sbc2, float decay,
                                     float b1, float b2, float eps) {
    float sc = gs[1];
    GS_LOOP(i, n) {
        float gi = g[i] * sc;
        float mi = b1 * m[i] + (1.f - b1) * gi;
        float vi = b2 * v[i] + (1.f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        p[i] = p[i] * decay - step_size * mi / (sqrtf(vi) / sbc2 + eps);
    }
}

// ---- Gradient clipping: partial sum of squares ----
// part[blockIdx.x] = sum of x[i]^2 over this block's grid-stride share.
// Launch with a FIXED grid size for deterministic results.
extern "C" __global__ void sumsq_partial_f32(const float* __restrict__ x, float* __restrict__ part, int n) {
    __shared__ float sh[32];
    float s = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        s += x[i] * x[i];
    s = block_sum_f32(s, sh);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// ---- Gradient clipping: compute norm and scale factor ----
// Sum np partials (one block of 1024, fixed order), then:
//   out[0] = global grad norm
//   out[1] = (clip > 0 && norm > clip) ? clip / (norm + 1e-6) : 1.0
extern "C" __global__ void clip_scale_f32(const float* __restrict__ part, float* __restrict__ out,
                                          int np, float clip) {
    __shared__ float sh[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < np; i += blockDim.x) s += part[i];
    s = block_sum_f32(s, sh);
    if (threadIdx.x == 0) {
        float nrm = sqrtf(s);
        out[0] = nrm;
        out[1] = (clip > 0.f && nrm > clip) ? clip / (nrm + 1e-6f) : 1.f;
    }
}

// ---- Anchor pull (decoupled, applied after AdamW update) ----
// p = p0 + (p - p0) * keep, where keep = 1 - alpha.
// alpha = 1 gives p = p0 exactly (infinite anchor strength).
extern "C" __global__ void anchor_f32(float* __restrict__ p, const float* __restrict__ p0,
                                      int n, float keep) {
    GS_LOOP(i, n) {
        float d = p[i] - p0[i];
        p[i] = p0[i] + d * keep;
    }
}
