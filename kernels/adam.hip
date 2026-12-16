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
extern "C" __global__ __launch_bounds__(256, 4)
void adam_step_f32(float* __restrict__ p, const float* __restrict__ g,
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
extern "C" __global__ __launch_bounds__(256, 4)
void adamw_f32(float* __restrict__ p, const float* __restrict__ g,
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

// ---- Fused AdamW (128-bit vectorized) ----
// Reads 4 tensors (grad, weight, m, v), writes 3 (weight, m, v) in one pass.
// 128-bit loads = 4x bandwidth for the most memory-bound kernel in training.
// Host pre-computes: bc1 = 1 - beta1^t, bc2 = 1 - beta2^t.
extern "C" __global__ __launch_bounds__(256, 4)
void adamw_fused_f32(float* __restrict__ p, const float* __restrict__ g,
                     float* __restrict__ m, float* __restrict__ v, int n,
                     float lr, float b1, float b2, float eps, float wd,
                     float bc1, float bc2) {
    float step_size = lr / bc1;
    float sbc2      = sqrtf(bc2);
    float decay     = 1.f - lr * wd;
    float ob1       = 1.f - b1;
    float ob2       = 1.f - b2;
    int n4 = n & ~3;

    GS_LOOP_VEC4(i, n4) {
        float4 vg = load_float4(g + i);
        float4 vp = load_float4(p + i);
        float4 vm = load_float4(m + i);
        float4 vv = load_float4(v + i);

        // m = beta1 * m + (1 - beta1) * grad
        float m0 = b1 * vm.x + ob1 * vg.x;
        float m1 = b1 * vm.y + ob1 * vg.y;
        float m2 = b1 * vm.z + ob1 * vg.z;
        float m3 = b1 * vm.w + ob1 * vg.w;

        // v = beta2 * v + (1 - beta2) * grad^2
        float v0 = b2 * vv.x + ob2 * vg.x * vg.x;
        float v1 = b2 * vv.y + ob2 * vg.y * vg.y;
        float v2 = b2 * vv.z + ob2 * vg.z * vg.z;
        float v3 = b2 * vv.w + ob2 * vg.w * vg.w;

        // weight = weight * decay - step_size * m_hat / (sqrt(v_hat) + eps)
        float p0 = vp.x * decay - step_size * m0 / (sqrtf(v0) / sbc2 + eps);
        float p1 = vp.y * decay - step_size * m1 / (sqrtf(v1) / sbc2 + eps);
        float p2 = vp.z * decay - step_size * m2 / (sqrtf(v2) / sbc2 + eps);
        float p3 = vp.w * decay - step_size * m3 / (sqrtf(v3) / sbc2 + eps);

        store_float4(m + i, {m0, m1, m2, m3});
        store_float4(v + i, {v0, v1, v2, v3});
        store_float4(p + i, {p0, p1, p2, p3});
    }

    // Scalar tail
    GS_LOOP(i, n) {
        if (i >= n4) {
            float gi = g[i];
            float mi = b1 * m[i] + ob1 * gi;
            float vi = b2 * v[i] + ob2 * gi * gi;
            m[i] = mi;
            v[i] = vi;
            p[i] = p[i] * decay - step_size * mi / (sqrtf(vi) / sbc2 + eps);
        }
    }
}

// ---- Vectorized AdamW with host-computed corrections and gradient scale ----
extern "C" __global__ __launch_bounds__(256, 4)
void adamw_f32_v4(float* __restrict__ p, const float* __restrict__ g,
                  float* __restrict__ m, float* __restrict__ v,
                  const float* __restrict__ gs, int n,
                  float step_size, float sbc2, float decay,
                  float b1, float b2, float eps) {
    float sc  = gs[1];
    float ob1 = 1.f - b1;
    float ob2 = 1.f - b2;
    int n4 = n & ~3;

    GS_LOOP_VEC4(i, n4) {
        float4 vg = load_float4(g + i);
        float4 vp = load_float4(p + i);
        float4 vm = load_float4(m + i);
        float4 vv = load_float4(v + i);

        float g0 = vg.x * sc, g1 = vg.y * sc, g2 = vg.z * sc, g3 = vg.w * sc;
        float m0 = b1*vm.x + ob1*g0, m1 = b1*vm.y + ob1*g1;
        float m2 = b1*vm.z + ob1*g2, m3 = b1*vm.w + ob1*g3;
        float v0 = b2*vv.x + ob2*g0*g0, v1 = b2*vv.y + ob2*g1*g1;
        float v2 = b2*vv.z + ob2*g2*g2, v3 = b2*vv.w + ob2*g3*g3;

        store_float4(m + i, {m0, m1, m2, m3});
        store_float4(v + i, {v0, v1, v2, v3});
        store_float4(p + i, {vp.x*decay - step_size*m0/(sqrtf(v0)/sbc2+eps),
                             vp.y*decay - step_size*m1/(sqrtf(v1)/sbc2+eps),
                             vp.z*decay - step_size*m2/(sqrtf(v2)/sbc2+eps),
                             vp.w*decay - step_size*m3/(sqrtf(v3)/sbc2+eps)});
    }

    GS_LOOP(i, n) {
        if (i >= n4) {
            float gi = g[i] * sc;
            float mi = b1 * m[i] + ob1 * gi;
            float vi = b2 * v[i] + ob2 * gi * gi;
            m[i] = mi;
            v[i] = vi;
            p[i] = p[i] * decay - step_size * mi / (sqrtf(vi) / sbc2 + eps);
        }
    }
}

// ---- Vectorized anchor pull ----
extern "C" __global__ __launch_bounds__(256, 4)
void anchor_f32_v4(float* __restrict__ p, const float* __restrict__ p0,
                   int n, float keep) {
    int n4 = n & ~3;
    GS_LOOP_VEC4(i, n4) {
        float4 vp  = load_float4(p + i);
        float4 vp0 = load_float4(p0 + i);
        store_float4(p + i, {vp0.x + (vp.x - vp0.x)*keep,
                             vp0.y + (vp.y - vp0.y)*keep,
                             vp0.z + (vp.z - vp0.z)*keep,
                             vp0.w + (vp.w - vp0.w)*keep});
    }
    GS_LOOP(i, n) {
        if (i >= n4) {
            float d = p[i] - p0[i];
            p[i] = p0[i] + d * keep;
        }
    }
}

// ---- Gradient clipping: partial sum of squares ----
// part[blockIdx.x] = sum of x[i]^2 over this block's grid-stride share.
// Launch with a FIXED grid size for deterministic results.
extern "C" __global__ __launch_bounds__(256, 4)
void sumsq_partial_f32(const float* __restrict__ x, float* __restrict__ part, int n) {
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
extern "C" __global__ __launch_bounds__(256, 4)
void anchor_f32(float* __restrict__ p, const float* __restrict__ p0,
                                      int n, float keep) {
    GS_LOOP(i, n) {
        float d = p[i] - p0[i];
        p[i] = p0[i] + d * keep;
    }
}

// ---- Multi-tensor global gradient norm: per-block partial sums ----
// ptrs[q] / lens[q] describe n_tensors device buffers. Each block walks every
// tensor with the same grid-stride pattern, so the partition (and the
// summation order) depends only on the grid size: deterministic.
// part[blockIdx.x] = sum of squares seen by the block. Reduce with clip_scale_f32.
extern "C" __global__ __launch_bounds__(256, 4)
void multi_sumsq_partial_f32(const float* const* __restrict__ ptrs,
                             const int* __restrict__ lens,
                             int n_tensors, float* __restrict__ part) {
    __shared__ float sh[32];
    float s = 0.f;
    const int stride = gridDim.x * blockDim.x;
    for (int q = 0; q < n_tensors; q++) {
        const float* x = ptrs[q];
        const int n = lens[q];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            float v = x[i];
            s += v * v;
        }
    }
    s = block_sum_f32(s, sh);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// ---- Multi-tensor in-place scale by a device scalar ----
// x_q[i] *= sc[1] for every tensor (sc = clip_scale_f32 output). Skips the
// memory pass entirely when the scale is exactly 1 (norm below the limit).
extern "C" __global__ __launch_bounds__(256, 4)
void multi_scale_dev_f32(float* const* __restrict__ ptrs,
                         const int* __restrict__ lens,
                         int n_tensors, const float* __restrict__ sc) {
    const float a = sc[1];
    if (a == 1.f) return;
    const int stride = gridDim.x * blockDim.x;
    for (int q = 0; q < n_tensors; q++) {
        float* x = ptrs[q];
        const int n = lens[q];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) x[i] *= a;
    }
}
