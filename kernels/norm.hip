// norm.hip — LayerNorm and RMSNorm forward + backward.
//
// Block-parallel versions: one block per row, threads cooperate across the
// dimension d using wave/block reductions. Works for any d.
// Deterministic: fixed summation order, no atomics.
#include "common.h"

// ---- LayerNorm forward ----
// y = (x - mean) * rstd * w + b, eps inside sqrt. One block per row.
// Saves mean and rstd for the backward pass.
extern "C" __global__ void ln_fwd_f32(const float* __restrict__ x, float* __restrict__ y,
                                      const float* __restrict__ w, const float* __restrict__ b,
                                      float* __restrict__ mean_out, float* __restrict__ rstd_out,
                                      int rows, int D, float eps) {
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * D;

    // mean
    float s = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s += xr[d];
    float mean = block_sum_f32(s, sh) / (float)D;

    // variance
    float q = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float c = xr[d] - mean;
        q += c * c;
    }
    float var  = block_sum_f32(q, sh) / (float)D;
    float rstd = rsqrtf(var + eps);

    // normalize
    float* yr = y + (size_t)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        yr[d] = (xr[d] - mean) * rstd * w[d] + b[d];

    if (threadIdx.x == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }
}

// ---- LayerNorm backward ----
// One block per row. Computes dx and prod (= dy * xhat) for column-summing into dw/db.
//   dx = rstd * (g - mean(g) - xhat * mean(g * xhat))
//   prod[r, d] = dy[r, d] * xhat[r, d]
// When acc != 0, dx is accumulated (dx += ...) instead of written.
extern "C" __global__ void ln_bwd_f32(const float* __restrict__ dy, const float* __restrict__ x,
                                      const float* __restrict__ mean, const float* __restrict__ rstd,
                                      const float* __restrict__ w, float* __restrict__ dx,
                                      float* __restrict__ prod, int rows, int D, int acc) {
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* dyr = dy + (size_t)row * D;
    const float* xr  = x  + (size_t)row * D;
    float mu = mean[row], rs = rstd[row];

    float s1 = 0.f, s2 = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xh = (xr[d] - mu) * rs;
        float g  = dyr[d] * w[d];
        s1 += g;
        s2 += g * xh;
    }
    float m1 = block_sum_f32(s1, sh) / (float)D;
    float m2 = block_sum_f32(s2, sh) / (float)D;

    float* dxr = dx   + (size_t)row * D;
    float* pr  = prod + (size_t)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xh = (xr[d] - mu) * rs;
        float g  = dyr[d] * w[d];
        float v  = rs * (g - m1 - xh * m2);
        dxr[d] = acc ? dxr[d] + v : v;
        pr[d]  = dyr[d] * xh;
    }
}

// ---- RMSNorm forward ----
// y = x * rstd * g, rstd = 1 / sqrt(mean(x^2) + eps). One block per row.
extern "C" __global__ void rms_norm_fwd_f32(const float* __restrict__ x, float* __restrict__ y,
                                            const float* __restrict__ g,
                                            float* __restrict__ rstd_out,
                                            int rows, int D, float eps) {
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * D;

    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += xr[d] * xr[d];
    float ms  = block_sum_f32(ss, sh) / (float)D;
    float rs  = rsqrtf(ms + eps);

    float* yr = y + (size_t)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        yr[d] = xr[d] * rs * g[d];

    if (threadIdx.x == 0) rstd_out[row] = rs;
}

// ---- RMSNorm backward (dx) ----
// dx = rstd * (dy * g - xhat * mean(dy * g * xhat)), where xhat = x * rstd.
// When acc != 0, dx is accumulated.
extern "C" __global__ void rms_norm_bwd_f32(const float* __restrict__ dy, const float* __restrict__ x,
                                            const float* __restrict__ g, const float* __restrict__ rstd,
                                            float* __restrict__ dx, int rows, int D, int acc) {
    __shared__ float sh[32];
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr  = x  + (size_t)row * D;
    const float* dyr = dy + (size_t)row * D;
    float rs = rstd[row];

    // mean(dxh * xh) where dxh = dy * g, xh = x * rstd
    float s2 = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xh  = xr[d] * rs;
        float dxh = dyr[d] * g[d];
        s2 += dxh * xh;
    }
    float m2 = block_sum_f32(s2, sh) / (float)D;

    float* dxr = dx + (size_t)row * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float xh  = xr[d] * rs;
        float dxh = dyr[d] * g[d];
        float v   = rs * (dxh - xh * m2);
        dxr[d] = acc ? dxr[d] + v : v;
    }
}

// ---- Gain/bias gradients (column sums) ----
// dg[c] = sum_r dy[r,c] * xhat[r,c], db[c] = sum_r dy[r,c].
// Works for both LayerNorm and RMSNorm: for RMSNorm pass mean = NULL (treated as 0).
// db may be NULL (RMSNorm has no bias).
extern "C" __global__ void norm_bwd_gb_f32(const float* __restrict__ dy, const float* __restrict__ x,
                                           const float* __restrict__ mean, const float* __restrict__ rstd,
                                           float* __restrict__ dg, float* __restrict__ db,
                                           int rows, int D) {
    GS_LOOP(c, D) {
        float sg = 0.f, sb = 0.f;
        for (int r = 0; r < rows; r++) {
            float mu = mean ? mean[r] : 0.f;
            float xh = (x[(size_t)r * D + c] - mu) * rstd[r];
            float g  = dy[(size_t)r * D + c];
            sg += g * xh;
            sb += g;
        }
        dg[c] = sg;
        if (db) db[c] = sb;
    }
}
