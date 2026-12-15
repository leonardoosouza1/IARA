// activation.hip — Non-linear activations: GELU (tanh & erf approximations),
// SiLU, SwiGLU — forward and backward.
//
// All kernels use grid-stride loops. No wave primitives needed.
#include "common.h"

// ---- GELU tanh approximation ----
// gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

__device__ __forceinline__ float gelu_tanh(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    return 0.5f * x * (1.f + tanhf(k * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void gelu_tanh_fwd_f32(const float* __restrict__ z, float* __restrict__ a, int n) {
    GS_LOOP(i, n) a[i] = gelu_tanh(z[i]);
}

extern "C" __global__ void gelu_tanh_bwd_f32(const float* __restrict__ z, const float* __restrict__ da,
                                             float* __restrict__ dz, int n) {
    GS_LOOP(i, n) {
        float v  = z[i];
        const float k = 0.7978845608028654f;
        float u  = k * (v + 0.044715f * v * v * v);
        float th = tanhf(u);
        float du = k * (1.f + 3.f * 0.044715f * v * v);
        float gr = 0.5f * (1.f + th) + 0.5f * v * (1.f - th * th) * du;
        dz[i] = da[i] * gr;
    }
}

// ---- GELU erf (exact) approximation ----
// gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))

__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.f + erff(x * 0.70710678118654752f));
}

extern "C" __global__ void gelu_erf_fwd_f32(const float* __restrict__ z, float* __restrict__ a, int n) {
    GS_LOOP(i, n) a[i] = gelu_erf(z[i]);
}

// gelu'(x) = Phi(x) + x * phi(x), where Phi = CDF, phi = PDF of N(0,1)
extern "C" __global__ void gelu_erf_bwd_f32(const float* __restrict__ z, float* __restrict__ da, int n) {
    GS_LOOP(i, n) {
        float v   = z[i];
        float cdf = 0.5f * (1.f + erff(v * 0.70710678118654752f));
        float pdf = 0.39894228040143268f * expf(-0.5f * v * v);  // 1/sqrt(2*pi) * exp(...)
        da[i] *= cdf + v * pdf;
    }
}

// ---- Fused bias + GELU (erf) ----
// f[r,c] += bias[c] (pre-activation saved as tape); g = gelu_erf(f).
extern "C" __global__ void bias_gelu_fwd_f32(float* __restrict__ f, const float* __restrict__ bias,
                                             float* __restrict__ g, int rows, int cols) {
    int n = rows * cols;
    GS_LOOP(i, n) {
        float v = f[i] + bias[i % cols];
        f[i] = v;        // save pre-activation
        g[i] = gelu_erf(v);
    }
}

// ---- SiLU (Swish) ----
// silu(x) = x * sigmoid(x)

extern "C" __global__ void silu_fwd_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
    GS_LOOP(i, n) {
        float s = 1.f / (1.f + expf(-x[i]));
        y[i] = x[i] * s;
    }
}

extern "C" __global__ void silu_bwd_f32(const float* __restrict__ x, const float* __restrict__ dy,
                                        float* __restrict__ dx, int n) {
    GS_LOOP(i, n) {
        float s = 1.f / (1.f + expf(-x[i]));
        // d/dx silu(x) = s + x * s * (1 - s) = s * (1 + x * (1 - s))
        dx[i] = dy[i] * s * (1.f + x[i] * (1.f - s));
    }
}

// ---- SwiGLU ----
// a = silu(z1) * z3
extern "C" __global__ void swiglu_fwd_f32(const float* __restrict__ z1, const float* __restrict__ z3,
                                          float* __restrict__ a, int n) {
    GS_LOOP(i, n) {
        float s = 1.f / (1.f + expf(-z1[i]));
        a[i] = z1[i] * s * z3[i];
    }
}

// dz1 = da * z3 * (sigma + z1 * sigma * (1 - sigma))
// dz3 = da * silu(z1)
extern "C" __global__ void swiglu_bwd_f32(const float* __restrict__ z1, const float* __restrict__ z3,
                                          const float* __restrict__ da,
                                          float* __restrict__ dz1, float* __restrict__ dz3, int n) {
    GS_LOOP(i, n) {
        float s    = 1.f / (1.f + expf(-z1[i]));
        float silu = z1[i] * s;
        dz3[i] = da[i] * silu;
        dz1[i] = da[i] * z3[i] * (s + z1[i] * s * (1.f - s));
    }
}
