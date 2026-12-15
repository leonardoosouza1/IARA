// elementwise.hip — Basic element-wise operations: fill, copy, add, mul, scale,
// axpy, bias-add, column-sum, sigmoid, tanh, bf16<->f32 casts, RNG init.
//
// All kernels use grid-stride loops: any launch geometry is correct.
// No atomics; deterministic summation order in col_sum.
#include "common.h"

// ---- basic arithmetic ----

extern "C" __global__ void fill_f32(float* __restrict__ y, float v, int n) {
    GS_LOOP(i, n) y[i] = v;
}

extern "C" __global__ void copy_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] = x[i];
}

// y = a + b (element-wise)
extern "C" __global__ void add_f32(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] = a[i] + b[i];
}

// y = a * b (element-wise)
extern "C" __global__ void mul_f32(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] = a[i] * b[i];
}

// y = alpha * x (scale + copy)
extern "C" __global__ void scale_f32(const float* __restrict__ x, float* __restrict__ y, float alpha, int n) {
    GS_LOOP(i, n) y[i] = alpha * x[i];
}

// y += alpha * x
extern "C" __global__ void axpy_f32(float alpha, const float* __restrict__ x, float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] += alpha * x[i];
}

// y[r, c] += b[c] for row-major [rows, cols]
extern "C" __global__ void bias_add_f32(float* __restrict__ y, const float* __restrict__ b, int rows, int cols) {
    int n = rows * cols;
    GS_LOOP(i, n) y[i] += b[i % cols];
}

// out[c] = sum_r x[r, c] — deterministic (fixed row order, no atomics)
extern "C" __global__ void col_sum_f32(const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    GS_LOOP(c, cols) {
        float s = 0.f;
        for (int r = 0; r < rows; r++) s += x[(size_t)r * cols + c];
        out[c] = s;
    }
}

// ---- non-linear element-wise ----

__device__ __forceinline__ float safe_sigmoid(float x) {
    if (x >= 0.f) {
        float e = expf(-x);
        return 1.f / (1.f + e);
    }
    float e = expf(x);
    return e / (1.f + e);
}

extern "C" __global__ void sigmoid_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] = safe_sigmoid(x[i]);
}

extern "C" __global__ void tanh_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] = tanhf(x[i]);
}

// ---- bf16 <-> f32 casts ----

// Convert n bf16 values (packed as uint16) to f32.
extern "C" __global__ void bf16_to_f32(const unsigned short* __restrict__ src,
                                       float* __restrict__ dst, int n) {
    GS_LOOP(i, n) {
        unsigned int bits = (unsigned int)src[i] << 16;
        dst[i] = __uint_as_float(bits);
    }
}

// Convert n f32 values to bf16 (round-to-nearest-even).
extern "C" __global__ void f32_to_bf16(const float* __restrict__ src,
                                       unsigned short* __restrict__ dst, int n) {
    GS_LOOP(i, n) {
        unsigned int bits = __float_as_uint(src[i]);
        // Round to nearest even: add rounding bias + tie-to-even adjustment.
        unsigned int rounding_bias = ((bits >> 16) & 1) + 0x7FFFu;
        dst[i] = (unsigned short)((bits + rounding_bias) >> 16);
    }
}

// ---- deterministic RNG for weight init ----

__device__ __forceinline__ unsigned long long splitmix64(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// p[i] = stdv * N(0,1), counter-based: (seed, tensor_id, i) -> deterministic.
extern "C" __global__ void init_normal_f32(float* p, int n, unsigned int seed_lo, unsigned int seed_hi,
                                           unsigned int tensor_id, float stdv) {
    unsigned long long seed = ((unsigned long long)seed_hi << 32) | seed_lo;
    GS_LOOP(i, n) {
        unsigned long long h  = splitmix64(seed ^ splitmix64(((unsigned long long)tensor_id << 32) | (unsigned int)i));
        unsigned long long h2 = splitmix64(h);
        double u1 = ((double)(h  >> 11) + 1.0) * (1.0 / 9007199254740993.0);  // (0, 1]
        double u2 = ((double)(h2 >> 11))        * (1.0 / 9007199254740992.0);  // [0, 1)
        double z  = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
        p[i] = (float)(z * (double)stdv);
    }
}
