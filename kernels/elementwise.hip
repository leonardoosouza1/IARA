// elementwise.hip — Basic element-wise operations: fill, copy, add, mul, scale,
// axpy, bias-add, column-sum, sigmoid, tanh, bf16<->f32 casts, RNG init.
//
// All kernels use grid-stride loops: any launch geometry is correct.
// No atomics; deterministic summation order in col_sum.
#include "common.h"

// ---- basic arithmetic ----

extern "C" __global__ __launch_bounds__(256, 4)
void fill_f32(float* __restrict__ y, float v, int n) {
    GS_LOOP(i, n) y[i] = v;
}

extern "C" __global__ __launch_bounds__(256, 4)
void copy_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] = x[i];
}

// y = a + b (element-wise)
extern "C" __global__ __launch_bounds__(256, 4)
void add_f32(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] = a[i] + b[i];
}

// y = a * b (element-wise)
extern "C" __global__ __launch_bounds__(256, 4)
void mul_f32(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] = a[i] * b[i];
}

// y = alpha * x (scale + copy)
extern "C" __global__ __launch_bounds__(256, 4)
void scale_f32(const float* __restrict__ x, float* __restrict__ y, float alpha, int n) {
    GS_LOOP(i, n) y[i] = alpha * x[i];
}

// y += alpha * x
extern "C" __global__ __launch_bounds__(256, 4)
void axpy_f32(float alpha, const float* __restrict__ x, float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] += alpha * x[i];
}

// y[r, c] += b[c] for row-major [rows, cols]
extern "C" __global__ __launch_bounds__(256, 4)
void bias_add_f32(float* __restrict__ y, const float* __restrict__ b, int rows, int cols) {
    int n = rows * cols;
    GS_LOOP(i, n) y[i] += b[i % cols];
}

// out[c] = sum_r x[r, c] — deterministic (fixed row order, no atomics)
extern "C" __global__ void col_sum_f32(const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    GS_LOOP(c, cols) {
        float s = 0.f;
        for (int r = 0; r < rows; r++) s += x[(size_t)r * cols + c];
        out[c] += s;
    }
}

// ---- vectorized (128-bit) variants ----
// Each thread loads/stores float4 (4 floats = 16 bytes = global_load_dwordx4).
// Scalar tail handles n % 4 != 0. Old scalar kernels above remain as fallbacks.

extern "C" __global__ __launch_bounds__(256, 4)
void fill_f32_v4(float* __restrict__ y, float v, int n) {
    int n4 = n & ~3;
    float4 vv = {v, v, v, v};
    GS_LOOP_VEC4(i, n4) store_float4(y + i, vv);
    GS_LOOP(i, n) { if (i >= n4) y[i] = v; }
}

extern "C" __global__ __launch_bounds__(256, 4)
void copy_f32_v4(const float* __restrict__ x, float* __restrict__ y, int n) {
    int n4 = n & ~3;
    GS_LOOP_VEC4(i, n4) store_float4(y + i, load_float4(x + i));
    GS_LOOP(i, n) { if (i >= n4) y[i] = x[i]; }
}

extern "C" __global__ __launch_bounds__(256, 4)
void add_f32_v4(const float* __restrict__ a, const float* __restrict__ b,
                float* __restrict__ y, int n) {
    int n4 = n & ~3;
    GS_LOOP_VEC4(i, n4) {
        float4 va = load_float4(a + i);
        float4 vb = load_float4(b + i);
        float4 vc = {va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w};
        store_float4(y + i, vc);
    }
    GS_LOOP(i, n) { if (i >= n4) y[i] = a[i] + b[i]; }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mul_f32_v4(const float* __restrict__ a, const float* __restrict__ b,
                float* __restrict__ y, int n) {
    int n4 = n & ~3;
    GS_LOOP_VEC4(i, n4) {
        float4 va = load_float4(a + i);
        float4 vb = load_float4(b + i);
        float4 vc = {va.x * vb.x, va.y * vb.y, va.z * vb.z, va.w * vb.w};
        store_float4(y + i, vc);
    }
    GS_LOOP(i, n) { if (i >= n4) y[i] = a[i] * b[i]; }
}

extern "C" __global__ __launch_bounds__(256, 4)
void scale_f32_v4(const float* __restrict__ x, float* __restrict__ y, float alpha, int n) {
    int n4 = n & ~3;
    GS_LOOP_VEC4(i, n4) {
        float4 vx = load_float4(x + i);
        float4 vy = {alpha * vx.x, alpha * vx.y, alpha * vx.z, alpha * vx.w};
        store_float4(y + i, vy);
    }
    GS_LOOP(i, n) { if (i >= n4) y[i] = alpha * x[i]; }
}

extern "C" __global__ __launch_bounds__(256, 4)
void axpy_f32_v4(float alpha, const float* __restrict__ x, float* __restrict__ y, int n) {
    int n4 = n & ~3;
    GS_LOOP_VEC4(i, n4) {
        float4 vx = load_float4(x + i);
        float4 vy = load_float4(y + i);
        float4 vr = {vy.x + alpha * vx.x, vy.y + alpha * vx.y,
                     vy.z + alpha * vx.z, vy.w + alpha * vx.w};
        store_float4(y + i, vr);
    }
    GS_LOOP(i, n) { if (i >= n4) y[i] += alpha * x[i]; }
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

extern "C" __global__ __launch_bounds__(256, 4)
void sigmoid_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] = safe_sigmoid(x[i]);
}

extern "C" __global__ __launch_bounds__(256, 4)
void tanh_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
    GS_LOOP(i, n) y[i] = tanhf(x[i]);
}

// ---- bf16 <-> f32 casts ----

// Convert n bf16 values (packed as uint16) to f32.
extern "C" __global__ __launch_bounds__(256, 4)
void bf16_to_f32(const unsigned short* __restrict__ src,
                                       float* __restrict__ dst, int n) {
    GS_LOOP(i, n) {
        unsigned int bits = (unsigned int)src[i] << 16;
        dst[i] = __uint_as_float(bits);
    }
}

// Convert n f32 values to bf16 (round-to-nearest-even).
extern "C" __global__ __launch_bounds__(256, 4)
void f32_to_bf16(const float* __restrict__ src,
                                       unsigned short* __restrict__ dst, int n) {
    GS_LOOP(i, n) {
        unsigned int bits = __float_as_uint(src[i]);
        // Preserve NaN: if exponent is all-ones and mantissa is non-zero,
        // keep the NaN payload instead of rounding (which could overflow
        // into infinity).
        if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
            // NaN: truncate mantissa, keep sign+exp+top mantissa bits
            dst[i] = (unsigned short)(bits >> 16);
        } else {
            // Normal/inf/zero: round to nearest even.
            unsigned int rounding_bias = ((bits >> 16) & 1) + 0x7FFFu;
            dst[i] = (unsigned short)((bits + rounding_bias) >> 16);
        }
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

// ---- argmax reduction ----
// Finds the index of the maximum element in x[0..n].
// out[0] = argmax index (as int). Launch with 1 block of 256 threads.
// Works for any n (including vocab sizes like 151936).
extern "C" __global__ __launch_bounds__(256, 4)
void argmax_f32(const float* __restrict__ x, int* __restrict__ out, int n) {
    __shared__ float sh_val[32];
    __shared__ int   sh_idx[32];

    float best_val = -INFINITY;
    int   best_idx = 0;

    // Grid-stride scan: each thread finds its local max.
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }

    // Wave-level reduction.
    for (int o = WAVE / 2; o > 0; o >>= 1) {
        float other_val = wave_xor_f32(best_val, o);
        int   other_idx = wave_xor_i32(best_idx, o);
        if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    // Block-level reduction via shared memory.
    int lane = threadIdx.x & (WAVE - 1);
    int w    = threadIdx.x / WAVE;
    int nw   = blockDim.x / WAVE;
    if (lane == 0) {
        sh_val[w] = best_val;
        sh_idx[w] = best_idx;
    }
    __syncthreads();

    if (w == 0) {
        best_val = (threadIdx.x < nw) ? sh_val[threadIdx.x] : -INFINITY;
        best_idx = (threadIdx.x < nw) ? sh_idx[threadIdx.x] : 0;
        for (int o = WAVE / 2; o > 0; o >>= 1) {
            float other_val = wave_xor_f32(best_val, o);
            int   other_idx = wave_xor_i32(best_idx, o);
            if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }
    }

    if (threadIdx.x == 0) out[0] = best_idx;
}

// Interleave-concat 3 source buffers into a single destination.
// src0,src1,src2: each [seq_len, d] floats.
// dst: output [seq_len, 3*d] floats, row layout [src0_row, src1_row, src2_row].
// Replaces 3*seq_len tiny D2D copies with one kernel launch.
extern "C" __global__ __launch_bounds__(256, 4)
void interleave_concat3_f32(
    const float* __restrict__ src0,
    const float* __restrict__ src1,
    const float* __restrict__ src2,
    float* __restrict__ dst,
    int seq_len, int d
) {
    int total = seq_len * 3 * d;
    int stride = 3 * d;
    GS_LOOP(i, total) {
        int t  = i / stride;
        int r  = i % stride;
        int ki = r / d;
        int c  = r % d;
        const float* src = (ki == 0) ? src0 : (ki == 1) ? src1 : src2;
        dst[i] = src[t * d + c];
    }
}
