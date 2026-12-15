// common.h — Shared primitives for all IARA HIP kernels.
//
// Wave-aware reductions and grid-stride loop helper.
// The build system passes -DWAVE=32 or -DWAVE=64; every .hip file
// includes this header and gets the right width automatically.
#pragma once

#ifndef WAVE
#error "WAVE must be defined by the build system (-DWAVE=32 or -DWAVE=64)"
#endif

#include <hip/hip_runtime.h>
#include <math.h>

// Grid-stride loop: each thread processes elements spaced gridDim*blockDim apart.
#define GS_LOOP(i, n) \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += gridDim.x * blockDim.x)

// ---- wave-level reductions (no shared memory) ----

__device__ __forceinline__ float wave_sum_f32(float v) {
    for (int o = WAVE / 2; o > 0; o >>= 1)
        v += __shfl_xor(v, o, WAVE);
    return v;
}

__device__ __forceinline__ float wave_max_f32(float v) {
    for (int o = WAVE / 2; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_xor(v, o, WAVE));
    return v;
}

// ---- block-level reductions (shared memory, blockDim.x must be multiple of WAVE) ----
// sh must have at least (blockDim.x / WAVE) floats — 32 is safe for blocks up to 1024.

__device__ __forceinline__ float block_sum_f32(float v, float* sh) {
    int lane = threadIdx.x & (WAVE - 1);
    int w    = threadIdx.x / WAVE;
    int nw   = blockDim.x / WAVE;
    v = wave_sum_f32(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
    if (w == 0) r = wave_sum_f32(r);
    if (threadIdx.x == 0) sh[0] = r;
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ float block_max_f32(float v, float* sh) {
    int lane = threadIdx.x & (WAVE - 1);
    int w    = threadIdx.x / WAVE;
    int nw   = blockDim.x / WAVE;
    v = wave_max_f32(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = (threadIdx.x < nw) ? sh[threadIdx.x] : -INFINITY;
    if (w == 0) r = wave_max_f32(r);
    if (threadIdx.x == 0) sh[0] = r;
    __syncthreads();
    return sh[0];
}
