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

// ---- 128-bit vectorized memory helpers ----
// AMD GPUs issue global_load_dwordx4 when reading float4: 128 bits per thread
// per instruction, 4x the bandwidth of scalar loads. Pointers must be 16-byte
// aligned (guaranteed for hipMalloc'd buffers).

// Grid-stride loop for float4: each thread processes 4 elements per iteration.
#define GS_LOOP_VEC4(i, n) \
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; \
         i < (n); i += blockDim.x * gridDim.x * 4)

// Load 4 floats at once (128 bits). ptr must be 16-byte aligned.
__device__ __forceinline__ float4 load_float4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

// Store 4 floats at once (128 bits). ptr must be 16-byte aligned.
__device__ __forceinline__ void store_float4(float* ptr, float4 val) {
    *reinterpret_cast<float4*>(ptr) = val;
}

// ---- Architecture detection macros ----
// CDNA (MI-series): native MFMA matrix instructions, wave64 only
#if defined(__gfx942__) || defined(__gfx90a__) || defined(__gfx908__) || defined(__gfx950__)
#define IARA_HAS_MFMA 1
#else
#define IARA_HAS_MFMA 0
#endif

// RDNA3+ (Navi3x, Navi4x): native WMMA matrix instructions, wave32
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) \
 || defined(__gfx1200__) || defined(__gfx1201__)
#define IARA_HAS_WMMA 1
#else
#define IARA_HAS_WMMA 0
#endif

// ---- Vector types for matrix intrinsics ----
// MFMA bf16 input: 4 packed bf16 values (each bf16 stored as unsigned short)
typedef unsigned short bf16_raw;
typedef short          bf16_signed; // hipcc MFMA builtins take signed short
typedef short __attribute__((ext_vector_type(4)))  v4i16;   // MFMA bf16x4 input
typedef float __attribute__((ext_vector_type(4)))  v4f32;   // MFMA f32x4 accumulator
typedef float __attribute__((ext_vector_type(16))) v16f32;  // MFMA f32x16 accumulator

// WMMA types (RDNA3): 16 half-precision values
#if IARA_HAS_WMMA
typedef _Float16 __attribute__((ext_vector_type(16))) v16f16; // WMMA f16x16 input/output
#endif

// ---- BF16 conversion helpers ----
__device__ __forceinline__ float bf16_to_f32(bf16_raw v) {
    return __uint_as_float((unsigned int)v << 16);
}

__device__ __forceinline__ bf16_raw f32_to_bf16(float v) {
    // Round-to-nearest-even with truncation
    unsigned int bits = __float_as_uint(v);
    unsigned int lsb  = (bits >> 16) & 1;
    unsigned int round = 0x7FFF + lsb;
    bits += round;
    return (bf16_raw)(bits >> 16);
}

// ---- LDS swizzle to avoid bank conflicts ----
// AMD LDS: 32 banks x 4 bytes = 128 bytes per cycle.
// XOR-based swizzle: col ^ (row & 7) distributes accesses across banks
// when threads in a wave read the same column but different rows.
__device__ __forceinline__ int lds_swizzle(int row, int col, int stride) {
    return row * stride + (col ^ (row & 7));
}

// ---- cross-half exchange ----
// __shfl_* is built on ds_bpermute. CDNA moves data between all 64 lanes; RDNA
// in wave64 mode only inside each 32-lane half, so the last reduction step
// (lane ^ 32) would silently read the wrong lane there. RDNA wave64 is not a
// production target: it exists to check wave64 code on an RDNA card.
#if WAVE == 64 && !IARA_HAS_MFMA
#define IARA_SPLIT_WAVE64 1
#else
#define IARA_SPLIT_WAVE64 0
#endif

// Value held by lane (self ^ o).
__device__ __forceinline__ float wave_xor_f32(float v, int o) {
#if IARA_SPLIT_WAVE64
    if (o == 32) {
        const int b = __float_as_int(v), lane = __lane_id();
        int r = 0;
        for (int i = 0; i < 32; i++) {
            const int lo = __builtin_amdgcn_readlane(b, i);
            const int hi = __builtin_amdgcn_readlane(b, i + 32);
            if ((lane & 31) == i) r = lane < 32 ? hi : lo;
        }
        return __int_as_float(r);
    }
#endif
    return __shfl_xor(v, o, WAVE);
}

__device__ __forceinline__ int wave_xor_i32(int v, int o) {
    return __float_as_int(wave_xor_f32(__int_as_float(v), o));
}

// ---- wave-level reductions (no shared memory) ----

__device__ __forceinline__ float wave_sum_f32(float v) {
    for (int o = WAVE / 2; o > 0; o >>= 1)
        v += wave_xor_f32(v, o);
    return v;
}

__device__ __forceinline__ float wave_max_f32(float v) {
    for (int o = WAVE / 2; o > 0; o >>= 1)
        v = fmaxf(v, wave_xor_f32(v, o));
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
