// half.h — storage formats (F32, fp16, bf16) with F32 arithmetic.
//
// Kernels take the format as a template parameter: values are widened on load
// and rounded on store, every operation in between is F32.
#pragma once
#include "common.h"

struct StoreF32 {
    typedef float T;
    static __device__ __forceinline__ float load(const T* p) { return *p; }
    static __device__ __forceinline__ void store(T* p, float v) { *p = v; }
    static __device__ __forceinline__ float4 load4(const T* p) { return load_float4(p); }
    static __device__ __forceinline__ void store4(T* p, float4 v) { store_float4(p, v); }
};

struct StoreF16 {
    typedef _Float16 T;
    typedef _Float16 __attribute__((ext_vector_type(4))) T4;
    static __device__ __forceinline__ float load(const T* p) { return (float)*p; }
    // Rounds to nearest even; magnitudes above 65504 become infinite.
    static __device__ __forceinline__ void store(T* p, float v) { *p = (T)v; }
    static __device__ __forceinline__ float4 load4(const T* p) {
        const T4 v = *reinterpret_cast<const T4*>(p);
        return {(float)v.x, (float)v.y, (float)v.z, (float)v.w};
    }
    static __device__ __forceinline__ void store4(T* p, float4 v) {
        *reinterpret_cast<T4*>(p) = T4{(T)v.x, (T)v.y, (T)v.z, (T)v.w};
    }
};

struct StoreBf16 {
    typedef unsigned short T;
    typedef unsigned short __attribute__((ext_vector_type(4))) T4;
    // Rounds to nearest even. A NaN stays a NaN: plain rounding could carry a
    // payload of all ones into the sign bit and turn it into a zero.
    static __device__ __forceinline__ T pack(float v) {
        const unsigned int b = __float_as_uint(v);
        const unsigned int r = (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;
        return (T)(v != v ? 0x7FC0u : r);
    }
    static __device__ __forceinline__ float unpack(T h) { return __uint_as_float((unsigned int)h << 16); }
    static __device__ __forceinline__ float load(const T* p) { return unpack(*p); }
    static __device__ __forceinline__ void store(T* p, float v) { *p = pack(v); }
    static __device__ __forceinline__ float4 load4(const T* p) {
        const T4 v = *reinterpret_cast<const T4*>(p);
        return {unpack(v.x), unpack(v.y), unpack(v.z), unpack(v.w)};
    }
    static __device__ __forceinline__ void store4(T* p, float4 v) {
        *reinterpret_cast<T4*>(p) = T4{pack(v.x), pack(v.y), pack(v.z), pack(v.w)};
    }
};
