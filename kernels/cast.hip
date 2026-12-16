// cast.hip — Precision conversion and mixed-precision kernels.
//
// BF16↔F32 conversion, mixed-precision GEMV (BF16 weights, F32 compute),
// and Q8_0/Q4_0 dequantization GEMV kernels.
#include "common.h"

// ── BF16 ↔ F32 cast ─────────────────────────────────────────────────────

// Convert BF16 → F32: out[i] = bf16_to_f32(in[i]).
extern "C" __global__
void cast_bf16_to_f32(const unsigned short* __restrict__ in,
                      float* __restrict__ out,
                      int n) {
    GS_LOOP(i, n) {
        out[i] = bf16_to_f32(in[i]);
    }
}

// Convert F32 → BF16: out[i] = f32_to_bf16(in[i]).
extern "C" __global__
void cast_f32_to_bf16(const float* __restrict__ in,
                      unsigned short* __restrict__ out,
                      int n) {
    GS_LOOP(i, n) {
        out[i] = f32_to_bf16(in[i]);
    }
}

// ── Mixed-precision GEMV: BF16 weights, F32 input/output ────────────────
//
// y[j] = sum_k x[k] * bf16_to_f32(W[j*K + k]) + bias[j]
//
// One warp per output element. Threads in the warp cooperatively reduce
// over K, then lane 0 writes the result.
//
// This avoids dequantizing the entire weight matrix — conversion happens
// on-the-fly in registers.

extern "C" __global__
void gemv_bf16_f32(const float* __restrict__ x,            // [K]
                   const unsigned short* __restrict__ w,    // [N, K] row-major, BF16
                   const float* __restrict__ bias,          // [N] or NULL
                   float* __restrict__ y,                   // [N]
                   int N, int K) {
    int lane = threadIdx.x & (WAVE - 1);
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WAVE;
    if (warp >= N) return;

    const unsigned short* w_row = w + (long long)warp * K;

    float sum = 0.0f;
    for (int k = lane; k < K; k += WAVE) {
        sum += x[k] * bf16_to_f32(w_row[k]);
    }

    sum = wave_sum_f32(sum);

    if (lane == 0) {
        if (bias) sum += bias[warp];
        y[warp] = sum;
    }
}

// ── Q8_0 dequantization GEMV ────────────────────────────────────────────
//
// Q8_0 block layout: 2 bytes (f16 scale) + 32 bytes (i8 quantized values)
// = 34 bytes per block of 32 elements.
//
// y[j] = sum over blocks { scale_b * sum_{i in block} x[b*32+i] * q[i] }
//
// One warp per output row. Threads process blocks cooperatively.

#define Q8_BLOCK 32
#define Q8_BLOCK_BYTES 34

// Convert f16 bit pattern to f32 (device-side).
__device__ __forceinline__ float f16_bits_to_f32(unsigned short bits) {
    unsigned int sign = ((unsigned int)(bits >> 15)) << 31;
    unsigned int exp  = (bits >> 10) & 0x1F;
    unsigned int frac = bits & 0x3FF;

    if (exp == 0) {
        if (frac == 0) return __uint_as_float(sign);
        // Subnormal
        unsigned int f = frac;
        unsigned int shift = 0;
        while ((f & (1 << 10)) == 0) { f <<= 1; shift++; }
        f &= 0x3FF;
        unsigned int bexp = 113 - shift;
        return __uint_as_float(sign | (bexp << 23) | (f << 13));
    }
    if (exp == 31) {
        if (frac == 0) return __uint_as_float(sign | (0xFF << 23));
        return __uint_as_float(sign | (0xFF << 23) | (frac << 13));
    }
    unsigned int new_exp = exp + 127 - 15;
    return __uint_as_float(sign | (new_exp << 23) | (frac << 13));
}

extern "C" __global__
void gemv_dequant_q8_f32(const float* __restrict__ x,       // [K] f32 input
                          const unsigned char* __restrict__ w, // [N, K/32 * 34] Q8_0 packed
                          const float* __restrict__ bias,     // [N] or NULL
                          float* __restrict__ y,              // [N]
                          int N, int K) {
    int lane = threadIdx.x & (WAVE - 1);
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WAVE;
    if (warp >= N) return;

    int n_blocks = K / Q8_BLOCK;
    const unsigned char* w_row = w + (long long)warp * n_blocks * Q8_BLOCK_BYTES;

    float sum = 0.0f;
    for (int b = lane; b < n_blocks; b += WAVE) {
        int boff = b * Q8_BLOCK_BYTES;
        unsigned short scale_bits = (unsigned short)w_row[boff] |
                                    ((unsigned short)w_row[boff + 1] << 8);
        float scale = f16_bits_to_f32(scale_bits);

        float block_dot = 0.0f;
        int x_base = b * Q8_BLOCK;
        for (int i = 0; i < Q8_BLOCK; i++) {
            signed char q = (signed char)w_row[boff + 2 + i];
            block_dot += x[x_base + i] * (float)q;
        }
        sum += scale * block_dot;
    }

    sum = wave_sum_f32(sum);

    if (lane == 0) {
        if (bias) sum += bias[warp];
        y[warp] = sum;
    }
}

// ── Q4_0 dequantization GEMV ────────────────────────────────────────────
//
// Q4_0 block layout: 2 bytes (f16 scale) + 16 bytes (packed nibbles)
// = 18 bytes per block of 32 elements.
// Low nibble = element[2i], high nibble = element[2i+1], zero-point = 8.

#define Q4_BLOCK 32
#define Q4_BLOCK_BYTES 18

extern "C" __global__
void gemv_dequant_q4_f32(const float* __restrict__ x,       // [K] f32 input
                          const unsigned char* __restrict__ w, // [N, K/32 * 18] Q4_0 packed
                          const float* __restrict__ bias,     // [N] or NULL
                          float* __restrict__ y,              // [N]
                          int N, int K) {
    int lane = threadIdx.x & (WAVE - 1);
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WAVE;
    if (warp >= N) return;

    int n_blocks = K / Q4_BLOCK;
    const unsigned char* w_row = w + (long long)warp * n_blocks * Q4_BLOCK_BYTES;

    float sum = 0.0f;
    for (int b = lane; b < n_blocks; b += WAVE) {
        int boff = b * Q4_BLOCK_BYTES;
        unsigned short scale_bits = (unsigned short)w_row[boff] |
                                    ((unsigned short)w_row[boff + 1] << 8);
        float scale = f16_bits_to_f32(scale_bits);

        float block_dot = 0.0f;
        int x_base = b * Q4_BLOCK;
        for (int i = 0; i < Q4_BLOCK / 2; i++) {
            unsigned char byte = w_row[boff + 2 + i];
            int q0 = (int)(byte & 0x0F) - 8;
            int q1 = (int)((byte >> 4) & 0x0F) - 8;
            block_dot += x[x_base + 2 * i]     * (float)q0;
            block_dot += x[x_base + 2 * i + 1] * (float)q1;
        }
        sum += scale * block_dot;
    }

    sum = wave_sum_f32(sum);

    if (lane == 0) {
        if (bias) sum += bias[warp];
        y[warp] = sum;
    }
}

// ── Optimized Q4 GEMV: vectorized uint32 loads, grid-stride ───────────
// Same interface as gemv_dequant_q4_f32 but 4x fewer memory ops:
// - Loads 4 bytes at once (uint32) → unpacks 8 nibbles per iter
// - Grid-stride loop over output rows for better occupancy
extern "C" __global__
void gemv_dequant_q4_fast(const float* __restrict__ x,
                           const unsigned char* __restrict__ w,
                           const float* __restrict__ bias,
                           float* __restrict__ y,
                           int N, int K) {
    const int warps_per_block = blockDim.x / WAVE;
    const int warp_id = threadIdx.x / WAVE;
    const int lane    = threadIdx.x & (WAVE - 1);

    int n_blocks = K / Q4_BLOCK;

    for (int row = blockIdx.x * warps_per_block + warp_id;
         row < N;
         row += gridDim.x * warps_per_block)
    {
        const unsigned char* w_row = w + (long long)row * n_blocks * Q4_BLOCK_BYTES;
        float sum = 0.0f;

        for (int b = lane; b < n_blocks; b += WAVE) {
            int boff = b * Q4_BLOCK_BYTES;
            unsigned short scale_bits = (unsigned short)w_row[boff] |
                                        ((unsigned short)w_row[boff + 1] << 8);
            float scale = f16_bits_to_f32(scale_bits);

            float block_dot = 0.0f;
            int x_base = b * Q4_BLOCK;
            const unsigned char* data = w_row + boff + 2;

            for (int j = 0; j < 16; j += 4) {
                unsigned int packed = *(const unsigned int*)(data + j);
                float d0 = (float)((int)(packed & 0x0F) - 8);
                float d1 = (float)((int)((packed >> 4) & 0x0F) - 8);
                float d2 = (float)((int)((packed >> 8) & 0x0F) - 8);
                float d3 = (float)((int)((packed >> 12) & 0x0F) - 8);
                float d4 = (float)((int)((packed >> 16) & 0x0F) - 8);
                float d5 = (float)((int)((packed >> 20) & 0x0F) - 8);
                float d6 = (float)((int)((packed >> 24) & 0x0F) - 8);
                float d7 = (float)((int)((packed >> 28) & 0x0F) - 8);

                int xi = x_base + j * 2;
                block_dot += x[xi]   * d0 + x[xi+1] * d1;
                block_dot += x[xi+2] * d2 + x[xi+3] * d3;
                block_dot += x[xi+4] * d4 + x[xi+5] * d5;
                block_dot += x[xi+6] * d6 + x[xi+7] * d7;
            }
            sum += scale * block_dot;
        }

        sum = wave_sum_f32(sum);
        if (lane == 0) {
            y[row] = bias ? sum + bias[row] : sum;
        }
    }
}
