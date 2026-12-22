// qinfer.hip — Quantised inference kernels: separate decode stages, the single-launch decode
// step, and the batched prompt path. The weight layout is described in qinfer.h.
#include "qinfer.h"

// ── Decode stages as separate kernels (fallback of the single-launch step) ────

extern "C" __global__ void qi_embed(const unsigned int* __restrict__ steps, int pos, int type,
                                    const uint4* __restrict__ W, int d,
                                    const float* __restrict__ wn,
                                    float* __restrict__ x, float* __restrict__ nb) {
    embed_item(blockIdx.x, (int)~steps[STEP_WORDS * pos], type, W, d, wn, x, nb);
}

extern "C" __global__ void qi_qkv(const float* __restrict__ nb, int d, float eps,
                                  const uint4* __restrict__ Wq, const uint4* __restrict__ Wk,
                                  const uint4* __restrict__ Wv, int types, int qdim, int kdim,
                                  const float* __restrict__ bias, float* __restrict__ out) {
    __shared__ float lds[1024];
    qkv_item(blockIdx.x, wave_index(), blockDim.x / WAVE, lds, nb, d, eps, Wq, Wk, Wv, types, qdim, kdim, bias, out);
}

extern "C" __global__ void qi_gate_up(const float* __restrict__ nb, int d, float eps,
                                      const uint4* __restrict__ Wg, const uint4* __restrict__ Wu,
                                      int types, int ff, float* __restrict__ h, float* __restrict__ h16) {
    __shared__ float lds[1024];
    gate_up_item(blockIdx.x, wave_index(), blockDim.x / WAVE / 2, lds, nb, d, eps, Wg, Wu, types, ff, h, h16);
}

extern "C" __global__ void qi_proj_residual(const float* __restrict__ in, const float* __restrict__ in16,
                                            int cols, const uint4* __restrict__ W, int type,
                                            float* __restrict__ x, const float* __restrict__ wn, int d,
                                            float* __restrict__ nb) {
    __shared__ float lds[1024];
    proj_item(blockIdx.x, wave_index(), blockDim.x / WAVE, lds, in, in16, cols, W, type, x, wn, d, nb);
}

extern "C" __global__ void qi_head(const float* __restrict__ nb, int d, float eps,
                                   const uint4* __restrict__ W, int type, int vocab,
                                   float* __restrict__ logits, unsigned long long* __restrict__ steps, int pos) {
    __shared__ float lds[1024];
    head_item(blockIdx.x, wave_index(), blockDim.x / WAVE, lds, nb, d, eps, W, type, vocab, logits, steps + 2 * pos);
}

extern "C" __global__ void qi_attn(const float* __restrict__ qkv, int dims /* heads | kv_heads<<8 | dh<<16 */,
                                   const float* __restrict__ qn, const float* __restrict__ kn, float eps,
                                   const float* __restrict__ rope /* [pos][dh/2][2] cos,sin */,
                                   _Float16* __restrict__ kc, _Float16* __restrict__ vc, int max_seq, int pos,
                                   float* __restrict__ part, float* __restrict__ o, float* __restrict__ o16) {
    __shared__ float lds[ATTN_LDS];
    const int g = blockIdx.x, G = gridDim.x;
    if (dims >> 16 == 128) attn_all<128, 4>(g, G, 0, lds, qkv, dims, qn, kn, eps, rope, kc, vc, max_seq, pos, true, part, o, o16);
    else attn_all<64, 4>(g, G, 0, lds, qkv, dims, qn, kn, eps, rope, kc, vc, max_seq, pos, true, part, o, o16);
}

// Decode attention of several sequences in one launch (`decode_batch` with the rows
// option): workgroups [r * G, (r + 1) * G) run row r exactly as `qi_attn` with G
// workgroups would (same jobs, same parts, same arithmetic), against row r's own cache
// at its own position. Row r reads `qkv + r * ld`, writes `o + r * os`, `o16 + r * os16`
// and uses its own partial-result buffer `part + r * part_words` (counters zeroed).
extern "C" __global__ void qd_attn_rows(const float* __restrict__ qkv, int ld, int dims,
                                        const float* __restrict__ qn, const float* __restrict__ kn, float eps,
                                        const float* __restrict__ rope, const QdRow* __restrict__ rows, int layer,
                                        int kv_layer /* bytes */, int max_seq, int G, float* __restrict__ part,
                                        int part_words, float* __restrict__ o, int os, float* __restrict__ o16,
                                        int os16) {
    __shared__ float lds[ATTN_LDS];
    const int r = blockIdx.x / G, g = blockIdx.x % G;
    const QdRow row = rows[r];
    _Float16* kc = (_Float16*)(row.kv + (size_t)layer * kv_layer);
    _Float16* vc = (_Float16*)(row.kv + (size_t)layer * kv_layer + kv_layer / 2);
    const float* x = qkv + (size_t)r * ld;
    float* pr = part + (size_t)r * part_words;
    float *orow = o + (size_t)r * os, *o16row = o16 + (size_t)r * os16;
    if (dims >> 16 == 128)
        attn_all<128, 4>(g, G, 0, lds, x, dims, qn, kn, eps, rope, kc, vc, max_seq, row.pos, true, pr, orow, o16row);
    else attn_all<64, 4>(g, G, 0, lds, x, dims, qn, kn, eps, rope, kc, vc, max_seq, row.pos, true, pr, orow, o16row);
}

// ── Single-launch decode step, one token ──────────────────────────────────────
QI_STEPS(qi_step_k, QSET(QT_Q4K) | QSET(QT_Q6K), 1)
QI_STEPS(qi_step_q4_0, QSET(QT_Q4_0), 1)
QI_STEPS(qi_step_q8_0, QSET(QT_Q8_0), 1)
QI_STEPS(qi_step_bf16, QSET(QT_BF16), 1)
// Q5_K_M files of llama.cpp: Q5_K with Q6_K. Q4_K_M of models whose widths are not a
// multiple of 256 (Qwen2.5-0.5B): Q5_0 and Q8_0 next to Q4_K/Q6_K. Without these they ran
// in qi_step_any, whose eight-way type switch crowds the 32 KB instruction cache.
QI_STEPS(qi_step_k5, QSET(QT_Q5K) | QSET(QT_Q6K), 1)
QI_STEPS(qi_step_k456, QSET(QT_Q4K) | QSET(QT_Q5K) | QSET(QT_Q6K), 1)
QI_STEPS(qi_step_mix, QSET(QT_Q4K) | QSET(QT_Q6K) | QSET(QT_Q5_0) | QSET(QT_Q8_0), 1)
QI_STEPS(qi_step_any, QSET_ANY, 1)

// ════════════════════════════════════════════════════════════════════════════
// Batched path (prompt processing): T tokens at once
// ════════════════════════════════════════════════════════════════════════════
// The same packed weights multiply a block of tokens. Inputs are f16 pairs in SGPRs,
// weights are unpacked once to f16 pairs in VGPRs and reused for QB_TW tokens with
// v_dot2 (two multiply-adds per lane per instruction, f32 accumulation).
//
// Batched input ("xb"): [cols/16][Tp][16] f16, Tp = T rounded up to QB_TW.
// Column sums ("xs"):   [cols/16][Tp] f32 (needed by the Q4_K mins only).

#define QB_TW 16

typedef _Float16 __attribute__((ext_vector_type(2))) hf2;
typedef unsigned int __attribute__((ext_vector_type(16))) vu16;
typedef const __attribute__((address_space(4))) vu16* svu16ptr;

__device__ __forceinline__ float dot2(unsigned int w, unsigned int x, float a) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(hf2, w), __builtin_bit_cast(hf2, x), a, false);
}
// Two small unsigned codes 16 bits apart -> f16 pair (code - zero). 0x6400 is 1024.0,
// whose ulp is 1, so or-ing the code into the mantissa adds it exactly.
__device__ __forceinline__ unsigned int codes_to_pair(unsigned int two, float zero) {
    const hf2 v = __builtin_bit_cast(hf2, two | 0x64006400u);
    return __builtin_bit_cast(unsigned int, v + (hf2)((_Float16)(-1024.f - zero)));
}

// f16 pair times scale plus offset, rounded once.
__device__ __forceinline__ unsigned int scale_pair(unsigned int pair, float scale, float offset) {
    const hf2 v = __builtin_elementwise_fma(__builtin_bit_cast(hf2, pair), (hf2)((_Float16)scale), (hf2)((_Float16)offset));
    return __builtin_bit_cast(unsigned int, v);
}

// Multiply QB_TW tokens by one packed row (lane) and add into y[], using super-blocks
// c0, c0 + cs, c0 + 2 cs, ...
template <int TYPE>
__device__ __forceinline__ void row_mul_t(const uint4* __restrict__ g, const unsigned int* xbp,
                                          const float* xsp, int cols, int Tp, int t0, int lane, float* y,
                                          int c0, int cs) {
    typedef const __attribute__((address_space(4))) unsigned int* suptr;
    suptr xb = (suptr)(unsigned long long)xbp;
    sfptr xs = as_scalar(xsp);
    const int nsb = (cols + 255) >> 8;
    const int nblk = cols >> 5;
    const int Q = QUADS(TYPE);
    const unsigned short* dtab = (const unsigned short*)(g + (size_t)nsb * Q * WAVE);
    for (int s = c0; s < nsb; s += cs) {
        const uint4* p = g + (size_t)s * (Q * WAVE) + lane;
        uint4 h = make_uint4(0, 0, 0, 0), q[8], hb[4];
        if (TYPE < QT_BF16) h = p[0];
        if (TYPE <= QT_Q6K || TYPE == QT_Q5K) for (int b = 0; b < 8; b++) q[b] = p[(1 + b) * WAVE];
        if (TYPE == QT_Q6K) for (int b = 0; b < 4; b++) hb[b] = p[(9 + b) * WAVE];
        if (TYPE == QT_Q5K || TYPE == QT_Q5_0) for (int b = 0; b < 2; b++) hb[b] = p[(9 + b) * WAVE];
        const float d6 = TYPE == QT_Q6K ? h2f(dtab[s * WAVE + lane]) : 0.f;
        const float d4 = h2f(h.x), dm = h2f(h.x >> 16);
        // K-quants: the 6- or 8-bit scale (and min) of a sub-block is folded into the f16
        // weights, so tokens accumulate over the whole super-block without per-sub-block
        // work. `d` is applied once at the end.
        const bool fold = TYPE == QT_Q4K || TYPE == QT_Q6K || TYPE == QT_Q5K;
        const float ratio = (TYPE == QT_Q4K || TYPE == QT_Q5K) && d4 != 0.f ? -dm / d4 : 0.f;
        float a[QB_TW];
        for (int t = 0; t < QB_TW; t++) a[t] = 0.f;
        const int nb = fold ? 8 : (nblk - s * 8 < 8 ? nblk - s * 8 : 8);
_Pragma("unroll")
        for (int b = 0; b < nb; b++) {
            float fs = 1.f, fo = 0.f;
            if (TYPE == QT_Q4K || TYPE == QT_Q5K) {
                const unsigned int s0 = h.y & 0x3F3F3F3Fu, m0 = h.z & 0x3F3F3F3Fu;
                const unsigned int s1 = (h.w & 0x0F0F0F0Fu) | ((h.y >> 2) & 0x30303030u);
                const unsigned int m1 = ((h.w >> 4) & 0x0F0F0F0Fu) | ((h.z >> 2) & 0x30303030u);
                fs = ub(b < 4 ? s0 : s1, b & 3);
                fo = ratio * ub(b < 4 ? m0 : m1, b & 3);
            }
            if (!fold) for (int t = 0; t < QB_TW; t++) a[t] = 0.f;
_Pragma("unroll")
            for (int c = 0; c < 2; c++) {  // two halves of 16 columns
                unsigned int pr[8];
                if (TYPE == QT_Q4K || TYPE == QT_Q4_0) {
                    const uint4 v = TYPE == QT_Q4_0 ? p[(1 + b) * WAVE] : q[b];
                    const unsigned int w[2] = {c ? v.z : v.x, c ? v.w : v.y};
                    for (int k = 0; k < 8; k++)
                        pr[k] = codes_to_pair((w[k >> 2] >> (4 * (k & 3))) & 0x000F000Fu, TYPE == QT_Q4_0 ? 8.f : 0.f);
                } else if (TYPE == QT_Q5K || TYPE == QT_Q5_0) {
                    const uint4 v = TYPE == QT_Q5_0 ? p[(1 + b) * WAVE] : q[b];
                    const unsigned int w[2] = {c ? v.z : v.x, c ? v.w : v.y};
                    const uint4 hh = hb[b >> 2];
                    const unsigned int H = (b & 3) == 0 ? hh.x : (b & 3) == 1 ? hh.y : (b & 3) == 2 ? hh.z : hh.w;
                    for (int k = 0; k < 8; k++) {
                        // slots j and j + 4 of code word g = 2c + (k >> 2)
                        const int j = k & 3, sh = 8 * (j >> 1) + 2 * (2 * c + (k >> 2)) + (j & 1);
                        const unsigned int fifth = ((H >> sh) & 0x00010001u) << 4;
                        pr[k] = codes_to_pair(((w[k >> 2] >> (4 * j)) & 0x000F000Fu) | fifth, TYPE == QT_Q5_0 ? 16.f : 0.f);
                    }
                } else if (TYPE == QT_Q6K) {
                    const unsigned int w[2] = {c ? q[b].z : q[b].x, c ? q[b].w : q[b].y};
                    const uint4 hh = hb[b >> 1];
                    const unsigned int hw = (b & 1) ? (c ? hh.w : hh.z) : (c ? hh.y : hh.x);
                    for (int k = 0; k < 8; k++) {
                        const int j = k & 3, pos = (j >> 1) * 8 + ((j & 1) + 2 * (k >> 2)) * 2;
                        const unsigned int hi = pos >= 4 ? hw >> (pos - 4) : hw << (4 - pos);
                        pr[k] = codes_to_pair(((w[k >> 2] >> (4 * j)) & 0x000F000Fu) | (hi & 0x00300030u), 32.f);
                    }
                } else if (TYPE == QT_Q8_0) {
                    const uint4 v = p[(1 + 2 * b + c) * WAVE];
                    const unsigned int w[4] = {v.x, v.y, v.z, v.w};
                    // words (2i, 2i+1) hold columns 8i.. as {0,4,1,5} and {2,6,3,7}
                    for (int k = 0; k < 8; k++)
                        pr[k] = codes_to_pair((w[(k >> 2) * 2 + (k & 1)] >> (4 * (k & 2))) & 0x00FF00FFu, 128.f);
                } else {
                    const uint4 v0 = p[(4 * b + 2 * c) * WAVE], v1 = p[(4 * b + 2 * c + 1) * WAVE];
                    const unsigned int w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    for (int k = 0; k < 8; k++) {
                        if (TYPE == QT_F16) { pr[k] = w[k]; continue; }
                        hf2 v;
                        v.x = (_Float16)__uint_as_float(w[k] << 16);
                        v.y = (_Float16)__uint_as_float(w[k] & 0xFFFF0000u);
                        pr[k] = __builtin_bit_cast(unsigned int, v);
                    }
                }
                if (TYPE == QT_Q6K) {
                    const int i = 2 * b + c;
                    const unsigned int sw = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
                    fs = (float)(((int)(sw << (24 - 8 * (i & 3)))) >> 24);
                }
                if (fold) for (int k = 0; k < 8; k++) pr[k] = scale_pair(pr[k], fs, fo);
                svu16ptr x = (svu16ptr)(xb + ((size_t)(s * 16 + 2 * b + c) * Tp + t0) * 8);
                // The barriers keep the scheduler from hoisting every scalar load to the
                // top, which would need more SGPRs than exist (4 x 16 fit, 8 x 16 do not).
                for (int t = 0; t < QB_TW; t += 2) {
                    if ((t & 7) == 0) __builtin_amdgcn_sched_barrier(0);
                    const vu16 xv = x[t >> 1];
                    for (int k = 0; k < 8; k++) {
                        a[t] = dot2(pr[k], xv[k], a[t]);
                        a[t + 1] = dot2(pr[k], xv[8 + k], a[t + 1]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (TYPE == QT_Q4_0 || TYPE == QT_Q8_0 || TYPE == QT_Q5_0) {
                const unsigned int hw = b < 2 ? h.x : b < 4 ? h.y : b < 6 ? h.z : h.w;
                const float sc = h2f(hw >> ((b & 1) * 16));
                for (int t = 0; t < QB_TW; t++) y[t] = __builtin_fmaf(a[t], sc, y[t]);
            } else if (TYPE >= QT_BF16) {
                for (int t = 0; t < QB_TW; t++) y[t] += a[t];
            }
        }
        if (fold) for (int t = 0; t < QB_TW; t++) y[t] = __builtin_fmaf(a[t], TYPE == QT_Q6K ? d6 : d4, y[t]);
    }
}

// ── Int8 variant of the batched multiply ──────────────────────────────────────
// Like llama.cpp's MMQ: the activations of each token are quantised per block of 32
// columns to int8 with one step dx (q8_1), so a weight word of four codes times an input
// word of four codes is one v_dot4 (four products) instead of two v_dot2. Integer sums
// are exact; each 32-column block costs one conversion and a scale per token.
// Input written by qb_input8 (Tp = T rounded up to QB_TW, B = cols / 32):
//   xb, bytes [0, cols Tp): codes [B][Tp][8 words]; word 2g holds columns {0,4,1,5} of the
//       g-th group of 8 columns of the block, word 2g + 1 columns {2,6,3,7}, the order of
//       the weight words (`w & 0x0F0F0F0F` and `(w >> 4) & 0x0F0F0F0F`, see qinfer.h)
//   xb, then f32 [B][Tp]: dx of each block and token
//   xb, then f32 [B][Tp]: dx * (sum of the block's codes), the block sum of the
//       dequantised input (K-quant mins)
//   xs, i32 [cols/16][Tp]: sum of the codes over 16 columns (zero points of Q4_0, Q5_0, Q6_K)

// Signed 4 x int8 dot product plus c. v_dot4(c)_i32_i8 where the target has it.
__device__ __forceinline__ int dot4(unsigned int a, unsigned int b, int c) {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) ||     \
    defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1011__) ||   \
    defined(__gfx1012__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
    return __builtin_amdgcn_sdot4((int)a, (int)b, c, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
#else
    for (int k = 0; k < 4; k++) c += (int)(signed char)(a >> (8 * k)) * (int)(signed char)(b >> (8 * k));
    return c;
#endif
}

typedef const __attribute__((address_space(4))) unsigned char* scptr;
typedef float __attribute__((ext_vector_type(4))) sf4;
typedef int __attribute__((ext_vector_type(4))) si4;
// Scalar load of a T at byte offset `off` of `base`.
template <typename T>
__device__ __forceinline__ T sload(scptr base, unsigned off) {
    return *(const __attribute__((address_space(4))) T*)(base + off);
}

// Same contract as row_mul_t, int8 inputs.
template <int TYPE>
__device__ __forceinline__ void row_mul8_t(const uint4* __restrict__ g, const unsigned int* xbp,
                                           const float* xsp, int cols, int Tp, int t0, int lane, float* y,
                                           int c0, int cs) {
    const int B = cols >> 5;
    scptr xq = (scptr)(unsigned long long)xbp;
    scptr dxa = xq + (size_t)B * Tp * 32;
    scptr sma = dxa + (size_t)B * Tp * 4;
    scptr qs = (scptr)(unsigned long long)xsp;
    const int nsb = (cols + 255) >> 8;
    const int Q = QUADS(TYPE);
    const unsigned short* dtab = (const unsigned short*)(g + (size_t)nsb * Q * WAVE);
    const unsigned int m = 0x0F0F0F0Fu, one = 0x01010101u, t2 = 0x30303030u;
    for (int s = c0; s < nsb; s += cs) {
        const uint4* p = g + (size_t)s * (Q * WAVE) + lane;
        uint4 h = p[0], q[8], hb[4];
        if (TYPE == QT_Q4K || TYPE == QT_Q5K || TYPE == QT_Q6K) for (int b = 0; b < 8; b++) q[b] = p[(1 + b) * WAVE];
        if (TYPE == QT_Q6K) for (int b = 0; b < 4; b++) hb[b] = p[(9 + b) * WAVE];
        if (TYPE == QT_Q5K || TYPE == QT_Q5_0) for (int b = 0; b < 2; b++) hb[b] = p[(9 + b) * WAVE];
        const float d6 = TYPE == QT_Q6K ? h2f(dtab[s * WAVE + lane]) : 0.f;
        const float d4 = h2f(h.x), dm = h2f(h.x >> 16);
        const bool kq = TYPE == QT_Q4K || TYPE == QT_Q5K || TYPE == QT_Q6K;
        const int nb = kq ? 8 : (B - s * 8 < 8 ? B - s * 8 : 8);
_Pragma("unroll")
        for (int b = 0; b < nb; b++) {
            // Opaque block index: keeps the input addresses of the 8 unrolled blocks from
            // being computed up front, which would hold 64 scalar registers.
            int blk = s * 8 + b;
            __asm__ volatile("" : "+s"(blk));
            // The block's weight codes as signed bytes, in input word order.
            unsigned int cw[8];
            if (TYPE == QT_Q8_0) {
                const uint4 v0 = p[(1 + 2 * b) * WAVE], v1 = p[(2 + 2 * b) * WAVE];
                const unsigned int w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                for (int k = 0; k < 8; k++) cw[k] = w[k] ^ 0x80808080u;
            } else {
                const uint4 v = TYPE == QT_Q4_0 || TYPE == QT_Q5_0 ? p[(1 + b) * WAVE] : q[b];
                const unsigned int w[4] = {v.x, v.y, v.z, v.w};
                for (int k = 0; k < 4; k++) {
                    cw[2 * k] = w[k] & m;
                    cw[2 * k + 1] = (w[k] >> 4) & m;
                }
                if (TYPE == QT_Q5K || TYPE == QT_Q5_0) {
                    const uint4 hh = hb[b >> 2];
                    const unsigned int H = (b & 3) == 0 ? hh.x : (b & 3) == 1 ? hh.y : (b & 3) == 2 ? hh.z : hh.w;
                    for (int k = 0; k < 4; k++) {
                        cw[2 * k] |= ((H >> (2 * k)) & one) << 4;
                        cw[2 * k + 1] |= ((H >> (2 * k + 1)) & one) << 4;
                    }
                }
                if (TYPE == QT_Q6K) {
                    const uint4 hh = hb[b >> 1];
                    const unsigned int h0 = (b & 1) ? hh.z : hh.x, h1 = (b & 1) ? hh.w : hh.y;
                    cw[0] |= (h0 << 4) & t2; cw[1] |= (h0 << 2) & t2;
                    cw[2] |= h0 & t2;        cw[3] |= (h0 >> 2) & t2;
                    cw[4] |= (h1 << 4) & t2; cw[5] |= (h1 << 2) & t2;
                    cw[6] |= h1 & t2;        cw[7] |= (h1 >> 2) & t2;
                }
            }
            // Per-lane factors of the block.
            float f0 = 0.f, f1 = 0.f;  // Q4_K/Q5_K: d sc, -dm mn; Q6_K: d c0, d c1; *_0: scale
            int zero = 0;              // code offset of the *_0 types and Q6_K
            if (TYPE == QT_Q4K || TYPE == QT_Q5K) {
                const unsigned int s0 = h.y & 0x3F3F3F3Fu, m0 = h.z & 0x3F3F3F3Fu;
                const unsigned int s1 = (h.w & 0x0F0F0F0Fu) | ((h.y >> 2) & 0x30303030u);
                const unsigned int m1 = ((h.w >> 4) & 0x0F0F0F0Fu) | ((h.z >> 2) & 0x30303030u);
                f0 = d4 * ub(b < 4 ? s0 : s1, b & 3);
                f1 = -dm * ub(b < 4 ? m0 : m1, b & 3);
            } else if (TYPE == QT_Q6K) {
                const unsigned int sw = b < 2 ? h.x : b < 4 ? h.y : b < 6 ? h.z : h.w;
                const int sh = (b & 1) * 16;
                f0 = d6 * (float)(((int)(sw << (24 - sh))) >> 24);
                f1 = d6 * (float)(((int)(sw << (16 - sh))) >> 24);
                zero = 32;
            } else {
                const unsigned int hw = b < 2 ? h.x : b < 4 ? h.y : b < 6 ? h.z : h.w;
                f0 = h2f(hw >> ((b & 1) * 16));
                zero = TYPE == QT_Q4_0 ? 8 : TYPE == QT_Q5_0 ? 16 : 0;
            }
            // Scalar addresses are 64-bit base + 32-bit offset (the s_load offset
            // register); 64-bit index arithmetic would be done in vector registers on
            // gfx942 and moved back with readfirstlane.
            const unsigned e = (unsigned)(blk * Tp + t0), zb = (unsigned)(blk * Tp);
            // Four tokens per region: two scalar loads of 16 words (two tokens each) and
            // one load of four per-token scalars per array (dx, sums). The barriers bound
            // the scalar registers in flight, as in row_mul_t.
            for (int t = 0; t < QB_TW; t += 4) {
                __builtin_amdgcn_sched_barrier(0);
                // Opaque token offset: otherwise the scalars of all 16 tokens are merged
                // into wide loads that stay live across the loop (spills on gfx942).
                unsigned o = e + t;
                __asm__ volatile("" : "+s"(o));
                const sf4 dq = sload<sf4>(dxa, o * 4);
                si4 zs0 = {0, 0, 0, 0}, zs1 = {0, 0, 0, 0};
                sf4 sq = {0.f, 0.f, 0.f, 0.f};
                if (TYPE == QT_Q4K || TYPE == QT_Q5K) sq = sload<sf4>(sma, o * 4);
                if (TYPE == QT_Q6K || TYPE == QT_Q4_0 || TYPE == QT_Q5_0) {
                    zs0 = sload<si4>(qs, (o + zb) * 4) * -zero;
                    zs1 = sload<si4>(qs, (o + zb + Tp) * 4) * -zero;
                }
                for (int h = 0; h < 2; h++) {
                    const vu16 xv = sload<vu16>(xq, o * 32 + h * 64);
                    for (int u = 0; u < 2; u++) {
                        const int k = 2 * h + u;
                        if (TYPE == QT_Q6K) {
                            // Scales per 16 columns: two integer sums.
                            int i0 = zs0[k], i1 = zs1[k];
                            for (int j = 0; j < 4; j++) i0 = dot4(cw[j], xv[8 * u + j], i0);
                            for (int j = 4; j < 8; j++) i1 = dot4(cw[j], xv[8 * u + j], i1);
                            y[t + k] = __builtin_fmaf(__builtin_fmaf((float)i0, f0, (float)i1 * f1), dq[k], y[t + k]);
                        } else {
                            int i0 = zs0[k] + zs1[k];
                            for (int j = 0; j < 8; j++) i0 = dot4(cw[j], xv[8 * u + j], i0);
                            y[t + k] = __builtin_fmaf((float)i0 * dq[k], f0, y[t + k]);
                            if (TYPE == QT_Q4K || TYPE == QT_Q5K) y[t + k] = __builtin_fmaf(sq[k], f1, y[t + k]);
                        }
                        // Pin the update here: on targets with packed f32 math (gfx942) the
                        // vectoriser otherwise pairs the updates of different tokens at the
                        // end of the block, keeping every integer sum and scalar alive.
                        __asm__ volatile("" : "+v"(y[t + k]));
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

// Y[t][col0 + r] = (add ? Y : 0) + sum_c X[t][c] * W[r][c] + bias[r], row stride `ldy`.
// Grid: (row groups) x (token tiles / waves per workgroup). The waves of a workgroup
// share the rows and take consecutive token tiles, so a weight fetched by one wave is an
// L0/L1 hit for the others. One kernel per encoding: a shared one spills registers.
// With few tokens there are too few tiles to keep the memory busy: CP > 1 makes that many
// waves share a tile, each taking part of the columns.
// I8: int8 inputs (row_mul8_t, written by qb_input8) instead of f16 pairs.
template <int TYPE, int CP, bool I8 = false>
__device__ __forceinline__ void mul_body(const unsigned int* xb, const float* xs, int cols, int T,
                                         const uint4* W, int rows, const float* bias, float* Y,
                                         int ldy, int add, float* lds) {
    const int lane = threadIdx.x & (WAVE - 1), wi = wave_index(), w = wi / CP, nw = blockDim.x / WAVE / CP;
    const int G = (rows + WAVE - 1) / WAVE, g = blockIdx.x % G;
    const int Tp = (T + QB_TW - 1) / QB_TW * QB_TW;
    const int t0 = (blockIdx.x / G * nw + w) * QB_TW;
    if (t0 >= T && CP == 1) return;
    float y[QB_TW];
    for (int t = 0; t < QB_TW; t++) y[t] = 0.f;
    if constexpr (I8) row_mul8_t<TYPE>(W + (size_t)g * group_quads(TYPE, cols), xb, xs, cols, Tp, t0, lane, y, wi % CP, CP);
    else row_mul_t<TYPE>(W + (size_t)g * group_quads(TYPE, cols), xb, xs, cols, Tp, t0, lane, y, wi % CP, CP);
    if (CP > 1) {
        for (int t = 0; t < QB_TW; t++) lds[(wi * QB_TW + t) * WAVE + lane] = y[t];
        __syncthreads();
        if (wi % CP) return;
        for (int t = 0; t < QB_TW; t++)
            for (int p = 1; p < CP; p++) y[t] += lds[((wi + p) * QB_TW + t) * WAVE + lane];
    }
    const int r = g * WAVE + lane;
    if (r >= rows || t0 >= T) return;
    const float bv = bias ? bias[r] : 0.f;
    for (int t = 0; t < QB_TW && t0 + t < T; t++) {
        float* o = Y + (size_t)(t0 + t) * ldy + r;
        *o = y[t] + bv + (add ? *o : 0.f);
    }
}
#define QB_SPLIT 4        // waves per token tile in the _split kernels
#define QB_SPLIT_WAVES 8  // waves per workgroup, at most
#define QB_MUL(NAME, TYPE)                                                                     \
    extern "C" __global__ void NAME(const unsigned int* __restrict__ xb,                       \
                                    const float* __restrict__ xs, int cols, int T,             \
                                    const uint4* __restrict__ W, int rows,                     \
                                    const float* __restrict__ bias, float* __restrict__ Y,     \
                                    int ldy, int add) {                                        \
        mul_body<TYPE, 1>(xb, xs, cols, T, W, rows, bias, Y, ldy, add, nullptr);               \
    }                                                                                          \
    extern "C" __global__ void NAME##_split(const unsigned int* __restrict__ xb,               \
                                    const float* __restrict__ xs, int cols, int T,             \
                                    const uint4* __restrict__ W, int rows,                     \
                                    const float* __restrict__ bias, float* __restrict__ Y,     \
                                    int ldy, int add) {                                        \
        __shared__ float lds[QB_SPLIT_WAVES * QB_TW * WAVE];                                   \
        mul_body<TYPE, QB_SPLIT>(xb, xs, cols, T, W, rows, bias, Y, ldy, add, lds);            \
    }
QB_MUL(qb_mul_q4k, QT_Q4K)
QB_MUL(qb_mul_q6k, QT_Q6K)
QB_MUL(qb_mul_q4_0, QT_Q4_0)
QB_MUL(qb_mul_q8_0, QT_Q8_0)
QB_MUL(qb_mul_q5k, QT_Q5K)
QB_MUL(qb_mul_q5_0, QT_Q5_0)
QB_MUL(qb_mul_bf16, QT_BF16)
QB_MUL(qb_mul_f16, QT_F16)

// Int8 multiplies: same arguments and grid as qb_mul_*, input from qb_input8.
#define QB_MUL8(NAME, TYPE)                                                                    \
    extern "C" __global__ void NAME(const unsigned int* __restrict__ xb,                       \
                                    const float* __restrict__ xs, int cols, int T,             \
                                    const uint4* __restrict__ W, int rows,                     \
                                    const float* __restrict__ bias, float* __restrict__ Y,     \
                                    int ldy, int add) {                                        \
        mul_body<TYPE, 1, true>(xb, xs, cols, T, W, rows, bias, Y, ldy, add, nullptr);         \
    }                                                                                          \
    extern "C" __global__ void NAME##_split(const unsigned int* __restrict__ xb,               \
                                    const float* __restrict__ xs, int cols, int T,             \
                                    const uint4* __restrict__ W, int rows,                     \
                                    const float* __restrict__ bias, float* __restrict__ Y,     \
                                    int ldy, int add) {                                        \
        __shared__ float lds[QB_SPLIT_WAVES * QB_TW * WAVE];                                   \
        mul_body<TYPE, QB_SPLIT, true>(xb, xs, cols, T, W, rows, bias, Y, ldy, add, lds);      \
    }
QB_MUL8(qb_mul8_q4k, QT_Q4K)
QB_MUL8(qb_mul8_q6k, QT_Q6K)
QB_MUL8(qb_mul8_q4_0, QT_Q4_0)
QB_MUL8(qb_mul8_q8_0, QT_Q8_0)
QB_MUL8(qb_mul8_q5k, QT_Q5K)
QB_MUL8(qb_mul8_q5_0, QT_Q5_0)

// Embed T tokens: x[T][d]. steps as in qi_embed, starting at `pos`.
extern "C" __global__ void qb_embed(const unsigned int* __restrict__ steps, int pos, int T, int type,
                                    const uint4* __restrict__ W, int d, float* __restrict__ x) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t i = n; i < (size_t)T * d; i += (size_t)gridDim.x * blockDim.x) {
        const int t = i / d, c = i % d, tok = (int)~steps[STEP_WORDS * (pos + t)];
        x[i] = pack_elem(type, W + (size_t)(tok / WAVE) * group_quads(type, d), d, tok % WAVE, c);
    }
}

// Build xb/xs for T tokens. mode 0: RMSNorm(a) with weight wn; mode 1: SiLU(a[:cols]) *
// a[cols:]; mode 2: plain copy. One workgroup (256 lanes) per token; tokens T..Tp are zero.
extern "C" __global__ void qb_input(const float* __restrict__ a, const float* __restrict__ wn, float eps,
                                    int cols, int T, int mode, _Float16* __restrict__ xb, float* __restrict__ xs) {
    __shared__ float sh[QMAX_WAVES];
    const int Tp = (T + QB_TW - 1) / QB_TW * QB_TW, t = blockIdx.x;
    if (t >= Tp) return;
    const float* row = a + (size_t)t * cols * (mode == 1 ? 2 : 1);
    const bool live = t < T;
    float ir = 1.f;
    if (mode == 0 && live) {
        float s = 0.f;
        for (int i = threadIdx.x; i < cols; i += blockDim.x) s += row[i] * row[i];
        ir = 1.f / sqrtf(block_sum_f32(s, sh) / (float)cols + eps);
    }
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = 0.f;
        if (live) {
            v = row[i];
            if (mode == 0) v *= wn[i] * ir;
            if (mode == 1) v = row[cols + i] * v / (1.f + __expf(-v));
            v = fminf(fmaxf(v, -65504.f), 65504.f);
        }
        xb[((size_t)(i >> 4) * Tp + t) * 16 + (i & 15)] = (_Float16)v;
        const float s = cluster16_sum(v);
        if ((i & 15) == 0) xs[(size_t)(i >> 4) * Tp + t] = s;
    }
}

// Build the int8 input of the qb_mul8_* kernels (layout above row_mul8_t); same modes and
// grid as qb_input. cols must be a multiple of 32. Per block of 32 columns and token:
// dx = max |v| / 127, code = round(v / dx), as in llama.cpp's quantize_q8_1.
extern "C" __global__ void qb_input8(const float* __restrict__ a, const float* __restrict__ wn, float eps,
                                     int cols, int T, int mode, unsigned int* __restrict__ xb,
                                     int* __restrict__ xs) {
    __shared__ float sh[QMAX_WAVES];
    const int Tp = (T + QB_TW - 1) / QB_TW * QB_TW, t = blockIdx.x;
    if (t >= Tp) return;
    const float* row = a + (size_t)t * cols * (mode == 1 ? 2 : 1);
    const bool live = t < T;
    const int B = cols >> 5;
    unsigned char* q8 = (unsigned char*)xb;
    float* dxa = (float*)(xb + (size_t)B * Tp * 8);
    float* sma = dxa + (size_t)B * Tp;
    float ir = 1.f;
    if (mode == 0 && live) {
        float s = 0.f;
        for (int i = threadIdx.x; i < cols; i += blockDim.x) s += row[i] * row[i];
        ir = 1.f / sqrtf(block_sum_f32(s, sh) / (float)cols + eps);
    }
    // Whole waves per pass: the shuffles below need every lane of a block present.
    for (int base = 0; base < cols; base += blockDim.x) {
        const int i = base + threadIdx.x;
        const bool in = i < cols;
        float v = 0.f;
        if (live && in) {
            v = row[i];
            if (mode == 0) v *= wn[i] * ir;
            if (mode == 1) v = row[cols + i] * v / (1.f + __expf(-v));
        }
        float amax = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, WAVE));
        const float dx = amax / 127.f;
        int q = amax > 0.f ? (int)roundf(v / dx) : 0;
        q = q > 127 ? 127 : q < -127 ? -127 : q;
        int s16 = q;
        for (int o = 8; o > 0; o >>= 1) s16 += __shfl_xor(s16, o, WAVE);
        const int s32 = s16 + __shfl_xor(s16, 16, WAVE);
        if (!in) continue;
        const int blk = i >> 5, c = i & 31, e = c & 7;
        const int word = 2 * (c >> 3) + ((e >> 1) & 1), byte = (e & 1) * 2 + (e >> 2);
        q8[((size_t)blk * Tp + t) * 32 + word * 4 + byte] = (unsigned char)(q & 255);
        if ((c & 15) == 0) xs[(size_t)(i >> 4) * Tp + t] = s16;
        if (c == 0) {
            dxa[(size_t)blk * Tp + t] = dx;
            sma[(size_t)blk * Tp + t] = dx * (float)s32;
        }
    }
}

// q/k norm + RoPE on the raw projections, KV append. One workgroup per (token, head
// slot): slots 0..H-1 are query heads (rewritten in place as f16 pairs at the start of
// the row), H..H+KH-1 are key/value heads.
extern "C" __global__ void qb_rope(const float* __restrict__ qkv, int dims, const float* __restrict__ qn,
                                   const float* __restrict__ kn, float eps, const float* __restrict__ rope,
                                   _Float16* __restrict__ kc, _Float16* __restrict__ vc, int max_seq, int pos,
                                   int T, _Float16* __restrict__ qo) {
    __shared__ float l[256], sh[QMAX_WAVES];
    const int H = dims & 255, KH = (dims >> 8) & 255, dh = dims >> 16, hd = dh / 2;
    const int t = blockIdx.x / (H + KH), slot = blockIdx.x % (H + KH), i = threadIdx.x;
    if (t >= T) return;
    const float* row = qkv + (size_t)t * (H + 2 * KH) * dh;
    const bool isq = slot < H;
    float v = i < dh ? row[slot * dh + i] : 0.f;
    if (qn) {
        const float s = block_sum_f32(v * v, sh);
        if (i < dh) v *= (isq ? qn[i] : kn[i]) / sqrtf(s / dh + eps);
    }
    if (i < dh) l[i] = v;
    __syncthreads();
    if (i >= dh) return;
    const int j = i % hd;
    const float c = rope[((size_t)(pos + t) * hd + j) * 2], s = rope[((size_t)(pos + t) * hd + j) * 2 + 1];
    v = i < hd ? l[j] * c - l[j + hd] * s : l[j + hd] * c + l[j] * s;
    if (isq) {
        qo[((size_t)slot * T + t) * dh + i] = (_Float16)v;
    } else {
        const size_t o = ((size_t)(slot - H) * max_seq + pos + t) * dh + i;
        kc[o] = (_Float16)v;
        vc[o] = (_Float16)row[(slot + KH) * dh + i];
    }
}

// Causal attention for T queries over pos+T cached positions, online softmax.
// Each lane owns one query; a key/value row is the same for the whole wave, so it is
// read into SGPRs. One wave per (head, tile of WAVE queries). Head size must be 128 or 64.
template <int DH>
__device__ __forceinline__ void attn_tile(const uint4* q4, const _Float16* K, const _Float16* V, int pos,
                                          int T, int qi, int tile0, float* out, int lane) {
    constexpr int P = DH / 2, KB = 8;
    const bool live = qi < T;
    unsigned int q[P];
    for (int i = 0; i < P / 4; i++) {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (live) v = q4[i];
        q[4 * i] = v.x; q[4 * i + 1] = v.y; q[4 * i + 2] = v.z; q[4 * i + 3] = v.w;
    }
    float o[DH];
    for (int i = 0; i < DH; i++) o[i] = 0.f;
    float m = -1e30f, l = 0.f;
    const float scale = 1.f / sqrtf((float)DH);
    int last = tile0 + WAVE < T ? tile0 + WAVE : T;
    const int N = pos + last, mine = pos + qi;
    for (int base = 0; base < N; base += KB) {
        float sc[KB];
        float mx = m;
        for (int j = 0; j < KB; j++) {
            const int s = base + j;
            // Four accumulators: a single chain would stall on its own latency with the few
            // waves that fit next to 220 registers.
            float a4[4] = {0.f, 0.f, 0.f, 0.f};
            if (s < N) {
                svu16ptr kr = (svu16ptr)(unsigned long long)(K + (size_t)s * DH);
                for (int c = 0; c < P / 16; c++) {
                    const vu16 kv = kr[c];
                    for (int i = 0; i < 16; i++) a4[i & 3] = dot2(q[16 * c + i], kv[i], a4[i & 3]);
                }
            }
            const float a = (a4[0] + a4[1]) + (a4[2] + a4[3]);
            sc[j] = s <= mine && s < N ? a * scale : -1e30f;
            mx = fmaxf(mx, sc[j]);
        }
        const float corr = __expf(m - mx);
        l *= corr;
        for (int i = 0; i < DH; i++) o[i] *= corr;
        // Two keys per step: v_dot2 of (p[s], p[s+1]) with (V[s][i], V[s+1][i]), the latter
        // packed by the scalar unit. Weights are scaled by 2^8 to stay clear of f16
        // subnormals (undone in the final division).
        for (int j = 0; j < KB; j += 2) {
            const int s = base + j;
            if (s >= N) break;
            const float p0 = __expf(sc[j] - mx), p1 = __expf(sc[j + 1] - mx);
            l += p0 + p1;
            hf2 pp;
            pp.x = (_Float16)(p0 * 256.f);
            pp.y = (_Float16)(p1 * 256.f);
            const unsigned int pw = __builtin_bit_cast(unsigned int, pp);
            svu16ptr va = (svu16ptr)(unsigned long long)(V + (size_t)s * DH);
            svu16ptr vb = (svu16ptr)(unsigned long long)(V + (size_t)(s + 1 < N ? s + 1 : s) * DH);
            for (int c = 0; c < P / 16; c++) {
                __builtin_amdgcn_sched_barrier(0);
                const vu16 a = va[c], b = vb[c];
                for (int i = 0; i < 16; i++) {
                    o[32 * c + 2 * i] = dot2(pw, (a[i] & 0xFFFFu) | (b[i] << 16), o[32 * c + 2 * i]);
                    o[32 * c + 2 * i + 1] = dot2(pw, (a[i] >> 16) | (b[i] & 0xFFFF0000u), o[32 * c + 2 * i + 1]);
                }
            }
        }
        m = mx;
    }
    if (!live) return;
    const float il = 1.f / (l * 256.f);
    for (int i = 0; i < DH; i++) out[i] = o[i] * il;
}

// Most waves per workgroup of the prompt attention kernels. A lane keeps a whole query
// row and its output row in registers (about 210 VGPRs at head size 128): with 16 waves of
// 64 lanes the compiler had only 128 per lane and spilled 254 of them on gfx942. Must
// match `max_attn_waves` in qmodel.rs.
#define QB_ATTN_WAVES (WAVE == 64 ? 8 : 16)

// The waves of a workgroup take consecutive query tiles of one head and walk the same
// keys, so one scalar-cache miss serves all of them.
__launch_bounds__(QB_ATTN_WAVES * WAVE)
extern "C" __global__ void qb_attn(const _Float16* __restrict__ q, const _Float16* __restrict__ kc,
                                   const _Float16* __restrict__ vc, int dims, int max_seq, int pos, int T,
                                   float* __restrict__ out /* [T][H*dh] */) {
    const int H = dims & 255, KH = (dims >> 8) & 255, dh = dims >> 16;
    const int lane = threadIdx.x & (WAVE - 1), nw = blockDim.x / WAVE;
    const int parts = gridDim.x / H, h = blockIdx.x / parts;
    const int tile0 = (blockIdx.x % parts * nw + wave_index()) * WAVE;
    const int qi = tile0 + lane, kh = h / (H / KH);
    const _Float16* K = kc + (size_t)kh * max_seq * dh;
    const _Float16* V = vc + (size_t)kh * max_seq * dh;
    const uint4* q4 = (const uint4*)(q + ((size_t)h * T + qi) * dh);
    float* o = out + (size_t)qi * (H * dh) + h * dh;
    if (dh == 128) attn_tile<128>(q4, K, V, pos, T, qi, tile0, o, lane);
    else attn_tile<64>(q4, K, V, pos, T, qi, tile0, o, lane);
}

// ── Prompt attention with K/V tiles in LDS, query heads of one KV head together ──
// qb_attn gives every (query head, tile of WAVE queries) its own wave, and each wave
// reads the keys and values of its KV head again: with grouped-query attention the
// same K/V rows are fetched H/KH times (Qwen3-4B 4x, Qwen2.5 6-7x), and the T^2 term of
// long prompts is bound by those reads. Here one workgroup takes one KV head and TPG
// consecutive query tiles of all R = H/KH query heads that share it (R * TPG waves);
// the workgroup loads a tile of GQA_KT keys and values into LDS once and every wave
// reads them from there (all lanes of a wave read the same row: a broadcast).
//
// Arithmetic: every wave runs exactly the per-key code of attn_tile (same 8-key chunks
// from position 0, same dot2 order, same online-softmax update, same 2^8 scaling, its own
// causal bound N), only the source of the K/V words differs. The results are therefore
// the same bits as qb_attn (tests/attn_gqa_gpu.rs checks this and the f64 reference).
#define GQA_KT 32  // positions per LDS tile (multiple of the 8-key chunk)

template <int DH>
__device__ __forceinline__ void attn_tile_lds(const uint4* q4, const _Float16* K, const _Float16* V, int pos, int T,
                                              int qi, int tile0, int group_n, float* out, uint4* kt, uint4* vt) {
    constexpr int P = DH / 2, KB = 8, C = DH / 8;
    const bool live = qi < T;
    unsigned int q[P];
    for (int i = 0; i < P / 4; i++) {
        uint4 v = make_uint4(0, 0, 0, 0);
        if (live) v = q4[i];
        q[4 * i] = v.x; q[4 * i + 1] = v.y; q[4 * i + 2] = v.z; q[4 * i + 3] = v.w;
    }
    float o[DH];
    for (int i = 0; i < DH; i++) o[i] = 0.f;
    float m = -1e30f, l = 0.f;
    const float scale = 1.f / sqrtf((float)DH);
    // This wave's causal bound, as in attn_tile (tile0 >= T: the wave only helps loading).
    const int last = tile0 + WAVE < T ? tile0 + WAVE : T;
    const int N = tile0 < T ? pos + last : 0, mine = pos + qi;
    const uint4* Kg = (const uint4*)K;
    const uint4* Vg = (const uint4*)V;
    for (int tb = 0; tb < group_n; tb += GQA_KT) {
        // Cooperative load of positions tb .. tb + GQA_KT (zeros past the group's bound).
        for (int i = threadIdx.x; i < GQA_KT * C; i += blockDim.x) {
            const int s = tb + i / C;
            const bool in = s < group_n;
            kt[i] = in ? Kg[(size_t)s * C + i % C] : make_uint4(0, 0, 0, 0);
            vt[i] = in ? Vg[(size_t)s * C + i % C] : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int tend = tb + GQA_KT < N ? tb + GQA_KT : N;
        for (int base = tb; base < tend; base += KB) {
            float sc[KB];
            float mx = m;
            for (int j = 0; j < KB; j++) {
                const int s = base + j;
                float a4[4] = {0.f, 0.f, 0.f, 0.f};
                if (s < N) {
                    const uint4* kr = kt + (s - tb) * C;
                    for (int c = 0; c < C; c++) {
                        const uint4 kv = kr[c];
                        a4[0] = dot2(q[4 * c], kv.x, a4[0]);
                        a4[1] = dot2(q[4 * c + 1], kv.y, a4[1]);
                        a4[2] = dot2(q[4 * c + 2], kv.z, a4[2]);
                        a4[3] = dot2(q[4 * c + 3], kv.w, a4[3]);
                    }
                }
                const float a = (a4[0] + a4[1]) + (a4[2] + a4[3]);
                sc[j] = s <= mine && s < N ? a * scale : -1e30f;
                mx = fmaxf(mx, sc[j]);
            }
            const float corr = __expf(m - mx);
            l *= corr;
            for (int i = 0; i < DH; i++) o[i] *= corr;
            for (int j = 0; j < KB; j += 2) {
                const int s = base + j;
                if (s >= N) break;
                const float p0 = __expf(sc[j] - mx), p1 = __expf(sc[j + 1] - mx);
                l += p0 + p1;
                hf2 pp;
                pp.x = (_Float16)(p0 * 256.f);
                pp.y = (_Float16)(p1 * 256.f);
                const unsigned int pw = __builtin_bit_cast(unsigned int, pp);
                // s + 1 < N implies s + 1 < tb + GQA_KT: the chunk never crosses the tile.
                const uint4* va = vt + (s - tb) * C;
                const uint4* vb = vt + ((s + 1 < N ? s + 1 : s) - tb) * C;
                for (int c = 0; c < C; c++) {
                    const uint4 a = va[c], b = vb[c];
                    const unsigned int aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
                    for (int i = 0; i < 4; i++) {
                        o[8 * c + 2 * i] = dot2(pw, (aw[i] & 0xFFFFu) | (bw[i] << 16), o[8 * c + 2 * i]);
                        o[8 * c + 2 * i + 1] = dot2(pw, (aw[i] >> 16) | (bw[i] & 0xFFFF0000u), o[8 * c + 2 * i + 1]);
                    }
                }
            }
            m = mx;
        }
        __syncthreads();
    }
    if (!live) return;
    const float il = 1.f / (l * 256.f);
    for (int i = 0; i < DH; i++) out[i] = o[i] * il;
}

// Grid: KH x ceil(tiles / TPG) workgroups of R * TPG waves, R = H / KH; wave w takes query
// head kh * R + w % R and query tile (group tile) + w / R. Launch with tpg = TPG.
__launch_bounds__(QB_ATTN_WAVES * WAVE)
extern "C" __global__ void qb_attn_gqa(const _Float16* __restrict__ q, const _Float16* __restrict__ kc,
                                       const _Float16* __restrict__ vc, int dims, int max_seq, int pos, int T,
                                       int tpg, float* __restrict__ out /* [T][H*dh] */) {
    __shared__ uint4 kt[GQA_KT * 16], vt[GQA_KT * 16];  // GQA_KT rows of up to 128 f16
    const int H = dims & 255, KH = (dims >> 8) & 255, dh = dims >> 16, R = H / KH;
    const int lane = threadIdx.x & (WAVE - 1), w = wave_index();
    const int groups = gridDim.x / KH, kh = blockIdx.x / groups, gt = blockIdx.x % groups;
    const int h = kh * R + w % R;
    const int tile0 = (gt * tpg + w / R) * WAVE, qi = tile0 + lane;
    // Keys every wave of the group may need: up to the last live query of its last tile.
    const int glast = (gt + 1) * tpg * WAVE < T ? (gt + 1) * tpg * WAVE : T;
    const int group_n = gt * tpg * WAVE < T ? pos + glast : 0;
    const _Float16* K = kc + (size_t)kh * max_seq * dh;
    const _Float16* V = vc + (size_t)kh * max_seq * dh;
    const uint4* q4 = (const uint4*)(q + ((size_t)h * T + (qi < T ? qi : 0)) * dh);
    float* o = out + (size_t)qi * (H * dh) + h * dh;
    if (dh == 128) attn_tile_lds<128>(q4, K, V, pos, T, qi, tile0, group_n, o, kt, vt);
    else attn_tile_lds<64>(q4, K, V, pos, T, qi, tile0, group_n, o, kt, vt);
}

// The same grouping without LDS: one workgroup = the R query heads of one KV head (x TPG
// query tiles), each wave running attn_tile with K/V through scalar loads. The waves of a
// workgroup walk the same K/V rows, so one scalar-cache miss serves R heads instead of one
// (qb_attn puts consecutive query tiles of ONE head together, and only batch_attn of them).
// Same bits as qb_attn by construction (attn_tile itself). Grid and arguments as qb_attn_gqa.
__launch_bounds__(QB_ATTN_WAVES * WAVE)
extern "C" __global__ void qb_attn_grp(const _Float16* __restrict__ q, const _Float16* __restrict__ kc,
                                       const _Float16* __restrict__ vc, int dims, int max_seq, int pos, int T,
                                       int tpg, float* __restrict__ out /* [T][H*dh] */) {
    const int H = dims & 255, KH = (dims >> 8) & 255, dh = dims >> 16, R = H / KH;
    const int lane = threadIdx.x & (WAVE - 1), w = wave_index();
    const int groups = gridDim.x / KH, kh = blockIdx.x / groups, gt = blockIdx.x % groups;
    const int h = kh * R + w % R;
    const int tile0 = (gt * tpg + w / R) * WAVE, qi = tile0 + lane;
    if (tile0 >= T) return;
    const _Float16* K = kc + (size_t)kh * max_seq * dh;
    const _Float16* V = vc + (size_t)kh * max_seq * dh;
    const uint4* q4 = (const uint4*)(q + ((size_t)h * T + qi) * dh);
    float* o = out + (size_t)qi * (H * dh) + h * dh;
    if (dh == 128) attn_tile<128>(q4, K, V, pos, T, qi, tile0, o, lane);
    else attn_tile<64>(q4, K, V, pos, T, qi, tile0, o, lane);
}

// Norm buffer of one row of a batched hidden state (input of qi_head).
extern "C" __global__ void qb_last(const float* __restrict__ xt, const float* __restrict__ wn, int d,
                                   float* __restrict__ x, float* __restrict__ nb) {
    const int r = blockIdx.x * WAVE + threadIdx.x;
    emit_hidden(x, nb, wn, d, r, threadIdx.x, r < d ? xt[r] : 0.f);
}
