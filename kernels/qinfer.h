// qinfer.h — Shared code of the quantised inference kernels (qinfer.hip, qspec.hip).
//
// Layout ("pack"): a matrix [rows, cols] is cut into groups of WAVE rows. Inside a
// group everything is stored as 16-byte quads, interleaved by row, so lane `l` of a
// wave owns row `l` and every load of the wave is WAVE x 16 contiguous aligned bytes.
// All lanes need the same input element at the same time, so `x` is fetched with
// scalar loads (SGPRs): no per-lane traffic for the input vector at all.
//
// A super-block covers 256 columns:
//   Q4_K : 1 header quad (d|dmin f16, 12 bytes of 6-bit scales/mins) + 8 nibble quads
//   Q4_0 : 1 header quad (8 x f16 scale)                             + 8 nibble quads
//   Q8_0 : 1 header quad (8 x f16 scale)                             + 16 byte quads
//   Q6_K : 1 header quad (16 x i8 scale) + 8 low-nibble quads + 4 high-2-bit quads,
//          and one f16 `d` per (super-block, row) after the last super-block
//   Q5_K : the 9 quads of Q4_K + 2 high-bit quads (one 32-bit word per 32 columns)
//   Q5_0 : the 9 quads of Q4_0 + 2 high-bit quads (one 32-bit word per 32 columns)
//   BF16 / F16 : 32 quads, no header
// High-bit word of 32 columns: column `8 g + c` (g = 0..3 the code word, c = 0..7) sits
// in nibble slot n of word g (see below); its fifth bit is bit `8 (n >> 1) + 2 g + (n & 1)`,
// so `(H >> (2 g)) & 0x01010101` lines up with the low-nibble bytes of word g and
// `(H >> (2 g + 1)) & 0x01010101` with the high-nibble bytes.
// Codes are stored unsigned (zero points are applied through column sums of x).
// Nibble k of a word holds column 2k, nibble k+4 holds column 2k+1 (k = 0..3).
//
// Vector protocol between kernels ("norm buffer"): the producer of a hidden state
// writes, next to the residual `x`, the product xw = x * w with the weight of the
// NEXT RMSNorm, the sums of xw over 16 columns, and partial sums of x^2. The consumer
// turns the partial sums into 1/rms and scales its output, so no launch is spent on
// a norm. Layout: xw[d] | s16[d/16] | sq[ceil(d/WAVE)].
#pragma once
#include "common.h"

// Every fused multiply-add below is written out. With automatic contraction the 1-token and
// the K-token variants of the decode step could round differently, and speculative
// decoding relies on both giving the same bits.
#pragma clang fp contract(off)

#define QT_Q4K  0
#define QT_Q6K  1
#define QT_Q4_0 2
#define QT_Q8_0 3
#define QT_Q5K  4
#define QT_Q5_0 5
#define QT_BF16 6
#define QT_F16  7

#define STEP_WORDS 4  // u32 words per step record, see qi_embed
#define QMAX_WAVES (1024 / WAVE)

typedef const __attribute__((address_space(4))) float* sfptr;  // scalar-loaded floats
typedef float __attribute__((ext_vector_type(16))) vf16;
typedef const __attribute__((address_space(4))) vf16* svf16ptr;

__device__ __forceinline__ sfptr as_scalar(const float* p) {
    return (sfptr)(unsigned long long)p;
}
// Wave index inside the workgroup, marked uniform so that everything derived from it
// (column ranges, addresses of x) stays in scalar registers.
__device__ __forceinline__ int wave_index() {
    return (int)__builtin_amdgcn_readfirstlane(threadIdx.x / WAVE);
}
__device__ __forceinline__ float h2f(unsigned int v) {
    return (float)__builtin_bit_cast(_Float16, (unsigned short)v);
}
__device__ __forceinline__ float ub(unsigned int v, int k) {
    return (float)((v >> (8 * k)) & 0xFFu);  // v_cvt_f32_ubyte{k}
}

// Work-item index the optimiser cannot trace. Inside the long-running step kernel it would
// otherwise precompute every per-lane address of every stage up front and spill them.
__device__ __forceinline__ int local_index() {
    int t = threadIdx.x;
    __asm__ volatile("" : "+v"(t));
    return t;
}

// Dot product of 8 unsigned codes given as two words of 4 bytes each, with columns
// lo = {0, 4, 1, 5}, hi = {2, 6, 3, 7}.
__device__ __forceinline__ float dot8(float a, unsigned int lo, unsigned int hi,
                                      const vf16& x, int o) {
    a = __builtin_fmaf(x[o + 0], ub(lo, 0), a);
    a = __builtin_fmaf(x[o + 1], ub(lo, 2), a);
    a = __builtin_fmaf(x[o + 2], ub(hi, 0), a);
    a = __builtin_fmaf(x[o + 3], ub(hi, 2), a);
    a = __builtin_fmaf(x[o + 4], ub(lo, 1), a);
    a = __builtin_fmaf(x[o + 5], ub(lo, 3), a);
    a = __builtin_fmaf(x[o + 6], ub(hi, 1), a);
    a = __builtin_fmaf(x[o + 7], ub(hi, 3), a);
    return a;
}

// 16 columns of 4-bit codes held in two words.
__device__ __forceinline__ float dot16_q4(float a, unsigned int w0, unsigned int w1, const vf16& x) {
    const unsigned int m = 0x0F0F0F0Fu;
    a = dot8(a, w0 & m, (w0 >> 4) & m, x, 0);
    a = dot8(a, w1 & m, (w1 >> 4) & m, x, 8);
    return a;
}

// 16 columns of 6-bit codes: two low-nibble words plus one word of high 2-bit fields.
__device__ __forceinline__ float dot16_q6(unsigned int w0, unsigned int w1, unsigned int h, const vf16& x) {
    const unsigned int m = 0x0F0F0F0Fu, t = 0x30303030u;
    float a = 0.f;
    a = dot8(a, (w0 & m) | ((h << 4) & t), ((w0 >> 4) & m) | ((h << 2) & t), x, 0);
    a = dot8(a, (w1 & m) | (h & t), ((w1 >> 4) & m) | ((h >> 2) & t), x, 8);
    return a;
}

// 16 columns of 5-bit codes: two low-nibble words (code words g0 and g0 + 1) plus the
// high-bit word H of their 32 columns.
__device__ __forceinline__ float dot16_q5(float a, unsigned int w0, unsigned int w1, unsigned int H, int g0,
                                          const vf16& x) {
    const unsigned int m = 0x0F0F0F0Fu, b = 0x01010101u;
    const int s = 2 * g0;
    a = dot8(a, (w0 & m) | (((H >> s) & b) << 4), ((w0 >> 4) & m) | (((H >> (s + 1)) & b) << 4), x, 0);
    a = dot8(a, (w1 & m) | (((H >> (s + 2)) & b) << 4), ((w1 >> 4) & m) | (((H >> (s + 3)) & b) << 4), x, 8);
    return a;
}

// Quads per super-block of each type (compile-time form for templates).
#define QUADS(T) ((T) == QT_Q6K ? 13 : (T) == QT_Q8_0 ? 17 : (T) >= QT_BF16 ? 32 : ((T) == QT_Q5K || (T) == QT_Q5_0) ? 11 : 9)

// Number of quads per super-block of each type.
__device__ __forceinline__ int quads_per_sb(int type) {
    return QUADS(type);
}

// One row (= one lane) of a packed group times K input vectors, over super-blocks w, w+W,
// w+2W, ... `g` is the group base; input k starts at `xp + k * xs`, its sums over 16
// columns at `sp + k * ss`. The weights are read and unpacked once. The operations on
// one vector do not depend on K, so the result is the same to the bit.
template <int TYPE, int K>
__device__ __forceinline__ void row_dot_t(const uint4* __restrict__ g, const float* xp, int xs, const float* sp,
                                          int ss, int cols, int w, int W, int lane, float* y) {
    sfptr x = as_scalar(xp);
    sfptr s16 = as_scalar(sp);
    const int nsb = (cols + 255) >> 8;
    const int nblk = cols >> 5;
    const int Q = QUADS(TYPE);
    const unsigned short* dtab = (const unsigned short*)(g + (size_t)nsb * Q * WAVE);
    for (int k = 0; k < K; k++) y[k] = 0.f;
    for (int s = w; s < nsb; s += W) {
        const uint4* p = g + (size_t)s * (Q * WAVE) + lane;
#define XV(k, i) (((svf16ptr)(x + (k) * xs + s * 256))[i])
#define SX(k, i) ((s16 + (k) * ss + s * 16)[i])
        if (TYPE == QT_Q4K || TYPE == QT_Q5K) {
            uint4 h = p[0];
            uint4 q[8], hb[2];
            for (int b = 0; b < 8; b++) q[b] = p[(1 + b) * WAVE];
            if (TYPE == QT_Q5K) for (int b = 0; b < 2; b++) hb[b] = p[(9 + b) * WAVE];
            const float d = h2f(h.x), dm = h2f(h.x >> 16);
            const unsigned int s0 = h.y & 0x3F3F3F3Fu, m0 = h.z & 0x3F3F3F3Fu;
            const unsigned int s1 = (h.w & 0x0F0F0F0Fu) | ((h.y >> 2) & 0x30303030u);
            const unsigned int m1 = ((h.w >> 4) & 0x0F0F0F0Fu) | ((h.z >> 2) & 0x30303030u);
            float pos[K], neg[K];
            for (int k = 0; k < K; k++) pos[k] = neg[k] = 0.f;
            for (int b = 0; b < 8; b++) {
                const float sc = ub(b < 4 ? s0 : s1, b & 3), mn = ub(b < 4 ? m0 : m1, b & 3);
                float a[K];
                const uint4 hh = TYPE == QT_Q5K ? hb[b >> 2] : make_uint4(0, 0, 0, 0);
                const unsigned int H = (b & 3) == 0 ? hh.x : (b & 3) == 1 ? hh.y : (b & 3) == 2 ? hh.z : hh.w;
                for (int k = 0; k < K; k++)
                    a[k] = TYPE == QT_Q5K ? dot16_q5(0.f, q[b].x, q[b].y, H, 0, XV(k, 2 * b))
                                          : dot16_q4(0.f, q[b].x, q[b].y, XV(k, 2 * b));
                if (K > 1) __builtin_amdgcn_sched_barrier(0);
                for (int k = 0; k < K; k++) {
                    a[k] = TYPE == QT_Q5K ? dot16_q5(a[k], q[b].z, q[b].w, H, 2, XV(k, 2 * b + 1))
                                          : dot16_q4(a[k], q[b].z, q[b].w, XV(k, 2 * b + 1));
                    pos[k] = __builtin_fmaf(a[k], sc, pos[k]);
                    neg[k] = __builtin_fmaf(SX(k, 2 * b) + SX(k, 2 * b + 1), mn, neg[k]);
                }
                if (K > 1) __builtin_amdgcn_sched_barrier(0);
            }
            for (int k = 0; k < K; k++) y[k] = __builtin_fmaf(-dm, neg[k], __builtin_fmaf(d, pos[k], y[k]));
        } else if (TYPE == QT_Q6K) {
            uint4 sc = p[0];
            uint4 q[8], hb[4];
            for (int b = 0; b < 8; b++) q[b] = p[(1 + b) * WAVE];
            for (int b = 0; b < 4; b++) hb[b] = p[(9 + b) * WAVE];
            const float d = h2f(dtab[s * WAVE + lane]);
            float pos[K];
            for (int k = 0; k < K; k++) pos[k] = 0.f;
            for (int b = 0; b < 8; b++) {
                const uint4 hh = hb[b >> 1];
                const unsigned int h0 = (b & 1) ? hh.z : hh.x, h1 = (b & 1) ? hh.w : hh.y;
                const unsigned int sw = b < 2 ? sc.x : b < 4 ? sc.y : b < 6 ? sc.z : sc.w;
                const int sh = (b & 1) * 16;
                const float c0 = (float)(((int)(sw << (24 - sh))) >> 24);
                const float c1 = (float)(((int)(sw << (16 - sh))) >> 24);
                for (int k = 0; k < K; k++)
                    pos[k] = __builtin_fmaf(__builtin_fmaf(-32.f, SX(k, 2 * b), dot16_q6(q[b].x, q[b].y, h0, XV(k, 2 * b))), c0, pos[k]);
                if (K > 1) __builtin_amdgcn_sched_barrier(0);
                for (int k = 0; k < K; k++)
                    pos[k] = __builtin_fmaf(__builtin_fmaf(-32.f, SX(k, 2 * b + 1), dot16_q6(q[b].z, q[b].w, h1, XV(k, 2 * b + 1))), c1, pos[k]);
                if (K > 1) __builtin_amdgcn_sched_barrier(0);
            }
            for (int k = 0; k < K; k++) y[k] = __builtin_fmaf(d, pos[k], y[k]);
        } else {
            const int nb = nblk - s * 8 < 8 ? nblk - s * 8 : 8;
            uint4 h = make_uint4(0, 0, 0, 0);
            if (TYPE < QT_BF16) h = p[0];
            for (int b = 0; b < nb; b++) {
                const unsigned int hw = b < 2 ? h.x : b < 4 ? h.y : b < 6 ? h.z : h.w;
                const float sc = h2f(hw >> ((b & 1) * 16));
                uint4 q4[4];
                const int nq = TYPE == QT_Q4_0 || TYPE == QT_Q5_0 ? 1 : TYPE == QT_Q8_0 ? 2 : 4;
                const int first = TYPE == QT_Q4_0 || TYPE == QT_Q5_0 ? 1 + b : TYPE == QT_Q8_0 ? 1 + 2 * b : 4 * b;
                for (int i = 0; i < nq; i++) q4[i] = p[(first + i) * WAVE];
                unsigned int H = 0;
                if (TYPE == QT_Q5_0) {
                    const uint4 hh = p[(9 + (b >> 2)) * WAVE];
                    H = (b & 3) == 0 ? hh.x : (b & 3) == 1 ? hh.y : (b & 3) == 2 ? hh.z : hh.w;
                }
                for (int k = 0; k < K; k++) {
                    const vf16 x0 = XV(k, 2 * b), x1 = XV(k, 2 * b + 1);
                    if (TYPE == QT_Q4_0 || TYPE == QT_Q8_0 || TYPE == QT_Q5_0) {
                        float a;
                        if (TYPE == QT_Q4_0) {
                            a = dot16_q4(0.f, q4[0].x, q4[0].y, x0);
                            a = dot16_q4(a, q4[0].z, q4[0].w, x1);
                        } else if (TYPE == QT_Q5_0) {
                            a = dot16_q5(0.f, q4[0].x, q4[0].y, H, 0, x0);
                            a = dot16_q5(a, q4[0].z, q4[0].w, H, 2, x1);
                        } else {
                            a = dot8(0.f, q4[0].x, q4[0].y, x0, 0);
                            a = dot8(a, q4[0].z, q4[0].w, x0, 8);
                            a = dot8(a, q4[1].x, q4[1].y, x1, 0);
                            a = dot8(a, q4[1].z, q4[1].w, x1, 8);
                        }
                        const float zero = TYPE == QT_Q4_0 ? -8.f : TYPE == QT_Q5_0 ? -16.f : -128.f;
                        a = __builtin_fmaf(zero, SX(k, 2 * b) + SX(k, 2 * b + 1), a);
                        y[k] = __builtin_fmaf(a, sc, y[k]);
                    } else {
                        for (int c = 0; c < 32; c += 2) {
                            const uint4 v = q4[c >> 3];
                            const int i = (c >> 1) & 3;
                            const unsigned int u = i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
                            const float xa = c < 16 ? x0[c & 15] : x1[c & 15];
                            const float xb = c < 16 ? x0[(c & 15) + 1] : x1[(c & 15) + 1];
                            const float wa = TYPE == QT_BF16 ? __uint_as_float(u << 16) : h2f(u);
                            const float wb = TYPE == QT_BF16 ? __uint_as_float(u & 0xFFFF0000u) : h2f(u >> 16);
                            y[k] = __builtin_fmaf(xa, wa, y[k]);
                            y[k] = __builtin_fmaf(xb, wb, y[k]);
                        }
                    }
                    if (K > 1) __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
#undef XV
#undef SX
    }
}

// Runtime type switch (uniform branch) over the encodings in the bit set SET.
#define QSET(t) (1 << (t))
#define QSET_ANY 255
template <int SET, int K>
__device__ __forceinline__ void row_dot_k(int type, const uint4* __restrict__ g, const float* x, int xs,
                                          const float* s16, int ss, int cols, int w, int W, int lane, float* y) {
#define QCASE(T)                                                                             \
    if ((SET & QSET(T)) && ((SET & ~QSET(T)) == 0 || type == T)) {                           \
        row_dot_t<T, K>(g, x, xs, s16, ss, cols, w, W, lane, y);                             \
        return;                                                                              \
    }
    QCASE(QT_Q4K) QCASE(QT_Q6K) QCASE(QT_Q4_0) QCASE(QT_Q8_0) QCASE(QT_Q5K) QCASE(QT_Q5_0) QCASE(QT_BF16) QCASE(QT_F16)
#undef QCASE
}
// One vector, any encoding.
__device__ __forceinline__ float row_dot(int type, const uint4* __restrict__ g, const float* x,
                                         const float* s16, int cols, int w, int W, int lane) {
    float y = 0.f;
    row_dot_k<QSET_ANY, 1>(type, g, x, 0, s16, 0, cols, w, W, lane, &y);
    return y;
}

// Quads per group of WAVE rows (Q6_K carries its f16 table at the end).
__device__ __forceinline__ size_t group_quads(int type, int cols) {
    const int nsb = (cols + 255) >> 8;
    size_t q = (size_t)nsb * quads_per_sb(type) * WAVE;
    if (type == QT_Q6K) q += (size_t)nsb * WAVE / 8;
    return q;
}

// Sum v over the 16-lane cluster of each lane.
__device__ __forceinline__ float cluster16_sum(float v) {
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, WAVE);
    return v;
}

// 1/rms of the hidden state described by a norm buffer (every wave computes it).
__device__ __forceinline__ float norm_inv_rms(const float* __restrict__ nb, int d, float eps) {
    const int lane = local_index() & (WAVE - 1);
    const float* sq = nb + d + d / 16;
    const int n = (d + WAVE - 1) / WAVE;
    float s = 0.f;
    for (int i = lane; i < n; i += WAVE) s += sq[i];
    s = wave_sum_f32(s);
    return 1.f / sqrtf(s / (float)d + eps);
}

// Store row `r` of a hidden state and its share of the norm buffer.
__device__ __forceinline__ void emit_hidden(float* __restrict__ x, float* __restrict__ nb,
                                            const float* __restrict__ wn, int d, int r, int lane, float v) {
    const bool ok = r < d;
    if (!ok) v = 0.f;
    float p = ok ? v * wn[r] : 0.f;
    const float s = cluster16_sum(p);
    const float q = wave_sum_f32(v * v);
    if (ok) {
        x[r] = v;
        nb[r] = p;
        if ((r & 15) == 0) nb[d + r / 16] = s;
    }
    if (lane == 0) nb[d + d / 16 + r / WAVE] = q;
}

// Sum `y` over the waves [first, first + n) of the workgroup into wave `first`.
// Every wave must call it with its own (first, n) range.
__device__ __forceinline__ float waves_reduce(float y, float* lds, int w, int first, int n, int lane) {
    lds[w * WAVE + lane] = y;
    __syncthreads();
    if (w != first) return 0.f;
    float s = 0.f;
    for (int i = 0; i < n; i++) s += lds[(first + i) * WAVE + lane];
    return s;
}

// ── Token embedding: one row of a packed matrix ───────────────────────────────
// `steps` has one 16-byte record per position: u64 argmax key (written by qi_head; the
// low word is the bit-inverted token of that position), u32 barrier counter, u32 state.
// Grid: ceil(d/WAVE) x (WAVE lanes).
__device__ __forceinline__ float pack_elem(int type, const uint4* g, int cols, int lane, int c) {
    const int s = c >> 8, i = c & 255, nsb = (cols + 255) >> 8;
    const unsigned int* p = (const unsigned int*)(g + (size_t)s * (quads_per_sb(type) * WAVE) + lane);
    const int stride = 4 * WAVE;  // words between consecutive quads of one row
    const int word = i >> 3, k = i & 7;
    const int nib = (k >> 1) + (k & 1) * 4;
    if (type == QT_Q4K || type == QT_Q4_0 || type == QT_Q6K || type == QT_Q5K || type == QT_Q5_0) {
        const unsigned int v = p[(1 + (word >> 2)) * stride + (word & 3)];
        int lo = (v >> (4 * nib)) & 15;
        if (type == QT_Q5K || type == QT_Q5_0) {
            const int b = i >> 5;
            const unsigned int H = p[(9 + (b >> 2)) * stride + (b & 3)];
            lo |= (int)((H >> (8 * (nib >> 1) + 2 * (word & 3) + (nib & 1))) & 1) << 4;
        }
        if (type == QT_Q4_0 || type == QT_Q5_0) {
            const int b = i >> 5;
            return h2f(p[b >> 1] >> ((b & 1) * 16)) * (float)(lo - (type == QT_Q5_0 ? 16 : 8));
        }
        if (type == QT_Q4K || type == QT_Q5K) {
            const int b = i >> 5, j = b & 3;
            unsigned int sc, mn;
            if (b < 4) {
                sc = (p[1] >> (8 * j)) & 63; mn = (p[2] >> (8 * j)) & 63;
            } else {
                const unsigned int t = (p[3] >> (8 * j)) & 255;
                sc = (t & 15) | (((p[1] >> (8 * j + 6)) & 3) << 4);
                mn = (t >> 4) | (((p[2] >> (8 * j + 6)) & 3) << 4);
            }
            return h2f(p[0]) * (float)sc * (float)lo - h2f(p[0] >> 16) * (float)mn;
        }
        const int b16 = i >> 4;
        const unsigned int h = p[(9 + (b16 >> 2)) * stride + (b16 & 3)];
        // nibble n of word (0|1) within the 16 columns: byte n/2, field (n&1) + 2*word
        const int fld = (nib >> 1) * 8 + ((nib & 1) + 2 * (word & 1)) * 2;
        const int code = lo | (((h >> fld) & 3) << 4);
        const int sc = ((int)(p[b16 >> 2] << (24 - 8 * (b16 & 3)))) >> 24;
        const unsigned short* dt = (const unsigned short*)(g + (size_t)nsb * 13 * WAVE);
        return h2f(dt[s * WAVE + lane]) * (float)sc * (float)(code - 32);
    }
    if (type == QT_Q8_0) {
        const int b = i >> 5, e = i & 7;
        // dot8 order: lo = {0,4,1,5}, hi = {2,6,3,7}
        const int half = (e >> 1) & 1;                // 0 -> lo, 1 -> hi
        const int byte = (e & 1) * 2 + (e >> 2);
        const int wi = (i >> 3) * 2 + half;           // word index within the super-block
        const unsigned int v = p[(1 + (wi >> 2)) * stride + (wi & 3)];
        return h2f(p[b >> 1] >> ((b & 1) * 16)) * (float)((int)((v >> (8 * byte)) & 255) - 128);
    }
    const unsigned int v = p[(i >> 3) * stride + ((i & 7) >> 1)] >> ((i & 1) * 16);
    return type == QT_BF16 ? __uint_as_float(v << 16) : h2f(v);
}

__device__ __forceinline__ void embed_item(int g, int tok, int type, const uint4* W, int d, const float* wn,
                                           float* x, float* nb) {
    const int lane = threadIdx.x & (WAVE - 1), r = g * WAVE + lane;
    const uint4* p = W + (size_t)(tok / WAVE) * group_quads(type, d);
    emit_hidden(x, nb, wn, d, r, lane, r < d ? pack_elem(type, p, d, tok % WAVE, r) : 0.f);
}

// ── Q, K, V projections ───────────────────────────────────────────────────────
// One workgroup per group of WAVE output rows; out = [q | k | v], already scaled by
// 1/rms. `types` packs three 8-bit type ids. `bias` is null or [q | k | v].
__device__ __forceinline__ void qkv_item(int item, int w, int W, float* lds, const float* nb, int d, float eps,
                                         const uint4* Wq, const uint4* Wk, const uint4* Wv, int types,
                                         int qdim, int kdim, const float* bias, float* out) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int gq = qdim / WAVE, gk = kdim / WAVE;
    int g = item, type = types & 255;
    const uint4* M = Wq;
    if (g >= gq + gk) { g -= gq + gk; M = Wv; type = (types >> 16) & 255; }
    else if (g >= gq) { g -= gq; M = Wk; type = (types >> 8) & 255; }
    float y = row_dot(type, M + (size_t)g * group_quads(type, d), nb, nb + d, d, w, W, lane);
    if (W > 1) y = waves_reduce(y, lds, w, 0, W, lane);
    if (w != 0) return;
    const int r = item * WAVE + lane;
    y *= norm_inv_rms(nb, d, eps);
    out[r] = bias ? y + bias[r] : y;
}

// ── Gate and up projections + SiLU(gate) * up ─────────────────────────────────
// First half of the waves computes gate rows, second half the same up rows.
// h16 receives the sums of h over 16 columns.
// Store SiLU(gate) * up for one row and the sum over its 16-row cluster.
__device__ __forceinline__ void silu_emit(int r, int lane, float gv, float uv, int ff, float* h, float* h16) {
    const float v = r < ff ? uv * gv / (1.f + __expf(-gv)) : 0.f;
    const float s = cluster16_sum(v);
    if (r < ff) {
        h[r] = v;
        if ((r & 15) == 0) h16[r / 16] = s;
    }
}
__device__ __forceinline__ void gate_up_item(int item, int w, int H, float* lds, const float* nb, int d, float eps,
                                             const uint4* Wg, const uint4* Wu, int types, int ff,
                                             float* h, float* h16) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int up = w >= H;
    const int type = up ? (types >> 8) & 255 : types & 255;
    const uint4* M = (up ? Wu : Wg) + (size_t)item * group_quads(type, d);
    const float y = row_dot(type, M, nb, nb + d, d, w - up * H, H, lane);
    lds[w * WAVE + lane] = y;
    __syncthreads();
    if (w != 0) return;
    float gv = 0.f, uv = 0.f;
    for (int i = 0; i < H; i++) { gv += lds[i * WAVE + lane]; uv += lds[(H + i) * WAVE + lane]; }
    const float ir = norm_inv_rms(nb, d, eps);
    gv *= ir; uv *= ir;
    silu_emit(item * WAVE + lane, lane, gv, uv, ff, h, h16);
}

// ── Projection back to the residual stream ────────────────────────────────────
// x += W * in, then emit the norm buffer for the next RMSNorm weight `wn`.
__device__ __forceinline__ void proj_item(int item, int w, int nw, float* lds, const float* in, const float* in16,
                                          int cols, const uint4* W, int type, float* x, const float* wn, int d,
                                          float* nb) {
    const int lane = threadIdx.x & (WAVE - 1);
    float y = row_dot(type, W + (size_t)item * group_quads(type, cols), in, in16, cols, w, nw, lane);
    if (nw > 1) y = waves_reduce(y, lds, w, 0, nw, lane);
    if (w != 0) return;
    const int r = item * WAVE + lane;
    emit_hidden(x, nb, wn, d, r, lane, r < d ? x[r] + y : 0.f);
}

// ── Output layer + argmax ─────────────────────────────────────────────────────
// The key of step record `pos` (zero before the step) receives max over rows of
// (order-preserving bits of the logit) << 32 | ~token, so ties pick the lowest id.
// Store one logit row per lane and fold the wave's best one into the argmax key.
__device__ __forceinline__ void head_emit(int r, int lane, int item, float y, int vocab, float* logits,
                                          unsigned long long* key_out) {
    if (r < vocab) logits[r] = y; else y = -INFINITY;
    const float best = wave_max_f32(y);
    int id = y == best ? lane : WAVE;
    for (int o = WAVE / 2; o > 0; o >>= 1) { int t = wave_xor_i32(id, o); id = t < id ? t : id; }
    if (lane == 0) {
        unsigned int b = __float_as_uint(best);
        b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
        const unsigned long long key = ((unsigned long long)b << 32) | (unsigned int)~(unsigned int)(item * WAVE + id);
        atomicMax(key_out, key);
    }
}
__device__ __forceinline__ void head_item(int item, int w, int nw, float* lds, const float* nb, int d, float eps,
                                          const uint4* W, int type, int vocab, float* logits,
                                          unsigned long long* key_out) {
    const int lane = threadIdx.x & (WAVE - 1);
    float y = row_dot(type, W + (size_t)item * group_quads(type, d), nb, nb + d, d, w, nw, lane);
    if (nw > 1) y = waves_reduce(y, lds, w, 0, nw, lane);
    if (w != 0) return;
    head_emit(item * WAVE + lane, lane, item, y * norm_inv_rms(nb, d, eps), vocab, logits, key_out);
}

// ── Decode attention: q/k norm, RoPE, KV append, softmax, weighted sum ────────
// KV cache is f16, [kv_head][position][dh]. qn/kn are null when the model has no q/k norm.
// Output: o[heads * dh] and its sums over 16 columns.
//
// A key row is dh/8 quads of 8 f16, one per lane, so a wave covers WAVE / (dh/8)
// positions per load and every lane keeps its own query elements in registers.
// The work is cut into jobs = (kv head, up to AH of its query heads, range of
// positions): query heads that share keys read them once, and long contexts spread over
// many workgroups. AH = 4 saves bandwidth when the cache is long, AH = 1 has the shorter
// critical path when it is short; the host picks the kernel by position. Each job ends with a partial softmax (max, sum, weighted values) in
// `part`; the workgroup that completes a set of ranges merges them.
#define APOS 512             // positions per job, at most
#define ATTN_LDS 4128
#define PART_HEAD 1024       // words of `part` reserved for the completion counters

__device__ __forceinline__ void unpack8(uint4 v, float* f) {
    f[0] = h2f(v.x); f[1] = h2f(v.x >> 16); f[2] = h2f(v.y); f[3] = h2f(v.y >> 16);
    f[4] = h2f(v.z); f[5] = h2f(v.z >> 16); f[6] = h2f(v.w); f[7] = h2f(v.w >> 16);
}
__device__ __forceinline__ uint4 pack8(const float* f) {
    unsigned int r[4];
    for (int i = 0; i < 4; i++)
        r[i] = (unsigned int)__builtin_bit_cast(unsigned short, (_Float16)f[2 * i]) |
               (unsigned int)__builtin_bit_cast(unsigned short, (_Float16)f[2 * i + 1]) << 16;
    return make_uint4(r[0], r[1], r[2], r[3]);
}

// Ranges that n positions are cut into, given `sets` (kv head, head group) pairs and G
// workgroups. Must match `attn_parts` in qmodel.rs.
__device__ __forceinline__ int attn_parts(int n, int sets, int G) {
    if (n <= 128) return 1;
    const int need = (n + APOS - 1) / APOS, want = (n + 127) / 128, fit = G / sets;
    const int p = want < fit ? want : fit;
    return p > need ? p : need;
}

template <int DH, int AH>
__device__ __forceinline__ void attn_job(int set, int part, int parts, float* lds, const float* qkv, int H, int KH,
                                         const float* qn, const float* kn, float eps, const float* rope,
                                         _Float16* kc, _Float16* vc, int max_seq, int pos, bool store, float* buf,
                                         float* o, float* o16) {
    constexpr int C = DH / 8, HD = DH / 2, UNROLL = 2;  // lanes per position, half head
    const int t = local_index(), lane = t & (WAVE - 1), w = wave_index(), nw = blockDim.x / WAVE;
    const int R = H / KH, groups = (R + AH - 1) / AH, kh = set / groups, h0 = set % groups * AH;
    const int nh = R - h0 < AH ? R - h0 : AH;  // live query heads of this job
    const int c = t % C, slot = t / C, slots = blockDim.x / C;
    const int len = ((pos + 1 + parts - 1) / parts + slots - 1) / slots * slots;
    const int p0 = part * len, p1 = p0 + len < pos + 1 ? p0 + len : pos + 1;
    // The current position is always the last one of the last part. It is not in the cache
    // yet, so it is handled apart from the loops over memory.
    const bool has_cur = part == parts - 1;
    const int n = p1 > p0 ? p1 - p0 : 0, nm = has_cur ? n - 1 : n;
    const float* qr = qkv + (kh * R + h0) * DH;
    const float* kr = qkv + (H + kh) * DH;
    const float* vr = qkv + (H + KH + kh) * DH;
    _Float16* K = kc + (size_t)kh * max_seq * DH;
    _Float16* V = vc + (size_t)kh * max_seq * DH;
    float *raw = lds, *rd = lds + (AH + 1) * DH, *rot = lds + 1024, *vcur = rot + (AH + 1) * DH, *sc = lds + 2048, *re = rd + 64;

    // Raw queries (AH rows) and key (last row), with the squares summed per WAVE elements.
    for (int i = t; i < (AH + 1) * DH; i += blockDim.x) {
        const int r = i / DH;
        const float v = r == AH ? kr[i % DH] : r < nh ? qr[i] : 0.f;
        raw[i] = v;
        if (qn) {
            const float s = wave_sum_f32(v * v);
            if (lane == 0) rd[i / WAVE] = s;
        }
    }
    __syncthreads();
    // Normalise and rotate: rows of `rot` are the queries, then the key.
    for (int i = t; i < (AH + 1) * DH; i += blockDim.x) {
        const int r = i / DH, e = i % DH, a = e % HD, b = a + HD;
        const float* nw8 = r == AH ? kn : qn;
        float x = raw[r * DH + a], y = raw[r * DH + b];
        if (qn) {
            float s = 0.f;
            for (int j = 0; j < DH / WAVE; j++) s += rd[r * (DH / WAVE) + j];
            s = 1.f / sqrtf(s / DH + eps);
            x *= nw8[a] * s;
            y *= nw8[b] * s;
        }
        const float co = rope[((size_t)pos * HD + a) * 2], si = rope[((size_t)pos * HD + a) * 2 + 1];
        const float v = e >= HD ? y * co + x * si : x * co - y * si;
        rot[i] = r == AH ? (float)(_Float16)v : v;
    }
    if (t < DH) vcur[t] = (float)(_Float16)vr[t];
    __syncthreads();
    if (store && slot == 0 && h0 == 0 && has_cur) {
        ((uint4*)(K + (size_t)pos * DH))[c] = pack8(rot + AH * DH + 8 * c);
        ((uint4*)(V + (size_t)pos * DH))[c] = pack8(vcur + 8 * c);
    }
    // This lane's 8 elements of each query.
    float q8[AH][8];
    for (int r = 0; r < AH; r++)
        for (int i = 0; i < 8; i++) q8[r][i] = rot[r * DH + 8 * c + i];
    const uint4* K4 = (const uint4*)K + (size_t)p0 * C + c;
    const uint4* V4 = (const uint4*)V + (size_t)p0 * C + c;

    // Scores: one position per cluster of C lanes.
    const float scale = 1.f / sqrtf((float)DH);
    float mx[AH];
    for (int r = 0; r < AH; r++) mx[r] = -1e30f;
    for (int s = slot; s < nm; s += UNROLL * slots) {
        uint4 kq[UNROLL];
        for (int u = 0; u < UNROLL; u++) {
            const int p = s + u * slots;
            kq[u] = make_uint4(0, 0, 0, 0);
            if (p < nm) kq[u] = K4[(size_t)p * C];
        }
        for (int u = 0; u < UNROLL; u++) {
            const int p = s + u * slots;
            float k[8];
            unpack8(kq[u], k);
            for (int r = 0; r < AH; r++) {
                float dot = 0.f;
                for (int i = 0; i < 8; i++) dot = __builtin_fmaf(q8[r][i], k[i], dot);
                for (int x = C / 2; x > 0; x >>= 1) dot += __shfl_xor(dot, x, WAVE);
                if (p < nm) {
                    dot *= scale;
                    if (c == 0) sc[p * AH + r] = dot;
                    mx[r] = fmaxf(mx[r], dot);
                }
            }
        }
    }
    if (has_cur && w == 0) {
        for (int r = 0; r < AH; r++) {
            float dot = 0.f;
            for (int i = 0; i < DH / WAVE; i++) dot += rot[r * DH + i * WAVE + lane] * rot[AH * DH + i * WAVE + lane];
            dot = wave_sum_f32(dot) * scale;
            if (lane == 0) sc[nm * AH + r] = dot;
            mx[r] = fmaxf(mx[r], dot);
        }
    }
    for (int r = 0; r < AH; r++) {
        mx[r] = wave_max_f32(mx[r]);
        if (lane == 0) rd[w * AH + r] = mx[r];
    }
    __syncthreads();
    float ls[AH];
    for (int r = 0; r < AH; r++) {
        for (int i = 0; i < nw; i++) mx[r] = fmaxf(mx[r], rd[i * AH + r]);
        ls[r] = 0.f;
    }
    for (int s = t; s < n * AH; s += blockDim.x) {
        // blockDim.x is a multiple of AH: the head index of a lane never changes.
        const float e = __expf(sc[s] - mx[t % AH]);
        sc[s] = e;
        ls[0] += e;
    }
    {
        // Sums per head: lanes with equal t % AH.
        float v = ls[0];
        for (int x = WAVE / 2; x >= AH; x >>= 1) v += wave_xor_f32(v, x);
        if (lane < AH) re[w * AH + lane] = v;
    }
    __syncthreads();
    for (int r = 0; r < AH; r++) {
        ls[r] = 0.f;
        for (int i = 0; i < nw; i++) ls[r] += re[i * AH + r];
    }
    // Weighted sum of the values, same distribution of positions.
    float acc[AH][8];
    for (int r = 0; r < AH; r++)
        for (int i = 0; i < 8; i++) acc[r][i] = 0.f;
    for (int s = slot; s < nm; s += UNROLL * slots) {
        uint4 vq[UNROLL];
        for (int u = 0; u < UNROLL; u++) {
            const int p = s + u * slots;
            vq[u] = make_uint4(0, 0, 0, 0);
            if (p < nm) vq[u] = V4[(size_t)p * C];
        }
        for (int u = 0; u < UNROLL; u++) {
            const int p = s + u * slots;
            float v[8];
            unpack8(vq[u], v);
            for (int r = 0; r < AH; r++) {
                const float pr = p < nm ? sc[p * AH + r] : 0.f;
                for (int i = 0; i < 8; i++) acc[r][i] = __builtin_fmaf(pr, v[i], acc[r][i]);
            }
        }
    }
    if (has_cur && slot == 0)
        for (int r = 0; r < AH; r++) {
            const float pr = sc[nm * AH + r];
            for (int i = 0; i < 8; i++) acc[r][i] = __builtin_fmaf(pr, vcur[8 * c + i], acc[r][i]);
        }
    __syncthreads();
    // Reduce over clusters and waves: lds[wave][head][dh].
    for (int r = 0; r < AH; r++)
        for (int i = 0; i < 8; i++) {
            float v = acc[r][i];
            for (int x = C; x < WAVE; x <<= 1) v += wave_xor_f32(v, x);
            if (lane < C) lds[(w * AH + r) * DH + 8 * c + i] = v;
        }
    __syncthreads();

    float* rec = buf + PART_HEAD + (size_t)(set * parts) * AH * (DH + 2);
    const int stride = AH * (DH + 2);
    float res[(AH * DH + 255) / 256];
    for (int i = t, k = 0; i < AH * DH; i += blockDim.x, k++) {
        float v = 0.f;
        for (int x = 0; x < nw; x++) v += lds[x * AH * DH + i];
        res[k] = v;
    }
    if (parts > 1) {
        for (int i = t, k = 0; i < AH * DH; i += blockDim.x, k++) rec[part * stride + i] = res[k];
        if (t < AH) { rec[part * stride + AH * DH + t] = mx[t]; rec[part * stride + AH * DH + AH + t] = ls[t]; }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        unsigned int* done = (unsigned int*)buf + set;
        if (t == 0)
            rd[0] = __hip_atomic_fetch_add(done, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1 == (unsigned)parts
                        ? 1.f : 0.f;
        __syncthreads();
        const bool merge = __builtin_amdgcn_readfirstlane(rd[0] == 1.f);
        __syncthreads();
        if (!merge) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (t == 0) *done = 0;
        for (int i = t, k = 0; i < AH * DH; i += blockDim.x, k++) {
            const int r = i / DH;
            float top = -1e30f, sum = 0.f, v = 0.f;
            for (int p = 0; p < parts; p++) top = fmaxf(top, rec[p * stride + AH * DH + r]);
            for (int p = 0; p < parts; p++) {
                const float f = __expf(rec[p * stride + AH * DH + r] - top);
                sum += f * rec[p * stride + AH * DH + AH + r];
                v += f * rec[p * stride + i];
            }
            res[k] = v / sum;
        }
    } else {
        for (int i = t, k = 0; i < AH * DH; i += blockDim.x, k++) res[k] /= ls[i / DH];
    }
    for (int i = t, k = 0; i < AH * DH; i += blockDim.x, k++) {
        const float s = cluster16_sum(res[k]);
        if (i / DH >= nh) continue;
        const int d = (kh * R + h0) * DH + i;
        o[d] = res[k];
        if ((i & 15) == 0) o16[d / 16] = s;
    }
}

// Store key and value of one kv head for one token. Same arithmetic as in attn_job, which
// does this itself when a step has a single token. `kv` is the [k | v] part of the raw
// projections.
template <int DH>
__device__ __forceinline__ void kv_append(int kh, float* lds, const float* kv, int KH, const float* kn, float eps,
                                          const float* rope, _Float16* kc, _Float16* vc, int max_seq, int pos) {
    constexpr int HD = DH / 2;
    const int t = local_index(), lane = t & (WAVE - 1), w = wave_index();
    float *raw = lds, *rd = lds + DH;
    const float v = t < DH ? kv[kh * DH + t] : 0.f;
    if (t < DH) raw[t] = v;
    if (kn) {
        const float s = wave_sum_f32(v * v);
        if (lane == 0) rd[w] = s;
    }
    __syncthreads();
    if (t >= DH) return;
    const int a = t % HD, b = a + HD;
    float x = raw[a], y = raw[b];
    if (kn) {
        float s = 0.f;
        for (int j = 0; j < DH / WAVE; j++) s += rd[j];
        s = 1.f / sqrtf(s / DH + eps);
        x *= kn[a] * s;
        y *= kn[b] * s;
    }
    const float co = rope[((size_t)pos * HD + a) * 2], si = rope[((size_t)pos * HD + a) * 2 + 1];
    const size_t o = ((size_t)kh * max_seq + pos) * DH + t;
    kc[o] = (_Float16)(t >= HD ? y * co + x * si : x * co - y * si);
    vc[o] = (_Float16)kv[(KH + kh) * DH + t];
}

// Attention jobs of workgroup g out of G for one token; `before` jobs belong to earlier
// tokens of the step. Returns the number of jobs of this token.
template <int DH, int AH>
__device__ __forceinline__ int attn_all(int g, int G, int before, float* lds, const float* qkv, int dims,
                                        const float* qn, const float* kn, float eps, const float* rope,
                                        _Float16* kc, _Float16* vc, int max_seq, int pos, bool store, float* buf,
                                        float* o, float* o16) {
    const int H = dims & 255, KH = (dims >> 8) & 255;
    const int sets = KH * ((H / KH + AH - 1) / AH), parts = attn_parts(pos + 1, sets, G);
    for (int j = (g + G - before % G) % G; j < sets * parts; j += G) {
        attn_job<DH, AH>(j / parts, j % parts, parts, lds, qkv, H, KH, qn, kn, eps, rope, kc, vc, max_seq, pos, store,
                         buf, o, o16);
        __syncthreads();
    }
    return sets * parts;
}

// ── Whole decode step in one launch ───────────────────────────────────────────
// A layer has five dependent stages. As separate launches each one drains the GPU and
// starts cold: Qwen3-4B Q4_K_M takes 8.5 ms per token that way and 7.1 ms this way. Here every workgroup stays resident for the whole token and the
// stages are separated by a barrier in device memory.
//
// Safety: a barrier across workgroups only terminates if all of them are resident. The
// step therefore starts with a handshake. If some workgroup is not scheduled within
// HANDSHAKE_TICKS, the step is cancelled before it touched anything, the kernel returns,
// and the host repeats the token with the separate kernels. Once all have arrived they
// stay resident (a context switch saves and restores all waves together).
#define ST_GO 1
#define ST_CANCEL 2
#define HANDSHAKE_TICKS 200000  // 100 MHz reference clock: 2 ms

struct QiLayer {
    unsigned long long q, k, v, o, gate, up, down, bias, norm_ffn, next_norm, q_norm, k_norm, kc, vc;
    int types_qkv, type_o, types_gu, type_down;
};
struct QiModel {
    unsigned long long steps, embed, head, norm_first, x, nb, qkv, att, att16, h, h16, logits, rope, trace, part;
    int n_layers, d, qdim, kdim, ff, vocab, dims, max_seq, type_embed, type_head;
    float eps;
    int part_words;  // words of `part` per token of a step
};

// Global pointer from an address loaded from memory (keeps global_load instructions).
template <typename T>
__device__ __forceinline__ T* glob(unsigned long long a) {
    return (T*)(__attribute__((address_space(1))) T*)a;
}
// Hide where an address came from: scalar loads use the constant address space, which the
// compiler would otherwise assume unchanged from one stage to the next.
__device__ __forceinline__ unsigned long long fresh(unsigned long long a) {
    __asm__ volatile("" : "+s"(a));
    return a;
}

// Barrier across all `G` workgroups: afterwards everyone sees everyone's writes. About
// 1.2 us.
__device__ __forceinline__ void stage_barrier(unsigned int* counter, unsigned int& target, int G,
                                              unsigned long long*& trace) {
    target += G;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
        }
        if (trace) *trace++ = __builtin_readsteadycounter();
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    __builtin_amdgcn_s_dcache_inv();
}

enum { QKV, ATT, OUT, GATE_UP, DOWN, HEAD, APPEND };
typedef const __attribute__((address_space(4))) QiModel* smodel;
typedef const __attribute__((address_space(4))) QiLayer* slayer;

// Address and encoding of the packed row group that item `i` of a matrix stage reads.
__device__ __forceinline__ unsigned long long pick_group(smodel m, slayer y, int kind, int i, bool gate, int cols,
                                                         int& type) {
    unsigned long long Wp;
    if (kind == QKV) {
        const int gq = m->qdim / WAVE, gk = m->kdim / WAVE, ts = y->types_qkv;
        if (i >= gq + gk) { i -= gq + gk; Wp = y->v; type = ts >> 16; }
        else if (i >= gq) { i -= gq; Wp = y->k; type = (ts >> 8) & 255; }
        else { Wp = y->q; type = ts & 255; }
    } else if (kind == OUT) { Wp = y->o; type = y->type_o; }
    else if (kind == DOWN) { Wp = y->down; type = y->type_down; }
    else if (kind == HEAD) { Wp = m->head; type = m->type_head; }
    else if (gate) { Wp = y->gate; type = y->types_gu & 255; }
    else { Wp = y->up; type = y->types_gu >> 8; }
    return Wp + (size_t)i * group_quads(type, cols) * 16;
}

// One row of a batched decode step over several sequences (`qd_attn_rows`, ROWS steps): the
// sequence's KV cache (layer 0, keys first) and its length, which is the position of the
// token this step appends.
struct QdRow {
    unsigned long long kv;
    int pos;
    int pad;
};

// Decode step for K consecutive tokens at positions pos .. pos + K - 1. K = 1 is plain
// decoding; K > 1 checks K - 1 guessed tokens for speculative decoding, reading the weights
// once. Token k is in record k of `steps`, the argmax after it goes to record K + k.
// ROWS: the K tokens belong to `nrows` <= K different sequences instead (one each, rows past
// nrows are padding: computed, never stored); token k's cache and position come from
// rows[k], not from the layer descriptors and `pos`. Everything else is the K-token step.
template <int SET, int DH, int AH, int K, bool ROWS = false>
__device__ __forceinline__ void step_body(const QiModel* model, int pos, float* lds, const QdRow* rows = nullptr,
                                          int nrows = 0) {
    smodel m = (smodel)(unsigned long long)model;
    slayer layers = (slayer)(unsigned long long)(model + 1);
    const int g = blockIdx.x, G = gridDim.x, w = wave_index(), W = blockDim.x / WAVE, lane = threadIdx.x & (WAVE - 1);

    unsigned int* rec = glob<unsigned int>(m->steps) + (K == 1 ? STEP_WORDS * pos : 0);
    unsigned int *counter = rec + 2, *state = rec + 3;
    // Handshake.
    if (threadIdx.x == 0) {
        unsigned int seen;
        if (__hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1 == (unsigned)G) {
            seen = 0;
            __hip_atomic_compare_exchange_strong(state, &seen, (unsigned)ST_GO, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_AGENT);
        }
        const unsigned long long t0 = __builtin_readsteadycounter();
        while ((seen = __hip_atomic_load(state, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) == 0) {
            if (__builtin_readsteadycounter() - t0 > HANDSHAKE_TICKS) {
                unsigned int none = 0;
                __hip_atomic_compare_exchange_strong(state, &none, (unsigned)ST_CANCEL, __ATOMIC_RELAXED,
                                                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        lds[0] = seen == ST_GO ? 1.f : 0.f;
    }
    __syncthreads();
    const bool go = __builtin_amdgcn_readfirstlane(lds[0] == 1.f);
    __syncthreads();
    if (!go) return;
    unsigned int target = G;
    // Optional stage timestamps (100 MHz), one per barrier, written by workgroup 0.
    unsigned long long* trace = g == 0 ? glob<unsigned long long>(m->trace) : nullptr;
    if (trace && threadIdx.x == 0) *trace++ = __builtin_readsteadycounter();

    const int d = m->d, qdim = m->qdim, kdim = m->kdim, L = m->n_layers;
    const float eps = m->eps;
    const int dg = (d + WAVE - 1) / WAVE;
    // Distance between the vectors of consecutive tokens.
    const int nbs = K == 1 ? 0 : (d + d / 16 + dg + 15) / 16 * 16, qs = qdim + 2 * kdim;

    for (int i = g * W + w; i < dg * K; i += G * W) {
        const int k = i / dg;
        embed_item(i % dg, (int)~rec[STEP_WORDS * k], m->type_embed, glob<uint4>(m->embed), d, glob<float>(m->norm_first),
                   glob<float>(m->x) + k * d, glob<float>(m->nb) + k * nbs);
    }
    stage_barrier(counter, target, G, trace);

    // Every matrix stage goes through the single row_dot_k below: with one copy per stage
    // the code of a layer no longer fits the 32 KB instruction cache.
    // With K > 1 all keys and values are stored first: token k attends to tokens < k.
    const int S = K == 1 ? 5 : 6;
    for (int st = 0; st <= S * L; st++) {
        slayer y = layers + st / S;
        int kind = st % S;
        if (K > 1 && kind > 0) kind = kind == 1 ? APPEND : kind - 1;
        if (st == S * L) kind = HEAD;
        if (K > 1 && kind == APPEND) {
            const int KH = (m->dims >> 8) & 255;
            for (int i = g; i < KH * K; i += G) {
                const int k = i / KH;
                _Float16 *kc = glob<_Float16>(y->kc), *vc = glob<_Float16>(y->vc);
                int at = pos + k;
                if constexpr (ROWS) {
                    if (k >= nrows) continue;  // the same for the whole workgroup
                    const size_t kv_layer = 4ull * kdim * m->max_seq;  // bytes: keys then values, f16
                    kc = glob<_Float16>(rows[k].kv + (size_t)(st / S) * kv_layer);
                    vc = glob<_Float16>(rows[k].kv + (size_t)(st / S) * kv_layer + kv_layer / 2);
                    at = rows[k].pos;
                }
                kv_append<DH>(i % KH, lds, glob<float>(m->qkv) + k * qs + qdim, KH, glob<float>(y->k_norm), eps,
                              glob<float>(m->rope), kc, vc, m->max_seq, at);
                __syncthreads();
            }
            stage_barrier(counter, target, G, trace);
            continue;
        }
        if (kind == ATT) {
            int before = 0;  // jobs of the previous tokens
            for (int k = 0; k < K; k++) {
                _Float16 *kc = glob<_Float16>(y->kc), *vc = glob<_Float16>(y->vc);
                int at = pos + k;
                if constexpr (ROWS) {
                    if (k >= nrows) break;
                    const size_t kv_layer = 4ull * kdim * m->max_seq;
                    kc = glob<_Float16>(rows[k].kv + (size_t)(st / S) * kv_layer);
                    vc = glob<_Float16>(rows[k].kv + (size_t)(st / S) * kv_layer + kv_layer / 2);
                    at = rows[k].pos;
                }
                before += attn_all<DH, AH>(g, G, before, lds, glob<float>(m->qkv) + k * qs, m->dims,
                                           glob<float>(y->q_norm), glob<float>(y->k_norm), eps, glob<float>(m->rope),
                                           kc, vc, m->max_seq, at, K == 1,
                                           glob<float>(m->part) + (size_t)k * m->part_words,
                                           glob<float>(m->att) + k * qdim, glob<float>(m->att16) + k * (qdim / 16));
            }
            stage_barrier(counter, target, G, trace);
            continue;
        }
        // Input vectors, their column sums, row count.
        unsigned long long xa = m->nb, sa = m->nb + 4ull * d;
        int cols = d, rows = qs, xs = nbs, ss = nbs;
        if (kind == OUT) { xa = m->att; sa = m->att16; cols = xs = qdim; ss = qdim / 16; rows = d; }
        else if (kind == DOWN) { xa = m->h; sa = m->h16; cols = xs = m->ff; ss = m->ff / 16; rows = d; }
        else if (kind == GATE_UP) rows = m->ff;
        else if (kind == HEAD) rows = m->vocab;
        const float *xv = glob<float>(fresh(xa)), *sv = glob<float>(fresh(sa));
        // Waves that share an item: all of them, two halves (gate | up), or one (head).
        const int nw = kind == GATE_UP ? W / 2 : kind == HEAD ? 1 : W;
        const int step = kind == HEAD ? G * W : G, n = (rows + WAVE - 1) / WAVE;
        int bank = 0;
        for (int i = kind == HEAD ? g * W + w : g; i < n; i += step, bank ^= 1) {
            const int lane = local_index() & (WAVE - 1);
            int type;
            float ir[K], v[K];
            for (int k = 0; k < K; k++)
                ir[k] = w == 0 && (kind == QKV || kind == GATE_UP) ? norm_inv_rms(xv + k * xs, d, eps) : 1.f;
            const uint4* M = glob<uint4>(pick_group(m, y, kind, i, w < nw, cols, type));
            row_dot_k<SET, K>(type, M, xv, xs, sv, ss, cols, kind == HEAD ? 0 : w % nw, nw, lane, v);
            const int r = i * WAVE + lane;
            if (kind == HEAD) {
                for (int k = 0; k < K; k++)
                    head_emit(r, lane, i, v[k] * norm_inv_rms(xv + k * xs, d, eps), m->vocab,
                              glob<float>(m->logits) + (size_t)k * ((m->vocab + WAVE - 1) / WAVE * WAVE),
                              (unsigned long long*)(rec + STEP_WORDS * (K + k)));
                continue;
            }
            // Items alternate between two LDS banks, so wave 0 can still reduce one while
            // the other waves already store the next.
            float* b = lds + bank * (K * 256);
            for (int k = 0; k < K; k++) b[k * 256 + w * WAVE + lane] = v[k];
            __syncthreads();
            if (w != 0) continue;
            for (int k = 0; k < K; k++) {
                const float* bk = b + k * 256;
                float s = 0.f;
                for (int j = 0; j < nw; j++) s += bk[j * WAVE + lane];
                if (kind == QKV) {
                    const float* bias = glob<float>(y->bias);
                    s *= ir[k];
                    glob<float>(m->qkv)[k * qs + r] = bias ? s + bias[r] : s;
                } else if (kind == GATE_UP) {
                    float u = 0.f;
                    for (int j = 0; j < nw; j++) u += bk[(nw + j) * WAVE + lane];
                    silu_emit(r, lane, s * ir[k], u * ir[k], rows, glob<float>(m->h) + k * rows,
                              glob<float>(m->h16) + k * (rows / 16));
                } else {
                    const float* wn = glob<float>(kind == OUT ? y->norm_ffn : y->next_norm);
                    float* x = glob<float>(m->x) + k * d;
                    emit_hidden(x, glob<float>(m->nb) + k * nbs, wn, d, r, lane, r < d ? x[r] + s : 0.f);
                }
            }
        }
        if (kind == HEAD && !m->trace) return;
        stage_barrier(counter, target, G, trace);
    }
}

// One kernel per set of encodings, head size and attention shape: code that cannot run
// still competes for the 32 KB instruction cache. 96 VGPRs leave room for 10 waves per SIMD.
#define QI_STEP(NAME, SET, DH, AH, K)                                                   \
    __attribute__((amdgpu_num_vgpr(96)))                                                \
    extern "C" __global__ void NAME(const QiModel* __restrict__ model, int pos) {       \
        __shared__ float lds[ATTN_LDS];                                                 \
        step_body<SET, DH, AH, K>(model, pos, lds);                                     \
    }
// Batched decode over `nrows` <= K sequences (ROWS step, see step_body), table `rows`.
#define QI_ROWS_STEP(NAME, SET, DH, AH, K)                                              \
    __attribute__((amdgpu_num_vgpr(96)))                                                \
    extern "C" __global__ void NAME(const QiModel* __restrict__ model, const QdRow* __restrict__ rows, int nrows) { \
        __shared__ float lds[ATTN_LDS];                                                 \
        step_body<SET, DH, AH, K, true>(model, 0, lds, rows, nrows);                    \
    }
#define QI_ROWS_STEPS(P, SET, K)                                                        \
    QI_ROWS_STEP(P##_128, SET, 128, 1, K) QI_ROWS_STEP(P##_128_long, SET, 128, 4, K)    \
    QI_ROWS_STEP(P##_64, SET, 64, 1, K) QI_ROWS_STEP(P##_64_long, SET, 64, 4, K)
// P: name prefix, K: tokens per step.
#define QI_STEPS(P, SET, K)                                                             \
    QI_STEP(P##_128, SET, 128, 1, K) QI_STEP(P##_128_long, SET, 128, 4, K)              \
    QI_STEP(P##_64, SET, 64, 1, K) QI_STEP(P##_64_long, SET, 64, 4, K)

