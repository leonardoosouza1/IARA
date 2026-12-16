// qinfer.hip — Quantised decode kernels on a wave-interleaved weight layout.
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
//   BF16 / F16 : 32 quads, no header
// Codes are stored unsigned (zero points are applied through column sums of x).
// Nibble k of a word holds column 2k, nibble k+4 holds column 2k+1 (k = 0..3).
//
// Vector protocol between kernels ("norm buffer"): the producer of a hidden state
// writes, next to the residual `x`, the product xw = x * w with the weight of the
// NEXT RMSNorm, the sums of xw over 16 columns, and partial sums of x^2. The consumer
// turns the partial sums into 1/rms and scales its output, so no launch is spent on
// a norm. Layout: xw[d] | s16[d/16] | sq[ceil(d/WAVE)].
#include "common.h"

#define QT_Q4K  0
#define QT_Q6K  1
#define QT_Q4_0 2
#define QT_Q8_0 3
#define QT_BF16 4
#define QT_F16  5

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

// Number of quads per super-block of each type.
__device__ __forceinline__ int quads_per_sb(int type) {
    return type == QT_Q6K ? 13 : type == QT_Q8_0 ? 17 : type >= QT_BF16 ? 32 : 9;
}

// One row (= one lane) of a packed group times x, over super-blocks w, w+W, w+2W, ...
// `g` is the group base, `x` the input vector, `s16` its sums over 16 columns.
template <int TYPE>
__device__ __forceinline__ float row_dot_t(const uint4* __restrict__ g, const float* xp,
                                           const float* sp, int cols, int w, int W, int lane) {
    sfptr x = as_scalar(xp);
    sfptr s16 = as_scalar(sp);
    const int nsb = (cols + 255) >> 8;
    const int nblk = cols >> 5;
    const int Q = TYPE == QT_Q6K ? 13 : TYPE == QT_Q8_0 ? 17 : TYPE >= QT_BF16 ? 32 : 9;
    const unsigned short* dtab = (const unsigned short*)(g + (size_t)nsb * Q * WAVE);
    float y = 0.f;
    for (int s = w; s < nsb; s += W) {
        const uint4* p = g + (size_t)s * (Q * WAVE) + lane;
        svf16ptr xv = (svf16ptr)(x + s * 256);
        sfptr sx = s16 + s * 16;
        if (TYPE == QT_Q4K) {
            uint4 h = p[0];
            uint4 q[8];
            for (int b = 0; b < 8; b++) q[b] = p[(1 + b) * WAVE];
            const float d = h2f(h.x), dm = h2f(h.x >> 16);
            const unsigned int s0 = h.y & 0x3F3F3F3Fu, m0 = h.z & 0x3F3F3F3Fu;
            const unsigned int s1 = (h.w & 0x0F0F0F0Fu) | ((h.y >> 2) & 0x30303030u);
            const unsigned int m1 = ((h.w >> 4) & 0x0F0F0F0Fu) | ((h.z >> 2) & 0x30303030u);
            float pos = 0.f, neg = 0.f;
            for (int b = 0; b < 8; b++) {
                vf16 x0 = xv[2 * b], x1 = xv[2 * b + 1];
                float a = dot16_q4(0.f, q[b].x, q[b].y, x0);
                a = dot16_q4(a, q[b].z, q[b].w, x1);
                pos = __builtin_fmaf(a, ub(b < 4 ? s0 : s1, b & 3), pos);
                neg = __builtin_fmaf(sx[2 * b] + sx[2 * b + 1], ub(b < 4 ? m0 : m1, b & 3), neg);
            }
            y += d * pos - dm * neg;
        } else if (TYPE == QT_Q6K) {
            uint4 sc = p[0];
            uint4 q[8], hb[4];
            for (int b = 0; b < 8; b++) q[b] = p[(1 + b) * WAVE];
            for (int b = 0; b < 4; b++) hb[b] = p[(9 + b) * WAVE];
            const float d = h2f(dtab[s * WAVE + lane]);
            float pos = 0.f;
            for (int b = 0; b < 8; b++) {
                vf16 x0 = xv[2 * b], x1 = xv[2 * b + 1];
                const uint4 hh = hb[b >> 1];
                const unsigned int h0 = (b & 1) ? hh.z : hh.x, h1 = (b & 1) ? hh.w : hh.y;
                const unsigned int sw = b < 2 ? sc.x : b < 4 ? sc.y : b < 6 ? sc.z : sc.w;
                const int sh = (b & 1) * 16;
                const float c0 = (float)(((int)(sw << (24 - sh))) >> 24);
                const float c1 = (float)(((int)(sw << (16 - sh))) >> 24);
                pos = __builtin_fmaf(dot16_q6(q[b].x, q[b].y, h0, x0) - 32.f * sx[2 * b], c0, pos);
                pos = __builtin_fmaf(dot16_q6(q[b].z, q[b].w, h1, x1) - 32.f * sx[2 * b + 1], c1, pos);
            }
            y = __builtin_fmaf(d, pos, y);
        } else {
            const int nb = nblk - s * 8 < 8 ? nblk - s * 8 : 8;
            uint4 h = make_uint4(0, 0, 0, 0);
            if (TYPE < QT_BF16) h = p[0];
            for (int b = 0; b < nb; b++) {
                vf16 x0 = xv[2 * b], x1 = xv[2 * b + 1];
                const unsigned int hw = b < 2 ? h.x : b < 4 ? h.y : b < 6 ? h.z : h.w;
                const float sc = h2f(hw >> ((b & 1) * 16));
                const float sum = sx[2 * b] + sx[2 * b + 1];
                if (TYPE == QT_Q4_0) {
                    uint4 q = p[(1 + b) * WAVE];
                    float a = dot16_q4(0.f, q.x, q.y, x0);
                    a = dot16_q4(a, q.z, q.w, x1);
                    y = __builtin_fmaf(a - 8.f * sum, sc, y);
                } else if (TYPE == QT_Q8_0) {
                    uint4 q = p[(1 + 2 * b) * WAVE], r = p[(2 + 2 * b) * WAVE];
                    float a = dot8(0.f, q.x, q.y, x0, 0);
                    a = dot8(a, q.z, q.w, x0, 8);
                    a = dot8(a, r.x, r.y, x1, 0);
                    a = dot8(a, r.z, r.w, x1, 8);
                    y = __builtin_fmaf(a - 128.f * sum, sc, y);
                } else {
                    for (int k = 0; k < 4; k++) {
                        uint4 q = p[(4 * b + k) * WAVE];
                        const unsigned int v[4] = {q.x, q.y, q.z, q.w};
                        for (int i = 0; i < 4; i++) {
                            const int c = 8 * k + 2 * i;
                            const float xa = c < 16 ? x0[c & 15] : x1[c & 15];
                            const float xb = c < 16 ? x0[(c & 15) + 1] : x1[(c & 15) + 1];
                            const float wa = TYPE == QT_BF16 ? __uint_as_float(v[i] << 16) : h2f(v[i]);
                            const float wb = TYPE == QT_BF16 ? __uint_as_float(v[i] & 0xFFFF0000u) : h2f(v[i] >> 16);
                            y = __builtin_fmaf(xa, wa, y);
                            y = __builtin_fmaf(xb, wb, y);
                        }
                    }
                }
            }
        }
    }
    return y;
}

// Runtime type switch (uniform branch) over the encodings in the bit set SET.
#define QSET(t) (1 << (t))
#define QSET_ANY 63
template <int SET = QSET_ANY>
__device__ __forceinline__ float row_dot(int type, const uint4* __restrict__ g, const float* x,
                                         const float* s16, int cols, int w, int W, int lane) {
#define QCASE(T)                                                         \
    if ((SET & QSET(T)) && ((SET & ~QSET(T)) == 0 || type == T))         \
        return row_dot_t<T>(g, x, s16, cols, w, W, lane);
    QCASE(QT_Q4K) QCASE(QT_Q6K) QCASE(QT_Q4_0) QCASE(QT_Q8_0) QCASE(QT_BF16) QCASE(QT_F16)
#undef QCASE
    return 0.f;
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
    if (type == QT_Q4K || type == QT_Q4_0 || type == QT_Q6K) {
        const unsigned int v = p[(1 + (word >> 2)) * stride + (word & 3)];
        const int lo = (v >> (4 * nib)) & 15;
        if (type == QT_Q4_0) {
            const int b = i >> 5;
            return h2f(p[b >> 1] >> ((b & 1) * 16)) * (float)(lo - 8);
        }
        if (type == QT_Q4K) {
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
extern "C" __global__ void qi_embed(const unsigned int* __restrict__ steps, int pos, int type,
                                    const uint4* __restrict__ W, int d,
                                    const float* __restrict__ wn,
                                    float* __restrict__ x, float* __restrict__ nb) {
    embed_item(blockIdx.x, (int)~steps[STEP_WORDS * pos], type, W, d, wn, x, nb);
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
extern "C" __global__ void qi_qkv(const float* __restrict__ nb, int d, float eps,
                                  const uint4* __restrict__ Wq, const uint4* __restrict__ Wk,
                                  const uint4* __restrict__ Wv, int types, int qdim, int kdim,
                                  const float* __restrict__ bias, float* __restrict__ out) {
    __shared__ float lds[1024];
    qkv_item(blockIdx.x, wave_index(), blockDim.x / WAVE, lds, nb, d, eps, Wq, Wk, Wv, types, qdim, kdim, bias, out);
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
extern "C" __global__ void qi_gate_up(const float* __restrict__ nb, int d, float eps,
                                      const uint4* __restrict__ Wg, const uint4* __restrict__ Wu,
                                      int types, int ff, float* __restrict__ h, float* __restrict__ h16) {
    __shared__ float lds[1024];
    gate_up_item(blockIdx.x, wave_index(), blockDim.x / WAVE / 2, lds, nb, d, eps, Wg, Wu, types, ff, h, h16);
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
extern "C" __global__ void qi_proj_residual(const float* __restrict__ in, const float* __restrict__ in16,
                                            int cols, const uint4* __restrict__ W, int type,
                                            float* __restrict__ x, const float* __restrict__ wn, int d,
                                            float* __restrict__ nb) {
    __shared__ float lds[1024];
    proj_item(blockIdx.x, wave_index(), blockDim.x / WAVE, lds, in, in16, cols, W, type, x, wn, d, nb);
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
extern "C" __global__ void qi_head(const float* __restrict__ nb, int d, float eps,
                                   const uint4* __restrict__ W, int type, int vocab,
                                   float* __restrict__ logits, unsigned long long* __restrict__ steps, int pos) {
    __shared__ float lds[1024];
    head_item(blockIdx.x, wave_index(), blockDim.x / WAVE, lds, nb, d, eps, W, type, vocab, logits, steps + 2 * pos);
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
                                         _Float16* kc, _Float16* vc, int max_seq, int pos, float* buf,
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
    if (slot == 0 && h0 == 0 && has_cur) {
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

// All attention jobs of workgroup g out of G.
template <int DH, int AH>
__device__ __forceinline__ void attn_all(int g, int G, float* lds, const float* qkv, int dims, const float* qn,
                                         const float* kn, float eps, const float* rope, _Float16* kc,
                                         _Float16* vc, int max_seq, int pos, float* buf, float* o, float* o16) {
    const int H = dims & 255, KH = (dims >> 8) & 255;
    const int sets = KH * ((H / KH + AH - 1) / AH), parts = attn_parts(pos + 1, sets, G);
    for (int j = g; j < sets * parts; j += G) {
        attn_job<DH, AH>(j / parts, j % parts, parts, lds, qkv, H, KH, qn, kn, eps, rope, kc, vc, max_seq, pos, buf, o, o16);
        __syncthreads();
    }
}
extern "C" __global__ void qi_attn(const float* __restrict__ qkv, int dims /* heads | kv_heads<<8 | dh<<16 */,
                                   const float* __restrict__ qn, const float* __restrict__ kn, float eps,
                                   const float* __restrict__ rope /* [pos][dh/2][2] cos,sin */,
                                   _Float16* __restrict__ kc, _Float16* __restrict__ vc, int max_seq, int pos,
                                   float* __restrict__ part, float* __restrict__ o, float* __restrict__ o16) {
    __shared__ float lds[ATTN_LDS];
    const int g = blockIdx.x, G = gridDim.x;
    if (dims >> 16 == 128) attn_all<128, 4>(g, G, lds, qkv, dims, qn, kn, eps, rope, kc, vc, max_seq, pos, part, o, o16);
    else attn_all<64, 4>(g, G, lds, qkv, dims, qn, kn, eps, rope, kc, vc, max_seq, pos, part, o, o16);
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
    int pad;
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

enum { QKV, ATT, OUT, GATE_UP, DOWN, HEAD };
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

template <int SET, int DH, int AH>
__device__ __forceinline__ void step_body(const QiModel* model, int pos, float* lds) {
    smodel m = (smodel)(unsigned long long)model;
    slayer layers = (slayer)(unsigned long long)(model + 1);
    const int g = blockIdx.x, G = gridDim.x, w = wave_index(), W = blockDim.x / WAVE, lane = threadIdx.x & (WAVE - 1);

    unsigned int* rec = glob<unsigned int>(m->steps) + STEP_WORDS * pos;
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
    float *x = glob<float>(m->x), *nbw = glob<float>(m->nb);

    const int tok = (int)~rec[0];
    for (int i = g * W + w; i < (d + WAVE - 1) / WAVE; i += G * W)
        embed_item(i, tok, m->type_embed, glob<uint4>(m->embed), d, glob<float>(m->norm_first), x, nbw);
    stage_barrier(counter, target, G, trace);

    // Every matrix stage goes through the single row_dot below: with one copy per stage
    // the code of a layer no longer fits the 32 KB instruction cache.
    for (int st = 0; st <= 5 * L; st++) {
        slayer y = layers + st / 5;
        const int kind = st == 5 * L ? HEAD : st % 5;
        if (kind == ATT) {
            attn_all<DH, AH>(g, G, lds, glob<float>(m->qkv), m->dims, glob<float>(y->q_norm), glob<float>(y->k_norm), eps,
                         glob<float>(m->rope), glob<_Float16>(y->kc), glob<_Float16>(y->vc), m->max_seq, pos,
                         glob<float>(m->part), glob<float>(m->att), glob<float>(m->att16));
            stage_barrier(counter, target, G, trace);
            continue;
        }
        // Input vector, its column sums, row count.
        unsigned long long xa = m->nb, sa = m->nb + 4ull * d;
        int cols = d, rows = qdim + 2 * kdim;
        if (kind == OUT) { xa = m->att; sa = m->att16; cols = qdim; rows = d; }
        else if (kind == DOWN) { xa = m->h; sa = m->h16; cols = m->ff; rows = d; }
        else if (kind == GATE_UP) rows = m->ff;
        else if (kind == HEAD) rows = m->vocab;
        const float *xv = glob<float>(fresh(xa)), *sv = glob<float>(fresh(sa));
        // Waves that share an item: all of them, two halves (gate | up), or one (head).
        const int nw = kind == GATE_UP ? W / 2 : kind == HEAD ? 1 : W;
        const int step = kind == HEAD ? G * W : G, n = (rows + WAVE - 1) / WAVE;
        int bank = 0;
        for (int i = kind == HEAD ? g * W + w : g; i < n; i += step, bank ^= 512) {
            const int lane = local_index() & (WAVE - 1);
            int type;
            const float ir = w == 0 && (kind == QKV || kind == GATE_UP) ? norm_inv_rms(xv, d, eps) : 1.f;
            const uint4* M = glob<uint4>(pick_group(m, y, kind, i, w < nw, cols, type));
            float v = row_dot<SET>(type, M, xv, sv, cols, kind == HEAD ? 0 : w % nw, nw, lane);
            const int r = i * WAVE + lane;
            if (kind == HEAD) {
                head_emit(r, lane, i, v * norm_inv_rms(xv, d, eps), m->vocab, glob<float>(m->logits),
                          glob<unsigned long long>(m->steps) + 2 * (pos + 1));
                continue;
            }
            // Items alternate between two LDS halves, so wave 0 can still reduce one while
            // the other waves already store the next.
            float* b = lds + bank;
            b[w * WAVE + lane] = v;
            __syncthreads();
            if (w != 0) continue;
            v = 0.f;
            for (int k = 0; k < nw; k++) v += b[k * WAVE + lane];
            if (kind == QKV) {
                const float* bias = glob<float>(y->bias);
                v *= ir;
                glob<float>(m->qkv)[r] = bias ? v + bias[r] : v;
            } else if (kind == GATE_UP) {
                float u = 0.f;
                for (int k = 0; k < nw; k++) u += b[(nw + k) * WAVE + lane];
                silu_emit(r, lane, v * ir, u * ir, rows, glob<float>(m->h), glob<float>(m->h16));
            } else {
                const float* wn = glob<float>(kind == OUT ? y->norm_ffn : y->next_norm);
                emit_hidden(x, nbw, wn, d, r, lane, r < d ? x[r] + v : 0.f);
            }
        }
        if (kind == HEAD && !m->trace) return;
        stage_barrier(counter, target, G, trace);
    }
}

// One kernel per set of encodings and head size: code that cannot run still competes for
// the 32 KB instruction cache. 96 VGPRs leave room for 10 waves per SIMD.
#define QI_STEP(NAME, SET, DH, AH)                                                          \
    __attribute__((amdgpu_num_vgpr(96)))                                                \
    extern "C" __global__ void NAME(const QiModel* __restrict__ model, int pos) {       \
        __shared__ float lds[ATTN_LDS];                                                 \
        step_body<SET, DH, AH>(model, pos, lds);                                         \
    }
#define QI_STEPS(NAME, SET)                                                             \
    QI_STEP(NAME##_128, SET, 128, 1) QI_STEP(NAME##_128_long, SET, 128, 4)              \
    QI_STEP(NAME##_64, SET, 64, 1) QI_STEP(NAME##_64_long, SET, 64, 4)
QI_STEPS(qi_step_k, QSET(QT_Q4K) | QSET(QT_Q6K))
QI_STEPS(qi_step_q4_0, QSET(QT_Q4_0))
QI_STEPS(qi_step_q8_0, QSET(QT_Q8_0))
QI_STEPS(qi_step_bf16, QSET(QT_BF16))
QI_STEPS(qi_step_any, QSET_ANY)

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
    const int Q = TYPE == QT_Q6K ? 13 : TYPE == QT_Q8_0 ? 17 : TYPE >= QT_BF16 ? 32 : 9;
    const unsigned short* dtab = (const unsigned short*)(g + (size_t)nsb * Q * WAVE);
    for (int s = c0; s < nsb; s += cs) {
        const uint4* p = g + (size_t)s * (Q * WAVE) + lane;
        uint4 h = make_uint4(0, 0, 0, 0), q[8], hb[4];
        if (TYPE < QT_BF16) h = p[0];
        if (TYPE <= QT_Q6K) for (int b = 0; b < 8; b++) q[b] = p[(1 + b) * WAVE];
        if (TYPE == QT_Q6K) for (int b = 0; b < 4; b++) hb[b] = p[(9 + b) * WAVE];
        const float d6 = TYPE == QT_Q6K ? h2f(dtab[s * WAVE + lane]) : 0.f;
        const float d4 = h2f(h.x), dm = h2f(h.x >> 16);
        const int nb = TYPE == QT_Q4K || TYPE == QT_Q6K ? 8 : (nblk - s * 8 < 8 ? nblk - s * 8 : 8);
_Pragma("unroll")
        for (int b = 0; b < nb; b++) {
            float a[QB_TW];
            for (int t = 0; t < QB_TW; t++) a[t] = 0.f;
_Pragma("unroll")
            for (int c = 0; c < 2; c++) {  // two halves of 16 columns
                unsigned int pr[8];
                if (TYPE == QT_Q4K || TYPE == QT_Q4_0) {
                    const uint4 v = TYPE == QT_Q4_0 ? p[(1 + b) * WAVE] : q[b];
                    const unsigned int w[2] = {c ? v.z : v.x, c ? v.w : v.y};
                    for (int k = 0; k < 8; k++)
                        pr[k] = codes_to_pair((w[k >> 2] >> (4 * (k & 3))) & 0x000F000Fu, TYPE == QT_Q4_0 ? 8.f : 0.f);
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
                if (TYPE == QT_Q6K) {
                    const int i = 2 * b + c;
                    const unsigned int sw = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
                    const float sc = d6 * (float)(((int)(sw << (24 - 8 * (i & 3)))) >> 24);
                    for (int t = 0; t < QB_TW; t++) { y[t] = __builtin_fmaf(a[t], sc, y[t]); a[t] = 0.f; }
                }
            }
            if (TYPE == QT_Q4K) {
                const unsigned int s0 = h.y & 0x3F3F3F3Fu, m0 = h.z & 0x3F3F3F3Fu;
                const unsigned int s1 = (h.w & 0x0F0F0F0Fu) | ((h.y >> 2) & 0x30303030u);
                const unsigned int m1 = ((h.w >> 4) & 0x0F0F0F0Fu) | ((h.z >> 2) & 0x30303030u);
                const float sc = d4 * ub(b < 4 ? s0 : s1, b & 3), mn = -dm * ub(b < 4 ? m0 : m1, b & 3);
                sfptr sx = xs + (size_t)(s * 16 + 2 * b) * Tp + t0;
                for (int t = 0; t < QB_TW; t++) {
                    y[t] = __builtin_fmaf(a[t], sc, y[t]);
                    y[t] = __builtin_fmaf(mn, sx[t] + sx[Tp + t], y[t]);
                }
            } else if (TYPE == QT_Q4_0 || TYPE == QT_Q8_0) {
                const unsigned int hw = b < 2 ? h.x : b < 4 ? h.y : b < 6 ? h.z : h.w;
                const float sc = h2f(hw >> ((b & 1) * 16));
                for (int t = 0; t < QB_TW; t++) y[t] = __builtin_fmaf(a[t], sc, y[t]);
            } else if (TYPE >= QT_BF16) {
                for (int t = 0; t < QB_TW; t++) y[t] += a[t];
            }
        }
    }
}

// Y[t][col0 + r] = (add ? Y : 0) + sum_c X[t][c] * W[r][c] + bias[r], row stride `ldy`.
// Grid: (row groups) x (token tiles / waves per workgroup). The waves of a workgroup
// share the rows and take consecutive token tiles, so a weight fetched by one wave is an
// L0/L1 hit for the others. One kernel per encoding: a shared one spills registers.
// With few tokens there are too few tiles to keep the memory busy: CP > 1 makes that many
// waves share a tile, each taking part of the columns.
template <int TYPE, int CP>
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
    row_mul_t<TYPE>(W + (size_t)g * group_quads(TYPE, cols), xb, xs, cols, Tp, t0, lane, y, wi % CP, CP);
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
QB_MUL(qb_mul_bf16, QT_BF16)
QB_MUL(qb_mul_f16, QT_F16)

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

// The waves of a workgroup take consecutive query tiles of one head and walk the same
// keys, so one scalar-cache miss serves all of them.
__launch_bounds__(16 * WAVE)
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

// Norm buffer of one row of a batched hidden state (input of qi_head).
extern "C" __global__ void qb_last(const float* __restrict__ xt, const float* __restrict__ wn, int d,
                                   float* __restrict__ x, float* __restrict__ nb) {
    const int r = blockIdx.x * WAVE + threadIdx.x;
    emit_hidden(x, nb, wn, d, r, threadIdx.x, r < d ? xt[r] : 0.f);
}
