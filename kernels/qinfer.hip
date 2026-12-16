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

// ── Single-launch decode step, one token ──────────────────────────────────────
QI_STEPS(qi_step_k, QSET(QT_Q4K) | QSET(QT_Q6K), 1)
QI_STEPS(qi_step_q4_0, QSET(QT_Q4_0), 1)
QI_STEPS(qi_step_q8_0, QSET(QT_Q8_0), 1)
QI_STEPS(qi_step_bf16, QSET(QT_BF16), 1)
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
        // K-quants: the 6- or 8-bit scale (and min) of a sub-block is folded into the f16
        // weights, so tokens accumulate over the whole super-block without per-sub-block
        // work. `d` is applied once at the end.
        const bool fold = TYPE == QT_Q4K || TYPE == QT_Q6K;
        const float ratio = TYPE == QT_Q4K && d4 != 0.f ? -dm / d4 : 0.f;
        float a[QB_TW];
        for (int t = 0; t < QB_TW; t++) a[t] = 0.f;
        const int nb = TYPE == QT_Q4K || TYPE == QT_Q6K ? 8 : (nblk - s * 8 < 8 ? nblk - s * 8 : 8);
_Pragma("unroll")
        for (int b = 0; b < nb; b++) {
            float fs = 1.f, fo = 0.f;
            if (TYPE == QT_Q4K) {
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
            if (TYPE == QT_Q4_0 || TYPE == QT_Q8_0) {
                const unsigned int hw = b < 2 ? h.x : b < 4 ? h.y : b < 6 ? h.z : h.w;
                const float sc = h2f(hw >> ((b & 1) * 16));
                for (int t = 0; t < QB_TW; t++) y[t] = __builtin_fmaf(a[t], sc, y[t]);
            } else if (TYPE >= QT_BF16) {
                for (int t = 0; t < QB_TW; t++) y[t] += a[t];
            }
        }
        if (fold) for (int t = 0; t < QB_TW; t++) y[t] = __builtin_fmaf(a[t], TYPE == QT_Q4K ? d4 : d6, y[t]);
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
