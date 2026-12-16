// flash_mfma.hip — Causal attention for training on the matrix cores of CDNA3,
// forward and backward: bf16 operands, F32 sums. Same mathematics and same
// split into row and column kernels as flash_train.hip (see the identities there).
//
// Operand layouts. A 16x16x16 product takes, in lane l (p = l % 16, g = l / 16):
//   A: row p,    inner index 4g .. 4g+3      (4 bf16)
//   B: column p, inner index 4g .. 4g+3      (4 bf16)
//   D: column p, rows 4g .. 4g+3             (4 f32)
// so a result D, narrowed, IS an operand whose inner index is the row of D. The
// scores are therefore computed transposed (S^T = K Q^T), go through the softmax
// in place and multiply V^T without any shuffle, and every position keeps its lane.
//
// Data in memory (N = B*T rows):
//   XR [N, LD]        rotated [Q | K | V], one row per position
//   XT [N/4, LD, 4]   the same values, 4 consecutive positions side by side, so
//                     that the operands with positions as inner index are 8-byte loads
//   G, GT             the same pair for the gradient of the attention output
//
// One wave per workgroup owns 16*NA consecutive positions and walks the other axis
// 16 positions at a time. Needs T % (16*NA) == 0 and d_head % 32 == 0.
// Deterministic: fixed order, no atomics.
#include "common.h"

#if IARA_HAS_MFMA && WAVE == 64

#define FM_INLINE __device__ __forceinline__
#define FM_LOG2E 1.44269504088896341f
#define FM_LN2   0.693147180559945309f
// The running reference of the softmax moves only when a score exceeds it by
// this many powers of two (sums stay far from the F32 limits).
#define FM_HEADROOM 32.f
#ifndef FM_GROUP
#define FM_GROUP 16
#endif

typedef float fm2 __attribute__((ext_vector_type(2)));
typedef unsigned int fmu2 __attribute__((ext_vector_type(2)));

FM_INLINE v4f32 fm_mma(v4i16 a, v4i16 b, v4f32 d) {
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, d, 0, 0, 0);
}
FM_INLINE unsigned fm_bits(float x) { return __builtin_bit_cast(unsigned, x); }
FM_INLINE float fm_float(unsigned x) { return __builtin_bit_cast(float, x); }

// Two F32 -> two bf16 in one register, round to nearest.
FM_INLINE unsigned fm_pack(float x, float y) {
    return ((fm_bits(x) + 0x8000u) >> 16) | ((fm_bits(y) + 0x8000u) & 0xffff0000u);
}
FM_INLINE v4i16 fm_narrow(v4f32 v) {
    fmu2 u = {fm_pack(v.x, v.y), fm_pack(v.z, v.w)};
    return __builtin_bit_cast(v4i16, u);
}
FM_INLINE v4f32 fm_widen(v4i16 v) {
    fmu2 u = __builtin_bit_cast(fmu2, v);
    v4f32 r = {fm_float(u.x << 16), fm_float(u.x & 0xffff0000u), fm_float(u.y << 16), fm_float(u.y & 0xffff0000u)};
    return r;
}
// Combine the 4 groups of lanes that hold the same position.
FM_INLINE float fm_sum4(float v) { v += wave_xor_f32(v, 16); return v + wave_xor_f32(v, 32); }
FM_INLINE float fm_max4(float v) { v = fmaxf(v, wave_xor_f32(v, 16)); return fmaxf(v, wave_xor_f32(v, 32)); }

// Work item -> (slot, rank), as ft_order in flash_train.hip: longest tiles first
// inside groups of FM_GROUP samples.
FM_INLINE void fm_order(int idx, int B, int heads, int nt, int& slot, int& rank) {
    const int per = FM_GROUP * heads * nt;
    const int g = idx / per, r = idx - g * per;
    const int n = min(FM_GROUP, B - g * FM_GROUP) * heads;
    slot = g * FM_GROUP * heads + r % n;
    rank = r / n;
}

// Undo RoPE: channels c and c + DH/2 of a head are in the same lane.
template <int CT>
FM_INLINE void fm_unrotate(v4f32 (&d)[CT], const float* __restrict__ cs, const float* __restrict__ sn) {
#pragma unroll
    for (int c = 0; c < CT / 2; c++) {
        const v4f32 co = *(const v4f32*)(cs + 16 * c), si = *(const v4f32*)(sn + 16 * c);
        const v4f32 g0 = d[c], g1 = d[c + CT / 2];
        d[c]          = g0 * co + g1 * si;
        d[c + CT / 2] = g1 * co - g0 * si;
    }
}

// f(0), f(1), ... f(N - 1) with the index as a compile-time constant.
template <int V> struct FmInt { static constexpr int value = V; };
template <int N, int I = 0, class F>
FM_INLINE void fm_each(F&& f) {
    if constexpr (I < N) { f(FmInt<I>{}); fm_each<N, I + 1>(f); }
}

#define FM_FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)

// ---- Forward: O = softmax(scale Q K^T) V, lse = log sum exp ----
// Grid: B * H * T / (16 NA) blocks of 64 threads.
template <int DH, int NA, bool LOC>
struct FmFwd {
    static constexpr int CT = DH / 16;
    v4i16 q[NA][CT];
    v4f32 o[NA][CT];
    float m[NA], l[NA];

    // One block of 16 keys. DIAG: position of the block among the tiles of this
    // wave (tiles before it see nothing of it, tile DIAG a triangle); -1 = before all.
    template <int DIAG>
    FM_INLINE void step(const short* __restrict__ kr, const short* __restrict__ vt, int ld, float sc, bool first) {
        const int p = threadIdx.x & 15, g = threadIdx.x >> 4;
        constexpr int A0 = DIAG < 0 ? 0 : DIAG;
        v4i16 k[CT], v[CT];
        FM_FOR(c, CT) {
            k[c] = *(const v4i16*)(kr + 16 * c);
            v[c] = *(const v4i16*)(vt + 64 * c);
        }
        v4f32 s[NA];
        FM_FOR(a, NA) s[a] = 0.f;
        FM_FOR(c, CT) for (int a = A0; a < NA; a++) s[a] = fm_mma(k[c], q[a][c], s[a]);
        float top = -INFINITY;
#pragma unroll
        for (int a = A0; a < NA; a++) {
            s[a] = s[a] * sc - m[a];
            if (a == DIAG) { FM_FOR(r, 4) s[a][r] = 4 * g + r <= p ? s[a][r] : -INFINITY; }
            top = fmaxf(top, fmaxf(fmaxf(s[a].x, s[a].y), fmaxf(s[a].z, s[a].w)));
        }
        if (first || __ballot(top > FM_HEADROOM) != 0) {
#pragma unroll
            for (int a = A0; a < NA; a++) {
                float up = fm_max4(fmaxf(fmaxf(s[a].x, s[a].y), fmaxf(s[a].z, s[a].w)));
                if (!first) up = fmaxf(up, 0.f);
                const float f = __builtin_amdgcn_exp2f(-up);
                m[a] += up;
                s[a] -= up;
                if (!first) { l[a] *= f; FM_FOR(c, CT) o[a][c] *= f; }
            }
        }
#pragma unroll
        for (int a = A0; a < NA; a++) {
            v4f32 e;
            FM_FOR(r, 4) e[r] = __builtin_amdgcn_exp2f(s[a][r]);
            l[a] += (e.x + e.y) + (e.z + e.w);
            const v4i16 w = fm_narrow(e);
            FM_FOR(c, CT) o[a][c] = fm_mma(v[c], w, o[a][c]);
        }
    }

    FM_INLINE void run(const short* __restrict__ XR, const short* __restrict__ XT, float* __restrict__ O,
                       short* __restrict__ Oh, float* __restrict__ lse, int B, int T, int H, int KV, float scale, int win) {
        const int p = threadIdx.x & 15, g = threadIdx.x >> 4;
        const int nt = T / (16 * NA), ld = (H + 2 * KV) * DH;
        int bh, rank;
        fm_order(blockIdx.x, B, H, nt, bh, rank);
        const int i0 = (nt - 1 - rank) * 16 * NA;
        const int b = bh / H, h = bh % H, hk = h / (H / KV);
        const size_t base = (size_t)b * T;
        const size_t lane_row = (size_t)p * ld + 4 * g;                 // row p, channels 4g..
        const size_t lane_col = ((size_t)g * ld + p) * 4;               // channel p, positions 4g..
        FM_FOR(a, NA) {
            m[a] = 0.f; l[a] = 0.f;
            FM_FOR(c, CT) {
                q[a][c] = *(const v4i16*)(XR + (base + i0 + 16 * a) * ld + h * DH + 16 * c + lane_row);
                o[a][c] = 0.f;
            }
        }
        const float sc = scale * FM_LOG2E;
        const int js = LOC ? max(0, i0 + 16 * NA - win) : 0;             // as ft_first
        const short* kr = XR + (base + js) * ld + (H + hk) * DH + lane_row;
        const short* vt = XT + ((base + js) * ld + (size_t)(H + KV + hk) * DH * 4) + lane_col;
        const size_t dk = (size_t)16 * ld;
        int j0 = js;
        for (; j0 < i0; j0 += 16, kr += dk, vt += dk) step<-1>(kr, vt, ld, sc, j0 == js);
        fm_each<NA>([&](auto i) { step<i.value>(kr + i.value * dk, vt + i.value * dk, ld, sc, j0 == js && i.value == 0); });
        FM_FOR(a, NA) {
            const float sum = fm_sum4(l[a]), inv = 1.f / sum;
            const size_t row = base + i0 + 16 * a + p;
            FM_FOR(c, CT) {
                const v4f32 y = o[a][c] * inv;
                const size_t at = row * (H * DH) + h * DH + 16 * c + 4 * g;
                *(v4f32*)(O + at) = y;
                *(v4i16*)(Oh + at) = fm_narrow(y);
            }
            if (g == 0) lse[(size_t)bh * T + i0 + 16 * a + p] = (m[a] + __builtin_amdgcn_logf(sum)) * FM_LN2;
        }
    }
};

// ---- Backward, row owner: dQ (rotated back, bf16) and rdot ----
// Grid: B * H * T / (16 NA) blocks of 64 threads.
template <int DH, int NA, bool LOC>
struct FmRow {
    static constexpr int CT = DH / 16;
    v4i16 q[NA][CT], gr[NA][CT];
    v4f32 dq[NA][CT];
    float ls[NA], rd[NA];

    template <int DIAG>
    FM_INLINE void step(const short* __restrict__ kr, const short* __restrict__ kt, int kv, float sc) {
        const int p = threadIdx.x & 15, g = threadIdx.x >> 4;
        constexpr int A0 = DIAG < 0 ? 0 : DIAG;
        v4i16 k[CT], v[CT], t[CT];
        FM_FOR(c, CT) {
            k[c] = *(const v4i16*)(kr + 16 * c);
            v[c] = *(const v4i16*)(kr + kv * DH + 16 * c);
            t[c] = *(const v4i16*)(kt + 64 * c);
        }
        v4f32 s[NA], d[NA];
        FM_FOR(a, NA) { s[a] = 0.f; d[a] = 0.f; }
        FM_FOR(c, CT) for (int a = A0; a < NA; a++) {
            s[a] = fm_mma(k[c], q[a][c], s[a]);
            d[a] = fm_mma(v[c], gr[a][c], d[a]);
        }
#pragma unroll
        for (int a = A0; a < NA; a++) {
            s[a] = s[a] * sc - ls[a];
            v4f32 w;
            FM_FOR(r, 4) {
                w[r] = __builtin_amdgcn_exp2f(s[a][r]);
                if (a == DIAG) w[r] = 4 * g + r <= p ? w[r] : 0.f;
            }
            w *= d[a] - rd[a];
            const v4i16 x = fm_narrow(w);
            FM_FOR(c, CT) dq[a][c] = fm_mma(t[c], x, dq[a][c]);
        }
    }

    FM_INLINE void run(const short* __restrict__ XR, const short* __restrict__ XT, const float* __restrict__ O,
                       const short* __restrict__ G, const float* __restrict__ lse, float* __restrict__ rdot,
                       short* __restrict__ dX, const float* __restrict__ rcos, const float* __restrict__ rsin,
                       int B, int T, int H, int KV, float scale, int win) {
        const int p = threadIdx.x & 15, g = threadIdx.x >> 4;
        const int nt = T / (16 * NA), ld = (H + 2 * KV) * DH;
        int bh, rank;
        fm_order(blockIdx.x, B, H, nt, bh, rank);
        const int i0 = (nt - 1 - rank) * 16 * NA;
        const int b = bh / H, h = bh % H, hk = h / (H / KV);
        const size_t base = (size_t)b * T;
        const size_t lane_row = (size_t)p * ld + 4 * g;
        FM_FOR(a, NA) {
            const size_t row = base + i0 + 16 * a + p;
            float r = 0.f;
            FM_FOR(c, CT) {
                const size_t at = row * (H * DH) + h * DH + 16 * c + 4 * g;
                q[a][c] = *(const v4i16*)(XR + row * ld + h * DH + 16 * c + 4 * g);
                gr[a][c] = *(const v4i16*)(G + at);
                const v4f32 x = fm_widen(gr[a][c]) * *(const v4f32*)(O + at);
                r += (x.x + x.y) + (x.z + x.w);
                dq[a][c] = 0.f;
            }
            rd[a] = fm_sum4(r);
            ls[a] = lse[(size_t)bh * T + i0 + 16 * a + p] * FM_LOG2E;
        }
        const float sc = scale * FM_LOG2E;
        const int js = LOC ? max(0, i0 + 16 * NA - win) : 0;
        const short* kr = XR + (base + js) * ld + (H + hk) * DH + lane_row;
        const short* kt = XT + ((base + js) * ld + (size_t)(H + hk) * DH * 4) + ((size_t)g * ld + p) * 4;
        const size_t dk = (size_t)16 * ld;
        for (int j0 = js; j0 < i0; j0 += 16, kr += dk, kt += dk) step<-1>(kr, kt, KV, sc);
        fm_each<NA>([&](auto i) { step<i.value>(kr + i.value * dk, kt + i.value * dk, KV, sc); });
        FM_FOR(a, NA) {
            const int t = i0 + 16 * a + p;
            FM_FOR(c, CT) dq[a][c] *= scale;
            fm_unrotate<CT>(dq[a], rcos + (size_t)t * (DH / 2) + 4 * g, rsin + (size_t)t * (DH / 2) + 4 * g);
            FM_FOR(c, CT) *(v4i16*)(dX + (base + t) * ld + h * DH + 16 * c + 4 * g) = fm_narrow(dq[a][c]);
            if (g == 0) rdot[(size_t)bh * T + t] = rd[a];
        }
    }
};

// ---- Backward, column owner: dK (rotated back) and dV, bf16, reduced to KV heads ----
// Needs rdot from the row kernel. Grid: B * KV * T / (16 NA) blocks of 64 threads.
template <int DH, int NA, bool LOC>
struct FmCol {
    static constexpr int CT = DH / 16;
    v4i16 k[NA][CT], v[NA][CT];
    v4f32 dk[NA][CT], dv[NA][CT];

    // One block of 16 queries; DIAG: its position among the tiles of this wave,
    // NA = after all of them.
    template <int DIAG>
    FM_INLINE void step(const short* __restrict__ qr, const short* __restrict__ qt, const short* __restrict__ gr,
                        const short* __restrict__ gt, const float* __restrict__ lh, const float* __restrict__ rh, float sc) {
        const int p = threadIdx.x & 15, g = threadIdx.x >> 4;
        constexpr int A1 = DIAG < NA ? DIAG + 1 : NA;
        v4i16 q[CT], x[CT], u[CT], y[CT];
        FM_FOR(c, CT) {
            q[c] = *(const v4i16*)(qr + 16 * c);
            x[c] = *(const v4i16*)(gr + 16 * c);
            u[c] = *(const v4i16*)(qt + 64 * c);
            y[c] = *(const v4i16*)(gt + 64 * c);
        }
        const v4f32 ls = *(const v4f32*)(lh + 4 * g) * FM_LOG2E, r0 = *(const v4f32*)(rh + 4 * g);
        v4f32 s[NA], d[NA];
        FM_FOR(a, NA) { s[a] = 0.f; d[a] = 0.f; }
        FM_FOR(c, CT) for (int a = 0; a < A1; a++) {
            s[a] = fm_mma(q[c], k[a][c], s[a]);
            d[a] = fm_mma(x[c], v[a][c], d[a]);
        }
#pragma unroll
        for (int a = 0; a < A1; a++) {
            s[a] = s[a] * sc - ls;
            v4f32 e;
            FM_FOR(r, 4) {
                e[r] = __builtin_amdgcn_exp2f(s[a][r]);
                if (a == DIAG) e[r] = 4 * g + r >= p ? e[r] : 0.f;
            }
            const v4i16 w = fm_narrow(e * (d[a] - r0)), ee = fm_narrow(e);
            FM_FOR(c, CT) {
                dk[a][c] = fm_mma(u[c], w, dk[a][c]);
                dv[a][c] = fm_mma(y[c], ee, dv[a][c]);
            }
        }
    }

    FM_INLINE void run(const short* __restrict__ XR, const short* __restrict__ XT, const short* __restrict__ G,
                       const short* __restrict__ GT, const float* __restrict__ lse, const float* __restrict__ rdot,
                       short* __restrict__ dX, const float* __restrict__ rcos, const float* __restrict__ rsin,
                       int B, int T, int H, int KV, float scale, int win) {
        const int p = threadIdx.x & 15, g = threadIdx.x >> 4;
        const int nt = T / (16 * NA), ld = (H + 2 * KV) * DH, lg = H * DH;
        int bk, tile;
        fm_order(blockIdx.x, B, KV, nt, bk, tile);
        const int b = bk / KV, hk = bk % KV, rep = H / KV;
        const int j0 = tile * 16 * NA;
        const int iend = LOC ? min(T, j0 + win) : T;
        const size_t base = (size_t)b * T;
        FM_FOR(a, NA) FM_FOR(c, CT) {
            const short* kp = XR + (base + j0 + 16 * a + p) * ld + (H + hk) * DH + 16 * c + 4 * g;
            k[a][c] = *(const v4i16*)kp;
            v[a][c] = *(const v4i16*)(kp + KV * DH);
            dk[a][c] = 0.f;
            dv[a][c] = 0.f;
        }
        const float sc = scale * FM_LOG2E;
        for (int rr = 0; rr < rep; rr++) {
            const int h = hk * rep + rr;
            const short* qr = XR + (base + j0) * ld + h * DH + (size_t)p * ld + 4 * g;
            const short* qt = XT + (base + j0) * ld + (size_t)h * DH * 4 + ((size_t)g * ld + p) * 4;
            const short* gr = G + (base + j0) * lg + h * DH + (size_t)p * lg + 4 * g;
            const short* gt = GT + (base + j0) * lg + (size_t)h * DH * 4 + ((size_t)g * lg + p) * 4;
            const float* lh = lse + ((size_t)b * H + h) * T + j0;
            const float* rh = rdot + ((size_t)b * H + h) * T + j0;
            const size_t dq = (size_t)16 * ld, dg = (size_t)16 * lg;
#define FM_NEXT qr += dq, qt += dq, gr += dg, gt += dg, lh += 16, rh += 16
            fm_each<NA>([&](auto i) { step<i.value>(qr, qt, gr, gt, lh, rh, sc); FM_NEXT; });
            for (int i0 = j0 + 16 * NA; i0 < iend; i0 += 16) { step<NA>(qr, qt, gr, gt, lh, rh, sc); FM_NEXT; }
        }
        FM_FOR(a, NA) {
            const int t = j0 + 16 * a + p;
            FM_FOR(c, CT) dk[a][c] *= scale;
            fm_unrotate<CT>(dk[a], rcos + (size_t)t * (DH / 2) + 4 * g, rsin + (size_t)t * (DH / 2) + 4 * g);
            FM_FOR(c, CT) {
                short* out = dX + (base + t) * ld + (H + hk) * DH + 16 * c + 4 * g;
                *(v4i16*)out = fm_narrow(dk[a][c]);
                *(v4i16*)(out + KV * DH) = fm_narrow(dv[a][c]);
            }
        }
    }
};

// ---- Q|K|V product -> XR (Q and K rotated) and XT ----
// One thread: 4 positions x one channel pair (c, c + DH/2) of one head.
extern "C" __global__ __launch_bounds__(256, 4)
void fm_rope_pack(const bf16_raw* __restrict__ A, bf16_raw* __restrict__ XR, v4i16* __restrict__ XT,
                  const float* __restrict__ cs, const float* __restrict__ sn, int N, int T, int H, int KV, int DH) {
    const int half = DH / 2, heads = H + 2 * KV, ld = heads * DH;
    GS_LOOP(i, N / 4 * heads * half) {
        const int c = i % half, hh = i / half, h = hh % heads, n4 = hh / heads;
        v4f32 x0, x1;
        FM_FOR(r, 4) {
            const size_t o = (size_t)(4 * n4 + r) * ld + h * DH + c;
            float a0 = bf16_to_f32(A[o]), a1 = bf16_to_f32(A[o + half]);
            if (h < H + KV) {
                const size_t at = (size_t)((4 * n4 + r) % T) * half + c;
                const float co = cs[at], si = sn[at], y = a0 * co - a1 * si;
                a1 = a1 * co + a0 * si;
                a0 = y;
            }
            x0[r] = a0; x1[r] = a1;
        }
        const v4i16 y0 = fm_narrow(x0), y1 = fm_narrow(x1);
        FM_FOR(r, 4) {
            const size_t o = (size_t)(4 * n4 + r) * ld + h * DH + c;
            XR[o] = (bf16_raw)y0[r];
            XR[o + half] = (bf16_raw)y1[r];
        }
        XT[(size_t)n4 * ld + h * DH + c] = y0;
        XT[(size_t)n4 * ld + h * DH + c + half] = y1;
    }
}

// ---- Rows [N, W] -> [N/4, W, 4] ----
extern "C" __global__ __launch_bounds__(256, 4)
void fm_pack_rows(const short* __restrict__ A, v4i16* __restrict__ Y, int N, int W) {
    GS_LOOP(i, N / 4 * W) {
        const int c = i % W, n4 = i / W;
        v4i16 v;
        FM_FOR(r, 4) v[r] = A[(size_t)(4 * n4 + r) * W + c];
        Y[i] = v;
    }
}

#define FM_INSTANTIATE(DH, NF, NR, NC)                                                              \
extern "C" __global__ __launch_bounds__(64)                                                         \
void fm_fwd_dh##DH(const short* __restrict__ XR, const short* __restrict__ XT, float* __restrict__ O,\
    short* __restrict__ Oh, float* __restrict__ lse, int B, int T, int H, int KV, float scale) {    \
    FmFwd<DH, NF, false> w; w.run(XR, XT, O, Oh, lse, B, T, H, KV, scale, 0);                       \
}                                                                                                   \
extern "C" __global__ __launch_bounds__(64)                                                         \
void fm_bwd_row_dh##DH(const short* __restrict__ XR, const short* __restrict__ XT, const float* __restrict__ O,\
    const short* __restrict__ G, const float* __restrict__ lse, float* __restrict__ rdot, short* __restrict__ dX,\
    const float* __restrict__ rcos, const float* __restrict__ rsin, int B, int T, int H, int KV, float scale) {\
    FmRow<DH, NR, false> w; w.run(XR, XT, O, G, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale, 0);  \
}                                                                                                   \
extern "C" __global__ __launch_bounds__(64)                                                         \
void fm_bwd_col_dh##DH(const short* __restrict__ XR, const short* __restrict__ XT, const short* __restrict__ G,\
    const short* __restrict__ GT, const float* __restrict__ lse, const float* __restrict__ rdot, short* __restrict__ dX,\
    const float* __restrict__ rcos, const float* __restrict__ rsin, int B, int T, int H, int KV, float scale) {\
    FmCol<DH, NC, false> w; w.run(XR, XT, G, GT, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale, 0); \
}

#define FM_INSTANTIATE_LOCAL(DH, NF, NR, NC)                                                        \
extern "C" __global__ __launch_bounds__(64)                                                         \
void fm_fwd_dh##DH##_local(const short* __restrict__ XR, const short* __restrict__ XT, float* __restrict__ O,\
    short* __restrict__ Oh, float* __restrict__ lse, int B, int T, int H, int KV, float scale, int win) {\
    FmFwd<DH, NF, true> w; w.run(XR, XT, O, Oh, lse, B, T, H, KV, scale, win);                      \
}                                                                                                   \
extern "C" __global__ __launch_bounds__(64)                                                         \
void fm_bwd_row_dh##DH##_local(const short* __restrict__ XR, const short* __restrict__ XT, const float* __restrict__ O,\
    const short* __restrict__ G, const float* __restrict__ lse, float* __restrict__ rdot, short* __restrict__ dX,\
    const float* __restrict__ rcos, const float* __restrict__ rsin, int B, int T, int H, int KV, float scale, int win) {\
    FmRow<DH, NR, true> w; w.run(XR, XT, O, G, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale, win); \
}                                                                                                   \
extern "C" __global__ __launch_bounds__(64)                                                         \
void fm_bwd_col_dh##DH##_local(const short* __restrict__ XR, const short* __restrict__ XT, const short* __restrict__ G,\
    const short* __restrict__ GT, const float* __restrict__ lse, const float* __restrict__ rdot, short* __restrict__ dX,\
    const float* __restrict__ rcos, const float* __restrict__ rsin, int B, int T, int H, int KV, float scale, int win) {\
    FmCol<DH, NC, true> w; w.run(XR, XT, G, GT, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale, win);\
}

// Positions per wave / 16, per kernel. More positions share each load of the walked
// rows: 4 beats 2 by half in every kernel at head width 64, although only one wave
// per SIMD unit then has registers.
FM_INSTANTIATE(32, 4, 4, 4)
FM_INSTANTIATE(64, 4, 4, 4)
FM_INSTANTIATE_LOCAL(32, 4, 4, 4)
FM_INSTANTIATE_LOCAL(64, 4, 4, 4)

#else
// No matrix cores with bf16 operands: flash_train.hip is used.
extern "C" __global__ void fm_unavailable(int* x) { x[0] = 0; }
#endif
