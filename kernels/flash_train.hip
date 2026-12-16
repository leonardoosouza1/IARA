// flash_train.hip — Causal attention for training, forward and backward,
// without ever materialising the T x T matrix.
//
// Layout (B samples, T positions, H query heads, KV key/value heads, DH = d_head):
//   X, dX : [B*T, LD], LD = (H + 2*KV) * DH, one row = [Q | K | V]
//           (the output of ONE projection; KV heads are indexed, never expanded)
//   O, dO : [B*T, H*DH]          lse, rdot : [B, H, T]
// Q and K are already rotated (RoPE); dQ and dK are rotated back on output.
//
// Shape of the work: ONE WAVE PER WORKGROUP. The wave owns WAVE consecutive
// rows (one per lane) in vector registers and walks the other axis row by
// row. The walked row is the same for every lane, so its address is uniform
// and the compiler fetches it with scalar loads (s_load_dwordx16) and
// broadcasts it from SGPRs: each multiply-add is `v += s * v`, with no LDS
// traffic and no per-lane memory access inside the loop. The causal triangle
// wastes only the WAVE x WAVE diagonal tile.
//
// Backward identities (A = softmax over j <= i of s_ij = scale * Q_i.K_j):
//   A_ij    = exp(s_ij - lse_i)                 (lse saved by the forward)
//   D_ij    = dO_i . V_j
//   r_i     = sum_j A_ij D_ij = dO_i . O_i      (no extra pass over j)
//   dS_ij   = scale * A_ij * (D_ij - r_i)
//   dQ_i    = sum_j dS_ij K_j                             (row kernel)
//   dK_j    = sum_i dS_ij Q_i, dV_j = sum_i A_ij dO_i     (column kernel)
//
// Deterministic: fixed order, no atomics. Grid size depends only on B, H, T
// and WAVE, so the kernels scale with the number of compute units.
#include "common.h"

#define FT_INLINE __device__ __forceinline__

// Positions whose scores are computed before the running softmax maximum is
// updated (the running output is rescaled once per FT_TILE positions).
#ifndef FT_TILE
#define FT_TILE 8
#endif

// Dispatch order of the waves: longest rows first inside groups of FT_GROUP
// samples. Short waves then fill the end of the kernel (head-by-head order was
// 22 % slower at B = 8), and the K/V rows in use at any time stay bounded at
// large B.
#ifndef FT_GROUP
#define FT_GROUP 16
#endif

// Work item `idx` -> (slot, rank): slot = (sample, head) index, rank = 0 for the
// longest tile. `heads` per sample, `nt` tiles per head.
FT_INLINE void ft_order(int idx, int B, int heads, int nt, int& slot, int& rank) {
    const int per = FT_GROUP * heads * nt;
    const int g = idx / per, r = idx - g * per;
    const int n = min(FT_GROUP, B - g * FT_GROUP) * heads;
    slot = g * FT_GROUP * heads + r % n;
    rank = r / n;
}

// dot(v, s) with four independent partial sums (shorter dependency chains).
// v lives in vector registers, s is a uniform row.
template <int DH>
FT_INLINE float ft_dot(const float (&v)[DH], const float* __restrict__ s) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int c = 0; c < DH; c += 4) {
        a0 += v[c] * s[c];
        a1 += v[c + 1] * s[c + 1];
        a2 += v[c + 2] * s[c + 2];
        a3 += v[c + 3] * s[c + 3];
    }
    return (a0 + a1) + (a2 + a3);
}

// Inverse RoPE rotation of one head row (halves convention, see rope.hip).
template <int DH>
FT_INLINE void ft_unrotate(float (&g)[DH], const float* __restrict__ cs, const float* __restrict__ sn) {
#pragma unroll
    for (int c = 0; c < DH / 2; c++) {
        float g0 = g[c], g1 = g[c + DH / 2];
        g[c]          =  g0 * cs[c] + g1 * sn[c];
        g[c + DH / 2] = -g0 * sn[c] + g1 * cs[c];
    }
}

// ---- Forward: O = softmax(scale Q K^T) V, lse[b,h,i] = log sum_j exp(s_ij) ----
// Grid: B * H * ceil(T / WAVE) blocks of WAVE threads.
template <int DH>
FT_INLINE void ft_fwd(const float* __restrict__ X, float* __restrict__ O, float* __restrict__ lse,
                      int B, int T, int H, int KV, float scale) {
    const int nt = (T + WAVE - 1) / WAVE;
    int bh, rank;
    ft_order(blockIdx.x, B, H, nt, bh, rank);
    const int tile = nt - 1 - rank;
    const int b = bh / H, h = bh % H, hk = h / (H / KV);
    const int row = tile * WAVE + threadIdx.x;
    const int rc = row < T ? row : T - 1;
    const int jend = min((tile + 1) * WAVE, T);
    const size_t base = (size_t)b * T;
    const int ld = (H + 2 * KV) * DH;

    const float* Xb = X + base * ld;
    const float* Kh = Xb + (H + hk) * DH;
    const float* Vh = Kh + KV * DH;
    const float* qr = Xb + (size_t)rc * ld + h * DH;

    float q[DH], o[DH];
#pragma unroll
    for (int c = 0; c < DH; c++) { q[c] = qr[c] * scale; o[c] = 0.f; }

    float m = -INFINITY, l = 0.f;
    for (int j0 = 0; j0 < jend; j0 += FT_TILE) {
        float s[FT_TILE];
        float mn = m;
#pragma unroll
        for (int t = 0; t < FT_TILE; t++) {
            int j = j0 + t;
            int jc = j < T ? j : T - 1;
            float d = ft_dot<DH>(q, Kh + (size_t)jc * ld);
            s[t] = (j <= rc && j < T) ? d : -INFINITY;
            mn = fmaxf(mn, s[t]);
        }
        float corr = __expf(m - mn);
        l *= corr;
#pragma unroll
        for (int c = 0; c < DH; c++) o[c] *= corr;
#pragma unroll
        for (int t = 0; t < FT_TILE; t++) {
            int j = j0 + t;
            int jc = j < T ? j : T - 1;
            const float* v = Vh + (size_t)jc * ld;
            float p = __expf(s[t] - mn);
            l += p;
#pragma unroll
            for (int c = 0; c < DH; c++) o[c] += p * v[c];
        }
        m = mn;
    }
    if (row < T) {
        float inv = 1.f / l;
        float* out = O + (base + row) * (H * DH) + h * DH;
#pragma unroll
        for (int c = 0; c < DH; c++) out[c] = o[c] * inv;
        lse[(size_t)bh * T + row] = m + logf(l);
    }
}

// ---- Backward, row owner: dQ (rotated back) and rdot ----
// Grid: B * H * ceil(T / WAVE) blocks of WAVE threads.
template <int DH>
FT_INLINE void ft_bwd_row(const float* __restrict__ X, const float* __restrict__ O,
                          const float* __restrict__ dO, const float* __restrict__ lse,
                          float* __restrict__ rdot, float* __restrict__ dX,
                          const float* __restrict__ rcos, const float* __restrict__ rsin,
                          int B, int T, int H, int KV, float scale) {
    const int nt = (T + WAVE - 1) / WAVE;
    int bh, rank;
    ft_order(blockIdx.x, B, H, nt, bh, rank);
    const int tile = nt - 1 - rank;
    const int b = bh / H, h = bh % H, hk = h / (H / KV);
    const int row = tile * WAVE + threadIdx.x;
    const int rc = row < T ? row : T - 1;
    const int jend = min((tile + 1) * WAVE, T);
    const size_t base = (size_t)b * T;
    const int ld = (H + 2 * KV) * DH;

    const float* Xb = X + base * ld;
    const float* Kh = Xb + (H + hk) * DH;
    const float* qr = Xb + (size_t)rc * ld + h * DH;
    const size_t oo = (base + rc) * (H * DH) + h * DH;

    float q[DH], g[DH], dq[DH];
    float r = 0.f;
#pragma unroll
    for (int c = 0; c < DH; c++) {
        q[c] = qr[c] * scale;
        g[c] = dO[oo + c];
        r += g[c] * O[oo + c];
        dq[c] = 0.f;
    }
    const float ls = lse[(size_t)bh * T + rc];

    for (int j = 0; j < jend; j++) {
        const float* k = Kh + (size_t)j * ld;
        const float* v = k + KV * DH;
        float s = ft_dot<DH>(q, k);
        float d = ft_dot<DH>(g, v);
        float e = __expf(s - ls);
        float w = (j <= rc ? e : 0.f) * (d - r);
#pragma unroll
        for (int c = 0; c < DH; c++) dq[c] += w * k[c];
    }
    if (row < T) {
#pragma unroll
        for (int c = 0; c < DH; c++) dq[c] *= scale;
        ft_unrotate<DH>(dq, rcos + (size_t)row * (DH / 2), rsin + (size_t)row * (DH / 2));
        float* out = dX + (base + row) * ld + h * DH;
#pragma unroll
        for (int c = 0; c < DH; c++) out[c] = dq[c];
        rdot[(size_t)bh * T + row] = r;
    }
}

// ---- Backward, column owner: dK (rotated back) and dV, reduced to KV heads ----
// Needs rdot from the row kernel. Each wave owns WAVE key positions of one KV
// head and walks the queries i >= j of every query head that shares it.
// Grid: B * KV * ceil(T / WAVE) blocks of WAVE threads.
template <int DH>
FT_INLINE void ft_bwd_col(const float* __restrict__ X, const float* __restrict__ dO,
                          const float* __restrict__ lse, const float* __restrict__ rdot,
                          float* __restrict__ dX,
                          const float* __restrict__ rcos, const float* __restrict__ rsin,
                          int B, int T, int H, int KV, float scale) {
    const int nt = (T + WAVE - 1) / WAVE;
    int bk, tile;
    ft_order(blockIdx.x, B, KV, nt, bk, tile);
    const int b = bk / KV, hk = bk % KV, rep = H / KV;
    const int istart = tile * WAVE;
    const int col = istart + threadIdx.x;
    const int cc = col < T ? col : T - 1;
    const size_t base = (size_t)b * T;
    const int ld = (H + 2 * KV) * DH;
    const size_t ko = (size_t)cc * ld + (H + hk) * DH;

    const float* Xb = X + base * ld;
    float k[DH], v[DH], dk[DH], dv[DH];
#pragma unroll
    for (int c = 0; c < DH; c++) {
        k[c] = Xb[ko + c] * scale;
        v[c] = Xb[ko + KV * DH + c];
        dk[c] = 0.f;
        dv[c] = 0.f;
    }
    for (int rr = 0; rr < rep; rr++) {
        const int h = hk * rep + rr;
        const float* q = Xb + (size_t)istart * ld + h * DH;
        const float* g = dO + (base + istart) * (H * DH) + h * DH;
        const float* lh = lse + ((size_t)b * H + h) * T;
        const float* rh = rdot + ((size_t)b * H + h) * T;
        for (int i = istart; i < T; i++, q += ld, g += H * DH) {
            float s = ft_dot<DH>(k, q);
            float d = ft_dot<DH>(v, g);
            float e = __expf(s - lh[i]);
            float a = i >= col ? e : 0.f;
            float w = a * (d - rh[i]);
#pragma unroll
            for (int c = 0; c < DH; c++) dk[c] += w * q[c];
#pragma unroll
            for (int c = 0; c < DH; c++) dv[c] += a * g[c];
        }
    }
    if (col < T) {
#pragma unroll
        for (int c = 0; c < DH; c++) dk[c] *= scale;
        ft_unrotate<DH>(dk, rcos + (size_t)col * (DH / 2), rsin + (size_t)col * (DH / 2));
        float* out = dX + base * ld + ko;
#pragma unroll
        for (int c = 0; c < DH; c++) { out[c] = dk[c]; out[KV * DH + c] = dv[c]; }
    }
}

#define FT_INSTANTIATE(DH)                                                                   \
extern "C" __global__ __launch_bounds__(WAVE)                                                \
void flash_train_fwd_dh##DH(const float* __restrict__ X, float* __restrict__ O,              \
    float* __restrict__ lse, int B, int T, int H, int KV, float scale) {                     \
    ft_fwd<DH>(X, O, lse, B, T, H, KV, scale);                                               \
}                                                                                            \
extern "C" __global__ __launch_bounds__(WAVE)                                                \
void flash_train_bwd_row_dh##DH(const float* __restrict__ X, const float* __restrict__ O,    \
    const float* __restrict__ dO, const float* __restrict__ lse, float* __restrict__ rdot,   \
    float* __restrict__ dX, const float* __restrict__ rcos, const float* __restrict__ rsin,  \
    int B, int T, int H, int KV, float scale) {                                              \
    ft_bwd_row<DH>(X, O, dO, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale);                 \
}                                                                                            \
extern "C" __global__ __launch_bounds__(WAVE)                                                \
void flash_train_bwd_col_dh##DH(const float* __restrict__ X, const float* __restrict__ dO,   \
    const float* __restrict__ lse, const float* __restrict__ rdot, float* __restrict__ dX,   \
    const float* __restrict__ rcos, const float* __restrict__ rsin,                          \
    int B, int T, int H, int KV, float scale) {                                              \
    ft_bwd_col<DH>(X, dO, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale);                    \
}

FT_INSTANTIATE(8)
FT_INSTANTIATE(16)
FT_INSTANTIATE(32)
FT_INSTANTIATE(64)
