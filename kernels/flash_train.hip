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

// Two neighbouring channels: one packed instruction on CDNA3 (v_pk_fma_f32), two
// plain ones elsewhere. Spelling the pairs out keeps them next to each other in
// the registers, as the loads deliver them; left to itself the compiler pairs
// (0, 2) and (1, 3) and spends a third of the loop on moves.
typedef float ft2 __attribute__((ext_vector_type(2)));

// dot(v, s) with four independent partial sums (shorter dependency chains).
// v lives in vector registers, s is a uniform row.
template <int DH>
FT_INLINE float ft_dot(const ft2 (&v)[DH / 2], const ft2* __restrict__ s) {
    ft2 a = {0.f, 0.f}, b = {0.f, 0.f};
#pragma unroll
    for (int c = 0; c < DH / 2; c += 2) {
        a += v[c] * s[c];
        b += v[c + 1] * s[c + 1];
    }
    return (a.x + a.y) + (b.x + b.y);
}

// v += w * s for one uniform row.
template <int DH>
FT_INLINE void ft_axpy(ft2 (&v)[DH / 2], float w, const ft2* __restrict__ s) {
    const ft2 ww = {w, w};
#pragma unroll
    for (int c = 0; c < DH / 2; c++) v[c] += ww * s[c];
}

// Local attention (LOC kernels): row i attends to the positions from
// 64 * floor(i / 64) + 64 - win to i, win a multiple of 64: at most the last `win`
// positions, at least win - 63. All rows of a wave share the start, and so does
// every build (flash_mfma.hip owns 64 rows per wave), whatever its wave size.
FT_INLINE int ft_first(int row, int win) { return max(0, (row & ~63) + 64 - win); }

FT_INLINE const ft2* ft_row(const float* p) { return (const ft2*)p; }

// Inverse RoPE rotation of one head row (halves convention, see rope.hip).
template <int DH>
FT_INLINE void ft_unrotate(ft2 (&g)[DH / 2], const float* __restrict__ cos_row, const float* __restrict__ sin_row) {
    const ft2 *cs = ft_row(cos_row), *sn = ft_row(sin_row);
#pragma unroll
    for (int c = 0; c < DH / 4; c++) {
        ft2 g0 = g[c], g1 = g[c + DH / 4];
        g[c]          =  g0 * cs[c] + g1 * sn[c];
        g[c + DH / 4] = -g0 * sn[c] + g1 * cs[c];
    }
}

// ---- Forward: O = softmax(scale Q K^T) V, lse[b,h,i] = log sum_j exp(s_ij) ----
// Grid: B * H * ceil(T / WAVE) blocks of WAVE threads.
template <int DH, bool LOC>
FT_INLINE void ft_fwd(const float* __restrict__ X, float* __restrict__ O, float* __restrict__ lse,
                      int B, int T, int H, int KV, float scale, int win) {
    const int nt = (T + WAVE - 1) / WAVE;
    int bh, rank;
    ft_order(blockIdx.x, B, H, nt, bh, rank);
    const int tile = nt - 1 - rank;
    const int b = bh / H, h = bh % H, hk = h / (H / KV);
    const int row = tile * WAVE + threadIdx.x;
    const int rc = row < T ? row : T - 1;
    const int jend = min((tile + 1) * WAVE, T);
    const int js = LOC ? ft_first(tile * WAVE, win) : 0;
    const size_t base = (size_t)b * T;
    const int ld = (H + 2 * KV) * DH;

    const float* Xb = X + base * ld;
    const float* Kh = Xb + (H + hk) * DH;
    const float* Vh = Kh + KV * DH;
    const float* qr = Xb + (size_t)rc * ld + h * DH;

    ft2 q[DH / 2], o[DH / 2];
#pragma unroll
    for (int c = 0; c < DH / 2; c++) { q[c] = ft_row(qr)[c] * scale; o[c] = 0.f; }

    float m = -INFINITY, l = 0.f;
    for (int j0 = js; j0 < jend; j0 += FT_TILE) {
        float s[FT_TILE];
        float mn = m;
#pragma unroll
        for (int t = 0; t < FT_TILE; t++) {
            int j = j0 + t;
            int jc = j < T ? j : T - 1;
            float d = ft_dot<DH>(q, ft_row(Kh + (size_t)jc * ld));
            s[t] = (j <= rc && j < T) ? d : -INFINITY;
            mn = fmaxf(mn, s[t]);
        }
        float corr = __expf(m - mn);
        l *= corr;
#pragma unroll
        for (int c = 0; c < DH / 2; c++) o[c] *= corr;
#pragma unroll
        for (int t = 0; t < FT_TILE; t++) {
            int j = j0 + t;
            int jc = j < T ? j : T - 1;
            float p = __expf(s[t] - mn);
            l += p;
            ft_axpy<DH>(o, p, ft_row(Vh + (size_t)jc * ld));
        }
        m = mn;
    }
    if (row < T) {
        float inv = 1.f / l;
        ft2* out = (ft2*)(O + (base + row) * (H * DH) + h * DH);
#pragma unroll
        for (int c = 0; c < DH / 2; c++) out[c] = o[c] * inv;
        lse[(size_t)bh * T + row] = m + logf(l);
    }
}

// ---- Backward, row owner: dQ (rotated back) and rdot ----
// Grid: B * H * ceil(T / WAVE) blocks of WAVE threads.
template <int DH, bool LOC>
FT_INLINE void ft_bwd_row(const float* __restrict__ X, const float* __restrict__ O,
                          const float* __restrict__ dO, const float* __restrict__ lse,
                          float* __restrict__ rdot, float* __restrict__ dX,
                          const float* __restrict__ rcos, const float* __restrict__ rsin,
                          int B, int T, int H, int KV, float scale, int win) {
    const int nt = (T + WAVE - 1) / WAVE;
    int bh, rank;
    ft_order(blockIdx.x, B, H, nt, bh, rank);
    const int tile = nt - 1 - rank;
    const int b = bh / H, h = bh % H, hk = h / (H / KV);
    const int row = tile * WAVE + threadIdx.x;
    const int rc = row < T ? row : T - 1;
    const int jend = min((tile + 1) * WAVE, T);
    const int js = LOC ? ft_first(tile * WAVE, win) : 0;
    const size_t base = (size_t)b * T;
    const int ld = (H + 2 * KV) * DH;

    const float* Xb = X + base * ld;
    const float* Kh = Xb + (H + hk) * DH;
    const float* qr = Xb + (size_t)rc * ld + h * DH;
    const size_t oo = (base + rc) * (H * DH) + h * DH;

    ft2 q[DH / 2], g[DH / 2], dq[DH / 2];
    float r = 0.f;
#pragma unroll
    for (int c = 0; c < DH / 2; c++) {
        q[c] = ft_row(qr)[c] * scale;
        g[c] = ft_row(dO + oo)[c];
        const ft2 x = ft_row(O + oo)[c];
        r += g[c].x * x.x;
        r += g[c].y * x.y;
        dq[c] = 0.f;
    }
    const float ls = lse[(size_t)bh * T + rc];

    for (int j = js; j < jend; j++) {
        const float* k = Kh + (size_t)j * ld;
        float s = ft_dot<DH>(q, ft_row(k));
        float d = ft_dot<DH>(g, ft_row(k + KV * DH));
        float e = __expf(s - ls);
        float w = (j <= rc ? e : 0.f) * (d - r);
        ft_axpy<DH>(dq, w, ft_row(k));
    }
    if (row < T) {
#pragma unroll
        for (int c = 0; c < DH / 2; c++) dq[c] *= scale;
        ft_unrotate<DH>(dq, rcos + (size_t)row * (DH / 2), rsin + (size_t)row * (DH / 2));
        ft2* out = (ft2*)(dX + (base + row) * ld + h * DH);
#pragma unroll
        for (int c = 0; c < DH / 2; c++) out[c] = dq[c];
        rdot[(size_t)bh * T + row] = r;
    }
}

// ---- Backward, column owner: dK (rotated back) and dV, reduced to KV heads ----
// Needs rdot from the row kernel. Each wave owns WAVE key positions of one KV
// head and walks the queries i >= j of every query head that shares it.
// Grid: B * KV * ceil(T / WAVE) blocks of WAVE threads.
template <int DH, bool LOC>
FT_INLINE void ft_bwd_col(const float* __restrict__ X, const float* __restrict__ dO,
                          const float* __restrict__ lse, const float* __restrict__ rdot,
                          float* __restrict__ dX,
                          const float* __restrict__ rcos, const float* __restrict__ rsin,
                          int B, int T, int H, int KV, float scale, int win) {
    const int nt = (T + WAVE - 1) / WAVE;
    int bk, tile;
    ft_order(blockIdx.x, B, KV, nt, bk, tile);
    const int b = bk / KV, hk = bk % KV, rep = H / KV;
    const int istart = tile * WAVE;
    const int iend = LOC ? min(T, (istart & ~63) + win) : T;
    const int col = istart + threadIdx.x;
    const int cc = col < T ? col : T - 1;
    const size_t base = (size_t)b * T;
    const int ld = (H + 2 * KV) * DH;
    const size_t ko = (size_t)cc * ld + (H + hk) * DH;

    const float* Xb = X + base * ld;
    ft2 k[DH / 2], v[DH / 2], dk[DH / 2], dv[DH / 2];
#pragma unroll
    for (int c = 0; c < DH / 2; c++) {
        k[c] = ft_row(Xb + ko)[c] * scale;
        v[c] = ft_row(Xb + ko + KV * DH)[c];
        dk[c] = 0.f;
        dv[c] = 0.f;
    }
    for (int rr = 0; rr < rep; rr++) {
        const int h = hk * rep + rr;
        const float* q = Xb + (size_t)istart * ld + h * DH;
        const float* g = dO + (base + istart) * (H * DH) + h * DH;
        const float* lh = lse + ((size_t)b * H + h) * T;
        const float* rh = rdot + ((size_t)b * H + h) * T;
        for (int i = istart; i < iend; i++, q += ld, g += H * DH) {
            float s = ft_dot<DH>(k, ft_row(q));
            float d = ft_dot<DH>(v, ft_row(g));
            float e = __expf(s - lh[i]);
            float a = i >= col ? e : 0.f;
            float w = a * (d - rh[i]);
            ft_axpy<DH>(dk, w, ft_row(q));
            ft_axpy<DH>(dv, a, ft_row(g));
        }
    }
    if (col < T) {
#pragma unroll
        for (int c = 0; c < DH / 2; c++) dk[c] *= scale;
        ft_unrotate<DH>(dk, rcos + (size_t)col * (DH / 2), rsin + (size_t)col * (DH / 2));
        ft2* out = (ft2*)(dX + base * ld + ko);
#pragma unroll
        for (int c = 0; c < DH / 2; c++) { out[c] = dk[c]; out[KV * DH / 2 + c] = dv[c]; }
    }
}

#define FT_INSTANTIATE(DH)                                                                          \
extern "C" __global__ __launch_bounds__(WAVE)                                                       \
void flash_train_fwd_dh##DH(const float* __restrict__ X, float* __restrict__ O,                     \
    float* __restrict__ lse, int B, int T, int H, int KV, float scale) {                            \
    ft_fwd<DH, false>(X, O, lse, B, T, H, KV, scale, 0);                                            \
}                                                                                                   \
extern "C" __global__ __launch_bounds__(WAVE)                                                       \
void flash_train_bwd_row_dh##DH(const float* __restrict__ X, const float* __restrict__ O,           \
    const float* __restrict__ dO, const float* __restrict__ lse, float* __restrict__ rdot,          \
    float* __restrict__ dX, const float* __restrict__ rcos, const float* __restrict__ rsin,         \
    int B, int T, int H, int KV, float scale) {                                                     \
    ft_bwd_row<DH, false>(X, O, dO, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale, 0);              \
}                                                                                                   \
extern "C" __global__ __launch_bounds__(WAVE)                                                       \
void flash_train_bwd_col_dh##DH(const float* __restrict__ X, const float* __restrict__ dO,          \
    const float* __restrict__ lse, const float* __restrict__ rdot, float* __restrict__ dX,          \
    const float* __restrict__ rcos, const float* __restrict__ rsin,                                 \
    int B, int T, int H, int KV, float scale) {                                                     \
    ft_bwd_col<DH, false>(X, dO, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale, 0);                 \
}

#define FT_INSTANTIATE_LOCAL(DH)                                                                    \
extern "C" __global__ __launch_bounds__(WAVE)                                                       \
void flash_train_fwd_dh##DH##_local(const float* __restrict__ X, float* __restrict__ O,             \
    float* __restrict__ lse, int B, int T, int H, int KV, float scale, int win) {                   \
    ft_fwd<DH, true>(X, O, lse, B, T, H, KV, scale, win);                                           \
}                                                                                                   \
extern "C" __global__ __launch_bounds__(WAVE)                                                       \
void flash_train_bwd_row_dh##DH##_local(const float* __restrict__ X, const float* __restrict__ O,   \
    const float* __restrict__ dO, const float* __restrict__ lse, float* __restrict__ rdot,          \
    float* __restrict__ dX, const float* __restrict__ rcos, const float* __restrict__ rsin,         \
    int B, int T, int H, int KV, float scale, int win) {                                            \
    ft_bwd_row<DH, true>(X, O, dO, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale, win);             \
}                                                                                                   \
extern "C" __global__ __launch_bounds__(WAVE)                                                       \
void flash_train_bwd_col_dh##DH##_local(const float* __restrict__ X, const float* __restrict__ dO,  \
    const float* __restrict__ lse, const float* __restrict__ rdot, float* __restrict__ dX,          \
    const float* __restrict__ rcos, const float* __restrict__ rsin,                                 \
    int B, int T, int H, int KV, float scale, int win) {                                            \
    ft_bwd_col<DH, true>(X, dO, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale, win);                \
}

FT_INSTANTIATE(8)
FT_INSTANTIATE(16)
FT_INSTANTIATE(32)
FT_INSTANTIATE(64)
FT_INSTANTIATE_LOCAL(8)
FT_INSTANTIATE_LOCAL(16)
FT_INSTANTIATE_LOCAL(32)
FT_INSTANTIATE_LOCAL(64)
