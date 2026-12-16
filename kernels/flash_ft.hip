// flash_ft.hip — Causal attention for fine-tuning, forward and backward, for
// wide heads (d_head 64 and 128), without ever materialising the T x T matrix.
//
// Same mathematics and buffer layout as flash_train.hip (see the identities
// there); the difference is how one head row is held in registers.
// flash_train.hip gives each row to ONE lane, which keeps up to 4 * DH floats
// per lane: 512 vector registers at DH = 128, twice what a wave has. Here a
// workgroup has NW = DH / 32 waves; wave w holds a 32-wide slice of the head
// dimension for the same WAVE rows, and the partial dot products are added up
// through LDS, one barrier per FF_TILE walked rows.
//
// Layout (B samples, T positions, H query heads, KV key/value heads, DH = d_head):
//   X, dX : [B*T, LD], LD = (H + 2*KV) * DH, one row = [Q | K | V]
//   O, dO : [B*T, H*DH]          lse, rdot : [B, H, T]
// Q and K are already rotated (RoPE); dQ and dK are rotated back on output.
//
// A slice is two runs of C/2 floats, at [w*C/2] and [DH/2 + w*C/2]: the two
// halves of every RoPE pair stay in the same wave.
//
// Deterministic: fixed order, no atomics. The grid depends only on B, H, T and WAVE.
#include "common.h"

#define FF_INLINE __device__ __forceinline__

// Walked rows per barrier (and per rescaling of the running softmax).
#define FF_TILE 8
// Samples per dispatch group, longest rows first inside a group.
#define FF_GROUP 16

// Work item `idx` -> (slot, rank): slot = (sample, head), rank 0 = longest tile.
FF_INLINE void ff_order(int idx, int B, int heads, int nt, int& slot, int& rank) {
    const int per = FF_GROUP * heads * nt;
    const int g = idx / per, r = idx - g * per;
    const int n = min(FF_GROUP, B - g * FF_GROUP) * heads;
    slot = g * FF_GROUP * heads + r % n;
    rank = r / n;
}

// The same pointer, but opaque to the compiler: rows read before a barrier are
// read again after it (a scalar-cache hit) instead of being kept in up to 512
// scalar registers, which do not exist and were spilled.
FF_INLINE const float* ff_again(const float* s) {
    const size_t u = (size_t)s;
    int a = __builtin_amdgcn_readfirstlane((int)u);
    int b = __builtin_amdgcn_readfirstlane((int)(u >> 32));
    asm("" : "+s"(a), "+s"(b));
    return (const float*)(((size_t)(unsigned int)b << 32) | (unsigned int)a);
}

// dot(v, slice of s); lo and hi are the two runs of the slice.
template <int C>
FF_INLINE float ff_dot(const float (&v)[C], const float* __restrict__ lo, const float* __restrict__ hi) {
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int c = 0; c < C / 2; c++) {
        a += v[c] * lo[c];
        b += v[c + C / 2] * hi[c];
    }
    return a + b;
}

// acc += w * slice of s
template <int C>
FF_INLINE void ff_axpy(float (&acc)[C], float w, const float* __restrict__ lo, const float* __restrict__ hi) {
#pragma unroll
    for (int c = 0; c < C / 2; c++) {
        acc[c] += w * lo[c];
        acc[c + C / 2] += w * hi[c];
    }
}

template <int C>
FF_INLINE void ff_load(float (&v)[C], const float* __restrict__ lo, const float* __restrict__ hi, float scale) {
#pragma unroll
    for (int c = 0; c < C / 2; c++) { v[c] = lo[c] * scale; v[c + C / 2] = hi[c] * scale; }
}

template <int C>
FF_INLINE void ff_store(const float (&v)[C], float* __restrict__ lo, float* __restrict__ hi) {
#pragma unroll
    for (int c = 0; c < C / 2; c++) { lo[c] = v[c]; hi[c] = v[c + C / 2]; }
}

// Inverse RoPE rotation of a slice (halves convention, see rope.hip).
template <int C>
FF_INLINE void ff_unrotate(float (&g)[C], const float* __restrict__ cs, const float* __restrict__ sn) {
#pragma unroll
    for (int c = 0; c < C / 2; c++) {
        float g0 = g[c], g1 = g[c + C / 2];
        g[c]         =  g0 * cs[c] + g1 * sn[c];
        g[c + C / 2] = -g0 * sn[c] + g1 * cs[c];
    }
}

// ---- Forward: O = softmax(scale Q K^T) V, lse[b,h,i] = log sum_j exp(s_ij) ----
// Grid: B * H * ceil(T / WAVE) blocks of NW * WAVE threads.
template <int DH, int NW>
FF_INLINE void ff_fwd(const float* __restrict__ X, float* __restrict__ O, float* __restrict__ lse,
                      int B, int T, int H, int KV, float scale) {
    constexpr int C = DH / NW;
    __shared__ float sh[2][NW][FF_TILE][WAVE];
    const int lane = threadIdx.x & (WAVE - 1);
    const int w = __builtin_amdgcn_readfirstlane(threadIdx.x / WAVE);
    const int nt = (T + WAVE - 1) / WAVE;
    int bh, rank;
    ff_order(blockIdx.x, B, H, nt, bh, rank);
    const int tile = nt - 1 - rank;
    const int b = bh / H, h = bh % H, hk = h / (H / KV);
    const int row = tile * WAVE + lane;
    const int rc = row < T ? row : T - 1;
    const int jend = min((tile + 1) * WAVE, T);
    const size_t base = (size_t)b * T;
    const int ld = (H + 2 * KV) * DH;
    const int lo = w * (C / 2), hi = DH / 2 + lo;

    const float* Xb = X + base * ld;
    const float* Kh = Xb + (H + hk) * DH;
    const float* Vh = Kh + KV * DH;
    const float* qr = Xb + (size_t)rc * ld + h * DH;

    float q[C], o[C];
    ff_load<C>(q, qr + lo, qr + hi, scale);
#pragma unroll
    for (int c = 0; c < C; c++) o[c] = 0.f;

    float m = -INFINITY, l = 0.f;
    int buf = 0;
    for (int j0 = 0; j0 < jend; j0 += FF_TILE, buf ^= 1) {
#pragma unroll
        for (int t = 0; t < FF_TILE; t++) {
            const float* k = Kh + (size_t)min(j0 + t, T - 1) * ld;
            sh[buf][w][t][lane] = ff_dot<C>(q, k + lo, k + hi);
        }
        if (NW > 1) __syncthreads();
        float s[FF_TILE];
        float mn = m;
#pragma unroll
        for (int t = 0; t < FF_TILE; t++) {
            float d = 0.f;
#pragma unroll
            for (int p = 0; p < NW; p++) d += sh[buf][p][t][lane];
            s[t] = j0 + t <= rc ? d : -INFINITY;
            mn = fmaxf(mn, s[t]);
        }
        float corr = __expf(m - mn);
        l *= corr;
#pragma unroll
        for (int c = 0; c < C; c++) o[c] *= corr;
#pragma unroll
        for (int t = 0; t < FF_TILE; t++) {
            const float* v = Vh + (size_t)min(j0 + t, T - 1) * ld;
            float p = __expf(s[t] - mn);
            l += p;
            ff_axpy<C>(o, p, v + lo, v + hi);
        }
        m = mn;
    }
    if (row < T) {
        float inv = 1.f / l;
#pragma unroll
        for (int c = 0; c < C; c++) o[c] *= inv;
        float* out = O + (base + row) * (H * DH) + h * DH;
        ff_store<C>(o, out + lo, out + hi);
        if (w == 0) lse[(size_t)bh * T + row] = m + logf(l);
    }
}

// ---- Backward, row owner: dQ (rotated back) and rdot ----
// Grid: B * H * ceil(T / WAVE) blocks of NW * WAVE threads.
template <int DH, int NW>
FF_INLINE void ff_bwd_row(const float* __restrict__ X, const float* __restrict__ O,
                          const float* __restrict__ dO, const float* __restrict__ lse,
                          float* __restrict__ rdot, float* __restrict__ dX,
                          const float* __restrict__ rcos, const float* __restrict__ rsin,
                          int B, int T, int H, int KV, float scale) {
    constexpr int C = DH / NW;
    __shared__ float sh[2][NW][FF_TILE][2][WAVE];
    const int lane = threadIdx.x & (WAVE - 1);
    const int w = __builtin_amdgcn_readfirstlane(threadIdx.x / WAVE);
    const int nt = (T + WAVE - 1) / WAVE;
    int bh, rank;
    ff_order(blockIdx.x, B, H, nt, bh, rank);
    const int tile = nt - 1 - rank;
    const int b = bh / H, h = bh % H, hk = h / (H / KV);
    const int row = tile * WAVE + lane;
    const int rc = row < T ? row : T - 1;
    const int jend = min((tile + 1) * WAVE, T);
    const size_t base = (size_t)b * T;
    const int ld = (H + 2 * KV) * DH;
    const int lo = w * (C / 2), hi = DH / 2 + lo;

    const float* Xb = X + base * ld;
    const float* Kh = Xb + (H + hk) * DH;
    const float* Vh = Kh + KV * DH;
    const float* qr = Xb + (size_t)rc * ld + h * DH;
    const size_t oo = (base + rc) * (H * DH) + h * DH;

    float q[C], g[C], dq[C];
    ff_load<C>(q, qr + lo, qr + hi, scale);
    ff_load<C>(g, dO + oo + lo, dO + oo + hi, 1.f);
#pragma unroll
    for (int c = 0; c < C; c++) dq[c] = 0.f;

    // r_i = dO_i . O_i, added up over the slices like every other dot product.
    sh[1][w][0][0][lane] = ff_dot<C>(g, O + oo + lo, O + oo + hi);
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int p = 0; p < NW; p++) r += sh[1][p][0][0][lane];
    const float ls = lse[(size_t)bh * T + rc];

    int buf = 0;
    for (int j0 = 0; j0 < jend; j0 += FF_TILE, buf ^= 1) {
#pragma unroll
        for (int t = 0; t < FF_TILE; t++) {
            const size_t jo = (size_t)min(j0 + t, T - 1) * ld;
            sh[buf][w][t][0][lane] = ff_dot<C>(q, Kh + jo + lo, Kh + jo + hi);
            sh[buf][w][t][1][lane] = ff_dot<C>(g, Vh + jo + lo, Vh + jo + hi);
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < FF_TILE; t++) {
            const float* k = ff_again(Kh + (size_t)min(j0 + t, T - 1) * ld);
            float s = 0.f, d = 0.f;
#pragma unroll
            for (int p = 0; p < NW; p++) { s += sh[buf][p][t][0][lane]; d += sh[buf][p][t][1][lane]; }
            float e = __expf(s - ls);
            float a = (j0 + t <= rc ? e : 0.f) * (d - r);
            ff_axpy<C>(dq, a, k + lo, k + hi);
        }
    }
    if (row < T) {
#pragma unroll
        for (int c = 0; c < C; c++) dq[c] *= scale;
        const size_t ro = (size_t)row * (DH / 2) + lo;
        ff_unrotate<C>(dq, rcos + ro, rsin + ro);
        float* out = dX + (base + row) * ld + h * DH;
        ff_store<C>(dq, out + lo, out + hi);
        if (w == 0) rdot[(size_t)bh * T + row] = r;
    }
}

// ---- Backward, column owner: dK (rotated back) and dV, reduced to KV heads ----
// Needs rdot from the row kernel. Each group owns WAVE key positions of one KV
// head and walks the queries i >= j of every query head that shares it.
// Grid: B * KV * ceil(T / WAVE) blocks of NW * WAVE threads.
template <int DH, int NW>
FF_INLINE void ff_bwd_col(const float* __restrict__ X, const float* __restrict__ dO,
                          const float* __restrict__ lse, const float* __restrict__ rdot,
                          float* __restrict__ dX,
                          const float* __restrict__ rcos, const float* __restrict__ rsin,
                          int B, int T, int H, int KV, float scale) {
    constexpr int C = DH / NW;
    __shared__ float sh[2][NW][FF_TILE][2][WAVE];
    const int lane = threadIdx.x & (WAVE - 1);
    const int w = __builtin_amdgcn_readfirstlane(threadIdx.x / WAVE);
    const int nt = (T + WAVE - 1) / WAVE;
    int bk, tile;
    ff_order(blockIdx.x, B, KV, nt, bk, tile);
    const int b = bk / KV, hk = bk % KV, rep = H / KV;
    const int istart = tile * WAVE;
    const int col = istart + lane;
    const int cc = col < T ? col : T - 1;
    const size_t base = (size_t)b * T;
    const int ld = (H + 2 * KV) * DH;
    const size_t ko = (size_t)cc * ld + (H + hk) * DH;
    const int lo = w * (C / 2), hi = DH / 2 + lo;

    const float* Xb = X + base * ld;
    float k[C], v[C], dk[C], dv[C];
    ff_load<C>(k, Xb + ko + lo, Xb + ko + hi, scale);
    ff_load<C>(v, Xb + ko + KV * DH + lo, Xb + ko + KV * DH + hi, 1.f);
#pragma unroll
    for (int c = 0; c < C; c++) { dk[c] = 0.f; dv[c] = 0.f; }

    int buf = 0;
    for (int rr = 0; rr < rep; rr++) {
        const int h = hk * rep + rr;
        const float* Qh = Xb + h * DH;
        const float* Gh = dO + base * (H * DH) + h * DH;
        const float* lh = lse + ((size_t)b * H + h) * T;
        const float* rh = rdot + ((size_t)b * H + h) * T;
        for (int i0 = istart; i0 < T; i0 += FF_TILE, buf ^= 1) {
#pragma unroll
            for (int t = 0; t < FF_TILE; t++) {
                const size_t i = min(i0 + t, T - 1);
                const float* q = Qh + i * ld;
                const float* g = Gh + i * (H * DH);
                sh[buf][w][t][0][lane] = ff_dot<C>(k, q + lo, q + hi);
                sh[buf][w][t][1][lane] = ff_dot<C>(v, g + lo, g + hi);
            }
            __syncthreads();
#pragma unroll
            for (int t = 0; t < FF_TILE; t++) {
                const int i = min(i0 + t, T - 1);
                const float* q = ff_again(Qh + (size_t)i * ld);
                const float* g = ff_again(Gh + (size_t)i * (H * DH));
                float s = 0.f, d = 0.f;
#pragma unroll
                for (int p = 0; p < NW; p++) { s += sh[buf][p][t][0][lane]; d += sh[buf][p][t][1][lane]; }
                float e = __expf(s - lh[i]);
                float a = (i0 + t < T && i >= col) ? e : 0.f;
                ff_axpy<C>(dk, a * (d - rh[i]), q + lo, q + hi);
                ff_axpy<C>(dv, a, g + lo, g + hi);
            }
        }
    }
    if (col < T) {
#pragma unroll
        for (int c = 0; c < C; c++) dk[c] *= scale;
        const size_t ro = (size_t)col * (DH / 2) + lo;
        ff_unrotate<C>(dk, rcos + ro, rsin + ro);
        float* out = dX + base * ld + ko;
        ff_store<C>(dk, out + lo, out + hi);
        ff_store<C>(dv, out + KV * DH + lo, out + KV * DH + hi);
    }
}

#define FF_INSTANTIATE(DH, NW)                                                               \
extern "C" __global__ __launch_bounds__((NW) * WAVE)                                         \
void flash_ft_fwd_dh##DH(const float* __restrict__ X, float* __restrict__ O,                 \
    float* __restrict__ lse, int B, int T, int H, int KV, float scale) {                     \
    ff_fwd<DH, NW>(X, O, lse, B, T, H, KV, scale);                                           \
}                                                                                            \
extern "C" __global__ __launch_bounds__((NW) * WAVE)                                         \
void flash_ft_bwd_row_dh##DH(const float* __restrict__ X, const float* __restrict__ O,       \
    const float* __restrict__ dO, const float* __restrict__ lse, float* __restrict__ rdot,   \
    float* __restrict__ dX, const float* __restrict__ rcos, const float* __restrict__ rsin,  \
    int B, int T, int H, int KV, float scale) {                                              \
    ff_bwd_row<DH, NW>(X, O, dO, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale);             \
}                                                                                            \
extern "C" __global__ __launch_bounds__((NW) * WAVE)                                         \
void flash_ft_bwd_col_dh##DH(const float* __restrict__ X, const float* __restrict__ dO,      \
    const float* __restrict__ lse, const float* __restrict__ rdot, float* __restrict__ dX,   \
    const float* __restrict__ rcos, const float* __restrict__ rsin,                          \
    int B, int T, int H, int KV, float scale) {                                              \
    ff_bwd_col<DH, NW>(X, dO, lse, rdot, dX, rcos, rsin, B, T, H, KV, scale);                \
}

FF_INSTANTIATE(8, 1)
FF_INSTANTIATE(32, 1)
FF_INSTANTIATE(64, 2)
FF_INSTANTIATE(128, 4)
