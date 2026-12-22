// brasa_batch.hip — Whole-batch BRASA training kernels. The number of
// launches of a step does not depend on the batch size B.
//
// Row index n = b * T + t, N = B * T rows.
//
// Per-step values live in a small device block `ctl` (see BB_CTL_*), so the
// launch arguments of a step never change and the step can be replayed as one
// recorded graph. `ctl_tab` holds one row per step of the current window and a
// device counter selects the row.
//
// Input bytes: byte(b, t) = bytes[s0 * stride + b * stride + t], with
// s0 = ctl[BB_CTL_SAMPLE0] (0 when ctl is NULL). stride = T + 1 for windows of
// a corpus that already lives in VRAM, T for packed batches.
//
// Parameters live in one contiguous arena, in BrasaModel::params() order, so
// gradient scaling, clipping and AdamW are single flat passes. The conv front
// is the contiguous run
//   [w0 | b0 | w1 | b1 | w2 | b2 | Wg | bg]
//   w_q [C, C, K_q], b_q [C], Wg [C, 3C] (gate), bg [C].
// conv + gate is linear in the unfolded input, so the two are folded into one
// matrix per step: M [C, L*C] = Wg @ Wall, beff = Wg @ b + bg, where
// Wall [3C, L*C] holds the conv weights lag-major (zero where lag >= K_q).
//
// Deterministic: fixed summation order, no atomics. Grids depend only on the
// problem size, never on the number of compute units.
//
// Storage formats: kernels that feed or follow a matrix product are templates on
// the format of those buffers (half.h: F32, fp16 or bf16; macro BB_FORMATS at
// the end of the file). Their arithmetic is F32 in every format.
#include "common.h"
#include "half.h"

#define BB_INLINE __device__ __forceinline__

#define BB_CTL_WORDS   16
#define BB_CTL_LR      0   // f32 learning rate
#define BB_CTL_CLIP    1   // f32 maximum gradient norm (<= 0: no clipping)
#define BB_CTL_WARMUP  2   // i32 stress warm-up flag
#define BB_CTL_SLOT    3   // i32 step index inside the current window
#define BB_CTL_SAMPLE0 4   // i32 first window of the batch in the corpus

// Loss-scale block (fp16 and bf16 runs; NULL pointer in F32 runs). The scale is
// a power of two, so scaling and unscaling are exact.
#define BB_LS_SCALE 0      // factor on the loss gradient of the current step
#define BB_LS_INV   1      // 1 / scale
#define BB_LS_GOOD  2      // steps without overflow since the last change
#define BB_LS_SKIPS 3      // optimizer steps skipped so far

__device__ __forceinline__ size_t bb_first_byte(const int* ctl, int stride) {
    return ctl ? (size_t)ctl[BB_CTL_SAMPLE0] * stride : 0;
}

struct BbFront {
    int C, K[3], L;
    __device__ __forceinline__ BbFront(int C_, int ks) : C(C_) {
        K[0] = ks & 255; K[1] = (ks >> 8) & 255; K[2] = (ks >> 16) & 255;
        L = max(K[0], max(K[1], K[2]));
    }
    __device__ __forceinline__ size_t w(int q) const {
        size_t o = 0;
        for (int i = 0; i < q; i++) o += (size_t)C * C * K[i] + C;
        return o;
    }
    __device__ __forceinline__ size_t b(int q) const { return w(q) + (size_t)C * C * K[q]; }
    __device__ __forceinline__ size_t gate() const { return w(3); }
    __device__ __forceinline__ size_t gate_bias() const { return gate() + (size_t)3 * C * C; }
};

// ---- Start of a step: every batch-independent preparation in one launch ----
//   ctl = ctl_tab[counter]; counter += 1                     (skipped when ctl_tab is NULL)
//   beff[c]    = bg[c] + sum_{q,co} Wg[c, q*C + co] * b_q[co]          one wave per c
//   tab[v, c]  = sum_k raw[v, k] W[k, c]      for all 256 byte values
//   Wall[q*C + co, j*C + ci] = w_q[co, ci, j] (0 for j >= K_q)
extern "C" __global__ __launch_bounds__(256, 4)
void bb_step_prepare(const int* __restrict__ ctl_tab, int* __restrict__ ctl, int* __restrict__ counter,
                     const float* __restrict__ E, const float* __restrict__ W, float* __restrict__ tab,
                     const float* __restrict__ front, float* __restrict__ Wall, float* __restrict__ beff,
                     int E_dim, int C, int ks) {
    const BbFront f(C, ks);
    if (ctl_tab && blockIdx.x == 0 && threadIdx.x < BB_CTL_WORDS) {
        const int c = *counter;
        ctl[threadIdx.x] = ctl_tab[c * BB_CTL_WORDS + threadIdx.x];
    }
    {
        const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
        const float* Wg = front + f.gate();
        for (int c = blockIdx.x * wpb + threadIdx.x / WAVE; c < C; c += gridDim.x * wpb) {
            float s = 0.f;
            for (int e = lane; e < 3 * C; e += WAVE)
                s += Wg[(size_t)c * 3 * C + e] * front[f.b(e / C) + e % C];
            s = wave_sum_f32(s);
            if (lane == 0) beff[c] = s + front[f.gate_bias() + c];
        }
    }
    const int nt = 256 * C;
    GS_LOOP(i, nt + 3 * C * f.L * C) {
        if (i < nt) {
            int v = i / C, c = i % C;
            float s = 0.f;
            for (int k = 0; k < E_dim; k++) s += E[v * E_dim + k] * W[(size_t)k * C + c];
            for (int j = 0; j < 8; j++)
                if ((v >> j) & 1) s += W[(size_t)(E_dim + j) * C + c];
            tab[i] = s;
        } else {
            int e = i - nt;
            int r = e / (f.L * C), m = e % (f.L * C);
            int q = r / C, co = r % C, j = m / C, ci = m % C;
            Wall[e] = j < f.K[q] ? front[f.w(q) + ((size_t)co * C + ci) * f.K[q] + j] : 0.f;
        }
    }
    if (ctl_tab && blockIdx.x == 0) {
        __syncthreads();
        if (threadIdx.x == 0) *counter += 1;
    }
}

// ---- Embedding + causal unfold ----
// x[b, t, c] = tab[byte(b, t), c] + P[t, c] (P = NULL: no position table);  U[n, j*D + c] = x[b, t - j, c], 0 for t < j.
// Four channels per thread. U is [N, L*D].
template <class S>
BB_INLINE void bb_embed_unfold(const unsigned char* __restrict__ bytes, const int* __restrict__ ctl,
                               const float* __restrict__ tab, const float* __restrict__ P,
                               typename S::T* __restrict__ U, int B, int T, int stride, int D, int L) {
    const unsigned char* in = bytes + bb_first_byte(ctl, stride);
    const int D4 = D / 4;
    const size_t total = (size_t)B * T * L * D4;
    const size_t step = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += step) {
        int c = (int)(i % D4) * 4;
        unsigned int r = (unsigned int)(i / D4);
        int j = (int)(r % L);
        int n = (int)(r / L);
        int b = n / T, t = n % T - j;
        float4 o = {0.f, 0.f, 0.f, 0.f};
        if (t >= 0) {
            float4 e = load_float4(tab + (size_t)in[(size_t)b * stride + t] * D + c);
            o = e;
            if (P) {
                float4 p = load_float4(P + (size_t)t * D + c);
                o = {e.x + p.x, e.y + p.y, e.z + p.z, e.w + p.w};
            }
        }
        S::store4(U + i * 4, o);
    }
}

// ---- RoPE on Q and K of the joint [Q | K | V] buffer, in place, one launch ----
// X [N, LD], LD = (H + 2*KV) * DH; cos/sin [T, DH/2]. One thread per rotated pair.
extern "C" __global__ __launch_bounds__(256, 4)
void bb_rope_qk_f32(float* __restrict__ X, const float* __restrict__ cs, const float* __restrict__ sn,
                    int N, int T, int H, int KV, int DH) {
    const int half = DH / 2, heads = H + KV, ld = (H + 2 * KV) * DH;
    GS_LOOP(i, N * heads * half) {
        int c = i % half, hh = i / half;
        int h = hh % heads, n = hh / heads, t = n % T;
        float* r = X + (size_t)n * ld + h * DH + c;
        float co = cs[(size_t)t * half + c], si = sn[(size_t)t * half + c];
        float x0 = r[0], x1 = r[half];
        r[0]    = x0 * co - x1 * si;
        r[half] = x1 * co + x0 * si;
    }
}

// ---- Same rotation, from the 16-bit output of the Q|K|V product to F32 ----
// The attention kernels read F32; V is only widened.
template <class S>
BB_INLINE void bb_rope_qk_widen(const typename S::T* __restrict__ A, float* __restrict__ X,
                                const float* __restrict__ cs, const float* __restrict__ sn,
                                int N, int T, int H, int KV, int DH) {
    const int half = DH / 2, heads = H + 2 * KV, ld = heads * DH;
    GS_LOOP(i, N * heads * half) {
        int c = i % half, hh = i / half;
        int h = hh % heads, n = hh / heads, t = n % T;
        const size_t o = (size_t)n * ld + h * DH + c;
        float x0 = S::load(A + o), x1 = S::load(A + o + half);
        if (h < H + KV) {
            float co = cs[(size_t)t * half + c], si = sn[(size_t)t * half + c];
            X[o]        = x0 * co - x1 * si;
            X[o + half] = x1 * co + x0 * si;
        } else {
            X[o] = x0;
            X[o + half] = x1;
        }
    }
}

// Neighbouring channels per lane and access in the RMSNorm kernels (D is a multiple
// of 4). CDNA3 needs wide accesses to use its memory bandwidth; on RDNA2 one channel
// is as fast. It sets the order of the sums over a row, hence fixed per target.
#if IARA_HAS_MFMA
#define BB_NORM_VEC 4
typedef v4f32 BbVec;
template <class S> BB_INLINE BbVec bb_load(const typename S::T* p) { float4 v = S::load4(p); return {v.x, v.y, v.z, v.w}; }
template <class S> BB_INLINE void bb_store(typename S::T* p, BbVec v) { S::store4(p, {v.x, v.y, v.z, v.w}); }
BB_INLINE float bb_hsum(BbVec v) { return (v.x + v.y) + (v.z + v.w); }
#else
#define BB_NORM_VEC 1
typedef float BbVec;
template <class S> BB_INLINE BbVec bb_load(const typename S::T* p) { return S::load(p); }
template <class S> BB_INLINE void bb_store(typename S::T* p, BbVec v) { S::store(p, v); }
BB_INLINE float bb_hsum(BbVec v) { return v; }
#endif

// ---- Residual add + RMSNorm, out of place, one wave per row ----
// s = a + res; sum_out = s (if not NULL); y = s * rs * g, rs = rsqrt(mean(s^2) + eps).
// a:   NULL = only res (a stored F32 input in a 16-bit run).
// res: NULL = nothing to add; res_rows = 0 broadcasts one row (a bias), 1 = [rows, D].
template <class S>
BB_INLINE void bb_add_rmsnorm(const typename S::T* __restrict__ a, const float* __restrict__ res, int res_rows,
                              float* __restrict__ sum_out, typename S::T* __restrict__ y,
                              const float* __restrict__ g, float* __restrict__ rstd,
                              int rows, int D, float eps) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wpb = blockDim.x / WAVE;
    for (int r = blockIdx.x * wpb + threadIdx.x / WAVE; r < rows; r += gridDim.x * wpb) {
        const typename S::T* ar = a ? a + (size_t)r * D : nullptr;
        const float* rr = res ? res + (size_t)(res_rows ? r : 0) * D : nullptr;
        float ss = 0.f;
        for (int d = lane * BB_NORM_VEC; d < D; d += WAVE * BB_NORM_VEC) {
            BbVec v = ar ? bb_load<S>(ar + d) : BbVec(0.f);
            if (rr) v += bb_load<StoreF32>(rr + d);
            ss += bb_hsum(v * v);
        }
        ss = wave_sum_f32(ss);
        float rs = rsqrtf(ss / (float)D + eps);
        typename S::T* yr = y + (size_t)r * D;
        for (int d = lane * BB_NORM_VEC; d < D; d += WAVE * BB_NORM_VEC) {
            BbVec v = ar ? bb_load<S>(ar + d) : BbVec(0.f);
            if (rr) v += bb_load<StoreF32>(rr + d);
            if (sum_out) bb_store<StoreF32>(sum_out + (size_t)r * D + d, v);
            bb_store<S>(yr + d, v * rs * bb_load<StoreF32>(g + d));
        }
        if (lane == 0) rstd[r] = rs;
    }
}

// ---- SwiGLU on the joint [gate | up] projection: h = silu(gate) * up ----
template <class S>
BB_INLINE void bb_swiglu(const typename S::T* __restrict__ gu, typename S::T* __restrict__ h, int N, int F) {
    GS_LOOP_VEC4(i, N * F) {
        int n = i / F, c = i % F;
        const typename S::T* r = gu + (size_t)n * 2 * F + c;
        float4 g = S::load4(r), u = S::load4(r + F);
        S::store4(h + i, {g.x / (1.f + expf(-g.x)) * u.x, g.y / (1.f + expf(-g.y)) * u.y,
                             g.z / (1.f + expf(-g.z)) * u.z, g.w / (1.f + expf(-g.w)) * u.w});
    }
}

// ---- SwiGLU backward: d[gate | up] from dh ----
//   d_up = dh * silu(gate);  d_gate = dh * up * s * (1 + gate * (1 - s)), s = sigmoid(gate)
template <class S>
BB_INLINE void bb_swiglu_bwd(const typename S::T* __restrict__ gu, const typename S::T* __restrict__ dh,
                             typename S::T* __restrict__ dgu, int N, int F) {
    GS_LOOP_VEC4(i, N * F) {
        int n = i / F, c = i % F;
        const size_t o = (size_t)n * 2 * F + c;
        float4 g = S::load4(gu + o), u = S::load4(gu + o + F), d = S::load4(dh + i);
        float s0 = 1.f / (1.f + expf(-g.x)), s1 = 1.f / (1.f + expf(-g.y));
        float s2 = 1.f / (1.f + expf(-g.z)), s3 = 1.f / (1.f + expf(-g.w));
        S::store4(dgu + o, {d.x * u.x * s0 * (1.f + g.x * (1.f - s0)),
                               d.y * u.y * s1 * (1.f + g.y * (1.f - s1)),
                               d.z * u.z * s2 * (1.f + g.z * (1.f - s2)),
                               d.w * u.w * s3 * (1.f + g.w * (1.f - s3))});
        S::store4(dgu + o + F, {d.x * g.x * s0, d.y * g.y * s1, d.z * g.z * s2, d.w * g.w * s3});
    }
}

// ---- RMSNorm backward + residual gradient add + gain-gradient partial sums ----
// dx[r] (acc ? += : =) rs * (dy*g - xh * mean(dy*g*xh)), xh = x * rs.
// part[blockIdx.x, d] = sum over this block's CHUNK consecutive rows of dy * xh;
// part_dx (may be NULL) = same partial sums of the UPDATED dx (bias gradient of
// the layer below). Both are added up by bb_partial_reduce_f32.
// One wave per block; the running sums live in LDS, one owner lane each.
// dxh (may be NULL): copy of the updated dx in the format of the next products.
// Launch with 2 * D * 4 bytes of dynamic LDS.
template <class S>
BB_INLINE void bb_rmsnorm_bwd(const typename S::T* __restrict__ dy, const float* __restrict__ x,
                              const float* __restrict__ g, const float* __restrict__ rstd,
                              float* __restrict__ dx, float* __restrict__ part, float* __restrict__ part_dx,
                              typename S::T* __restrict__ dxh, int rows, int D, int chunk, int acc) {
    extern __shared__ float lds[];
    float* sg = lds;
    float* sd = lds + D;
    const int lane = threadIdx.x;
    for (int d = lane; d < D; d += WAVE) { sg[d] = 0.f; sd[d] = 0.f; }
    const int r0 = blockIdx.x * chunk, r1 = min(r0 + chunk, rows);
    for (int r = r0; r < r1; r++) {
        const float* xr = x + (size_t)r * D;
        const typename S::T* dyr = dy + (size_t)r * D;
        const float rs = rstd[r];
        float s2 = 0.f;
        for (int d = lane * BB_NORM_VEC; d < D; d += WAVE * BB_NORM_VEC) {
            const BbVec p = bb_load<S>(dyr + d) * (bb_load<StoreF32>(xr + d) * rs);
            bb_store<StoreF32>(sg + d, bb_load<StoreF32>(sg + d) + p);
            s2 += bb_hsum(p * bb_load<StoreF32>(g + d));
        }
        float m2 = wave_sum_f32(s2) / (float)D;
        float* dxr = dx + (size_t)r * D;
        for (int d = lane * BB_NORM_VEC; d < D; d += WAVE * BB_NORM_VEC) {
            BbVec v = rs * (bb_load<S>(dyr + d) * bb_load<StoreF32>(g + d) - (bb_load<StoreF32>(xr + d) * rs) * m2);
            if (acc) v += bb_load<StoreF32>(dxr + d);
            bb_store<StoreF32>(dxr + d, v);
            if (dxh) bb_store<S>(dxh + (size_t)r * D + d, v);
            if (part_dx) bb_store<StoreF32>(sd + d, bb_load<StoreF32>(sd + d) + v);
        }
    }
    for (int d = lane; d < D; d += WAVE) {
        part[(size_t)blockIdx.x * D + d] = sg[d];
        if (part_dx) part_dx[(size_t)blockIdx.x * D + d] = sd[d];
    }
}

// ---- Same results as bb_rmsnorm_bwd, bit for bit, without LDS ----
// Lane l owns the columns d = (l + i * WAVE) * BB_NORM_VEC, i < BB_REG_N, exactly the
// columns it reads and updates in bb_rmsnorm_bwd, so the running column sums live
// in its registers, and a row is read once. Every sum keeps its order. The LDS of
// bb_rmsnorm_bwd (8 KB per wave at D = 1024) capped a CU at 8 of these waves.
// Needs D <= BB_REG_N * WAVE * BB_NORM_VEC = 32 * WAVE. Launch with no dynamic LDS.
#define BB_REG_N (32 / BB_NORM_VEC)
template <class S>
BB_INLINE void bb_rmsnorm_bwd_reg(const typename S::T* __restrict__ dy, const float* __restrict__ x,
                                  const float* __restrict__ g, const float* __restrict__ rstd,
                                  float* __restrict__ dx, float* __restrict__ part, float* __restrict__ part_dx,
                                  typename S::T* __restrict__ dxh, int rows, int D, int chunk, int acc) {
    const int lane = threadIdx.x;
    BbVec sg[BB_REG_N], sd[BB_REG_N];
#pragma unroll
    for (int i = 0; i < BB_REG_N; i++) { sg[i] = BbVec(0.f); sd[i] = BbVec(0.f); }
    const int r0 = blockIdx.x * chunk, r1 = min(r0 + chunk, rows);
    for (int r = r0; r < r1; r++) {
        const float* xr = x + (size_t)r * D;
        const typename S::T* dyr = dy + (size_t)r * D;
        const float rs = rstd[r];
        BbVec dyv[BB_REG_N], xv[BB_REG_N];
        float s2 = 0.f;
#pragma unroll
        for (int i = 0; i < BB_REG_N; i++) {
            const int d = (lane + i * WAVE) * BB_NORM_VEC;
            if (d < D) {
                dyv[i] = bb_load<S>(dyr + d);
                xv[i] = bb_load<StoreF32>(xr + d);
                const BbVec p = dyv[i] * (xv[i] * rs);
                sg[i] = sg[i] + p;
                s2 += bb_hsum(p * bb_load<StoreF32>(g + d));
            }
        }
        float m2 = wave_sum_f32(s2) / (float)D;
        float* dxr = dx + (size_t)r * D;
#pragma unroll
        for (int i = 0; i < BB_REG_N; i++) {
            const int d = (lane + i * WAVE) * BB_NORM_VEC;
            if (d < D) {
                BbVec v = rs * (dyv[i] * bb_load<StoreF32>(g + d) - (xv[i] * rs) * m2);
                if (acc) v += bb_load<StoreF32>(dxr + d);
                bb_store<StoreF32>(dxr + d, v);
                if (dxh) bb_store<S>(dxh + (size_t)r * D + d, v);
                if (part_dx) sd[i] = sd[i] + v;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < BB_REG_N; i++) {
        const int d = (lane + i * WAVE) * BB_NORM_VEC;
        if (d < D) {
            bb_store<StoreF32>(part + (size_t)blockIdx.x * D + d, sg[i]);
            if (part_dx) bb_store<StoreF32>(part_dx + (size_t)blockIdx.x * D + d, sd[i]);
        }
    }
}

// ---- Add up the partial column sums of every segment in one launch ----
// dst[s][c] (acc ? += : =) sum_{k < nb} part[s, k, c]; the last segment is
// always written (scratch, not a parameter gradient). One wave per (s, c).
extern "C" __global__ __launch_bounds__(256, 4)
void bb_partial_reduce_f32(const float* __restrict__ part, float* const* __restrict__ dst,
                           int S, int nb, int D, int acc) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wpb = blockDim.x / WAVE;
    for (int i = blockIdx.x * wpb + threadIdx.x / WAVE; i < S * D; i += gridDim.x * wpb) {
        int s = i / D, c = i % D;
        const float* p = part + (size_t)s * nb * D + c;
        float v = 0.f;
        for (int k = lane; k < nb; k += WAVE) v += p[(size_t)k * D];
        v = wave_sum_f32(v);
        if (lane == 0) dst[s][c] = (acc && s < S - 1) ? dst[s][c] + v : v;
    }
}

// ---- Cross-entropy forward + backward on byte targets, one wave per row ----
// target = the byte after the input byte when target_shift = 1, or tgt itself.
// loss_rows [N]; dlogits = scale * (p - onehot) (NULL: loss only).
// ls (may be NULL): loss-scale block; its factor multiplies dlogits only.
// Same arithmetic as softmax_ce_f32.
template <class S>
BB_INLINE void bb_ce(const typename S::T* __restrict__ logits, const unsigned char* __restrict__ tgt,
                     const int* __restrict__ ctl, float* __restrict__ loss_rows,
                     typename S::T* __restrict__ dlogits, const float* __restrict__ ls,
                     int N, int T, int stride, int V, float scale) {
    if (ls) scale *= ls[BB_LS_SCALE];
    const unsigned char* tb = tgt + bb_first_byte(ctl, stride);
    const int lane = threadIdx.x & (WAVE - 1);
    const int wpb = blockDim.x / WAVE;
    for (int row = blockIdx.x * wpb + threadIdx.x / WAVE; row < N; row += gridDim.x * wpb) {
        const typename S::T* x = logits + (size_t)row * V;
        const int t = tb[(size_t)(row / T) * stride + row % T];
        float m = -INFINITY;
        for (int c = lane; c < V; c += WAVE) m = fmaxf(m, S::load(x + c));
        m = wave_max_f32(m);
        float s = 0.f;
        for (int c = lane; c < V; c += WAVE) s += expf(S::load(x + c) - m);
        s = wave_sum_f32(s);
        if (lane == (t % WAVE)) loss_rows[row] = (m + logf(s)) - S::load(x + t);
        if (dlogits) {
            typename S::T* dx = dlogits + (size_t)row * V;
            float inv = 1.f / s;
            for (int c = lane; c < V; c += WAVE) {
                float p = expf(S::load(x + c) - m) * inv;
                S::store(dx + c, scale * (p - (c == t ? 1.f : 0.f)));
            }
        }
    }
}

// ---- Weighted loss per sample (evaluation: scored continuations) ----------
//   out[b] = sum_t w[b * T + t] * loss_rows[b * T + t]        one block per sample
// Fixed summation order (deterministic). Used to score answer bytes only.
extern "C" __global__ void bb_weighted_sum_f32(
    const float* __restrict__ loss_rows, const float* __restrict__ w, float* __restrict__ out, int B, int T
) {
    __shared__ float sh[32];
    const int b = blockIdx.x;
    if (b >= B) return;
    const float* l = loss_rows + (size_t)b * T;
    const float* m = w + (size_t)b * T;
    float s = 0.f;
    for (int i = threadIdx.x; i < T; i += blockDim.x) s += m[i] * l[i];
    const float t = block_sum_f32(s, sh);
    if (threadIdx.x == 0) out[b] = t;
}

// ---- Per-sample losses + batched stress weights, one block of 256 threads ----
// 1. loss_sum[b] = sum_t loss_rows[b*T + t] (same partition and order as the
//    per-sample path's reduce_sum_f32).
// 2. Thread 0 walks the B samples IN ORDER with exactly the per-sample
//    arithmetic of stress_sample_weight_f32 / stress_s2_weight_f32.
//
// code = family | mode << 4 | norm << 8 | keep << 12
//   family 0: no stress (w = 1)
//   family 1: stress_sample_weight_f32, mode 0 scale / 1 select / 2 random;
//             p0 = threshold, p1 = min_scale, p2 = max_scale
//   family 2: stress_s2_weight_f32, mode 0 gate / 1 random; p0 = w_lo, p1 = w_hi
//   family 3: cohesion loss on pairs. The batch is [R real windows | their R
//             twins], R = B/2; p0 = lambda, p1 = margin m. With D = NLL summed over
//             the window (nats), the loss of a pair is
//               (1/T) * (D_real + lambda * softplus(m - (D_twin - D_real))),
//             so the weights of the two mean losses are 1 + lambda * g and
//             -lambda * g, g = sigmoid(m - (D_twin - D_real)). g -> 0 once the twin is
//             m nats worse: the twin is not pushed up without bound.
//   norm 0: 1/B, 1: 1/(samples with w > 0), 2: 1/(sum of w)
//   keep 1: do not reset state[0], state[1] (held-out evaluation over many batches)
//
// state: slots of the per-sample kernels, plus
//   [0]  sum over samples of loss_sum * inv_n     [1] contributing samples
//   family 3: [0] and [1] count the real windows only, [6] sum of the gaps
//             D_twin - D_real, [9] sum of g, [10] sum of the twins' mean losses
//   [11] gradient normalisation factor; 0 = no sample trained, skip the optimizer
// mask / ref_nll are [window, B] tables read at row ctl[SLOT]; the 16 state
// floats go to ring[SLOT * 16 ..], which the host reads on logging steps only.
extern "C" __global__ void bb_loss_stress_f32(
    const float* __restrict__ loss_rows, float* __restrict__ loss_sum, float* __restrict__ state,
    float* __restrict__ w_out, const float* __restrict__ mask, const float* __restrict__ ref_nll,
    float* __restrict__ ring, const int* __restrict__ ctl,
    int B, int T, int code, float p0, float p1, float p2, float ema_alpha, float gate_factor
) {
    __shared__ float sh[32];
    if (blockIdx.x != 0) return;
    const float inv_n = 1.0f / (float)T;
    for (int b = 0; b < B; b++) {
        const float* l = loss_rows + (size_t)b * T;
        float s = 0.f;
        for (int i = threadIdx.x; i < T; i += blockDim.x) s += l[i];
        float t = block_sum_f32(s, sh);
        if (threadIdx.x == 0) loss_sum[b] = t;
    }
    if (threadIdx.x != 0) return;

    const int family = code & 15, mode = (code >> 4) & 15, norm = (code >> 8) & 15;
    const int slot = ctl ? ctl[BB_CTL_SLOT] : 0, warmup = ctl ? ctl[BB_CTL_WARMUP] : 0;
    if (!((code >> 12) & 1)) { state[0] = 0.f; state[1] = 0.f; }
    if (family >= 2) { state[6] = 0.f; state[9] = 0.f; state[10] = 0.f; }
    if (family == 3) {
        const int R = B / 2;
        for (int s = 0; s < R; s++) {
            const float real = loss_sum[s], twin = loss_sum[R + s];
            const float gap = twin - real;
            const float g = 1.f / (1.f + expf(gap - p1));
            state[0] += inv_n * real;
            state[6] += gap;
            state[9] += g;
            state[10] += inv_n * twin;
            w_out[s] = 1.f + p0 * g;
            w_out[R + s] = -(p0 * g);
        }
        state[1] = (float)R;
        state[11] = 1.f / (float)R;
        for (int k = 0; k < 16; k++) ring[(size_t)slot * 16 + k] = state[k];
        return;
    }
    for (int s = 0; s < B; s++) {
        const float ls = loss_sum[s];
        state[0] += inv_n * ls;
        float w = 1.f;
        if (family == 1) {
            float loss = ls * inv_n;
            if (mode == 0) {
                w = fminf(fmaxf(loss / p0, p1), p2);
            } else if (mode == 1) {
                if (warmup || state[4] == 0.f) {
                    w = 1.f;
                } else {
                    w = (loss > state[3] * gate_factor) ? 1.f : 0.f;
                }
                if (state[4] == 0.f) {
                    state[3] = loss;
                    state[4] = 1.f;
                } else {
                    state[3] = ema_alpha * loss + (1.f - ema_alpha) * state[3];
                }
            } else {
                w = mask[(size_t)slot * B + s];
            }
            state[2] = w;
            if (w > 0.f) state[1] += 1.f;
        } else if (family == 2) {
            float sig = ls * inv_n - ref_nll[(size_t)slot * B + s];
            int gated;
            if (mode == 0) {
                if (warmup || state[8] == 0.f) {
                    gated = 0;
                    w = 1.f;
                } else {
                    float ema = state[7];
                    float thr = ema + (gate_factor - 1.f) * fabsf(ema);
                    gated = sig > thr ? 1 : 0;
                    w = gated ? p1 : p0;
                }
            } else {
                gated = mask[(size_t)slot * B + s] > 0.f ? 1 : 0;
                w = gated ? p1 : p0;
            }
            state[2] = w;
            if (w > 0.f) state[1] += 1.f;
            if (gated) state[9] += 1.f;
            state[10] += w;
            state[6] += sig;
        } else {
            state[1] += 1.f;
        }
        if (w_out) w_out[s] = w;
    }
    if (family == 2) {
        float m = state[6] / (float)B;
        if (state[8] == 0.f || warmup) {
            state[7] = m;
            state[8] = 1.f;
        } else {
            state[7] = ema_alpha * m + (1.f - ema_alpha) * state[7];
        }
    }
    float den = norm == 0 ? (float)B : (norm == 1 ? state[1] : state[10]);
    state[11] = den > 0.f ? 1.f / den : 0.f;
    if (ring)
        for (int k = 0; k < 16; k++) ring[(size_t)slot * 16 + k] = state[k];
}

// ---- Per-sample backward weight: dlogits[b, :] *= w[b] for the whole batch ----
template <class S>
BB_INLINE void bb_scale_by_sample(typename S::T* __restrict__ d, const float* __restrict__ w, int B, int per_sample) {
    const size_t total = (size_t)B * per_sample;
    const size_t step = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += step)
        S::store(d + i, S::load(d + i) * w[i / per_sample]);
}

// ---- Fold + position gradient + one-hot bytes, three disjoint index ranges ----
//   dx[n, c] = sum_{j < L, t + j < T} dU[n + j, j*D + c]         (embedding gradient)
//   dP[t, c] (acc ? += : =) sum_b dx[b*T + t, c]                  (read from dU)
//   oh[n, v] = (byte(n) == v): turns the byte scatter-add into a GEMM
// Rows t >= T of dP (T < max_seq) are zeroed when acc == 0. max_seq = 0: no dP.
template <class S>
BB_INLINE void bb_fold(const typename S::T* __restrict__ dU, typename S::T* __restrict__ dx, float* __restrict__ dP,
                       typename S::T* __restrict__ oh, const unsigned char* __restrict__ bytes,
                       const int* __restrict__ ctl, int B, int T, int max_seq, int stride, int D, int L, int acc) {
    const int N = B * T;
    const int na = N * D, nb = max_seq * D, nc = N * 256;
    GS_LOOP(i, na + nb + nc) {
        if (i < na) {
            int n = i / D, c = i % D, t = n % T;
            float s = 0.f;
            for (int j = 0; j < L && t + j < T; j++)
                s += S::load(dU + ((size_t)(n + j) * L + j) * D + c);
            S::store(dx + i, s);
        } else if (i < na + nb) {
            int e = i - na, t = e / D, c = e % D;
            float s = 0.f;
            for (int b = 0; b < B && t < T; b++)
                for (int j = 0; j < L && t + j < T; j++)
                    s += S::load(dU + ((size_t)(b * T + t + j) * L + j) * D + c);
            dP[e] = acc ? dP[e] + s : s;
        } else {
            int e = i - na - nb, n = e >> 8, v = e & 255;
            const unsigned char* in = bytes + bb_first_byte(ctl, stride);
            S::store(oh + e, (int)in[(size_t)(n / T) * stride + n % T] == v ? 1.f : 0.f);
        }
    }
}

// ---- End of the backward: unpack the folded front into parameter gradients ----
// Inputs: dWall [3C, L*C] = Wg^T dM, G [256, C] = sum of the embedding gradient
// per byte value, sdx [C] = sum over rows of d(front output).
//   gw_q[co, ci, j] = dWall[q*C + co, j*C + ci]
//   gb_q[co]        = sum_c Wg[c, q*C + co] * sdx[c]
//   gWg[c, e]      += sdx[c] * b[e]     (gWg already holds dM @ Wall^T)
//   gbg[c]          = sdx[c]
//   gW[k, c]        = sum_v raw[v, k] G[v, c]
//   gE[v, k]        = sum_c G[v, c] W[k, c]
// acc != 0 accumulates instead of writing.
extern "C" __global__ __launch_bounds__(256, 4)
void bb_front_finish(const float* __restrict__ front, float* __restrict__ gfront,
                     const float* __restrict__ dWall, const float* __restrict__ sdx,
                     const float* __restrict__ E, const float* __restrict__ W,
                     const float* __restrict__ G, float* __restrict__ gE, float* __restrict__ gW,
                     int E_dim, int C, int ks, int acc) {
    const BbFront f(C, ks);
    const int nconv = (int)f.gate();                 // w0 b0 w1 b1 w2 b2
    const int ng = 3 * C * C + C;                    // Wg bg
    const int nW = (E_dim + 8) * C, nE = 256 * E_dim;
    GS_LOOP(i, nconv + ng + nW + nE) {
        float s = 0.f;
        if (i < nconv) {
            int q = i < (int)f.w(1) ? 0 : (i < (int)f.w(2) ? 1 : 2);
            int e = i - (int)f.w(q), K = f.K[q];
            if (e < C * C * K) {
                int j = e % K, ci = (e / K) % C, co = e / (K * C);
                s = dWall[((size_t)(q * C + co) * f.L + j) * C + ci];
            } else {
                int co = e - C * C * K;
                const float* Wg = front + f.gate() + q * C + co;
                for (int c = 0; c < C; c++) s += Wg[(size_t)c * 3 * C] * sdx[c];
            }
            gfront[i] = acc ? gfront[i] + s : s;
        } else if (i < nconv + ng) {
            int e = i - nconv;
            if (e < 3 * C * C) {
                int c = e / (3 * C), r = e % (3 * C);
                gfront[i] += sdx[c] * front[f.b(r / C) + r % C];
            } else {
                s = sdx[e - 3 * C * C];
                gfront[i] = acc ? gfront[i] + s : s;
            }
        } else if (i < nconv + ng + nW) {
            int e = i - nconv - ng, k = e / C, c = e % C;
            if (k < E_dim) {
                for (int v = 0; v < 256; v++) s += E[v * E_dim + k] * G[(size_t)v * C + c];
            } else {
                for (int v = 0; v < 256; v++)
                    if ((v >> (k - E_dim)) & 1) s += G[(size_t)v * C + c];
            }
            gW[e] = acc ? gW[e] + s : s;
        } else {
            int e = i - nconv - ng - nW, v = e / E_dim, k = e % E_dim;
            for (int c = 0; c < C; c++) s += G[(size_t)v * C + c] * W[(size_t)k * C + c];
            gE[e] = acc ? gE[e] + s : s;
        }
    }
}

// ============================================================================
// Optimizer over the flat parameter arena: three launches for any model.
// ============================================================================

// ---- part[blk] = sum over the block's CHUNK elements of (g * factor)^2 ----
// factor = state[11], the gradient normalisation (the gradient itself is not
// rewritten; AdamW applies the same factor), divided by the loss scale if ls is given.
extern "C" __global__ __launch_bounds__(256, 4)
void bb_flat_sumsq(const float* __restrict__ g, const float* __restrict__ state,
                   const float* __restrict__ ls, float* __restrict__ part, int n, int chunk) {
    __shared__ float sh[32];
    const float a = ls ? state[11] * ls[BB_LS_INV] : state[11];
    const int i0 = blockIdx.x * chunk, i1 = min(i0 + chunk, n);
    float ss = 0.f;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        float v = g[i] * a;
        ss += v * v;
    }
    ss = block_sum_f32(ss, sh);
    if (threadIdx.x == 0) part[blockIdx.x] = ss;
}

// ---- Gradient norm, clip scale, Adam step counter and bias corrections ----
// opt = [norm, clip scale, factor, step_size, sqrt(bc2), decay, active, loss scale in factor].
// A step in which no sample trained (factor 0) does not advance Adam.
//
// With a loss-scale block, a gradient norm that is not finite means that a
// 16-bit value overflowed: the step changes neither weights, moments nor the
// Adam counter, and the scale is halved (not below 1). After `grow_every` steps
// without overflow it doubles, up to `max_scale`. ring[13], ring[14]: scale used
// by this step, steps skipped so far.
extern "C" __global__ __launch_bounds__(256, 4)
void bb_opt_prepare(const float* __restrict__ part, const float* __restrict__ state,
                    const int* __restrict__ ctl, float* __restrict__ step, float* __restrict__ opt,
                    float* __restrict__ ring, float* __restrict__ ls, int np, float b1, float b2, float wd,
                    int grow_every, float max_scale) {
    __shared__ float sh[32];
    if (blockIdx.x != 0) return;
    float s = 0.f;
    for (int i = threadIdx.x; i < np; i += blockDim.x) s += part[i];
    s = block_sum_f32(s, sh);
    if (threadIdx.x != 0) return;
    const float* fctl = (const float*)ctl;
    const float lr = fctl[BB_CTL_LR], clip = fctl[BB_CTL_CLIP];
    const float factor = ls ? state[11] * ls[BB_LS_INV] : state[11];
    int active = factor != 0.f;
    opt[7] = ls ? ls[BB_LS_SCALE] : 1.f;
    if (ls) {
        const float used = ls[BB_LS_SCALE];
        float next = used;
        if (active && !isfinite(s)) {
            active = 0;
            next = fmaxf(used * 0.5f, 1.f);
            ls[BB_LS_GOOD] = 0.f;
            ls[BB_LS_SKIPS] += 1.f;
        } else if (active) {
            ls[BB_LS_GOOD] += 1.f;
            if (grow_every > 0 && ls[BB_LS_GOOD] >= (float)grow_every) {
                next = fminf(used * 2.f, max_scale);
                ls[BB_LS_GOOD] = 0.f;
            }
        }
        ls[BB_LS_SCALE] = next;
        ls[BB_LS_INV] = 1.f / next;
        if (ring) {
            float* r = ring + (size_t)ctl[BB_CTL_SLOT] * 16;
            r[13] = used;
            r[14] = ls[BB_LS_SKIPS];
        }
    }
    if (active) step[0] += 1.f;
    const float t = step[0];
    const float nrm = sqrtf(s);
    opt[0] = nrm;
    opt[1] = (clip > 0.f && nrm > clip) ? clip / (nrm + 1e-6f) : 1.f;
    opt[2] = factor;
    opt[3] = lr / (1.f - powf(b1, t));
    opt[4] = sqrtf(1.f - powf(b2, t));
    opt[5] = 1.f - lr * wd;
    opt[6] = active ? 1.f : 0.f;
    if (ring) ring[(size_t)ctl[BB_CTL_SLOT] * 16 + 12] = nrm;
}

// ---- AdamW over the arena: same arithmetic as adam_step_f32 applied to the
// normalised, clipped gradient ((g * factor) * clip) ----
extern "C" __global__ __launch_bounds__(256, 4)
void bb_flat_adamw(float* __restrict__ p, const float* __restrict__ g,
                   float* __restrict__ m, float* __restrict__ v,
                   const float* __restrict__ opt, int n, float b1, float b2, float eps) {
    if (opt[6] == 0.f) return;
    const float clip = opt[1], factor = opt[2], step_size = opt[3], sbc2 = opt[4], decay = opt[5];
    GS_LOOP(i, n) {
        float gi = g[i] * factor;
        gi = gi * clip;
        float mi = b1 * m[i] + (1.f - b1) * gi;
        float vi = b2 * v[i] + (1.f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        p[i] = p[i] * decay - step_size * mi / (sqrtf(vi) / sbc2 + eps);
    }
}

// ---- One AdamW element for the opt-in kernels (bb_flat_adamw4, bb_flat_adamw1) ----
// The arithmetic of bb_flat_adamw with every rounding spelled out and contraction off,
// so the two opt-in kernels compute the same bits by construction on any compiler:
//   m' = fma(b1, m, (1 - b1) * gi),  v' = fma(b2, v, gi * ((1 - b2) * gi)),
//   p' = fma(decay, p, -(step_size * m' / (sqrt(v') / sbc2 + eps)))  (IEEE division and sqrt).
// bb_flat_adamw (the default) is left as origin/main wrote it, contraction to the
// compiler. Whether it equals this helper depends on the compiler: on gfx1030 with
// ROCm 7.2.1 its ISA computes exactly these roundings (the code differs only by an
// exact negation); on gfx942 with ROCm 7.2.1 it does not fuse the v and p updates,
// so there the opt-in kernels differ from the default in the last bit.
BB_INLINE void bb_adamw_one(float& p, float g, float& m, float& v, float factor, float clip, float b1, float b2,
                            float step_size, float sbc2, float decay, float eps) {
#pragma clang fp contract(off)
    const float gi = (g * factor) * clip;
    const float mi = __builtin_fmaf(b1, m, (1.f - b1) * gi);
    const float vi = __builtin_fmaf(b2, v, gi * ((1.f - b2) * gi));
    m = mi;
    v = vi;
    p = __builtin_fmaf(decay, p, -((step_size * mi) / (sqrtf(vi) / sbc2 + eps)));
}

// ---- Opt-in scalar AdamW (see bb_adamw_one): segments that do not start on a
// multiple of 4 when the opt-in kernels are on, so one step never mixes roundings ----
extern "C" __global__ __launch_bounds__(256, 4)
void bb_flat_adamw1(float* __restrict__ p, const float* __restrict__ g,
                    float* __restrict__ m, float* __restrict__ v,
                    const float* __restrict__ opt, int n, float b1, float b2, float eps) {
    if (opt[6] == 0.f) return;
    const float clip = opt[1], factor = opt[2], step_size = opt[3], sbc2 = opt[4], decay = opt[5];
    GS_LOOP(i, n) {
        bb_adamw_one(p[i], g[i], m[i], v[i], factor, clip, b1, b2, step_size, sbc2, decay, eps);
    }
}

// ---- bb_flat_adamw with 16-byte accesses: the same helper per element ----
// One element at a time the step reads p, g, m, v and writes p, m, v with 4-byte
// accesses (about 240 GB/s on an RX 6750 XT at 177 M parameters); here four
// neighbours go together. p, g, m, v must be 16-byte aligned; the last n % 4
// elements take the helper one at a time. Opt-in (BrasaModel::fast_train_kernels).
extern "C" __global__ __launch_bounds__(256, 4)
void bb_flat_adamw4(float* __restrict__ p, const float* __restrict__ g,
                    float* __restrict__ m, float* __restrict__ v,
                    const float* __restrict__ opt, int n, float b1, float b2, float eps) {
    if (opt[6] == 0.f) return;
    const float clip = opt[1], factor = opt[2], step_size = opt[3], sbc2 = opt[4], decay = opt[5];
    const int n4 = n / 4;
    GS_LOOP(i, n4) {
        float4 pp = load_float4(p + (size_t)i * 4), gg = load_float4(g + (size_t)i * 4);
        float4 mm = load_float4(m + (size_t)i * 4), vv = load_float4(v + (size_t)i * 4);
        bb_adamw_one(pp.x, gg.x, mm.x, vv.x, factor, clip, b1, b2, step_size, sbc2, decay, eps);
        bb_adamw_one(pp.y, gg.y, mm.y, vv.y, factor, clip, b1, b2, step_size, sbc2, decay, eps);
        bb_adamw_one(pp.z, gg.z, mm.z, vv.z, factor, clip, b1, b2, step_size, sbc2, decay, eps);
        bb_adamw_one(pp.w, gg.w, mm.w, vv.w, factor, clip, b1, b2, step_size, sbc2, decay, eps);
        store_float4(m + (size_t)i * 4, mm);
        store_float4(v + (size_t)i * 4, vv);
        store_float4(p + (size_t)i * 4, pp);
    }
    GS_LOOP(j, n - n4 * 4) {
        const int i = n4 * 4 + j;
        bb_adamw_one(p[i], g[i], m[i], v[i], factor, clip, b1, b2, step_size, sbc2, decay, eps);
    }
}

// ---- Add up the partial weight gradients of the concurrent GEMM parts ----
// Every product with p > 1 parts wrote p partial matrices one after another.
// tab[blk] = one chunk of one product: out[i] (acc ? += : =) sum_{q<p} src[q * stride + i],
// q in increasing order. One block per chunk. src holds the format of the
// products, out is F32. At most `limit` parts are added (a batch outside the
// plan runs every product as one part).
struct BbSumChunk { const void* src; float* out; int stride, len, parts, acc; };

template <class S>
BB_INLINE void bb_sum_parts(const BbSumChunk* __restrict__ tab, int limit, int accumulate) {
    const BbSumChunk ck = tab[blockIdx.x];
    const typename S::T* src = (const typename S::T*)ck.src;
    const int len4 = ck.len / 4, parts = min(ck.parts, limit);
    const int acc = accumulate && ck.acc;
    for (int i = threadIdx.x; i < len4; i += blockDim.x) {
        float4 s = S::load4(src + (size_t)i * 4);
        for (int q = 1; q < parts; q++) {
            float4 v = S::load4(src + (size_t)q * ck.stride + (size_t)i * 4);
            s = {s.x + v.x, s.y + v.y, s.z + v.z, s.w + v.w};
        }
        if (acc) {
            float4 o = load_float4(ck.out + (size_t)i * 4);
            s = {s.x + o.x, s.y + o.y, s.z + o.z, s.w + o.w};
        }
        store_float4(ck.out + (size_t)i * 4, s);
    }
}

// ---- Kernels per storage format ----
#define BB_KERNEL extern "C" __global__ __launch_bounds__(256, 4)
#define BB_FORMATS(X, S)                                                                           \
BB_KERNEL void bb_embed_unfold_##X(const unsigned char* __restrict__ bytes, const int* __restrict__ ctl, \
        const float* __restrict__ tab, const float* __restrict__ P, S::T* __restrict__ U,          \
        int B, int T, int stride, int D, int L) {                                                  \
    bb_embed_unfold<S>(bytes, ctl, tab, P, U, B, T, stride, D, L);                                 \
}                                                                                                  \
BB_KERNEL void bb_add_rmsnorm_##X(const S::T* __restrict__ a, const float* __restrict__ res, int res_rows, \
        float* __restrict__ sum_out, S::T* __restrict__ y, const float* __restrict__ g,            \
        float* __restrict__ rstd, int rows, int D, float eps) {                                    \
    bb_add_rmsnorm<S>(a, res, res_rows, sum_out, y, g, rstd, rows, D, eps);                        \
}                                                                                                  \
BB_KERNEL void bb_swiglu_##X(const S::T* __restrict__ gu, S::T* __restrict__ h, int N, int F) {    \
    bb_swiglu<S>(gu, h, N, F);                                                                     \
}                                                                                                  \
BB_KERNEL void bb_swiglu_bwd_##X(const S::T* __restrict__ gu, const S::T* __restrict__ dh,         \
        S::T* __restrict__ dgu, int N, int F) {                                                    \
    bb_swiglu_bwd<S>(gu, dh, dgu, N, F);                                                           \
}                                                                                                  \
extern "C" __global__ __launch_bounds__(WAVE)                                                      \
void bb_rmsnorm_bwd_##X(const S::T* __restrict__ dy, const float* __restrict__ x,                  \
        const float* __restrict__ g, const float* __restrict__ rstd, float* __restrict__ dx,       \
        float* __restrict__ part, float* __restrict__ part_dx, S::T* __restrict__ dxh,             \
        int rows, int D, int chunk, int acc) {                                                     \
    bb_rmsnorm_bwd<S>(dy, x, g, rstd, dx, part, part_dx, dxh, rows, D, chunk, acc);                \
}                                                                                                  \
extern "C" __global__ __launch_bounds__(WAVE)                                                      \
void bb_rmsnorm_bwd_reg_##X(const S::T* __restrict__ dy, const float* __restrict__ x,              \
        const float* __restrict__ g, const float* __restrict__ rstd, float* __restrict__ dx,       \
        float* __restrict__ part, float* __restrict__ part_dx, S::T* __restrict__ dxh,             \
        int rows, int D, int chunk, int acc) {                                                     \
    bb_rmsnorm_bwd_reg<S>(dy, x, g, rstd, dx, part, part_dx, dxh, rows, D, chunk, acc);            \
}                                                                                                  \
BB_KERNEL void bb_ce_##X(const S::T* __restrict__ logits, const unsigned char* __restrict__ tgt,   \
        const int* __restrict__ ctl, float* __restrict__ loss_rows, S::T* __restrict__ dlogits,    \
        const float* __restrict__ ls, int N, int T, int stride, int V, float scale) {              \
    bb_ce<S>(logits, tgt, ctl, loss_rows, dlogits, ls, N, T, stride, V, scale);                    \
}                                                                                                  \
BB_KERNEL void bb_scale_by_sample_##X(S::T* __restrict__ d, const float* __restrict__ w, int B, int per_sample) { \
    bb_scale_by_sample<S>(d, w, B, per_sample);                                                    \
}                                                                                                  \
BB_KERNEL void bb_fold_##X(const S::T* __restrict__ dU, S::T* __restrict__ dx, float* __restrict__ dP, \
        S::T* __restrict__ oh, const unsigned char* __restrict__ bytes, const int* __restrict__ ctl, \
        int B, int T, int max_seq, int stride, int D, int L, int acc) {                            \
    bb_fold<S>(dU, dx, dP, oh, bytes, ctl, B, T, max_seq, stride, D, L, acc);                      \
}                                                                                                  \
BB_KERNEL void bb_sum_parts_##X(const BbSumChunk* __restrict__ tab, int limit, int accumulate) {   \
    bb_sum_parts<S>(tab, limit, accumulate);                                                       \
}

// Conversions that the F32 step does not need.
#define BB_HALF_FORMATS(X, S)                                                                      \
BB_KERNEL void bb_rope_qk_##X(const S::T* __restrict__ A, float* __restrict__ O, const float* __restrict__ cs, \
        const float* __restrict__ sn, int N, int T, int H, int KV, int DH) {                       \
    bb_rope_qk_widen<S>(A, O, cs, sn, N, T, H, KV, DH);                                            \
}                                                                                                  \
BB_KERNEL void bb_narrow_##X(const float* __restrict__ x, S::T* __restrict__ y, int n) {           \
    GS_LOOP_VEC4(i, n) S::store4(y + i, load_float4(x + i));                                       \
}                                                                                                  \
BB_KERNEL void bb_widen_##X(const S::T* __restrict__ x, float* __restrict__ y, int n) {            \
    GS_LOOP_VEC4(i, n) store_float4(y + i, S::load4(x + i));                                       \
}

BB_FORMATS(f32, StoreF32)
BB_FORMATS(f16, StoreF16)
BB_FORMATS(bf16, StoreBf16)
BB_HALF_FORMATS(f16, StoreF16)
BB_HALF_FORMATS(bf16, StoreBf16)
