// brasa_decode.hip — One new byte per sequence, from cached state (cache.rs).
//
// Every buffer holds one row per sequence (slot) b < NB; what earlier rows left
// behind lives in the key/value tables, the liquid states and the running sums.
// The arithmetic is that of the whole-window kernels (brasa_batch.hip,
// flash_train.hip, liquid.hip, brasa_arch.hip), restricted to the last row, F32.
//
// The host describes the step in `ctl`, BD_SEQ ints per slot. A slot whose level
// is off is left untouched by every kernel of that level: a word block runs only
// for the slots whose word closed with this byte.
//
// Deterministic: fixed order, no atomics; grids depend on the problem size only.
#include "common.h"

#define BD_INLINE __device__ __forceinline__
#define BD_KERNEL extern "C" __global__ __launch_bounds__(256, 4)

#define BD_SEQ   32
#define BD_ROW   0    // [3] row written on level 0, 1, 2
#define BD_ON    3    // [3] 1 = the level has a new row
#define BD_OPEN  6    // [2] rows of level 0, 1 in their open block, the new one included
#define BD_FIRST 8    // first byte row that the new one attends to
//               12      [2] copy candidates, 4 x u16 (read by cp_mix of brasa_arch.hip)
#define BD_BYTES 16   // [16] the last bytes, newest first, -1 = before the window

BD_INLINE const int* bd_slot(const int* ctl, int b) { return ctl + b * BD_SEQ; }
BD_INLINE float bd_sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
BD_INLINE float4 bd_add4(float4 a, float4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
BD_INLINE float4 bd_axpy4(float4 a, float f, float4 b) { return {a.x + f * b.x, a.y + f * b.y, a.z + f * b.z, a.w + f * b.w}; }
BD_INLINE float bd_dot4(float4 a, float4 b) { return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w); }

// ---- Conv front: x[b] = beff + sum_j F[j, byte(t - j)] + G[t] ----
// F[j, v] = M_j tab[v]: what byte value v contributes at lag j (the folded front
// is linear in the embedding). G[t] = the same for the position table, or NULL.
BD_KERNEL void bd_front(const int* __restrict__ ctl, const float* __restrict__ beff, const float* __restrict__ F,
                        const float* __restrict__ G, float* __restrict__ x, int NB, int D, int L) {
    GS_LOOP_VEC4(i, NB * D) {
        const int b = i / D, c = i % D;
        const int* s = bd_slot(ctl, b);
        if (!s[BD_ON]) continue;
        float4 v = load_float4(beff + c);
        for (int j = 0; j < L; j++) {
            const int y = s[BD_BYTES + j];
            if (y >= 0) v = bd_add4(v, load_float4(F + (size_t)(j * 256 + y) * D + c));
        }
        if (G) v = bd_add4(v, load_float4(G + (size_t)s[BD_ROW] * D + c));
        store_float4(x + i, v);
    }
}

// ---- Residual add + RMSNorm: x += a (a may be NULL), y = x * rs * g. One block per slot ----
// one_first: y[0] = 1, the constant input of a liquid layer.
// sum (may be NULL): running sum of y over the open block of this level; when the
// block closes, its mean becomes the residual row of the level above.
BD_KERNEL void bd_norm(const int* __restrict__ ctl, int level, const float* __restrict__ a, float* __restrict__ x,
                       float* __restrict__ y, const float* __restrict__ g, int one_first,
                       float* __restrict__ sum, float* __restrict__ above, int NB, int D, float eps) {
    __shared__ float sh[32];
    const int b = blockIdx.x;
    if (b >= NB) return;
    const int* s = bd_slot(ctl, b);
    if (!s[BD_ON + level]) return;
    const size_t o = (size_t)b * D;
    float ss = 0.f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float v = x[o + c];
        if (a) { v += a[o + c]; x[o + c] = v; }
        ss += v * v;
    }
    const float rs = rsqrtf(block_sum_f32(ss, sh) / (float)D + eps);
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float v = x[o + c] * rs * g[c];
        if (one_first && c == 0) v = 1.f;
        y[o + c] = v;
        if (sum) {
            const int open = s[BD_OPEN + level];
            if (open > 1) v += sum[o + c];
            sum[o + c] = v;
            if (s[BD_ON + level + 1]) above[o + c] = v / (float)open;
        }
    }
}

// ---- y[b] (add ? += : =) W x[b], W [M, K], K a multiple of 4. One wave per row ----
// The slots share every read of W. GLU: W = [gate | up], y = silu(gate) * up, M outputs.
//
// The loads of BD_AHEAD steps are issued before the first is used: with one load in
// flight per wave a product reads 130 to 230 GB/s on an RX 6750 XT, with eight 280 to
// 350 (the card gives 420); four and twelve are slower. x in LDS instead of the
// cache gains nothing, and neither does fetching both rows of a GLU together.
#define BD_AHEAD 8
template <int U, int NB>
BD_INLINE void bd_row_part(const float* __restrict__ w, const float* __restrict__ x, int K, int& k, float (&p)[NB]) {
    for (; k + (U - 1) * WAVE * 4 < K; k += U * WAVE * 4) {
        float4 a[U];
#pragma unroll
        for (int j = 0; j < U; j++) a[j] = load_float4(w + k + j * WAVE * 4);
#pragma unroll
        for (int b = 0; b < NB; b++) {
            float4 v[U];
#pragma unroll
            for (int j = 0; j < U; j++) v[j] = load_float4(x + (size_t)b * K + k + j * WAVE * 4);
#pragma unroll
            for (int j = 0; j < U; j++) p[b] += bd_dot4(a[j], v[j]);
        }
    }
}

// p[b] = dot(w, x[b]) in every lane.
template <int NB>
BD_INLINE void bd_row(const float* __restrict__ w, const float* __restrict__ x, int K, float (&p)[NB]) {
    int k = (threadIdx.x & (WAVE - 1)) * 4;
#pragma unroll
    for (int b = 0; b < NB; b++) p[b] = 0.f;
    bd_row_part<BD_AHEAD>(w, x, K, k, p);
    bd_row_part<2>(w, x, K, k, p);
    bd_row_part<1>(w, x, K, k, p);
#pragma unroll
    for (int b = 0; b < NB; b++) p[b] = wave_sum_f32(p[b]);
}

template <int NB, bool GLU>
BD_INLINE void bd_gemv(const int* __restrict__ ctl, int level, const float* __restrict__ x, const float* __restrict__ W,
                       float* __restrict__ y, int M, int K, int add) {
    const int wpb = blockDim.x / WAVE;
    for (int m = blockIdx.x * wpb + threadIdx.x / WAVE; m < M; m += gridDim.x * wpb) {
        float r[NB], u[NB];
        bd_row(W + (size_t)m * K, x, K, r);
        if (GLU) bd_row(W + (size_t)(m + M) * K, x, K, u);
        if ((threadIdx.x & (WAVE - 1)) != 0) continue;
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (!bd_slot(ctl, b)[BD_ON + level]) continue;
            const float v = GLU ? r[b] / (1.f + __expf(-r[b])) * u[b] : r[b];
            float* o = y + (size_t)b * M + m;
            *o = add ? *o + v : v;
        }
    }
}
#define BD_GEMV(NB)                                                                                              \
BD_KERNEL void bd_gemv_##NB(const int* __restrict__ ctl, int level, const float* __restrict__ x,                 \
        const float* __restrict__ W, float* __restrict__ y, int M, int K, int add) {                             \
    bd_gemv<NB, false>(ctl, level, x, W, y, M, K, add);                                                          \
}                                                                                                                \
BD_KERNEL void bd_glu_##NB(const int* __restrict__ ctl, int level, const float* __restrict__ x,                  \
        const float* __restrict__ W, float* __restrict__ y, int M, int K, int add) {                             \
    bd_gemv<NB, true>(ctl, level, x, W, y, M, K, add);                                                           \
}
BD_GEMV(1)
BD_GEMV(4)
BD_GEMV(8)

// ---- Attention of the new row over the cached ones. One block per slot and head ----
// X [NB, (H + 2 KV) DH] = [q | k | v], not rotated. Kc, Vc [NB, KV, R, DH]: keys
// (rotated) and values of every row; the new row is added to them here.
// Launch with R * 4 bytes of dynamic LDS.
struct BdAttnLds { float q[64], k[64], sh[32]; float4 part[256]; };

template <int DH>
BD_INLINE void bd_attn_head(const int* __restrict__ s, int level, int b, int h, const float* __restrict__ X, float* __restrict__ Kc,
                            float* __restrict__ Vc, float* __restrict__ O, const float* __restrict__ cs, const float* __restrict__ sn,
                            int H, int KV, int R, float scale, float* __restrict__ p, BdAttnLds& m) {
    const int half = DH / 2, n4 = DH / 4, tid = threadIdx.x;
    const int t = s[BD_ROW + level], first = level == 0 ? s[BD_FIRST] : 0;
    const int per = H / KV, hk = h / per;
    const float* row = X + (size_t)b * (H + 2 * KV) * DH;
    const float *xq = row + h * DH, *xk = row + (H + hk) * DH, *xv = row + (H + KV + hk) * DH;
    const size_t head = (size_t)(b * KV + hk) * R * DH;
    float *K = Kc + head, *V = Vc + head;
    // The heads that share k and v all rotate k; one of them stores the row.
    if (tid < half) {
        const float co = cs[(size_t)t * half + tid], si = sn[(size_t)t * half + tid];
        m.q[tid]        = (xq[tid] * co - xq[tid + half] * si) * scale;
        m.q[tid + half] = (xq[tid + half] * co + xq[tid] * si) * scale;
        const float k0 = xk[tid] * co - xk[tid + half] * si, k1 = xk[tid + half] * co + xk[tid] * si;
        m.k[tid] = k0;
        m.k[tid + half] = k1;
        if (h % per == 0) {
            K[(size_t)t * DH + tid] = k0;
            K[(size_t)t * DH + tid + half] = k1;
            V[(size_t)t * DH + tid] = xv[tid];
            V[(size_t)t * DH + tid + half] = xv[tid + half];
        }
    }
    __syncthreads();
    float4 q[n4];
#pragma unroll
    for (int c = 0; c < n4; c++) q[c] = load_float4(m.q + c * 4);
    float top = -INFINITY;
    for (int j = first + tid; j <= t; j += blockDim.x) {
        float4 r[n4];
        float d = 0.f;
        if (j == t) {
#pragma unroll
            for (int c = 0; c < n4; c++) r[c] = load_float4(m.k + c * 4);
        } else {
#pragma unroll
            for (int c = 0; c < n4; c++) r[c] = load_float4(K + (size_t)j * DH + c * 4);
        }
#pragma unroll
        for (int c = 0; c < n4; c++) d += bd_dot4(q[c], r[c]);
        p[j - first] = d;
        top = fmaxf(top, d);
    }
    top = block_max_f32(top, m.sh);
    float l = 0.f;
    for (int j = first + tid; j <= t; j += blockDim.x) {
        const float e = __expf(p[j - first] - top);
        p[j - first] = e;
        l += e;
    }
    l = block_sum_f32(l, m.sh);
    // Thread = (four channels, every `lines`-th row); the new row comes last.
    const int c4 = tid % n4, lines = 256 / n4;
    float4 o = {0.f, 0.f, 0.f, 0.f};
    const float* v = V + c4 * 4;
    int j = first + tid / n4;
    for (; j + 3 * lines < t; j += 4 * lines) {
        float4 r[4];
#pragma unroll
        for (int i = 0; i < 4; i++) r[i] = load_float4(v + (size_t)(j + i * lines) * DH);
#pragma unroll
        for (int i = 0; i < 4; i++) o = bd_axpy4(o, p[j + i * lines - first], r[i]);
    }
    for (; j <= t; j += lines) o = bd_axpy4(o, p[j - first], load_float4(j == t ? xv + c4 * 4 : v + (size_t)j * DH));
    m.part[tid] = o;
    __syncthreads();
    if (tid < n4) {
        float4 r = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < lines; i++) r = bd_axpy4(r, 1.f / l, m.part[i * n4 + tid]);
        store_float4(O + ((size_t)b * H + h) * DH + tid * 4, r);
    }
}

BD_KERNEL void bd_attn(const int* __restrict__ ctl, int level, const float* __restrict__ X, float* __restrict__ Kc,
                       float* __restrict__ Vc, float* __restrict__ O, const float* __restrict__ cs, const float* __restrict__ sn,
                       int NB, int H, int KV, int DH, int R, float scale) {
    extern __shared__ float p[];
    __shared__ BdAttnLds m;
    const int b = blockIdx.x / H, h = blockIdx.x % H;
    if (b >= NB) return;
    const int* s = bd_slot(ctl, b);
    if (!s[BD_ON + level]) return;
    // The head widths of flash_train.hip.
    switch (DH) {
        case 8:  bd_attn_head<8>(s, level, b, h, X, Kc, Vc, O, cs, sn, H, KV, R, scale, p, m); break;
        case 16: bd_attn_head<16>(s, level, b, h, X, Kc, Vc, O, cs, sn, H, KV, R, scale, p, m); break;
        case 32: bd_attn_head<32>(s, level, b, h, X, Kc, Vc, O, cs, sn, H, KV, R, scale, p, m); break;
        case 64: bd_attn_head<64>(s, level, b, h, X, Kc, Vc, O, cs, sn, H, KV, R, scale, p, m); break;
    }
}

// ---- Liquid layer: h = (1 - a) h + a z, y = h silu(g), x = [z | g | l] ----
// par: a = sigmoid(l + bias); otherwise sigmoid(bias) with a bias, sigmoid(l) without.
BD_KERNEL void bd_liquid(const int* __restrict__ ctl, int level, const float* __restrict__ x, const float* __restrict__ bias,
                         int par, float* __restrict__ h, float* __restrict__ y, int NB, int S) {
    GS_LOOP(i, NB * S) {
        const int b = i / S, s = i % S;
        if (!bd_slot(ctl, b)[BD_ON + level]) continue;
        const float* r = x + (size_t)b * 3 * S + s;
        const float a = bd_sigmoid(par ? r[2 * S] + bias[s] : (bias ? bias[s] : r[2 * S]));
        const float v = (1.f - a) * h[i] + a * r[0], g = r[S];
        h[i] = v;
        y[i] = v * g * bd_sigmoid(g);
    }
}

// ---- After a whole-window pass: rows of keys and values of one sequence into slot b ----
// X [rows, (H + 2 KV) DH] = [q | k | v], k already rotated.
BD_KERNEL void bd_keep_kv(const float* __restrict__ X, float* __restrict__ Kc, float* __restrict__ Vc,
                          int b, int rows, int R, int H, int KV, int DH) {
    GS_LOOP_VEC4(i, rows * 2 * KV * DH) {
        const int c = i % DH, e = i / DH, hk = e % (2 * KV), r = e / (2 * KV);
        const float4 v = load_float4(X + ((size_t)r * (H + 2 * KV) + H + hk) * DH + c);
        store_float4((hk < KV ? Kc : Vc) + ((size_t)(b * KV + hk % KV) * R + r) * DH + c, v);
    }
}

// ---- Same for the open block: sum of the normalised rows [r0, r1) ----
BD_KERNEL void bd_keep_sum(const float* __restrict__ x, const float* __restrict__ rstd, const float* __restrict__ g,
                           float* __restrict__ sum, int r0, int r1, int D) {
    GS_LOOP(c, D) {
        float v = 0.f;
        for (int r = r0; r < r1; r++) v += x[(size_t)r * D + c] * rstd[r] * g[c];
        sum[c] = v;
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Faster variants of the step (cache.rs chooses them; the kernels above stay the
// reference the tests compare against).
// ════════════════════════════════════════════════════════════════════════════

// ---- 16-bit weight copies: out[i] = fp16(in[i]), rounded to nearest even ----
// Run once per text (`start`), never per byte.
BD_KERNEL void bd_to_half(const float* __restrict__ in, _Float16* __restrict__ out, int n) {
    GS_LOOP(i, n) out[i] = (_Float16)in[i];
}

// ---- y[b] (add ? += : =) W x[b] with W in fp16 [M, K], K a multiple of 8 ----
// Same structure as bd_gemv: one wave per output row, the slots share every read
// of W. A lane reads 8 weights (16 bytes) per access; x stays F32 and every sum
// is F32, in the same lane order for every row. Half the weight traffic of the
// F32 product, which is what a step of generation is bound by.
typedef _Float16 __attribute__((ext_vector_type(8))) BdHalf8;

template <int U, int NB>
BD_INLINE void bd_hrow_part(const _Float16* __restrict__ w, const float* __restrict__ x, int K, int& k, float (&p)[NB]) {
    for (; k + (U - 1) * WAVE * 8 < K; k += U * WAVE * 8) {
        BdHalf8 a[U];
#pragma unroll
        for (int j = 0; j < U; j++) a[j] = *reinterpret_cast<const BdHalf8*>(w + k + j * WAVE * 8);
#pragma unroll
        for (int b = 0; b < NB; b++) {
            const float* xb = x + (size_t)b * K + k;
#pragma unroll
            for (int j = 0; j < U; j++) {
                const float4 v0 = load_float4(xb + j * WAVE * 8), v1 = load_float4(xb + j * WAVE * 8 + 4);
                p[b] += ((float)a[j][0] * v0.x + (float)a[j][1] * v0.y) + ((float)a[j][2] * v0.z + (float)a[j][3] * v0.w)
                      + (((float)a[j][4] * v1.x + (float)a[j][5] * v1.y) + ((float)a[j][6] * v1.z + (float)a[j][7] * v1.w));
            }
        }
    }
}

template <int NB>
BD_INLINE void bd_hrow(const _Float16* __restrict__ w, const float* __restrict__ x, int K, float (&p)[NB]) {
    int k = (threadIdx.x & (WAVE - 1)) * 8;
#pragma unroll
    for (int b = 0; b < NB; b++) p[b] = 0.f;
    bd_hrow_part<4>(w, x, K, k, p);
    bd_hrow_part<2>(w, x, K, k, p);
    bd_hrow_part<1>(w, x, K, k, p);
#pragma unroll
    for (int b = 0; b < NB; b++) p[b] = wave_sum_f32(p[b]);
}

template <int NB, bool GLU>
BD_INLINE void bd_hgemv(const int* __restrict__ ctl, int level, const float* __restrict__ x, const _Float16* __restrict__ W,
                        float* __restrict__ y, int M, int K, int add) {
    const int wpb = blockDim.x / WAVE;
    for (int m = blockIdx.x * wpb + threadIdx.x / WAVE; m < M; m += gridDim.x * wpb) {
        float r[NB], u[NB];
        bd_hrow(W + (size_t)m * K, x, K, r);
        if (GLU) bd_hrow(W + (size_t)(m + M) * K, x, K, u);
        if ((threadIdx.x & (WAVE - 1)) != 0) continue;
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (!bd_slot(ctl, b)[BD_ON + level]) continue;
            const float v = GLU ? r[b] / (1.f + __expf(-r[b])) * u[b] : r[b];
            float* o = y + (size_t)b * M + m;
            *o = add ? *o + v : v;
        }
    }
}
#define BD_HGEMV(NB)                                                                                             \
BD_KERNEL void bd_hgemv_##NB(const int* __restrict__ ctl, int level, const float* __restrict__ x,                \
        const _Float16* __restrict__ W, float* __restrict__ y, int M, int K, int add) {                          \
    bd_hgemv<NB, false>(ctl, level, x, W, y, M, K, add);                                                         \
}                                                                                                                \
BD_KERNEL void bd_hglu_##NB(const int* __restrict__ ctl, int level, const float* __restrict__ x,                 \
        const _Float16* __restrict__ W, float* __restrict__ y, int M, int K, int add) {                          \
    bd_hgemv<NB, true>(ctl, level, x, W, y, M, K, add);                                                          \
}
BD_HGEMV(1)
BD_HGEMV(4)
BD_HGEMV(8)

// ---- Attention of the new row, split over the cached rows ----
// bd_attn gives one workgroup to every (slot, head): 16 workgroups for one text
// of a 16-head model, too few to pull the keys and values at the card's speed.
// Here workgroup (slot, head, chunk) takes BD_PART consecutive rows from the
// first one the new row attends to, and leaves the softmax pieces of its rows:
//   P[(slot, head, chunk)] = [ o (DH) | m | l | pad ],  m = largest score,
//   l = sum_j exp(s_j - m),  o = sum_j exp(s_j - m) v_j.
// bd_attn_join merges the chunks in order. Same arithmetic as bd_attn up to the
// order of the sums. Workgroups of BD_PART threads, no dynamic LDS.
#define BD_PART 64
#define BD_PSTRIDE(DH) ((DH) + 4)
struct BdPartLds { float q[64], k[64], sh[32], p[BD_PART]; float4 part[BD_PART]; };

template <int DH>
BD_INLINE void bd_attn_part_head(const int* __restrict__ s, int level, int b, int h, int chunk, int C,
                                 const float* __restrict__ X, float* __restrict__ Kc, float* __restrict__ Vc,
                                 float* __restrict__ P, const float* __restrict__ cs, const float* __restrict__ sn,
                                 int H, int KV, int R, float scale, BdPartLds& m) {
    const int half = DH / 2, n4 = DH / 4, tid = threadIdx.x;
    const int t = s[BD_ROW + level], first = level == 0 ? s[BD_FIRST] : 0;
    const int j0 = first + chunk * BD_PART;
    if (j0 > t) return;  // the same for the whole workgroup
    const int j1 = min(j0 + BD_PART, t + 1);
    const int per = H / KV, hk = h / per;
    const float* row = X + (size_t)b * (H + 2 * KV) * DH;
    const float *xq = row + h * DH, *xk = row + (H + hk) * DH, *xv = row + (H + KV + hk) * DH;
    const size_t head = (size_t)(b * KV + hk) * R * DH;
    float *K = Kc + head, *V = Vc + head;
    if (tid < half) {
        const float co = cs[(size_t)t * half + tid], si = sn[(size_t)t * half + tid];
        m.q[tid]        = (xq[tid] * co - xq[tid + half] * si) * scale;
        m.q[tid + half] = (xq[tid + half] * co + xq[tid] * si) * scale;
        const float k0 = xk[tid] * co - xk[tid + half] * si, k1 = xk[tid + half] * co + xk[tid] * si;
        m.k[tid] = k0;
        m.k[tid + half] = k1;
        // The new row is stored once: by the first head of its group, in the chunk
        // that holds it. No workgroup reads row t from the table in this step.
        if (h % per == 0 && t < j1) {
            K[(size_t)t * DH + tid] = k0;
            K[(size_t)t * DH + tid + half] = k1;
            V[(size_t)t * DH + tid] = xv[tid];
            V[(size_t)t * DH + tid + half] = xv[tid + half];
        }
    }
    __syncthreads();
    const int j = j0 + tid;
    float d = -INFINITY;
    if (j < j1) {
        const float* kr = j == t ? m.k : K + (size_t)j * DH;
        float4 r[n4];
#pragma unroll
        for (int c = 0; c < n4; c++) r[c] = load_float4(kr + c * 4);
        d = 0.f;
#pragma unroll
        for (int c = 0; c < n4; c++) d += bd_dot4(load_float4(m.q + c * 4), r[c]);
    }
    const float top = block_max_f32(d, m.sh);
    const float e = j < j1 ? __expf(d - top) : 0.f;
    m.p[tid] = e;
    const float l = block_sum_f32(e, m.sh);  // its barriers also publish m.p
    const int c4 = tid % n4, lines = BD_PART / n4;
    float4 o = {0.f, 0.f, 0.f, 0.f};
    for (int i = tid / n4; j0 + i < j1; i += lines) {
        const int jj = j0 + i;
        o = bd_axpy4(o, m.p[i], load_float4(jj == t ? xv + c4 * 4 : V + (size_t)jj * DH + c4 * 4));
    }
    m.part[tid] = o;
    __syncthreads();
    float* out = P + ((size_t)(b * H + h) * C + chunk) * BD_PSTRIDE(DH);
    if (tid < n4) {
        float4 r = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < lines; i++) r = bd_add4(r, m.part[i * n4 + tid]);
        store_float4(out + tid * 4, r);
    }
    if (tid == 0) { out[DH] = top; out[DH + 1] = l; }
}

// Grid NB * H * C workgroups of BD_PART threads, C = ceil(R / BD_PART): fixed for a
// level, so a recorded step replays it at every length.
extern "C" __global__ __launch_bounds__(BD_PART)
void bd_attn_part(const int* __restrict__ ctl, int level, const float* __restrict__ X, float* __restrict__ Kc,
                  float* __restrict__ Vc, float* __restrict__ P, const float* __restrict__ cs, const float* __restrict__ sn,
                  int NB, int H, int KV, int DH, int R, int C, float scale) {
    __shared__ BdPartLds m;
    const int chunk = blockIdx.x % C, bh = blockIdx.x / C;
    const int b = bh / H, h = bh % H;
    if (b >= NB) return;
    const int* s = bd_slot(ctl, b);
    if (!s[BD_ON + level]) return;
    switch (DH) {
        case 8:  bd_attn_part_head<8>(s, level, b, h, chunk, C, X, Kc, Vc, P, cs, sn, H, KV, R, scale, m); break;
        case 16: bd_attn_part_head<16>(s, level, b, h, chunk, C, X, Kc, Vc, P, cs, sn, H, KV, R, scale, m); break;
        case 32: bd_attn_part_head<32>(s, level, b, h, chunk, C, X, Kc, Vc, P, cs, sn, H, KV, R, scale, m); break;
        case 64: bd_attn_part_head<64>(s, level, b, h, chunk, C, X, Kc, Vc, P, cs, sn, H, KV, R, scale, m); break;
    }
}

// O[b, h, c] = sum_k exp(m_k - M) o_k[c] / sum_k exp(m_k - M) l_k over the chunks
// k = 0, 1, ... in order, M = max_k m_k. One thread per output value.
BD_KERNEL void bd_attn_join(const int* __restrict__ ctl, int level, const float* __restrict__ P, float* __restrict__ O,
                            int NB, int H, int DH, int C) {
    GS_LOOP(i, NB * H * DH) {
        const int c = i % DH, bh = i / DH, b = bh / H;
        const int* s = bd_slot(ctl, b);
        if (!s[BD_ON + level]) continue;
        const int t = s[BD_ROW + level], first = level == 0 ? s[BD_FIRST] : 0;
        const int n = (t - first) / BD_PART + 1;
        const int st = BD_PSTRIDE(DH);
        const float* p = P + (size_t)bh * C * st;
        float top = -INFINITY;
        for (int k = 0; k < n; k++) top = fmaxf(top, p[(size_t)k * st + DH]);
        float l = 0.f, o = 0.f;
        for (int k = 0; k < n; k++) {
            const float f = __expf(p[(size_t)k * st + DH] - top);
            l += f * p[(size_t)k * st + DH + 1];
            o += f * p[(size_t)k * st + c];
        }
        O[(size_t)bh * DH + c] = o / l;
    }
}
