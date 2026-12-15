// attention.hip — Causal multi-head attention: RoPE, score computation,
// softmax (block-parallel and fused), A*V product, and all backward passes.
//
// Layout: Q, K, V, O are [N, d] with head h in columns [h*dh, h*dh+dh).
// Attention matrix A is [B, H, T, T]. N = B * T.
// Deterministic: fixed summation order, no atomics.
#include "common.h"

// ---- RoPE (Rotary Positional Embedding) ----
// Rotate each head's halves by angle t * 10000^(-k/half). inverse != 0 rotates by -angle.
extern "C" __global__ void rope_f32(float* x, int N, int T, int d, int H, int inverse) {
    int dh   = d / H;
    int half = dh / 2;
    GS_LOOP(i, N * H * half) {
        int row = i / (H * half), rem = i % (H * half);
        int h   = rem / half, k = rem % half;
        int t   = row % T;
        double a  = (double)t * pow(10000.0, -(double)k / (double)half);
        float cs  = (float)cos(a), sn = (float)sin(a);
        size_t base = (size_t)row * d + h * dh;
        float x1 = x[base + k], x2 = x[base + half + k];
        if (!inverse) {
            x[base + k]        = x1 * cs - x2 * sn;
            x[base + half + k] = x1 * sn + x2 * cs;
        } else {
            x[base + k]        = x1 * cs + x2 * sn;
            x[base + half + k] = -x1 * sn + x2 * cs;
        }
    }
}

// ---- Attention scores (fused dot + causal softmax, one thread per (b,h,i)) ----
// A[b,h,i,:] = causal softmax_j (Q_i . K_j * scale); entries j > i are exactly 0.
extern "C" __global__ void attn_scores_f32(const float* Q, const float* K, float* A,
                                           int B, int T, int d, int H, float scale) {
    int dh = d / H;
    GS_LOOP(idx, B * H * T) {
        int b = idx / (H * T), h = (idx / T) % H, i = idx % T;
        float* Ar = A + (size_t)idx * T;
        const float* q = Q + ((size_t)b * T + i) * d + h * dh;

        // dot products
        float mx = -INFINITY;
        for (int j = 0; j <= i; j++) {
            const float* k = K + ((size_t)b * T + j) * d + h * dh;
            float s = 0.f;
            for (int c = 0; c < dh; c++) s += q[c] * k[c];
            s *= scale;
            Ar[j] = s;
            mx = fmaxf(mx, s);
        }
        // softmax
        float sum = 0.f;
        for (int j = 0; j <= i; j++) {
            float e = expf(Ar[j] - mx);
            Ar[j] = e;
            sum += e;
        }
        for (int j = 0; j <= i; j++) Ar[j] /= sum;
        for (int j = i + 1; j < T; j++) Ar[j] = 0.f;
    }
}

// ---- Block-parallel causal softmax (one block per row) ----
// S [R, T] in place. Row r is query position i = r % T.
// p_j = softmax_{j<=i}(scale * s_j), p_j = 0 for j > i.
extern "C" __global__ void causal_softmax_f32(float* s, int R, int T, float scale) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= R) return;
    int i = r % T;
    float* row = s + (size_t)r * T;

    float mx = -INFINITY;
    for (int j = threadIdx.x; j <= i; j += blockDim.x)
        mx = fmaxf(mx, row[j] * scale);
    mx = block_max_f32(mx, sh);

    float sum = 0.f;
    for (int j = threadIdx.x; j <= i; j += blockDim.x)
        sum += expf(row[j] * scale - mx);
    sum = block_sum_f32(sum, sh);

    float inv = 1.f / sum;
    for (int j = threadIdx.x; j < T; j += blockDim.x)
        row[j] = (j <= i) ? expf(row[j] * scale - mx) * inv : 0.f;
}

// ---- Block-parallel causal softmax backward (one block per row) ----
// dp := scale * p * (dp - sum_j p_j dp_j). Rows where p is zero stay zero.
extern "C" __global__ void causal_softmax_bwd_f32(const float* p, float* dp, int R, int T, float scale) {
    __shared__ float sh[32];
    int r = blockIdx.x;
    if (r >= R) return;
    const float* pr = p  + (size_t)r * T;
    float*       dr = dp + (size_t)r * T;

    float s = 0.f;
    for (int j = threadIdx.x; j < T; j += blockDim.x) s += pr[j] * dr[j];
    s = block_sum_f32(s, sh);

    for (int j = threadIdx.x; j < T; j += blockDim.x)
        dr[j] = scale * pr[j] * (dr[j] - s);
}

// ---- A * V product ----
// O[b,t,c] = sum_{j<=t} A[b,h,t,j] * V[b,j,c]
extern "C" __global__ void attn_av_f32(const float* A, const float* V, float* O,
                                       int B, int T, int d, int H) {
    int dh = d / H;
    GS_LOOP(i, B * T * d) {
        int b = i / (T * d), t = (i / d) % T, c = i % d, h = c / dh;
        const float* Ar = A + (((size_t)b * H + h) * T + t) * T;
        float s = 0.f;
        for (int j = 0; j <= t; j++) s += Ar[j] * V[((size_t)b * T + j) * d + c];
        O[i] = s;
    }
}

// ---- Attention backward: dS (pre-softmax score gradient) ----
// dS[b,h,i,j] = scale * A_ij * (dA_ij - sum_k dA_ik * A_ik)
// where dA_ij = dO_i . V_j (per head); 0 for j > i.
extern "C" __global__ void attn_bwd_ds_f32(const float* dO, const float* V, const float* A, float* dS,
                                           int B, int T, int d, int H, float scale) {
    int dh = d / H;
    GS_LOOP(idx, B * H * T) {
        int b = idx / (H * T), h = (idx / T) % H, i = idx % T;
        const float* Ar = A  + (size_t)idx * T;
        float*       Sr = dS + (size_t)idx * T;
        const float* go = dO + ((size_t)b * T + i) * d + h * dh;

        float dot = 0.f;
        for (int j = 0; j <= i; j++) {
            const float* v = V + ((size_t)b * T + j) * d + h * dh;
            float s = 0.f;
            for (int c = 0; c < dh; c++) s += go[c] * v[c];
            Sr[j] = s;
            dot += s * Ar[j];
        }
        for (int j = 0; j <= i; j++) Sr[j] = scale * Ar[j] * (Sr[j] - dot);
        for (int j = i + 1; j < T; j++) Sr[j] = 0.f;
    }
}

// ---- dV[b,j,c] = sum_{i>=j} A[b,h,i,j] * dO[b,i,c] ----
extern "C" __global__ void attn_bwd_dv_f32(const float* A, const float* dO, float* dV,
                                           int B, int T, int d, int H) {
    int dh = d / H;
    GS_LOOP(x, B * T * d) {
        int b = x / (T * d), j = (x / d) % T, c = x % d, h = c / dh;
        const float* Ab = A + ((size_t)b * H + h) * T * T;
        float s = 0.f;
        for (int i = j; i < T; i++) s += Ab[(size_t)i * T + j] * dO[((size_t)b * T + i) * d + c];
        dV[x] = s;
    }
}

// ---- dQ[b,i,c] = sum_{j<=i} dS[b,h,i,j] * K[b,j,c] ----
extern "C" __global__ void attn_bwd_dq_f32(const float* dS, const float* K, float* dQ,
                                           int B, int T, int d, int H) {
    int dh = d / H;
    GS_LOOP(x, B * T * d) {
        int b = x / (T * d), i = (x / d) % T, c = x % d, h = c / dh;
        const float* Sr = dS + (((size_t)b * H + h) * T + i) * T;
        float s = 0.f;
        for (int j = 0; j <= i; j++) s += Sr[j] * K[((size_t)b * T + j) * d + c];
        dQ[x] = s;
    }
}

// ---- dK[b,j,c] = sum_{i>=j} dS[b,h,i,j] * Q[b,i,c] ----
extern "C" __global__ void attn_bwd_dk_f32(const float* dS, const float* Q, float* dK,
                                           int B, int T, int d, int H) {
    int dh = d / H;
    GS_LOOP(x, B * T * d) {
        int b = x / (T * d), j = (x / d) % T, c = x % d, h = c / dh;
        const float* Sb = dS + ((size_t)b * H + h) * T * T;
        float s = 0.f;
        for (int i = j; i < T; i++) s += Sb[(size_t)i * T + j] * Q[((size_t)b * T + i) * d + c];
        dK[x] = s;
    }
}
