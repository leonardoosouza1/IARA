// conv1d.hip — Causal 1D convolution for BRASA byte n-gram front-end.
//
// y[t, c_out] = bias[c_out] + sum_{j=0}^{K-1} sum_{c_in=0}^{C-1} W[c_out, c_in, j] * x[t-j, c_in]
//
// Causal: positions t-j < 0 are zero-padded (only looks backward).
// Weight layout: [C_out, C_in, K] row-major.
// x: [T, C], bias: [C], y: [T, C].

#include "common.h"

extern "C" __global__ void causal_conv1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int T, int C, int K)
{
    int total = T * C;

    GS_LOOP(idx, total) {
        int t     = idx / C;
        int c_out = idx % C;

        float sum = bias[c_out];
        for (int j = 0; j < K; j++) {
            int src_t = t - j;
            if (src_t >= 0) {
                for (int c_in = 0; c_in < C; c_in++) {
                    // W layout: [c_out, c_in, K]
                    sum += weight[(size_t)c_out * C * K + (size_t)c_in * K + j]
                         * x[(size_t)src_t * C + c_in];
                }
            }
        }
        y[(size_t)t * C + c_out] = sum;
    }
}

// ---- Backward of the 3-conv BRASA front (weights and biases) ----
// The three conv outputs were interleaved into concat[t, q*C + c] (q = conv
// index) before the gate projection, so the upstream gradient is read
// directly from d_concat with stride 3*C: this fuses the de-interleave.
//
// Index space: [C*C*K0 | C*C*K1 | C*C*K2 | C | C | C] (weights then biases).
//   dW_q[co, ci, j] += sum_{t=j}^{T-1} dcat[t, q*C + co] * x[t - j, ci]
//   db_q[co]        += sum_t dcat[t, q*C + co]
// One thread per output element, t summed in order: deterministic, no atomics.
// Accumulates (+=) so per-sample gradients add up over a batch.
extern "C" __global__ __launch_bounds__(256, 4)
void conv3_bwd_wb_f32(
    const float* __restrict__ dcat,   // [T, 3*C]
    const float* __restrict__ x,      // [T, C] conv input
    float* __restrict__ dw0, float* __restrict__ dw1, float* __restrict__ dw2,
    float* __restrict__ db0, float* __restrict__ db1, float* __restrict__ db2,
    int T, int C, int K0, int K1, int K2)
{
    const int n0 = C * C * K0, n1 = C * C * K1, n2 = C * C * K2;
    const int nw = n0 + n1 + n2;
    const int total = nw + 3 * C;
    const int s3 = 3 * C;
    GS_LOOP(idx, total) {
        if (idx < nw) {
            int q, e, K;
            float* dw;
            if (idx < n0)           { q = 0; e = idx;           K = K0; dw = dw0; }
            else if (idx < n0 + n1) { q = 1; e = idx - n0;      K = K1; dw = dw1; }
            else                    { q = 2; e = idx - n0 - n1; K = K2; dw = dw2; }
            int j  = e % K;
            int ci = (e / K) % C;
            int co = e / (K * C);
            const float* dg = dcat + q * C + co;
            float s = 0.f;
            for (int t = j; t < T; t++)
                s += dg[(size_t)t * s3] * x[(size_t)(t - j) * C + ci];
            dw[e] += s;
        } else {
            int e = idx - nw;
            int q = e / C, co = e % C;
            float* db = (q == 0) ? db0 : ((q == 1) ? db1 : db2);
            const float* dg = dcat + q * C + co;
            float s = 0.f;
            for (int t = 0; t < T; t++) s += dg[(size_t)t * s3];
            db[co] += s;
        }
    }
}

// ---- Backward of the 3-conv BRASA front (input gradient) ----
//   dx[t, ci] = sum_q sum_{j<K_q, t+j<T} sum_co W_q[co, ci, j] * dcat[t+j, q*C + co]
// One thread per (t, ci). Overwrites dx.
extern "C" __global__ __launch_bounds__(256, 4)
void conv3_bwd_dx_f32(
    const float* __restrict__ dcat,   // [T, 3*C]
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    float* __restrict__ dx,           // [T, C]
    int T, int C, int K0, int K1, int K2)
{
    const int s3 = 3 * C;
    GS_LOOP(idx, T * C) {
        int t = idx / C, ci = idx % C;
        float s = 0.f;
        for (int q = 0; q < 3; q++) {
            const float* w = (q == 0) ? w0 : ((q == 1) ? w1 : w2);
            int K = (q == 0) ? K0 : ((q == 1) ? K1 : K2);
            for (int j = 0; j < K && t + j < T; j++) {
                const float* dg = dcat + (size_t)(t + j) * s3 + q * C;
                const float* wc = w + (size_t)ci * K + j;
                for (int co = 0; co < C; co++)
                    s += wc[(size_t)co * C * K] * dg[co];
            }
        }
        dx[idx] = s;
    }
}
