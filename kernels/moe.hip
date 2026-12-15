// moe.hip — Mixture-of-Experts: top-K routing (gate), expert dispatch (combine),
// and their backward passes.
//
// All kernels use grid-stride loops. Deterministic: fixed summation order,
// no atomics. Expert ablation via the `off` mask.
#include "common.h"

// ---- MoE gate: top-K routing with softmax ----
// Per row: applies expert ablation (off[e] ? -1e9 : 0), finds the K-th largest,
// then computes:
//   sel[n,e] = 1 if selected, 0 otherwise
//   w[n,e]   = softmax over selected entries
//   router[n,e] = softmax over ALL entries (for load-balancing instrumentation)
extern "C" __global__ void moe_gate_f32(const float* __restrict__ r,
                                        const int* __restrict__ off,
                                        float* __restrict__ w,
                                        float* __restrict__ router,
                                        float* __restrict__ sel,
                                        int N, int E, int K) {
    GS_LOOP(n, N) {
        const float* rr = r + (size_t)n * E;

        // Find the K-th largest value (the threshold for top-K selection).
        float kth = INFINITY;
        for (int e = 0; e < E; e++) {
            float v = rr[e] + ((off && off[e]) ? -1e9f : 0.f);
            int gt = 0;
            for (int f = 0; f < E; f++) {
                float u = rr[f] + ((off && off[f]) ? -1e9f : 0.f);
                if (u > v) gt++;
            }
            if (gt <= K - 1 && v < kth) kth = v;
        }

        // Softmax of selected (top-K) and of all (router).
        float mx  = -INFINITY, mr = -INFINITY;
        for (int e = 0; e < E; e++) {
            float v = rr[e] + ((off && off[e]) ? -1e9f : 0.f);
            float z = v >= kth ? v : -1e9f;
            mx = fmaxf(mx, z);
            mr = fmaxf(mr, v);
        }
        float s = 0.f, sr = 0.f;
        for (int e = 0; e < E; e++) {
            float v = rr[e] + ((off && off[e]) ? -1e9f : 0.f);
            float z = v >= kth ? v : -1e9f;
            s  += expf(z - mx);
            sr += expf(v - mr);
        }
        for (int e = 0; e < E; e++) {
            float v = rr[e] + ((off && off[e]) ? -1e9f : 0.f);
            float z = v >= kth ? v : -1e9f;
            size_t o = (size_t)n * E + e;
            w[o]      = expf(z - mx) / s;
            router[o] = expf(v - mr) / sr;
            sel[o]    = v >= kth ? 1.f : 0.f;
        }
    }
}

// ---- MoE gate backward ----
// dr = sel * w * (dw - sum_e(w * dw)).
// The threshold and -1e9 fill have no gradient.
extern "C" __global__ void moe_gate_bwd_f32(const float* __restrict__ w,
                                            const float* __restrict__ sel,
                                            const float* __restrict__ dw,
                                            float* __restrict__ dr,
                                            int N, int E) {
    GS_LOOP(n, N) {
        size_t o = (size_t)n * E;
        float dot = 0.f;
        for (int e = 0; e < E; e++) dot += w[o + e] * dw[o + e];
        for (int e = 0; e < E; e++)
            dr[o + e] = sel[o + e] != 0.f ? w[o + e] * (dw[o + e] - dot) : 0.f;
    }
}

// ---- MoE combine: weighted sum of expert outputs ----
// out = (first ? 0 : out) + y * w[:, e]
// Called for each expert e = 0..E-1 in order (deterministic).
extern "C" __global__ void moe_combine_f32(const float* __restrict__ y,
                                           const float* __restrict__ w,
                                           float* __restrict__ out,
                                           int N, int d, int E, int e, int first) {
    GS_LOOP(i, N * d) {
        int n = i / d;
        float prev = first ? 0.f : out[i];
        out[i] = prev + y[i] * w[(size_t)n * E + e];
    }
}

// ---- MoE backward: expert output gradient + weight gradient ----
// dy[n,c] = dout[n,c] * w[n,e]
// dw[n,e] = sum_c dout[n,c] * y[n,c]
extern "C" __global__ void moe_bwd_dy_f32(const float* __restrict__ dout,
                                          const float* __restrict__ y,
                                          const float* __restrict__ w,
                                          float* __restrict__ dy,
                                          float* __restrict__ dw,
                                          int N, int d, int E, int e) {
    GS_LOOP(n, N) {
        float we = w[(size_t)n * E + e];
        float s = 0.f;
        for (int c = 0; c < d; c++) {
            size_t i = (size_t)n * d + c;
            s += dout[i] * y[i];
            dy[i] = dout[i] * we;
        }
        dw[(size_t)n * E + e] = s;
    }
}
