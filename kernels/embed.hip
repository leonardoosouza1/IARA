// embed.hip — Token embedding and positional embedding: forward and backward.
//
// All kernels use grid-stride loops. Deterministic: fixed summation order in
// backward passes, no atomics.
#include "common.h"

// ---- Embedding forward ----
// h[row, c] = E[ids[row], c] + P[pos, c] (when P != NULL).
// pos = (pos_offset + row) % T — pos_offset handles KV cache continuation.
// For training (full sequence) pass pos_offset = 0.
extern "C" __global__ void embed_fwd_f32(const int* __restrict__ ids,
                                         const float* __restrict__ E,
                                         const float* __restrict__ P,
                                         float* __restrict__ h,
                                         int N, int T, int D,
                                         int pos_offset) {
    GS_LOOP(i, N * D) {
        int row = i / D, c = i % D;
        float v = E[(size_t)ids[row] * D + c];
        if (P) v += P[(size_t)((pos_offset + row) % T) * D + c];
        h[i] = v;
    }
}

// ---- Embedding backward (token weights) ----
// dE[v, c] += sum over rows with ids[row] == v of dh[row, c].
// One thread per (v, c), rows in order (deterministic, no atomics).
extern "C" __global__ void embed_bwd_f32(const int* __restrict__ ids,
                                         const float* __restrict__ dh,
                                         float* __restrict__ dE,
                                         int N, int V, int D) {
    GS_LOOP(i, V * D) {
        int v = i / D, c = i % D;
        float s = 0.f;
        for (int r = 0; r < N; r++)
            if (ids[r] == v) s += dh[(size_t)r * D + c];
        dE[i] += s;
    }
}

// ---- Positional embedding backward ----
// dP[t, c] = sum_b dh[b*T + t, c] for t < T; rows t >= rowsP are zeroed.
extern "C" __global__ void pos_bwd_f32(const float* __restrict__ dh,
                                       float* __restrict__ dP,
                                       int B, int T, int rowsP, int D) {
    GS_LOOP(i, rowsP * D) {
        int t = i / D, c = i % D;
        float s = 0.f;
        if (t < T)
            for (int b = 0; b < B; b++) s += dh[((size_t)b * T + t) * D + c];
        dP[i] = s;
    }
}
