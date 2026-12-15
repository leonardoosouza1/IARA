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
