// gemm.hip — Tiled general matrix multiplication (GEMM) for when hipBLAS is
// not available or not desired.
//
// C[M,N] = alpha * op(A) * op(B) + beta * C
// 16x16 tiles, one output element per thread, fixed k order (deterministic).
// Row-major storage. ta/tb select transposition of A/B.
#include "common.h"

#define TILE 16

extern "C" __global__ void gemm_f32(int ta, int tb, int M, int N, int K,
                                    float alpha, const float* __restrict__ A, int lda,
                                    const float* __restrict__ B, int ldb,
                                    float beta, float* __restrict__ C, int ldc) {
    __shared__ float As[TILE][TILE + 1];  // +1 to avoid bank conflicts
    __shared__ float Bs[TILE][TILE + 1];

    int tx  = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Load tile of A
        int ka = k0 + tx;
        if (row < M && ka < K)
            As[ty][tx] = ta ? A[(size_t)ka * lda + row] : A[(size_t)row * lda + ka];
        else
            As[ty][tx] = 0.f;

        // Load tile of B
        int kb = k0 + ty;
        if (kb < K && col < N)
            Bs[ty][tx] = tb ? B[(size_t)col * ldb + kb] : B[(size_t)kb * ldb + col];
        else
            Bs[ty][tx] = 0.f;

        __syncthreads();
        for (int k = 0; k < TILE; k++) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }

    if (row < M && col < N) {
        size_t o = (size_t)row * ldc + col;
        C[o] = (beta != 0.f) ? alpha * acc + beta * C[o] : alpha * acc;
    }
}

#undef TILE

// ── GEMV: y[j] = dot(x, W[j,:]) + bias[j] ──────────────────────────────
// For M=1 decode steps. One warp per output element, float4 vectorized.
// x: [K], W: [N, K] row-major, bias: [N] or nullptr, y: [N].
// Block = 256 threads = 256/WAVE warps. Grid-stride over N.
extern "C" __global__ void gemv_f32(
    const float* __restrict__ x,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int N, int K)
{
    const int warps_per_block = blockDim.x / WAVE;
    const int warp_id = threadIdx.x / WAVE;
    const int lane    = threadIdx.x & (WAVE - 1);

    // Grid-stride: each warp handles one output row at a time.
    for (int row = blockIdx.x * warps_per_block + warp_id;
         row < N;
         row += gridDim.x * warps_per_block)
    {
        const float* __restrict__ w_row = W + (size_t)row * K;
        float acc = 0.f;

        // Vectorized float4 loop: 4 elements per lane per iteration.
        int k4 = (K / 4) * 4;
        for (int k = lane * 4; k < k4; k += WAVE * 4) {
            float4 xv = load_float4(x + k);
            float4 wv = load_float4(w_row + k);
            acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }

        // Scalar tail.
        for (int k = k4 + lane; k < K; k += WAVE) {
            acc += x[k] * w_row[k];
        }

        acc = wave_sum_f32(acc);
        if (lane == 0) {
            y[row] = bias ? acc + bias[row] : acc;
        }
    }
}
