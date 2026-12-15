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
