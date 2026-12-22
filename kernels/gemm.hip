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

// ── GEMV with shared x: all warps in a block share x via LDS ──────────
// When many warps process the same x, loading x once into LDS saves
// bandwidth. 256 threads = 8 warps (wave32), each reads one row of W.
// x is cooperatively loaded into shared memory first.
// x lives in dynamic LDS (4*K bytes): K <= 16384 fits the 64 KB a block may
// use; the host wrapper `gemv_shmem_f32` refuses a larger K before the launch.
extern "C" __global__ void gemv_shmem_f32(
    const float* __restrict__ x,
    const float* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int N, int K)
{
    extern __shared__ float xs[];  // [K] in shared memory

    const int warps_per_block = blockDim.x / WAVE;
    const int warp_id = threadIdx.x / WAVE;
    const int lane    = threadIdx.x & (WAVE - 1);

    // Cooperatively load x into shared memory.
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        xs[i] = x[i];
    }
    __syncthreads();

    for (int row = blockIdx.x * warps_per_block + warp_id;
         row < N;
         row += gridDim.x * warps_per_block)
    {
        const float* __restrict__ w_row = W + (size_t)row * K;
        float acc = 0.f;

        int k4 = (K / 4) * 4;
        for (int k = lane * 4; k < k4; k += WAVE * 4) {
            float4 xv = load_float4(xs + k);
            float4 wv = load_float4(w_row + k);
            acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
        for (int k = k4 + lane; k < K; k += WAVE) {
            acc += xs[k] * w_row[k];
        }

        acc = wave_sum_f32(acc);
        if (lane == 0) {
            y[row] = bias ? acc + bias[row] : acc;
        }
    }
}

// ── Fused multi-output GEMV: n_out separate GEMVs from same input ─────
// y_i[j] = dot(x, W_i[j,:]) + bias_i[j]  for i in 0..n_out
// Launches once instead of n_out times. Each warp handles one (output_idx, row).
// - x: [K] shared input vector
// - W_ptrs: [n_out] pointers to W_i [N_i, K] row-major (N_i <= max_n)
// - bias_ptrs: [n_out] pointers to bias_i [N_i] or null
// - y_ptrs: [n_out] pointers to y_i [N_i]
// - n_rows: [n_out] actual N for each output
// - K, n_out: dimensions
extern "C" __global__ void gemv_multi_f32(
    const float* __restrict__ x,
    const float* const* __restrict__ W_ptrs,
    const float* const* __restrict__ bias_ptrs,
    float* const* __restrict__ y_ptrs,
    const int* __restrict__ n_rows,
    int K, int n_out)
{
    const int warps_per_block = blockDim.x / WAVE;
    const int lane = threadIdx.x & (WAVE - 1);

    // Flatten: total_work = sum of n_rows[i] for all outputs.
    // Each warp gets one (output_idx, row_in_output) pair.
    int global_warp = (blockIdx.x * warps_per_block) + (threadIdx.x / WAVE);
    int total_warps = gridDim.x * warps_per_block;

    // Scan to find which output and row this warp handles.
    // Simple linear scan — n_out is typically 2-7, so negligible.
    for (int warp = global_warp; ; warp += total_warps) {
        int out_idx = 0;
        int row = warp;
        while (out_idx < n_out && row >= n_rows[out_idx]) {
            row -= n_rows[out_idx];
            out_idx++;
        }
        if (out_idx >= n_out) return;

        const float* __restrict__ w_row = W_ptrs[out_idx] + (size_t)row * K;
        float acc = 0.f;

        int k4 = (K / 4) * 4;
        for (int k = lane * 4; k < k4; k += WAVE * 4) {
            float4 xv = load_float4(x + k);
            float4 wv = load_float4(w_row + k);
            acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
        for (int k = k4 + lane; k < K; k += WAVE) {
            acc += x[k] * w_row[k];
        }

        acc = wave_sum_f32(acc);
        if (lane == 0) {
            const float* bias = bias_ptrs[out_idx];
            y_ptrs[out_idx][row] = bias ? acc + bias[row] : acc;
        }
    }
}
