// flash_attn.hip — Fused attention kernels for IARA.
//
// Two kernels:
// 1. fused_attn_decode_f32 — Single-token decode (seq_q=1). Fuses Q·K→softmax→·V
//    in one kernel, one block per head. 256 threads, shared memory for scores.
//    Adapted from llm-lab's proven fused_attention_decode.
//
// 2. flash_attn_prefill_f32 — Multi-token prefill. Tiled online-softmax approach
//    (FlashAttention V2 algorithm) using basic float math + LDS. No matrix-core
//    instructions needed — works on any GPU including RDNA2 (gfx1030).
//
// Both support GQA natively.

#include "common.h"

// ============================================================================
// Kernel 1: Fused single-token decode attention
// ============================================================================
//
// For decode (q_len=1): computes Q×K^T → scale → causal softmax → ×V for one head.
// Each block handles one Q head. 256 threads collaborate on dot products + softmax.
//
// Q:  [B, 1, n_heads * d_head]         — single query token (per batch)
// K:  [B, kv_len, n_kv_heads * d_head] — full KV cache
// V:  [B, kv_len, n_kv_heads * d_head]
// O:  [B, 1, n_heads * d_head]         — output
//
// Grid : (n_heads * B, 1, 1)
// Block: (256, 1, 1)
//
// Shared memory: kv_len * sizeof(float) for scores + warp scratch.

__launch_bounds__(256, 4)
extern "C" __global__ void fused_attn_decode_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float*       __restrict__ O,
    int B, int kv_len,
    int d_head, int n_heads, int n_kv_heads,
    float scale)
{
    extern __shared__ float smem[];

    int bh = blockIdx.x;
    int b = bh / n_heads;
    int head = bh % n_heads;
    if (b >= B) return;

    int tid = threadIdx.x;

    int heads_per_group = n_heads / n_kv_heads;
    int kv_head = head / heads_per_group;
    int kv_stride = n_kv_heads * d_head;

    const float* q_head = Q + (size_t)b * (n_heads * d_head) + head * d_head;
    const float* k_base = K + (size_t)b * kv_len * kv_stride + kv_head * d_head;
    const float* v_base = V + (size_t)b * kv_len * kv_stride + kv_head * d_head;

    // Phase 1: Q × K^T → scores[kv_len]
    for (int s = tid; s < kv_len; s += blockDim.x) {
        const float* k_vec = k_base + s * kv_stride;
        float dot = 0.0f;
        for (int d = 0; d < d_head; d++) {
            dot = __fmaf_rn(q_head[d], k_vec[d], dot);
        }
        smem[s] = dot * scale;
    }
    __syncthreads();

    // Phase 2: Softmax (numerically stable, wave-size portable)
    constexpr int NUM_WARPS = 256 / WAVE;
    __shared__ float warp_max[NUM_WARPS];
    __shared__ float warp_sum[NUM_WARPS];
    int warp_id = tid / WAVE;
    int lane = tid & (WAVE - 1);

    float local_max = -INFINITY;
    for (int s = tid; s < kv_len; s += blockDim.x)
        local_max = fmaxf(local_max, smem[s]);
    local_max = wave_max_f32(local_max);
    if (lane == 0) warp_max[warp_id] = local_max;
    __syncthreads();
    if (tid < NUM_WARPS) {
        float v = warp_max[tid];
        for (int off = NUM_WARPS / 2; off >= 1; off >>= 1)
            v = fmaxf(v, __shfl_down(v, off));
        if (tid == 0) warp_max[0] = v;
    }
    __syncthreads();
    float global_max = warp_max[0];

    float local_sum = 0.0f;
    for (int s = tid; s < kv_len; s += blockDim.x) {
        float e = __expf(smem[s] - global_max);
        smem[s] = e;
        local_sum += e;
    }
    local_sum = wave_sum_f32(local_sum);
    if (lane == 0) warp_sum[warp_id] = local_sum;
    __syncthreads();
    if (tid < NUM_WARPS) {
        float v = warp_sum[tid];
        for (int off = NUM_WARPS / 2; off >= 1; off >>= 1)
            v += __shfl_down(v, off);
        if (tid == 0) warp_sum[0] = v;
    }
    __syncthreads();
    float inv_sum = 1.0f / warp_sum[0];

    for (int s = tid; s < kv_len; s += blockDim.x)
        smem[s] *= inv_sum;
    __syncthreads();

    // Phase 3: scores × V → output
    float* out_head = O + (size_t)b * (n_heads * d_head) + head * d_head;
    for (int d = tid; d < d_head; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < kv_len; s++) {
            acc = __fmaf_rn(smem[s], v_base[s * kv_stride + d], acc);
        }
        out_head[d] = acc;
    }
}

// ============================================================================
// Kernel 2: Tiled FlashAttention V2 for prefill (seq_q > 1)
// ============================================================================
//
// Online-softmax algorithm — never materializes the full [B, H, T, T] matrix.
// Uses only standard float math + LDS. No MFMA/WMMA needed — works on RDNA2.
//
// Q: [B, seq_q,  n_heads    * d_head]
// K: [B, seq_kv, n_kv_heads * d_head]
// V: [B, seq_kv, n_kv_heads * d_head]
// O: [B, seq_q,  n_heads    * d_head]
//
// One block per (batch, head, q_tile). FA_BR threads, each owns one Q row.
// Inner loop iterates over KV tiles of FA_BC rows.
//
// LDS: O_tile[BR*d] + K_tile[BC*d] + V_tile[BC*d]

#define FA_BR 32
#define FA_BC 32

extern "C" __global__ void flash_attn_prefill_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float*       __restrict__ O,
    int B, int seq_q, int seq_kv,
    int d_head, int n_heads, int n_kv_heads)
{
    int blocks_per_head = (seq_q + FA_BR - 1) / FA_BR;
    int bh_idx = blockIdx.x / blocks_per_head;
    int tile_q = blockIdx.x % blocks_per_head;
    int b = bh_idx / n_heads;
    int h = bh_idx % n_heads;
    int h_kv = h * n_kv_heads / n_heads;

    if (b >= B) return;

    int q_start = tile_q * FA_BR;
    int local_row = threadIdx.x;
    int q_pos = q_start + local_row;

    float scale = rsqrtf((float)d_head);
    int kv_offset = seq_kv - seq_q;

    float m_i = -INFINITY;
    float l_i = 0.0f;

    extern __shared__ float smem[];
    float* O_tile = smem;
    float* K_tile = smem + FA_BR * d_head;
    float* V_tile = K_tile + FA_BC * d_head;

    if (q_pos < seq_q) {
        for (int d = 0; d < d_head; d++)
            O_tile[local_row * d_head + d] = 0.0f;
    }

    int causal_limit = (q_pos < seq_q) ? (kv_offset + q_pos) : -1;
    int n_kv_tiles = (seq_kv + FA_BC - 1) / FA_BC;

    for (int tile_kv = 0; tile_kv < n_kv_tiles; tile_kv++) {
        int kv_start = tile_kv * FA_BC;

        int max_causal = kv_offset + min(q_start + FA_BR - 1, seq_q - 1);
        if (kv_start > max_causal) break;

        // Cooperative load K tile into LDS
        for (int idx = local_row; idx < FA_BC * d_head; idx += FA_BR) {
            int kv_row = kv_start + idx / d_head;
            int kv_col = idx % d_head;
            if (kv_row < seq_kv)
                K_tile[idx] = K[((size_t)b * seq_kv + kv_row) * (n_kv_heads * d_head) + h_kv * d_head + kv_col];
            else
                K_tile[idx] = 0.0f;
        }
        // Cooperative load V tile into LDS
        for (int idx = local_row; idx < FA_BC * d_head; idx += FA_BR) {
            int kv_row = kv_start + idx / d_head;
            int kv_col = idx % d_head;
            if (kv_row < seq_kv)
                V_tile[idx] = V[((size_t)b * seq_kv + kv_row) * (n_kv_heads * d_head) + h_kv * d_head + kv_col];
            else
                V_tile[idx] = 0.0f;
        }
        __syncthreads();

        if (q_pos < seq_q) {
            const float* q_row = Q + ((size_t)b * seq_q + q_pos) * (n_heads * d_head) + h * d_head;
            int bc_valid = min(FA_BC, seq_kv - kv_start);

            float m_new = m_i;
            float scores[FA_BC];

            for (int j = 0; j < bc_valid; j++) {
                int kv_pos = kv_start + j;
                if (kv_pos > causal_limit) {
                    scores[j] = -INFINITY;
                } else {
                    float dot = 0.0f;
                    for (int d = 0; d < d_head; d++)
                        dot += q_row[d] * K_tile[j * d_head + d];
                    scores[j] = dot * scale;
                    m_new = fmaxf(m_new, scores[j]);
                }
            }
            for (int j = bc_valid; j < FA_BC; j++)
                scores[j] = -INFINITY;

            float correction = expf(m_i - m_new);
            float l_new = l_i * correction;

            for (int d = 0; d < d_head; d++)
                O_tile[local_row * d_head + d] *= correction;

            for (int j = 0; j < bc_valid; j++) {
                float p_ij = expf(scores[j] - m_new);
                l_new += p_ij;
                for (int d = 0; d < d_head; d++)
                    O_tile[local_row * d_head + d] += p_ij * V_tile[j * d_head + d];
            }

            m_i = m_new;
            l_i = l_new;
        }
        __syncthreads();
    }

    if (q_pos < seq_q && l_i > 0.0f) {
        float inv_l = 1.0f / l_i;
        float* out_row = O + ((size_t)b * seq_q + q_pos) * (n_heads * d_head) + h * d_head;
        for (int d = 0; d < d_head; d++)
            out_row[d] = O_tile[local_row * d_head + d] * inv_l;
    }
}
