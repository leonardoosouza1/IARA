// flash_attn.hip — FlashAttention V2 forward pass (tiled, fused, O(n) memory).
//
// Implements the online-softmax algorithm from Dao et al. (2022) with:
// - Causal masking built in (no extra memory for the mask)
// - GQA support: each Q head maps to its KV head via h_kv = h * n_kv / n_heads
// - Tile sizes Br=Bc configurable, using LDS for Q/K/V tiles
// - wave-aware reductions from common.h
//
// Layout (same as the rest of IARA):
//   Q: [B, seq_q,  n_heads    * d_head]
//   K: [B, seq_kv, n_kv_heads * d_head]
//   V: [B, seq_kv, n_kv_heads * d_head]
//   O: [B, seq_q,  n_heads    * d_head]
//
// One thread-block handles one (batch, head, q_tile) = Br rows of output.
// The block iterates over KV tiles (Bc columns) in the inner loop.

#include "common.h"

// Tile dimensions: Br rows of Q, Bc rows of K/V per tile.
// d_head is processed by threads within the block.
// For d_head=64 (Qwen2.5-0.5B), Br=32, Bc=32:
//   LDS for Q tile: 32 * 64 * 4 = 8 KB
//   LDS for K tile: 32 * 64 * 4 = 8 KB
//   LDS for V tile: 32 * 64 * 4 = 8 KB
//   LDS for S tile: 32 * 32 * 4 = 4 KB
//   Total: 28 KB < 64 KB (LDS limit on RDNA2)
#define FA_BR 32
#define FA_BC 32

// FlashAttention V2 forward: one block per (batch, head, q_tile_idx).
// Grid: (n_q_tiles * n_heads * B, 1, 1)
// Block: (FA_BR * FA_BC_THREADS, 1, 1)  — but we use FA_BR threads, each handling one Q row.
//
// Actually: use FA_BR threads, each thread owns one row of Q and one row of O.
// Inner loop over KV tiles: each thread computes its own dot products and updates O.
// This is the "per-row" approach, simpler and correct for moderate d_head.

extern "C" __global__ void flash_attn_fwd_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int B, int seq_q, int seq_kv,
    int d_head, int n_heads, int n_kv_heads)
{
    // Block assignment: each block handles Br rows of Q for one (batch, head).
    int blocks_per_head = (seq_q + FA_BR - 1) / FA_BR;
    int bh_idx = blockIdx.x / blocks_per_head;
    int tile_q = blockIdx.x % blocks_per_head;
    int b = bh_idx / n_heads;
    int h = bh_idx % n_heads;
    int h_kv = h * n_kv_heads / n_heads;

    if (b >= B) return;

    int q_start = tile_q * FA_BR;
    int local_row = threadIdx.x;  // thread handles row q_start + local_row
    int q_pos = q_start + local_row;

    float scale = rsqrtf((float)d_head);

    // For causal masking: Q position in full KV space.
    // If seq_q < seq_kv (cached decode), offset = seq_kv - seq_q.
    int kv_offset = seq_kv - seq_q;

    // Each thread maintains its own running O, m (max), l (sum) for one Q row.
    // O is stored in registers (up to d_head=128 floats — 512 bytes, fits).
    // For d_head > 128 we'd need LDS; for Qwen (64) this is fine.

    float m_i = -INFINITY;
    float l_i = 0.0f;

    // Allocate O in LDS: each thread's row in its own section.
    // LDS layout: [FA_BR][d_head] for O accumulator
    extern __shared__ float smem[];
    float* O_tile = smem;  // [FA_BR * d_head]
    // K tile in LDS: after O
    float* K_tile = smem + FA_BR * d_head;  // [FA_BC * d_head]
    // V tile in LDS: after K
    float* V_tile = K_tile + FA_BC * d_head;  // [FA_BC * d_head]

    // Initialize O accumulator to zero
    if (q_pos < seq_q) {
        for (int d = 0; d < d_head; d++) {
            O_tile[local_row * d_head + d] = 0.0f;
        }
    }

    int causal_limit = (q_pos < seq_q) ? (kv_offset + q_pos) : -1;

    // Number of KV tiles
    int n_kv_tiles = (seq_kv + FA_BC - 1) / FA_BC;

    for (int tile_kv = 0; tile_kv < n_kv_tiles; tile_kv++) {
        int kv_start = tile_kv * FA_BC;

        // Early exit: if entire KV tile is beyond causal limit for ALL Q rows
        // in this tile, skip. The last Q row in tile has causal_limit =
        // kv_offset + min(q_start + FA_BR - 1, seq_q - 1).
        int max_causal = kv_offset + min(q_start + FA_BR - 1, seq_q - 1);
        if (kv_start > max_causal) break;

        // Cooperative load of K tile into LDS
        // We have FA_BR threads; K tile is FA_BC * d_head elements.
        int k_elems = min(FA_BC, seq_kv - kv_start) * d_head;
        for (int idx = local_row; idx < FA_BC * d_head; idx += FA_BR) {
            int kv_row = kv_start + idx / d_head;
            int kv_col = idx % d_head;
            if (kv_row < seq_kv) {
                K_tile[idx] = K[((size_t)b * seq_kv + kv_row) * (n_kv_heads * d_head) + h_kv * d_head + kv_col];
            } else {
                K_tile[idx] = 0.0f;
            }
        }

        // Cooperative load of V tile into LDS
        for (int idx = local_row; idx < FA_BC * d_head; idx += FA_BR) {
            int kv_row = kv_start + idx / d_head;
            int kv_col = idx % d_head;
            if (kv_row < seq_kv) {
                V_tile[idx] = V[((size_t)b * seq_kv + kv_row) * (n_kv_heads * d_head) + h_kv * d_head + kv_col];
            } else {
                V_tile[idx] = 0.0f;
            }
        }

        __syncthreads();

        if (q_pos < seq_q) {
            // Load Q row (from global, not tiled — it's read once per KV tile)
            const float* q_row = Q + ((size_t)b * seq_q + q_pos) * (n_heads * d_head) + h * d_head;

            // Compute S_ij = Q_i . K_j * scale for j in this KV tile
            // Apply causal mask, online softmax, accumulate O

            float m_new = m_i;

            // First pass: compute scores and find new max
            int bc_valid = min(FA_BC, seq_kv - kv_start);
            float scores[FA_BC];  // stack allocation, FA_BC=32

            for (int j = 0; j < bc_valid; j++) {
                int kv_pos = kv_start + j;
                if (kv_pos > causal_limit) {
                    scores[j] = -INFINITY;
                } else {
                    float dot = 0.0f;
                    for (int d = 0; d < d_head; d++) {
                        dot += q_row[d] * K_tile[j * d_head + d];
                    }
                    scores[j] = dot * scale;
                    m_new = fmaxf(m_new, scores[j]);
                }
            }
            // Fill invalid entries
            for (int j = bc_valid; j < FA_BC; j++) {
                scores[j] = -INFINITY;
            }

            // Second pass: compute exp(s - m_new), sum, and update O
            float correction = expf(m_i - m_new);
            float l_new = l_i * correction;

            // Scale existing O accumulator by correction
            for (int d = 0; d < d_head; d++) {
                O_tile[local_row * d_head + d] *= correction;
            }

            // Accumulate P_ij * V_j into O, and sum P_ij into l_new
            for (int j = 0; j < bc_valid; j++) {
                float p_ij = expf(scores[j] - m_new);
                l_new += p_ij;
                for (int d = 0; d < d_head; d++) {
                    O_tile[local_row * d_head + d] += p_ij * V_tile[j * d_head + d];
                }
            }

            m_i = m_new;
            l_i = l_new;
        }

        __syncthreads();
    }

    // Final: O_i = O_tile / l_i
    if (q_pos < seq_q && l_i > 0.0f) {
        float inv_l = 1.0f / l_i;
        float* out_row = O + ((size_t)b * seq_q + q_pos) * (n_heads * d_head) + h * d_head;
        for (int d = 0; d < d_head; d++) {
            out_row[d] = O_tile[local_row * d_head + d] * inv_l;
        }
    }
}
