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

// ---- Byte embedding forward (BRASA) ----
// For each input byte b[row]:
//   raw[row, 0..embed_dim] = E[b[row], 0..embed_dim]  (lookup)
//   raw[row, embed_dim+j]  = (b[row] >> j) & 1         (8 bit features)
// Then: out[row, c] = sum_k raw[row, k] * W[k, c] + P[row, c]
//
// This kernel fuses lookup + bit_features + matmul + pos_add to avoid
// any host round-trip. bytes_dev is u8 uploaded directly.
extern "C" __global__ void byte_embed_fwd_f32(
    const unsigned char* __restrict__ bytes,  // [N] input bytes
    const float* __restrict__ E,              // [256, embed_dim] lookup table
    const float* __restrict__ W,              // [raw_dim, d_model] projection weight
    const float* __restrict__ P,              // [max_seq, d_model] pos embed (or NULL)
    float* __restrict__ out,                  // [N, d_model] output
    int N,                                    // sequence length
    int embed_dim,                            // byte embedding dimension
    int raw_dim,                              // embed_dim + 8
    int d_model,                              // output dimension
    int max_seq                               // max sequence length for pos embed
) {
    GS_LOOP(idx, N * d_model) {
        int row = idx / d_model;
        int c   = idx % d_model;
        unsigned char b = bytes[row];

        // Dot product: raw[row] @ W[:, c]
        float acc = 0.f;
        // Lookup portion: E[b, 0..embed_dim] @ W[0..embed_dim, c]
        for (int k = 0; k < embed_dim; k++) {
            acc += E[(int)b * embed_dim + k] * W[k * d_model + c];
        }
        // Bit features: ((b >> j) & 1) @ W[embed_dim+j, c]
        for (int j = 0; j < 8; j++) {
            float bit_val = (float)((b >> j) & 1);
            acc += bit_val * W[(embed_dim + j) * d_model + c];
        }

        // Add positional embedding
        if (P) acc += P[(size_t)(row % max_seq) * d_model + c];

        out[idx] = acc;
    }
}

// ---- Reduce sum (scalar output) ----
// Sums N floats into a single scalar on GPU. out[0] = sum(in[0..N]).
// Launch with 1 block of 256 threads for N <= ~100k (typical loss buffer).
extern "C" __global__ void reduce_sum_f32(
    const float* __restrict__ in_data,
    float* __restrict__ out,
    int N
) {
    __shared__ float sh[32]; // enough for 1024/WAVE warps
    float local_sum = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        local_sum += in_data[i];
    }
    float total = block_sum_f32(local_sum, sh);
    if (threadIdx.x == 0) out[0] = total;
}

// ---- Convert u8 to i32 on GPU ----
// Avoids host-side u8→i32 conversion + H2D for target IDs.
extern "C" __global__ void u8_to_i32_f32(
    const unsigned char* __restrict__ in_u8,
    int* __restrict__ out_i32,
    int N
) {
    GS_LOOP(i, N) {
        out_i32[i] = (int)in_u8[i];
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

// ---- Byte embedding backward, part 1 (BRASA) ----
// Forward: out[t, c] = sum_k raw[t, k] * W[k, c] + P[t, c], with
//   raw[t, k] = E[b_t, k] (k < E_dim), raw[t, E_dim + j] = (b_t >> j) & 1.
// g = d out. One launch over three disjoint index ranges:
//   A [raw_dim * D]: dW[k, c] += sum_t raw[t, k] * g[t, c]   (lookup + bit rows)
//   B [N * D]      : dP[t, c] += g[t, c]                      (rows >= N untouched)
//   C [N * E_dim]  : draw[t, k] = sum_c g[t, c] * W[k, c]     (scratch, overwritten)
// Fixed summation order, no atomics. dW/dP accumulate over a batch.
extern "C" __global__ __launch_bounds__(256, 4)
void byte_embed_bwd_f32(
    const unsigned char* __restrict__ bytes,  // [N]
    const float* __restrict__ E,              // [256, E_dim]
    const float* __restrict__ W,              // [raw_dim, D]
    const float* __restrict__ g,              // [N, D]
    float* __restrict__ dW,                   // [raw_dim, D]
    float* __restrict__ dP,                   // [max_seq, D] (may be NULL)
    float* __restrict__ draw,                 // [N, E_dim]
    int N, int E_dim, int raw_dim, int D)
{
    const int na = raw_dim * D, nb = N * D, nc = N * E_dim;
    GS_LOOP(idx, na + nb + nc) {
        if (idx < na) {
            int k = idx / D, c = idx % D;
            float s = 0.f;
            if (k < E_dim) {
                for (int t = 0; t < N; t++)
                    s += E[(int)bytes[t] * E_dim + k] * g[(size_t)t * D + c];
            } else {
                int bit = k - E_dim;
                for (int t = 0; t < N; t++)
                    if ((bytes[t] >> bit) & 1) s += g[(size_t)t * D + c];
            }
            dW[idx] += s;
        } else if (idx < na + nb) {
            int e = idx - na;
            if (dP) dP[e] += g[e];
        } else {
            int e = idx - na - nb;
            int t = e / E_dim, k = e % E_dim;
            const float* gr = g + (size_t)t * D;
            const float* wr = W + (size_t)k * D;
            float s = 0.f;
            for (int c = 0; c < D; c++) s += gr[c] * wr[c];
            draw[e] = s;
        }
    }
}

// ---- Byte embedding backward, part 2: deterministic scatter-add ----
// dE[v, k] += sum over t with b_t == v (in increasing t) of draw[t, k].
// One thread per (v, k): repeated bytes are summed by one thread in a fixed
// order, so the result is race-free and bit-reproducible.
extern "C" __global__ __launch_bounds__(256, 4)
void byte_embed_scatter_f32(
    const unsigned char* __restrict__ bytes,  // [N]
    const float* __restrict__ draw,           // [N, E_dim]
    float* __restrict__ dE,                   // [256, E_dim]
    int N, int E_dim)
{
    GS_LOOP(idx, 256 * E_dim) {
        int v = idx / E_dim, k = idx % E_dim;
        float s = 0.f;
        for (int t = 0; t < N; t++)
            if ((int)bytes[t] == v) s += draw[(size_t)t * E_dim + k];
        dE[idx] += s;
    }
}

// ---- Positional embedding backward, accumulating ----
// dP[t, c] += sum_b dh[b*T + t, c] for t < T; rows t >= T are left untouched.
// Same summation order as pos_bwd_f32 (deterministic, no atomics), but
// accumulates so gradient accumulation across micro-batches is correct.
extern "C" __global__ void pos_bwd_acc_f32(const float* __restrict__ dh,
                                           float* __restrict__ dP,
                                           int B, int T, int D) {
    GS_LOOP(i, T * D) {
        int t = i / D, c = i % D;
        float s = 0.f;
        for (int b = 0; b < B; b++) s += dh[((size_t)b * T + t) * D + c];
        dP[i] += s;
    }
}
