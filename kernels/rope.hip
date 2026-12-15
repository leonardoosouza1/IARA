// rope.hip — Rotary Position Embedding (RoPE) forward, backward, and cache precomputation.
//
// RoPE rotates pairs of dimensions in Q/K by position-dependent angles.
// Uses the "halves" convention (HuggingFace/Qwen/Llama):
//   q_new[i]          = q[i]          * cos(theta) - q[i + half_d] * sin(theta)
//   q_new[i + half_d] = q[i + half_d] * cos(theta) + q[i]          * sin(theta)
// where theta = position / base^(2i/d_head), i in [0, d_head/2).
//
// Applied in-place to Q and K tensors BEFORE attention. Base is 10000 (Llama)
// or 1000000 (Qwen). The backward pass negates the sin term (inverse rotation).
//
// Layout: data is [batch, seq_len, n_heads, d_head], row-major.
// Cache:  cos_cache/sin_cache are [max_seq_len, d_head/2], precomputed.
//
// All kernels use grid-stride loops and the WAVE macro from common.h.
#include "common.h"

// ---- Precompute cos/sin cache ----
// out_cos[p * half_d + i] = cos(p / base^(2i / d_head))
// out_sin[p * half_d + i] = sin(p / base^(2i / d_head))
// Total elements: max_seq_len * (d_head / 2).
extern "C" __global__ __launch_bounds__(256, 4)
void rope_cache_f32(float* __restrict__ out_cos,
                    float* __restrict__ out_sin,
                    int max_seq_len, int d_head, float base) {
    int half_d = d_head / 2;
    int total = max_seq_len * half_d;
    GS_LOOP(idx, total) {
        int p = idx / half_d;  // position
        int i = idx % half_d;  // dimension pair index
        // theta = p / base^(2i / d_head)
        float freq = expf(-logf(base) * (2.0f * (float)i / (float)d_head));
        float angle = (float)p * freq;
        out_cos[idx] = cosf(angle);
        out_sin[idx] = sinf(angle);
    }
}

// ---- RoPE forward (in-place) ----
// data: [batch, seq_len, n_heads, d_head]
// cos_cache: [max_seq_len, d_head/2]  (only positions 0..seq_len-1 used)
// sin_cache: [max_seq_len, d_head/2]
// Each thread handles one (batch, position, head, dimension_pair) tuple.
extern "C" __global__ __launch_bounds__(256, 4)
void rope_fwd_f32(float* __restrict__ data,
                  const float* __restrict__ cos_cache,
                  const float* __restrict__ sin_cache,
                  int batch, int seq_len, int n_heads, int d_head) {
    int half_d = d_head / 2;
    int total = batch * seq_len * n_heads * half_d;
    GS_LOOP(idx, total) {
        // Decompose flat index into (b, s, h, i)
        int i = idx % half_d;
        int tmp = idx / half_d;
        int h = tmp % n_heads;
        tmp = tmp / n_heads;
        int s = tmp % seq_len;
        // b = tmp / seq_len (not needed for data offset computation below)

        // Offset into the data tensor: [b, s, h, d_head]
        // head_base = ((b * seq_len + s) * n_heads + h) * d_head
        size_t head_base = (size_t)idx / half_d * (size_t)d_head;

        // Cache offset: [s, half_d] -> s * half_d + i
        int cache_off = s * half_d + i;
        float c = cos_cache[cache_off];
        float sn = sin_cache[cache_off];

        // Halves convention: pair (data[i], data[i + half_d])
        float x0 = data[head_base + i];
        float x1 = data[head_base + half_d + i];
        data[head_base + i]          = x0 * c - x1 * sn;
        data[head_base + half_d + i] = x1 * c + x0 * sn;
    }
}

// ---- RoPE backward (in-place, inverse rotation) ----
// Halves convention — negates the sin term to reverse the rotation:
//   dq[i]          =  dout[i] * cos + dout[i + half_d] * sin
//   dq[i + half_d] = -dout[i] * sin + dout[i + half_d] * cos
extern "C" __global__ __launch_bounds__(256, 4)
void rope_bwd_f32(float* __restrict__ grad,
                  const float* __restrict__ cos_cache,
                  const float* __restrict__ sin_cache,
                  int batch, int seq_len, int n_heads, int d_head) {
    int half_d = d_head / 2;
    int total = batch * seq_len * n_heads * half_d;
    GS_LOOP(idx, total) {
        int i = idx % half_d;
        int tmp = idx / half_d;
        int h = tmp % n_heads;
        tmp = tmp / n_heads;
        int s = tmp % seq_len;

        size_t head_base = (size_t)idx / half_d * (size_t)d_head;

        int cache_off = s * half_d + i;
        float c = cos_cache[cache_off];
        float sn = sin_cache[cache_off];

        // Halves convention: pair (grad[i], grad[i + half_d])
        float g0 = grad[head_base + i];
        float g1 = grad[head_base + half_d + i];
        grad[head_base + i]          =  g0 * c + g1 * sn;
        grad[head_base + half_d + i] = -g0 * sn + g1 * c;
    }
}
