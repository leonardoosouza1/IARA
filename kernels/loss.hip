// loss.hip — Cross-entropy loss (forward + backward), softmax, one-hot encoding,
// and deterministic reductions.
//
// Two cross-entropy variants:
//   ce_fwd_bwd_f32   — one thread per row, full vocab loop (small V or general)
//   softmax_ce_f32   — one wave per row, wave-parallel (V <= ~8K optimal)
//
// Deterministic: fixed summation order, no atomics.
#include "common.h"

// ---- Cross-entropy forward + backward (one thread per row) ----
// loss_row[r] = -log softmax(logits[r])[tgt[r]] * mask[r]
// dlogits[r]  = (softmax - onehot) * mask * inv_count
// hit[r]      = (argmax == tgt) ? 1 : 0
// dlogits may be NULL (forward only).
extern "C" __global__ void ce_fwd_bwd_f32(const float* __restrict__ logits, const int* __restrict__ tgt,
                                          const float* __restrict__ mask,
                                          float* __restrict__ loss_row, float* __restrict__ dlogits,
                                          float* __restrict__ hit, int N, int V, float inv_count) {
    GS_LOOP(r, N) {
        const float* l = logits + (size_t)r * V;
        float mx = l[0];
        int am = 0;
        for (int v = 1; v < V; v++)
            if (l[v] > mx) { mx = l[v]; am = v; }

        float s = 0.f;
        for (int v = 0; v < V; v++) s += expf(l[v] - mx);
        float lse = mx + logf(s);

        int t   = tgt[r];
        float m = mask[r];
        loss_row[r] = (lse - l[t]) * m;
        hit[r] = (am == t) ? 1.f : 0.f;

        if (dlogits) {
            float* g = dlogits + (size_t)r * V;
            for (int v = 0; v < V; v++) {
                float p = expf(l[v] - lse);
                g[v] = (p - (v == t ? 1.f : 0.f)) * m * inv_count;
            }
        }
    }
}

// ---- Cross-entropy forward + backward (one wave per row, wave-parallel) ----
// logits [N, V], targets [N]. target < 0 means ignore (loss 0, grad 0).
// dlogits may alias logits (in-place safe).
// scale = 1 / number_of_valid_rows for mean loss.
extern "C" __global__ void softmax_ce_f32(const float* __restrict__ logits,
                                          const int* __restrict__ targets,
                                          float* __restrict__ loss_rows,
                                          float* __restrict__ dlogits,
                                          int N, int V, float scale) {
    int lane = threadIdx.x & (WAVE - 1);
    int row  = (blockIdx.x * blockDim.x + threadIdx.x) / WAVE;
    if (row >= N) return;

    const float* x = logits  + (size_t)row * V;
    float*       dx = dlogits + (size_t)row * V;
    int t = targets[row];

    if (t < 0 || t >= V) {
        for (int c = lane; c < V; c += WAVE) dx[c] = 0.f;
        if (lane == 0) loss_rows[row] = 0.f;
        return;
    }

    float m = -INFINITY;
    for (int c = lane; c < V; c += WAVE) m = fmaxf(m, x[c]);
    m = wave_max_f32(m);

    float s = 0.f;
    for (int c = lane; c < V; c += WAVE) s += expf(x[c] - m);
    s = wave_sum_f32(s);

    float lse = m + logf(s);
    if (lane == (t % WAVE)) loss_rows[row] = lse - x[t];

    float inv = 1.f / s;
    for (int c = lane; c < V; c += WAVE) {
        float p = expf(x[c] - m) * inv;
        dx[c] = scale * (p - (c == t ? 1.f : 0.f));
    }
}

// ---- Softmax of a single row (for generation / sampling) ----
// probs = softmax(logits / temperature). Single block, all threads cooperate.
// Handles arbitrary V (including V=151936 for Qwen vocab).
// Three passes: (1) parallel max, (2) parallel exp+sum, (3) parallel normalize.
extern "C" __global__ void softmax_row_f32(const float* __restrict__ logits,
                                           float* __restrict__ probs, int V, float temperature) {
    __shared__ float sh[32]; // block_max/block_sum scratch

    float inv_t = 1.f / temperature;

    // Pass 1: parallel max
    float local_max = -INFINITY;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        local_max = fmaxf(local_max, logits[v] * inv_t);
    }
    float mx = block_max_f32(local_max, sh);

    // Pass 2: parallel exp + sum
    float local_sum = 0.f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float e = expf(logits[v] * inv_t - mx);
        probs[v] = e;
        local_sum += e;
    }
    float total = block_sum_f32(local_sum, sh);

    // Pass 3: parallel normalize
    float inv_total = 1.f / total;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        probs[v] *= inv_total;
    }
}

// ---- One-hot encoding ----
// oh[row, v] = (ids[row] == v) ? 1 : 0, shape [n, num_classes].
extern "C" __global__ void onehot_f32(const int* __restrict__ ids, float* __restrict__ oh,
                                      int n, int num_classes) {
    int tot = n * num_classes;
    GS_LOOP(i, tot) {
        int row = i / num_classes, v = i % num_classes;
        oh[i] = (ids[row] == v) ? 1.f : 0.f;
    }
}

// ---- Deterministic reduction ----
// out[0] = sum(x) if mode == 0, sum(x^2) if mode == 1.
// One block of 256 threads, fixed summation order.
extern "C" __global__ void reduce_f32(const float* __restrict__ x, float* __restrict__ out,
                                      int n, int mode) {
    __shared__ float sh[256];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        s += mode ? x[i] * x[i] : x[i];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = sh[0];
}

// ---- Deterministic sum (wave-parallel, one block of 1024) ----
// out[0] = sum(x[0..n)).
extern "C" __global__ void reduce_sum_f32(const float* __restrict__ x, float* __restrict__ out, int n) {
    __shared__ float sh[1024 / WAVE];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i];
    s = wave_sum_f32(s);
    int w = threadIdx.x / WAVE, lane = threadIdx.x & (WAVE - 1);
    if (lane == 0) sh[w] = s;
    __syncthreads();
    if (w == 0) {
        int nw = blockDim.x / WAVE;
        float v = lane < nw ? sh[lane] : 0.f;
        v = wave_sum_f32(v);
        if (lane == 0) out[0] = v;
    }
}
