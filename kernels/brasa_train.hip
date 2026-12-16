// brasa_train.hip — Training-control kernels for BRASA research arms.
//
//   stress_sample_weight_f32    — per-sample weight (scale / select / random), on device
//   stress_s2_weight_f32        — per-sample weight from S2 = loss - trigram ref NLL, on device
//   scale_by_dev_scalar_f32    — x[i] *= s[0] (scales the backward seed of one sample)
//   garimpo_track_f32           — per-row EMA of |g_j . w_j| + layer grad norm into a ring
//   garimpo_row_sqnorm_f32      — per-row squared L2 norm of a weight matrix
//   garimpo_zero_frozen_moments_f32 — zero Adam m/v of frozen rows
//   adam_step_rowmask_f32       — AdamW (same math as adam_step_f32) that skips frozen rows
//
// Deterministic: fixed summation order in every reduction.
#include "common.h"

// ---- Stress: per-sample weight ----
// state layout (f32):
//   [0] batch loss accumulator (owned by the caller, untouched here)
//   [1] number of samples that contribute this step (count += w > 0 ? 1 : 0)
//   [2] weight of the current sample (read by scale_by_dev_scalar_f32)
//   [3] running EMA of per-sample loss (select mode)
//   [4] EMA initialised flag (select mode)
// loss_sum: sum over tokens of the current sample (from reduce_sum_f32).
// mode: 0 = scale, 1 = select, 2 = random (mask[sample_idx] in {0,1}).
// Single thread.
extern "C" __global__ void stress_sample_weight_f32(
    const float* __restrict__ loss_sum,
    float* __restrict__ state,
    const float* __restrict__ mask,
    int sample_idx, int mode, float inv_n,
    float threshold, float min_scale, float max_scale,
    float ema_alpha, float gate_factor, int warmup
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float loss = loss_sum[0] * inv_n;
    float w;
    if (mode == 0) {
        w = fminf(fmaxf(loss / threshold, min_scale), max_scale);
    } else if (mode == 1) {
        if (warmup || state[4] == 0.f) {
            w = 1.f;
        } else {
            w = (loss > state[3] * gate_factor) ? 1.f : 0.f;
        }
        // EMA sees the loss after the decision for this sample.
        if (state[4] == 0.f) {
            state[3] = loss;
            state[4] = 1.f;
        } else {
            state[3] = ema_alpha * loss + (1.f - ema_alpha) * state[3];
        }
    } else {
        w = mask[sample_idx];
    }
    state[2] = w;
    if (w > 0.f) state[1] += 1.f;
}

// ---- Stress S2: reducible surprise (model NLL minus online trigram NLL) ----
// state layout (f32), slots used here:
//   [1]  number of samples with weight > 0 (count += w > 0 ? 1 : 0)
//   [2]  weight of the current sample (read by scale_by_dev_scalar_f32)
//   [6]  sum over this step's samples of the signal s = loss - ref_nll[sample_idx]
//   [7]  EMA of the per-step mean signal (updated after the step's last sample)
//   [8]  EMA initialised flag
//   [9]  number of gated samples this step (gate mode: s > threshold; random mode: mask == 1)
//   [10] sum of this step's weights
// Slots [6], [9], [10] are reset by the kernel itself at sample_idx == 0.
// threshold = ema + (gate_factor - 1) * |ema|  (= gate_factor * ema when ema > 0,
// well defined when the signal becomes negative).
// mode 0 (gate):   warmup or EMA not initialised -> w = 1 (not gated);
//                  else gated = s > threshold, w = gated ? w_hi : w_lo.
// mode 1 (random): gated = mask[sample_idx] > 0, w = gated ? w_hi : w_lo.
// The EMA is updated in both modes after the step's last sample:
// first step or warm-up step -> ema = step_mean; else
// ema = alpha * step_mean + (1 - alpha) * ema. Single thread.
extern "C" __global__ void stress_s2_weight_f32(
    const float* __restrict__ loss_sum,
    float* __restrict__ state,
    const float* __restrict__ mask,
    const float* __restrict__ ref_nll,
    int sample_idx, int n_samples, int mode, float inv_n,
    float w_lo, float w_hi, float ema_alpha, float gate_factor, int warmup
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (sample_idx == 0) {
        state[6] = 0.f;
        state[9] = 0.f;
        state[10] = 0.f;
    }
    float s = loss_sum[0] * inv_n - ref_nll[sample_idx];
    int gated;
    float w;
    if (mode == 0) {
        if (warmup || state[8] == 0.f) {
            gated = 0;
            w = 1.f;
        } else {
            float ema = state[7];
            float thr = ema + (gate_factor - 1.f) * fabsf(ema);
            gated = s > thr ? 1 : 0;
            w = gated ? w_hi : w_lo;
        }
    } else {
        gated = mask[sample_idx] > 0.f ? 1 : 0;
        w = gated ? w_hi : w_lo;
    }
    state[2] = w;
    if (w > 0.f) state[1] += 1.f;
    if (gated) state[9] += 1.f;
    state[10] += w;
    state[6] += s;
    if (sample_idx == n_samples - 1) {
        float m = state[6] / (float)n_samples;
        if (state[8] == 0.f || warmup) {
            // First step and warm-up steps: the EMA is set to the step mean, so
            // gating starts from the signal at the end of warm-up.
            state[7] = m;
            state[8] = 1.f;
        } else {
            state[7] = ema_alpha * m + (1.f - ema_alpha) * state[7];
        }
    }
}

// ---- x[i] *= s[0] ----
extern "C" __global__ __launch_bounds__(256, 4)
void scale_by_dev_scalar_f32(float* __restrict__ x, const float* __restrict__ s, int n) {
    float a = s[0];
    GS_LOOP(i, n) { x[i] *= a; }
}

// ---- Garimpo: contribution EMA + layer gradient norm ----
// Grid: n_out blocks, block 256. Row j of w/g is [fan_in] contiguous (row-major [n_out, fan_in]).
//   ema[j]  = alpha * |sum_i g[j,i] * w[j,i]| + (1 - alpha) * ema[j]
//   rowsq[j] = sum_i g[j,i]^2
// The last block to finish (atomic ticket) sums rowsq[0..n_out) in a fixed
// order and writes ring[slot] = sqrt(total) = ||grad_layer||_2, then resets the ticket.
extern "C" __global__ __launch_bounds__(256, 4)
void garimpo_track_f32(
    const float* __restrict__ w, const float* __restrict__ g,
    float* __restrict__ ema, float* rowsq, float* __restrict__ ring,
    unsigned int* ticket, int n_out, int fan_in, float alpha, int slot
) {
    __shared__ float sh[32];
    __shared__ int is_last;
    int j = blockIdx.x;
    const float* wr = w + (size_t)j * fan_in;
    const float* gr = g + (size_t)j * fan_in;
    float dot = 0.f, gsq = 0.f;
    for (int i = threadIdx.x; i < fan_in; i += blockDim.x) {
        float gi = gr[i];
        dot += gi * wr[i];
        gsq += gi * gi;
    }
    float tdot = block_sum_f32(dot, sh);
    float tgsq = block_sum_f32(gsq, sh);
    if (threadIdx.x == 0) {
        ema[j] = alpha * fabsf(tdot) + (1.f - alpha) * ema[j];
        rowsq[j] = tgsq;
        __threadfence();
        unsigned int t = atomicAdd(ticket, 1u);
        is_last = (t == (unsigned int)(gridDim.x - 1));
    }
    __syncthreads();
    if (is_last) {
        __threadfence();
        volatile float* vr = rowsq;
        float s = 0.f;
        for (int r = threadIdx.x; r < n_out; r += blockDim.x) s += vr[r];
        float tot = block_sum_f32(s, sh);
        if (threadIdx.x == 0) {
            ring[slot] = sqrtf(tot);
            ticket[0] = 0u;
        }
    }
}

// ---- Garimpo: per-row squared weight norm (magnitude control) ----
extern "C" __global__ __launch_bounds__(256, 4)
void garimpo_row_sqnorm_f32(const float* __restrict__ w, float* __restrict__ out,
                            int n_out, int fan_in) {
    __shared__ float sh[32];
    int j = blockIdx.x;
    const float* wr = w + (size_t)j * fan_in;
    float s = 0.f;
    for (int i = threadIdx.x; i < fan_in; i += blockDim.x) { float x = wr[i]; s += x * x; }
    float t = block_sum_f32(s, sh);
    if (threadIdx.x == 0) out[j] = t;
}

// ---- Garimpo: zero Adam moments of frozen rows (mask[row] == 0) ----
extern "C" __global__ __launch_bounds__(256, 4)
void garimpo_zero_frozen_moments_f32(float* __restrict__ m, float* __restrict__ v,
                                     const float* __restrict__ mask, int n, int fan_in) {
    GS_LOOP(i, n) {
        if (mask[i / fan_in] == 0.f) { m[i] = 0.f; v[i] = 0.f; }
    }
}

// ---- AdamW with device step counter, skipping frozen rows ----
// Identical math to adam_step_f32 for active rows. Frozen rows (mask == 0):
// the gradient is ignored and p, m, v are not touched (no momentum, no decay).
extern "C" __global__ __launch_bounds__(256, 4)
void adam_step_rowmask_f32(float* __restrict__ p, const float* __restrict__ g,
                           float* __restrict__ m, float* __restrict__ v,
                           const float* __restrict__ step, const float* __restrict__ mask,
                           int n, int fan_in,
                           float lr, float b1, float b2, float eps, float wd) {
    float t         = step[0];
    float bc1       = 1.f - powf(b1, t);
    float bc2       = 1.f - powf(b2, t);
    float step_size = lr / bc1;
    float sbc2      = sqrtf(bc2);
    float decay     = 1.f - lr * wd;
    GS_LOOP(i, n) {
        if (mask[i / fan_in] == 0.f) continue;
        float gi = g[i];
        float mi = b1 * m[i] + (1.f - b1) * gi;
        float vi = b2 * v[i] + (1.f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        p[i] = p[i] * decay - step_size * mi / (sqrtf(vi) / sbc2 + eps);
    }
}
