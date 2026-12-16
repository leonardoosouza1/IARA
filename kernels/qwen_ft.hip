// qwen_ft.hip — Whole-batch fine-tuning kernels for Qwen2-style models
// (RMSNorm, SwiGLU, RoPE, biased Q/K/V, optional tied embeddings).
//
// Row index n = b * T + t, N = B * T rows.
//
// Tokens live in VRAM for the whole run. Sample b of a batch starts at element
// starts[b] of `tok`; position t reads tok[starts[b] + t] and predicts
// tok[starts[b] + t + 1].
//
// Gradients are kept UNWEIGHTED AND UNNORMALISED until the last moment: the
// loss kernels write d(l_n)/d(h_n) per row, the row weight w_n is applied by
// the backward of the final norm, and 1 / sum(w) by the optimizer. So a kernel
// that reads the per-token losses may still change the weights between the
// forward and the backward at no extra cost.
//
// Element types: every operand of a matrix product exists as E = F32 and
// E = F16 (kernel suffix _f32 / _f16). The residual stream, the attention
// operands, bias and gain gradients and the optimizer are always F32.
//
// Deterministic: fixed summation order, no atomics. Grids depend only on the
// problem size, never on the number of compute units.
#include "half.h"

typedef _Float16 half_t;

#define FT_KERNEL extern "C" __global__ __launch_bounds__(256, 4)
#define FT_INLINE __device__ __forceinline__

// Four neighbouring elements as float4, whatever the storage type.
FT_INLINE float4 load4(const float* p) { return StoreF32::load4(p); }
FT_INLINE float4 load4(const half_t* p) { return StoreF16::load4(p); }
FT_INLINE void store4(float* p, float4 v) { StoreF32::store4(p, v); }
FT_INLINE void store4(half_t* p, float4 v) { StoreF16::store4(p, v); }

// ---- Token embedding lookup: x[n, c] = E[token(n), c] ----
template <class E>
FT_INLINE void ft_embed(const int* __restrict__ tok, const int* __restrict__ starts,
                        const E* __restrict__ table, E* __restrict__ x, int N, int T, int D) {
    GS_LOOP(i, N * D) {
        const int n = i / D, c = i % D;
        x[i] = table[(size_t)tok[(size_t)starts[n / T] + n % T] * D + c];
    }
}
FT_KERNEL void ft_embed_f32(const int* tok, const int* starts, const float* table, float* x, int N, int T, int D) {
    ft_embed(tok, starts, table, x, N, T, D);
}
FT_KERNEL void ft_embed_f16(const int* tok, const int* starts, const half_t* table, half_t* x, int N, int T, int D) {
    ft_embed(tok, starts, table, x, N, T, D);
}

// ---- Embedding gradient: dE[v, :] += sum over rows n with token(n) == v of dx[n, :] ----
// One wave per row. The first row holding a token adds up every row with the
// same token, in row order; the others stop. No atomics, no sorting.
FT_KERNEL void ft_embed_bwd(const int* __restrict__ tok, const int* __restrict__ starts, const float* __restrict__ dx,
                            float* __restrict__ dE, int N, int T, int D) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wpb = blockDim.x / WAVE;
    for (int n = blockIdx.x * wpb + threadIdx.x / WAVE; n < N; n += gridDim.x * wpb) {
        const int v = tok[(size_t)starts[n / T] + n % T];
        float seen = 0.f;
        for (int m = lane; m < n && seen == 0.f; m += WAVE)
            if (tok[(size_t)starts[m / T] + m % T] == v) seen = 1.f;
        if (wave_max_f32(seen) > 0.f) continue;
        float* g = dE + (size_t)v * D;
        for (int m = n; m < N; m++) {
            if (tok[(size_t)starts[m / T] + m % T] != v) continue;
            const float* r = dx + (size_t)m * D;
            for (int d = lane; d < D; d += WAVE) g[d] += r[d];
        }
    }
}

// ---- Bias of the joint [Q | K | V] projection + RoPE on Q and K ----
// in, out [N, LD], LD = (H + 2*KV) * DH (may be the same buffer); cos/sin [T, DH/2].
// One thread per rotated pair.
template <class E>
FT_INLINE void ft_bias_rope(const E* in, float* out, const float* __restrict__ bias,
                            const float* __restrict__ cs, const float* __restrict__ sn,
                            int N, int T, int H, int KV, int DH) {
    const int half = DH / 2, heads = H + 2 * KV, ld = heads * DH;
    GS_LOOP(i, N * heads * half) {
        const int c = i % half, hh = i / half;
        const int h = hh % heads, n = hh / heads, t = n % T;
        const size_t o = (size_t)n * ld + h * DH + c;
        float x0 = (float)in[o], x1 = (float)in[o + half];
        if (bias) { x0 += bias[h * DH + c]; x1 += bias[h * DH + c + half]; }
        if (h < H + KV) {
            const float co = cs[(size_t)t * half + c], si = sn[(size_t)t * half + c];
            out[o]        = x0 * co - x1 * si;
            out[o + half] = x1 * co + x0 * si;
        } else {
            out[o] = x0;
            out[o + half] = x1;
        }
    }
}
FT_KERNEL void ft_bias_rope_f32(const float* in, float* out, const float* bias, const float* cs, const float* sn,
                                int N, int T, int H, int KV, int DH) {
    ft_bias_rope(in, out, bias, cs, sn, N, T, H, KV, DH);
}
FT_KERNEL void ft_bias_rope_f16(const half_t* in, float* out, const float* bias, const float* cs, const float* sn,
                                int N, int T, int H, int KV, int DH) {
    ft_bias_rope(in, out, bias, cs, sn, N, T, H, KV, DH);
}

// ---- Residual add + RMSNorm, out of place, one wave per row ----
// s = a + res (res NULL: s = a); sum_out = s;
// y = s * rs * g, rs = rsqrt(mean(s^2) + eps).
template <class E>
FT_INLINE void ft_add_rmsnorm(const E* __restrict__ a, const float* __restrict__ res, float* __restrict__ sum_out,
                              E* __restrict__ y, const float* __restrict__ g, float* __restrict__ rstd,
                              int rows, int D, float eps) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wpb = blockDim.x / WAVE;
    for (int r = blockIdx.x * wpb + threadIdx.x / WAVE; r < rows; r += gridDim.x * wpb) {
        const size_t o = (size_t)r * D;
        float ss = 0.f;
        for (int d = lane; d < D; d += WAVE) {
            const float v = (float)a[o + d] + (res ? res[o + d] : 0.f);
            sum_out[o + d] = v;
            ss += v * v;
        }
        ss = wave_sum_f32(ss);
        const float rs = rsqrtf(ss / (float)D + eps);
        for (int d = lane; d < D; d += WAVE) {
            const float v = (float)a[o + d] + (res ? res[o + d] : 0.f);
            y[o + d] = (E)(v * rs * g[d]);
        }
        if (lane == 0) rstd[r] = rs;
    }
}
FT_KERNEL void ft_add_rmsnorm_f32(const float* a, const float* res, float* sum_out, float* y, const float* g,
                                  float* rstd, int rows, int D, float eps) {
    ft_add_rmsnorm(a, res, sum_out, y, g, rstd, rows, D, eps);
}
FT_KERNEL void ft_add_rmsnorm_f16(const half_t* a, const float* res, float* sum_out, half_t* y, const float* g,
                                  float* rstd, int rows, int D, float eps) {
    ft_add_rmsnorm(a, res, sum_out, y, g, rstd, rows, D, eps);
}

// ---- RMSNorm output again from its saved input: y = x * rstd * g ----
template <class E>
FT_INLINE void ft_renorm(const float* __restrict__ x, const float* __restrict__ rstd, const float* __restrict__ g,
                         E* __restrict__ y, int rows, int D) {
    GS_LOOP_VEC4(i, rows * D) {
        const float rs = rstd[i / D];
        const float4 v = load4(x + i), w = load4(g + i % D);
        store4(y + i, {v.x * rs * w.x, v.y * rs * w.y, v.z * rs * w.z, v.w * rs * w.w});
    }
}
FT_KERNEL void ft_renorm_f32(const float* x, const float* rstd, const float* g, float* y, int rows, int D) {
    ft_renorm(x, rstd, g, y, rows, D);
}
FT_KERNEL void ft_renorm_f16(const float* x, const float* rstd, const float* g, half_t* y, int rows, int D) {
    ft_renorm(x, rstd, g, y, rows, D);
}

// ---- RMSNorm backward + residual gradient add ----
// dy'[r] = row_w[r] * scale[0] * dy[r] when row_w is not NULL (final norm only)
// dx[r] (acc ? += : =) rs * (dy' * g - xh * mean(dy' * g * xh)), xh = x * rs.
// part (may be NULL): part[blockIdx.x, d] = sum over this block's CHUNK
// consecutive rows of dy' * xh (gain gradient, added up by ft_reduce_part).
// One wave per block. Launch with D * 4 bytes of dynamic LDS.
template <class E>
FT_INLINE void ft_rmsnorm_bwd(const E* __restrict__ dy, const float* __restrict__ x, const float* __restrict__ g,
                              const float* __restrict__ rstd, const float* __restrict__ row_w,
                              const float* __restrict__ scale, float* __restrict__ dx, float* __restrict__ part,
                              int rows, int D, int chunk, int acc) {
    extern __shared__ float lds[];
    const int lane = threadIdx.x;
    if (part)
        for (int d = lane; d < D; d += WAVE) lds[d] = 0.f;
    const int r0 = blockIdx.x * chunk, r1 = min(r0 + chunk, rows);
    for (int r = r0; r < r1; r++) {
        const float* xr = x + (size_t)r * D;
        const E* dyr = dy + (size_t)r * D;
        const float rs = rstd[r], w = row_w ? row_w[r] * scale[0] : 1.f;
        float s2 = 0.f;
        for (int d = lane; d < D; d += WAVE) {
            const float p = w * (float)dyr[d] * (xr[d] * rs);
            if (part) lds[d] += p;
            s2 += p * g[d];
        }
        const float m2 = wave_sum_f32(s2) / (float)D;
        float* dxr = dx + (size_t)r * D;
        for (int d = lane; d < D; d += WAVE) {
            float v = rs * (w * (float)dyr[d] * g[d] - (xr[d] * rs) * m2);
            if (acc) v += dxr[d];
            dxr[d] = v;
        }
    }
    if (part)
        for (int d = lane; d < D; d += WAVE) part[(size_t)blockIdx.x * D + d] = lds[d];
}
extern "C" __global__ __launch_bounds__(WAVE)
void ft_rmsnorm_bwd_f32(const float* dy, const float* x, const float* g, const float* rstd, const float* row_w,
                        const float* scale, float* dx, float* part, int rows, int D, int chunk, int acc) {
    ft_rmsnorm_bwd(dy, x, g, rstd, row_w, scale, dx, part, rows, D, chunk, acc);
}
extern "C" __global__ __launch_bounds__(WAVE)
void ft_rmsnorm_bwd_f16(const half_t* dy, const float* x, const float* g, const float* rstd, const float* row_w,
                        const float* scale, float* dx, float* part, int rows, int D, int chunk, int acc) {
    ft_rmsnorm_bwd(dy, x, g, rstd, row_w, scale, dx, part, rows, D, chunk, acc);
}

// ---- Partial column sums of x [rows, D]: part[blockIdx.x, d] ----
// Same chunking and LDS use as ft_rmsnorm_bwd.
extern "C" __global__ __launch_bounds__(WAVE)
void ft_colsum_part(const float* __restrict__ x, float* __restrict__ part, int rows, int D, int chunk) {
    extern __shared__ float lds[];
    const int lane = threadIdx.x;
    for (int d = lane; d < D; d += WAVE) lds[d] = 0.f;
    const int r0 = blockIdx.x * chunk, r1 = min(r0 + chunk, rows);
    for (int r = r0; r < r1; r++)
        for (int d = lane; d < D; d += WAVE) lds[d] += x[(size_t)r * D + d];
    for (int d = lane; d < D; d += WAVE) part[(size_t)blockIdx.x * D + d] = lds[d];
}

// ---- dst[c] (acc ? += : =) sum_{k < nb} part[k, c], one wave per column ----
FT_KERNEL void ft_reduce_part(const float* __restrict__ part, float* __restrict__ dst, int nb, int D, int acc) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wpb = blockDim.x / WAVE;
    for (int c = blockIdx.x * wpb + threadIdx.x / WAVE; c < D; c += gridDim.x * wpb) {
        float v = 0.f;
        for (int k = lane; k < nb; k += WAVE) v += part[(size_t)k * D + c];
        v = wave_sum_f32(v);
        if (lane == 0) dst[c] = acc ? dst[c] + v : v;
    }
}

// ---- SwiGLU on the joint [gate | up] projection: h = silu(gate) * up ----
template <class E>
FT_INLINE void ft_swiglu(const E* __restrict__ gu, E* __restrict__ h, int N, int F) {
    GS_LOOP_VEC4(i, N * F) {
        const E* r = gu + (size_t)(i / F) * 2 * F + i % F;
        const float4 g = load4(r), u = load4(r + F);
        store4(h + i, {g.x / (1.f + expf(-g.x)) * u.x, g.y / (1.f + expf(-g.y)) * u.y,
                       g.z / (1.f + expf(-g.z)) * u.z, g.w / (1.f + expf(-g.w)) * u.w});
    }
}
FT_KERNEL void ft_swiglu_f32(const float* gu, float* h, int N, int F) { ft_swiglu(gu, h, N, F); }
FT_KERNEL void ft_swiglu_f16(const half_t* gu, half_t* h, int N, int F) { ft_swiglu(gu, h, N, F); }

// ---- SwiGLU backward IN PLACE: [gate | up] becomes [d_gate | d_up] ----
//   d_up = dh * silu(gate);  d_gate = dh * up * s * (1 + gate * (1 - s)), s = sigmoid(gate)
template <class E>
FT_INLINE void ft_swiglu_bwd(E* __restrict__ gu, const E* __restrict__ dh, int N, int F) {
    GS_LOOP_VEC4(i, N * F) {
        E* r = gu + (size_t)(i / F) * 2 * F + i % F;
        const float4 g = load4(r), u = load4(r + F), d = load4(dh + i);
        const float s0 = 1.f / (1.f + expf(-g.x)), s1 = 1.f / (1.f + expf(-g.y));
        const float s2 = 1.f / (1.f + expf(-g.z)), s3 = 1.f / (1.f + expf(-g.w));
        store4(r, {d.x * u.x * s0 * (1.f + g.x * (1.f - s0)), d.y * u.y * s1 * (1.f + g.y * (1.f - s1)),
                   d.z * u.z * s2 * (1.f + g.z * (1.f - s2)), d.w * u.w * s3 * (1.f + g.w * (1.f - s3))});
        store4(r + F, {d.x * g.x * s0, d.y * g.y * s1, d.z * g.z * s2, d.w * g.w * s3});
    }
}
FT_KERNEL void ft_swiglu_bwd_f32(float* gu, const float* dh, int N, int F) { ft_swiglu_bwd(gu, dh, N, F); }
FT_KERNEL void ft_swiglu_bwd_f16(half_t* gu, const half_t* dh, int N, int F) { ft_swiglu_bwd(gu, dh, N, F); }

// ---- Cross-entropy of a slice of rows, one wave per row ----
// logits [R, V] holds rows row0 .. row0 + R. loss_rows[row0 + r] = l_n (nats).
// grad != 0: logits are overwritten by d(l_n)/d(logits) = p - onehot(target),
// with no weight and no normalisation.
template <class E>
FT_INLINE void ft_ce(E* __restrict__ logits, const int* __restrict__ tok, const int* __restrict__ starts,
                     float* __restrict__ loss_rows, int row0, int R, int T, int V, int grad) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wpb = blockDim.x / WAVE;
    for (int r = blockIdx.x * wpb + threadIdx.x / WAVE; r < R; r += gridDim.x * wpb) {
        const int n = row0 + r;
        E* x = logits + (size_t)r * V;
        const int t = tok[(size_t)starts[n / T] + n % T + 1];
        float m = -INFINITY;
        for (int c = lane; c < V; c += WAVE) m = fmaxf(m, (float)x[c]);
        m = wave_max_f32(m);
        float s = 0.f;
        for (int c = lane; c < V; c += WAVE) s += expf((float)x[c] - m);
        s = wave_sum_f32(s);
        if (lane == (t % WAVE)) loss_rows[n] = (m + logf(s)) - (float)x[t];
        if (grad) {
            const float inv = 1.f / s;
            for (int c = lane; c < V; c += WAVE)
                x[c] = (E)(expf((float)x[c] - m) * inv - (c == t ? 1.f : 0.f));
        }
    }
}
FT_KERNEL void ft_ce_f32(float* logits, const int* tok, const int* starts, float* loss_rows,
                         int row0, int R, int T, int V, int grad) {
    ft_ce(logits, tok, starts, loss_rows, row0, R, T, V, grad);
}
FT_KERNEL void ft_ce_f16(half_t* logits, const int* tok, const int* starts, float* loss_rows,
                         int row0, int R, int T, int V, int grad) {
    ft_ce(logits, tok, starts, loss_rows, row0, R, T, V, grad);
}

// ---- Default row weights: w[n] = 1 if the TARGET token of row n is trained on ----
// mask: one byte per element of `tok` (NULL: every token counts).
FT_KERNEL void ft_default_weights(const unsigned char* __restrict__ mask, const int* __restrict__ starts,
                                  float* __restrict__ w, int N, int T) {
    GS_LOOP(n, N) w[n] = mask ? (float)mask[(size_t)starts[n / T] + n % T + 1] : 1.f;
}

// ---- state[0] += sum_n w_n * l_n, state[1] += sum_n w_n (acc = 0: =) ----
// One block: the partition of the sums is fixed.
FT_KERNEL void ft_loss_stats(const float* __restrict__ loss_rows, const float* __restrict__ w,
                             float* __restrict__ state, int N, int acc) {
    __shared__ float sh[32];
    if (blockIdx.x != 0) return;
    float sl = 0.f, sw = 0.f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) { sl += w[n] * loss_rows[n]; sw += w[n]; }
    sl = block_sum_f32(sl, sh);
    __syncthreads();
    sw = block_sum_f32(sw, sh);
    if (threadIdx.x == 0) {
        state[0] = acc ? state[0] + sl : sl;
        state[1] = acc ? state[1] + sw : sw;
    }
}

// ---- y[n, :] = w[n] * x[n, :] ----
FT_KERNEL void ft_scale_rows(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int rows, int D) {
    GS_LOOP(i, rows * D) y[i] = w[i / D] * x[i];
}

// ---- Casts between F32 and F16 ----
FT_KERNEL void ft_f32_to_f16(const float* __restrict__ x, half_t* __restrict__ y, int n) {
    GS_LOOP_VEC4(i, n) store4(y + i, load4(x + i));
}
FT_KERNEL void ft_f16_to_f32(const half_t* __restrict__ x, float* __restrict__ y, int n) {
    GS_LOOP_VEC4(i, n) store4(y + i, load4(x + i));
}

// ============================================================================
// Optimizer over the flat arena of trainable parameters: three launches.
// `mask` (may be NULL) has one byte per element: 0 = structural zero, never
// updated and left out of the gradient norm.
// ============================================================================

// ---- part[blk] = sum over the block's CHUNK elements of g^2 ----
FT_KERNEL void ft_flat_sumsq(const float* __restrict__ g, const unsigned char* __restrict__ mask,
                   float* __restrict__ part, int n, int chunk) {
    __shared__ float sh[32];
    const int i0 = blockIdx.x * chunk, i1 = min(i0 + chunk, n);
    float ss = 0.f;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float v = mask && !mask[i] ? 0.f : g[i];
        ss += v * v;
    }
    ss = block_sum_f32(ss, sh);
    if (threadIdx.x == 0) part[blockIdx.x] = ss;
}

// ---- Normalisation, clip scale, Adam step counter, step record ----
// opt = [factor * clip scale, step_size, sqrt(bc2), decay, active]
// ring[slot] = [sum w*l, sum w, gradient norm, clip scale, lr, adam step, gradient scale, 0]
// A step whose weights add up to 0 does not advance Adam. A non-finite
// gradient norm does not either (record: clip scale 0) and halves the gradient
// scale state[2], which the backward of the final norm multiplies in (F16 range).
FT_KERNEL void ft_opt_prepare(const float* __restrict__ part, float* __restrict__ state,
                    float* __restrict__ step, float* __restrict__ opt, float* __restrict__ ring,
                    int np, float lr, float clip, float b1, float b2, float wd) {
    __shared__ float sh[32];
    if (blockIdx.x != 0) return;
    float s = 0.f;
    for (int i = threadIdx.x; i < np; i += blockDim.x) s += part[i];
    s = block_sum_f32(s, sh);
    if (threadIdx.x != 0) return;
    const float factor = state[1] > 0.f ? 1.f / (state[1] * state[2]) : 0.f;
    const float nrm = sqrtf(s) * factor;
    const bool finite = nrm < INFINITY;
    const bool active = factor > 0.f && finite;
    if (!finite) state[2] *= 0.5f;
    const float cs = !active ? 0.f : (clip > 0.f && nrm > clip ? clip / (nrm + 1e-6f) : 1.f);
    if (active) step[0] += 1.f;
    const float t = step[0];
    opt[0] = factor * cs;
    opt[1] = lr / (1.f - powf(b1, t));
    opt[2] = sqrtf(1.f - powf(b2, t));
    opt[3] = 1.f - lr * wd;
    opt[4] = active ? 1.f : 0.f;
    ring[0] = state[0];
    ring[1] = state[1];
    ring[2] = nrm;
    ring[3] = cs;
    ring[4] = lr;
    ring[5] = t;
    ring[6] = state[2];
    ring[7] = 0.f;
}

// ---- AdamW; weight decay on the first n_decay elements only ----
FT_KERNEL void ft_flat_adamw(float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
                   const unsigned char* __restrict__ mask, const float* __restrict__ opt,
                   int n, int n_decay, float b1, float b2, float eps) {
    if (opt[4] == 0.f) return;
    const float factor = opt[0], step_size = opt[1], sbc2 = opt[2], decay = opt[3];
    GS_LOOP(i, n) {
        if (mask && !mask[i]) continue;
        const float gi = g[i] * factor;
        const float mi = b1 * m[i] + (1.f - b1) * gi;
        const float vi = b2 * v[i] + (1.f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        p[i] = (i < n_decay ? p[i] * decay : p[i]) - step_size * mi / (sqrtf(vi) / sbc2 + eps);
    }
}

// ============================================================================
// Token-level alarm: weights from a frozen reference model.
// The signal never reads the target token, so the weights cannot tilt the
// probabilities the model learns.
// ============================================================================

// ---- Per-row comparison of two prediction slices, one wave per row ----
// stu, ref [R, V]: logits of the student and of the reference for the same rows.
// kl[row0 + r] = KL(reference || student), hs / hr = entropies, in nats
// (hs and hr may be NULL).
template <class E>
FT_INLINE void ft_signal(const E* __restrict__ stu, const E* __restrict__ ref, float* __restrict__ kl,
                         float* __restrict__ hs, float* __restrict__ hr, int row0, int R, int V) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wpb = blockDim.x / WAVE;
    for (int r = blockIdx.x * wpb + threadIdx.x / WAVE; r < R; r += gridDim.x * wpb) {
        const E* a = stu + (size_t)r * V;
        const E* b = ref + (size_t)r * V;
        float ma = -INFINITY, mb = -INFINITY;
        for (int c = lane; c < V; c += WAVE) { ma = fmaxf(ma, (float)a[c]); mb = fmaxf(mb, (float)b[c]); }
        ma = wave_max_f32(ma);
        mb = wave_max_f32(mb);
        // za = sum e^a, zb = sum e^b, aa = sum e^a a, ba = sum e^b a, bb = sum e^b b (a, b: logit - maximum)
        float za = 0.f, zb = 0.f, aa = 0.f, ba = 0.f, bb = 0.f;
        for (int c = lane; c < V; c += WAVE) {
            const float x = (float)a[c] - ma, y = (float)b[c] - mb;
            const float p = expf(x), q = expf(y);
            za += p; zb += q; aa += p * x; ba += q * x; bb += q * y;
        }
        za = wave_sum_f32(za); zb = wave_sum_f32(zb);
        aa = wave_sum_f32(aa); ba = wave_sum_f32(ba); bb = wave_sum_f32(bb);
        if (lane == 0) {
            const float la = logf(za), lb = logf(zb);
            kl[row0 + r] = (bb - ba) / zb - lb + la;
            if (hs) hs[row0 + r] = la - aa / za;
            if (hr) hr[row0 + r] = lb - bb / zb;
        }
    }
}
FT_KERNEL void ft_signal_f32(const float* stu, const float* ref, float* kl, float* hs, float* hr, int row0, int R, int V) {
    ft_signal(stu, ref, kl, hs, hr, row0, R, V);
}
FT_KERNEL void ft_signal_f16(const half_t* stu, const half_t* ref, float* kl, float* hs, float* hr, int row0, int R, int V) {
    ft_signal(stu, ref, kl, hs, hr, row0, R, V);
}

// ---- Alarm weights: w[n] *= gain where signal[n] > running mean ----
// alarm = [running mean, started, rows raised in this step, mean signal of this step]
// The threshold is the mean BEFORE this step. warmup != 0: nothing is raised
// and the running mean is set to the mean of the step. first != 0: first
// micro-batch of a step (restarts the count). Rows with w = 0 do not count.
FT_KERNEL void ft_alarm_weights(const float* __restrict__ signal, float* __restrict__ w, float* __restrict__ alarm,
                                int N, float gain, float alpha, int warmup, int first) {
    __shared__ float sh[32];
    if (blockIdx.x != 0) return;
    const float thr = alarm[0];
    const bool gate = !warmup && alarm[1] != 0.f;
    __syncthreads();
    float ss = 0.f, sn = 0.f, up = 0.f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        if (w[n] == 0.f) continue;
        ss += signal[n];
        sn += 1.f;
        if (gate && signal[n] > thr) { w[n] *= gain; up += 1.f; }
    }
    ss = block_sum_f32(ss, sh);
    __syncthreads();
    sn = block_sum_f32(sn, sh);
    __syncthreads();
    up = block_sum_f32(up, sh);
    if (threadIdx.x == 0 && sn > 0.f) {
        const float mean = ss / sn;
        alarm[0] = gate ? alpha * mean + (1.f - alpha) * thr : mean;
        alarm[1] = 1.f;
        alarm[2] = first ? up : alarm[2] + up;
        alarm[3] = mean;
    }
}

// Random key of row n; ties are broken by the row number.
FT_INLINE unsigned int ft_key(unsigned int seed, unsigned int n) {
    unsigned int h = seed ^ (n * 0x9E3779B9u);
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}

// ---- Random control: w[n] *= gain at exactly `count` random rows with w > 0 ----
// A row is chosen when fewer than `count` rows have a smaller key. One wave per
// row; the choice depends on seed and N only. `chosen` [N] receives the flags,
// so that the weights are not changed while other waves read them.
FT_KERNEL void ft_random_rows(const float* __restrict__ w, float* __restrict__ chosen, int N, int count, unsigned int seed) {
    const int lane = threadIdx.x & (WAVE - 1);
    const int wpb = blockDim.x / WAVE;
    for (int n = blockIdx.x * wpb + threadIdx.x / WAVE; n < N; n += gridDim.x * wpb) {
        const unsigned int key = ft_key(seed, n);
        float below = 0.f;
        for (int m = lane; m < N; m += WAVE) {
            const unsigned int k = ft_key(seed, m);
            if (w[m] != 0.f && (k < key || (k == key && m < n))) below += 1.f;
        }
        below = wave_sum_f32(below);
        if (lane == 0) chosen[n] = w[n] != 0.f && below < (float)count ? 1.f : 0.f;
    }
}

FT_KERNEL void ft_raise_rows(float* __restrict__ w, const float* __restrict__ chosen, int N, float gain) {
    GS_LOOP(n, N) if (chosen[n] != 0.f) w[n] *= gain;
}
