// brasa_arch.hip — Architecture pieces on top of the whole-batch BRASA step
// (arch.rs). Rows n = b * T + t, as in brasa_batch.hip.
//
// Host tables (side.rs): one record of `rec` u16 values per window. The record
// of sample b of this batch is side[(first + b) * rec], first = ctl[SLOT] * B in
// training (one batch per step of the window), 0 without ctl.
//
// Deterministic: fixed order, no atomics; grids depend on the problem size only.
#include "common.h"
#include "half.h"

#define AR_INLINE __device__ __forceinline__
#define AR_CTL_SLOT 3
#define AR_NO_BLOCK 0xFFFF

AR_INLINE const unsigned short* ar_side(const unsigned short* side, const int* ctl, int B, int rec) {
    return side + (ctl ? (size_t)ctl[AR_CTL_SLOT] * B * rec : 0);
}

// ============================================================================
// Copier: q = (1 - g) * softmax(logits) + g * C
// ============================================================================
// C(y) = sum of the lengths of the candidates that propose y / sum of all lengths.
// g = sigmoid(s), s = b2 + sum_k w2[k] h[k], h[k] = tanh(b1[k] + sum_j w1[k][j] f[j])
//   f0 = longest match / 64       f1 = log2(longest / 8) / 3
//   f2 = largest C(y) (agreement) f3 = candidates / 4
//   f4 = entropy of the model's distribution / ln 256
// A row without candidates has g = 0: the plain cross-entropy.
#define CP_CAND 4
#define CP_F 5
#define CP_H 8
#define CP_PARAMS (CP_H * CP_F + CP_H + CP_H + 1)   // w1 [H, F] | b1 [H] | w2 [H] | b2
#define CP_REC 16                                    // row record: dL/ds | f [F] | h [H] | unused
#define CP_LN256 5.545177444479562f

template <class S>
AR_INLINE void cp_mix(typename S::T* __restrict__ logits, const unsigned char* __restrict__ tgt,
                      const int* __restrict__ ctl, const unsigned short* __restrict__ side0,
                      const float* __restrict__ w, float* __restrict__ loss_rows,
                      typename S::T* __restrict__ dlogits, float* __restrict__ record,
                      const float* __restrict__ ls, int B, int T, int stride, int rec, float scale) {
    const int V = 256;
    if (ls) scale *= ls[0];
    const unsigned char* tb = tgt + (ctl ? (size_t)ctl[4] * stride : 0);
    const unsigned short* side = ar_side(side0, ctl, B, rec);
    const int lane = threadIdx.x & (WAVE - 1);
    const int wpb = blockDim.x / WAVE;
    for (int row = blockIdx.x * wpb + threadIdx.x / WAVE; row < B * T; row += gridDim.x * wpb) {
        const int b = row / T, pos = row % T;
        typename S::T* x = logits + (size_t)row * V;
        const int t = tb[(size_t)b * stride + pos];
        float m = -INFINITY;
        for (int c = lane; c < V; c += WAVE) m = fmaxf(m, S::load(x + c));
        m = wave_max_f32(m);
        float z = 0.f;
        for (int c = lane; c < V; c += WAVE) z += expf(S::load(x + c) - m);
        z = wave_sum_f32(z);
        const unsigned short* cand = side + (size_t)b * rec + (size_t)pos * CP_CAND;
        const float inv = 1.f / z;
        float* r = record ? record + (size_t)row * CP_REC : nullptr;

        int byte[CP_CAND], total = 0, n = 0;
        float share[CP_CAND];
        for (int k = 0; k < CP_CAND; k++) {
            const int v = cand[k], len = v >> 8;
            byte[k] = len ? (v & 255) : -1;
            share[k] = (float)len;
            total += len;
            n += len > 0;
        }
        if (n == 0) {
            // Same arithmetic as bb_ce.
            if (lane == (t % WAVE)) loss_rows[row] = (m + logf(z)) - S::load(x + t);
            if (dlogits) {
                typename S::T* dx = dlogits + (size_t)row * V;
                for (int c = lane; c < V; c += WAVE) {
                    float p = expf(S::load(x + c) - m) * inv;
                    S::store(dx + c, scale * (p - (c == t ? 1.f : 0.f)));
                }
                for (int k = lane; k < CP_REC; k += WAVE) r[k] = 0.f;
            }
            continue;
        }
        const float logz = m + logf(z);
        float ent = 0.f;
        for (int c = lane; c < V; c += WAVE) {
            const float lp = S::load(x + c) - logz;
            ent -= expf(lp) * lp;
        }
        ent = wave_sum_f32(ent);

        const float longest = share[0];
        float agree = 0.f, cy = 0.f;
        for (int k = 0; k < CP_CAND; k++) share[k] /= (float)total;
        for (int k = 0; k < CP_CAND; k++) {
            float s = 0.f;
            for (int j = 0; j < CP_CAND; j++) s += byte[j] == byte[k] && byte[k] >= 0 ? share[j] : 0.f;
            agree = fmaxf(agree, s);
            if (byte[k] == t) cy = s;
        }
        const float f[CP_F] = {longest / 64.f, log2f(longest / 8.f) / 3.f, agree, (float)n / CP_CAND, ent / CP_LN256};
        const float *b1 = w + CP_H * CP_F, *w2 = b1 + CP_H;
        float h[CP_H], s = w2[CP_H], ds_dent = 0.f;
        for (int k = 0; k < CP_H; k++) {
            float a = b1[k];
            for (int j = 0; j < CP_F; j++) a += w[k * CP_F + j] * f[j];
            h[k] = tanhf(a);
            s += w2[k] * h[k];
            ds_dent += w2[k] * (1.f - h[k] * h[k]) * w[k * CP_F + CP_F - 1];
        }
        ds_dent /= CP_LN256;
        const float g = 1.f / (1.f + expf(-s)), keep = 1.f / (1.f + expf(s));   // keep = 1 - g

        // Target byte: every lane computes the same scalars.
        const float lpy = S::load(x + t) - logz, py = expf(lpy);
        float loss, own, ds;   // own = (1 - g) p_y / q, ds = dL/ds
        if (cy > 0.f) {
            const float q = keep * py + g * cy;
            loss = -logf(q);
            own = keep * py / q;
            ds = g * keep * (py - cy) / q;
        } else {
            loss = -lpy + log1pf(expf(s));          // -log(1 - g)
            if (s > 30.f) loss = -lpy + s;
            own = 1.f;
            ds = g;
        }
        if (lane == 0) loss_rows[row] = loss;
        if (dlogits) {
            typename S::T* dx = dlogits + (size_t)row * V;
            for (int c = lane; c < V; c += WAVE) {
                const float lp = S::load(x + c) - logz, p = expf(lp);
                const float d = own * (p - (c == t ? 1.f : 0.f)) - ds * ds_dent * p * (lp + ent);
                S::store(dx + c, scale * d);
            }
            if (lane == 0) {
                r[0] = scale * ds;
                for (int j = 0; j < CP_F; j++) r[1 + j] = f[j];
                for (int k = 0; k < CP_H; k++) r[1 + CP_F + k] = h[k];
            }
        } else {
            // Readers of the logits get log q: its softmax is q.
            for (int c = lane; c < V; c += WAVE) {
                float q = keep * expf(S::load(x + c) - logz);
                for (int k = 0; k < CP_CAND; k++) q += byte[k] == c ? g * share[k] : 0.f;
                S::store(x + c, logf(fmaxf(q, 1e-38f)));
            }
        }
    }
}

// ---- part[blk, j] = sum over the block's `chunk` rows of w_sample * dL/dw[j] ----
// One thread per parameter. sw (may be NULL) [B]: backward weight per sample.
extern "C" __global__ __launch_bounds__(64)
void cp_grad_part(const float* __restrict__ record, const float* __restrict__ w, const float* __restrict__ sw,
                  float* __restrict__ part, int N, int T, int chunk) {
    const int j = threadIdx.x;
    if (j >= CP_PARAMS) return;
    const float* w2 = w + CP_H * CP_F + CP_H;
    // Hidden unit and input of parameter j; -1 = not used by it.
    const int hid = j < CP_H * CP_F ? j / CP_F : (j - CP_H * CP_F) % CP_H;
    const int kind = j < CP_H * CP_F ? 0 : (j < CP_H * CP_F + CP_H ? 1 : (j < CP_PARAMS - 1 ? 2 : 3));
    float s = 0.f;
    const int r1 = min((int)(blockIdx.x + 1) * chunk, N);
    for (int r = blockIdx.x * chunk; r < r1; r++) {
        const float* e = record + (size_t)r * CP_REC;
        float d = e[0];
        if (sw) d *= sw[r / T];
        const float h = e[1 + CP_F + hid];
        if (kind == 3) s += d;
        else if (kind == 2) s += d * h;
        else {
            d *= w2[hid] * (1.f - h * h);
            s += kind == 1 ? d : d * e[1 + j % CP_F];
        }
    }
    part[(size_t)blockIdx.x * CP_PARAMS + j] = s;
}

// ---- out[j] = sum_k part[k, j], one thread per j ----
extern "C" __global__ __launch_bounds__(64)
void cp_grad_sum(const float* __restrict__ part, float* __restrict__ out, int nb) {
    const int j = threadIdx.x;
    if (blockIdx.x != 0 || j >= CP_PARAMS) return;
    float s = 0.f;
    for (int k = 0; k < nb; k++) s += part[(size_t)k * CP_PARAMS + j];
    out[j] = s;
}

// ---- Kernels per storage format ----
#define AR_KERNEL extern "C" __global__ __launch_bounds__(256, 4)
#define AR_FORMATS(X, S)                                                                               \
AR_KERNEL void cp_mix_##X(S::T* __restrict__ logits, const unsigned char* __restrict__ tgt,            \
        const int* __restrict__ ctl, const unsigned short* __restrict__ side, const float* __restrict__ w, \
        float* __restrict__ loss_rows, S::T* __restrict__ dlogits, float* __restrict__ record,         \
        const float* __restrict__ ls, int B, int T, int stride, int rec, float scale) {                \
    cp_mix<S>(logits, tgt, ctl, side, w, loss_rows, dlogits, record, ls, B, T, stride, rec, scale);    \
}
AR_FORMATS(f32, StoreF32)
AR_FORMATS(f16, StoreF16)
AR_FORMATS(bf16, StoreBf16)
