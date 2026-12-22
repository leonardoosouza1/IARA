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

// ============================================================================
// Bank copier: q = (1 - g) * softmax(logits) + g * C, C from the byte bank (bank_mix.rs)
// ============================================================================
// Record of a position (BK_W u16): byte_k | 0x100 (x4, 0 = unused), share_k * 65535 (x4),
// rest * 65535, match length, log2(n) * 1024, distinct-document share * 65535, distinct next bytes;
// length 0 = no match.
// C(y) = share_k for the four bytes, rest / (256 - used) for every other byte.
// The gate is the copier's (same parameters, same record, same cp_grad_part/cp_grad_sum), with
//   f0 = match length / 64       f1 = log2(occurrences) / 24
//   f2 = distinct-document share f3 = largest share
//   f4 = entropy of the model's distribution / ln 256
#define BK_W 13
template <class S>
AR_INLINE void bk_mix(typename S::T* __restrict__ logits, const unsigned char* __restrict__ tgt,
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
        const unsigned short* e = side + (size_t)b * rec + (size_t)pos * BK_W;
        const float inv = 1.f / z;
        float* r = record ? record + (size_t)row * CP_REC : nullptr;
        if (e[9] == 0) {
            // No match: same arithmetic as bb_ce.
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
        int byte[4], used = 0;
        float share[4], top = 0.f;
        for (int k = 0; k < 4; k++) {
            byte[k] = (e[k] & 0x100) ? (e[k] & 255) : -1;
            share[k] = byte[k] >= 0 ? (float)e[4 + k] * (1.f / 65535.f) : 0.f;
            used += byte[k] >= 0;
            top = fmaxf(top, share[k]);
        }
        const float other = (float)e[8] * (1.f / 65535.f) / (float)(V - used);
        const float logz = m + logf(z);
        float ent = 0.f;
        for (int c = lane; c < V; c += WAVE) {
            const float lp = S::load(x + c) - logz;
            ent -= expf(lp) * lp;
        }
        ent = wave_sum_f32(ent);
        const float f[CP_F] = {(float)e[9] / 64.f, (float)e[10] * (1.f / 1024.f) / 24.f, (float)e[11] * (1.f / 65535.f), top, ent / CP_LN256};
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
        float cy = other;
        for (int k = 0; k < 4; k++) if (byte[k] == t) cy = share[k];
        const float lpy = S::load(x + t) - logz, py = expf(lpy);
        float loss, own, ds;   // own = (1 - g) p_y / q, ds = dL/ds
        const float q = keep * py + g * cy;
        if (q > 0.f) {
            loss = -logf(q);
            own = keep * py / q;
            ds = g * keep * (py - cy) / q;
        } else {
            loss = -lpy + log1pf(expf(s));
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
                float cq = other;
                for (int k = 0; k < 4; k++) if (byte[k] == c) cq = share[k];
                const float qc = keep * expf(S::load(x + c) - logz) + g * cq;
                S::store(x + c, logf(fmaxf(qc, 1e-38f)));
            }
        }
    }
}

// ============================================================================
// Bank residual: logits' = logits + alpha * ln B, plain cross-entropy on logits'
// ============================================================================
// B(y) = (n C(y) + d / 256) / (n + d): Witten-Bell smoothing of the bank counts toward the uniform
// distribution (n occurrences, d distinct next bytes, C as in bk_mix). Rows without a match keep the
// logits. The network gets the gradient of the cross-entropy of the sum, so where the bank already
// gives the byte a high probability little is left for the weights. In evaluation the logits are
// replaced by logits' (their softmax is the system's distribution). No trained parameter: the
// copier's record is zeroed, its gate gets no gradient.
template <class S>
AR_INLINE float bk_res_shift(const unsigned short* e, int c, const int* byte, const float* share, float other,
                             float n, float d, float alpha) {
    float cq = other;
    for (int k = 0; k < 4; k++) if (byte[k] == c) cq = share[k];
    return alpha * logf((n * cq + d * (1.f / 256.f)) / (n + d));
}

template <class S>
AR_INLINE void bk_res(typename S::T* __restrict__ logits, const unsigned char* __restrict__ tgt,
                      const int* __restrict__ ctl, const unsigned short* __restrict__ side0,
                      float* __restrict__ loss_rows, typename S::T* __restrict__ dlogits, float* __restrict__ record,
                      const float* __restrict__ ls, int B, int T, int stride, int rec, float scale, float alpha) {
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
        const unsigned short* e = side + (size_t)b * rec + (size_t)pos * BK_W;
        const bool on = e[9] != 0;
        int byte[4], used = 0;
        float share[4];
        for (int k = 0; k < 4; k++) {
            byte[k] = (e[k] & 0x100) ? (e[k] & 255) : -1;
            share[k] = byte[k] >= 0 ? (float)e[4 + k] * (1.f / 65535.f) : 0.f;
            used += byte[k] >= 0;
        }
        const float other = (float)e[8] * (1.f / 65535.f) / (float)(V - used);
        const float n = exp2f((float)e[10] * (1.f / 1024.f)), d = (float)max(1, (int)e[12]);
        float m = -INFINITY;
        for (int c = lane; c < V; c += WAVE) {
            const float v = S::load(x + c) + (on ? bk_res_shift<S>(e, c, byte, share, other, n, d, alpha) : 0.f);
            m = fmaxf(m, v);
        }
        m = wave_max_f32(m);
        float z = 0.f;
        for (int c = lane; c < V; c += WAVE)
            z += expf(S::load(x + c) + (on ? bk_res_shift<S>(e, c, byte, share, other, n, d, alpha) : 0.f) - m);
        z = wave_sum_f32(z);
        const float logz = m + logf(z);
        const float yt = S::load(x + t) + (on ? bk_res_shift<S>(e, t, byte, share, other, n, d, alpha) : 0.f);
        if (lane == 0) loss_rows[row] = logz - yt;
        if (dlogits) {
            typename S::T* dx = dlogits + (size_t)row * V;
            for (int c = lane; c < V; c += WAVE) {
                const float p = expf(S::load(x + c) + (on ? bk_res_shift<S>(e, c, byte, share, other, n, d, alpha) : 0.f) - logz);
                S::store(dx + c, scale * (p - (c == t ? 1.f : 0.f)));
            }
            if (record) for (int k = lane; k < CP_REC; k += WAVE) record[(size_t)row * CP_REC + k] = 0.f;
        } else if (on) {
            for (int c = lane; c < V; c += WAVE)
                S::store(x + c, S::load(x + c) + bk_res_shift<S>(e, c, byte, share, other, n, d, alpha));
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

// ============================================================================
// Scales: rows of level l (R0 per window) <-> blocks of level l + 1 (R1 per window)
// ============================================================================
// closed[r] = blocks closed at or before row r; end[m] = row that closes block m,
// AR_NO_BLOCK if the window does not contain it. Valid blocks come first, so a
// causal layer over the blocks never lets a valid one read an invalid one.
struct ArLink {
    const unsigned short *closed, *end;
    int R1;
    AR_INLINE ArLink(const unsigned short* rec, int at_closed, int at_end, int R1_)
        : closed(rec + at_closed), end(rec + at_end), R1(R1_) {}
    AR_INLINE bool valid(int m) const { return m < R1 && end[m] != AR_NO_BLOCK; }
    AR_INLINE int first(int m) const { return m > 0 ? end[m - 1] + 1 : 0; }
};

AR_INLINE float4 ar_add4(float4 a, float4 b) { return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
AR_INLINE float4 ar_mul4(float4 a, float f) { return {a.x * f, a.y * f, a.z * f, a.w * f}; }

// ---- Up: last[b, m] = x[end_m], mean[b, m] = mean of x over the block; zeros if invalid ----
template <class S>
AR_INLINE void ar_up(const typename S::T* __restrict__ x, const int* __restrict__ ctl, const unsigned short* __restrict__ side0,
                     typename S::T* __restrict__ last, float* __restrict__ mean,
                     int B, int R0, int R1, int D, int rec, int at_closed, int at_end) {
    const unsigned short* side = ar_side(side0, ctl, B, rec);
    GS_LOOP_VEC4(i, B * R1 * D) {
        const int c = i % D, r = i / D, b = r / R1, m = r % R1;
        const ArLink k(side + (size_t)b * rec, at_closed, at_end, R1);
        float4 l = {0.f, 0.f, 0.f, 0.f}, s = l;
        if (k.valid(m)) {
            const int r0 = k.first(m), r1 = k.end[m];
            for (int q = r0; q <= r1; q++) {
                l = S::load4(x + ((size_t)b * R0 + q) * D + c);
                s = ar_add4(s, l);
            }
            s = ar_mul4(s, 1.f / (float)(r1 - r0 + 1));
        }
        S::store4(last + i, l);
        store_float4(mean + i, s);
    }
}

// ---- Backward of ar_up: dx of every row; rows of no closed block get zero ----
template <class S>
AR_INLINE void ar_up_bwd(const typename S::T* __restrict__ dlast, const float* __restrict__ dmean,
                         const int* __restrict__ ctl, const unsigned short* __restrict__ side0, typename S::T* __restrict__ dx,
                         int B, int R0, int R1, int D, int rec, int at_closed, int at_end) {
    const unsigned short* side = ar_side(side0, ctl, B, rec);
    GS_LOOP_VEC4(i, B * R0 * D) {
        const int c = i % D, n = i / D, b = n / R0, r = n % R0;
        const ArLink k(side + (size_t)b * rec, at_closed, at_end, R1);
        const int m = r > 0 ? k.closed[r - 1] : 0;      // the block that row r belongs to
        float4 v = {0.f, 0.f, 0.f, 0.f};
        if (k.valid(m)) {
            const size_t o = ((size_t)b * R1 + m) * D + c;
            v = ar_mul4(load_float4(dmean + o), 1.f / (float)(k.end[m] - k.first(m) + 1));
            if (k.end[m] == r) v = ar_add4(v, S::load4(dlast + o));
        }
        S::store4(dx + i, v);
    }
}

// ---- Down: y[r] = x[r] + w[last block closed at or before r] ----
template <class S>
AR_INLINE void ar_down(const float* __restrict__ x, const typename S::T* __restrict__ w,
                       const int* __restrict__ ctl, const unsigned short* __restrict__ side0, float* __restrict__ y,
                       int B, int R0, int R1, int D, int rec, int at_closed) {
    const unsigned short* side = ar_side(side0, ctl, B, rec);
    GS_LOOP_VEC4(i, B * R0 * D) {
        const int c = i % D, n = i / D, b = n / R0, r = n % R0;
        const int m = side[(size_t)b * rec + at_closed + r];
        float4 v = load_float4(x + i);
        if (m > 0) v = ar_add4(v, S::load4(w + ((size_t)b * R1 + m - 1) * D + c));
        store_float4(y + i, v);
    }
}

// ---- Backward of ar_down: dw[m] = sum of dy over the rows that read block m ----
template <class S>
AR_INLINE void ar_down_bwd(const float* __restrict__ dy, const int* __restrict__ ctl, const unsigned short* __restrict__ side0,
                           typename S::T* __restrict__ dw, int B, int R0, int R1, int D, int rec, int at_closed, int at_end) {
    const unsigned short* side = ar_side(side0, ctl, B, rec);
    GS_LOOP_VEC4(i, B * R1 * D) {
        const int c = i % D, n = i / D, b = n / R1, m = n % R1;
        const ArLink k(side + (size_t)b * rec, at_closed, at_end, R1);
        float4 v = {0.f, 0.f, 0.f, 0.f};
        if (k.valid(m)) {
            const int stop = k.valid(m + 1) ? k.end[m + 1] : R0;
            for (int r = k.end[m]; r < stop; r++) v = ar_add4(v, load_float4(dy + ((size_t)b * R0 + r) * D + c));
        }
        S::store4(dw + i, v);
    }
}

// ============================================================================
// Liquid layer next to the attention: y = ga * (attn @ Wa^T) + gl * (liq @ Wl^T)
// ============================================================================
// The gains [D] multiply output channels, so they are folded into the two output
// matrices once per step, and their gradients follow from those of the folded
// matrices: dg[c] = sum_k dM[c, k] W[c, k], dW[c, k] = g[c] dM[c, k].

// ---- a += b ----
template <class S>
AR_INLINE void ar_add(typename S::T* __restrict__ a, const typename S::T* __restrict__ b, int N) {
    GS_LOOP_VEC4(i, N) S::store4(a + i, ar_add4(S::load4(a + i), S::load4(b + i)));
}

// ---- M[c, k] = g[c] W[c, k] for both matrices: Wa [D, Ka], Wl [D, Kl] ----
template <class S>
AR_INLINE void ar_fold_gains(const float* __restrict__ Wa, const float* __restrict__ ga, typename S::T* __restrict__ Ma,
                             const float* __restrict__ Wl, const float* __restrict__ gl, typename S::T* __restrict__ Ml,
                             int D, int Ka, int Kl) {
    const int na = D * Ka;
    GS_LOOP(i, na + D * Kl) {
        if (i < na) S::store(Ma + i, Wa[i] * ga[i / Ka]);
        else { const int e = i - na; S::store(Ml + e, Wl[e] * gl[e / Kl]); }
    }
}

// ---- In place: dM -> dW, and the gradients of the gains. One wave per row ----
extern "C" __global__ __launch_bounds__(256, 4)
void ar_gain_grad(const float* __restrict__ Wa, const float* __restrict__ ga, float* __restrict__ dWa, float* __restrict__ dga,
                  const float* __restrict__ Wl, const float* __restrict__ gl, float* __restrict__ dWl, float* __restrict__ dgl,
                  int D, int Ka, int Kl) {
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
    for (int i = blockIdx.x * wpb + threadIdx.x / WAVE; i < 2 * D; i += gridDim.x * wpb) {
        const int c = i % D;
        const bool liq = i >= D;
        const int K = liq ? Kl : Ka;
        const float* W = (liq ? Wl : Wa) + (size_t)c * K;
        float* dW = (liq ? dWl : dWa) + (size_t)c * K;
        const float g = (liq ? gl : ga)[c];
        float s = 0.f;
        for (int k = lane; k < K; k += WAVE) {
            const float d = dW[k];
            s += d * W[k];
            dW[k] = d * g;
        }
        s = wave_sum_f32(s);
        if (lane == 0) (liq ? dgl : dga)[c] = s;
    }
}

// ---- y[s] = sum_b x[b, s] ----
extern "C" __global__ __launch_bounds__(256, 4)
void ar_sum_rows(const float* __restrict__ x, float* __restrict__ y, int B, int S) {
    GS_LOOP(s, S) {
        float v = 0.f;
        for (int b = 0; b < B; b++) v += x[(size_t)b * S + s];
        y[s] = v;
    }
}

// ---- Kernels per storage format ----
#define AR_KERNEL extern "C" __global__ __launch_bounds__(256, 4)
#define AR_FORMATS(X, S)                                                                               \
AR_KERNEL void cp_mix_##X(S::T* __restrict__ logits, const unsigned char* __restrict__ tgt,            \
        const int* __restrict__ ctl, const unsigned short* __restrict__ side, const float* __restrict__ w, \
        float* __restrict__ loss_rows, S::T* __restrict__ dlogits, float* __restrict__ record,         \
        const float* __restrict__ ls, int B, int T, int stride, int rec, float scale) {                \
    cp_mix<S>(logits, tgt, ctl, side, w, loss_rows, dlogits, record, ls, B, T, stride, rec, scale);                   \
}                                                                                                                     \
AR_KERNEL void bk_mix_##X(S::T* __restrict__ logits, const unsigned char* __restrict__ tgt,                            \
        const int* __restrict__ ctl, const unsigned short* __restrict__ side, const float* __restrict__ w,             \
        float* __restrict__ loss_rows, S::T* __restrict__ dlogits, float* __restrict__ record,                        \
        const float* __restrict__ ls, int B, int T, int stride, int rec, float scale) {                               \
    bk_mix<S>(logits, tgt, ctl, side, w, loss_rows, dlogits, record, ls, B, T, stride, rec, scale);                    \
}                                                                                                                     \
AR_KERNEL void bk_res_##X(S::T* __restrict__ logits, const unsigned char* __restrict__ tgt,                            \
        const int* __restrict__ ctl, const unsigned short* __restrict__ side, float* __restrict__ loss_rows,          \
        S::T* __restrict__ dlogits, float* __restrict__ record, const float* __restrict__ ls,                         \
        int B, int T, int stride, int rec, float scale, float alpha) {                                                \
    bk_res<S>(logits, tgt, ctl, side, loss_rows, dlogits, record, ls, B, T, stride, rec, scale, alpha);               \
}                                                                                                                     \
AR_KERNEL void ar_up_##X(const S::T* __restrict__ x, const int* __restrict__ ctl, const unsigned short* __restrict__ side,\
        S::T* __restrict__ last, float* __restrict__ mean, int B, int R0, int R1, int D, int rec, int at_closed, int at_end) {\
    ar_up<S>(x, ctl, side, last, mean, B, R0, R1, D, rec, at_closed, at_end);                                         \
}                                                                                                                     \
AR_KERNEL void ar_up_bwd_##X(const S::T* __restrict__ dlast, const float* __restrict__ dmean, const int* __restrict__ ctl,\
        const unsigned short* __restrict__ side, S::T* __restrict__ dx,                                               \
        int B, int R0, int R1, int D, int rec, int at_closed, int at_end) {                                           \
    ar_up_bwd<S>(dlast, dmean, ctl, side, dx, B, R0, R1, D, rec, at_closed, at_end);                                  \
}                                                                                                                     \
AR_KERNEL void ar_down_##X(const float* __restrict__ x, const S::T* __restrict__ w, const int* __restrict__ ctl,      \
        const unsigned short* __restrict__ side, float* __restrict__ y, int B, int R0, int R1, int D, int rec, int at_closed) {\
    ar_down<S>(x, w, ctl, side, y, B, R0, R1, D, rec, at_closed);                                                     \
}                                                                                                                     \
AR_KERNEL void ar_down_bwd_##X(const float* __restrict__ dy, const int* __restrict__ ctl, const unsigned short* __restrict__ side,\
        S::T* __restrict__ dw, int B, int R0, int R1, int D, int rec, int at_closed, int at_end) {                    \
    ar_down_bwd<S>(dy, ctl, side, dw, B, R0, R1, D, rec, at_closed, at_end);                                          \
}                                                                                                                     \
AR_KERNEL void ar_add_##X(S::T* __restrict__ a, const S::T* __restrict__ b, int N) { ar_add<S>(a, b, N); }            \
AR_KERNEL void ar_fold_gains_##X(const float* __restrict__ Wa, const float* __restrict__ ga, S::T* __restrict__ Ma,   \
        const float* __restrict__ Wl, const float* __restrict__ gl, S::T* __restrict__ Ml, int D, int Ka, int Kl) {   \
    ar_fold_gains<S>(Wa, ga, Ma, Wl, gl, Ml, D, Ka, Kl);                                                              \
}
AR_FORMATS(f32, StoreF32)
AR_FORMATS(f16, StoreF16)
AR_FORMATS(bf16, StoreBf16)
