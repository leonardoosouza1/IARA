// brasa_hippo.hip — Hippocampus: a memory of (state at the end of a block, the
// bytes that followed it) in device memory (hippo.rs).
//
// A block row i = b * M + m is block m of sample b (tables of side.rs). Its key
// is the final state of its last byte, projected to HP_D fixed random
// directions, centred, scaled to length HP_UNIT and stored as signed bytes; keys
// are compared by brute force with 8-bit dot products. A memory only ever answers
// the batches that come after the one it was written from.
//
// Deterministic: ties keep the older entry, lists are built in row order.
#include "common.h"
#include "half.h"

#define HP_INLINE __device__ __forceinline__
#define HP_KERNEL extern "C" __global__ __launch_bounds__(256, 4)
#define HP_SLOT 3
#define HP_NO_BLOCK 0xFFFF
#define HP_D 64            // key length
#define HP_UNIT 254.f
#define HP_K 8             // entries found per block
#define HP_PARTS 8         // the memory is searched in this many parts at once
#define HP_V 16            // bytes kept per entry
#define HP_SAME 8          // an entry with the same first bytes is the same passage
#define HP_LIST 4096       // most entries written per step

// Counters in device memory.
#define HS_HEAD 0          // next slot
#define HS_N 1             // entries held
#define HS_WRITTEN 2       // ever written
#define HS_KNOWN 3         // passages met again (their count went up)
#define HS_LAST 4          // written by the last step
#define HS_STEP 5
#define HS_CENTRED 6       // the centre has been set
#define HS_BLOCKS 7        // blocks that could have been written
#define HS_DROPPED 8       // blocks over the surprise limit that did not fit in HP_LIST

struct HpRows {
    const unsigned short* side;
    int M, rec, at_closed, at_end;
    HP_INLINE HpRows(const unsigned short* side0, const int* ctl, int B, int M_, int rec_, int c, int e)
        : side(side0 + (ctl ? (size_t)ctl[HP_SLOT] * B * rec_ : 0)), M(M_), rec(rec_), at_closed(c), at_end(e) {}
    HP_INLINE int closed(int b, int t) const { return side[(size_t)b * rec + at_closed + t]; }
    // Last byte of block row i, -1 if the window does not contain the block.
    HP_INLINE int end(int i) const {
        const int e = side[(size_t)(i / M) * rec + at_end + i % M];
        return e == HP_NO_BLOCK ? -1 : e;
    }
};

// +1 or -1: direction k of the projection at channel c.
HP_INLINE float hp_sign(unsigned k, unsigned c) {
    unsigned h = (k * 0x9E3779B1u) ^ ((c + 1u) * 0x85EBCA6Bu);
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return (h & 1u) ? 1.f : -1.f;
}

// ---- proj[i, k]: projected state at the end of block i; end[i] ----
template <class S>
HP_INLINE void hp_project(const typename S::T* __restrict__ h, const int* __restrict__ ctl, const unsigned short* __restrict__ side,
                          float* __restrict__ proj, int* __restrict__ end, int B, int T, int M, int D, int rec, int at_closed, int at_end) {
    const HpRows rows(side, ctl, B, M, rec, at_closed, at_end);
    GS_LOOP(i, B * M * HP_D) {
        const int r = i / HP_D, k = i % HP_D, e = rows.end(r);
        if (k == 0) end[r] = e;
        float s = 0.f;
        if (e >= 0) {
            const typename S::T* x = h + ((size_t)(r / M) * T + e) * D;
            for (int c = 0; c < D; c++) s += hp_sign(k, c) * S::load(x + c);
        }
        proj[i] = s;
    }
}

// ---- Centre of the projected states: running mean over at most 256 blocks a step ----
// `first`: before the keys of the very first batch; otherwise after the batch, for the next one.
HP_KERNEL void hp_centre(const float* __restrict__ proj, const int* __restrict__ end, const int* __restrict__ state,
                         float* __restrict__ centre, int NB, int first, float rate) {
    const int k = threadIdx.x;
    if (blockIdx.x != 0 || k >= HP_D || (state[HS_CENTRED] == 0) != (first != 0)) return;
    const int hop = NB > 256 ? NB / 256 : 1;
    float s = 0.f; int n = 0;
    for (int r = 0; r < NB; r += hop) {
        if (end[r] < 0) continue;
        n++;
        s += proj[(size_t)r * HP_D + k];
    }
    if (n == 0) return;
    const float m = s / (float)n;
    centre[k] = first ? m : centre[k] + rate * (m - centre[k]);
}

HP_KERNEL void hp_centred(int* __restrict__ state) { if (blockIdx.x == 0 && threadIdx.x == 0) state[HS_CENTRED] = 1; }

// ---- key[i] = (proj - centre) / |.| * HP_UNIT, as bytes. One wave per block ----
HP_KERNEL void hp_keys(const float* __restrict__ proj, const int* __restrict__ end, const float* __restrict__ centre,
                       signed char* __restrict__ key, int NB) {
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
    for (int r = blockIdx.x * wpb + threadIdx.x / WAVE; r < NB; r += gridDim.x * wpb) {
        float s = 0.f;
        for (int k = lane; k < HP_D; k += WAVE) { const float v = proj[(size_t)r * HP_D + k] - centre[k]; s += v * v; }
        s = wave_sum_f32(s);
        const float f = end[r] >= 0 && s > 0.f ? HP_UNIT / sqrtf(s) : 0.f;
        for (int k = lane; k < HP_D; k += WAVE) {
            const float v = (proj[(size_t)r * HP_D + k] - centre[k]) * f;
            key[(size_t)r * HP_D + k] = (signed char)(int)rintf(fminf(fmaxf(v, -127.f), 127.f));
        }
    }
}

// ---- near[i, p, j] = {entry, dot product} of the HP_K nearest entries of part p of the
// memory, best first. One thread per block and part ----
HP_KERNEL void hp_search(const int4* __restrict__ key, const int* __restrict__ end, const int4* __restrict__ keys,
                         const int* __restrict__ state, int2* __restrict__ near, int NB) {
    const long long n = state[HS_N];
    GS_LOOP(i, NB * HP_PARTS) {
        // All threads of a block share a part, so they read the same entries together.
        const int r = i % NB, p = i / NB, e1 = (int)(n * (p + 1) / HP_PARTS);
        int id[HP_K], dot[HP_K];
        for (int j = 0; j < HP_K; j++) { id[j] = -1; dot[j] = 0; }     // only positive similarities count
        if (end[r] >= 0) {
            int4 q[HP_D / 16];
            for (int w = 0; w < HP_D / 16; w++) q[w] = key[(size_t)r * (HP_D / 16) + w];
            for (int e = (int)(n * p / HP_PARTS); e < e1; e++) {
                int s = 0;
                for (int w = 0; w < HP_D / 16; w++) {
                    const int4 k = keys[(size_t)e * (HP_D / 16) + w];
                    s = __builtin_amdgcn_sdot4(k.x, q[w].x, s, false);
                    s = __builtin_amdgcn_sdot4(k.y, q[w].y, s, false);
                    s = __builtin_amdgcn_sdot4(k.z, q[w].z, s, false);
                    s = __builtin_amdgcn_sdot4(k.w, q[w].w, s, false);
                }
                if (s > dot[HP_K - 1]) {
                    int v = e;
                    for (int j = 0; j < HP_K; j++) if (s > dot[j]) {
                        int a = dot[j]; dot[j] = s; s = a;
                        a = id[j]; id[j] = v; v = a;
                    }
                }
            }
        }
        for (int j = 0; j < HP_K; j++) near[((size_t)r * HP_PARTS + p) * HP_K + j] = {id[j], dot[j]};
    }
}

// ---- found[i, j] = the HP_K best of all parts ----
HP_KERNEL void hp_merge(const int2* __restrict__ near, int2* __restrict__ found, int NB) {
    GS_LOOP(r, NB) {
        int2 best[HP_K];
        for (int j = 0; j < HP_K; j++) best[j] = {-1, 0};
        for (int q = 0; q < HP_PARTS * HP_K; q++) {
            int2 v = near[(size_t)r * HP_PARTS * HP_K + q];
            if (v.x < 0 || v.y <= best[HP_K - 1].y) continue;
            for (int j = 0; j < HP_K; j++) if (v.y > best[j].y) { const int2 a = best[j]; best[j] = v; v = a; }
        }
        for (int j = 0; j < HP_K; j++) found[(size_t)r * HP_K + j] = best[j];
    }
}

// ============================================================================
// Output: q = (1 - g2) * ((1 - g1) * softmax(logits) + g1 * C) + g2 * H
// ============================================================================
// C, g1: the copier of brasa_arch.hip (absent: g1 = 0). At byte `pos` the last
// closed block ended at e; H has the entries found for that block whose first
// bytes are the pos - e bytes read since. Entry k proposes its next byte with
// weight w_k = softmax(beta * similarity + gamma * log2 count).
//   f0 = best similarity   f1 = largest H(y)   f2 = proposals / HP_K
//   f3 = (pos - e) / 16    f4 = log2(1 + count of the best) / 8   f5 = entropy / ln 256
// The similarities are constants of the backward: no gradient reaches the keys.
#define HP_F 6
#define HP_H 8
#define HP_GATE (HP_H * HP_F + HP_H + HP_H + 1)      // w1 [H, F] | b1 | w2 | b2, then beta, gamma
#define HP_PARAMS (HP_GATE + 2)
#define HP_REC 20                                     // dL/ds | f [F] | h [H] | dL/dbeta | dL/dgamma | unused
#define CP_CAND 4
#define CP_F 5
#define CP_REC 16
#define HP_LN256 5.545177444479562f

// Gate value s and its derivative by the entropy feature (the last one).
template <int F, int H>
HP_INLINE float hp_gate(const float* w, const float* f, float* h, float& ds_dent) {
    const float *b1 = w + H * F, *w2 = b1 + H;
    float s = w2[H], d = 0.f;
    for (int k = 0; k < H; k++) {
        float a = b1[k];
        for (int j = 0; j < F; j++) a += w[k * F + j] * f[j];
        h[k] = tanhf(a);
        s += w2[k] * h[k];
        d += w2[k] * (1.f - h[k] * h[k]) * w[k * F + F - 1];
    }
    ds_dent = d / HP_LN256;
    return s;
}

HP_INLINE float hp_sigmoid(float s) { return 1.f / (1.f + expf(-s)); }
HP_INLINE float hp_softplus(float s) { return s > 30.f ? s : log1pf(expf(s)); }

template <class S>
HP_INLINE void hp_mix(typename S::T* __restrict__ logits, const unsigned char* __restrict__ inp, const unsigned char* __restrict__ tgt,
                      const int* __restrict__ ctl, const unsigned short* __restrict__ side0,
                      const int2* __restrict__ found, const int* __restrict__ end, const unsigned char* __restrict__ vals,
                      const unsigned int* __restrict__ count, const int* __restrict__ state,
                      const float* __restrict__ w, const float* __restrict__ wc, float* __restrict__ loss_rows,
                      typename S::T* __restrict__ dlogits, float* __restrict__ record, float* __restrict__ record_c,
                      const float* __restrict__ ls, int B, int T, int M, int stride, int rec, int at_closed, int at_end,
                      int shuffled, float scale) {
    const int V = 256;
    if (ls) scale *= ls[0];
    const size_t at = ctl ? (size_t)ctl[4] * stride : 0;
    const unsigned char *xb = inp + at, *tb = tgt + at;
    const HpRows rows(side0, ctl, B, M, rec, at_closed, at_end);
    const int held = state[HS_N];
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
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
        const float logz = m + logf(z);
        float ent = 0.f;
        for (int c = lane; c < V; c += WAVE) { const float lp = S::load(x + c) - logz; ent -= expf(lp) * lp; }
        ent = wave_sum_f32(ent);

        // Copier.
        int cb[CP_CAND], total = 0, nc = 0;
        float cs[CP_CAND], fc[CP_F] = {0.f, 0.f, 0.f, 0.f, 0.f}, hc[HP_H], agree = 0.f, cy = 0.f, s1 = 0.f, dent1 = 0.f;
        for (int k = 0; k < CP_CAND; k++) {
            const int v = wc ? rows.side[(size_t)b * rec + (size_t)pos * CP_CAND + k] : 0, len = v >> 8;
            cb[k] = len ? (v & 255) : -1; cs[k] = (float)len; total += len; nc += len > 0;
        }
        if (nc) {
            const float longest = cs[0];
            for (int k = 0; k < CP_CAND; k++) cs[k] /= (float)total;
            for (int k = 0; k < CP_CAND; k++) {
                float s = 0.f;
                for (int j = 0; j < CP_CAND; j++) s += cb[j] == cb[k] && cb[k] >= 0 ? cs[j] : 0.f;
                agree = fmaxf(agree, s);
                if (cb[k] == t) cy = s;
            }
            fc[0] = longest / 64.f; fc[1] = log2f(longest / 8.f) / 3.f; fc[2] = agree; fc[3] = (float)nc / CP_CAND; fc[4] = ent / HP_LN256;
            s1 = hp_gate<CP_F, HP_H>(wc, fc, hc, dent1);
        }
        const float g1 = nc ? hp_sigmoid(s1) : 0.f, a1 = nc ? hp_sigmoid(-s1) : 1.f;

        // Hippocampus.
        const int done = rows.closed(b, pos), i = b * M + done - 1;
        int hb[HP_K], nh = 0;
        float hw[HP_K], sim[HP_K], lc[HP_K], f[HP_F] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, h[HP_H], hy = 0.f, s2 = 0.f, dent2 = 0.f, dbeta = 0.f, dgamma = 0.f;
        const int j = done > 0 ? pos - end[i] : HP_V;
        for (int k = 0; k < HP_K; k++) {
            hb[k] = -1; hw[k] = 0.f; sim[k] = 0.f; lc[k] = 0.f;
            if (j >= HP_V) continue;
            const int2 e = found[(size_t)i * HP_K + k];
            if (e.x < 0) continue;
            // Control: the bytes of another entry.
            const size_t id = shuffled ? ((size_t)e.x * 1000003ull + 12345ull) % (size_t)held : (size_t)e.x;
            const unsigned char* v = vals + id * HP_V;
            bool ok = true;
            for (int q = 0; q < j; q++) ok = ok && v[q] == xb[(size_t)b * stride + end[i] + 1 + q];
            if (!ok) continue;
            hb[k] = v[j];
            sim[k] = (float)e.y / (HP_UNIT * HP_UNIT);
            lc[k] = log2f((float)count[id]);
            nh++;
        }
        if (nh) {
            const float beta = w[HP_GATE], gamma = w[HP_GATE + 1];
            float top = -INFINITY, sum = 0.f, best = -1.f, best_count = 0.f;
            for (int k = 0; k < HP_K; k++) if (hb[k] >= 0) {
                top = fmaxf(top, beta * sim[k] + gamma * lc[k]);
                if (sim[k] > best) { best = sim[k]; best_count = lc[k]; }
            }
            for (int k = 0; k < HP_K; k++) if (hb[k] >= 0) { hw[k] = expf(beta * sim[k] + gamma * lc[k] - top); sum += hw[k]; }
            float ms = 0.f, mc = 0.f, most = 0.f;
            for (int k = 0; k < HP_K; k++) { hw[k] /= sum; ms += hw[k] * sim[k]; mc += hw[k] * lc[k]; }
            for (int k = 0; k < HP_K; k++) if (hb[k] >= 0) {
                float s = 0.f;
                for (int q = 0; q < HP_K; q++) s += hb[q] == hb[k] ? hw[q] : 0.f;
                most = fmaxf(most, s);
                if (hb[k] == t) { hy += hw[k]; dbeta += hw[k] * (sim[k] - ms); dgamma += hw[k] * (lc[k] - mc); }
            }
            f[0] = best; f[1] = most; f[2] = (float)nh / HP_K; f[3] = (float)j / HP_V; f[4] = log2f(1.f + exp2f(best_count)) / 8.f; f[5] = ent / HP_LN256;
            s2 = hp_gate<HP_F, HP_H>(w, f, h, dent2);
        }
        const float g2 = nh ? hp_sigmoid(s2) : 0.f, a2 = nh ? hp_sigmoid(-s2) : 1.f;

        // Every lane computes the same scalars.
        const float lpy = S::load(x + t) - logz, py = expf(lpy);
        float loss, own, ds1, ds2;
        if (cy > 0.f || hy > 0.f) {
            const float inner = a1 * py + g1 * cy, q = a2 * inner + g2 * hy;
            loss = -logf(q);
            own = a1 * a2 * py / q;
            ds1 = g1 * a1 * a2 * (py - cy) / q;
            ds2 = g2 * a2 * (inner - hy) / q;
            dbeta *= -g2 / q; dgamma *= -g2 / q;
        } else {
            loss = -lpy + (nc ? hp_softplus(s1) : 0.f) + (nh ? hp_softplus(s2) : 0.f);
            own = 1.f; ds1 = g1; ds2 = g2; dbeta = dgamma = 0.f;
        }
        if (lane == 0) loss_rows[row] = loss;
        if (dlogits) {
            typename S::T* dx = dlogits + (size_t)row * V;
            const float de = ds1 * dent1 + ds2 * dent2;
            for (int c = lane; c < V; c += WAVE) {
                const float lp = S::load(x + c) - logz, p = expf(lp);
                S::store(dx + c, scale * (own * (p - (c == t ? 1.f : 0.f)) - de * p * (lp + ent)));
            }
            if (lane == 0) {
                float* r = record + (size_t)row * HP_REC;
                r[0] = nh ? scale * ds2 : 0.f;
                for (int q = 0; q < HP_F; q++) r[1 + q] = f[q];
                for (int k = 0; k < HP_H; k++) r[1 + HP_F + k] = nh ? h[k] : 0.f;
                r[1 + HP_F + HP_H] = scale * dbeta;
                r[2 + HP_F + HP_H] = scale * dgamma;
                if (wc) {
                    r = record_c + (size_t)row * CP_REC;
                    r[0] = nc ? scale * ds1 : 0.f;
                    for (int q = 0; q < CP_F; q++) r[1 + q] = fc[q];
                    for (int k = 0; k < HP_H; k++) r[1 + CP_F + k] = nc ? hc[k] : 0.f;
                }
            }
        } else if (nc || nh) {
            // Readers of the logits get log q: its softmax is q.
            for (int c = lane; c < V; c += WAVE) {
                float q = a1 * expf(S::load(x + c) - logz);
                for (int k = 0; k < CP_CAND; k++) q += cb[k] == c ? g1 * cs[k] : 0.f;
                q *= a2;
                for (int k = 0; k < HP_K; k++) q += hb[k] == c ? g2 * hw[k] : 0.f;
                S::store(x + c, logf(fmaxf(q, 1e-38f)));
            }
        }
    }
}

// ---- part[blk, j] = sum over the block's `chunk` rows of w_sample * dL/dw[j]: as cp_grad_part ----
extern "C" __global__ __launch_bounds__(128)
void hp_grad_part(const float* __restrict__ record, const float* __restrict__ w, const float* __restrict__ sw,
                  float* __restrict__ part, int N, int T, int chunk) {
    const int j = threadIdx.x;
    if (j >= HP_PARAMS) return;
    const float* w2 = w + HP_H * HP_F + HP_H;
    const int hid = j < HP_H * HP_F ? j / HP_F : (j - HP_H * HP_F) % HP_H;
    const int kind = j < HP_H * HP_F ? 0 : j < HP_H * HP_F + HP_H ? 1 : j < HP_GATE - 1 ? 2 : j == HP_GATE - 1 ? 3 : 4;
    float s = 0.f;
    const int r1 = min((int)(blockIdx.x + 1) * chunk, N);
    for (int r = blockIdx.x * chunk; r < r1; r++) {
        const float* e = record + (size_t)r * HP_REC;
        const float k = sw ? sw[r / T] : 1.f;
        if (kind == 4) { s += k * e[1 + HP_F + HP_H + (j - HP_GATE)]; continue; }
        float d = e[0] * k;
        if (kind == 3) { s += d; continue; }
        const float h = e[1 + HP_F + hid];
        if (kind == 2) { s += d * h; continue; }
        d *= w2[hid] * (1.f - h * h);
        s += kind == 1 ? d : d * e[1 + j % HP_F];
    }
    part[(size_t)blockIdx.x * HP_PARAMS + j] = s;
}

extern "C" __global__ __launch_bounds__(128)
void hp_grad_sum(const float* __restrict__ part, float* __restrict__ out, int nb) {
    const int j = threadIdx.x;
    if (blockIdx.x != 0 || j >= HP_PARAMS) return;
    float s = 0.f;
    for (int k = 0; k < nb; k++) s += part[(size_t)k * HP_PARAMS + j];
    out[j] = s;
}

// ============================================================================
// Writing, after the batch has been answered and scored
// ============================================================================

// ---- Per block: surprise[i] = mean loss of the HP_V bytes after it; flag[i]: 0 = the
// window ends before them or may not be remembered (last value of its record), 1 = new, 2 = a found entry holds the same passage (its count
// goes up); hash[i] of the 8 bytes before and after the cut. ----
HP_KERNEL void hp_judge(const unsigned char* __restrict__ inp, const int* __restrict__ ctl, const unsigned short* __restrict__ side,
                        const int* __restrict__ end, const int2* __restrict__ found, const unsigned char* __restrict__ vals, unsigned int* __restrict__ count,
                        const float* __restrict__ loss_rows, float* __restrict__ surprise, int* __restrict__ flag,
                        unsigned int* __restrict__ hash, int B, int T, int M, int stride, int rec) {
    const unsigned char* xb = inp + (ctl ? (size_t)ctl[4] * stride : 0);
    const HpRows rows(side, ctl, B, M, rec, 0, 0);
    GS_LOOP(i, B * M) {
        const int e = end[i], b = i / M;
        flag[i] = 0; surprise[i] = 0.f; hash[i] = 0;
        if (e < 0 || e + HP_V > T || rows.side[(size_t)b * rec + rec - 1]) continue;
        const unsigned char* after = xb + (size_t)b * stride + e + 1;
        float s = 0.f;
        for (int q = 0; q < HP_V; q++) s += loss_rows[(size_t)b * T + e + q];
        surprise[i] = s / HP_V;
        unsigned h = 0x811C9DC5u;
        for (int q = -8; q < HP_SAME; q++) h = (h ^ (e + 1 + q >= 0 ? (unsigned)after[q] : 256u)) * 0x01000193u;
        hash[i] = h ^ h >> 15;
        int known = -1;
        for (int k = 0; k < HP_K && known < 0; k++) {
            const int id = found[(size_t)i * HP_K + k].x;
            if (id < 0) continue;
            bool same = true;
            for (int q = 0; q < HP_SAME; q++) same = same && vals[(size_t)id * HP_V + q] == after[q];
            if (same) known = id;
        }
        if (known >= 0) atomicAdd(count + known, 1u);
        flag[i] = known >= 0 ? 2 : 1;
    }
}

// ---- list[0 .. state[LAST]] = block rows to write. One block of 256 threads ----
// Stress: new passages whose surprise is more than `z` deviations above the mean of
// the batch; when they are more than HP_LIST, the most surprising ones. Random: new passages in a shuffled order, as many as stress picks
// (quota < 0) or as many as `quota` says. Repeats within the batch are dropped.
struct HpPick {
    const int* flag; const float* surprise; float limit; int NB; unsigned shift; bool order;
    HP_INLINE int row(int r) const { return order ? (int)(((unsigned long long)r * 1000003ull + shift) % NB) : r; }
    HP_INLINE bool take(int i) const { return flag[i] == 1 && (order || surprise[i] > limit); }
};

// Compact the taken rows in order; returns how many (at most HP_LIST), hashes in `hs`.
HP_INLINE int hp_collect(const HpPick& p, const unsigned int* hash, int* list, unsigned int* hs, int* sh) {
    const int t = threadIdx.x, ch = (p.NB + 255) / 256, r0 = t * ch, r1 = min(r0 + ch, p.NB);
    int n = 0;
    for (int r = r0; r < r1; r++) n += p.take(p.row(r));
    __syncthreads(); sh[t] = n; __syncthreads();
    int at = 0, all = 0;
    for (int k = 0; k < 256; k++) { if (k < t) at += sh[k]; all += sh[k]; }
    __syncthreads();
    for (int r = r0; r < r1 && at < HP_LIST; r++) { const int i = p.row(r); if (p.take(i)) { list[at] = i; hs[at] = hash[i]; at++; } }
    __syncthreads();
    all = min(all, HP_LIST);
    // Drop every row whose hash occurs earlier in the list, then close the gaps.
    const int c2 = HP_LIST / 256;
    int keep[HP_LIST / 256], row[HP_LIST / 256], m = 0;
    for (int k = 0; k < c2; k++) {
        const int i = t * c2 + k;
        keep[k] = i < all; row[k] = i < all ? list[i] : 0;
        for (int j = 0; j < i && keep[k]; j++) keep[k] = hs[j] != hs[i];
        m += keep[k];
    }
    __syncthreads(); sh[t] = m; __syncthreads();
    at = 0; all = 0;
    for (int k = 0; k < 256; k++) { if (k < t) at += sh[k]; all += sh[k]; }
    __syncthreads();
    for (int k = 0; k < c2; k++) if (keep[k]) list[at++] = row[k];
    __syncthreads();
    return all;
}

// New passages with a surprise above `limit`.
HP_INLINE float hp_above(const HpPick& p, float limit, float* fs) {
    float n = 0.f;
    for (int i = threadIdx.x; i < p.NB; i += 256) n += p.flag[i] == 1 && p.surprise[i] > limit;
    return block_sum_f32(n, fs);
}

HP_KERNEL void hp_select(const float* __restrict__ surprise, const int* __restrict__ flag, const unsigned int* __restrict__ hash,
                         int* __restrict__ state, int* __restrict__ list, int NB, int random, int quota, int cap, float z) {
    __shared__ unsigned int hs[HP_LIST];
    __shared__ int sh[256];
    __shared__ float fs[32];
    if (blockIdx.x != 0) return;
    float n = 0.f, s = 0.f, v = 0.f;
    for (int i = threadIdx.x; i < NB; i += 256) if (flag[i]) { n += 1.f; s += surprise[i]; }
    n = block_sum_f32(n, fs); s = block_sum_f32(s, fs);
    const float mean = n > 0.f ? s / n : 0.f;
    for (int i = threadIdx.x; i < NB; i += 256) if (flag[i]) v += (surprise[i] - mean) * (surprise[i] - mean);
    v = block_sum_f32(v, fs);
    const int step = state[HS_STEP];
    __syncthreads();
    HpPick p = {flag, surprise, mean + z * sqrtf(n > 0.f ? v / n : 0.f), NB, 0u, false};
    // More candidates than places: raise the limit until the most surprising ones fit.
    const float over = hp_above(p, p.limit, fs);
    float fit = over;
    if (over > (float)HP_LIST) {
        float lo = p.limit, hi = lo, top = -INFINITY;
        for (int i = threadIdx.x; i < NB; i += 256) if (flag[i] == 1) top = fmaxf(top, surprise[i]);
        hi = block_max_f32(top, fs);
        for (int k = 0; k < 48; k++) {
            const float mid = lo + 0.5f * (hi - lo);
            if (hp_above(p, mid, fs) > (float)HP_LIST) lo = mid; else hi = mid;
        }
        p.limit = hi;
        fit = hp_above(p, hi, fs);
    }
    int count = 0;
    if (!random || quota < 0) count = hp_collect(p, hash, list, hs, sh);
    if (random) {
        const int want = quota < 0 ? count : quota;
        p.order = true;
        p.shift = (unsigned)step * 0x9E3779B1u;
        count = min(hp_collect(p, hash, list, hs, sh), want);
    }
    count = min(count, cap);
    if (threadIdx.x == 0) { state[HS_LAST] = count; state[HS_DROPPED] += (int)(over - fit); }
}

// ---- Copy the listed blocks to the next slots (the oldest entries make room) ----
HP_KERNEL void hp_write(const int* __restrict__ list, const int* __restrict__ state, const int4* __restrict__ key, const int* __restrict__ end,
                        const unsigned char* __restrict__ inp, const int* __restrict__ ctl,
                        int4* __restrict__ keys, unsigned char* __restrict__ vals, unsigned int* __restrict__ count,
                        int M, int stride, int cap) {
    const unsigned char* xb = inp + (ctl ? (size_t)ctl[4] * stride : 0);
    const int n = state[HS_LAST], head = state[HS_HEAD];
    GS_LOOP(r, n) {
        const int i = list[r];
        const size_t slot = ((size_t)head + r) % cap;
        for (int w = 0; w < HP_D / 16; w++) keys[slot * (HP_D / 16) + w] = key[(size_t)i * (HP_D / 16) + w];
        const unsigned char* after = xb + (size_t)(i / M) * stride + end[i] + 1;
        for (int q = 0; q < HP_V; q++) vals[slot * HP_V + q] = after[q];
        count[slot] = 1u;
    }
}

HP_KERNEL void hp_commit(const int* __restrict__ flag, int* __restrict__ state, int NB, int cap) {
    __shared__ float fs[32];
    if (blockIdx.x != 0) return;
    float known = 0.f, all = 0.f;
    for (int i = threadIdx.x; i < NB; i += 256) { known += flag[i] == 2; all += flag[i] != 0; }
    known = block_sum_f32(known, fs); all = block_sum_f32(all, fs);
    if (threadIdx.x != 0) return;
    const int n = state[HS_LAST];
    state[HS_HEAD] = (int)(((long long)state[HS_HEAD] + n) % cap);
    state[HS_N] = min(state[HS_N] + n, cap);
    state[HS_WRITTEN] += n;
    state[HS_KNOWN] += (int)known;
    state[HS_BLOCKS] += (int)all;
    state[HS_STEP] += 1;
}

#define HP_INSTANTIATE(X, S)                                                                                          \
HP_KERNEL void hp_project_##X(const S::T* __restrict__ h, const int* __restrict__ ctl, const unsigned short* __restrict__ side, \
        float* __restrict__ proj, int* __restrict__ end, int B, int T, int M, int D, int rec, int at_closed, int at_end) { \
    hp_project<S>(h, ctl, side, proj, end, B, T, M, D, rec, at_closed, at_end);                                       \
}                                                                                                                     \
HP_KERNEL void hp_mix_##X(S::T* __restrict__ logits, const unsigned char* __restrict__ inp, const unsigned char* __restrict__ tgt, \
        const int* __restrict__ ctl, const unsigned short* __restrict__ side, const int2* __restrict__ found,         \
        const int* __restrict__ end, const unsigned char* __restrict__ vals, const unsigned int* __restrict__ count,  \
        const int* __restrict__ state, const float* __restrict__ w, const float* __restrict__ wc, float* __restrict__ loss_rows, \
        S::T* __restrict__ dlogits, float* __restrict__ record, float* __restrict__ record_c, const float* __restrict__ ls, \
        int B, int T, int M, int stride, int rec, int at_closed, int at_end, int shuffled, float scale) {             \
    hp_mix<S>(logits, inp, tgt, ctl, side, found, end, vals, count, state, w, wc, loss_rows, dlogits, record, record_c, ls, \
        B, T, M, stride, rec, at_closed, at_end, shuffled, scale);                                                    \
}

HP_INSTANTIATE(f32, StoreF32)
HP_INSTANTIATE(f16, StoreF16)
HP_INSTANTIATE(bf16, StoreBf16)
