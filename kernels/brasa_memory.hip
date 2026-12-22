// brasa_memory.hip — Memories addressed by bytes, for the whole-batch step.
//
// 1. Pin dictionary: each position gets three addresses built from the bytes
//    up to and including the current input byte; each address selects one row
//    of a trained table. Rows are concatenated, projected and gated (the
//    projection is a GEMM issued by the host code).
// 2. Count memory: tables of next-byte counts for contexts of order 3, 4, 6,
//    built online. Its log-probabilities are added to the logits with a
//    learned per-position coefficient.
//
// Row index n = b * T + t, N = B * T. Same input addressing as brasa_batch.hip.
//
// Deterministic: sums of floats run in a fixed order; the only atomics act on
// integers (fixed-point table gradients, counts), where order has no effect.
//
// Kernels next to the projection of the tables exist per format of its operands
// (half.h); their arithmetic is F32.
#include "common.h"
#include "half.h"

#define BM_INLINE __device__ __forceinline__

#define BM_CTL_LR      0   // f32 learning rate (BB_CTL_LR)
#define BM_CTL_SAMPLE0 4   // i32 first window of the batch (BB_CTL_SAMPLE0)
#define BM_KEYS        3   // addresses per position
#define BM_DIM         32  // width of one table row
#define BM_ORDERS      3   // count orders: 3, 4, 6
#define BM_V           256
#define BM_FEATS       4   // inputs of the count coefficient besides the hidden state

typedef unsigned long long u64;

__device__ __forceinline__ size_t bm_first_byte(const int* ctl, int stride) {
    return ctl ? (size_t)ctl[BM_CTL_SAMPLE0] * stride : 0;
}

// splitmix64 finaliser
__device__ __forceinline__ u64 bm_mix(u64 x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
__device__ __forceinline__ u64 bm_join(u64 a, u64 b) {
    return bm_mix(((a << 17) | (a >> 47)) ^ (b * 0x9E3779B97F4A7C15ULL));
}

// ASCII bytes that are not a pin: letters, digits, '_'. Bytes >= 0x80 belong
// to accented letters, except the symbol blocks C2 xx and E2 xx xx (handled
// by the caller: quotes, dashes, bullets, non-breaking space).
__device__ __forceinline__ int bm_is_letter(unsigned int c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c >= 0x80;
}

// ---- Addresses of every position ----
// rows[n, k] in [0, 1 << s_k), log2s = s_0 | s_1 << 8 | s_2 << 16. One block per sample, one sequential
// scan of its window; the state starts empty at the window start.
// kind 0, pins: pins are space, newline and punctuation. A run of other bytes
//   between two pins collapses to one class symbol (bit 8 of the next pin).
//     k = 0: letters since the last pin + last 2 pins
//     k = 1: the same + previous word
//     k = 2: letters since the last pin + last 8 pins + previous 2 words
// kind 1, raw bytes: last 2, 4, 8 bytes.
// kind 2, words between pins: letters since the last pin + last pin; + previous
//   word; + previous 2 words (pins delimit, words identify).
// kind 3, board: letters + last 2 pins; + previous word; + previous 2 words.
// kind 4, bytes and words: last 2 bytes; last 4 bytes; third address of kind 2.
// kind 5, bytes and words: last 4 bytes; second and third address of kind 2.
// tags (may be NULL): 32 more bits of the same address, never 0; tells two
// addresses apart that share a row.
// shift: sample b gets the addresses of sample (b + shift) % B (control).
// Launch with T (rounded up to 4) bytes of dynamic LDS.
extern "C" __global__ __launch_bounds__(256, 4)
void bm_keys(const unsigned char* __restrict__ bytes, const int* __restrict__ ctl, int* __restrict__ rows, unsigned int* __restrict__ tags,
             int B, int T, int stride, int kind, int shift, int log2s) {
    extern __shared__ unsigned char w[];
    const int b = blockIdx.x;
    if (b >= B) return;
    auto put = [&](int t, int k, u64 h, u64 m) {
        const size_t i = ((size_t)blockIdx.x * T + t) * BM_KEYS + k;
        rows[i] = (int)(h & m);
        if (tags) tags[i] = (unsigned int)(h >> 32) | 1u;
    };
    const unsigned char* in = bytes + bm_first_byte(ctl, stride) + (size_t)((b + shift) % B) * stride;
    for (int t = threadIdx.x; t < T; t += blockDim.x) w[t] = in[t];
    __syncthreads();
    const u64 m0 = (1ULL << (log2s & 255)) - 1, m1 = (1ULL << ((log2s >> 8) & 255)) - 1, m2 = (1ULL << ((log2s >> 16) & 255)) - 1;
    if (kind == 1) {
        for (int t = threadIdx.x; t < T; t += blockDim.x) {
            u64 h = 0;
            for (int j = 0; j < 8; j++) {
                if (t - j >= 0) h |= (u64)w[t - j] << (8 * j);
                int k = j == 1 ? 0 : (j == 3 ? 1 : (j == 7 ? 2 : -1));
                if (k >= 0) put(t, k, bm_join(21 + k, bm_join(min(t + 1, j + 1), h)), (k == 0 ? m0 : (k == 1 ? m1 : m2)));
            }
        }
        return;
    }
    if (threadIdx.x != 0) return;
    u64 letters = 0, w1 = 0, w2 = 0;   // current partial word, previous word, the one before
    u64 p0 = 0, p1 = 0;                // last 4 pins, 4 pins before them (16 bits each)
    int symbol = 0;                    // bytes left of a multi-byte symbol
    for (int t = 0; t < T; t++) {
        const unsigned int c = w[t];
        if (c == 0xC2) symbol = 2;
        if (c == 0xE2) symbol = 3;
        if (symbol > 0 || !bm_is_letter(c)) {
            unsigned int pin = c | 0x200u;
            if (letters) { w2 = w1; w1 = letters; letters = 0; pin |= 0x100u; }
            p1 = (p1 << 16) | (p0 >> 48);
            p0 = (p0 << 16) | pin;
        } else {
            letters = bm_join(letters + 1, c) | 1;
        }
        if (symbol > 0) symbol--;
        if (kind >= 2) {
            const u64 a = bm_join(letters, kind == 3 ? p0 & 0xffffffffULL : p0 & 0xff), b = bm_join(a, w1);
            u64 r2 = 0, r4 = 0;
            for (int j = 0; j < 4 && t - j >= 0; j++) { r4 |= (u64)w[t - j] << (8 * j); if (j < 2) r2 = r4; }
            put(t, 0, bm_join(14, kind == 4 ? r2 : (kind == 5 ? r4 : a)), m0);
            put(t, 1, bm_join(15, kind == 4 ? r4 : b), m1);
            put(t, 2, bm_join(16, bm_join(b, w2)), m2);
            continue;
        }
        const u64 k0 = bm_join(letters, p0 & 0xffffffffULL);
        put(t, 0, bm_join(11, k0), m0);
        put(t, 1, bm_join(12, bm_join(k0, w1)), m1);
        put(t, 2, bm_join(13, bm_join(bm_join(bm_join(letters, p0), p1), bm_join(w1, w2))), m2);
    }
}

// Whether row `row` answers to the address (row, tag). owner: only the address
// that owns the row. seen: only addresses met in an earlier batch (one bit per
// address in 2^BM_SEEN_LOG2 bits per key, so about 1 in 30 is a false yes).
#define BM_SEEN_LOG2 29
__device__ __forceinline__ size_t bm_seen_bit(int k, size_t row, unsigned int tag) {
    return ((size_t)k << BM_SEEN_LOG2) + (bm_join(row, tag) & ((1ULL << BM_SEEN_LOG2) - 1));
}
__device__ __forceinline__ int bm_answers(int k, size_t row, unsigned int tag, const unsigned int* owner,
                                          const unsigned int* seen) {
    if (owner && owner[row] != tag) return 0;
    if (!seen) return 1;
    const size_t bit = bm_seen_bit(k, row, tag);
    return (seen[bit >> 5] >> (bit & 31)) & 1;
}

// ---- How much each looked-up row counts: conf[n, k] in [0, 1] ----
// Slot of an address in the evidence tables: the row itself (log2slot == 0) or
// a hash of the full address (2^log2slot slots per key).
__device__ __forceinline__ size_t bm_slot(int k, size_t row, unsigned int tag, int log2slot) {
    if (log2slot == 0) return row;
    return ((size_t)k << log2slot) + (bm_join(tag, row) & ((1ULL << log2slot) - 1));
}
// Product of the rules that are on (a NULL table turns a rule off):
//   owner, seen: bm_answers;
//   evidence (en only): n / (n + K), n = earlier uses of the slot;
//   garimpo (en, es, eq): 1 if the mean benefit of using the slot stands above
//     its noise, mean > 0 and mean^2 > bar * variance / n (bar = 2 ln M), else 0;
//   dropout (step not NULL, training): 0 for a whole sample with probability drop.
// es, eq: sums of the benefit and of its square in fixed point (2^-40 nats).
#define BM_EVID_FIX 1099511627776.0
extern "C" __global__ __launch_bounds__(256, 4)
void bm_conf(const int* __restrict__ rows, const unsigned int* __restrict__ tags, const unsigned int* __restrict__ owner,
             const unsigned int* __restrict__ seen, const unsigned int* __restrict__ en, const long long* __restrict__ es,
             const long long* __restrict__ eq, const float* __restrict__ step, float* __restrict__ conf,
             int N, int T, int log2r, int log2slot, float K, float bar, float drop) {
    GS_LOOP(r, N * BM_KEYS) {
        const int k = r % BM_KEYS;
        const size_t row = ((size_t)k << log2r) + rows[r];
        float c = bm_answers(k, row, tags[r], owner, seen) ? 1.f : 0.f;
        if (en) {
            const size_t s = bm_slot(k, row, tags[r], log2slot);
            const double n = (double)en[s];
            if (es) {
                const double mean = n > 0 ? (double)es[s] / BM_EVID_FIX / n : 0.0;
                const double var = n > 0 ? (double)eq[s] / BM_EVID_FIX / n - mean * mean : 0.0;
                if (!(n >= 2 && mean > 0 && mean * mean * n > (double)bar * var)) c = 0.f;
            } else {
                c *= (float)(n / (n + (double)K));
            }
        }
        if (step && drop > 0.f) {
            const u64 h = bm_join(bm_join(77, (u64)step[0]), (u64)(r / BM_KEYS / T));
            if ((float)(h >> 40) < drop * 16777216.f) c = 0.f;
        }
        conf[r] = c;
    }
}

// ---- Evidence of a batch, before its update: uses, benefit and benefit^2 ----
// Benefit of a row at one position, to first order: loss without it minus loss
// with it = -(d loss / d row value) . row, in nats (scale undoes the 1 / T of the
// gradient). The rows were trained on earlier batches only.
extern "C" __global__ __launch_bounds__(256, 4)
void bm_evidence_add(const float* __restrict__ dH, const float* __restrict__ table, const int* __restrict__ rows,
                     const unsigned int* __restrict__ tags, unsigned int* __restrict__ en, long long* __restrict__ es,
                     long long* __restrict__ eq, int N, int log2r, int log2slot, float scale) {
    GS_LOOP(r, N * BM_KEYS) {
        const int k = r % BM_KEYS;
        const size_t row = ((size_t)k << log2r) + rows[r];
        const size_t s = bm_slot(k, row, tags[r], log2slot);
        atomicAdd(&en[s], 1u);
        if (!es) continue;
        float b = 0.f;
        for (int j = 0; j < BM_DIM; j++) b -= dH[(size_t)r * BM_DIM + j] * table[row * BM_DIM + j];
        const double v = (double)(b * scale);
        atomicAdd((u64*)&es[s], (u64)(long long)rint(v * BM_EVID_FIX));
        atomicAdd((u64*)&eq[s], (u64)(long long)rint(v * v * BM_EVID_FIX));
    }
}

// ---- H[n, k * DIM + j] = conf[n, k] * table[k][rows[n, k]][j] ---- (conf NULL: 1)
template <class S>
BM_INLINE void bm_lookup_t(const float* __restrict__ table, const int* __restrict__ rows, typename S::T* __restrict__ H,
               const float* __restrict__ conf, int N, int log2r) {
    GS_LOOP_VEC4(i, N * BM_KEYS * BM_DIM) {
        const int r = i / BM_DIM, k = r % BM_KEYS;
        const size_t row = ((size_t)k << log2r) + rows[r];
        float4 v = {0.f, 0.f, 0.f, 0.f};
        const float c = conf ? conf[r] : 1.f;
        if (c != 0.f) {
            v = load_float4(table + (row * BM_DIM + i % BM_DIM));
            if (conf) v = {v.x * c, v.y * c, v.z * c, v.w * c};
        }
        S::store4(H + i, v);
    }
}

// ---- x[n, d] += g[d] * y[n, d] ----
extern "C" __global__ __launch_bounds__(256, 4)
void bm_add_gated(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ g, int N, int D) {
    GS_LOOP(i, N * D) x[i] += g[i % D] * y[i];
}

// ---- res[n, d] = bias[d] + g[d] * y[n, d], F32 sum of a 16-bit y ----
template <class S>
BM_INLINE void bm_gated_residual_t(float* __restrict__ res, const float* __restrict__ bias, const typename S::T* __restrict__ y,
                                   const float* __restrict__ g, int N, int D) {
    GS_LOOP(i, N * D) res[i] = bias[i % D] + g[i % D] * S::load(y + i);
}

// ---- dy[n, d] = g[d] * dx[n, d] ----
template <class S>
BM_INLINE void bm_gate_bwd_t(const float* __restrict__ dx, const float* __restrict__ g, typename S::T* __restrict__ dy, int N, int D) {
    GS_LOOP(i, N * D) S::store(dy + i, g[i % D] * dx[i]);
}

// ---- part[p, d] = sum of a[n, d] * b[n, d] over the p-th of P row ranges, one wave per (p, d) ----
// P = 1 writes the result itself; otherwise bm_col_sum adds the ranges up.
template <class S>
BM_INLINE void bm_col_dot_t(const float* __restrict__ a, const typename S::T* __restrict__ b, float* __restrict__ part,
                int N, int D, int P, int acc) {
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
    const int chunk = (N + P - 1) / P;
    for (int i = blockIdx.x * wpb + threadIdx.x / WAVE; i < P * D; i += gridDim.x * wpb) {
        const int d = i % D, n0 = i / D * chunk, n1 = min(n0 + chunk, N);
        float s = 0.f;
        for (int n = n0 + lane; n < n1; n += WAVE) s += a[(size_t)n * D + d] * S::load(b + (size_t)n * D + d);
        s = wave_sum_f32(s);
        if (lane == 0) part[i] = acc ? part[i] + s : s;
    }
}

// ---- out[d] (acc ? += : =) sum_p part[p, d] ----
extern "C" __global__ __launch_bounds__(256, 4)
void bm_col_sum(const float* __restrict__ part, float* __restrict__ out, int P, int D, int acc) {
    GS_LOOP(d, D) {
        float s = 0.f;
        for (int p = 0; p < P; p++) s += part[(size_t)p * D + d];
        out[d] = acc ? out[d] + s : s;
    }
}

// ---- Table gradient: scatter-add of dH in fixed point (2^-44), order free ----
// ls (may be NULL): loss-scale block of the 16-bit modes; the scale is removed here
// (bm_table_adam puts it back through opt[7]), so a row can collect 2^19 in any mode.
#define BM_FIX 17592186044416.0f
template <class S>
BM_INLINE void bm_scatter_t(const typename S::T* __restrict__ dH, const int* __restrict__ rows, long long* __restrict__ grad,
                int* __restrict__ touched, const float* __restrict__ conf, const float* __restrict__ ls, int N, int log2r) {
    const float unscale = ls ? ls[1] : 1.f;   // BB_LS_INV
    GS_LOOP(i, N * BM_KEYS * BM_DIM) {
        const int r = i / BM_DIM, k = r % BM_KEYS, j = i % BM_DIM;
        const size_t row = ((size_t)k << log2r) + rows[r];
        const float c = conf ? conf[r] : 1.f;
        if (c == 0.f) continue;
        const long long q = (long long)rintf((conf ? S::load(dH + i) * c : S::load(dH + i)) * unscale * BM_FIX);
        atomicAdd((u64*)&grad[row * BM_DIM + j], (u64)q);
        if (j == 0) touched[row] = 1;
    }
}

// ---- Adam on the rows touched since the last call; every other row keeps its
// weights, moments and step count. Weight decay (wd) acts on the touched rows only. Bias correction uses the
// row's own step count. Clears the gradient and the marks of the rows used.
// opt = record of bb_opt_prepare: [1] clip scale, [2] normalisation, [6] active,
// [7] loss scale that [2] removes (1 in F32): the table gradient does not hold it.
extern "C" __global__ __launch_bounds__(256, 4)
void bm_table_adam(float* __restrict__ p, long long* __restrict__ grad, float* __restrict__ m, float* __restrict__ v,
                   int* __restrict__ steps, int* __restrict__ touched, const float* __restrict__ opt,
                   const int* __restrict__ ctl, int n_rows, float lr_mult, float b1, float b2, float eps, float wd) {
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
    const float lr = ((const float*)ctl)[BM_CTL_LR] * lr_mult;
    const float scale = opt[2] * opt[1] * opt[7];
    const float keep = 1.f - lr * wd;
    const int active = opt[6] != 0.f;
    for (int r = blockIdx.x * wpb + threadIdx.x / WAVE; r < n_rows; r += gridDim.x * wpb) {
        const int hit = touched[r], t = steps[r] + 1;
        if (!hit) continue;
        const float step = lr / (1.f - powf(b1, (float)t)), sbc2 = sqrtf(1.f - powf(b2, (float)t));
        for (int j = lane; j < BM_DIM; j += WAVE) {
            const size_t i = (size_t)r * BM_DIM + j;
            if (active) {
                const float g = (float)((double)grad[i] / (double)BM_FIX) * scale;
                const float mi = b1 * m[i] + (1.f - b1) * g;
                const float vi = b2 * v[i] + (1.f - b2) * g * g;
                m[i] = mi;
                v[i] = vi;
                p[i] = p[i] * keep - step * mi / (sqrtf(vi) / sbc2 + eps);
            }
            grad[i] = 0;
        }
        if (lane == 0) {
            if (active) steps[r] = t;
            touched[r] = 0;
        }
    }
}

// ---- Mark the addresses of a batch as seen ----
extern "C" __global__ __launch_bounds__(256, 4)
void bm_seen_add(const int* __restrict__ rows, const unsigned int* __restrict__ tags, unsigned int* __restrict__ seen,
                 int N, int log2r) {
    GS_LOOP(r, N * BM_KEYS) {
        const int k = r % BM_KEYS;
        const size_t bit = bm_seen_bit(k, ((size_t)k << log2r) + rows[r], tags[r]);
        atomicOr(&seen[bit >> 5], 1u << (bit & 31));
    }
}

// ---- Who owns a row: majority vote over the stream of addresses ----
// Every use by the owner adds one vote, every use by another address removes
// one; below zero the row goes to a challenger of the batch (the largest tag,
// so the order of the batch does not matter) and starts again from zero.
extern "C" __global__ __launch_bounds__(256, 4)
void bm_owner_tally(const int* __restrict__ rows, const unsigned int* __restrict__ tags, const unsigned int* __restrict__ owner,
                    int* __restrict__ delta, unsigned int* __restrict__ rival, int N, int log2r) {
    GS_LOOP(r, N * BM_KEYS) {
        const size_t row = ((size_t)(r % BM_KEYS) << log2r) + rows[r];
        const int own = owner[row] == tags[r];
        atomicAdd(&delta[row], own ? 1 : -1);
        if (!own) atomicMax(&rival[row], tags[r]);
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void bm_owner_update(unsigned int* __restrict__ owner, int* __restrict__ votes, int* __restrict__ delta,
                     unsigned int* __restrict__ rival, float* __restrict__ p, float* __restrict__ m,
                     float* __restrict__ v, int* __restrict__ steps, int n_rows) {
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
    for (int r = blockIdx.x * wpb + threadIdx.x / WAVE; r < n_rows; r += gridDim.x * wpb) {
        const int c = min(votes[r] + delta[r], 1 << 20);
        const unsigned int next = rival[r];
        const int lost = next != 0 && (c < 0 || owner[r] == 0);
        if (lost)
            for (int j = lane; j < BM_DIM; j += WAVE) {
                const size_t i = (size_t)r * BM_DIM + j;
                p[i] = 0.f; m[i] = 0.f; v[i] = 0.f;
            }
        if (lane == 0) {
            if (lost) { owner[r] = next; steps[r] = 0; }
            votes[r] = lost ? 1 : c;
            delta[r] = 0;
            rival[r] = 0;
        }
    }
}

// ============================================================================
// Count memory
// ============================================================================

// ---- Context rows of orders 3, 4, 6 ending at the input byte; -1 when the
// window does not hold that many bytes yet ----
// log2s = s3 | s4 << 8 | s6 << 16: rows per order, as powers of two.
extern "C" __global__ __launch_bounds__(256, 4)
void bm_contexts(const unsigned char* __restrict__ bytes, const int* __restrict__ ctl, int* __restrict__ ids,
                 unsigned int* __restrict__ tags, int B, int T, int stride, int log2s) {
    const unsigned char* in = bytes + bm_first_byte(ctl, stride);
    const int order[BM_ORDERS] = {3, 4, 6};
    GS_LOOP(n, B * T) {
        const int t = n % T;
        const unsigned char* at = in + (size_t)(n / T) * stride + t;
        for (int k = 0; k < BM_ORDERS; k++) {
            int id = -1;
            if (t + 1 >= order[k]) {
                u64 h = 0;
                for (int j = 0; j < order[k]; j++) h |= (u64)at[-j] << (8 * j);
                const u64 a = bm_join(31 + k, h);
                id = (int)(a & ((1ULL << ((log2s >> (8 * k)) & 255)) - 1));
                if (tags) tags[n * BM_ORDERS + k] = (unsigned int)(a >> 32) | 1u;
            }
            ids[n * BM_ORDERS + k] = id;
        }
    }
}

// ---- log p_memory[n, :] of the counts as they are now ----
// Interpolated Witten-Bell, uniform floor: p <- (c + d * p) / (t + d), from
// order 3 to order 6, t = row total, d = distinct bytes seen. One wave per row.
// seen (may be NULL): orders whose context was never met are skipped instead
// of reading the counts of another context that shares the row.
// feat (may be NULL): feat[n, 1 + k] = log2(1 + t) / 8 of each order used.
// shift: position t of sample b reads the contexts of sample (b + shift) % B.
extern "C" __global__ __launch_bounds__(256, 4)
void bm_count_query(const unsigned short* __restrict__ c0, const unsigned short* __restrict__ c1,
                    const unsigned short* __restrict__ c2, const int* __restrict__ ids,
                    const unsigned int* __restrict__ tags, const unsigned int* __restrict__ seen,
                    float* __restrict__ feat, float* __restrict__ logp, int B, int T, int shift) {
    const unsigned short* tab[BM_ORDERS] = {c0, c1, c2};
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
    const int N = B * T;
    for (int n = blockIdx.x * wpb + threadIdx.x / WAVE; n < N; n += gridDim.x * wpb) {
        const int src = ((n / T + shift) % B) * T + n % T;
        float p[BM_V / WAVE];
        for (int i = 0; i < BM_V / WAVE; i++) p[i] = 1.f / BM_V;
        float ev[BM_ORDERS] = {0.f, 0.f, 0.f};
        for (int k = 0; k < BM_ORDERS; k++) {
            const int id = ids[src * BM_ORDERS + k];
            if (id < 0) continue;
            if (seen) {
                const size_t bit = bm_seen_bit(k, id, tags[src * BM_ORDERS + k]);
                if (((seen[bit >> 5] >> (bit & 31)) & 1) == 0) continue;
            }
            const unsigned short* row = tab[k] + (size_t)id * BM_V;
            float c[BM_V / WAVE], tot = 0.f, dis = 0.f;
            for (int i = 0; i < BM_V / WAVE; i++) {
                c[i] = (float)row[i * WAVE + lane];
                tot += c[i];
                dis += c[i] > 0.f ? 1.f : 0.f;
            }
            tot = wave_sum_f32(tot);
            dis = wave_sum_f32(dis);
            if (tot == 0.f) continue;
            ev[k] = log2f(1.f + tot) * 0.125f;
            const float inv = 1.f / (tot + dis);
            for (int i = 0; i < BM_V / WAVE; i++) p[i] = (c[i] + dis * p[i]) * inv;
        }
        if (feat && lane == 0)
            for (int k = 0; k < BM_ORDERS; k++) feat[(size_t)n * BM_FEATS + 1 + k] = ev[k];
        for (int i = 0; i < BM_V / WAVE; i++) logp[(size_t)n * BM_V + i * WAVE + lane] = logf(p[i]);
    }
}

// ---- counts[ctx(n)][target(n)] += 1 for the whole batch ----
// Two 16-bit cells share one atomic word; bm_count_halve keeps every cell
// below 2^15 between batches, so a batch of up to 2^15 rows cannot carry.
extern "C" __global__ __launch_bounds__(256, 4)
void bm_count_add(unsigned short* __restrict__ c0, unsigned short* __restrict__ c1, unsigned short* __restrict__ c2,
                  const int* __restrict__ ids, const unsigned char* __restrict__ tgt, const int* __restrict__ ctl,
                  int* __restrict__ epoch, int B, int T, int stride) {
    unsigned short* tab[BM_ORDERS] = {c0, c1, c2};
    const unsigned char* tb = tgt + bm_first_byte(ctl, stride);
    if (blockIdx.x == 0 && threadIdx.x == 0) *epoch += 1;
    GS_LOOP(i, B * T * BM_ORDERS) {
        const int n = i / BM_ORDERS, k = i % BM_ORDERS, id = ids[i];
        if (id < 0) continue;
        const size_t cell = (size_t)id * BM_V + tb[(size_t)(n / T) * stride + n % T];
        atomicAdd((unsigned int*)tab[k] + (cell >> 1), 1u << (16 * (cell & 1)));
    }
}

// ---- Halve every row that now has a cell >= 2^15, exactly once ----
// claim[row] holds the epoch of its last halving.
extern "C" __global__ __launch_bounds__(256, 4)
void bm_count_halve(unsigned int* __restrict__ c0, unsigned int* __restrict__ c1, unsigned int* __restrict__ c2,
                    const int* __restrict__ ids, const unsigned char* __restrict__ tgt, const int* __restrict__ ctl,
                    const int* __restrict__ epoch, int* __restrict__ claim, int B, int T, int stride, int log2s) {
    const size_t base[BM_ORDERS] = {0, (size_t)1 << (log2s & 255),
                                    ((size_t)1 << (log2s & 255)) + ((size_t)1 << ((log2s >> 8) & 255))};
    const unsigned char* tb = tgt + bm_first_byte(ctl, stride);
    const int now = *epoch;
    GS_LOOP(i, B * T * BM_ORDERS) {
        const int n = i / BM_ORDERS, k = i % BM_ORDERS, id = ids[i];
        if (id < 0) continue;
        unsigned int* row = (k == 0 ? c0 : (k == 1 ? c1 : c2)) + (size_t)id * (BM_V / 2);
        const int c = tb[(size_t)(n / T) * stride + n % T];
        if (((row[c >> 1] >> (16 * (c & 1))) & 0x8000u) == 0) continue;
        if (atomicExch(&claim[base[k] + id], now) == now) continue;
        for (int w = 0; w < BM_V / 2; w++) row[w] = (row[w] >> 1) & 0x7fff7fffu;
    }
}

// ---- Mark the contexts of a batch as met ----
extern "C" __global__ __launch_bounds__(256, 4)
void bm_count_met(const int* __restrict__ ids, const unsigned int* __restrict__ tags, unsigned int* __restrict__ seen, int N) {
    GS_LOOP(i, N * BM_ORDERS) {
        if (ids[i] < 0) continue;
        const size_t bit = bm_seen_bit(i % BM_ORDERS, ids[i], tags[i]);
        atomicOr(&seen[bit >> 5], 1u << (bit & 31));
    }
}

// ---- feat[n, 0] = mean over the last 32 bytes of log p_memory(byte) / 8 ----
// Uses predictions for bytes that are already input at position t. Dividing by
// 32 also at the window start keeps the sum small while little is known.
extern "C" __global__ __launch_bounds__(256, 4)
void bm_recent(const float* __restrict__ logp, const unsigned char* __restrict__ bytes, const int* __restrict__ ctl,
               float* __restrict__ feat, int B, int T, int stride) {
    const unsigned char* in = bytes + bm_first_byte(ctl, stride);
    GS_LOOP(n, B * T) {
        const int b = n / T, t = n % T;
        float s = 0.f;
        for (int j = 0; j < 32 && t - j >= 1; j++)
            s += logp[(size_t)(n - j - 1) * BM_V + in[(size_t)b * stride + t - j]];
        feat[(size_t)n * BM_FEATS] = s * (1.f / 256.f);
    }
}

// ---- gu[j] = sum_n dalpha[n] * feat[n, j] ----
extern "C" __global__ __launch_bounds__(256, 4)
void bm_feat_grad(const float* __restrict__ dalpha, const float* __restrict__ feat, float* __restrict__ gu, int N, int acc) {
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
    for (int j = blockIdx.x * wpb + threadIdx.x / WAVE; j < BM_FEATS; j += gridDim.x * wpb) {
        float s = 0.f;
        for (int n = lane; n < N; n += WAVE) s += dalpha[n] * feat[(size_t)n * BM_FEATS + j];
        s = wave_sum_f32(s);
        if (lane == 0) gu[j] = acc ? gu[j] + s : s;
    }
}

// ---- alpha[n] = h[n] . w + b;  logits[n] = ms * logits[n] + alpha[n] * logp[n] ----
// alone != 0: alpha = 1 and ms = 0 (the memory by itself).
template <class S>
BM_INLINE void bm_alpha_mix_t(typename S::T* __restrict__ logits, const float* __restrict__ logp, const typename S::T* __restrict__ h,
                              const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ alpha,
                              const float* __restrict__ feat, const float* __restrict__ u, int N, int D, int alone) {
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
    const float ms = alone ? 0.f : 1.f;
    for (int n = blockIdx.x * wpb + threadIdx.x / WAVE; n < N; n += gridDim.x * wpb) {
        float a = 0.f;
        for (int d = lane; d < D; d += WAVE) a += S::load(h + (size_t)n * D + d) * w[d];
        a = alone ? 1.f : wave_sum_f32(a) + b[0];
        if (feat && !alone)
            for (int j = 0; j < BM_FEATS; j++) a += feat[(size_t)n * BM_FEATS + j] * u[j];
        if (lane == 0) alpha[n] = a;
        for (int c = lane; c < BM_V; c += WAVE) {
            const size_t i = (size_t)n * BM_V + c;
            S::store(logits + i, ms * S::load(logits + i) + a * logp[i]);
        }
    }
}

// ---- dalpha[n] = sum_c dlogits[n, c] * logp[n, c];  dh[n] += dalpha[n] * w (dh may be NULL) ----
// 16-bit modes: dlogits and dh (the gradient of the final norm's output) are in the format of the products;
// dlogits carries the loss scale, and so do dalpha, dh and the gradients.
template <class S>
BM_INLINE void bm_alpha_bwd_t(const typename S::T* __restrict__ dlogits, const float* __restrict__ logp, const float* __restrict__ w,
                              typename S::T* __restrict__ dh, float* __restrict__ dalpha, int N, int D) {
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
    for (int n = blockIdx.x * wpb + threadIdx.x / WAVE; n < N; n += gridDim.x * wpb) {
        float a = 0.f;
        for (int c = lane; c < BM_V; c += WAVE) a += S::load(dlogits + (size_t)n * BM_V + c) * logp[(size_t)n * BM_V + c];
        a = wave_sum_f32(a);
        if (lane == 0) dalpha[n] = a;
        if (dh)
            for (int d = lane; d < D; d += WAVE) {
                typename S::T* p = dh + (size_t)n * D + d;
                S::store(p, S::load(p) + a * w[d]);
            }
    }
}

// ---- gw[d] = sum_n dalpha[n] * h[n, d];  gb = sum_n dalpha[n], one wave per output ----
template <class S>
BM_INLINE void bm_alpha_grad_t(const float* __restrict__ dalpha, const typename S::T* __restrict__ h, float* __restrict__ gw,
                               float* __restrict__ gb, int N, int D, int acc) {
    const int lane = threadIdx.x & (WAVE - 1), wpb = blockDim.x / WAVE;
    for (int d = blockIdx.x * wpb + threadIdx.x / WAVE; d <= D; d += gridDim.x * wpb) {
        float s = 0.f;
        for (int n = lane; n < N; n += WAVE) s += dalpha[n] * (d < D ? S::load(h + (size_t)n * D + d) : 1.f);
        s = wave_sum_f32(s);
        if (lane == 0) {
            float* o = d < D ? gw + d : gb;
            *o = acc ? *o + s : s;
        }
    }
}

// ---- Kernels per format of the projection's operands (F32 keeps the plain names) ----
#define BM_KERNEL extern "C" __global__ __launch_bounds__(256, 4)
#define BM_FORMATS(X, S)                                                                                     \
BM_KERNEL void bm_lookup##X(const float* __restrict__ table, const int* __restrict__ rows,                   \
    S::T* __restrict__ H, const float* __restrict__ conf, int N, int log2r) {                                \
    bm_lookup_t<S>(table, rows, H, conf, N, log2r);                                                          \
}                                                                                                            \
BM_KERNEL void bm_gate_bwd##X(const float* __restrict__ dx, const float* __restrict__ g,                     \
    S::T* __restrict__ dy, int N, int D) { bm_gate_bwd_t<S>(dx, g, dy, N, D); }                              \
BM_KERNEL void bm_col_dot##X(const float* __restrict__ a, const S::T* __restrict__ b,                        \
    float* __restrict__ part, int N, int D, int P, int acc) { bm_col_dot_t<S>(a, b, part, N, D, P, acc); }   \
BM_KERNEL void bm_scatter##X(const S::T* __restrict__ dH, const int* __restrict__ rows,                      \
    long long* __restrict__ grad, int* __restrict__ touched, const float* __restrict__ conf,                 \
    const float* __restrict__ ls, int N, int log2r) {                                                        \
    bm_scatter_t<S>(dH, rows, grad, touched, conf, ls, N, log2r);                                            \
}                                                                                                            \
BM_KERNEL void bm_alpha_mix##X(S::T* __restrict__ logits, const float* __restrict__ logp,                    \
    const S::T* __restrict__ h, const float* __restrict__ w, const float* __restrict__ b,                    \
    float* __restrict__ alpha, const float* __restrict__ feat, const float* __restrict__ u,                  \
    int N, int D, int alone) { bm_alpha_mix_t<S>(logits, logp, h, w, b, alpha, feat, u, N, D, alone); }      \
BM_KERNEL void bm_alpha_bwd##X(const S::T* __restrict__ dlogits, const float* __restrict__ logp,             \
    const float* __restrict__ w, S::T* __restrict__ dh, float* __restrict__ dalpha, int N, int D) {          \
    bm_alpha_bwd_t<S>(dlogits, logp, w, dh, dalpha, N, D);                                                   \
}                                                                                                            \
BM_KERNEL void bm_alpha_grad##X(const float* __restrict__ dalpha, const S::T* __restrict__ h,                \
    float* __restrict__ gw, float* __restrict__ gb, int N, int D, int acc) {                                 \
    bm_alpha_grad_t<S>(dalpha, h, gw, gb, N, D, acc);                                                        \
}
#define BM_RESIDUAL(X, S)                                                                                    \
BM_KERNEL void bm_gated_residual##X(float* __restrict__ res, const float* __restrict__ bias,                 \
    const S::T* __restrict__ y, const float* __restrict__ g, int N, int D) {                                 \
    bm_gated_residual_t<S>(res, bias, y, g, N, D);                                                           \
}
BM_FORMATS(, StoreF32)
BM_FORMATS(_f16, StoreF16)
BM_FORMATS(_bf16, StoreBf16)
BM_RESIDUAL(_f16, StoreF16)
BM_RESIDUAL(_bf16, StoreBf16)
