// liquid.hip — Gated leaky integrator over time ("liquid" layer), forward and
// backward, for whole batches.
//
// Per sample b and channel s:
//   a_t = sigmoid(l_t),  h_t = (1 - a_t) h_{t-1} + a_t z_t,  h_{-1} = 0
//   y_t = h_t * silu(g_t)
//
// Layout (N = B*T rows): X, dX [N, 3S], one row = [z | g | l] (the output of
// ONE projection); H, Y, dY [N, S].
// Frozen gate: `lconst` [S] replaces l_t for every t, and dl = 0.
// PAR kernels (liquid layer next to an attention, arch.rs): `lconst` [S] is a
// trained bias, l_t + lconst takes the place of l_t, and the backward also
// writes its gradient per sample, db [B, S] = sum_t dl_t.
//
// Parallel in time: each step is an affine map h -> c h + e, and affine maps
// compose associatively. One workgroup owns WAVE channels of one sample and
// splits the T steps into one chunk per wave. Phase 1 composes every chunk
// into one map (A, E), phase 2 walks the chunk maps in LDS to get the state at
// the start of each chunk, phase 3 runs the recurrence of the chunk from it.
//
// Deterministic: fixed order, no atomics; the split depends only on T and WAVE.
//
// X, Y, dY and dX are operands of matrix products: one kernel per format
// (half.h). H and all arithmetic are F32.
#include "common.h"
#include "half.h"

#define LQ_BLOCK  256
#define LQ_CHUNKS (LQ_BLOCK / WAVE)

#define LQ_INLINE __device__ __forceinline__

// Work owned by one lane: sample, channel and a range of time steps.
struct LqSpan {
    int b, s, t0, t1, chunk, lane;
    bool live;
    LQ_INLINE LqSpan(int T, int S) {
        const int groups = (S + WAVE - 1) / WAVE;
        b = blockIdx.x / groups;
        lane = threadIdx.x & (WAVE - 1);
        chunk = threadIdx.x / WAVE;
        const int ch = (blockIdx.x % groups) * WAVE + lane;
        live = ch < S;
        s = live ? ch : S - 1;
        const int len = (T + LQ_CHUNKS - 1) / LQ_CHUNKS;
        t0 = min(chunk * len, T);
        t1 = min(t0 + len, T);
    }
};

LQ_INLINE float lq_sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

// ---- Constant channel: x[n, 0] = v for every row ----
// The liquid projections read a constant 1 in place of input channel 0, so
// column 0 of each weight matrix is the bias of that projection.
template <class S>
LQ_INLINE void liquid_set_channel0(typename S::T* __restrict__ x, int N, int D, float v) {
    GS_LOOP(n, N) S::store(x + (size_t)n * D, v);
}

// ---- Forward. Grid: B * ceil(S / WAVE) blocks of 256 threads ----
template <class F, bool PAR>
LQ_INLINE float lq_gate(const typename F::T* x, const float* lconst, float a0, int S, int s) {
    if (PAR) return lq_sigmoid(F::load(x + 2 * S) + lconst[s]);
    return lconst ? a0 : lq_sigmoid(F::load(x + 2 * S));
}

template <class F, bool PAR>
LQ_INLINE void liquid_fwd(const typename F::T* __restrict__ X, const float* __restrict__ lconst,
                          float* __restrict__ H, typename F::T* __restrict__ Y, int B, int T, int S) {
    __shared__ float sa[LQ_BLOCK], se[LQ_BLOCK];
    const LqSpan w(T, S);
    const size_t base = (size_t)w.b * T;
    const typename F::T* x0 = X + (base + w.t0) * (3 * S) + w.s;
    const float a0 = lconst ? lq_sigmoid(lconst[w.s]) : 0.f;

    float A = 1.f, E = 0.f;
    if (w.chunk < LQ_CHUNKS - 1) {
        const typename F::T* x = x0;
        for (int t = w.t0; t < w.t1; t++, x += 3 * S) {
            const float a = lq_gate<F, PAR>(x, lconst, a0, S, w.s);
            const float c = 1.f - a;
            E = c * E + a * F::load(x);
            A = c * A;
        }
    }
    sa[threadIdx.x] = A;
    se[threadIdx.x] = E;
    __syncthreads();
    float h = 0.f;
    for (int k = 0; k < w.chunk; k++)
        h = sa[k * WAVE + w.lane] * h + se[k * WAVE + w.lane];

    const typename F::T* x = x0;
    float* ho = H + (base + w.t0) * S + w.s;
    typename F::T* yo = Y + (base + w.t0) * S + w.s;
    for (int t = w.t0; t < w.t1; t++, x += 3 * S, ho += S, yo += S) {
        const float a = lq_gate<F, PAR>(x, lconst, a0, S, w.s);
        h = (1.f - a) * h + a * F::load(x);
        const float g = F::load(x + S);
        const float y = h * g * lq_sigmoid(g);
        if (w.live) { *ho = h; F::store(yo, y); }
    }
}

// ---- Backward. Same grid ----
// v_t = dY_t * silu(g_t) + (1 - a_{t+1}) v_{t+1}   (adjoint of h_t, scan from the end)
// dz_t = a_t v_t,  dl_t = v_t (z_t - h_{t-1}) a_t (1 - a_t),  dg_t = dY_t h_t silu'(g_t)
template <class F, bool PAR>
LQ_INLINE void liquid_bwd(const typename F::T* __restrict__ X, const float* __restrict__ lconst,
                          const float* __restrict__ H, const typename F::T* __restrict__ dY,
                          typename F::T* __restrict__ dX, float* __restrict__ db, int B, int T, int S) {
    __shared__ float sa[LQ_BLOCK], se[LQ_BLOCK];
    const LqSpan w(T, S);
    const size_t base = (size_t)w.b * T;
    const float a0 = lconst ? lq_sigmoid(lconst[w.s]) : 0.f;

    // Chunk map: adjoint carried into the last step -> carried out of the first.
    float A = 1.f, E = 0.f;
    if (w.chunk > 0) {
        for (int t = w.t1 - 1; t >= w.t0; t--) {
            const typename F::T* x = X + (base + t) * (3 * S) + w.s;
            const float g = F::load(x + S);
            const float c = 1.f - lq_gate<F, PAR>(x, lconst, a0, S, w.s);
            E = c * (F::load(dY + (base + t) * S + w.s) * (g * lq_sigmoid(g)) + E);
            A = c * A;
        }
    }
    sa[threadIdx.x] = A;
    se[threadIdx.x] = E;
    __syncthreads();
    float m = 0.f;
    for (int k = LQ_CHUNKS - 1; k > w.chunk; k--)
        m = sa[k * WAVE + w.lane] * m + se[k * WAVE + w.lane];

    float sum = 0.f;
    for (int t = w.t1 - 1; t >= w.t0; t--) {
        const size_t xo = (base + t) * (3 * S) + w.s, ho = (base + t) * S + w.s;
        const float z = F::load(X + xo), g = F::load(X + xo + S);
        const float a = lq_gate<F, PAR>(X + xo, lconst, a0, S, w.s);
        const float c = 1.f - a;
        const float sg = lq_sigmoid(g), dy = F::load(dY + ho);
        const float hp = t > 0 ? H[ho - S] : 0.f;
        const float v = dy * (g * sg) + m;
        const float dl = v * (z - hp) * a * c;
        if (PAR) sum += dl;
        if (w.live) {
            F::store(dX + xo, a * v);
            F::store(dX + xo + S, dy * H[ho] * sg * (1.f + g * (1.f - sg)));
            F::store(dX + xo + 2 * S, !PAR && lconst ? 0.f : dl);
        }
        m = c * v;
    }
    if (PAR) {
        __syncthreads();
        sa[threadIdx.x] = sum;
        __syncthreads();
        if (w.chunk == 0 && w.live) {
            float s = 0.f;
            for (int k = 0; k < LQ_CHUNKS; k++) s += sa[k * WAVE + w.lane];
            db[(size_t)w.b * S + w.s] = s;
        }
    }
}

// ---- Kernels per storage format ----
#define LQ_FORMATS(X, F)                                                                                \
extern "C" __global__ __launch_bounds__(256, 4)                                                         \
void liquid_set_channel0##X(F::T* __restrict__ x, int N, int D, float v) {                              \
    liquid_set_channel0<F>(x, N, D, v);                                                                 \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(LQ_BLOCK, 4)                                                    \
void liquid_fwd##X(const F::T* __restrict__ x, const float* __restrict__ lconst,                        \
                   float* __restrict__ H, F::T* __restrict__ Y, int B, int T, int S) {                  \
    liquid_fwd<F, false>(x, lconst, H, Y, B, T, S);                                                     \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(LQ_BLOCK, 4)                                                    \
void liquid_bwd##X(const F::T* __restrict__ x, const float* __restrict__ lconst,                        \
                   const float* __restrict__ H, const F::T* __restrict__ dY,                            \
                   F::T* __restrict__ dX, int B, int T, int S) {                                        \
    liquid_bwd<F, false>(x, lconst, H, dY, dX, nullptr, B, T, S);                                       \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(LQ_BLOCK, 4)                                                    \
void liquid_par_fwd##X(const F::T* __restrict__ x, const float* __restrict__ bias,                      \
                       float* __restrict__ H, F::T* __restrict__ Y, int B, int T, int S) {              \
    liquid_fwd<F, true>(x, bias, H, Y, B, T, S);                                                        \
}                                                                                                       \
extern "C" __global__ __launch_bounds__(LQ_BLOCK, 4)                                                    \
void liquid_par_bwd##X(const F::T* __restrict__ x, const float* __restrict__ bias,                      \
                       const float* __restrict__ H, const F::T* __restrict__ dY,                        \
                       F::T* __restrict__ dX, float* __restrict__ db, int B, int T, int S) {            \
    liquid_bwd<F, true>(x, bias, H, dY, dX, db, B, T, S);                                               \
}
LQ_FORMATS(_f32, StoreF32)
LQ_FORMATS(_f16, StoreF16)
LQ_FORMATS(_bf16, StoreBf16)
