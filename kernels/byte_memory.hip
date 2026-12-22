// byte_memory.hip — searching a large text by the raw bytes of a question
// (crates/iara-brasa/src/byte_memory.rs). The text and its suffix array (5-byte
// positions of word starts, ordered by the 256 bytes that follow) live in VRAM.
// Every kernel mirrors a host function of byte_memory.rs exactly: probe, bound, mask.
#include "common.h"

typedef unsigned long long u64;
#define BM_KERNEL extern "C" __global__ __launch_bounds__(256)
#define BM_INLINE __device__ __forceinline__

BM_INLINE bool bm_word(unsigned c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}

BM_INLINE bool bm_start(const unsigned char* t, u64 i) {
    unsigned c = t[i];
    return bm_word(c) && !(c >= 0x80 && c < 0xC0) && (i == 0 || !bm_word(t[i - 1]));
}

BM_INLINE u64 bm_at(const unsigned char* sa, u64 i) {
    const unsigned char* p = sa + i * 5;
    return (u64)p[0] | (u64)p[1] << 8 | (u64)p[2] << 16 | (u64)p[3] << 24 | (u64)p[4] << 32;
}

BM_INLINE int bm_byte(const unsigned char* t, u64 n, u64 p) { return p < n ? (int)t[p] : -1; }

// One thread per (question, word start): longest match, narrowing the range byte by byte.
// out[7k..]: raw, word lo, word hi, word len, run lo, run hi, run len.
BM_KERNEL void bm_probe(const unsigned char* __restrict__ t, const unsigned char* __restrict__ sa, const u64* __restrict__ meta,
                        const unsigned char* __restrict__ qb, const unsigned* __restrict__ qoff, const unsigned* __restrict__ qlen,
                        const unsigned* __restrict__ at, u64* __restrict__ out, int jobs, int max_match) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= jobs) return;
    const u64 n = meta[0], count = meta[1];
    const unsigned char* q = qb + qoff[k];
    const unsigned ql = qlen[k], i = at[k];
    u64 lo = 0, hi = count, wl = 0, wh = 0, wn = 0, rl = 0, rh = 0, rn = 0;
    unsigned l = 0;
    while (l < (unsigned)max_match && i + l < ql) {
        const int c = q[i + l];
        u64 a = lo, b = hi;
        while (a < b) { u64 m = (a + b) / 2; if (bm_byte(t, n, bm_at(sa, m) + l) < c) a = m + 1; else b = m; }
        const u64 first = a;
        b = hi;
        while (a < b) { u64 m = (a + b) / 2; if (bm_byte(t, n, bm_at(sa, m) + l) <= c) a = m + 1; else b = m; }
        if (first >= a) break;
        lo = first; hi = a; l++;
        if (bm_word(q[i + l - 1]) && (i + l == ql || !bm_word(q[i + l]))) {
            rl = lo; rh = hi; rn = l;
            if (wn == 0) { wl = lo; wh = hi; wn = l; }
        }
    }
    u64* o = out + (u64)k * 7;
    o[0] = l; o[1] = wl; o[2] = wh; o[3] = wn; o[4] = rl; o[5] = rh; o[6] = rn;
}

BM_INLINE u64 bm_fnv(u64 h, unsigned c) { return (h ^ (u64)c) * 0x100000001b3ull; }

// One thread per mention: window cut at document and sentence boundaries, and its hash.
// out[3k..]: a, b, hash.
BM_KERNEL void bm_bounds(const unsigned char* __restrict__ t, const unsigned char* __restrict__ sa, const u64* __restrict__ meta,
                         const u64* __restrict__ idx, const unsigned* __restrict__ len, u64* __restrict__ out, int jobs, int half) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= jobs) return;
    const u64 n = meta[0];
    const u64 pos = bm_at(sa, idx[k]), L = len[k];
    const u64 la = pos > (u64)half ? pos - half : 0;
    const u64 lb = pos + L + half < n ? pos + L + half : n;
    long long doc = -1, sent = -1;
    u64 j = pos;
    while (j > la) {
        j--;
        const unsigned c = t[j];
        if (c == '\n') {
            if (j > 0 && t[j - 1] == '\n') { doc = j + 1; break; }
            sent = j + 1;
        } else if ((c == '.' || c == '!' || c == '?') && j + 1 < pos && t[j + 1] == ' ') {
            sent = j + 2;
        }
    }
    u64 a;
    if (doc >= 0) a = doc; else if (sent >= 0) a = sent; else if (la == 0) a = 0;
    else { a = la; while (a < pos && !bm_start(t, a)) a++; }
    doc = -1; sent = -1;
    j = pos + L;
    while (j < lb) {
        const unsigned c = t[j];
        if (c == '\n') {
            if (j + 1 < n && t[j + 1] == '\n') { doc = j; break; }
            sent = j;
        } else if ((c == '.' || c == '!' || c == '?') && (j + 1 == n || t[j + 1] == ' ' || t[j + 1] == '\n')) {
            sent = j + 1;
        }
        j++;
    }
    u64 b;
    if (doc >= 0) b = doc; else if (sent >= 0) b = sent; else if (lb == n) b = n;
    else { b = lb; while (b > pos + L && t[b] != ' ') b--; }
    u64 h = 0xcbf29ce484222325ull;
    bool gap = false, any = false;
    for (u64 x = a; x < b; x++) {
        unsigned c = t[x];
        if (bm_word(c)) {
            if (gap && any) h = bm_fnv(h, ' ');
            if (c >= 'A' && c <= 'Z') c += 32;
            h = bm_fnv(h, c);
            gap = false; any = true;
        } else gap = true;
    }
    u64* o = out + (u64)k * 3;
    o[0] = a; o[1] = b; o[2] = h;
}

// One thread per window: which runs of its question occur in it, and the span of their first occurrences.
// out[2k..]: mask, span.
BM_KERNEL void bm_mask(const unsigned char* __restrict__ t, const u64* __restrict__ ab, const unsigned* __restrict__ q,
                       const unsigned* __restrict__ first, const unsigned* __restrict__ off, const unsigned* __restrict__ len,
                       const unsigned char* __restrict__ sb, unsigned* __restrict__ out, int jobs) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= jobs) return;
    const u64 a = ab[2 * (u64)k], b = ab[2 * (u64)k + 1];
    const u64 w = b - a;
    const unsigned qi = q[k];
    unsigned m = 0;
    u64 lo = ~0ull, hi = 0;
    for (unsigned r = first[qi]; r < first[qi + 1]; r++) {
        const unsigned char* s = sb + off[r];
        const u64 L = len[r];
        if (L == 0 || L > w) continue;
        for (u64 x = 0; x + L <= w; x++) {
            if (t[a + x] != s[0]) continue;
            u64 y = 1;
            while (y < L && t[a + x + y] == s[y]) y++;
            if (y == L) {
                m |= 1u << (r - first[qi]);
                if (x < lo) lo = x;
                if (x + L > hi) hi = x + L;
                break;
            }
        }
    }
    out[2 * (u64)k] = m;
    out[2 * (u64)k + 1] = m ? (unsigned)(hi - lo) : 0;
}
