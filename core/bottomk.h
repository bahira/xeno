// bottomk.h - bottom-k min-hash sketch for provable containment filtering.
//
// Tokens are fixed 8-byte windows, hashed with splitmix64.  The sketch of a
// byte string keeps the k smallest *distinct* hashes.  The containment test
// has ZERO false negatives:
//
//   if A is a subset of B (as a multiset of windows) then
//   bk_contains(sk(A), sk(B)) is true.
//
// Proof: every element of sk(A) is an element of B.  The elements of B that
// are strictly below its k-th smallest hash are exactly sk(B) (all of them),
// so any sk(A) element below that threshold is found in sk(B) by binary
// search; elements at or above it are ignored (conservative).  Hash
// collisions can only make sketches share elements, i.e. weaken the filter -
// never break the guarantee.
//
// Sketches merge exactly: sk(A u B) = k smallest of sk(A) u sk(B), which is
// what the boundary-spanning search case needs (a needle ending in block i
// lies in blocks i-1 and i, so test it against the merged sketch).
#ifndef XENO_BOTTOMK_H
#define XENO_BOTTOMK_H

#include <stdint.h>
#include <stddef.h>

#define BK_K 32
#define BK_W 8

typedef struct { uint64_t v[BK_K]; uint32_t n; } BottomK;

static uint64_t bk_hash(uint64_t v) {   // splitmix64 finalizer
    v ^= v >> 30; v *= 0xBF58476D1CE4E5B9ULL;
    v ^= v >> 27; v *= 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

static void bk_init(BottomK *s) { s->n = 0; }

static void bk_add_hash(BottomK *s, uint64_t h) {
    if (s->n == BK_K && h >= s->v[BK_K - 1]) return;
    uint32_t pos = 0;
    while (pos < s->n && s->v[pos] < h) pos++;
    if (pos < s->n && s->v[pos] == h) return;          // distinct only
    uint32_t last = s->n < BK_K ? s->n : BK_K - 1;
    for (uint32_t j = last; j > pos; j--) s->v[j] = s->v[j - 1];
    s->v[pos] = h;
    if (s->n < BK_K) s->n++;
}

// Explicit little-endian window load: the sketch must not depend on the
// machine's byte order (it is stored on disk and compared across builds).
static uint64_t bk_ld64(const uint8_t *p) {
    return (uint64_t)p[0] | (uint64_t)p[1] << 8 | (uint64_t)p[2] << 16 |
           (uint64_t)p[3] << 24 | (uint64_t)p[4] << 32 | (uint64_t)p[5] << 40 |
           (uint64_t)p[6] << 48 | (uint64_t)p[7] << 56;
}

static void bk_add_bytes(BottomK *s, const uint8_t *p, size_t n) {
    if (n < BK_W) return;
    for (size_t i = 0; i + BK_W <= n; i++) bk_add_hash(s, bk_hash(bk_ld64(p + i)));
}

static void bk_merge(BottomK *dst, const BottomK *src) {
    for (uint32_t i = 0; i < src->n; i++) bk_add_hash(dst, src->v[i]);
}

static int bk_contains(const BottomK *a, const BottomK *b) {
    if (a->n > b->n) return 0;               // distinct(A) subset of distinct(B)
    if (a->n == 0) return 1;
    uint64_t t = b->v[b->n - 1];
    for (uint32_t i = 0; i < a->n; i++) {
        if (a->v[i] > t) break;              // conservative: at the threshold
        uint32_t lo = 0, hi = b->n;
        while (lo < hi) {
            uint32_t mid = (lo + hi) / 2;
            if (b->v[mid] < a->v[i]) lo = mid + 1; else hi = mid;
        }
        if (lo >= b->n || b->v[lo] != a->v[i]) return 0;
    }
    return 1;
}

#endif
