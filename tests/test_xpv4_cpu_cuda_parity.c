/* Bit-exact CPU <-> CUDA __dp4a 15-bit formula parity oracle.
 * Mirrors core/cuda/xeno_xpv4_dp4a.cu without requiring nvcc/GPU:
 *   - 15-bit query split: q_hi in [-127, 127], q_lo in [0, 127], q = q_hi * 128 + q_lo
 *   - Branchless box corner selection: b = (q < 0) ? L : U  via (l & m) | (u & ~m)
 *   - Exact int32 __dp4a(q_hi, k, 0) * 128 + __dp4a(q_lo, k, 0) == xl_bucket_dot_i8_i16_exact
 *   - Exact dual bound parity & Freivalds F_{2^61-1} soundness.
 */
#include <stdio.h>
#include <stdint.h>
#include <limits.h>
#include "../core/xpv4/xl_v04_bucket_xpv4.h"

static uint64_t parity_rng(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int32_t dp4a_sim_i8x4(uint32_t a_packed, uint32_t b_packed, int32_t c) {
    int32_t acc = c;
    for (int lane = 0; lane < 4; ++lane) {
        int8_t av = (int8_t)((a_packed >> (lane * 8)) & 0xFFu);
        int8_t bv = (int8_t)((b_packed >> (lane * 8)) & 0xFFu);
        acc += (int32_t)av * (int32_t)bv;
    }
    return acc;
}

static int64_t cuda_15bit_dot_sim(const int8_t *k, const int16_t *q, int D) {
    int32_t acc_hi = 0, acc_lo = 0;
    for (int w = 0; w < (D >> 2); ++w) {
        uint32_t wh = 0, wl = 0, wk = 0;
        for (int b = 0; b < 4; ++b) {
            int d = (w << 2) + b;
            int qv = (int)q[d];
            if (qv < -16256) qv = -16256;
            if (qv >  16256) qv =  16256;
            /* Exact arithmetic split identical to core/cuda/xeno_xpv4_dp4a.cu */
            int q_hi = (qv >= 0) ? (qv >> 7) : -(((-qv) + 127) >> 7);
            int q_lo = qv - (q_hi * 128);
            wh |= ((uint32_t)(uint8_t)(int8_t)q_hi) << (b * 8);
            wl |= ((uint32_t)(uint8_t)(int8_t)q_lo) << (b * 8);
            wk |= ((uint32_t)(uint8_t)k[d]) << (b * 8);
        }
        acc_hi = dp4a_sim_i8x4(wh, wk, acc_hi);
        acc_lo = dp4a_sim_i8x4(wl, wk, acc_lo);
    }
    return ((int64_t)acc_hi * 128LL) + (int64_t)acc_lo;
}

static uint32_t cuda_box_corner_u32(uint32_t l4, uint32_t u4, uint32_t m4) {
    return (l4 & m4) | (u4 & ~m4);
}

int main(void) {
    uint64_t rng = 0x5850563443554441ULL;
    const int trials = 4096;
    int8_t  k[XL_XPV4_D], lo[XL_XPV4_D], hi[XL_XPV4_D];
    int16_t q[XL_XPV4_D];

    /* 1. Verify exact 15-bit split range & round-trip for every q in [-16256, 16256] */
    for (int v = -16256; v <= 16256; ++v) {
        int q_hi = (v >= 0) ? (v >> 7) : -(((-v) + 127) >> 7);
        int q_lo = v - (q_hi * 128);
        if (q_hi < -127 || q_hi > 127 || q_lo < 0 || q_lo > 127 || (q_hi * 128 + q_lo) != v) {
            fprintf(stderr, "FAIL 15-bit split invariant at q=%d\n", v);
            return 1;
        }
    }

    /* 2. Adversarial corner vector: q = +-16256, k = -128 */
    for (int d = 0; d < XL_XPV4_D; ++d) {
        k[d] = INT8_MIN;
        q[d] = (d & 1) ? (int16_t)(-16256) : (int16_t)(16256);
    }
    int64_t r_cpu = xl_bucket_dot_i8_i16_exact(k, q);
    int64_t r_gpu = cuda_15bit_dot_sim(k, q, XL_XPV4_D);
    if (r_cpu != r_gpu || !xl_freivalds_verify_dot(k, q, r_gpu)) {
        fprintf(stderr, "FAIL corner mismatch: cpu=%lld gpu=%lld\n", (long long)r_cpu, (long long)r_gpu);
        return 1;
    }

    /* 3. 4096 random trials: dot parity + branchless box-corner dominance */
    for (int t = 0; t < trials; ++t) {
        uint32_t l4 = 0, u4 = 0, m4 = 0, k4 = 0;
        for (int d = 0; d < XL_XPV4_D; ++d) {
            int8_t a = (int8_t)((int)(parity_rng(&rng) % 256u) - 128);
            int8_t b = (int8_t)((int)(parity_rng(&rng) % 256u) - 128);
            lo[d] = (a < b) ? a : b;
            hi[d] = (a < b) ? b : a;
            int span = (int)hi[d] - (int)lo[d] + 1;
            k[d] = (int8_t)((int)lo[d] + (int)(parity_rng(&rng) % (uint64_t)span));
            q[d] = (int16_t)((int)(parity_rng(&rng) % 32513u) - 16256);
            if (d < 4) {
                l4 |= ((uint32_t)(uint8_t)lo[d]) << (d * 8);
                u4 |= ((uint32_t)(uint8_t)hi[d]) << (d * 8);
                m4 |= ((q[d] < 0) ? 0xFFu : 0x00u) << (d * 8);
                k4 |= ((uint32_t)(uint8_t)k[d]) << (d * 8);
            }
        }
        r_cpu = xl_bucket_dot_i8_i16_exact(k, q);
        r_gpu = cuda_15bit_dot_sim(k, q, XL_XPV4_D);
        if (r_cpu != r_gpu) {
            fprintf(stderr, "FAIL parity trial %d: cpu=%lld gpu=%lld\n", t, (long long)r_cpu, (long long)r_gpu);
            return 1;
        }
        if ((t & 31) == 0 && !xl_freivalds_verify_dot(k, q, r_gpu)) {
            fprintf(stderr, "FAIL Freivalds trial %d\n", t);
            return 1;
        }
        /* Check branchless corner bound on first 4 lanes */
        uint32_t b4 = cuda_box_corner_u32(l4, u4, m4);
        int64_t dot_k = 0, dot_b = 0;
        for (int lane = 0; lane < 4; ++lane) {
            int8_t kv = (int8_t)((k4 >> (lane * 8)) & 0xFFu);
            int8_t bv = (int8_t)((b4 >> (lane * 8)) & 0xFFu);
            dot_k += (int64_t)kv * (int64_t)q[lane];
            dot_b += (int64_t)bv * (int64_t)q[lane];
        }
        if (dot_k > dot_b) {
            fprintf(stderr, "FAIL box corner UB violated at trial %d\n", t);
            return 1;
        }
    }

    printf("PASS CPU<->CUDA 15-bit dp4a parity: D=%d trials=%d Freivalds=OK ABI=0x%08x\n",
           XL_XPV4_D, trials, (unsigned)XL_V04_BUCKET_XPV4_ABI_VERSION);
    return 0;
}
