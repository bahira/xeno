#ifndef XENO_EXACT_H
#define XENO_EXACT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#ifdef XENO_EXACT_BUILDING_DLL
#define XENO_EXACT_EXPORT __declspec(dllexport)
#else
#define XENO_EXACT_EXPORT
#endif
#else
#define XENO_EXACT_EXPORT __attribute__((visibility("default")))
#endif

/* =========================================================================
 * XENO-EXACT (Wave 3A): Verifiable Deterministic Numerics Module
 *
 * Strictly positioned as an exactness, anti-cancellation & cryptographic
 * verification substrate (NOT a CPU latency accelerator — see audit §6).
 *
 * Includes:
 *   1. Kulisch 512-bucket zero-cancellation FP32 dot product
 *   2. Welford-Bucket 1-pass anti-cancellation variance (monographie Joyau VII)
 *   3. Associative BF16 bucket-factored GEMV (1T == NT bit-identical, vpmaddwd)
 *   4. Exact 9-bit -> INT8 split identity (m = 2q + r, Turing __dp4a / VNNI)
 *   5. Universal Freivalds verification over F_{2^61-1} (monographie Joyau IX):
 *      - Matvec (r^T y == (r^T W) x mod P)
 *      - 1D Convolution (O(N) Horner: Y(alpha) == X(alpha)*W(alpha) mod P)
 *      - Squared Distance Matrix D_ij (O(ND) exact modular audit, eps == 0)
 * ========================================================================= */

#define XENO_MERSENNE61 ((1ULL << 61) - 1ULL)

/* 1. Kulisch 512-bucket zero-cancellation exact FP32 dot product (carry-resolved limbs) */
XENO_EXACT_EXPORT double xeno_exact_kulisch_dot_f32(
    const float *a, const float *b, size_t n
);

/* 1B. Kulisch 92-limb (4 416-bit, base 2^48) exact FP64 dot product covering [-2148, +2048] */
XENO_EXACT_EXPORT double xeno_exact_kulisch_dot_f64(
    const double *a, const double *b, size_t n
);

/* 2. Welford-Bucket 1-pass anti-cancellation mean & variance (Joyau VII) */
XENO_EXACT_EXPORT void xeno_exact_welford_bucket_f32(
    const float *x, size_t n, double *mean_out, double *var_out
);

/* 3. Associative BF16 bucket-factored GEMV (1T == NT bit-identical) */
XENO_EXACT_EXPORT void xeno_exact_bf16_gemv(
    const uint16_t *w_bf16, const uint16_t *x_bf16,
    size_t rows, size_t cols, int n_threads,
    double *y_out, int64_t *y_raw_mant_dot_out
);

/* 4. Exact 9-bit -> INT8 split dot: m = 2q + r (q in [-127,127], r in {-1,0,1}) */
XENO_EXACT_EXPORT int64_t xeno_exact_bf16_int8_split_dot(
    const uint16_t *w_bf16, const uint16_t *x_bf16, size_t n
);

/* 5A. Universal Freivalds over F_{2^61-1}: Integer Matvec (returns 1=valid, 0=tampered) */
XENO_EXACT_EXPORT int xeno_exact_freivalds_matvec_f61(
    const int64_t *W, const int64_t *x, const int64_t *y,
    size_t rows, size_t cols, uint64_t seed
);

/* 5B. Universal Freivalds over F_{2^61-1}: 1D Full Convolution via O(N) Horner */
XENO_EXACT_EXPORT int xeno_exact_freivalds_conv1d_f61(
    const int64_t *x, size_t nx,
    const int64_t *w, size_t nw,
    const int64_t *y, uint64_t seed
);

/* 5C. Universal Freivalds over F_{2^61-1}: Squared Euclidean Distance Matrix D[nq x nk] */
XENO_EXACT_EXPORT int xeno_exact_freivalds_dist2_f61(
    const int64_t *Q, const int64_t *K, const int64_t *D,
    size_t nq, size_t nk, size_t dim, uint64_t seed
);

/* 5D. Exact BF16 -> F_{2^61-1} encoding (scale 2^134, normal & subnormal safe) +
 *     zero-tolerance Freivalds certification for BF16 matvec (2^268 * W*x mod P61). */
XENO_EXACT_EXPORT uint64_t xeno_exact_bf16_to_m61(uint16_t b);
XENO_EXACT_EXPORT uint64_t xeno_exact_bf16_dot_m61(
    const uint16_t *w_bf16, const uint16_t *x_bf16, size_t n
);
XENO_EXACT_EXPORT int xeno_exact_freivalds_bf16_matvec_f61(
    const uint16_t *W_bf16, const uint16_t *x_bf16, const uint64_t *y_m61,
    size_t rows, size_t cols, uint64_t seed
);

/* 5E. OS CSPRNG 64-bit challenge seed (Linux getrandom / macOS arc4random / Win32 BCrypt / urandom) */
XENO_EXACT_EXPORT int xeno_exact_os_csprng_u64(
    uint64_t *out, const char **source_out
);

#ifdef __cplusplus
}
#endif

#endif /* XENO_EXACT_H */
