#include "xeno_exact.h"
#include "xeno_algebraic_jewels.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t g_rng = 0x20261228BEEFCAFEULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double rand_u01(void) { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
static double rand_norm(void) {
    double u1 = rand_u01(); if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * rand_u01());
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static int test_kulisch_f32_adjacent_and_f64(void) {
    /* 1. Adjacent-exponent cancellation in FP32 (where naive ascending double sum fails!) */
    float big = ldexpf(1.0f, 100);
    float mid = ldexpf(1.0f, 76);
    float a32[4] = { big, 1.0f, -(big - mid), -mid };
    float b32[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    double got32 = xeno_exact_kulisch_dot_f32(a32, b32, 4u);
    if (fabs(got32 - 1.0) != 0.0) {
        fprintf(stderr, "FAIL: Kulisch f32 adjacent cancellation got=%.17g (expected 1.0)\n", got32);
        return 1;
    }
    /* Negative result check */
    float a32n[4] = { -big, -2.5f, (big - mid), mid };
    double got32n = xeno_exact_kulisch_dot_f32(a32n, b32, 4u);
    if (fabs(got32n - (-2.5)) != 0.0) {
        fprintf(stderr, "FAIL: Kulisch f32 negative got=%.17g (expected -2.5)\n", got32n);
        return 1;
    }

    /* 2. Kulisch92 FP64 extreme cancellation + DBL_MAX^2 + DBL_TRUE_MIN^2 */
    double pi = 3.14159265358979323846;
    double a64[5] = { 1e300, 1e18, pi, -1e18, -1e300 };
    double b64[5] = { 1e300, 1e18, 1.0, 1e18, 1e300 };
    double got64 = xeno_exact_kulisch_dot_f64(a64, b64, 5u);
    if (fabs(got64 - pi) > 1e-15) {
        fprintf(stderr, "FAIL: Kulisch92 f64 got=%.17g err=%.3e\n", got64, fabs(got64 - pi));
        return 1;
    }
    double am[3] = { DBL_MAX, pi, -DBL_MAX };
    double bm[3] = { DBL_MAX, 1.0, DBL_MAX };
    double gotm = xeno_exact_kulisch_dot_f64(am, bm, 3u);
    if (fabs(gotm - pi) > 1e-15) {
        fprintf(stderr, "FAIL: Kulisch92 DBL_MAX^2 got=%.17g err=%.3e\n", gotm, fabs(gotm - pi));
        return 1;
    }
    double amin[2] = { DBL_TRUE_MIN, -DBL_TRUE_MIN };
    double bmin[2] = { DBL_TRUE_MIN, DBL_TRUE_MIN };
    if (xeno_exact_kulisch_dot_f64(amin, bmin, 2u) != 0.0) {
        fprintf(stderr, "FAIL: Kulisch92 DBL_TRUE_MIN^2 != 0\n");
        return 1;
    }
    /* Periodic flush stress test: N = 100 000 mixed signs (exact symmetry cancels to 3.14159...) */
    const size_t N = 100001u;
    double *xa = (double *)malloc(N * sizeof(double));
    double *xb = (double *)malloc(N * sizeof(double));
    for (size_t i = 0; i < 50000u; i++) {
        double v = (rand_norm()) * 1e100;
        xa[2 * i] = v;       xb[2 * i] = 1e100;
        xa[2 * i + 1] = -v;  xb[2 * i + 1] = 1e100;
    }
    xa[100000u] = pi; xb[100000u] = 1.0;
    double gots = xeno_exact_kulisch_dot_f64(xa, xb, N);
    free(xa); free(xb);
    if (fabs(gots - pi) > 1e-15) {
        fprintf(stderr, "FAIL: Kulisch92 N=100001 flush got=%.17g\n", gots);
        return 1;
    }
    printf("[PASS] Kulisch f32 adjacent-cancel (err=0) + Kulisch92 f64 (1e300^2, DBL_MAX^2, N=100k flush: err=0)\n");
    return 0;
}

static int test_freivalds_bf16_f61(void) {
    const size_t R = 64u, C = 128u;
    uint16_t *W = (uint16_t *)malloc(R * C * sizeof(uint16_t));
    uint16_t *x = (uint16_t *)malloc(C * sizeof(uint16_t));
    uint64_t *y = (uint64_t *)malloc(R * sizeof(uint64_t));
    for (size_t i = 0; i < R * C; i++) W[i] = f32_to_bf16((float)(rand_norm() * 0.05));
    for (size_t j = 0; j < C; j++) x[j] = f32_to_bf16((float)(rand_norm() * 0.2));
    /* Inject subnormal & +/-0.0 edge cases */
    W[0] = 0x0000u; W[1] = 0x8000u; W[2] = 0x0013u; W[3] = 0x8047u;
    x[2] = 0x0055u; x[3] = 0x8000u;

    for (size_t i = 0; i < R; i++) y[i] = xeno_exact_bf16_dot_m61(W + i * C, x, C);
    if (xeno_exact_freivalds_bf16_matvec_f61(W, x, y, R, C, 99991ULL) != 1) {
        fprintf(stderr, "FAIL: BF16 Freivalds rejected honest output!\n");
        free(W); free(x); free(y);
        return 1;
    }
    int caught = 0;
    for (int t = 0; t < 200; t++) {
        size_t p = (size_t)(next_u64() % R);
        y[p] = (y[p] ^ 1ULL) % XENO_MERSENNE61;
        if (xeno_exact_freivalds_bf16_matvec_f61(W, x, y, R, C, (uint64_t)(5000 + t)) == 0) caught++;
        y[p] = xeno_exact_bf16_dot_m61(W + p * C, x, C);
    }
    free(W); free(x); free(y);
    if (caught != 200) {
        fprintf(stderr, "FAIL: BF16 Freivalds caught %d/200\n", caught);
        return 1;
    }
    printf("[PASS] BF16 Freivalds F_{2^61-1} (subnormal/+-0 safe, honest=1, 1-bit forgery caught=200/200)\n");
    return 0;
}

static int test_quad_dinkelbach_acoustic(void) {
    /* 1. Adversarial bound soundness across 5 000 random balls (all 3 modes) */
    const int D = 64;
    float *pts = (float *)malloc(16u * D * sizeof(float));
    float *qr = (float *)malloc(D * sizeof(float));
    float *qi = (float *)malloc(D * sizeof(float));
    const float *Qre_arr[1] = { qr };
    const float *Qim_arr[1] = { qi };
    for (int t = 0; t < 5000; t++) {
        float ctr[64];
        for (int d = 0; d < D; d++) ctr[d] = (float)rand_norm();
        float rad = (float)(rand_u01() * 0.5);
        for (int i = 0; i < 16; i++) {
            float v[64], n2 = 0.0f;
            for (int d = 0; d < D; d++) { v[d] = (float)rand_norm(); n2 += v[d] * v[d]; }
            float s = rad * (float)rand_u01() / sqrtf(n2 + 1e-12f);
            for (int d = 0; d < D; d++) pts[i * D + d] = ctr[d] + v[d] * s;
        }
        for (int d = 0; d < D; d++) { qr[d] = (float)rand_norm(); qi[d] = (float)rand_norm(); }
        xeno_quad_index_t idx;
        if (xeno_quad_index_build(&idx, pts, 16, D, 16) != 0) return 1;
        double true_min = DBL_MAX;
        for (int i = 0; i < 16; i++) {
            double dr = 0.0, di = 0.0;
            for (int d = 0; d < D; d++) { dr += qr[d] * pts[i * D + d]; di += qi[d] * pts[i * D + d]; }
            double v = dr * dr + di * di;
            if (v < true_min) true_min = v;
        }
        double nr = 0.0, ni = 0.0;
        for (int d = 0; d < D; d++) { nr += qr[d] * qr[d]; ni += qi[d] * qi[d]; }
        nr = sqrt(nr); ni = sqrt(ni);
        double smax = xeno_mat2_sigma_max(qr, qi, D);
        for (int mode = 0; mode < 3; mode++) {
            double lb = xeno_quad_block_penalty_lb(&idx, 0, 1, Qre_arr, Qim_arr, &nr, &ni, &smax,
                                                   (xeno_quad_lb_mode_t)mode);
            if (lb > true_min + 1e-9) {
                fprintf(stderr, "FAIL: quad LB violation mode=%d lb=%.12g true_min=%.12g\n", mode, lb, true_min);
                xeno_quad_index_free(&idx);
                free(pts); free(qr); free(qi);
                return 1;
            }
        }
        xeno_quad_index_free(&idx);
    }
    free(pts); free(qr); free(qi);

    /* 2. Full 65 536 wavefronts, 2 sensitive organs, tight clusters (compare SEP_BALL vs DISK_SVD vs COMBINED) */
    const int N = 65536, BS = 64, NB = N / BS;
    float *wf = (float *)malloc((size_t)N * D * sizeof(float));
    for (int b = 0; b < NB; b++) {
        float c[64], n2 = 0.0f;
        for (int d = 0; d < D; d++) { c[d] = (float)rand_norm(); n2 += c[d] * c[d]; }
        float inv = 1.0f / sqrtf(n2);
        for (int d = 0; d < D; d++) c[d] *= inv;
        for (int j = 0; j < BS; j++) {
            float *k = wf + (size_t)(b * BS + j) * D;
            float kn2 = 0.0f;
            for (int d = 0; d < D; d++) { k[d] = c[d] + 0.025f * (float)rand_norm(); kn2 += k[d] * k[d]; }
            float kinv = 1.0f / sqrtf(kn2);
            for (int d = 0; d < D; d++) k[d] *= kinv;
        }
    }
    float QA[64], QB0r[64], QB0i[64], QB1r[64], QB1i[64];
    float nA = 0, n0r = 0, n0i = 0, n1r = 0, n1i = 0;
    for (int d = 0; d < D; d++) {
        QA[d] = (float)rand_norm(); nA += QA[d] * QA[d];
    }
    for (int d = 0; d < D; d++) QA[d] /= sqrtf(nA);
    for (int d = 0; d < D; d++) {
        QB0r[d] = 0.75f * QA[d] + 0.6f * (float)rand_norm(); n0r += QB0r[d] * QB0r[d];
        QB0i[d] = 0.50f * QB0r[d] + 0.7f * (float)rand_norm(); n0i += QB0i[d] * QB0i[d];
        QB1r[d] = 0.65f * QA[d] + 0.7f * (float)rand_norm(); n1r += QB1r[d] * QB1r[d];
        QB1i[d] = (float)rand_norm(); n1i += QB1i[d] * QB1i[d];
    }
    for (int d = 0; d < D; d++) {
        QB0r[d] /= sqrtf(n0r); QB0i[d] /= sqrtf(n0i);
        QB1r[d] /= sqrtf(n1r); QB1i[d] /= sqrtf(n1i);
    }
    const float *Qre[2] = { QB0r, QB1r };
    const float *Qim[2] = { QB0i, QB1i };
    const double c_den = 1e-4;

    /* Brute-force exact oracle */
    int bf_idx = 0;
    double bf_ratio = -DBL_MAX;
    for (int t = 0; t < N; t++) {
        const float *k = wf + (size_t)t * D;
        double nm = 0.0, dn = c_den;
        for (int d = 0; d < D; d++) nm += (double)QA[d] * (double)k[d];
        for (int m = 0; m < 2; m++) {
            double dr = 0.0, di = 0.0;
            for (int d = 0; d < D; d++) { dr += (double)Qre[m][d] * (double)k[d]; di += (double)Qim[m][d] * (double)k[d]; }
            dn += dr * dr + di * di;
        }
        double r = nm / dn;
        if (r > bf_ratio) { bf_ratio = r; bf_idx = t; }
    }

    xeno_quad_index_t idx;
    if (xeno_quad_index_build(&idx, wf, N, D, BS) != 0) return 1;
    uint64_t opened[3] = {0, 0, 0};
    double ms[3] = {0, 0, 0};
    for (int mode = 0; mode < 3; mode++) {
        xeno_quad_result_t res;
        double t0 = now_ms();
        xeno_quad_dinkelbach_bb(&idx, QA, 0.0, 2, Qre, Qim, c_den, (xeno_quad_lb_mode_t)mode, 20, &res);
        ms[mode] = now_ms() - t0;
        opened[mode] = res.blocks_opened;
        if (fabs(res.best_ratio - bf_ratio) > 1e-10 * (1.0 + fabs(bf_ratio)) || res.best_idx != bf_idx) {
            fprintf(stderr, "FAIL: quad Dinkelbach mode=%d idx=%d (bf=%d) ratio=%.12g (bf=%.12g)\n",
                    mode, res.best_idx, bf_idx, res.best_ratio, bf_ratio);
            xeno_quad_index_free(&idx); free(wf);
            return 1;
        }
    }
    printf("[PASS] Multi-organ Acoustic Dinkelbach (N=65536, 2 organs, 0/5000 viol, exact==BF #%d ratio=%.4f)\n"
           "       blocks opened: SEP_BALL=%llu (%.2f ms) | DISK_SVD=%llu (%.2f ms) | COMBINED=%llu (%.2f ms)\n",
           bf_idx, bf_ratio,
           (unsigned long long)opened[0], ms[0],
           (unsigned long long)opened[1], ms[1],
           (unsigned long long)opened[2], ms[2]);
    xeno_quad_index_free(&idx);
    free(wf);
    return 0;
}

/* Matrix exponential for small Hermitian H via Taylor series (exact to <1e-15 for ||H||<=0.5) */
static xeno_su4_t su4_expm_ih(const xeno_c64_t H[16]) {
    xeno_su4_t term, sum, iH;
    memset(&term, 0, sizeof(term));
    memset(&sum, 0, sizeof(sum));
    for (int r = 0; r < 4; r++) { term.m[r * 4 + r].re = 1.0; sum.m[r * 4 + r].re = 1.0; }
    for (int i = 0; i < 16; i++) { iH.m[i].re = -H[i].im; iH.m[i].im = H[i].re; }
    for (int k = 1; k <= 28; k++) {
        term = xeno_su4_mul(&term, &iH);
        double inv = 1.0 / (double)k;
        for (int i = 0; i < 16; i++) {
            term.m[i].re *= inv; term.m[i].im *= inv;
            sum.m[i].re += term.m[i].re; sum.m[i].im += term.m[i].im;
        }
    }
    return sum;
}

static void rand_su2(xeno_su2_t *U) {
    /* Quaternion parameterization of SU(2): exact det=+1, unitary! */
    double a = rand_norm(), b = rand_norm(), c = rand_norm(), d = rand_norm();
    double n = sqrt(a * a + b * b + c * c + d * d);
    a /= n; b /= n; c /= n; d /= n;
    U->m[0].re = a;  U->m[0].im = b;
    U->m[1].re = c;  U->m[1].im = d;
    U->m[2].re = -c; U->m[2].im = d;
    U->m[3].re = a;  U->m[3].im = -b;
}

static xeno_su2_t su2_mul(const xeno_su2_t *A, const xeno_su2_t *B) {
    xeno_su2_t C;
    for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 2; c++) {
            xeno_c64_t p0 = xc_mul(A->m[r * 2], B->m[c]);
            xeno_c64_t p1 = xc_mul(A->m[r * 2 + 1], B->m[2 + c]);
            C.m[r * 2 + c].re = p0.re + p1.re;
            C.m[r * 2 + c].im = p0.im + p1.im;
        }
    }
    return C;
}

static void rand_traceless_herm4(xeno_c64_t H[16], double scale) {
    xeno_c64_t A[16];
    for (int i = 0; i < 16; i++) { A[i].re = rand_norm(); A[i].im = rand_norm(); }
    double tr = 0.0;
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            H[r * 4 + c].re = 0.5 * (A[r * 4 + c].re + A[c * 4 + r].re);
            H[r * 4 + c].im = 0.5 * (A[r * 4 + c].im - A[c * 4 + r].im);
        }
        tr += H[r * 4 + r].re;
    }
    tr *= 0.25;
    double fn2 = 0.0;
    for (int r = 0; r < 4; r++) H[r * 4 + r].re -= tr;
    for (int i = 0; i < 16; i++) fn2 += H[i].re * H[i].re + H[i].im * H[i].im;
    double s = scale / sqrt(fn2 + 1e-30);
    for (int i = 0; i < 16; i++) { H[i].re *= s; H[i].im *= s; }
}

static xeno_su4_t rand_su4_from_product(void) {
    xeno_c64_t H[16];
    rand_traceless_herm4(H, 1.2);
    xeno_su4_t u1 = su4_expm_ih(H);
    rand_traceless_herm4(H, 1.2);
    xeno_su4_t u2 = su4_expm_ih(H);
    return xeno_su4_mul(&u1, &u2);
}

static int test_su2_and_su4_mitm(void) {
    /* 1. SU(2) Chebyshev identity: Tr(U^m) == 2*T_m(Tr(U)/2) for m=1..10 */
    double max_cheb = 0.0;
    for (int t = 0; t < 100; t++) {
        xeno_su2_t U, P;
        rand_su2(&U);
        P = U;
        double tr1 = xeno_su2_trace1(&U);
        for (int m = 1; m <= 10; m++) {
            double actual = xeno_su2_trace1(&P);
            double cheb = xeno_su2_chebyshev_trace(tr1, m);
            double e = fabs(actual - cheb);
            if (e > max_cheb) max_cheb = e;
            P = su2_mul(&P, &U);
        }
    }
    if (max_cheb > 1e-12) {
        fprintf(stderr, "FAIL: SU(2) Chebyshev err=%.3e\n", max_cheb);
        return 1;
    }

    /* 2. SU(4) O(eps^6) Z_4 phase-gap verification */
    xeno_su4_t U0 = rand_su4_from_product();
    xeno_c64_t Hdir[16];
    rand_traceless_herm4(Hdir, 1.0);
    double gaps[4];
    double eps_list[4] = { 0.4, 0.2, 0.1, 0.05 };
    for (int ei = 0; ei < 4; ei++) {
        xeno_c64_t Hs[16];
        for (int i = 0; i < 16; i++) { Hs[i].re = Hdir[i].re * eps_list[ei]; Hs[i].im = Hdir[i].im * eps_list[ei]; }
        xeno_su4_t dU = su4_expm_ih(Hs);
        xeno_su4_t V = xeno_su4_mul(&U0, &dU);
        /* Multiply by i in Z_4 center */
        for (int i = 0; i < 16; i++) { double re = V.m[i].re; V.m[i].re = -V.m[i].im; V.m[i].im = re; }
        xeno_c64_t tr = xeno_su4_tr_dag_mul(&U0, &V);
        double exact_abs = sqrt(tr.re * tr.re + tr.im * tr.im);
        double z4_val = xeno_su4_center_overlap(&U0, &V);
        gaps[ei] = exact_abs - z4_val;
    }
    double slope_ratio = gaps[2] / (gaps[3] + 1e-30);
    if (slope_ratio < 55.0 || slope_ratio > 73.0) {
        fprintf(stderr, "FAIL: SU(4) O(eps^6) slope ratio=%.2f (expected ~64)\n", slope_ratio);
        return 1;
    }

    /* 3. Non-commutative SU(4) MITM 512 x 512 = 262 144 circuits + Dinkelbach T-count Pareto */
    const int nA = 512, nB = 512, BS = 16;
    xeno_su4_t *A = (xeno_su4_t *)malloc((size_t)nA * sizeof(xeno_su4_t));
    xeno_su4_t *B = (xeno_su4_t *)malloc((size_t)nB * sizeof(xeno_su4_t));
    int *tA = (int *)malloc((size_t)nA * sizeof(int));
    int *tB = (int *)malloc((size_t)nB * sizeof(int));

    /* Clustered circuit blocks (simulating sorted Clifford+T cosets / BVH leaves) */
    for (int ba = 0; ba < nA / BS; ba++) {
        xeno_su4_t ca = rand_su4_from_product();
        int base_t = 1 + (ba % 6);
        for (int j = 0; j < BS; j++) {
            xeno_c64_t H[16]; rand_traceless_herm4(H, 0.08);
            xeno_su4_t dU = su4_expm_ih(H);
            A[ba * BS + j] = xeno_su4_mul(&ca, &dU);
            tA[ba * BS + j] = base_t + (j & 1);
        }
    }
    for (int bb = 0; bb < nB / BS; bb++) {
        xeno_su4_t cb = rand_su4_from_product();
        int base_t = 1 + (bb % 6);
        for (int j = 0; j < BS; j++) {
            xeno_c64_t H[16]; rand_traceless_herm4(H, 0.08);
            xeno_su4_t dU = su4_expm_ih(H);
            B[bb * BS + j] = xeno_su4_mul(&cb, &dU);
            tB[bb * BS + j] = base_t + (j & 1);
        }
    }
    /* Plant exact target (-i) * A[173] * B[409] + tiny perturbation */
    xeno_su4_t exact_prod = xeno_su4_mul(&A[173], &B[409]);
    xeno_c64_t Hp[16]; rand_traceless_herm4(Hp, 0.01);
    xeno_su4_t Up = su4_expm_ih(Hp);
    xeno_su4_t Utgt = xeno_su4_mul(&exact_prod, &Up);
    for (int i = 0; i < 16; i++) { double re = Utgt.m[i].re; Utgt.m[i].re = Utgt.m[i].im; Utgt.m[i].im = -re; }

    xeno_su4_mitm_t mitm;
    if (xeno_su4_mitm_build(&mitm, A, nA, tA, B, nB, tB, BS) != 0) return 1;

    /* Brute-force oracle for both synthesis and T-count Pareto */
    const double c_T = 2.0;
    double bf_fid = -1.0, bf_par = -1.0;
    int bf_a = 0, bf_b = 0, bf_pa = 0, bf_pb = 0;
    double t_bf0 = now_ms();
    for (int i = 0; i < nA; i++) {
        for (int j = 0; j < nB; j++) {
            xeno_su4_t u = xeno_su4_mul(&A[i], &B[j]);
            double fid = 0.25 * xeno_su4_center_overlap(&Utgt, &u);
            if (fid > bf_fid) { bf_fid = fid; bf_a = i; bf_b = j; }
            double pr = fid / ((double)(tA[i] + tB[j]) + c_T);
            if (pr > bf_par) { bf_par = pr; bf_pa = i; bf_pb = j; }
        }
    }
    double ms_bf = now_ms() - t_bf0;

    xeno_su4_mitm_res_t r_syn, r_par;
    double t_m0 = now_ms();
    xeno_su4_mitm_synthesize(&mitm, &Utgt, &r_syn);
    double ms_syn = now_ms() - t_m0;
    double t_p0 = now_ms();
    xeno_su4_mitm_dinkelbach_tcount(&mitm, &Utgt, tA, tB, c_T, 15, &r_par);
    double ms_par = now_ms() - t_p0;

    int fail = 0;
    if (fabs(r_syn.best_fid - bf_fid) > 1e-12 || r_syn.best_a != bf_a || r_syn.best_b != bf_b) {
        fprintf(stderr, "FAIL: SU(4) MITM mismatch (%d,%d fid=%.12g) vs BF (%d,%d fid=%.12g)\n",
                r_syn.best_a, r_syn.best_b, r_syn.best_fid, bf_a, bf_b, bf_fid);
        fail = 1;
    }
    if (fabs(r_par.best_ratio - bf_par) > 1e-12 || r_par.best_a != bf_pa || r_par.best_b != bf_pb) {
        fprintf(stderr, "FAIL: SU(4) Pareto mismatch (%d,%d r=%.12g) vs BF (%d,%d r=%.12g)\n",
                r_par.best_a, r_par.best_b, r_par.best_ratio, bf_pa, bf_pb, bf_par);
        fail = 1;
    }
    if (!fail) {
        printf("[PASS] SU(2) Chebyshev Tr(U^m)==2T_m(Tr/2) (max_err=%.2e)\n", max_cheb);
        printf("[PASS] SU(4) Z_4 O(eps^6) gap ratio (0.1->0.05) = %.2fx (theory 64.00x)\n", slope_ratio);
        printf("[PASS] SU(4) MITM 512x512=262144: (%d,%d) Fid=%.6f | %llu/%llu blk-pairs (%.2f%%) | %.2f ms vs BF %.2f ms (%.1fx)\n",
               r_syn.best_a, r_syn.best_b, r_syn.best_fid,
               (unsigned long long)r_syn.blk_pairs_open, (unsigned long long)r_syn.blk_pairs_total,
               100.0 * (double)r_syn.blk_pairs_open / (double)r_syn.blk_pairs_total,
               ms_syn, ms_bf, ms_bf / (ms_syn > 1e-6 ? ms_syn : 1e-6));
        printf("[PASS] SU(4) Dinkelbach T-Count Pareto: (%d,%d) Fid=%.5f T=%d ratio=%.6f | %d iters | %.2f ms (exact==BF)\n",
               r_par.best_a, r_par.best_b, r_par.best_fid, r_par.best_tcost, r_par.best_ratio, r_par.iters, ms_par);
    }

    xeno_su4_mitm_free(&mitm);
    free(A); free(B); free(tA); free(tB);
    return fail;
}

int main(void) {
    int fails = 0;
    fails += test_kulisch_f32_adjacent_and_f64();
    fails += test_freivalds_bf16_f61();
    fails += test_quad_dinkelbach_acoustic();
    fails += test_su2_and_su4_mitm();
    printf("\nAUDIT JEWELS 2026 RESULT: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
