/*
 * xeno_fitq2_cuda_math.cuh — Host-verifiable device math for FITQ 2.0 CUDA kernels.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Compiles cleanly both under nvcc (__CUDA_ARCH__) and plain host C99/C++17
 * so tests/test_fitq2_cuda_math.c can verify bit-exact parity against
 * core/xeno_fitq2.h on CPU-only machines without a GPU.
 */
#ifndef XENO_FITQ2_CUDA_MATH_CUH
#define XENO_FITQ2_CUDA_MATH_CUH

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define XENO_FITQ2_HD __host__ __device__ __forceinline__
#else
#define XENO_FITQ2_HD static inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* mode_id: 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN */
typedef struct {
    const char *name;
    int mode_id;
    int V;
    int L;
    int kS_c;
    int f_bits;
    int sc;
    int delta;
    int W;
    int W_c;
    float centre;
    uint32_t unit_u32;
    int needs_xor;
} fitq2_dev_code_params;

#define XENO_FITQ2_DEV_NUM_CODES 15

static const fitq2_dev_code_params FITQ2_DEV_CODES[XENO_FITQ2_DEV_NUM_CODES] = {
    {"fq0p5",  19, 16, 32,  8, 0, 1, 0,  4,  4,   1.5f, 0x3F40BFF2u, 0},
    {"fq0p75", 17, 16, 32, 12, 0, 1, 0,  6,  6,   1.0f, 0x3FA43882u, 0},
    {"fq1",    16,  8, 32,  8, 0, 1, 0,  8,  8,   7.5f, 0x3E56958Au, 0},
    {"fq1p25",  1,  8, 32, 10, 0, 1, 0, 10, 10,  15.0f, 0x3E18AD25u, 0},
    {"fq1p5",   1,  8, 32, 12, 0, 1, 0, 12, 12,  15.0f, 0x3E19EED5u, 0},
    {"fq1p75",  1,  4, 32,  7, 0, 1, 0, 14, 14,  15.0f, 0x3E24ED9Bu, 0},
    {"fq2",     2,  4, 32,  8, 0, 1, 0, 16, 16,  22.5f, 0x3E004030u, 0},
    {"fq2p5",   2,  4, 32, 10, 0, 1, 0, 20, 20,  22.5f, 0x3E05617Au, 0},
    {"fq3",     1,  4, 32,  8, 1, 1, 8, 24, 16,  19.0f, 0x3E18A01Cu, 0},
    {"fq3p5",   1,  4, 24,  6, 2, 1, 4, 28, 12,  21.0f, 0x3E14F4B8u, 0},
    {"fq4",     2,  4, 32,  8, 2, 1, 4, 32, 16,  28.5f, 0x3DF62ACFu, 0},
    {"fq4p5",   2,  4, 32, 10, 2, 1, 4, 36, 20,  28.5f, 0x3DFCE181u, 0},
    {"fq5",     2,  4, 32,  8, 3, 4, 7, 40, 16, 114.5f, 0x3D073D59u, 1},
    {"fq5p5",   2,  4, 24,  6, 4, 3, 4, 44, 12,  97.5f, 0x3D1DDC2Bu, 1},
    {"fq6",     3,  4, 32,  8, 4, 3, 4, 48, 16, 120.0f, 0x3D116618u, 1},
};

/* Returns 0..14 for valid FITQ 2.0 codes, -1 for legacy (t2..t6) or unknown names. */
static inline int fitq2_dev_code_index(const char *name) {
    if (!name) return -1;
    for (int i = 0; i < XENO_FITQ2_DEV_NUM_CODES; i++) {
        if (strcmp(FITQ2_DEV_CODES[i].name, name) == 0) return i;
    }
    return -1;
}

/* Exact 4-lane signed int8 dot product + int32 accumulate (host emulation of __dp4a). */
XENO_FITQ2_HD int fitq2_dp4a_emul(int a, int b, int acc) {
    uint32_t ua = (uint32_t)a;
    uint32_t ub = (uint32_t)b;
    int sum = acc;
    for (int i = 0; i < 4; i++) {
        int sa = (int)((ua >> (8 * i)) & 0xFFu);
        int sb = (int)((ub >> (8 * i)) & 0xFFu);
        if (sa >= 128) sa -= 256;
        if (sb >= 128) sb -= 256;
        sum += sa * sb;
    }
    return sum;
}

XENO_FITQ2_HD int fitq2_dp4a(int a, int b, int acc) {
#if defined(__CUDA_ARCH__)
    return __dp4a(a, b, acc);
#else
    return fitq2_dp4a_emul(a, b, acc);
#endif
}

XENO_FITQ2_HD uint32_t fitq2_dev_k0(int ph) {
    switch (ph & 3) {
        case 0: return 0xA4B0A0D3u;
        case 1: return 0x56A38BFBu;
        case 2: return 0x67BC822Du;
        default: return 0xED744423u;
    }
}

XENO_FITQ2_HD uint32_t fitq2_dev_k1(int ph) {
    switch (ph & 3) {
        case 0: return 0xCA260199u;
        case 1: return 0xE0A3BAE7u;
        case 2: return 0x30541CA5u;
        default: return 0x6764AA37u;
    }
}

/* Circular L-bit MSB-first window extraction for a full 256-value tile (B == 32 * W_c exact). */
XENO_FITQ2_HD uint32_t fitq2_dev_win_u32(
    const uint32_t *s_w, int W_c, int t, int kS_c, int L
) {
    int B = W_c * 32;
    int start = ((t + 1) * kS_c - L) % B;
    if (start < 0) start += B;
    int wi = start >> 5;
    int bo = start & 31;
    uint32_t w0 = s_w[wi];
    uint32_t w1 = s_w[(wi + 1 == W_c) ? 0 : (wi + 1)];
    uint64_t pair = ((uint64_t)w0 << 32) | (uint64_t)w1;
    uint32_t maskL = (L == 32) ? 0xFFFFFFFFu : ((1u << L) - 1u);
    return (uint32_t)((pair >> (64 - bo - L)) & (uint64_t)maskL);
}

/* Planar fine word (4 byte lanes packed into one uint32_t) for full 256-value V=4 tiles. */
XENO_FITQ2_HD uint32_t fitq2_dev_fine_word(const uint32_t *wf, int t, int f_bits) {
    if (f_bits == 0) return 0u;
    if (f_bits == 1) return (wf[t >> 3] >> (t & 7)) & 0x01010101u;
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        int g = t >> 3;
        int s = t & 7;
        uint32_t u0 = wf[3 * g + 0];
        uint32_t u1 = wf[3 * g + 1];
        uint32_t u2 = wf[3 * g + 2];
        switch (s) {
            case 0: return u0 & 0x07070707u;
            case 1: return (u0 >> 3) & 0x07070707u;
            case 2: return u1 & 0x07070707u;
            case 3: return (u1 >> 3) & 0x07070707u;
            case 4: return u2 & 0x07070707u;
            case 5: return (u2 >> 3) & 0x07070707u;
            case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    }
    /* f_bits == 4 */
    uint32_t u = wf[t >> 1];
    return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
}

/* Evaluates 1 (V=4), 2 (V=8), or 4 (V=16) packed 4-byte uint32_t words for tile step t. */
XENO_FITQ2_HD void fitq2_dev_eval_step_u32(
    int mode_id, int sc, int delta, int f_bits,
    uint32_t st, int ph, uint32_t fv, uint32_t out_quads[4]
) {
    uint32_t A = st * fitq2_dev_k0(ph);
    uint32_t B = st * fitq2_dev_k1(ph);
    if (mode_id == 19) {
        out_quads[0] = (A >> 0) & 0x03030303u;
        out_quads[1] = (A >> 2) & 0x03030303u;
        out_quads[2] = (A >> 4) & 0x03030303u;
        out_quads[3] = (A >> 6) & 0x03030303u;
        return;
    }
    if (mode_id == 17) {
        uint32_t S = A - ((A >> 1) & 0x55555555u);
        out_quads[0] = (S >> 0) & 0x03030303u;
        out_quads[1] = (S >> 2) & 0x03030303u;
        out_quads[2] = (S >> 4) & 0x03030303u;
        out_quads[3] = (S >> 6) & 0x03030303u;
        return;
    }
    if (mode_id == 16) {
        out_quads[0] = A & 0x0F0F0F0Fu;
        out_quads[1] = (A >> 4) & 0x0F0F0F0Fu;
        return;
    }
    if (mode_id == 1) {
        uint32_t cw0 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        if (f_bits > 0) {
            out_quads[0] = (uint32_t)sc * cw0 + (uint32_t)delta * fv;
        } else {
            out_quads[0] = cw0;
            out_quads[1] = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
        }
        return;
    }
    if (mode_id == 2) {
        uint32_t cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
        out_quads[0] = (f_bits > 0) ? ((uint32_t)sc * cw + (uint32_t)delta * fv) : cw;
        return;
    }
    /* mode_id == 3 (Q4: fq6) */
    uint32_t cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    out_quads[0] = (uint32_t)sc * cw + (uint32_t)delta * fv;
}

/* Host/device full-tile decoder writing 64 packed uint32_t words (256 uint8 weights, row-major). */
XENO_FITQ2_HD void fitq2_dev_decode_tile_to_u32(
    const fitq2_dev_code_params *p,
    const uint32_t *s_w,
    uint32_t out_tile32[64]
) {
    int n_steps = 256 / p->V;
    int n_quads = p->V / 4;
    const uint32_t *wf = s_w + p->W_c;
    for (int t = 0; t < n_steps; t++) {
        uint32_t st = fitq2_dev_win_u32(s_w, p->W_c, t, p->kS_c, p->L);
        uint32_t fv = (p->f_bits > 0) ? fitq2_dev_fine_word(wf, t, p->f_bits) : 0u;
        uint32_t quads[4] = {0u, 0u, 0u, 0u};
        fitq2_dev_eval_step_u32(p->mode_id, p->sc, p->delta, p->f_bits, st, t & 3, fv, quads);
        for (int q = 0; q < n_quads; q++) {
            out_tile32[t * n_quads + q] = quads[q];
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* XENO_FITQ2_CUDA_MATH_CUH */
