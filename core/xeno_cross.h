/*
 * xeno_cross.h — Noyau XENO-CPU v7 Cross-Platform (Windows + Linux) avec Assembleur x86_64 Adaptatif
 *
 * Compilation Windows (MSYS2 / MinGW-w64) en DLL pour Python/C++/Unreal :
 *   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp -shared xeno_lib.c -o xeno_core.dll -lm
 * Compilation Windows en EXE :
 *   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp xeno_lib.c -o xeno_test.exe -lm
 * Compilation Linux :
 *   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp xeno_lib.c -o xeno_test -lm
 */
#ifndef XENO_CROSS_H
#define XENO_CROSS_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#if defined(_OPENMP)
  #include <omp.h>
#endif

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #include <malloc.h>
  #define XENO_API __declspec(dllexport)
  static inline void *xeno_alloc(size_t align, size_t sz) { return _aligned_malloc((sz + align - 1) & ~(align - 1), align); }
  static inline void  xeno_free(void *p) { _aligned_free(p); }
  static inline double xeno_now_sec(void) {
      LARGE_INTEGER freq, cnt;
      QueryPerformanceFrequency(&freq);
      QueryPerformanceCounter(&cnt);
      return (double)cnt.QuadPart / (double)freq.QuadPart;
  }
#else
  #include <time.h>
  #define XENO_API __attribute__((visibility("default")))
  static inline void *xeno_alloc(size_t align, size_t sz) { return aligned_alloc(align, (sz + align - 1) & ~(align - 1)); }
  static inline void  xeno_free(void *p) { free(p); }
  static inline double xeno_now_sec(void) {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      return ts.tv_sec + ts.tv_nsec * 1e-9;
  }
#endif

#define XENO_V7_BLK 16384
typedef struct { uint8_t lut16[16]; uint32_t n_exc, exc_off, total_bytes; } __attribute__((packed)) XenoV7Hdr;
typedef struct { uint16_t idx; uint8_t exp_val; } __attribute__((packed)) XenoV7Exc;

static inline uint16_t xeno_f32_to_bf16(float f) { uint32_t u; memcpy(&u,&f,4); u+=0x7FFF+((u>>16)&1); return (uint16_t)(u>>16); }
static inline float    xeno_bf16_to_f32(uint16_t b) { uint32_t u=(uint32_t)b<<16; float f; memcpy(&f,&u,4); return f; }

static inline size_t xeno_v7_enc_blk(const uint16_t *restrict w, uint8_t *restrict out, const uint8_t lut16[16], const __m256i vl[15]) {
    XenoV7Hdr *h=(XenoV7Hdr*)out; memcpy(h->lut16,lut16,16);
    uint8_t *nib=out+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2); XenoV7Exc *ex=(XenoV7Exc*)(sm+XENO_V7_BLK); uint32_t ne=0;
    const __m256i mff=_mm256_set1_epi16(0x00FF),m80=_mm256_set1_epi16(0x0080),m7f=_mm256_set1_epi16(0x007F),v15=_mm256_set1_epi8(15);
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        __m256i w0=_mm256_loadu_si256((const __m256i*)(w+i)), w1=_mm256_loadu_si256((const __m256i*)(w+i+16));
        __m256i e32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(_mm256_srli_epi16(w0,7),mff),_mm256_and_si256(_mm256_srli_epi16(w1,7),mff)),0xD8);
        __m256i s32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w0,8),m80),_mm256_and_si256(w0,m7f)),_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w1,8),m80),_mm256_and_si256(w1,m7f))),0xD8);
        _mm256_storeu_si256((__m256i*)(sm+i),s32); __m256i mt=_mm256_setzero_si256(), ac=_mm256_setzero_si256();
        #pragma GCC unroll 15
        for(int k=0;k<15;k++){ __m256i eq=_mm256_cmpeq_epi8(e32,vl[k]); mt=_mm256_or_si256(mt,eq); ac=_mm256_or_si256(ac,_mm256_and_si256(eq,_mm256_set1_epi8((char)k))); }
        __m256i cd=_mm256_or_si256(ac,_mm256_andnot_si256(mt,v15)); uint32_t em=(uint32_t)(~_mm256_movemask_epi8(mt));
        if(__builtin_expect(em!=0,0)){ uint8_t te[32]; _mm256_storeu_si256((__m256i*)te,e32); while(em){ int b=__builtin_ctz(em); ex[ne].idx=(uint16_t)(i+b); ex[ne].exp_val=te[b]; ne++; em&=em-1; } }
        _mm_storeu_si128((__m128i*)(nib+(i>>1)), _mm_or_si128(_mm256_castsi256_si128(cd), _mm_slli_epi16(_mm256_extracti128_si256(cd,1),4)));
    }
    h->n_exc=ne; h->exc_off=(uint32_t)(sizeof(XenoV7Hdr)+(XENO_V7_BLK/2)+XENO_V7_BLK); h->total_bytes=h->exc_off+ne*(uint32_t)sizeof(XenoV7Exc); return h->total_bytes;
}

// Décodeur ASM x86_64 écrit à la main (GCC/Clang/MinGW ; repli intrinsics AVX2 sinon).
// non_temporal : >16 MiB (DRAM) -> vmovntdq + prefetcht0 (0 RFO) ; sinon vmovdqu (cache L3).
static inline void xeno_v7_dec_blk_fast(const uint8_t *restrict in, uint16_t *restrict wo, int non_temporal) {
    const XenoV7Hdr *h=(const XenoV7Hdr*)in; const uint8_t *nib=in+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2);
#if defined(__GNUC__) || defined(__clang__)
    static const uint8_t  __attribute__((aligned(32))) c_m0f[16] = {15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15};
    static const uint16_t __attribute__((aligned(32))) c_m80[16] = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80};
    static const uint16_t __attribute__((aligned(32))) c_m7f[16] = {0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F};
    uint64_t cnt=XENO_V7_BLK/32; uint8_t *ob=(uint8_t*)wo; const uint8_t *np=nib,*sp=sm;
    if (non_temporal && (((uintptr_t)wo & 31u) == 0)) {
        __asm__ volatile (
            "vbroadcasti128 (%[lut]),%%ymm0\n\tvmovdqa (%[m0f]),%%xmm1\n\tvmovdqa (%[m80]),%%ymm2\n\tvmovdqa (%[m7f]),%%ymm3\n\t.p2align 4\n\t1:\n\t"
            "prefetcht0 256(%[nib])\n\tprefetcht0 512(%[sm])\n\t"
            "vmovdqu (%[nib]),%%xmm4\n\tvpsrlw $4,%%xmm4,%%xmm5\n\tvpand %%xmm1,%%xmm4,%%xmm4\n\tvpand %%xmm1,%%xmm5,%%xmm5\n\t"
            "vinserti128 $1,%%xmm5,%%ymm4,%%ymm4\n\tvpshufb %%ymm4,%%ymm0,%%ymm4\n\t"
            "vpmovzxbw %%xmm4,%%ymm5\n\tvextracti128 $1,%%ymm4,%%xmm4\n\tvpmovzxbw %%xmm4,%%ymm6\n\t"
            "vpmovzxbw (%[sm]),%%ymm7\n\tvpmovzxbw 16(%[sm]),%%ymm8\n\t"
            "vpand %%ymm2,%%ymm7,%%ymm9\n\tvpsllw $8,%%ymm9,%%ymm9\n\tvpand %%ymm3,%%ymm7,%%ymm7\n\tvpsllw $7,%%ymm5,%%ymm5\n\tvpor %%ymm7,%%ymm5,%%ymm5\n\tvpor %%ymm9,%%ymm5,%%ymm5\n\t"
            "vpand %%ymm2,%%ymm8,%%ymm10\n\tvpsllw $8,%%ymm10,%%ymm10\n\tvpand %%ymm3,%%ymm8,%%ymm8\n\tvpsllw $7,%%ymm6,%%ymm6\n\tvpor %%ymm8,%%ymm6,%%ymm6\n\tvpor %%ymm10,%%ymm6,%%ymm6\n\t"
            "vmovntdq %%ymm5,(%[out])\n\tvmovntdq %%ymm6,32(%[out])\n\t"
            "add $16,%[nib]\n\tadd $32,%[sm]\n\tadd $64,%[out]\n\tdec %[cnt]\n\tjnz 1b\n\t"
            : [nib]"+r"(np),[sm]"+r"(sp),[out]"+r"(ob),[cnt]"+r"(cnt)
            : [lut]"r"(h->lut16),[m0f]"r"(c_m0f),[m80]"r"(c_m80),[m7f]"r"(c_m7f)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","cc","memory");
        _mm_sfence();
    } else {
        __asm__ volatile (
            "vbroadcasti128 (%[lut]),%%ymm0\n\tvmovdqa (%[m0f]),%%xmm1\n\tvmovdqa (%[m80]),%%ymm2\n\tvmovdqa (%[m7f]),%%ymm3\n\t.p2align 4\n\t1:\n\t"
            "vmovdqu (%[nib]),%%xmm4\n\tvpsrlw $4,%%xmm4,%%xmm5\n\tvpand %%xmm1,%%xmm4,%%xmm4\n\tvpand %%xmm1,%%xmm5,%%xmm5\n\t"
            "vinserti128 $1,%%xmm5,%%ymm4,%%ymm4\n\tvpshufb %%ymm4,%%ymm0,%%ymm4\n\t"
            "vpmovzxbw %%xmm4,%%ymm5\n\tvextracti128 $1,%%ymm4,%%xmm4\n\tvpmovzxbw %%xmm4,%%ymm6\n\t"
            "vpmovzxbw (%[sm]),%%ymm7\n\tvpmovzxbw 16(%[sm]),%%ymm8\n\t"
            "vpand %%ymm2,%%ymm7,%%ymm9\n\tvpsllw $8,%%ymm9,%%ymm9\n\tvpand %%ymm3,%%ymm7,%%ymm7\n\tvpsllw $7,%%ymm5,%%ymm5\n\tvpor %%ymm7,%%ymm5,%%ymm5\n\tvpor %%ymm9,%%ymm5,%%ymm5\n\t"
            "vpand %%ymm2,%%ymm8,%%ymm10\n\tvpsllw $8,%%ymm10,%%ymm10\n\tvpand %%ymm3,%%ymm8,%%ymm8\n\tvpsllw $7,%%ymm6,%%ymm6\n\tvpor %%ymm8,%%ymm6,%%ymm6\n\tvpor %%ymm10,%%ymm6,%%ymm6\n\t"
            "vmovdqu %%ymm5,(%[out])\n\tvmovdqu %%ymm6,32(%[out])\n\t"
            "add $16,%[nib]\n\tadd $32,%[sm]\n\tadd $64,%[out]\n\tdec %[cnt]\n\tjnz 1b\n\t"
            : [nib]"+r"(np),[sm]"+r"(sp),[out]"+r"(ob),[cnt]"+r"(cnt)
            : [lut]"r"(h->lut16),[m0f]"r"(c_m0f),[m80]"r"(c_m80),[m7f]"r"(c_m7f)
            : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","cc","memory");
    }
#else
    (void)non_temporal;
    __m256i lut=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)h->lut16));
    const __m128i m0f=_mm_set1_epi8(0x0F); const __m256i m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F);
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        __m128i nb=_mm_loadu_si128((const __m128i*)(nib+(i>>1)));
        __m256i e32=_mm256_shuffle_epi8(lut,_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nb,4),m0f),_mm_and_si128(nb,m0f)));
        __m256i s32=_mm256_loadu_si256((const __m256i*)(sm+i));
        __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(e32)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(e32,1));
        __m256i sl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(s32)), sh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(s32,1));
        _mm256_storeu_si256((__m256i*)(wo+i), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_and_si256(sl,m7f))));
        _mm256_storeu_si256((__m256i*)(wo+i+16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh,m80),8),_mm256_or_si256(_mm256_slli_epi16(eh,7),_mm256_and_si256(sh,m7f))));
    }
#endif
    if(__builtin_expect(h->n_exc>0,0)){ const XenoV7Exc *ex=(const XenoV7Exc*)(in+h->exc_off); for(uint32_t k=0;k<h->n_exc;k++){ uint16_t id=ex[k].idx,s=sm[id]; wo[id]=(uint16_t)(((s&0x80)<<8)|((uint16_t)ex[k].exp_val<<7)|(s&0x7F)); } }
}

// API DLL/SO callable depuis Python ctypes / C++ / Unreal / Rust
XENO_API size_t xeno_compress_bf16(const uint16_t *w, size_t n_weights, uint8_t *out_buf, size_t *offsets_out) {
    size_t nblk = n_weights / XENO_V7_BLK;
    uint32_t cnt[256]={0}; size_t samp = n_weights>262144?262144:n_weights;
    for(size_t i=0;i<samp;i++) cnt[(w[i]>>7)&0xFF]++;
    uint8_t lut[16]={0}; __m256i vl[15];
    for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=_mm256_set1_epi8((char)b); cnt[b]=0; }
    size_t stride=sizeof(XenoV7Hdr)+XENO_V7_BLK/2+XENO_V7_BLK*4; // pire cas: chaque u16 une exception (3 o)
	uint8_t *tmp=xeno_alloc(64, nblk*stride); size_t *sz=malloc(nblk*sizeof(size_t));
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<nblk;b++) sz[b]=xeno_v7_enc_blk(w+b*XENO_V7_BLK, tmp+b*stride, lut, vl);
    size_t tot=0; for(size_t b=0;b<nblk;b++){ offsets_out[b]=tot; memcpy(out_buf+tot, tmp+b*stride, sz[b]); tot+=sz[b]; }
    xeno_free(tmp); free(sz); return tot;
}

XENO_API void xeno_decompress_bf16(const uint8_t *in_buf, const size_t *offsets, size_t n_weights, uint16_t *w_out) {
    size_t nblk = n_weights / XENO_V7_BLK;
    int nt = ((n_weights * 2) > (16ULL * 1024 * 1024)) ? 1 : 0; // Adaptatif L3 vs Non-Temporal DRAM
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<nblk;b++) xeno_v7_dec_blk_fast(in_buf + offsets[b], w_out + b*XENO_V7_BLK, nt);
}

/* ---- v7e: entropy-coded exponent codes + per-block mode arbitration ----
 * v7 spends a fixed 4 bits on the exponent code, but for dense BF16 weights
 * H(code) ~ 2.55 bits (Codex v2.0, 4.1: R_min = 65.38%). v7e range-codes the
 * 16-symbol code stream with a per-block static model, and each block picks
 * the smallest of {v7, v7e, raw} so incompressible data can no longer expand.
 * Block layout: [u8 mode][3 pad][u32 total][payload]; mode 0=v7, 1=v7e, 2=raw.
 */
#ifndef XENO_RC_TOP
#define XENO_RC_TOP (1u << 24)
#define XENO_RC_BOT (1u << 16)
typedef struct { uint32_t low, range; uint8_t *buf; size_t pos; } XenoRangeEnc;
typedef struct { uint32_t low, range, code; const uint8_t *buf; size_t pos, len; } XenoRangeDec;
static inline void xrc_enc_init(XenoRangeEnc *rc, uint8_t *out) { rc->low=0; rc->range=0xFFFFFFFFu; rc->buf=out; rc->pos=0; }
static inline void xrc_enc_norm(XenoRangeEnc *rc) {
    while ((rc->low ^ (rc->low + rc->range)) < XENO_RC_TOP ||
           (rc->range < XENO_RC_BOT && ((rc->range = (uint32_t)(-(int32_t)rc->low) & (XENO_RC_BOT - 1u)), 1))) {
        rc->buf[rc->pos++] = (uint8_t)(rc->low >> 24); rc->range <<= 8; rc->low <<= 8;
    }
}
static inline void xrc_enc_sym(XenoRangeEnc *rc, uint32_t cum, uint32_t freq, uint32_t total) {
    rc->range /= total; rc->low += cum * rc->range; rc->range *= freq; xrc_enc_norm(rc);
}
static inline size_t xrc_enc_finish(XenoRangeEnc *rc) {
    for(int i=0;i<4;i++){ rc->buf[rc->pos++]=(uint8_t)(rc->low>>24); rc->low<<=8; } return rc->pos;
}
static inline void xrc_dec_init(XenoRangeDec *rc, const uint8_t *in, size_t len) {
    rc->low=0; rc->range=0xFFFFFFFFu; rc->code=0; rc->buf=in; rc->pos=0; rc->len=len;
    for(int i=0;i<4;i++){ uint8_t b=(rc->pos<rc->len)?rc->buf[rc->pos++]:0; rc->code=(rc->code<<8)|b; }
}
static inline uint32_t xrc_dec_freq(XenoRangeDec *rc, uint32_t total) { rc->range /= total; return (rc->code - rc->low) / rc->range; }
static inline void xrc_dec_upd(XenoRangeDec *rc, uint32_t cum, uint32_t freq) {
    rc->low += cum * rc->range; rc->range *= freq;
    while ((rc->low ^ (rc->low + rc->range)) < XENO_RC_TOP ||
           (rc->range < XENO_RC_BOT && ((rc->range = (uint32_t)(-(int32_t)rc->low) & (XENO_RC_BOT - 1u)), 1))) {
        uint8_t b=(rc->pos<rc->len)?rc->buf[rc->pos++]:0; rc->code=(rc->code<<8)|b; rc->range<<=8; rc->low<<=8;
    }
}
#endif

#define XENO_V7E_NSYM 16
#define XENO_V7E_TOT  4096
#define XENO_V7E_HDR  (16 + 2 + 2 + 32 + 4 + 4) /* 60 bytes, packed */
typedef struct { uint8_t lut16[16]; uint16_t n_exc, n; uint16_t freqs[16]; uint32_t rc_bytes, exc_off; } __attribute__((packed)) XenoV7EHdr;

static inline void xeno_v7e_norm(const uint32_t cnt[16], uint16_t f[16]) {
    uint64_t tot = 0; for (int s = 0; s < 16; s++) tot += cnt[s];
    int rem = XENO_V7E_TOT;
    for (int s = 0; s < 16; s++) {
        if (!cnt[s]) { f[s] = 0; continue; }
        uint32_t v = (uint32_t)((cnt[s] * (uint64_t)XENO_V7E_TOT) / tot);
        if (!v) v = 1;
        f[s] = (uint16_t)v; rem -= (int)v;
    }
    while (rem > 0) { int b = 0; for (int s = 1; s < 16; s++) if (cnt[s] > cnt[b]) b = s; f[b]++; rem--; }
    while (rem < 0) { int b = -1; for (int s = 0; s < 16; s++) if (f[s] > 1 && (b < 0 || f[s] > f[b])) b = s; f[b]--; rem++; }
}

// v7tmp must hold a worst-case v7 block; returns the chosen block size (header included).
static inline size_t xeno_v7e_enc_blk(const uint16_t *w, uint8_t *out, const uint8_t lut16[16], const __m256i vl[15], uint8_t *v7tmp) {
    size_t v7sz = xeno_v7_enc_blk(w, v7tmp, lut16, vl);
    const XenoV7Hdr *vh = (const XenoV7Hdr*)v7tmp;
    const uint8_t *nib = v7tmp + sizeof(XenoV7Hdr);
    const uint8_t *sm  = nib + XENO_V7_BLK / 2;
    const XenoV7Exc *ex = (const XenoV7Exc*)(v7tmp + vh->exc_off);

    uint32_t cnt[16] = {0};
    for (uint32_t i = 0; i < XENO_V7_BLK; i++) cnt[(nib[i >> 1] >> ((i & 1) * 4)) & 15]++;
    uint16_t f[16]; xeno_v7e_norm(cnt, f);
    uint32_t cum[17]; cum[0] = 0; for (int s = 0; s < 16; s++) cum[s + 1] = cum[s] + f[s];

    uint8_t *base = out + 8;
    XenoV7EHdr *h = (XenoV7EHdr*)base;
    memcpy(h->lut16, lut16, 16); h->n_exc = vh->n_exc; h->n = XENO_V7_BLK; memcpy(h->freqs, f, 32);
    XenoRangeEnc rc; xrc_enc_init(&rc, (uint8_t*)(h + 1));
    for (uint32_t i = 0; i < XENO_V7_BLK; i++) {
        uint8_t s = (nib[i >> 1] >> ((i & 1) * 4)) & 15;
        xrc_enc_sym(&rc, cum[s], f[s], XENO_V7E_TOT);
    }
    h->rc_bytes = (uint32_t)xrc_enc_finish(&rc);
    uint8_t *dst = (uint8_t*)(h + 1) + h->rc_bytes;
    memcpy(dst, sm, XENO_V7_BLK); dst += XENO_V7_BLK;
    h->exc_off = (uint32_t)(dst - base);
    memcpy(dst, ex, (size_t)h->n_exc * sizeof(XenoV7Exc)); dst += (size_t)h->n_exc * sizeof(XenoV7Exc);

    uint32_t etot = 8 + (uint32_t)(dst - base);
    uint32_t v7tot = 8 + (uint32_t)v7sz;
    uint32_t rawtot = 8 + XENO_V7_BLK * 2;
    uint32_t total;
    if (v7tot <= etot && v7tot <= rawtot) { out[0] = 0; memcpy(out + 8, v7tmp, v7sz); total = v7tot; }
    else if (rawtot < etot)                 { out[0] = 2; memcpy(out + 8, w, XENO_V7_BLK * 2); total = rawtot; }
    else                                   { out[0] = 1; total = etot; }
    out[1] = out[2] = out[3] = 0; memcpy(out + 4, &total, 4);
    return total;
}

static inline void xeno_v7e_dec_blk(const uint8_t *in, uint16_t *wo, int nt) {
    const XenoV7EHdr *h = (const XenoV7EHdr*)in;
    uint32_t cum[17]; cum[0] = 0; for (int s = 0; s < 16; s++) cum[s + 1] = cum[s] + h->freqs[s];
    uint8_t sym[XENO_V7E_TOT];  // v -> symbol LUT: removes the branchy 16-way scan per weight
    for (int s = 0; s < 16; s++) memset(sym + cum[s], s, h->freqs[s]);
    XenoRangeDec rc; xrc_dec_init(&rc, (const uint8_t*)(h + 1), h->rc_bytes);
    uint8_t nib[XENO_V7_BLK / 2];
    for (uint32_t i = 0; i < XENO_V7_BLK; i++) {
        uint32_t v = xrc_dec_freq(&rc, XENO_V7E_TOT);
        int s = sym[v < XENO_V7E_TOT ? v : XENO_V7E_TOT - 1];
        xrc_dec_upd(&rc, cum[s], h->freqs[s]);
        if (i & 1) nib[i >> 1] |= (uint8_t)(s << 4); else nib[i >> 1] = (uint8_t)s;
    }
    const uint8_t *sm = in + sizeof(XenoV7EHdr) + h->rc_bytes;
    uint8_t tmp[sizeof(XenoV7Hdr) + XENO_V7_BLK / 2 + XENO_V7_BLK];
    XenoV7Hdr *vh = (XenoV7Hdr*)tmp;
    memcpy(vh->lut16, h->lut16, 16); vh->n_exc = 0; vh->exc_off = 0; vh->total_bytes = 0;
    memcpy(tmp + sizeof(XenoV7Hdr), nib, XENO_V7_BLK / 2);
    memcpy(tmp + sizeof(XenoV7Hdr) + XENO_V7_BLK / 2, sm, XENO_V7_BLK);
    xeno_v7_dec_blk_fast(tmp, wo, nt);
    const XenoV7Exc *ex = (const XenoV7Exc*)(in + h->exc_off);
    for (uint32_t k = 0; k < h->n_exc; k++) {
        uint16_t id = ex[k].idx, s = sm[id];
        wo[id] = (uint16_t)(((s & 0x80) << 8) | ((uint16_t)ex[k].exp_val << 7) | (s & 0x7F));
    }
}

/* Best-of-three per block. Same call contract as xeno_compress_bf16. */
XENO_API size_t xeno_compress_bf16_best(const uint16_t *w, size_t n_weights, uint8_t *out_buf, size_t *offsets_out) {
    size_t nblk = n_weights / XENO_V7_BLK;
    uint32_t cnt[256] = {0}; size_t samp = n_weights > 262144 ? 262144 : n_weights;
    for (size_t i = 0; i < samp; i++) cnt[(w[i] >> 7) & 0xFF]++;
    uint8_t lut[16] = {0}; __m256i vl[15];
    for (int k = 0; k < 15; k++) { int b = 0; for (int s = 1; s < 256; s++) if (cnt[s] > cnt[b]) b = s; lut[k] = (uint8_t)b; vl[k] = _mm256_set1_epi8((char)b); cnt[b] = 0; }
    size_t stride = 8 + sizeof(XenoV7Hdr) + XENO_V7_BLK / 2 + XENO_V7_BLK * 4;
    size_t vstride = sizeof(XenoV7Hdr) + XENO_V7_BLK / 2 + XENO_V7_BLK * 4;
    uint8_t *tmp = xeno_alloc(64, nblk * stride), *v7tmp = xeno_alloc(64, nblk * vstride);
    size_t *sz = malloc(nblk * sizeof(size_t));
    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < nblk; b++) sz[b] = xeno_v7e_enc_blk(w + b * XENO_V7_BLK, tmp + b * stride, lut, vl, v7tmp + b * vstride);
    size_t tot = 0; for (size_t b = 0; b < nblk; b++) { offsets_out[b] = tot; memcpy(out_buf + tot, tmp + b * stride, sz[b]); tot += sz[b]; }
    xeno_free(tmp); xeno_free(v7tmp); free(sz); return tot;
}

XENO_API void xeno_decompress_bf16_best(const uint8_t *in_buf, const size_t *offsets, size_t n_weights, uint16_t *w_out) {
    size_t nblk = n_weights / XENO_V7_BLK;
    int nt = ((n_weights * 2) > (16ULL * 1024 * 1024)) ? 1 : 0;
    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < nblk; b++) {
        const uint8_t *p = in_buf + offsets[b];
        if (p[0] == 0)      xeno_v7_dec_blk_fast(p + 8, w_out + b * XENO_V7_BLK, nt);
        else if (p[0] == 1) xeno_v7e_dec_blk(p + 8, w_out + b * XENO_V7_BLK, nt);
        else               memcpy(w_out + b * XENO_V7_BLK, p + 8, XENO_V7_BLK * 2);
    }
}
#endif
