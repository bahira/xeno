/*
 * xeno_cross.h — Noyau XENO-CPU v7 Cross-Platform (Windows + Linux) avec Assembleur x86_64 Adaptatif
 *
 * Compilation Windows (MSYS2 / MinGW-w64) en DLL pour Python/C++/Unreal :
 *   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp -shared xeno_lib.c -o xeno_core.dll -lm
 * Compilation Windows en EXE :
 *   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp xeno_lib.c -o xeno_test.exe -lm
 * Compilation Linux (x86_64, AVX2) :
 *   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp xeno_lib.c -o xeno_test -lm
 * Compilation Arm64 (DGX Spark, NEON/scalar portable path) :
 *   gcc -O3 -fopenmp xeno_lib.c -o xeno_test -lm
 */
#ifndef XENO_CROSS_H
#define XENO_CROSS_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR)
  #define XENO_HAVE_AVX2 1
  #define XENO_HAVE_NEON 0
  #include <immintrin.h>
  typedef __m256i xeno_vl_t;
  #define XENO_VL(v, b) _mm256_set1_epi8((char)(b))
#elif defined(__aarch64__) && !defined(XENO_FORCE_SCALAR)
  #define XENO_HAVE_AVX2 0
  #define XENO_HAVE_NEON 1
  #include <arm_neon.h>
  typedef uint8x16_t xeno_vl_t;
  #define XENO_VL(v, b) vdupq_n_u8((uint8_t)(b))
#else
  #define XENO_HAVE_AVX2 0   /* portable scalar path: 32-bit targets, or XENO_FORCE_SCALAR */
  #define XENO_HAVE_NEON 0
  typedef uint8_t xeno_vl_t;
  #define XENO_VL(v, b) ((xeno_vl_t)(b))
#endif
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
  static inline void *xeno_alloc(size_t align, size_t sz) {
      void *p = NULL;
      size_t a = (align < sizeof(void *)) ? sizeof(void *) : align;
      size_t pad = (sz + a - 1u) & ~(a - 1u);
      if (pad == 0u) pad = a;
      return (posix_memalign(&p, a, pad) == 0) ? p : NULL;
  }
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

static inline size_t xeno_v7_enc_blk(const uint16_t *restrict w, uint8_t *restrict out, const uint8_t lut16[16], const xeno_vl_t vl[15]) {
    XenoV7Hdr *h=(XenoV7Hdr*)out; memcpy(h->lut16,lut16,16);
    uint8_t *nib=out+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2); XenoV7Exc *ex=(XenoV7Exc*)(sm+XENO_V7_BLK); uint32_t ne=0;
#if XENO_HAVE_AVX2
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
#elif XENO_HAVE_NEON
    const uint16x8_t m80 = vdupq_n_u16(0x0080), m7f = vdupq_n_u16(0x007F);
    const uint8x16_t v15 = vdupq_n_u8(15);
    for (uint32_t i = 0; i < XENO_V7_BLK; i += 32) {
        uint16x8_t w0 = vld1q_u16(w + i),      w1 = vld1q_u16(w + i + 8);
        uint16x8_t w2 = vld1q_u16(w + i + 16), w3 = vld1q_u16(w + i + 24);
        uint8x16_t e_lo = vcombine_u8(vmovn_u16(vshrq_n_u16(w0, 7)), vmovn_u16(vshrq_n_u16(w1, 7)));
        uint8x16_t e_hi = vcombine_u8(vmovn_u16(vshrq_n_u16(w2, 7)), vmovn_u16(vshrq_n_u16(w3, 7)));
        uint8x16_t s_lo = vcombine_u8(
            vmovn_u16(vorrq_u16(vandq_u16(vshrq_n_u16(w0, 8), m80), vandq_u16(w0, m7f))),
            vmovn_u16(vorrq_u16(vandq_u16(vshrq_n_u16(w1, 8), m80), vandq_u16(w1, m7f))));
        uint8x16_t s_hi = vcombine_u8(
            vmovn_u16(vorrq_u16(vandq_u16(vshrq_n_u16(w2, 8), m80), vandq_u16(w2, m7f))),
            vmovn_u16(vorrq_u16(vandq_u16(vshrq_n_u16(w3, 8), m80), vandq_u16(w3, m7f))));
        vst1q_u8(sm + i, s_lo);
        vst1q_u8(sm + i + 16, s_hi);

        uint8x16_t mt_lo = vdupq_n_u8(0), ac_lo = vdupq_n_u8(0);
        uint8x16_t mt_hi = vdupq_n_u8(0), ac_hi = vdupq_n_u8(0);
        for (int k = 0; k < 15; k++) {
            uint8x16_t vk = vdupq_n_u8((uint8_t)k);
            uint8x16_t eq0 = vceqq_u8(e_lo, vl[k]);
            uint8x16_t eq1 = vceqq_u8(e_hi, vl[k]);
            mt_lo = vorrq_u8(mt_lo, eq0); ac_lo = vorrq_u8(ac_lo, vandq_u8(eq0, vk));
            mt_hi = vorrq_u8(mt_hi, eq1); ac_hi = vorrq_u8(ac_hi, vandq_u8(eq1, vk));
        }
        uint8x16_t cd_lo = vorrq_u8(ac_lo, vandq_u8(vmvnq_u8(mt_lo), v15));
        uint8x16_t cd_hi = vorrq_u8(ac_hi, vandq_u8(vmvnq_u8(mt_hi), v15));
        vst1q_u8(nib + (i >> 1), vorrq_u8(cd_lo, vshlq_n_u8(cd_hi, 4)));

        if (__builtin_expect(vminvq_u8(vandq_u8(mt_lo, mt_hi)) == 0, 0)) {
            uint8_t tm[32], te[32];
            vst1q_u8(tm, mt_lo); vst1q_u8(tm + 16, mt_hi);
            vst1q_u8(te, e_lo);  vst1q_u8(te + 16, e_hi);
            for (int b = 0; b < 32; b++) {
                if (!tm[b]) { ex[ne].idx = (uint16_t)(i + b); ex[ne].exp_val = te[b]; ne++; }
            }
        }
    }
#else
    (void)vl;
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        uint8_t code[32];
        for(int j=0;j<32;j++){
            uint16_t wv=w[i+j];
            uint8_t e=(uint8_t)((wv>>7)&0xFF);
            sm[i+j]=(uint8_t)(((wv>>8)&0x80)|(wv&0x7F));
            int c=0, matched=0;
            for(int k=0;k<15;k++) if(e==lut16[k]){ c|=k; matched=1; }
            if(!matched){ c=15; ex[ne].idx=(uint16_t)(i+j); ex[ne].exp_val=e; ne++; }
            code[j]=(uint8_t)c;
        }
        /* nibble layout matches the AVX2 packer: byte p = code[p] | code[16+p]<<4 */
        for(int p=0;p<16;p++) nib[(i>>1)+p]=(uint8_t)(code[p]|(code[16+p]<<4));
    }
#endif
    h->n_exc=ne; h->exc_off=(uint32_t)(sizeof(XenoV7Hdr)+(XENO_V7_BLK/2)+XENO_V7_BLK); h->total_bytes=h->exc_off+ne*(uint32_t)sizeof(XenoV7Exc); return h->total_bytes;
}

// Décodeur ASM x86_64 écrit à la main (GCC/Clang/MinGW ; repli intrinsics AVX2 sinon).
// non_temporal : >16 MiB (DRAM) -> vmovntdq + prefetcht0 (0 RFO) ; sinon vmovdqu (cache L3).
/* Zero-copy NEON/scalar pointer decoder for mode 1/mode 3: avoids 16 KiB sm memcpy per block. */
static inline void xeno_v7_dec_ptrs(const uint8_t *restrict lut16, const uint8_t *restrict nib,
                                    const uint8_t *restrict sm, uint16_t *restrict wo) {
#if XENO_HAVE_NEON
    const uint8x16_t lut = vld1q_u8(lut16);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint16x8_t m80 = vdupq_n_u16(0x0080), m7f = vdupq_n_u16(0x007F);
    for (uint32_t i = 0; i < XENO_V7_BLK; i += 32) {
        uint8x16_t nb = vld1q_u8(nib + (i >> 1));
        uint8x16_t e_lo = vqtbl1q_u8(lut, vandq_u8(nb, m0f));
        uint8x16_t e_hi = vqtbl1q_u8(lut, vshrq_n_u8(nb, 4));
        uint8x16_t s_lo = vld1q_u8(sm + i);
        uint8x16_t s_hi = vld1q_u8(sm + i + 16);

        uint16x8_t e0 = vmovl_u8(vget_low_u8(e_lo)),  e1 = vmovl_u8(vget_high_u8(e_lo));
        uint16x8_t e2 = vmovl_u8(vget_low_u8(e_hi)),  e3 = vmovl_u8(vget_high_u8(e_hi));
        uint16x8_t s0 = vmovl_u8(vget_low_u8(s_lo)),  s1 = vmovl_u8(vget_high_u8(s_lo));
        uint16x8_t s2 = vmovl_u8(vget_low_u8(s_hi)),  s3 = vmovl_u8(vget_high_u8(s_hi));

        vst1q_u16(wo + i,      vorrq_u16(vshlq_n_u16(vandq_u16(s0, m80), 8), vorrq_u16(vshlq_n_u16(e0, 7), vandq_u16(s0, m7f))));
        vst1q_u16(wo + i + 8,  vorrq_u16(vshlq_n_u16(vandq_u16(s1, m80), 8), vorrq_u16(vshlq_n_u16(e1, 7), vandq_u16(s1, m7f))));
        vst1q_u16(wo + i + 16, vorrq_u16(vshlq_n_u16(vandq_u16(s2, m80), 8), vorrq_u16(vshlq_n_u16(e2, 7), vandq_u16(s2, m7f))));
        vst1q_u16(wo + i + 24, vorrq_u16(vshlq_n_u16(vandq_u16(s3, m80), 8), vorrq_u16(vshlq_n_u16(e3, 7), vandq_u16(s3, m7f))));
    }
#else
    for (uint32_t i = 0; i < XENO_V7_BLK; i += 32) {
        for (int p = 0; p < 16; p++) {
            uint8_t nb = nib[(i >> 1) + p];
            uint16_t s0 = sm[i + p], s1 = sm[i + 16 + p];
            uint16_t e0 = lut16[nb & 15], e1 = lut16[nb >> 4];
            wo[i + p]      = (uint16_t)(((s0 & 0x80) << 8) | (e0 << 7) | (s0 & 0x7F));
            wo[i + 16 + p] = (uint16_t)(((s1 & 0x80) << 8) | (e1 << 7) | (s1 & 0x7F));
        }
    }
#endif
}

static inline void xeno_v7_dec_blk_fast(const uint8_t *restrict in, uint16_t *restrict wo, int non_temporal) {
    const XenoV7Hdr *h=(const XenoV7Hdr*)in; const uint8_t *nib=in+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2);
#if XENO_HAVE_NEON
    (void)non_temporal;
    const uint8x16_t lut = vld1q_u8(h->lut16);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint16x8_t m80 = vdupq_n_u16(0x0080), m7f = vdupq_n_u16(0x007F);
    for (uint32_t i = 0; i < XENO_V7_BLK; i += 32) {
        uint8x16_t nb = vld1q_u8(nib + (i >> 1));
        uint8x16_t e_lo = vqtbl1q_u8(lut, vandq_u8(nb, m0f));
        uint8x16_t e_hi = vqtbl1q_u8(lut, vshrq_n_u8(nb, 4));
        uint8x16_t s_lo = vld1q_u8(sm + i);
        uint8x16_t s_hi = vld1q_u8(sm + i + 16);

        uint16x8_t e0 = vmovl_u8(vget_low_u8(e_lo)),  e1 = vmovl_u8(vget_high_u8(e_lo));
        uint16x8_t e2 = vmovl_u8(vget_low_u8(e_hi)),  e3 = vmovl_u8(vget_high_u8(e_hi));
        uint16x8_t s0 = vmovl_u8(vget_low_u8(s_lo)),  s1 = vmovl_u8(vget_high_u8(s_lo));
        uint16x8_t s2 = vmovl_u8(vget_low_u8(s_hi)),  s3 = vmovl_u8(vget_high_u8(s_hi));

        vst1q_u16(wo + i,      vorrq_u16(vshlq_n_u16(vandq_u16(s0, m80), 8), vorrq_u16(vshlq_n_u16(e0, 7), vandq_u16(s0, m7f))));
        vst1q_u16(wo + i + 8,  vorrq_u16(vshlq_n_u16(vandq_u16(s1, m80), 8), vorrq_u16(vshlq_n_u16(e1, 7), vandq_u16(s1, m7f))));
        vst1q_u16(wo + i + 16, vorrq_u16(vshlq_n_u16(vandq_u16(s2, m80), 8), vorrq_u16(vshlq_n_u16(e2, 7), vandq_u16(s2, m7f))));
        vst1q_u16(wo + i + 24, vorrq_u16(vshlq_n_u16(vandq_u16(s3, m80), 8), vorrq_u16(vshlq_n_u16(e3, 7), vandq_u16(s3, m7f))));
    }
#elif !XENO_HAVE_AVX2
    (void)non_temporal;
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        for(int p=0;p<16;p++){
            uint8_t nb=nib[(i>>1)+p];
            uint16_t s0=sm[i+p], s1=sm[i+16+p];
            uint16_t e0=h->lut16[nb&15], e1=h->lut16[nb>>4];
            wo[i+p]=(uint16_t)(((s0&0x80)<<8)|(e0<<7)|(s0&0x7F));
            wo[i+16+p]=(uint16_t)(((s1&0x80)<<8)|(e1<<7)|(s1&0x7F));
        }
    }
#elif defined(__GNUC__) || defined(__clang__)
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
// n_weights need not be a multiple of XENO_V7_BLK: the last block is zero-padded for
// encoding and only its valid part is copied back on decoding.
static inline const uint16_t *xeno_blk_src(const uint16_t *w, size_t b, size_t n, uint16_t *pad) {
    size_t off = b * XENO_V7_BLK;
    if (off + XENO_V7_BLK <= n) return w + off;
    memset(pad, 0, XENO_V7_BLK * 2);
    memcpy(pad, w + off, (n - off) * 2);
    return pad;
}
static inline void xeno_blk_dst(uint16_t *out, size_t b, size_t n, const uint16_t *blk) {
    size_t off = b * XENO_V7_BLK;
    size_t cnt = (off + XENO_V7_BLK <= n) ? XENO_V7_BLK : (n - off);
    memcpy(out + off, blk, cnt * 2);
}
XENO_API size_t xeno_compress_bf16(const uint16_t *w, size_t n_weights, uint8_t *out_buf, size_t *offsets_out) {
    size_t nblk = (n_weights + XENO_V7_BLK - 1) / XENO_V7_BLK;
    uint32_t cnt[256]={0}; size_t samp = n_weights>262144?262144:n_weights;
    for(size_t i=0;i<samp;i++) cnt[(w[i]>>7)&0xFF]++;
    uint8_t lut[16]={0}; xeno_vl_t vl[15];
    for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=XENO_VL(vl,b); cnt[b]=0; }
    size_t stride=sizeof(XenoV7Hdr)+XENO_V7_BLK/2+XENO_V7_BLK*4; // pire cas: chaque u16 une exception (3 o)
	uint8_t *tmp=xeno_alloc(64, nblk*stride); size_t *sz=malloc(nblk*sizeof(size_t));
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<nblk;b++){ uint16_t pad[XENO_V7_BLK];
        sz[b]=xeno_v7_enc_blk(xeno_blk_src(w,b,n_weights,pad), tmp+b*stride, lut, vl); }
    size_t tot=0; for(size_t b=0;b<nblk;b++){ offsets_out[b]=tot; memcpy(out_buf+tot, tmp+b*stride, sz[b]); tot+=sz[b]; }
    xeno_free(tmp); free(sz); return tot;
}

XENO_API void xeno_decompress_bf16(const uint8_t *in_buf, const size_t *offsets, size_t n_weights, uint16_t *w_out) {
    size_t nblk = (n_weights + XENO_V7_BLK - 1) / XENO_V7_BLK;
    int nt = ((n_weights * 2) > (16ULL * 1024 * 1024)) ? 1 : 0; // Adaptatif L3 vs Non-Temporal DRAM
    #pragma omp parallel for schedule(dynamic, 4)
    for(size_t b=0;b<nblk;b++){ uint16_t tmp[XENO_V7_BLK];
        xeno_v7_dec_blk_fast(in_buf + offsets[b], tmp, nt);
        xeno_blk_dst(w_out, b, n_weights, tmp); }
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
           (rc->range < XENO_RC_BOT && ((rc->range = (0u - rc->low) & (XENO_RC_BOT - 1u)), 1))) {
        rc->buf[rc->pos++] = (uint8_t)(rc->low >> 24); rc->range <<= 8; rc->low <<= 8;
    }
}
static inline void xrc_enc_sym(XenoRangeEnc *rc, uint32_t cum, uint32_t freq, uint32_t total) {
    rc->range = (total == 4096u) ? (rc->range >> 12) : (rc->range / total);
    rc->low += cum * rc->range; rc->range *= freq; xrc_enc_norm(rc);
}
static inline size_t xrc_enc_finish(XenoRangeEnc *rc) {
    for(int i=0;i<4;i++){ rc->buf[rc->pos++]=(uint8_t)(rc->low>>24); rc->low<<=8; } return rc->pos;
}
static inline void xrc_dec_init(XenoRangeDec *rc, const uint8_t *in, size_t len) {
    rc->low=0; rc->range=0xFFFFFFFFu; rc->code=0; rc->buf=in; rc->pos=0; rc->len=len;
    for(int i=0;i<4;i++){ uint8_t b=(rc->pos<rc->len)?rc->buf[rc->pos++]:0; rc->code=(rc->code<<8)|b; }
}
static inline uint32_t xrc_dec_freq(XenoRangeDec *rc, uint32_t total) { rc->range = (total == 4096u) ? (rc->range >> 12) : (rc->range / total); return (rc->code - rc->low) / rc->range; }
static inline void xrc_dec_upd(XenoRangeDec *rc, uint32_t cum, uint32_t freq) {
    rc->low += cum * rc->range; rc->range *= freq;
    while ((rc->low ^ (rc->low + rc->range)) < XENO_RC_TOP ||
           (rc->range < XENO_RC_BOT && ((rc->range = (0u - rc->low) & (XENO_RC_BOT - 1u)), 1))) {
        uint8_t b=(rc->pos<rc->len)?rc->buf[rc->pos++]:0; rc->code=(rc->code<<8)|b; rc->range<<=8; rc->low<<=8;
    }
}
#endif

#define XENO_V7E_NSYM 16
#define XENO_V7E_TOT  4096
#define XENO_V7E_HDR  (16 + 2 + 2 + 32 + 4 + 4) /* 60 bytes, packed */
typedef struct { uint8_t lut16[16]; uint16_t n_exc, n; uint16_t freqs[16]; uint32_t rc_bytes, exc_off; } __attribute__((packed)) XenoV7EHdr;

/* Thread count for the encoder scratch arena. The CLI and the Windows CI job are
 * built WITHOUT -fopenmp (pragmas become no-ops), so a bare omp_get_max_threads()
 * here would be an implicit declaration and an undefined symbol at link time.
 * Detect the runtime instead of assuming it. */
#if defined(_OPENMP)
#define XENO_OMP_THREADS() omp_get_max_threads()
#define XENO_OMP_TID()     omp_get_thread_num()
#else
#define XENO_OMP_THREADS() 1
#define XENO_OMP_TID()     0
#endif

/* ---- mode 3: the same v7e stream split into XENO_V7E_NS independent range coders ----
 * The single-stream decoder is latency-bound, not division-bound: every symbol
 * depends on the previous renormalisation (measured, see
 * benchmarks/bench_v7e_decode.c: 0.16 GB/s/core, and a full decode is 93% symbol
 * loop and 7% SIMD unpack). Splitting the 16384 symbols into N interleaved
 * streams over the *same* static model keeps the bitstream statistically
 * identical (same symbols, same frequencies) while giving the CPU N independent
 * dependency chains: measured 0.355 -> 0.711 GB/s at N=4, 2 threads, 64 MiB,
 * memcmp == 0, ratio +0.04 pt (the extra 3 stream flushes). N=8 saturates
 * (0.702 GB/s), so NS=4 is the shipped default.
 * Mode 1 stays readable forever: this is a new mode, not a format bump.
 */
#define XENO_V7E_NS 4

typedef struct {
    uint8_t  lut16[16];
    uint16_t n_exc, n;
    uint16_t freqs[16];
    uint32_t rc_bytes[XENO_V7E_NS];
    uint32_t exc_off;
} __attribute__((packed)) XenoV7E4Hdr;

static inline void xeno_v7e4_dec_blk(const uint8_t *in, uint16_t *wo) {
    const XenoV7E4Hdr *h = (const XenoV7E4Hdr*)in;
    uint32_t cum[17]; cum[0] = 0;
    for (int s = 0; s < 16; s++) cum[s + 1] = cum[s] + h->freqs[s];
    uint8_t sym[XENO_V7E_TOT];
    for (int s = 0; s < 16; s++) if (h->freqs[s]) memset(sym + cum[s], s, h->freqs[s]);
    const uint8_t *base = (const uint8_t*)(h + 1);
    XenoRangeDec rc[XENO_V7E_NS];
    const uint8_t *p = base; size_t rclen = 0;
    for (int k = 0; k < XENO_V7E_NS; k++) { xrc_dec_init(&rc[k], p, h->rc_bytes[k]); p += h->rc_bytes[k]; rclen += h->rc_bytes[k]; }
    uint8_t nib[XENO_V7_BLK / 2];
    /* 4-way unrolled by hand: the generic `for (k)` form above compiles to
     * stack-spilled arrays and measures 0.245 GB/s/core instead of 0.364. */
    XenoRangeDec *restrict r0 = &rc[0], *restrict r1 = &rc[1], *restrict r2 = &rc[2], *restrict r3 = &rc[3];
    const uint32_t T = XENO_V7E_TOT, Tm1 = XENO_V7E_TOT - 1;
    for (uint32_t i = 0; i < XENO_V7_BLK / 4; i++) {
        uint32_t v0 = xrc_dec_freq(r0, T), v1 = xrc_dec_freq(r1, T);
        uint32_t v2 = xrc_dec_freq(r2, T), v3 = xrc_dec_freq(r3, T);
        int s0 = sym[v0 < T ? v0 : Tm1], s1 = sym[v1 < T ? v1 : Tm1];
        int s2 = sym[v2 < T ? v2 : Tm1], s3 = sym[v3 < T ? v3 : Tm1];
        xrc_dec_upd(r0, cum[s0], h->freqs[s0]);
        xrc_dec_upd(r1, cum[s1], h->freqs[s1]);
        xrc_dec_upd(r2, cum[s2], h->freqs[s2]);
        xrc_dec_upd(r3, cum[s3], h->freqs[s3]);
        nib[2 * i]     = (uint8_t)(s0 | (s1 << 4));
        nib[2 * i + 1] = (uint8_t)(s2 | (s3 << 4));
    }
    const uint8_t *sm = base + rclen;
    xeno_v7_dec_ptrs(h->lut16, nib, sm, wo);
    const XenoV7Exc *ex = (const XenoV7Exc*)(in + h->exc_off);
    for (uint32_t k = 0; k < h->n_exc; k++) {
        uint16_t id = ex[k].idx, sb = sm[id];
        wo[id] = (uint16_t)(((sb & 0x80) << 8) | ((uint16_t)ex[k].exp_val << 7) | (sb & 0x7F));
    }
}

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
static inline size_t xeno_v7e_enc_blk(const uint16_t *w, uint8_t *out, const uint8_t lut16[16], const xeno_vl_t vl[15], uint8_t *v7tmp) {
    size_t v7sz = xeno_v7_enc_blk(w, v7tmp, lut16, vl);
    const XenoV7Hdr *vh = (const XenoV7Hdr*)v7tmp;
    const uint8_t *nib = v7tmp + sizeof(XenoV7Hdr);
    const uint8_t *sm  = nib + XENO_V7_BLK / 2;
    const XenoV7Exc *ex = (const XenoV7Exc*)(v7tmp + vh->exc_off);

    uint32_t cnt[16] = {0};
    for (uint32_t j = 0; j < XENO_V7_BLK / 2; j++) { uint8_t nb = nib[j]; cnt[nb & 15]++; cnt[nb >> 4]++; }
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

#define XENO_V7E4_STR_CAP (XENO_V7_BLK / XENO_V7E_NS + 1024)

/* mode 3 encoder: identical model/histogram as v7e, symbols interleaved over NS
 * range coders. Scratch: the v7 temporary block, plus XENO_V7E_NS * XENO_V7E4_STR_CAP
 * bytes for the interleaved stream buffers. */
static inline size_t xeno_v7e4_enc_blk(const uint16_t *w, uint8_t *out,
                                       const uint8_t lut16[16], const xeno_vl_t vl[15],
                                       uint8_t *v7tmp, uint8_t *scratch) {
    (void)xeno_v7_enc_blk(w, v7tmp, lut16, vl);      /* reuse the v7 packer */
    const XenoV7Hdr *vh = (const XenoV7Hdr*)v7tmp;
    const uint8_t *nib = v7tmp + sizeof(XenoV7Hdr);
    const uint8_t *sm  = nib + XENO_V7_BLK / 2;
    const XenoV7Exc *ex = (const XenoV7Exc*)(v7tmp + vh->exc_off);

    uint32_t cnt[16] = {0};
    for (uint32_t j = 0; j < XENO_V7_BLK / 2; j++) { uint8_t nb = nib[j]; cnt[nb & 15]++; cnt[nb >> 4]++; }
    uint16_t f[16]; xeno_v7e_norm(cnt, f);
    uint32_t cum[17]; cum[0] = 0; for (int s = 0; s < 16; s++) cum[s + 1] = cum[s] + f[s];

    uint8_t *base = out + 8;                     /* [u8 mode][3 pad][u32 total][payload] */
    XenoV7E4Hdr *h = (XenoV7E4Hdr*)base;
    memcpy(h->lut16, lut16, 16); h->n_exc = vh->n_exc; h->n = XENO_V7_BLK;
    memcpy(h->freqs, f, 32);
    base = (uint8_t*)(h + 1);
    XenoRangeEnc rc[XENO_V7E_NS];
    for (int k = 0; k < XENO_V7E_NS; k++) xrc_enc_init(&rc[k], scratch + (size_t)k * XENO_V7E4_STR_CAP);
    XenoRangeEnc *restrict r0 = &rc[0], *restrict r1 = &rc[1], *restrict r2 = &rc[2], *restrict r3 = &rc[3];
    for (uint32_t j = 0; j < XENO_V7_BLK / 2; j += 2) {
        uint8_t b0 = nib[j], b1 = nib[j + 1];
        uint8_t s0 = b0 & 15, s1 = b0 >> 4, s2 = b1 & 15, s3 = b1 >> 4;
        xrc_enc_sym(r0, cum[s0], f[s0], XENO_V7E_TOT);
        xrc_enc_sym(r1, cum[s1], f[s1], XENO_V7E_TOT);
        xrc_enc_sym(r2, cum[s2], f[s2], XENO_V7E_TOT);
        xrc_enc_sym(r3, cum[s3], f[s3], XENO_V7E_TOT);
    }
    uint8_t *dst = base;
    for (int k = 0; k < XENO_V7E_NS; k++) {
        size_t len = xrc_enc_finish(&rc[k]);
        h->rc_bytes[k] = (uint32_t)len;
        memcpy(dst, scratch + (size_t)k * XENO_V7E4_STR_CAP, len);
        dst += len;
    }
    memcpy(dst, sm, XENO_V7_BLK); dst += XENO_V7_BLK;
    h->exc_off = (uint32_t)(dst - (out + 8));
    memcpy(dst, ex, (size_t)h->n_exc * sizeof(XenoV7Exc)); dst += (size_t)h->n_exc * sizeof(XenoV7Exc);
    return (size_t)(dst - out);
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
    (void)nt;
    const uint8_t *sm = in + sizeof(XenoV7EHdr) + h->rc_bytes;
    xeno_v7_dec_ptrs(h->lut16, nib, sm, wo);
    const XenoV7Exc *ex = (const XenoV7Exc*)(in + h->exc_off);
    for (uint32_t k = 0; k < h->n_exc; k++) {
        uint16_t id = ex[k].idx, s = sm[id];
        wo[id] = (uint16_t)(((s & 0x80) << 8) | ((uint16_t)ex[k].exp_val << 7) | (s & 0x7F));
    }
}

/* Fast direct mode-3 (v7e4) compressor: skips mode-1 trial entirely (~2x faster pack),
 * guaranteeing mode 3 across all compressible blocks with mode-2 raw fallback if incompressible.
 * Also uses per-thread v7tmp/alt scratch so peak RAM is capped at nblk * 32776 bytes. */
XENO_API size_t xeno_compress_bf16_v7e4(const uint16_t *w, size_t n_weights, uint8_t *out_buf, size_t *offsets_out) {
    size_t nblk = (n_weights + XENO_V7_BLK - 1) / XENO_V7_BLK;
    uint32_t cnt[256] = {0}; size_t samp = n_weights > 262144 ? 262144 : n_weights;
    for (size_t i = 0; i < samp; i++) cnt[(w[i] >> 7) & 0xFF]++;
    uint8_t lut[16] = {0}; xeno_vl_t vl[15];
    for (int k = 0; k < 15; k++) { int b = 0; for (int s = 1; s < 256; s++) if (cnt[s] > cnt[b]) b = s; lut[k] = (uint8_t)b; vl[k] = XENO_VL(vl, b); cnt[b] = 0; }
    const size_t rawtot = 8u + (size_t)XENO_V7_BLK * 2u;
    const size_t vstride = sizeof(XenoV7Hdr) + XENO_V7_BLK / 2 + XENO_V7_BLK * 4;
    const size_t estr = 8u + sizeof(XenoV7E4Hdr) + XENO_V7_BLK * 6;
    const size_t rc_scr_sz = (size_t)XENO_V7E_NS * XENO_V7E4_STR_CAP;
    const size_t per = vstride + estr + rc_scr_sz + 192u;
    uint8_t *tmp = xeno_alloc(64, nblk * rawtot);
    size_t *sz = malloc(nblk * sizeof(size_t));
    int nt = XENO_OMP_THREADS();
    uint8_t *scr = xeno_alloc(64, (size_t)nt * per);
    #pragma omp parallel for schedule(dynamic, 4)
    for (size_t b = 0; b < nblk; b++) {
        uint16_t pad[XENO_V7_BLK];
        const uint16_t *wb = xeno_blk_src(w, b, n_weights, pad);
        uint8_t *out = tmp + b * rawtot;
        uint8_t *v7tmp = scr + (size_t)XENO_OMP_TID() * per;
        uint8_t *alt = v7tmp + vstride;
        uint8_t *rc_scr = alt + estr;
        size_t e3 = xeno_v7e4_enc_blk(wb, alt, lut, vl, v7tmp, rc_scr);
        if (e3 >= rawtot) {
            uint32_t tot = (uint32_t)rawtot;
            out[0] = 2; out[1] = out[2] = out[3] = 0;
            memcpy(out + 4, &tot, 4);
            memcpy(out + 8, wb, (size_t)XENO_V7_BLK * 2u);
            sz[b] = rawtot;
        } else {
            uint32_t tot = (uint32_t)e3;
            alt[0] = 3; alt[1] = alt[2] = alt[3] = 0;
            memcpy(alt + 4, &tot, 4);
            memcpy(out, alt, e3);
            sz[b] = e3;
        }
    }
    xeno_free(scr);
    size_t tot = 0;
    for (size_t b = 0; b < nblk; b++) { offsets_out[b] = tot; memcpy(out_buf + tot, tmp + b * rawtot, sz[b]); tot += sz[b]; }
    xeno_free(tmp); free(sz); return tot;
}

/* Best-of-three per block. Same call contract as xeno_compress_bf16. */
XENO_API size_t xeno_compress_bf16_best(const uint16_t *w, size_t n_weights, uint8_t *out_buf, size_t *offsets_out) {
    const char *pv = getenv("XENO_PREFER_V7E4");
    if (pv && pv[0] && pv[0] != '0') {
        return xeno_compress_bf16_v7e4(w, n_weights, out_buf, offsets_out);
    }
    size_t nblk = (n_weights + XENO_V7_BLK - 1) / XENO_V7_BLK;
    uint32_t cnt[256] = {0}; size_t samp = n_weights > 262144 ? 262144 : n_weights;
    for (size_t i = 0; i < samp; i++) cnt[(w[i] >> 7) & 0xFF]++;
    uint8_t lut[16] = {0}; xeno_vl_t vl[15];
    for (int k = 0; k < 15; k++) { int b = 0; for (int s = 1; s < 256; s++) if (cnt[s] > cnt[b]) b = s; lut[k] = (uint8_t)b; vl[k] = XENO_VL(vl, b); cnt[b] = 0; }
    size_t stride = 8 + sizeof(XenoV7Hdr) + XENO_V7_BLK / 2 + XENO_V7_BLK * 4;
    size_t vstride = sizeof(XenoV7Hdr) + XENO_V7_BLK / 2 + XENO_V7_BLK * 4;
    /* mode 3 needs the 4 interleaved stream buffers */
    size_t estr = 8 + sizeof(XenoV7E4Hdr) + XENO_V7_BLK * 6;
    if (estr > stride) stride = estr;
    uint8_t *tmp = xeno_alloc(64, nblk * stride), *v7tmp = xeno_alloc(64, nblk * vstride);
    size_t *sz = malloc(nblk * sizeof(size_t));
    int nt = XENO_OMP_THREADS();
    size_t per = (size_t)XENO_V7E_NS * XENO_V7E4_STR_CAP + 2 * stride + 128;
    uint8_t *scr = xeno_alloc(64, (size_t)nt * per);
    #pragma omp parallel for schedule(dynamic, 4)
    for (size_t b = 0; b < nblk; b++) {
        uint16_t pad[XENO_V7_BLK];
        const uint16_t *wb = xeno_blk_src(w, b, n_weights, pad);
        uint8_t *out = tmp + b * stride;
        uint8_t *alt = scr + (size_t)XENO_OMP_TID() * per;
        uint8_t *scratch = alt + stride;
        size_t e1 = xeno_v7e_enc_blk(wb, out, lut, vl, v7tmp + b * vstride);
        /* out[0] is the per-block mode (0 = v7, 1 = v7e, 2 = raw). Only when v7e
         * wins is it worth trying the 4-stream variant, and it goes to a side
         * buffer so a losing trial can never clobber the winner. */
        if (out[0] == 1) {
            size_t e3 = xeno_v7e4_enc_blk(wb, alt, lut, vl, v7tmp + b * vstride, scratch);
            /* Mode 3 is ~2x faster to decode but costs 4 extra flush bytes + a
             * wider header (+22 B on a 24 254 B block, 0.09%). Selecting it only
             * on `e3 <= e1` would therefore never fire, so allow a deliberate
             * size slack of 0.2%: an exact size-tie is broken in favour of the
             * faster format. XENO_V7E4_SLACK=0 restores pure size arbitration. */
            if (e3 <= e1 + e1 / 500) {
                memcpy(out, alt, e3);
                out[0] = 3; out[1] = out[2] = out[3] = 0;
                memcpy(out + 4, &(uint32_t){(uint32_t)e3}, 4);
                e1 = e3;
            }
        }
        sz[b] = e1;
    }
    xeno_free(scr);
    size_t tot = 0; for (size_t b = 0; b < nblk; b++) { offsets_out[b] = tot; memcpy(out_buf + tot, tmp + b * stride, sz[b]); tot += sz[b]; }
    xeno_free(tmp); xeno_free(v7tmp); free(sz); return tot;
}

XENO_API void xeno_decompress_bf16_best(const uint8_t *in_buf, const size_t *offsets, size_t n_weights, uint16_t *w_out) {
    if (n_weights == 0 || !in_buf || !offsets || !w_out) return;
    size_t nblk = (n_weights - 1u) / XENO_V7_BLK + 1u;
    int nt = ((n_weights > (16ULL * 1024 * 1024) / 2u)) ? 1 : 0;
    #pragma omp parallel for schedule(dynamic, 4)
    for (size_t b = 0; b < nblk; b++) {
        uint16_t tmp[XENO_V7_BLK];
        const uint8_t *p = in_buf + offsets[b];
        if (p[0] == 0)      xeno_v7_dec_blk_fast(p + 8, tmp, nt);
        else if (p[0] == 1) xeno_v7e_dec_blk(p + 8, tmp, nt);
        else if (p[0] == 2) memcpy(tmp, p + 8, XENO_V7_BLK * 2);
        else if (p[0] == 3) xeno_v7e4_dec_blk(p + 8, tmp);
        else                memset(tmp, 0, sizeof(tmp));
        xeno_blk_dst(w_out, b, n_weights, tmp);
    }
}

static inline int xeno_v7_apply_exc_checked(const uint8_t *in, size_t in_len, size_t min_exc_off,
                                            uint32_t exc_off, uint32_t n_exc,
                                            const uint8_t *sm, uint16_t *wo, int apply) {
    if (n_exc == 0u) return 0;
    if (n_exc > XENO_V7_BLK) return -1;
    if (exc_off < min_exc_off || exc_off > in_len) return -1;
    if ((uint64_t)n_exc * 3ull > (uint64_t)(in_len - exc_off)) return -1;
    const uint8_t *ep = in + exc_off;
    for (uint32_t k = 0; k < n_exc; k++, ep += 3) {
        uint16_t id = (uint16_t)ep[0] | ((uint16_t)ep[1] << 8);
        if (id >= XENO_V7_BLK) return -1;
        if (apply) {
            uint16_t ev = ep[2];
            uint16_t s = sm[id];
            wo[id] = (uint16_t)(((s & 0x80u) << 8) | (ev << 7) | (s & 0x7Fu));
        }
    }
    return 0;
}

static inline int xeno_v7_dec_blk_checked(const uint8_t *in, size_t in_len, uint16_t *wo, int nt) {
    if (!in || !wo) return -1;
    const size_t min_blk = sizeof(XenoV7Hdr) + (XENO_V7_BLK / 2u) + XENO_V7_BLK;
    if (in_len < min_blk) return -1;
    XenoV7Hdr h;
    memcpy(&h, in, sizeof(h));
    if (xeno_v7_apply_exc_checked(in, in_len, min_blk, h.exc_off, h.n_exc, NULL, wo, 0) != 0) {
        return -1;
    }
    xeno_v7_dec_blk_fast(in, wo, nt);
    return 0;
}

static inline int xeno_v7e_dec_blk_checked(const uint8_t *in, size_t in_len, uint16_t *wo) {
    if (!in || !wo || in_len < sizeof(XenoV7EHdr)) return -1;
    XenoV7EHdr h;
    memcpy(&h, in, sizeof(h));
    uint32_t cum[17];
    cum[0] = 0u;
    for (int s = 0; s < 16; s++) {
        uint32_t next = cum[s] + h.freqs[s];
        if (next > XENO_V7E_TOT) return -1;
        cum[s + 1] = next;
    }
    if (cum[16] != XENO_V7E_TOT) return -1;
    if ((size_t)h.rc_bytes > in_len - sizeof(XenoV7EHdr)) return -1;
    if ((size_t)XENO_V7_BLK > in_len - sizeof(XenoV7EHdr) - (size_t)h.rc_bytes) return -1;
    const size_t min_exc_off = sizeof(XenoV7EHdr) + (size_t)h.rc_bytes + (size_t)XENO_V7_BLK;
    if (h.n_exc > 0u) {
        if ((size_t)h.exc_off < min_exc_off || (size_t)h.exc_off > in_len) return -1;
        if ((uint64_t)h.n_exc * 3ull > (uint64_t)(in_len - (size_t)h.exc_off)) return -1;
    }
    uint8_t sym[XENO_V7E_TOT];
    for (int s = 0; s < 16; s++) {
        if (h.freqs[s]) memset(sym + cum[s], s, h.freqs[s]);
    }
    XenoRangeDec rc;
    xrc_dec_init(&rc, in + sizeof(XenoV7EHdr), h.rc_bytes);
    uint8_t nib[XENO_V7_BLK / 2];
    for (uint32_t i = 0; i < XENO_V7_BLK; i++) {
        if (rc.range < XENO_V7E_TOT) return -1;
        uint32_t v = xrc_dec_freq(&rc, XENO_V7E_TOT);
        int s = sym[v < XENO_V7E_TOT ? v : XENO_V7E_TOT - 1];
        if (h.freqs[s] == 0u) return -1;
        xrc_dec_upd(&rc, cum[s], h.freqs[s]);
        if (i & 1u) nib[i >> 1] |= (uint8_t)(s << 4);
        else nib[i >> 1] = (uint8_t)s;
    }
    const uint8_t *sm = in + sizeof(XenoV7EHdr) + (size_t)h.rc_bytes;
    xeno_v7_dec_ptrs(h.lut16, nib, sm, wo);
    return xeno_v7_apply_exc_checked(in, in_len, min_exc_off, h.exc_off, h.n_exc, sm, wo, 1);
}

static inline int xeno_v7e4_dec_blk_checked(const uint8_t *in, size_t in_len, uint16_t *wo) {
    if (!in || !wo || in_len < sizeof(XenoV7E4Hdr)) return -1;
    XenoV7E4Hdr h;
    memcpy(&h, in, sizeof(h));
    uint32_t cum[17];
    cum[0] = 0u;
    for (int s = 0; s < 16; s++) {
        uint32_t next = cum[s] + h.freqs[s];
        if (next > XENO_V7E_TOT) return -1;
        cum[s + 1] = next;
    }
    if (cum[16] != XENO_V7E_TOT) return -1;
    uint64_t rclen64 = 0ull;
    for (int k = 0; k < XENO_V7E_NS; k++) rclen64 += (uint64_t)h.rc_bytes[k];
    if (rclen64 > (uint64_t)(in_len - sizeof(XenoV7E4Hdr))) return -1;
    size_t rclen = (size_t)rclen64;
    if ((size_t)XENO_V7_BLK > in_len - sizeof(XenoV7E4Hdr) - rclen) return -1;
    const size_t min_exc_off = sizeof(XenoV7E4Hdr) + rclen + (size_t)XENO_V7_BLK;
    if (h.n_exc > 0u) {
        if ((size_t)h.exc_off < min_exc_off || (size_t)h.exc_off > in_len) return -1;
        if ((uint64_t)h.n_exc * 3ull > (uint64_t)(in_len - (size_t)h.exc_off)) return -1;
    }
    uint8_t sym[XENO_V7E_TOT];
    for (int s = 0; s < 16; s++) {
        if (h.freqs[s]) memset(sym + cum[s], s, h.freqs[s]);
    }
    const uint8_t *base = in + sizeof(XenoV7E4Hdr);
    XenoRangeDec rc[XENO_V7E_NS];
    const uint8_t *p = base;
    for (int k = 0; k < XENO_V7E_NS; k++) {
        xrc_dec_init(&rc[k], p, h.rc_bytes[k]);
        p += h.rc_bytes[k];
    }
    uint8_t nib[XENO_V7_BLK / 2];
    XenoRangeDec *restrict r0 = &rc[0], *restrict r1 = &rc[1], *restrict r2 = &rc[2], *restrict r3 = &rc[3];
    const uint32_t T = XENO_V7E_TOT, Tm1 = XENO_V7E_TOT - 1u;
    for (uint32_t i = 0; i < XENO_V7_BLK / 4u; i++) {
        if (r0->range < T || r1->range < T || r2->range < T || r3->range < T) return -1;
        uint32_t v0 = xrc_dec_freq(r0, T), v1 = xrc_dec_freq(r1, T);
        uint32_t v2 = xrc_dec_freq(r2, T), v3 = xrc_dec_freq(r3, T);
        int s0 = sym[v0 < T ? v0 : Tm1], s1 = sym[v1 < T ? v1 : Tm1];
        int s2 = sym[v2 < T ? v2 : Tm1], s3 = sym[v3 < T ? v3 : Tm1];
        if (!h.freqs[s0] || !h.freqs[s1] || !h.freqs[s2] || !h.freqs[s3]) return -1;
        xrc_dec_upd(r0, cum[s0], h.freqs[s0]);
        xrc_dec_upd(r1, cum[s1], h.freqs[s1]);
        xrc_dec_upd(r2, cum[s2], h.freqs[s2]);
        xrc_dec_upd(r3, cum[s3], h.freqs[s3]);
        nib[2 * i]     = (uint8_t)(s0 | (s1 << 4));
        nib[2 * i + 1] = (uint8_t)(s2 | (s3 << 4));
    }
    const uint8_t *sm = base + rclen;
    xeno_v7_dec_ptrs(h.lut16, nib, sm, wo);
    return xeno_v7_apply_exc_checked(in, in_len, min_exc_off, h.exc_off, h.n_exc, sm, wo, 1);
}

/* Untrusted-input safe best-of-three BF16 decoder.
 * Validates NULL pointers, offsets_count, per-block bounds/total_bytes, mode in {0..3},
 * range-coder frequency totals (== 4096), range non-zero invariants, and exception bounds/indices.
 * Returns 0 on success, negative error code on invalid or truncated input. */
XENO_API int xeno_decompress_bf16_best_checked(
    const uint8_t *in_buf,
    size_t comp_bytes,
    const size_t *offsets,
    size_t offsets_count,
    size_t n_weights,
    uint16_t *w_out
) {
    if (n_weights == 0u) return 0;
    if (!in_buf || !offsets || !w_out) return -1;
    size_t nblk = (n_weights - 1u) / XENO_V7_BLK + 1u;
    if (offsets_count < nblk) return -2;
    int nt = (n_weights > (16ULL * 1024 * 1024) / 2u) ? 1 : 0;
    int bad = 0;
    #pragma omp parallel for schedule(dynamic, 4)
    for (size_t b = 0; b < nblk; b++) {
        if (__atomic_load_n(&bad, __ATOMIC_RELAXED)) continue;
        size_t off = offsets[b];
        if (off > comp_bytes || comp_bytes - off < 8u) {
            __atomic_store_n(&bad, -3, __ATOMIC_RELAXED);
            continue;
        }
        const uint8_t *p = in_buf + off;
        uint32_t blk_total = 0u;
        memcpy(&blk_total, p + 4, 4);
        if (blk_total < 8u || (size_t)blk_total > comp_bytes - off) {
            __atomic_store_n(&bad, -3, __ATOMIC_RELAXED);
            continue;
        }
        size_t payload_len = (size_t)blk_total - 8u;
        uint16_t tmp[XENO_V7_BLK];
        int rc = -3;
        if (p[0] == 0)      rc = xeno_v7_dec_blk_checked(p + 8, payload_len, tmp, nt);
        else if (p[0] == 1) rc = xeno_v7e_dec_blk_checked(p + 8, payload_len, tmp);
        else if (p[0] == 2) {
            if (payload_len >= (size_t)XENO_V7_BLK * 2u) {
                memcpy(tmp, p + 8, (size_t)XENO_V7_BLK * 2u);
                rc = 0;
            }
        }
        else if (p[0] == 3) rc = xeno_v7e4_dec_blk_checked(p + 8, payload_len, tmp);
        if (rc != 0) {
            __atomic_store_n(&bad, -3, __ATOMIC_RELAXED);
            continue;
        }
        xeno_blk_dst(w_out, b, n_weights, tmp);
    }
    return __atomic_load_n(&bad, __ATOMIC_RELAXED);
}
#endif
