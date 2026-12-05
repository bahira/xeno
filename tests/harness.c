// Test harness: includes the codec, renames its main, runs correctness + perf checks.
#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main

static uint64_t rng_state = 88172645463325252ULL;
static uint32_t rnd32(void){ rng_state ^= rng_state<<13; rng_state ^= rng_state>>7; rng_state ^= rng_state<<17; return (uint32_t)rng_state; }

static int fails = 0;
static void check(const char *name, const uint8_t *a, const uint8_t *b, size_t n, int ok_extra) {
    int ok = (memcmp(a,b,n)==0) && ok_extra;
    if (!ok) fails++;
    printf("%-46s %s\n", name, ok ? "OK" : "FAIL");
}

// round-trip through the public auto-router
static void rt_auto(const char *name, const uint8_t *src, size_t n) {
    uint8_t *comp = malloc(n*3 + 65536);
    uint8_t *rec  = malloc(n + 64);
    uint8_t mode = 0;
    size_t csz = xeno_compress_auto(src, n, comp, &mode);
    size_t dsz = xeno_decompress_auto(comp, csz, rec);
    int ok = (dsz==n) && (memcmp(src, rec, n)==0);
    printf("%-40s m=%u  %8zu -> %7zu (%6.2f%%)  %s\n", name, mode, n, csz, n?100.0*csz/n:0.0, ok?"OK":"FAIL");
    if(!ok) fails++;
    free(comp); free(rec);
}

int main(void) {
    printf("=== 1. AUTO-ROUTER: random fuzz (round-trip) ===\n");
    size_t sizes[] = {0,1,2,3,4,5,7,8,15,16,17,31,32,33,63,64,65,127,128,255,256,1000,4095,4096,9999};
    for (unsigned k=0;k<sizeof(sizes)/sizeof(sizes[0]);k++){
        size_t n=sizes[k]; uint8_t *b=malloc(n+1);
        for(size_t i=0;i<n;i++) b[i]=(uint8_t)rnd32();
        rt_auto("random", b, n); free(b);
    }

    printf("\n=== 2. AUTO-ROUTER: structured data ===\n");
    {   // DNA
        uint8_t *d=malloc(8000); const char *al="ACGT";
        for(int i=0;i<8000;i++) d[i]=al[(i*7+i/13)&3];
        rt_auto("DNA ACGT", d, 8000); free(d);
    }
    {   // JSON-ish logs
        const char *line="{\"ts\":1712345,\"sensor\":\"temp\",\"value\":23.5,\"ok\":true}\n";
        size_t L=strlen(line), n=L*200; uint8_t *d=malloc(n);
        for(size_t i=0;i<200;i++) memcpy(d+i*L,line,L);
        rt_auto("JSON logs x200", d, n); free(d);
    }
    {   // source code
        const char *s = "#include <stdio.h>\nint main(void){ for(int i=0;i<10;i++) printf(\"%d\\n\",i); return 0; }\n";
        size_t L=strlen(s), n=L*150; uint8_t *d=malloc(n);
        for(size_t i=0;i<150;i++) memcpy(d+i*L,s,L);
        rt_auto("C source x150", d, n); free(d);
    }
    {   // int32 telemetry
        size_t n=2000; int32_t *d=malloc(n*4);
        for(size_t i=0;i<n;i++) d[i]=(int32_t)(1000 + 50*sin(i*0.05) + (int)(rnd32()%7));
        rt_auto("int32 telemetry (sin+noise)", (uint8_t*)d, n*4); free(d);
    }
    {   // float32 trajectory (the Mode 5 target)
        size_t n=3000; float *d=malloc(n*4);
        for(size_t i=0;i<n;i++) d[i]=1.5f*(float)sin(i*0.02)+0.05f*(float)(rnd32()%100)/100.0f;
        rt_auto("float32 AR trajectory", (uint8_t*)d, n*4); free(d);
    }
    {   // smooth RGB 64x64
        uint32_t W=64,H=64; uint8_t *d=malloc(W*H*3);
        for(uint32_t y=0;y<H;y++) for(uint32_t x=0;x<W;x++){
            d[3*(y*W+x)+0]=(uint8_t)(128+60*sin(x*0.1));
            d[3*(y*W+x)+1]=(uint8_t)(120+50*cos(y*0.08));
            d[3*(y*W+x)+2]=(uint8_t)(100+40*sin((x+y)*0.05));
        }
        rt_auto("smooth RGB 64x64", d, W*H*3); free(d);
    }
    {   // pure noise
        size_t n=4096; uint8_t *d=malloc(n);
        for(size_t i=0;i<n;i++) d[i]=(uint8_t)rnd32();
        rt_auto("pure noise 4096", d, n); free(d);
    }

    printf("\n=== 3. MODE 1/4 direct edge cases ===\n");
    {   // long runs -> mode 4 run-length machinery
        size_t n=100000; uint8_t *d=malloc(n), *c=malloc(n*3+4096), *r=malloc(n);
        memset(d,'A',n); for(size_t i=50000;i<n;i++) d[i]=(uint8_t)(i&1?'B':'C');
        size_t cs=encode_mode4_xeno_bwt(d,n,c); decode_mode4_xeno_bwt(c,cs,r);
        check("mode4: 50k run + 50k alternating", d, r, n, 1); free(d);free(c);free(r);
    }
    {   // small alphabet, skewed
        size_t n=50000; uint8_t *d=malloc(n), *c=malloc(n*2+4096), *r=malloc(n);
        for(size_t i=0;i<n;i++) d[i]=(uint8_t)("AAAAB"[i%5]);
        size_t cs=encode_mode1_small_alpha(d,n,c); decode_mode1_small_alpha(c,cs,n,r);
        check("mode1: alphabet 5 skewed", d, r, n, 1); free(d);free(c);free(r);
    }

    printf("\n=== 4. MODE 2/5 numeric edge cases (direct) ===\n");
    {   size_t n=4096; int32_t *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<n;i++){ uint32_t u=rnd32(); if(i%97==0) u=0x80000000u; if(i%89==0) u=0x7FFFFFFFu; d[i]=(int32_t)(u>>(i%31)); }
        uint8_t *c=malloc(n*8), *work=malloc(n*8);
        size_t cs=encode_mode2_i32_ar(d,n,c,work); decode_mode2_i32_ar(c,n,r,work);
        check("mode2: int32 incl. INT32_MIN/MAX", (uint8_t*)d,(uint8_t*)r,n*4,1); free(d);free(r);free(c);free(work);
    }
    {   size_t n=4096; float *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<n;i++) d[i]=1.0f*(float)sin(i*0.01);
        d[10]=NAN; d[11]=INFINITY; d[12]=-INFINITY; d[13]=-0.0f; d[14]=0.0f; d[15]=1.4e-45f; d[16]=3.4e38f;
        for(size_t i=17;i<n;i++){ uint32_t u=rnd32(); memcpy(&d[i],&u,4); } // arbitrary bit patterns
        uint8_t *c=malloc(n*8), *work=malloc(n*8);
        size_t cs=encode_mode5_f32_ar(d,n,c,work); decode_mode5_f32_ar(c,n,r,work);
        int ok = memcmp(d,r,n*4)==0;
        printf("%-46s %s (%.1f%%)\n", "mode5: NaN/Inf/-0.0/random bits", ok?"OK":"FAIL", 100.0*cs/(n*4));
        if(!ok){ for(size_t i=0;i<n;i++) if(memcmp(&d[i],&r[i],4)){ printf("  first diff @%zu\n",i); break;} fails++; }
        free(d);free(r);free(c);free(work);
    }
    // exhaustive 2^16 float32 bit patterns through mode5 (window)
    {   size_t n=65536; float *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<n;i++){ uint32_t u=(uint32_t)(i*65537u); memcpy(&d[i],&u,4); }
        uint8_t *c=malloc(n*8), *work=malloc(n*8);
        size_t cs=encode_mode5_f32_ar(d,n,c,work); decode_mode5_f32_ar(c,n,r,work);
        check("mode5: 64k spread bit patterns", (uint8_t*)d,(uint8_t*)r,n*4,1); free(d);free(r);free(c);free(work);
    }

    printf("\n=== 5. BF16 xeno-v6 / v7 round-trip ===\n");
    {   // v6 on realistic BF16 exponent distribution
        uint16_t *w=malloc(SUB_ELEMS_V6*2), *wr=malloc(SUB_ELEMS_V6*2);
        uint8_t *e=malloc(SUB_ELEMS_V6), *s=malloc(SUB_ELEMS_V6), *er=malloc(SUB_ELEMS_V6);
        for(int i=0;i<SUB_ELEMS_V6;i++){
            double g = ((int)(rnd32()%1000)-500)/25000.0;      // ~N(0,0.02)
            float f=(float)g; uint32_t u; memcpy(&u,&f,4); w[i]=(uint16_t)(u>>16);
        }
        avx2_split_bf16(w,e,s,SUB_ELEMS_V6);
        uint32_t cnt[256]={0}; for(int i=0;i<SUB_ELEMS_V6;i++) cnt[e[i]]++;
        uint16_t norm[256]; norm_tlog(cnt,norm,L11);
        Tans11Tables t; build_tans11_enc(norm,&t); build_tans11_dec(norm,t.dec_table);
        uint8_t *c=malloc(SUB_ELEMS_V6*4), *scr=malloc(SUB_ELEMS_V6*4);
        size_t cs=encode_subtile_v6(e,SUB_ELEMS_V6,&t,c,scr);
        decode_subtile_v6_8lanes(c,SUB_ELEMS_V6,t.dec_table,er);
        avx2_merge_bf16(er,s,wr,SUB_ELEMS_V6);
        int ok = memcmp(w,wr,SUB_ELEMS_V6*2)==0;
        printf("%-46s %s  exp=%zu B sm=%d B (%.2f%%)\n","v6: N(0,0.02) BF16",ok?"OK":"FAIL",cs,SUB_ELEMS_V6,100.0*(cs+SUB_ELEMS_V6)/(2.0*SUB_ELEMS_V6));
        if(!ok) fails++;
        free(w);free(wr);free(e);free(s);free(er);free(c);free(scr);
    }
    {   // v7 dictionary coverage measured on realistic data
        uint16_t *w=malloc(BLK_ELEMS*2), *wr=malloc(BLK_ELEMS*2);
        for(int i=0;i<BLK_ELEMS;i++){
            double g = ((int)(rnd32()%1000)-500)/25000.0;
            float f=(float)g; uint32_t u; memcpy(&u,&f,4); w[i]=(uint16_t)(u>>16);
        }
        uint8_t ex[BLK_ELEMS]; for(int i=0;i<BLK_ELEMS;i++) ex[i]=(uint8_t)((w[i]>>7)&0xFF);
        uint32_t h[256]={0}; for(int i=0;i<BLK_ELEMS;i++) h[ex[i]]++;
        uint32_t top[16]={0};
        for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(h[s]>h[b]) b=s; top[k]=b; h[b]=0; }
        uint8_t lut16[16]={0}; __m256i vl[15];
        for(int k=0;k<15;k++){ lut16[k]=(uint8_t)top[k]; vl[k]=_mm256_set1_epi8((char)top[k]); }
        uint32_t cov=0; for(int i=0;i<BLK_ELEMS;i++){ int in=0; for(int k=0;k<15;k++) if(ex[i]==lut16[k]) in=1; cov+=in; }
        uint8_t *c=malloc(BLK_ELEMS*8);
        size_t bsz=encode_v7_block_avx2(w,c,lut16,vl);
        decode_v7_block_avx2(c,wr);
        int ok=memcmp(w,wr,BLK_ELEMS*2)==0;
        printf("v7: N(0,0.02) coverage=%.4f%% ratio=%.2f%% memcmp=%s\n",100.0*cov/BLK_ELEMS,100.0*bsz/(2.0*BLK_ELEMS),ok?"OK":"FAIL");
        if(!ok) fails++;
        free(w);free(wr);free(c);
    }
    {   // v7 buffer-overflow arithmetic: worst case = all 256 exponents distinct
        uint16_t *w=malloc(BLK_ELEMS*2);
        for(int i=0;i<BLK_ELEMS;i++) w[i]=(uint16_t)((i&0xFF)<<7);
        uint8_t lut16[16]={0}; __m256i vl[15];
        // cover exponents 0..14 only -> everything else is an exception
        for(int k=0;k<15;k++){ lut16[k]=(uint8_t)k; vl[k]=_mm256_set1_epi8((char)k); }
        size_t need = 28 + BLK_ELEMS/2 + BLK_ELEMS + (size_t)BLK_ELEMS*sizeof(XenoV7Exc);
        printf("v7 worst case: %d exceptions -> needs ~%zu B, buffer in self-test = %d B %s\n",
               BLK_ELEMS-15*BLK_ELEMS/256, need, BLK_ELEMS*2+1024,
               need > (size_t)(BLK_ELEMS*2+1024) ? "=> OVERFLOW" : "ok");
        free(w);
    }

    printf("\n=== 6. Throughput (single-thread; this CPU = 2C/4T Kaby Lake) ===\n");
    {   // Mode 5, 32 MiB
        size_t n = 32u<<20>>2; float *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<n;i++) d[i]=1.5f*(float)sin(i*0.0001);
        uint8_t *c=malloc((size_t)n*6+65536), *work=malloc((size_t)n*8+65536);
        double t0=now_sec(); size_t cs=encode_mode5_f32_ar(d,n,c,work);
        double t1=now_sec(); decode_mode5_f32_ar(c,n,r,work);
        double t2=now_sec();
        printf("mode5 32MiB: enc %.1f MiB/s  dec %.1f MiB/s  ratio %.2f%%  memcmp=%s\n",
               32.0/(t1-t0), 32.0/(t2-t1), 100.0*cs/(n*4.0), memcmp(d,r,n*4)==0?"OK":"FAIL");
        if(memcmp(d,r,n*4)) fails++;
        free(d);free(r);free(c);free(work);
    }
    {   // v6 subtile repeated over 64 MiB of exponent plane
        size_t total = 64u<<20; uint32_t nsub = (uint32_t)(total/SUB_ELEMS_V6);
        uint8_t *e=malloc(SUB_ELEMS_V6), *c=malloc(SUB_ELEMS_V6*4), *scr=malloc(SUB_ELEMS_V6*4), *er=malloc(SUB_ELEMS_V6);
        for(int i=0;i<SUB_ELEMS_V6;i++){ double g=((int)(rnd32()%1000)-500)/25000.0; float f=(float)g; uint32_t u; memcpy(&u,&f,4); e[i]=(uint8_t)((u>>16)>>7); }
        uint32_t cnt[256]={0}; for(int i=0;i<SUB_ELEMS_V6;i++) cnt[e[i]]++;
        uint16_t norm[256]; norm_tlog(cnt,norm,L11);
        Tans11Tables t; build_tans11_enc(norm,&t); build_tans11_dec(norm,t.dec_table);
        size_t cs=encode_subtile_v6(e,SUB_ELEMS_V6,&t,c,scr);
        double t0=now_sec();
        for(uint32_t s=0;s<nsub;s++) encode_subtile_v6(e,SUB_ELEMS_V6,&t,c,scr);
        double t1=now_sec();
        for(uint32_t s=0;s<nsub;s++) decode_subtile_v6_8lanes(c,SUB_ELEMS_V6,t.dec_table,er);
        double t2=now_sec();
        printf("v6 64MiB(exponent plane): enc %.1f MiB/s dec %.1f MiB/s (compressed %.0f B/%d B)\n",
               (double)total/1048576.0/(t1-t0),(double)total/1048576.0/(t2-t1),(double)cs,SUB_ELEMS_V6);
        free(e);free(c);free(scr);free(er);
    }
    {   // v7 block encode/decode, 32 MiB
        size_t nb = (32u<<20)/ (BLK_ELEMS*2);
        uint16_t *w=malloc(BLK_ELEMS*2), *wr=malloc(BLK_ELEMS*2);
        for(int i=0;i<BLK_ELEMS;i++){ double g=((int)(rnd32()%1000)-500)/25000.0; float f=(float)g; uint32_t u; memcpy(&u,&f,4); w[i]=(uint16_t)(u>>16); }
        uint8_t ex[BLK_ELEMS]; for(int i=0;i<BLK_ELEMS;i++) ex[i]=(uint8_t)((w[i]>>7)&0xFF);
        uint32_t h[256]={0}; for(int i=0;i<BLK_ELEMS;i++) h[ex[i]]++;
        uint8_t lut16[16]={0}; __m256i vl[15];
        for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(h[s]>h[b]) b=s; lut16[k]=(uint8_t)b; h[b]=0; vl[k]=_mm256_set1_epi8((char)b); }
        uint8_t *c=malloc(BLK_ELEMS*8);
        size_t bsz=encode_v7_block_avx2(w,c,lut16,vl);
        double t0=now_sec();
        for(size_t b=0;b<nb;b++) encode_v7_block_avx2(w,c,lut16,vl);
        double t1=now_sec();
        for(size_t b=0;b<nb;b++) decode_v7_block_avx2(c,wr);
        double t2=now_sec();
        printf("v7 32MiB: enc %.2f GB/s dec %.2f GB/s (block=%.2f%%)\n",
               nb*(BLK_ELEMS*2.0)/1e9/(t1-t0), nb*(BLK_ELEMS*2.0)/1e9/(t2-t1), 100.0*bsz/(2.0*BLK_ELEMS));
        free(w);free(wr);free(c);
    }
    {   // fused GEMV v7, 8192x8192-equivalent: 512 blocks of 16384 with cols=2048
        uint32_t cols=2048, rows=8; size_t nb=512;
        uint16_t *w=malloc(BLK_ELEMS*2);
        for(int i=0;i<BLK_ELEMS;i++){ double g=((int)(rnd32()%1000)-500)/25000.0; float f=(float)g; uint32_t u; memcpy(&u,&f,4); w[i]=(uint16_t)(u>>16); }
        uint8_t ex[BLK_ELEMS]; for(int i=0;i<BLK_ELEMS;i++) ex[i]=(uint8_t)((w[i]>>7)&0xFF);
        uint32_t h[256]={0}; for(int i=0;i<BLK_ELEMS;i++) h[ex[i]]++;
        uint8_t lut16[16]={0}; __m256i vl[15];
        for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(h[s]>h[b]) b=s; lut16[k]=(uint8_t)b; h[b]=0; vl[k]=_mm256_set1_epi8((char)b); }
        uint8_t *c=malloc(BLK_ELEMS*8); encode_v7_block_avx2(w,c,lut16,vl);
        float *x=malloc(cols*4), *y=malloc(rows*4);
        for(uint32_t i=0;i<cols;i++) x[i]=0.001f*(float)i;
        double t0=now_sec();
        for(size_t b=0;b<nb;b++) fused_gemv_v7_block(c,x,cols,y);
        double t1=now_sec();
        printf("gemv-v7: %.2f GB/s (compressed weights, 16384x%d per block, %zu blocks)\n",
               nb*(BLK_ELEMS*2.0)/1e9/(t1-t0), (int)cols, nb);
        free(w);free(c);free(x);free(y);
    }

    printf("\nRESULT: %d FAILURE(S)\n", fails);
    return fails ? 1 : 0;
}
