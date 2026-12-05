#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main
static uint64_t st=99;
static uint32_t rnd(void){ st^=st<<13; st^=st>>7; st^=st<<17; return (uint32_t)st; }

typedef struct { uint8_t lut16[16]; __m256i vl[15]; } Lut;

static void make_lut(Lut *L){
    // realistic BF16 exponent histogram for N(0,0.02): derive from a sample
    uint32_t h[256]={0}; static int init=0;
    for(int i=0;i<16384;i++){ double g=((int)(rnd()%2000)-1000)/50000.0; float f=(float)g; uint32_t u; memcpy(&u,&f,4); h[(u>>16)>>7]++; }
    for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(h[s]>h[b]) b=s; L->lut16[k]=(uint8_t)b; h[b]=0; }
    L->lut16[15]=0;
    for(int k=0;k<15;k++) L->vl[k]=_mm256_set1_epi8((char)L->lut16[k]);
}

static void bench(size_t bytes, const char *tag){
    size_t nblk = bytes/(BLK_ELEMS*2);
    uint16_t *w=malloc(bytes), *wr=malloc(bytes);
    for(size_t i=0;i<bytes/2;i++){ double g=((int)(rnd()%2000)-1000)/50000.0; float f=(float)g; uint32_t u; memcpy(&u,&f,4); w[i]=(uint16_t)(u>>16); }
    Lut L; make_lut(&L);
    size_t cbuf=(size_t)BLK_ELEMS*6+ (size_t)nblk*(28+BLK_ELEMS/2+BLK_ELEMS+64);
    uint8_t *c=malloc(cbuf); size_t *off=malloc(nblk*sizeof(size_t));
    double t0=now_sec();
    size_t pos=0;
    for(size_t b=0;b<nblk;b++){ off[b]=pos; pos+=encode_v7_block_avx2(w+b*BLK_ELEMS,c+pos,L.lut16,L.vl); }
    double t1=now_sec();
    for(size_t b=0;b<nblk;b++) decode_v7_block_avx2(c+off[b],wr+b*BLK_ELEMS);
    double t2=now_sec();
    int ok=memcmp(w,wr,bytes)==0;
    printf("v7 %-6s enc %6.2f GB/s  dec %6.2f GB/s  ratio %5.2f%%  %s\n",
           tag, bytes/1e9/(t1-t0), bytes/1e9/(t2-t1), 100.0*pos/bytes, ok?"OK":"FAIL");
    free(w);free(wr);free(c);free(off);
}

int main(void){
    bench(2u<<20,"2MiB"); bench(8u<<20,"8MiB"); bench(32u<<20,"32MiB");

    // GEMV 8192 x 8192 BF16 = 128 MiB, cols=8192 -> 2 rows per 16384-elem block
    uint32_t cols=8192, rows=2; size_t nblk=(8192ull*8192ull)/BLK_ELEMS;
    uint16_t *w=malloc((size_t)nblk*BLK_ELEMS*2);
    for(size_t i=0;i<(size_t)nblk*BLK_ELEMS;i++){ double g=((int)(rnd()%2000)-1000)/50000.0; float f=(float)g; uint32_t u; memcpy(&u,&f,4); w[i]=(uint16_t)(u>>16); }
    Lut L; make_lut(&L);
    size_t cbuf=(size_t)nblk*(28+BLK_ELEMS/2+BLK_ELEMS+64)+4096;
    uint8_t *c=malloc(cbuf); size_t *off=malloc(nblk*sizeof(size_t));
    size_t pos=0; for(size_t b=0;b<nblk;b++){ off[b]=pos; pos+=encode_v7_block_avx2(w+b*BLK_ELEMS,c+pos,L.lut16,L.vl); }
    float *x=malloc(cols*4), *y=malloc(rows*4); for(uint32_t i=0;i<cols;i++) x[i]=0.001f*(float)(i%17);
    double t0=now_sec();
    for(size_t b=0;b<nblk;b++) fused_gemv_v7_block(c+off[b],x,cols,y);
    double t1=now_sec();
    printf("gemv 8192x8192 (128MiB): %.2f GB/s compressed-weight traffic  (%.1f ms)\n",
           (double)(nblk*BLK_ELEMS*2)/1e9/(t1-t0),(t1-t0)*1e3);
    free(w);free(c);free(off);free(x);free(y);
    return 0;
}
