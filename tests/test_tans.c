#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main

static uint64_t st=1234567891234567ULL;
static uint32_t rnd(void){ st^=st<<13; st^=st>>7; st^=st<<17; return (uint32_t)st; }

static void tans_rt(const char *tag, uint8_t *d, size_t n){
    uint8_t *c=malloc(n*2+4096), *scr=malloc(n*2+4096), *r=malloc(n);
    size_t cs=tans10_compress(d,n,c,scr);
    tans10_decompress(c,n,r);
    int ok=memcmp(d,r,n)==0;
    printf("%-34s n=%zu clen=%zu %s\n",tag,n,cs,ok?"OK":"FAIL");
    if(!ok){
        int df=0; for(size_t i=0;i<n;i++) if(d[i]!=r[i]){ if(df<8) printf("   i=%zu %02x->%02x\n",i,d[i],r[i]); df++; }
        printf("   diffs=%d\n",df);
    }
    free(c);free(scr);free(r);
}

int main(void){
    for(size_t n=512;n<=65536;n*=2){
        uint8_t *d=malloc(n); for(size_t i=0;i<n;i++) d[i]=(uint8_t)rnd();
        tans_rt("uniform random", d, n); free(d);
    }
    { size_t n=4096; uint8_t *d=malloc(n); for(size_t i=0;i<n;i++) d[i]=(uint8_t)(i&0xFF); tans_rt("0..255 cycle",d,n); free(d); }
    { size_t n=4096; uint8_t *d=malloc(n); for(size_t i=0;i<n;i++) d[i]=(uint8_t)(rnd()&1); tans_rt("binary 0/1",d,n); free(d); }
    { size_t n=4096; uint8_t *d=malloc(n); memset(d,7,n); tans_rt("constant",d,n); free(d); }
    { size_t n=4096; uint8_t *d=malloc(n); for(size_t i=0;i<n;i++) d[i]=(uint8_t)(rnd()%3); tans_rt("ternary",d,n); free(d); }
    { size_t n=4096; uint8_t *d=malloc(n); for(size_t i=0;i<n;i++) d[i]=(uint8_t)(rnd()%200); tans_rt("200 symbols",d,n); free(d); }
    return 0;
}
