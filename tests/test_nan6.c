#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main
int main(void){
    for(int k=0;k<3;k++){
        size_t n=12000; float *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<n;i++) d[i]=1.5f*(float)sin(i*0.02f)+0.01f*(float)(i%7);
        d[500]=NAN;                                  // poisons the regression window -> NaN coefficients
        uint32_t pay=0x7f86ead9u;
        if(k>=1) memcpy(&d[9000],&pay,4);             // non-canonical NaN in the data
        if(k>=2) memcpy(&d[9001],&pay,4);
        uint8_t *c=malloc(n*6+65536); uint8_t mode=0;
        size_t cs=xeno_compress_auto((uint8_t*)d,n*4,c,&mode);
        xeno_decompress_auto(c,cs,(uint8_t*)r);
        int bad=0; size_t first=n; for(size_t i=0;i<n;i++) if(memcmp(&d[i],&r[i],4)){ if(first==n) first=i; bad++; }
        printf("NaN@500 + %d payload NaN(s)@9000: mode %u, ratio %.1f%%, %d wrong (first %zu)  %s\n",
               k,mode,100.0*cs/(n*4.0),bad,first,bad?"DATA CORRUPTION":"ok");
        free(d);free(r);free(c);
    }
    return 0;
}
