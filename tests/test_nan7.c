#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main
int main(void){
    for(int k=0;k<4;k++){
        size_t n=12000; float *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<n;i++) d[i]=1.5f*(float)sin(i*0.02f)+0.01f*(float)(i%7);
        uint32_t A=0x7fa12345u,B=0x7f86ead9u,C=0x7fc0beefu,D=0x7fdead01u;
        memcpy(&d[3000],&A,4);                       // inside fit window [2,8192): NaN coefficients
        if(k>=1) memcpy(&d[9000],&B,4);
        if(k>=2) memcpy(&d[9001],&C,4);
        if(k>=3) memcpy(&d[9002],&D,4);
        uint8_t *c=malloc(n*6+65536); uint8_t mode=0;
        size_t cs=xeno_compress_auto((uint8_t*)d,n*4,c,&mode);
        xeno_decompress_auto(c,cs,(uint8_t*)r);
        int bad=0; size_t first=n; for(size_t i=0;i<n;i++) if(memcmp(&d[i],&r[i],4)){ if(first==n) first=i; bad++; }
        printf("NaN-A@3000, %d distinct NaN(s)@9000: mode %u, ratio %.1f%%, %d wrong (first %zu) %s\n",
               k,mode,100.0*cs/(n*4.0),bad,first,bad?"DATA CORRUPTION":"ok");
        free(d);free(r);free(c);
    }
    return 0;
}
