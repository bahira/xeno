#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main

int main(void){
    // NaN beyond the router's 512-sample probe window: router sees a clean float trajectory
    for(int pos=0; pos<3; pos++){
        size_t n=12000; float *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<n;i++) d[i]=1.5f*(float)sin(i*0.02f)+0.01f*(float)(i%7);
        size_t at = pos==0?6000:(pos==1?3000:9000);
        d[at]=NAN;
        uint8_t *c=malloc(n*6+65536); uint8_t mode=0;
        size_t cs=xeno_compress_auto((uint8_t*)d,n*4,c,&mode);
        xeno_decompress_auto(c,cs,(uint8_t*)r);
        int bad=0; for(size_t i=0;i<n;i++) if(memcmp(&d[i],&r[i],4)) bad++;
        printf("trajectory, NaN at %zu (probe=512) -> auto mode %u, ratio %.1f%%, %d/%zu wrong  %s\n",
               at,mode,100.0*cs/(n*4.0),bad,n,bad?"DATA CORRUPTION":"ok");
        free(d);free(r);free(c);
    }
    return 0;
}
