#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main

int main(void){
    for(int variant=0; variant<4; variant++){
        size_t n=4096; float *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<n;i++) d[i]=1.5f*(float)sin(i*0.02f);
        if(variant==0) d[100]=NAN;
        if(variant==1) d[100]=INFINITY;
        if(variant==2) d[100]=-INFINITY;
        if(variant==3) d[100]=-0.0f;
        uint8_t *c=malloc(n*6+65536); uint8_t mode=0;
        size_t cs=xeno_compress_auto((uint8_t*)d,n*4,c,&mode);
        xeno_decompress_auto(c,cs,(uint8_t*)r);
        int bad=0; for(size_t i=0;i<n;i++) if(memcmp(&d[i],&r[i],4)) bad++;
        printf("trajectory + %-9s -> auto mode %u, ratio %.1f%%, %d/%zu wrong floats  %s\n",
               variant==0?"NaN":variant==1?"+Inf":variant==2?"-Inf":"-0.0",
               mode,100.0*cs/(n*4.0),bad,n, bad?"DATA CORRUPTION":"ok");
        free(d);free(r);free(c);
    }
    // and no-NaN control
    { size_t n=4096; float *d=malloc(n*4), *r=malloc(n*4);
      for(size_t i=0;i<n;i++) d[i]=1.5f*(float)sin(i*0.02f);
      uint8_t *c=malloc(n*6+65536); uint8_t mode=0;
      size_t cs=xeno_compress_auto((uint8_t*)d,n*4,c,&mode);
      xeno_decompress_auto(c,cs,(uint8_t*)r);
      printf("trajectory clean            -> auto mode %u, ratio %.1f%%, memcmp=%s\n",
             mode,100.0*cs/(n*4.0),memcmp(d,r,n*4)==0?"OK":"FAIL");
      free(d);free(r);free(c); }
    return 0;
}
