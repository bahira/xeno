#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main
int main(void){
    for(int v=0; v<3; v++){
        size_t n=12000; float *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<n;i++) d[i]=1.5f*(float)sin(i*0.02f)+0.01f*(float)(i%7);
        uint32_t pay = v==0?0x7f86ead9u : (v==1?0x7fa12345u : 0xffffffffu);
        size_t at = v==2?2000:6000;
        memcpy(&d[at],&pay,4);
        uint8_t *c=malloc(n*6+65536); uint8_t mode=0;
        size_t cs=xeno_compress_auto((uint8_t*)d,n*4,c,&mode);
        xeno_decompress_auto(c,cs,(uint8_t*)r);
        int bad=0; for(size_t i=0;i<n;i++) if(memcmp(&d[i],&r[i],4)) bad++;
        printf("non-canonical NaN %08x at %zu -> mode %u, ratio %.1f%%, %d/%zu wrong  %s\n",
               pay,at,mode,100.0*cs/(n*4.0),bad,n,bad?"DATA CORRUPTION":"ok");
        free(d);free(r);free(c);
    }
    return 0;
}
