#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main
static uint64_t st=7; static uint32_t rnd(void){st^=st<<13;st^=st>>7;st^=st<<17;return (uint32_t)st;}
int main(void){
    size_t n=12000; float *d=malloc(n*4);
    for(size_t i=0;i<512;i++) d[i]=1.5f*(float)sin(i*0.02f);
    for(size_t i=512;i<n;i++){ uint32_t u=rnd(); memcpy(&d[i],&u,4); }
    size_t n4=n, probe=512;
    const float *xf=d; const int32_t *xi=(const int32_t*)d;
    double f_ok=0,f_sm=0,i_sm=0;
    for(size_t i=1;i<probe;i++){
        float v0=xf[i-1],v1=xf[i];
        if(isfinite(v0)&&isfinite(v1)&&fabsf(v1)>1e-12f&&fabsf(v1)<1e12f) f_ok++;
        f_sm+=fabsf(v1-v0); i_sm+=fabs((double)xi[i]-(double)xi[i-1]);
    }
    printf("f_ok=%.0f/511 (need>%.1f)  f_sm=%.3g (need<%.3g)  i_sm=%.3g (need>%.3g)\n",
           f_ok,0.9*(probe-1),f_sm,1e6*probe,i_sm,1e5*probe);
    uint8_t *c=malloc(n*8), *work=malloc(n*8);
    size_t s5=encode_mode5_f32_ar(d,n4,c,work); printf("mode5 size=%zu\n",s5);
    size_t s2=encode_mode2_i32_ar((const int32_t*)d,n4,c,work); printf("mode2 size=%zu\n",s2);
    return 0;
}
