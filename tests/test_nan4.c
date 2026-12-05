#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main
static uint64_t st=7; static uint32_t rnd(void){st^=st<<13;st^=st>>7;st^=st<<17;return (uint32_t)st;}
int main(void){
    for(int k=0;k<3;k++){
        size_t n=12000; float *d=malloc(n*4), *r=malloc(n*4);
        for(size_t i=0;i<512;i++) d[i]=1.5f*(float)sin(i*0.02f);       // clean probe window
        for(size_t i=512;i<n;i++){ uint32_t u=rnd(); memcpy(&d[i],&u,4); } // arbitrary payload
        uint8_t *c=malloc(n*6+65536); uint8_t mode=0;
        size_t cs=xeno_compress_auto((uint8_t*)d,n*4,c,&mode);
        xeno_decompress_auto(c,cs,(uint8_t*)r);
        int bad=0; for(size_t i=0;i<n;i++) if(memcmp(&d[i],&r[i],4)) bad++;
        printf("clean probe + random float bits -> auto mode %u, ratio %.1f%%, %d/%zu wrong floats  %s\n",
               mode,100.0*cs/(n*4.0),bad,n,bad?"DATA CORRUPTION":"ok");
        free(d);free(r);free(c);
    }
    return 0;
}
