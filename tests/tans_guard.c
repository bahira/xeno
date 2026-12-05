#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main
#include <windows.h>

int main(void){
    size_t n=4096; float *d=malloc(n*4), *r=malloc(n*4);
    for(size_t i=0;i<n;i++) d[i]=1.5f*(float)sin(i*0.02);
    uint8_t *c=malloc(n*8), *work=malloc(n*8);
    size_t cs=encode_mode5_f32_ar(d,n,c,work);
    printf("mode5 compressed size = %zu B (decoder will now read it from an exact-size guarded page)\n",cs);
    // place exactly cs bytes flush against a no-access page
    size_t pg=4096, span=((cs+pg-1)/pg)*pg;
    uint8_t *mem=VirtualAlloc(NULL,span+pg,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
    DWORD old; VirtualProtect(mem+span,pg,PAGE_NOACCESS,&old);
    memcpy(mem+span-cs,c,cs);
    fflush(stdout);
    decode_mode5_f32_ar(mem+span-cs,n,r,work);
    printf("decoded without fault; memcmp=%s\n",memcmp(d,r,n*4)==0?"OK":"FAIL");
    return 0;
}
