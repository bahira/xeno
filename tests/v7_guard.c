#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main
#include <windows.h>

int main(void){
    uint16_t *w=malloc(BLK_ELEMS*2), *wr=malloc(BLK_ELEMS*2);
    // 256 distinct exponents -> ~96% exceptions
    for(int i=0;i<BLK_ELEMS;i++) w[i]=(uint16_t)((i&0xFF)<<7);
    uint8_t lut16[16]={0}; __m256i vl[15];
    for(int k=0;k<15;k++){ lut16[k]=(uint8_t)k; vl[k]=_mm256_set1_epi8((char)k); }

    // 1) does the format itself round-trip with enough room?
    uint8_t *big=malloc(BLK_ELEMS*10);
    size_t bsz=encode_v7_block_avx2(w,big,lut16,vl);
    decode_v7_block_avx2(big,wr);
    printf("with 160KB buffer: %zu B, memcmp=%s\n", bsz, memcmp(w,wr,BLK_ELEMS*2)==0?"OK":"FAIL");
    free(wr); wr=malloc(BLK_ELEMS*2); memset(wr,0,BLK_ELEMS*2);

    // 2) the buffer size the shipped self-test uses: 33,792 B, guarded
    size_t cap=BLK_ELEMS*2+1024;
    uint8_t *mem=VirtualAlloc(NULL,cap+4096,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
    DWORD old; VirtualProtect(mem+cap,4096,PAGE_NOACCESS,&old);
    printf("writing a 15,424-exception block into the shipped %zu B buffer ...\n",cap);
    fflush(stdout);
    encode_v7_block_avx2(w,mem,lut16,vl);   // <= expected to die here
    printf("survived (unexpected)\n");
    return 0;
}
