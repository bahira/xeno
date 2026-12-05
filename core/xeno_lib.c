// xeno_lib.c — démo/test xeno_cross.h (Windows + Linux), build voir en-tête du header
#include "xeno_cross.h"
int main(void) {
    const size_t NW = 16ULL * 1024 * 1024; // 32 MiB
    uint16_t *orig=xeno_alloc(64, NW*2), *rec=xeno_alloc(64, NW*2);
    for(size_t i=0;i<NW;i++) orig[i]=(uint16_t)(((118+(i%14))<<7)|(i&0x7F));
    size_t nblk=NW/XENO_V7_BLK; uint8_t *comp=xeno_alloc(64, NW*2+4096*nblk); size_t *offs=malloc(nblk*sizeof(size_t));
    double t0=xeno_now_sec(); size_t csz=xeno_compress_bf16(orig, NW, comp, offs); double t1=xeno_now_sec();
    xeno_decompress_bf16(comp, offs, NW, rec);
    double t2=xeno_now_sec(); xeno_decompress_bf16(comp, offs, NW, rec); double t3=xeno_now_sec();
    printf("Windows/Linux ASM: %.2f MiB -> %.2f MiB | Enc=%.2f GB/s | Dec=%.2f GB/s | memcmp=%s\n",
           NW*2/1048576.0, csz/1048576.0, (NW*2.0/1e9)/(t1-t0), (NW*2.0/1e9)/(t3-t2), memcmp(orig,rec,NW*2)==0?"OK":"FAIL");
    xeno_free(orig); xeno_free(rec); xeno_free(comp); free(offs); return 0;
}
