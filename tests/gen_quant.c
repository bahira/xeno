// gen_quant.c — streams synthétiques fidèles aux formats GGUF pour benchmarker
// XENO sur de vrais layouts de poids gaussiens (vérification de ratio, bit-exact).
//
//   gcc -O2 tests/gen_quant.c -o gen_quant -lm
//   ./gen_quant f32|f16|q8_0|q4_k|kvf16 <out.bin>
//
// NB (honnêteté) : le packing des échelles 6-bit de Q4_K est simplifié (LSB-first),
// la TAILLE de bloc (144 o / 256 poids = 4,5 b/p) est exacte — l'entropie des
// nibbles, ce qui compte pour le ratio, est représentative.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t st = 77;
static uint32_t rnd(void){ st^=st<<13; st^=st>>17; st^=st<<5; return st; }
static float grn(void){ float u=(rnd()+1.0f)/4294967296.0f, v=(rnd()+1.0f)/4294967296.0f; return sqrtf(-2.0f*logf(u))*cosf(6.2831853f*v); }

static uint16_t f2h(float x){ // f32 -> f16 (RNE, branche sous-normale simple)
    uint32_t u; memcpy(&u,&x,4);
    uint32_t s=u&0x80000000u, e=(u>>23)&0xFFu, m=u&0x7FFFFFu;
    uint16_t h;
    if(e==0xFF) h=(uint16_t)(0x7C00u|(m?1u:0u));
    else { int E=(int)e-127;
        if(E>15) h=0x7C00u;
        else if(E>=-14){ uint32_t mm=m>>13; if(m&0x1000) mm++; h=(uint16_t)(((E+15)&0x1F)<<10|mm); }
        else if(E>=-24){ int sh=14+E; h=(uint16_t)((m|0x800000u)>>sh); }
        else h=0;
    }
    return (uint16_t)((uint16_t)(s>>16)|h);
}

int main(int argc, char **argv){
    if(argc<3){ fprintf(stderr,"usage: %s f32|f16|q8_0|q4_k|kvf16 <out.bin> [mots]\n",argv[0]); return 1; }
    const char *fmt=argv[1];
    long nwords = argc>3 ? atol(argv[3]) : 3*1024*1024; // ~12 MiB en f32
    FILE *f=fopen(argv[2],"wb"); if(!f){ perror("open"); return 1; }

    if(!strcmp(fmt,"f32")){ for(long i=0;i<nwords;i++){ float x=grn()*0.02f; fwrite(&x,4,1,f);} }
    else if(!strcmp(fmt,"f16")){ for(long i=0;i<nwords;i++){ uint16_t h=f2h(grn()*0.02f); fwrite(&h,2,1,f);} }
    else if(!strcmp(fmt,"q8_0")){ // blocs 32 : fp16 d + 32 int8 = 34 o
        while(nwords>0){ int nb=nwords<32?(int)nwords:32; float w[32], am=0;
            for(int i=0;i<nb;i++){ w[i]=grn()*0.02f; if(fabsf(w[i])>am) am=fabsf(w[i]); }
            float d=nb==32?am/127.0f:1e-9f; uint16_t dh=f2h(d); fwrite(&dh,2,1,f);
            for(int i=0;i<32;i++){ int8_t q=i<nb?(int8_t)lrintf(w[i]/d):0; fwrite(&q,1,1,f);} nwords-=nb; } }
    else if(!strcmp(fmt,"q4_k")){ // blocs 256 : fp16 d + fp16 dmin + scales[12] + qs[128] = 144 o
        while(nwords>0){ uint8_t blk[144]={0}; float w[256]; const float d=0.0009f, dmin=0.0004f;
            for(int i=0;i<256;i++) w[i]=grn()*0.02f;
            uint16_t dh=f2h(d), dm=f2h(dmin); memcpy(blk,&dh,2); memcpy(blk+2,&dm,2);
            uint8_t scv[8], mnv[8];
            for(int j=0;j<8;j++){ scv[j]=(uint8_t)(32+rnd()%32); mnv[j]=0; } // min=0 : poids centrés
            for(int j=0;j<8;j++){ // 8 échelles 6-bit LSB-first : mn sur bits [0..48), sc sur bits [48..96)
                int bit=6*j;       blk[4+(bit>>3)]  |= (uint8_t)(mnv[j]<<(bit&7));  if((bit&7)+6>8)  blk[4+(bit>>3)+1]  |= (uint8_t)(mnv[j]>>(8-(bit&7)));
                int bit2=48+6*j;   blk[4+(bit2>>3)] |= (uint8_t)(scv[j]<<(bit2&7)); if((bit2&7)+6>8) blk[4+(bit2>>3)+1] |= (uint8_t)(scv[j]>>(8-(bit2&7)));
            }
            for(int i=0;i<256;i++){ int j=i/32; float ds=d*(float)scv[j]/63.0f;
                int v=(int)lrintf(w[i]/ds); if(v<0)v=0; if(v>15)v=15;
                uint8_t nib=(uint8_t)(v&15); if(i&1) blk[16+i/2]|=(uint8_t)(nib<<4); else blk[16+i/2]=nib; }
            fwrite(blk,1,144,f); nwords-=256; } }
    else if(!strcmp(fmt,"kvf16")){ // KV-cache-like : marche aléatoire lissée (f16)
        float cur=0;
        for(long i=0;i<nwords;i++){ cur=cur*0.97f+grn()*0.004f; uint16_t h=f2h(cur); fwrite(&h,2,1,f);} }
    else { fprintf(stderr,"format inconnu %s\n",fmt); fclose(f); return 1; }
    fclose(f); return 0;
}
