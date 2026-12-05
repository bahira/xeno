// xeno.c — CLI XENO-2765 : compression sans perte multi-format auto-routée ("XN27")
// Build :
//   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp cli/xeno.c cli/miniz/miniz.c cli/miniz/miniz_tdef.c cli/miniz/miniz_tinfl.c -o bin/xeno -lm
// Usage :
//   xeno c <in> [out]    compresse (auto-detection du meilleur mode)
//   xeno d <in> [out]    decompresse un flux XN27 (header 9 o legacy ou 13 o etendu)
//   xeno t <file>        test aller-retour bit-exact + ratio + debits
//   xeno b <file>        bench : XENO auto vs deflate (miniz niveau 9)
//   xeno i <file>        infos du flux
//   xeno p <u16le> [out] pack BF16 (mode v7 vpshufb, pad a multiple de 16384)
//   xeno u <packed> [out] unpack BF16 v7
#include "../core/xeno_core.h"
#include "miniz/miniz.h"
#include <time.h>

static uint8_t *slurp(const char *p, uint64_t *n) {
    FILE *f = fopen(p, "rb"); if(!f){ fprintf(stderr,"xeno: impossible d'ouvrir %s\n",p); exit(1); }
#ifdef _WIN32
    _fseeki64(f,0,SEEK_END); long long s=_ftelli64(f); _fseeki64(f,0,SEEK_SET);
#else
    fseek(f,0,SEEK_END); long long s=ftell(f); rewind(f);
#endif
    if(s<0){ fprintf(stderr,"xeno: taille illisible %s\n",p); exit(1); }
    uint8_t *b=malloc(s?(size_t)s:1); if(fread(b,1,(size_t)s,f)!=(size_t)s){fprintf(stderr,"xeno: lecture courte\n");exit(1);}
    fclose(f); *n=(uint64_t)s; return b;
}
static void spit(const char *p, const uint8_t *b, uint64_t n) {
    FILE *f=fopen(p,"wb"); if(!f){ fprintf(stderr,"xeno: impossible d'ecrire %s\n",p); exit(1); }
    fwrite(b,1,(size_t)n,f); fclose(f);
}
static const char *mode_name(uint8_t m){
    static const char *n[]={"store","smallalpha","int32-AR","image-RGB","bwt-lzp","float32-AR"};
    return m<6?n[m]:"?";
}
static double now(void){ return xeno_now_sec(); }
static double mbps(uint64_t n,double t){ return t>0?(n/1048576.0)/t:0; }
// sort la taille originale + offset payload d'un flux XN27 (0 si invalide)
static uint64_t xn_orig(const uint8_t *in, uint64_t clen, size_t *hsz){
    if(clen<9||memcmp(in,"XN27",4)) return 0;
    int ext=in[4]&0x80; uint64_t on=0;
    if(ext){ if(clen<13) return 0; memcpy(&on,in+5,8); *hsz=13; }
    else { uint32_t o32; memcpy(&o32,in+5,4); on=o32; *hsz=9; }
    return on;
}
// nom de sortie par defaut de d : monfichier.xn27 -> monfichier, sinon monfichier.out
static void default_dec_name(const char *in, char *out, size_t cap){
    size_t l=strlen(in);
    if(l>5&&!strcmp(in+l-5,".xn27")) snprintf(out,cap,"%.*s",(int)l-5,in);
    else snprintf(out,cap,"%s.out",in);
}

#define V7_RAW_BLK (sizeof(XenoV7Hdr)+XENO_V7_BLK/2+XENO_V7_BLK)      // entete+nibbles+mantisse haute
#define V7_BLK_MAX (V7_RAW_BLK+3UL*XENO_V7_BLK)                        // + exceptions au pire (chaque u16 une exception)

static int cmd_pack(const char *in, const char *outp){
    uint64_t n; uint16_t *w=(uint16_t*)slurp(in,&n);
    uint64_t nw=n/2, nblk=(nw+XENO_V7_BLK-1)/XENO_V7_BLK;
    uint64_t npad=nblk*XENO_V7_BLK;
    uint16_t *wp=calloc((size_t)npad,2); memcpy(wp,w,n);
    uint8_t *comp=malloc((size_t)nblk*V7_BLK_MAX+64); uint64_t *off=malloc((size_t)nblk*8);
    uint32_t cnt[256]={0}; uint64_t samp=nw>262144?262144:nw;
    for(uint64_t i=0;i<samp;i++) cnt[(wp[i]>>7)&0xFF]++;
    uint8_t lut[16]={0}; __m256i vl[15];
    for(int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=_mm256_set1_epi8((char)b); cnt[b]=0; }
    double t0=now(); uint64_t tot=0;
    for(uint64_t bI=0;bI<nblk;bI++){ off[bI]=tot; tot+=xeno_v7_enc_blk(wp+bI*XENO_V7_BLK,comp+tot,lut,vl); }
    double t1=now();
    FILE *f=fopen(outp,"wb"); if(!f){ fprintf(stderr,"xeno: impossible d'ecrire %s\n",outp); return 1; }
    fwrite("XV7!",1,4,f); uint32_t ver=1; fwrite(&ver,4,1,f); fwrite(&nw,8,1,f); fwrite(&nblk,4,1,f); fwrite(off,8,(size_t)nblk,f);
    fwrite(comp,1,(size_t)tot,f); fclose(f);
    printf("%s : %.2f MiB BF16 -> %.2f MiB (%.2f%%) v7, enc %.2f GB/s -> %s\n",
           in,nw*2/1048576.0,tot/1048576.0,100.0*tot/(nw*2),(nw*2/1e9)/(t1-t0),outp);
    free(w); free(comp); free(off); return 0;
}
static int cmd_unpack(const char *in, const char *outp){
    uint64_t fsz; uint8_t *b=slurp(in,&fsz);
    if(fsz<20||memcmp(b,"XV7!",4)){ fprintf(stderr,"xeno: %s n'est pas un flux BF16 v7\n",in); return 1; }
    uint32_t ver,nblk; uint64_t nw; memcpy(&ver,b+4,4); memcpy(&nw,b+8,8); memcpy(&nblk,b+16,4);
    if(ver!=1){ fprintf(stderr,"xeno: version v7 inconnue %u\n",ver); return 1; }
    const uint64_t *off=(const uint64_t*)(b+20); const uint8_t *blocks=b+20+(size_t)nblk*8;
    uint16_t *out=calloc((size_t)((nw+XENO_V7_BLK-1)/XENO_V7_BLK)*XENO_V7_BLK,2);
    double t0=now();
    if(nblk<256){
        for(long long bl=0;bl<(long long)nblk;bl++) xeno_v7_dec_blk(blocks+off[bl],out+(size_t)bl*XENO_V7_BLK); // OMP launch cost > gain on small files
    } else {
        #pragma omp parallel for schedule(static)
        for(long long bl=0;bl<(long long)nblk;bl++) xeno_v7_dec_blk(blocks+off[bl],out+(size_t)bl*XENO_V7_BLK);
    }
    double t1=now();
    spit(outp,(uint8_t*)out,nw*2);
    printf("%s : %.2f MiB BF16 v7 -> %.2f MiB, dec %.2f GB/s -> %s\n",in,fsz/1048576.0,nw*2/1048576.0,(nw*2/1e9)/(t1-t0),outp);
    free(b); free(out); return 0;
}

int main(int argc,char **argv){
    if(argc<3){ fprintf(stderr,
        "xeno \xe2\x80\x94 compression sans perte XENO-2765 (auto-routeur entropique, bit-exact)\n"
        "  xeno c <in> [out]     compresser\n"
        "  xeno d <in> [out]     decompresser (restaure le nom sans .xn27)\n"
        "  xeno t <file>         test aller-retour bit-exact, n'ecrit rien\n"
        "  xeno b <file>         bench vs deflate (miniz -9)\n"
        "  xeno i <file>         infos de flux\n"
        "  xeno p <u16le> [out]  pack BF16 v7 (pad 16384)\n"
        "  xeno u <packed> [out] unpack BF16 v7\n"); return 1; }
    char cmd=argv[1][0]; uint64_t n; uint8_t *in=slurp(argv[2],&n);

    if(cmd=='c'||cmd=='t'){
        uint8_t *comp=malloc((size_t)n*2+65536); uint8_t mode=0;
        double t0=now(); size_t cs=xeno_compress_auto(in,(size_t)n,comp,&mode); double t1=now();
        char def[520]; snprintf(def,sizeof def,"%s.xn27",argv[2]); const char *outp=argc>3?argv[3]:def;
        if(cmd=='c'){ spit(outp,comp,cs);
            printf("%s : %llu -> %llu o (%.2f%%) mode %u (%s) enc %.1f MiB/s -> %s\n",
                   argv[2],(unsigned long long)n,(unsigned long long)cs,100.0*cs/n,mode,mode_name(mode),mbps(n,t1-t0),outp); }
        uint8_t *rec=malloc((size_t)n+64); double t2=now(); xeno_decompress_auto(comp,cs,rec); double t3=now();
        int ok=n==0||memcmp(in,rec,(size_t)n)==0;
        printf("aller-retour : %s | dec %.1f MiB/s | ratio %.2fx\n", ok?"OK bit-exact":"FAIL",mbps(n,t3-t2),(double)n/cs);
        if(!ok) return 2;
    } else if(cmd=='b'){
        uint8_t *comp=malloc((size_t)n*2+65536); uint8_t mode=0; double te=1e9,td=1e9; size_t cs=0;
        uint8_t *rec=malloc((size_t)n+64);
        for(int r=0;r<3;r++){ double t0=now(); cs=xeno_compress_auto(in,(size_t)n,comp,&mode); double t1=now(); if(t1-t0<te)te=t1-t0; }
        for(int r=0;r<3;r++){ double t2=now(); xeno_decompress_auto(comp,cs,rec); double t3=now(); if(t3-t2<td)td=t3-t2; }
        int ok=memcmp(in,rec,(size_t)n)==0;
        mz_ulong cn=mz_compressBound((mz_ulong)n); uint8_t *cz=malloc((size_t)cn+64); mz_ulong csz=cn;
        double ze=1e9,zd=1e9;
        for(int r=0;r<3;r++){ double t0=now(); mz_ulong l=cn; int rc=mz_compress2(cz,&l,(const unsigned char*)in,(mz_ulong)n,9); double t1=now();
            if(rc!=MZ_OK){ fprintf(stderr,"xeno: miniz compress KO\n"); return 1; } csz=l; if(t1-t0<ze)ze=t1-t0;
            unsigned char *rb=malloc((size_t)n+64); mz_ulong rl=n; double t2=now(); mz_uncompress(rb,&rl,cz,csz); double t3=now(); if(t3-t2<zd)zd=t3-t2;
            if(rl!=n||memcmp(rb,in,(size_t)n)){ fprintf(stderr,"xeno: miniz roundtrip KO\n"); return 1; } free(rb); }
        printf("%s : %llu o\n  XENO   : %llu o (%.2f%%) mode %u (%s)  enc %.1f MiB/s dec %.1f MiB/s  [%s]\n",
               argv[2],(unsigned long long)n,(unsigned long long)cs,100.0*cs/n,mode,mode_name(mode),mbps(n,te),mbps(n,td),ok?"bit-exact":"FAIL");
        printf("  miniz9 : %lu o (%.2f%%)  enc %.1f MiB/s dec %.1f MiB/s\n  ratio XENO/miniz : %.2fx\n",
               (unsigned long)csz,100.0*csz/n,mbps(n,ze),mbps(n,zd),(double)csz/cs);
        free(comp); free(rec); free(cz);
    } else if(cmd=='d'){
        size_t hs; uint64_t on=xn_orig(in,n,&hs);
        if(!on){ fprintf(stderr,"xeno: %s n'est pas un flux XN27\n",argv[2]); return 1; }
        uint8_t *out=malloc((size_t)on+64); xeno_decompress_auto(in,(size_t)n,out);
        char def[520]; default_dec_name(argv[2],def,sizeof def); const char *outp=argc>3?argv[3]:def;
        spit(outp,out,on);
        printf("%s : %llu -> %llu o (mode %u, %s) -> %s\n",argv[2],(unsigned long long)n,(unsigned long long)on,in[4]&0x7F,mode_name(in[4]&0x7F),outp);
    } else if(cmd=='i'){
        size_t hs; uint64_t on=xn_orig(in,n,&hs);
        if(!on){ fprintf(stderr,"xeno: pas un flux XN27\n"); return 1; }
        printf("flux XN27 : %llu o compresse, %llu o original (%.2f%%), mode %u (%s), header %s\n",
               (unsigned long long)n,(unsigned long long)on,100.0*n/on,in[4]&0x7F,mode_name(in[4]&0x7F),(in[4]&0x80)?"etendu u64":"legacy u32");
    } else if(cmd=='p') return cmd_pack(argv[2],argc>3?argv[3]:"out.xv7");
    else if(cmd=='u') return cmd_unpack(argv[2],argc>3?argv[3]:"out.u16");
    else { fprintf(stderr,"commande inconnue '%s'\n",argv[1]); return 1; }
    return 0;
}
