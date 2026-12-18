// xeno.c — CLI XENO-2765 : compression sans perte multi-format auto-routée ("XN27")
// Build :
//   gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp cli/xeno.c cli/xeno_bf16.c cli/miniz/miniz.c cli/miniz/miniz_tdef.c cli/miniz/miniz_tinfl.c -o bin/xeno -lm
// Usage :
//   xeno c <in> [out]    compresse (auto-detection du meilleur mode)
//   xeno d <in> [out]    decompresse un flux XN27 (header 9 o legacy ou 13 o etendu)
//   xeno t <file>        test aller-retour bit-exact + ratio + debits
//   xeno b <file>        bench : XENO auto vs deflate (miniz niveau 9)
//   xeno i <file>        infos du flux
//   xeno p <u16le> [out] pack BF16 (routeur par bloc v7/v7e/raw, pad 16384)
//   xeno u <packed> [out] unpack BF16 (v1 = v7 fixe, v2 = routeur par bloc)
//   xeno r <u16le>       route BF16 via le routeur Unified-4K (issue #12) :
//                        encode + decode + verification bit-exact, n'ecrit rien
#include "../core/xeno_core.h"
#include "../usecases/part3/external/unified4k_router.h"
#include "miniz/miniz.h"
#include "xeno_io.h"
#include <time.h>

int xeno_bf16_pack(const char *in, const char *outp);
int xeno_bf16_unpack(const char *in, const char *outp);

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
// Long aliases for the one-letter commands (Top 25 #15: one entrypoint).
static char cmd_letter(const char *s){
    static const struct { const char *word; char cmd; } alias[] = {
        {"compress",'c'}, {"decompress",'d'}, {"test",'t'}, {"bench",'b'},
        {"info",'i'}, {"pack",'p'}, {"unpack",'u'}, {"route",'r'},
    };
    if(!s[1]) return s[0];
    for(size_t i=0;i<sizeof alias/sizeof alias[0];i++) if(!strcmp(s,alias[i].word)) return alias[i].cmd;
    return 0;
}

static int usage(void){
    fprintf(stderr,
        "xeno \xe2\x80\x94 compression sans perte XENO-2765 (auto-routeur entropique, bit-exact)\n"
        "  xeno c <in> [out]     compresser\n"
        "  xeno d <in> [out]     decompresser (restaure le nom sans .xn27)\n"
        "  xeno t <file>         test aller-retour bit-exact, n'ecrit rien\n"
        "  xeno b <file>         bench vs deflate (miniz -9)\n"
        "  xeno i <file>         infos de flux\n"
        "  xeno p <u16le> [out]  pack BF16, routeur par bloc v7/v7e/raw (pad 16384)\n"
        "  xeno u <packed> [out] unpack BF16 (v1 = v7 fixe, v2 = routeur)\n"
        "  xeno r <u16le>        route BF16 via Unified-4K (Top7/v7/v6 par tuile),\n"
        "                        verification bit-exact, n'ecrit rien\n"
        "  aliases longs : compress decompress test bench info pack unpack route\n"
        "  ex. : xeno test README.md   ( == xeno t README.md )\n"
        "  '-' = stdin/stdout : cat f | xeno c - - | xeno d - - > g\n"); return 1; }

int main(int argc,char **argv){
    if(argc>=2 && (!strcmp(argv[1],"--help")||!strcmp(argv[1],"-h")||!strcmp(argv[1],"help"))){ usage(); return 0; }
    // Pointer subcommands (Top 25 #15): the VFS and the showcase live outside the codec CLI.
    if(argc>=2 && !strcmp(argv[1],"osfs")){
        fprintf(stderr,"XENO-OS - transparent compressed VFS (Linux LD_PRELOAD / Windows IAT)\n"
                       "  source: osfs/  -  https://github.com/bahira/xeno-osfs\n"
                       "  tests:  bash tests/osfs_test.sh ; bash tests/osfs_lazy_test.sh\n");
        return 0;
    }
    if(argc>=2 && !strcmp(argv[1],"showcase")){
        fprintf(stderr,"XENO showcase - every number with its command or its source\n"
                       "  https://bahira.github.io/xeno-showcase/\n"
                       "  local: docs/index.html ; docs/portal/index.html\n");
        return 0;
    }
    if(argc<3) return usage();
    char cmd=cmd_letter(argv[1]);
    if(!cmd){ fprintf(stderr,"commande inconnue '%s'\n",argv[1]); return 1; }
    uint64_t n; uint8_t *in=slurp(argv[2],&n);

    if(cmd=='c'||cmd=='t'){
        uint8_t *comp=malloc((size_t)n*2+65536); uint8_t mode=0;
        double t0=now(); size_t cs=xeno_compress_auto(in,(size_t)n,comp,&mode); double t1=now();
        char def[520]; if(!strcmp(argv[2],"-")) strcpy(def,"-"); else snprintf(def,sizeof def,"%s.xn27",argv[2]); const char *outp=argc>3?argv[3]:def;
        if(cmd=='c'){ spit(outp,comp,cs);
            FILE *msg = strcmp(outp,"-") ? stdout : stderr;
            fprintf(msg,"%s : %llu -> %llu o (%.2f%%) mode %u (%s) enc %.1f MiB/s -> %s\n",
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
        char def[520]; if(!strcmp(argv[2],"-")) strcpy(def,"-"); else default_dec_name(argv[2],def,sizeof def); const char *outp=argc>3?argv[3]:def;
        spit(outp,out,on);
        FILE *msg = strcmp(outp,"-") ? stdout : stderr;
        fprintf(msg,"%s : %llu -> %llu o (mode %u, %s) -> %s\n",argv[2],(unsigned long long)n,(unsigned long long)on,in[4]&0x7F,mode_name(in[4]&0x7F),outp);
    } else if(cmd=='i'){
        size_t hs; uint64_t on=xn_orig(in,n,&hs);
        if(!on){ fprintf(stderr,"xeno: pas un flux XN27\n"); return 1; }
        printf("flux XN27 : %llu o compresse, %llu o original (%.2f%%), mode %u (%s), header %s\n",
               (unsigned long long)n,(unsigned long long)on,100.0*n/on,in[4]&0x7F,mode_name(in[4]&0x7F),(in[4]&0x80)?"etendu u64":"legacy u32");
    } else if(cmd=='p') return xeno_bf16_pack(argv[2],argc>3?argv[3]:"out.xv7");
    else if(cmd=='u') return xeno_bf16_unpack(argv[2],argc>3?argv[3]:"out.u16");
    else if(cmd=='r'){
        // Unified-4K adaptive tile router (issue #12): route + bit-exact check.
        if(n%2){ fprintf(stderr,"xeno: r attend un fichier de poids BF16 (octets pairs)\n"); return 1; }
        Unified4kResult ur;
        if(unified4k_route((const uint16_t*)in,(size_t)(n/2),&ur)){
            fprintf(stderr,"xeno: r : le fichier doit contenir un multiple de 4096 poids BF16\n"); return 1;
        }
        printf("%s : %llu poids BF16 -> Unified-4K %.2f%% (Top7=%zu v7=%zu v6=%zu) | memcmp=%s | enc %.2f GB/s dec %.2f GB/s\n",
               argv[2],(unsigned long long)(n/2),100.0*ur.comp_bytes/ur.raw_bytes,
               ur.tiles_top7,ur.tiles_v7,ur.tiles_v6,ur.memcmp_ok?"OK":"FAIL",
               ur.enc_sec>0?(ur.raw_bytes/1e9)/ur.enc_sec:0.0,
               ur.dec_sec>0?(ur.raw_bytes/1e9)/ur.dec_sec:0.0); // 0.00 = sous la resolution de l'horloge
        return ur.memcmp_ok?0:2;
    }
    else { fprintf(stderr,"commande inconnue '%s'\n",argv[1]); return 1; }
    return 0;
}
