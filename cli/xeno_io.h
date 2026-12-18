// xeno_io.h - helpers fichier partages par la CLI et le routeur BF16.
#ifndef XENO_CLI_IO_H
#define XENO_CLI_IO_H
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif

// "-" means stdin/stdout, so the codec composes in pipes:
//   cat f | xeno c - - | xeno d - - > g
static inline uint8_t *slurp(const char *p, uint64_t *n) {
    if(!strcmp(p,"-")){
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
#endif
        size_t cap=1u<<16, len=0, r; uint8_t *b=malloc(cap);
        if(!b){ fprintf(stderr,"xeno: malloc\n"); exit(1); }
        while((r=fread(b+len,1,cap-len,stdin))>0){
            len+=r;
            if(len==cap){ cap*=2; b=realloc(b,cap); if(!b){ fprintf(stderr,"xeno: malloc\n"); exit(1); } }
        }
        *n=(uint64_t)len; return b;
    }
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
static inline void spit(const char *p, const uint8_t *b, uint64_t n) {
    if(!strcmp(p,"-")){
#ifdef _WIN32
        _setmode(_fileno(stdout), _O_BINARY);
#endif
        fwrite(b,1,(size_t)n,stdout); fflush(stdout); return;
    }
    FILE *f=fopen(p,"wb"); if(!f){ fprintf(stderr,"xeno: impossible d'ecrire %s\n",p); exit(1); }
    fwrite(b,1,(size_t)n,f); fclose(f);
}

#endif
