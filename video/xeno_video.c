/*
 * XENO-VID — codec vidéo SANS PERTE (RGB24), intra + prédiction temporelle.
 * Réutilise le pipeline Mode 3 de XENO-2765-C : SubGreen + MED 2D + tANS 8 voies.
 *
 * Format de trame (little-endian) :
 *   u8  type     0=I (intra), 1=P (delta vs trame précédente), 2=raw, 3=skip
 *   u32 taille   taille du payload
 *   payload      blob Mode 3 (I/P) ou w*h*3 octets bruts (raw)
 *
 * API (DLL) :
 *   int xv_encode_frame(rgb, w, h, prev, out, cap)   -> taille écrite, -1 si erreur
 *   int xv_decode_frame(in, len, w, h, prev, rgb)    -> 0 ok, -1 erreur
 *
 * Contrainte : cap >= w*h*3*2 + 4096. prev==NULL => trame I.
 * Le décodeur recopie le payload dans un tampon +16 octets : le décodeur tANS
 * lit jusqu'à 7 octets au-delà du flux (lecture 64 bits non alignée).
 */
#define main xeno_self_main
#include "xeno_full_suite.c"
#undef main

#ifdef _WIN32
#define XV_EXPORT __declspec(dllexport)
#else
#define XV_EXPORT
#endif

static uint8_t *g_delta, *g_work, *g_pad;
static size_t g_delta_cap, g_work_cap, g_pad_cap;

static int xv_grow(uint8_t **p, size_t *cap, size_t need){
    if(*cap >= need) return 1;
    uint8_t *q = realloc(*p, need);
    if(!q) return 0;
    *p = q; *cap = need; return 1;
}

static inline void put32(uint8_t *p, uint32_t v){ memcpy(p,&v,4); }
static inline uint32_t get32(const uint8_t *p){ uint32_t v; memcpy(&v,p,4); return v; }

XV_EXPORT int xv_encode_frame(const uint8_t *rgb, int w, int h,
                              const uint8_t *prev, uint8_t *out, int cap){
    if(w<=0 || h<=0 || !rgb || !out) return -1;
    size_t npix=(size_t)w*h, raw=npix*3, pad_n=(npix+7)&~7ULL;
    if((size_t)cap < 5 + raw + 64) return -1;   // pire cas = trame brute + 16 o de marge tANS
    const uint8_t *src = rgb;

    if(prev){
        if(!xv_grow(&g_delta,&g_delta_cap,raw)) return -1;
        uint8_t nz=0;
        for(size_t i=0;i<raw;i++){ uint8_t d=(uint8_t)(rgb[i]-prev[i]); g_delta[i]=d; nz|=d; }
        if(!nz){ out[0]=3; put32(out+1,0); return 5; }   // trame identique
        src = g_delta;
    }
    if(!xv_grow(&g_work,&g_work_cap,pad_n*7+65536)) return -1;
    size_t csz = encode_mode3_rgb2d(src,(uint32_t)w,(uint32_t)h,out+5,g_work);
    if(csz==0 || csz >= raw){                            // incompressible -> brut
        out[0]=2; put32(out+1,(uint32_t)raw); memcpy(out+5,rgb,raw); return (int)(5+raw);
    }
    out[0]= prev?1:0; put32(out+1,(uint32_t)csz);
    return (int)(5+csz);
}

XV_EXPORT int xv_decode_frame(const uint8_t *in, int len, int w, int h,
                              const uint8_t *prev, uint8_t *rgb){
    if(!in || len<5 || w<=0 || h<=0 || !rgb) return -1;
    uint8_t type=in[0]; uint32_t psz=get32(in+1);
    if((size_t)psz+5 > (size_t)len) return -1;
    size_t raw=(size_t)w*h*3;
    if(type==3){ if(!prev) return -1; memcpy(rgb,prev,raw); return 0; }
    if(type==2){ if(psz!=raw) return -1; memcpy(rgb,in+5,raw); return 0; }
    if(type>1) return -1;
    if(psz<20) return -1;
    uint32_t bw,bh; memcpy(&bw,in+5,4); memcpy(&bh,in+9,4);
    if(bw!=(uint32_t)w || bh!=(uint32_t)h) return -1;
    uint32_t c0,c1,c2; memcpy(&c0,in+13,4); memcpy(&c1,in+17,4); memcpy(&c2,in+21,4);
    if(!c0 || !c1 || !c2) return -1;
    if(20ULL + c0 + c1 + c2 > (uint64_t)psz) return -1;

    if(!xv_grow(&g_pad,&g_pad_cap,(size_t)psz+16)) return -1;
    memcpy(g_pad,in+5,psz); memset(g_pad+psz,0,16);
    size_t pad_n=((size_t)w*h+7)&~7ULL;
    if(!xv_grow(&g_work,&g_work_cap,pad_n*7+65536)) return -1;

    decode_mode3_rgb2d(g_pad,rgb,g_work);
    if(type==1){
        if(!prev) return -1;
        for(size_t i=0;i<raw;i++) rgb[i]=(uint8_t)(rgb[i]+prev[i]);
    }
    return 0;
}

/* Taille maximale d'un payload pour une trame w*h (pour l'allocation appelant). */
XV_EXPORT int xv_max_frame(int w, int h){ return w*h*3*2 + 4096; }

/* Compression d'un plan d'octets brut (différence de trames) -> blob. 0 = incompressible. */
XV_EXPORT int xv_compress_plane(const uint8_t *plane, int w, int h, uint8_t *out, int cap){
    if(!plane || !out || w <= 0 || h <= 0) return -1;
    size_t npix = (size_t)w * (size_t)h * 3, pad_n = ((size_t)w * (size_t)h + 7) & ~7ULL;
    if((size_t)cap < npix + 64) return -1;
    if(!xv_grow(&g_work, &g_work_cap, pad_n * 7 + 65536)) return -1;
    size_t c = encode_mode3_rgb2d(plane, (uint32_t)w, (uint32_t)h, out, g_work);
    if(c == 0 || c >= npix) return 0;          /* 0 = stocker brut */
    return (int)c;
}

XV_EXPORT int xv_decompress_plane(const uint8_t *in, int len, int w, int h, uint8_t *plane){
    if(!in || !plane || len < 20 || w <= 0 || h <= 0) return -1;
    uint32_t W,H; memcpy(&W,in,4); memcpy(&H,in+4,4);
    if(W!=(uint32_t)w || H!=(uint32_t)h) return -1;
    uint32_t c0,c1,c2; memcpy(&c0,in+8,4); memcpy(&c1,in+12,4); memcpy(&c2,in+16,4);
    if(!c0 || !c1 || !c2 || 20ULL + c0 + c1 + c2 > (uint64_t)len) return -1;
    size_t npix = (size_t)w * (size_t)h * 3, pad_n = ((size_t)w * (size_t)h + 7) & ~7ULL;
    if(!xv_grow(&g_pad, &g_pad_cap, (size_t)len + 16)) return -1;
    if(!xv_grow(&g_work, &g_work_cap, pad_n * 7 + 65536)) return -1;
    memcpy(g_pad, in, len); memset(g_pad + len, 0, 16);
    decode_mode3_rgb2d(g_pad, plane, g_work);
    return (int)npix;
}
