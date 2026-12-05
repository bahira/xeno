/*
 * XENO-2765 & XENO-CPU v6/v7 — Implémentation C complète et autonome
 * Modes 0..5 (Zero-Schema Auto-Router "XN27") + Mode 6a (tANS/BMI2) + Mode 6b (AVX2 vpshufb + GEMV)
 * Compilation : gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp xeno_full_suite.c -o xeno_full -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <immintrin.h>
#include <omp.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline int bitlen32(uint32_t v) { return 32 - __builtin_clz(v); }
static inline uint32_t f32_to_u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u32_to_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int32_t phi_f32(uint32_t u) { uint32_t mag=u&0x7FFFFFFFu; return (u&0x80000000u)?-(int32_t)mag-1:(int32_t)mag; }
static inline uint32_t inv_phi_f32(int32_t v) { return (v<0)?(0x80000000u|(uint32_t)(-(v+1))):(uint32_t)v; }
static inline uint32_t zigzag32(int32_t x) { return ((uint32_t)x<<1)^(uint32_t)(x>>31); }
static inline int32_t unzigzag32(uint32_t z) { return (int32_t)((z>>1)^(uint32_t)(-(int32_t)(z&1u))); }

// ============================================================================
// 1. CODEUR DE PLAGE DE SUBBOTIN SANS RETENUE (Modes 1 & 4)
// ============================================================================
#define RC_TOP (1u << 24)
#define RC_BOT (1u << 16)

typedef struct { uint32_t low, range; uint8_t *buf; size_t pos; } RangeEnc;
typedef struct { uint32_t low, range, code; const uint8_t *buf; size_t pos, len; } RangeDec;

static inline void rc_enc_init(RangeEnc *rc, uint8_t *out) { rc->low=0; rc->range=0xFFFFFFFFu; rc->buf=out; rc->pos=0; }
static inline void rc_enc_norm(RangeEnc *rc) {
    while ((rc->low ^ (rc->low + rc->range)) < RC_TOP ||
           (rc->range < RC_BOT && ((rc->range = (uint32_t)(-(int32_t)rc->low) & (RC_BOT - 1u)), 1))) {
        rc->buf[rc->pos++] = (uint8_t)(rc->low >> 24);
        rc->range <<= 8; rc->low <<= 8;
    }
}
static inline void rc_enc_sym(RangeEnc *rc, uint32_t cum, uint32_t freq, uint32_t total) {
    rc->range /= total; rc->low += cum * rc->range; rc->range *= freq; rc_enc_norm(rc);
}
static inline size_t rc_enc_finish(RangeEnc *rc) {
    for (int i=0;i<4;i++) { rc->buf[rc->pos++]=(uint8_t)(rc->low>>24); rc->low<<=8; }
    return rc->pos;
}
static inline void rc_dec_init(RangeDec *rc, const uint8_t *in, size_t len) {
    rc->low=0; rc->range=0xFFFFFFFFu; rc->code=0; rc->buf=in; rc->pos=0; rc->len=len;
    for (int i=0;i<4;i++) { uint8_t b=(rc->pos<rc->len)?rc->buf[rc->pos++]:0; rc->code=(rc->code<<8)|b; }
}
static inline uint32_t rc_dec_get_freq(RangeDec *rc, uint32_t total) {
    rc->range /= total; return (rc->code - rc->low) / rc->range;
}
static inline void rc_dec_update(RangeDec *rc, uint32_t cum, uint32_t freq) {
    rc->low += cum * rc->range; rc->range *= freq;
    while ((rc->low ^ (rc->low + rc->range)) < RC_TOP ||
           (rc->range < RC_BOT && ((rc->range = (uint32_t)(-(int32_t)rc->low) & (RC_BOT - 1u)), 1))) {
        uint8_t b=(rc->pos<rc->len)?rc->buf[rc->pos++]:0;
        rc->code=(rc->code<<8)|b; rc->range<<=8; rc->low<<=8;
    }
}

// ============================================================================
// 2. MODE 1 : SmallAlpha (K <= 16, Projection Bijective + Markov Ordre-3)
// ============================================================================
static size_t encode_mode1_small_alpha(const uint8_t *in, size_t N, uint8_t *out) {
    uint8_t present[256]={0}; for(size_t i=0;i<N;i++) present[in[i]]=1;
    uint8_t alpha[16], map[256]={0}; int K=0;
    for(int s=0;s<256;s++) if(present[s]) { if(K>=16) return 0; alpha[K]=(uint8_t)s; map[s]=(uint8_t)K; K++; }
    if(!K) return 0;
    out[0]=(uint8_t)K; memcpy(out+1, alpha, (size_t)K);
    if(K==1) return 1+(size_t)K;
    uint16_t *ctx_f=malloc(4096*16*sizeof(uint16_t)), *ctx_tot=malloc(4096*sizeof(uint16_t));
    for(int c=0;c<4096;c++){ for(int k=0;k<K;k++) ctx_f[c*16+k]=1; ctx_tot[c]=(uint16_t)K; }
    RangeEnc rc; rc_enc_init(&rc, out+1+K);
    uint32_t ctx=0;
    for(size_t i=0;i<N;i++){
        int s=map[in[i]]; uint16_t *f=&ctx_f[ctx*16]; uint32_t tot=ctx_tot[ctx], cum=0;
        for(int k=0;k<s;k++) cum+=f[k];
        rc_enc_sym(&rc, cum, f[s], tot);
        f[s]+=8; ctx_tot[ctx]+=8;
        if(ctx_tot[ctx]>=16384){ uint16_t nt=0; for(int k=0;k<K;k++){f[k]=(f[k]>>1)|1; nt+=f[k];} ctx_tot[ctx]=nt; }
        ctx=((ctx<<4)|(uint32_t)s)&0xFFFu;
    }
    size_t rsz=rc_enc_finish(&rc); free(ctx_f); free(ctx_tot);
    return 1+(size_t)K+rsz;
}

static void decode_mode1_small_alpha(const uint8_t *in, size_t clen, size_t N, uint8_t *out) {
    int K=in[0]; const uint8_t *alpha=in+1;
    if(K==1){ memset(out, alpha[0], N); return; }
    uint16_t *ctx_f=malloc(4096*16*sizeof(uint16_t)), *ctx_tot=malloc(4096*sizeof(uint16_t));
    for(int c=0;c<4096;c++){ for(int k=0;k<K;k++) ctx_f[c*16+k]=1; ctx_tot[c]=(uint16_t)K; }
    RangeDec rc; rc_dec_init(&rc, in+1+K, clen-(1+(size_t)K));
    uint32_t ctx=0;
    for(size_t i=0;i<N;i++){
        uint16_t *f=&ctx_f[ctx*16]; uint32_t tot=ctx_tot[ctx], tgt=rc_dec_get_freq(&rc, tot), cum=0;
        int s=0; while(s<K-1 && cum+f[s]<=tgt){ cum+=f[s]; s++; }
        rc_dec_update(&rc, cum, f[s]); out[i]=alpha[s];
        f[s]+=8; ctx_tot[ctx]+=8;
        if(ctx_tot[ctx]>=16384){ uint16_t nt=0; for(int k=0;k<K;k++){f[k]=(f[k]>>1)|1; nt+=f[k];} ctx_tot[ctx]=nt; }
        ctx=((ctx<<4)|(uint32_t)s)&0xFFFu;
    }
    free(ctx_f); free(ctx_tot);
}

// ============================================================================
// 3. MODE 4 : Xeno-BWT (LZP + BWT Cyclique + MTF + RUNA/RUNB + Escape-15)
// ============================================================================
static size_t lzp_encode(const uint8_t *in, size_t N, uint8_t *out, uint8_t *esc_out) {
    if (N < 64) return 0;
    uint32_t counts[256]={0}; for(size_t i=0;i<N;i++) counts[in[i]]++;
    uint8_t esc=0; for(int s=1;s<256;s++) if(counts[s]<counts[esc]) esc=(uint8_t)s;
    *esc_out = esc;
    int32_t *ht = malloc(65536 * sizeof(int32_t));
    memset(ht, -1, 65536 * sizeof(int32_t));
    size_t pos = 0;
    for (size_t i=0;i<4;i++) { uint8_t b=in[i]; out[pos++]=b; if(b==esc) out[pos++]=0; }
    size_t i = 4;
    while (i < N) {
        uint32_t ctx=((uint32_t)in[i-4]<<24)|((uint32_t)in[i-3]<<16)|((uint32_t)in[i-2]<<8)|in[i-1];
        uint32_t h=(ctx*2654435761u)>>16;
        int32_t ref=ht[h]; ht[h]=(int32_t)i;
        size_t mlen=0;
        if (ref>=0) { size_t r=(size_t)ref; while (i+mlen<N && mlen<257 && in[r+mlen]==in[i+mlen]) mlen++; }
        if (mlen >= 3) {
            out[pos++] = esc; out[pos++] = (uint8_t)(mlen - 2);
            for (size_t k=1; k<mlen && i+k<N; k++) {
                uint32_t c2=((uint32_t)in[i+k-4]<<24)|((uint32_t)in[i+k-3]<<16)|((uint32_t)in[i+k-2]<<8)|in[i+k-1];
                ht[(c2*2654435761u)>>16]=(int32_t)(i+k);
            }
            i += mlen;
        } else {
            uint8_t b=in[i++]; out[pos++]=b; if(b==esc) out[pos++]=0;
        }
    }
    free(ht); return pos;
}

static size_t lzp_decode(const uint8_t *in, size_t clen, uint8_t esc, uint8_t *out) {
    int32_t *ht = malloc(65536 * sizeof(int32_t));
    memset(ht, -1, 65536 * sizeof(int32_t));
    size_t ip=0, op=0;
    while (op<4 && ip<clen) { uint8_t b=in[ip++]; if(b==esc) ip++; out[op++]=b; }
    while (ip<clen) {
        uint32_t ctx=((uint32_t)out[op-4]<<24)|((uint32_t)out[op-3]<<16)|((uint32_t)out[op-2]<<8)|out[op-1];
        uint32_t h=(ctx*2654435761u)>>16;
        int32_t ref=ht[h]; ht[h]=(int32_t)op;
        uint8_t b=in[ip++];
        if (b==esc) {
            uint8_t code=in[ip++];
            if (code==0) out[op++]=esc;
            else {
                size_t mlen=(size_t)code+2, r=(size_t)ref;
                for (size_t k=0;k<mlen;k++) {
                    if (k>0) {
                        uint32_t c2=((uint32_t)out[op-4]<<24)|((uint32_t)out[op-3]<<16)|((uint32_t)out[op-2]<<8)|out[op-1];
                        ht[(c2*2654435761u)>>16]=(int32_t)op;
                    }
                    out[op]=out[r+k]; op++;
                }
            }
        } else out[op++]=b;
    }
    free(ht); return op;
}

static uint32_t bwt_forward(const uint8_t *in, size_t N, uint8_t *out) {
    if (N <= 1) { if (N==1) out[0]=in[0]; return 0; }
    int32_t *sa=malloc(N*sizeof(int32_t)), *rk=malloc(N*sizeof(int32_t)), *tmp=malloc(N*sizeof(int32_t)), *nrk=malloc(N*sizeof(int32_t));
    int32_t *cnt=malloc((N>256?N:256)*sizeof(int32_t));
    memset(cnt, 0, 256*sizeof(int32_t));
    for(size_t i=0;i<N;i++){ rk[i]=in[i]; cnt[in[i]]++; }
    for(int i=1;i<256;i++) cnt[i]+=cnt[i-1];
    for(int64_t i=(int64_t)N-1;i>=0;i--) sa[--cnt[rk[i]]]=(int32_t)i;
    int32_t classes=256;
    for(size_t k=1;k<N;k<<=1){
        for(size_t i=0;i<N;i++){ int32_t p=sa[i]-(int32_t)k; if(p<0) p+=(int32_t)N; tmp[i]=p; }
        memset(cnt, 0, (size_t)classes*sizeof(int32_t));
        for(size_t i=0;i<N;i++) cnt[rk[tmp[i]]]++;
        for(int32_t i=1;i<classes;i++) cnt[i]+=cnt[i-1];
        for(int64_t i=(int64_t)N-1;i>=0;i--){ int32_t id=tmp[i]; sa[--cnt[rk[id]]]=id; }
        nrk[sa[0]]=0; int32_t ncls=1;
        for(size_t i=1;i<N;i++){
            int32_t cur=sa[i], prev=sa[i-1];
            size_t c2=(size_t)cur+k; if(c2>=N) c2-=N;
            size_t p2=(size_t)prev+k; if(p2>=N) p2-=N;
            if(rk[cur]!=rk[prev] || rk[c2]!=rk[p2]) ncls++;
            nrk[cur]=ncls-1;
        }
        memcpy(rk, nrk, N*sizeof(int32_t)); classes=ncls;
        if(classes==(int32_t)N) break;
    }
    uint32_t pidx=0;
    for(size_t i=0;i<N;i++){
        int32_t idx=sa[i];
        if(idx==0){ pidx=(uint32_t)i; out[i]=in[N-1]; } else out[i]=in[idx-1];
    }
    free(sa); free(rk); free(tmp); free(nrk); free(cnt);
    return pidx;
}

static void bwt_inverse(const uint8_t *in, size_t N, uint32_t primary_idx, uint8_t *out) {
    if (N <= 1) { if (N==1) out[0]=in[0]; return; }
    uint32_t counts[256]={0}, base[256], sum=0;
    for(size_t i=0;i<N;i++) counts[in[i]]++;
    for(int s=0;s<256;s++){ base[s]=sum; sum+=counts[s]; }
    uint32_t *lf=malloc(N*sizeof(uint32_t));
    for(size_t i=0;i<N;i++) lf[i]=base[in[i]]++;
    uint32_t pos=primary_idx;
    for(int64_t i=(int64_t)N-1;i>=0;i--){ out[i]=in[pos]; pos=lf[pos]; }
    free(lf);
}

static size_t encode_mode4_xeno_bwt(const uint8_t *in, size_t N, uint8_t *out) {
    uint8_t *lzp_buf=malloc(N*2+64), esc=0;
    size_t lzp_sz=lzp_encode(in, N, lzp_buf, &esc);
    const uint8_t *stage=in; size_t stage_n=N; uint8_t use_lzp=0;
    if (lzp_sz>0 && lzp_sz*2<N) { stage=lzp_buf; stage_n=lzp_sz; use_lzp=1; }
    uint8_t *bwt=malloc(stage_n+16); uint32_t pidx=bwt_forward(stage, stage_n, bwt);
    size_t hpos=0; out[hpos++]=use_lzp; if(use_lzp) out[hpos++]=esc;
    uint32_t sn32=(uint32_t)stage_n; memcpy(out+hpos,&sn32,4); hpos+=4; memcpy(out+hpos,&pidx,4); hpos+=4;
    uint8_t mtf[256]; for(int i=0;i<256;i++) mtf[i]=(uint8_t)i;
    uint16_t freq[16]; for(int i=0;i<16;i++) freq[i]=1;
    uint32_t total=16; RangeEnc rc; rc_enc_init(&rc, out+hpos);
    #define EMIT_SYM16(sv) do { int _s=(sv); uint32_t _c=0; for(int _k=0;_k<_s;_k++) _c+=freq[_k]; \
        rc_enc_sym(&rc,_c,freq[_s],total); freq[_s]+=16; total+=16; \
        if(total>=16384){uint32_t _nt=0;for(int _k=0;_k<16;_k++){freq[_k]=(freq[_k]>>1)|1;_nt+=freq[_k];}total=_nt;} } while(0)
    size_t run_zeros=0;
    for(size_t i=0;i<stage_n;i++){
        uint8_t b=bwt[i]; int idx=0; while(mtf[idx]!=b) idx++;
        if(idx>0){
            memmove(mtf+1,mtf,(size_t)idx); mtf[0]=b;
            while(run_zeros>0){ EMIT_SYM16((run_zeros-1)&1); run_zeros=(run_zeros-1)>>1; }
            if(idx<=13) EMIT_SYM16(idx+1);
            else { int v=idx-14; EMIT_SYM16(15); EMIT_SYM16(v>>4); EMIT_SYM16(v&0xF); }
        } else run_zeros++;
    }
    while(run_zeros>0){ EMIT_SYM16((run_zeros-1)&1); run_zeros=(run_zeros-1)>>1; }
    #undef EMIT_SYM16
    size_t rsz=rc_enc_finish(&rc); free(lzp_buf); free(bwt); return hpos+rsz;
}

static void decode_mode4_xeno_bwt(const uint8_t *in, size_t clen, uint8_t *out) {
    size_t hpos=0; uint8_t use_lzp=in[hpos++]; uint8_t esc=use_lzp?in[hpos++]:0;
    uint32_t stage_n=0, pidx=0; memcpy(&stage_n,in+hpos,4); hpos+=4; memcpy(&pidx,in+hpos,4); hpos+=4;
    uint8_t *bwt=malloc(stage_n+16), mtf[256]; for(int i=0;i<256;i++) mtf[i]=(uint8_t)i;
    uint16_t freq[16]; for(int i=0;i<16;i++) freq[i]=1;
    uint32_t total=16; RangeDec rc; rc_dec_init(&rc, in+hpos, clen-hpos);
    #define READ_SYM16(os) do { uint32_t _t=rc_dec_get_freq(&rc,total), _c=0; int _s=0; \
        while(_s<15 && _c+freq[_s]<=_t){_c+=freq[_s];_s++;} rc_dec_update(&rc,_c,freq[_s]); \
        freq[_s]+=16; total+=16; if(total>=16384){uint32_t _nt=0;for(int _k=0;_k<16;_k++){freq[_k]=(freq[_k]>>1)|1;_nt+=freq[_k];}total=_nt;} (os)=_s; } while(0)
    size_t out_i=0; int pending=-1;
    while(out_i<stage_n){
        int sym; if(pending>=0){sym=pending; pending=-1;} else READ_SYM16(sym);
        if(sym==0||sym==1){
            size_t run=0, w=1;
            while(sym==0||sym==1){ run+=(size_t)(sym+1)*w; w<<=1; if(out_i+run>=stage_n){sym=-1;break;} READ_SYM16(sym); }
            if(sym>=0) pending=sym;
            memset(bwt+out_i, mtf[0], run); out_i+=run;
        } else {
            int idx; if(sym<=14) idx=sym-1; else { int hi,lo; READ_SYM16(hi); READ_SYM16(lo); idx=((hi<<4)|lo)+14; }
            uint8_t b=mtf[idx]; memmove(mtf+1,mtf,(size_t)idx); mtf[0]=b; bwt[out_i++]=b;
        }
    }
    #undef READ_SYM16
    if(use_lzp){ uint8_t *lzp_out=malloc(stage_n+16); bwt_inverse(bwt,stage_n,pidx,lzp_out); lzp_decode(lzp_out,stage_n,esc,out); free(lzp_out); }
    else bwt_inverse(bwt,stage_n,pidx,out);
    free(bwt);
}

// ============================================================================
// 4. MOTEUR tANS-8L (TLOG=10 pour Modes 2/3/5) + MODES 2, 3, 5 + AUTO-ROUTER
// ============================================================================
#define TLOG10 10
#define L10 (1u << TLOG10)
#define SPREAD10 ((L10 >> 1) + (L10 >> 3) + 3)
#define LANES 8

static void norm_tlog(const uint32_t counts[256], uint16_t norm[256], uint32_t L) {
    uint64_t total=0; for(int s=0;s<256;s++) total+=counts[s];
    if(!total){ memset(norm,0,512); norm[0]=(uint16_t)L; return; }
    int rem=(int)L;
    for(int s=0;s<256;s++){ if(!counts[s]) norm[s]=0; else { uint32_t f=(uint32_t)((counts[s]*(uint64_t)L)/total); if(!f)f=1; norm[s]=(uint16_t)f; rem-=(int)f; } }
    while(rem>0){ int b=-1; for(int s=0;s<256;s++) if(counts[s]&&(b<0||counts[s]*(uint64_t)norm[b]>counts[b]*(uint64_t)norm[s]))b=s; norm[b]++; rem--; }
    while(rem<0){ int b=-1; for(int s=0;s<256;s++) if(norm[s]>1&&(b<0||norm[s]>norm[b]))b=s; norm[b]--; rem++; }
}

static size_t tans10_compress(const uint8_t *in, size_t N, uint8_t *out, uint8_t *scratch) {
    uint32_t counts[256]={0}; for(size_t i=0;i<N;i++) counts[in[i]]++;
    uint16_t norm[256]; norm_tlog(counts, norm, L10);
    uint16_t n_syms=0; for(int s=0;s<256;s++) if(norm[s]) n_syms++;
    if(n_syms==1){ out[0]=0xFF; out[1]=in[0]; return 2; }
    uint8_t ts[L10]; uint32_t pos=0;
    for(int s=0;s<256;s++) for(uint16_t k=0;k<norm[s];k++){ ts[pos]=(uint8_t)s; pos=(pos+SPREAD10)&(L10-1); }
    uint32_t tot=0, ss[256], ns[256]; for(int s=0;s<256;s++){ ss[s]=tot; tot+=norm[s]; ns[s]=norm[s]; }
    uint16_t enc_t[L10]; for(uint32_t i=0;i<L10;i++){ uint8_t s=ts[i]; enc_t[ss[s]+(ns[s]++-norm[s])]=(uint16_t)(L10+i); }
    int32_t dNb[256]={0}, dFS[256]={0};
    for(int s=0;s<256;s++){ uint32_t f=norm[s]; if(!f)continue; int m=TLOG10-(bitlen32(f)-1); dNb[s]=(m<<16)-(int)(f<<m); dFS[s]=(int)ss[s]-(int)f; }

    out[0]=0x01; out[1]=(uint8_t)(n_syms-1); size_t hp=2;
    for(int s=0;s<256;s++) if(norm[s]){ out[hp++]=(uint8_t)s; out[hp++]=(uint8_t)(norm[s]&0xFF); out[hp++]=(uint8_t)(norm[s]>>8); }
    uint8_t *hdrb=out+hp, *lenb=out+hp+16; uint8_t *so=out+hp+48;
    size_t lane_n=N/LANES, ts_out=0;
    for(int l=0;l<LANES;l++){
        uint32_t st=L10; uint64_t bb=0; int bc=0; uint32_t rp=0;
        for(int64_t step=(int64_t)lane_n-1;step>=0;step--){
            uint8_t s=in[(size_t)step*LANES+l];
            uint32_t nb=(uint32_t)((int32_t)st+dNb[s])>>16;
            bb=(bb<<nb)|(st&((1u<<nb)-1u)); bc+=(int)nb;
            while(bc>=8){ bc-=8; scratch[rp++]=(uint8_t)((bb>>bc)&0xFF); bb&=(1ULL<<bc)-1ULL; }
            st=enc_t[dFS[s]+(int32_t)(st>>nb)];
        }
        uint32_t ibp=0, sl=0;
        if(bc>0){ so[ts_out+sl++]=(uint8_t)((bb<<(8-bc))&0xFF); ibp=(uint32_t)(8-bc); }
        for(int32_t k=(int32_t)rp-1;k>=0;k--) so[ts_out+sl++]=scratch[k];
        uint16_t hv=(uint16_t)(((st-L10)&0x3FF)|((ibp&7u)<<11)); uint32_t lv=(uint32_t)sl;
        memcpy(hdrb+2*l,&hv,2); memcpy(lenb+4*l,&lv,4); ts_out+=sl;
    }
    return hp+48+ts_out;
}

// 8-byte little-endian read that never goes past `end` (zero-padded instead).
// The tANS bitstream is read in 64-bit words, so the last word of a lane can
// overhang by up to 7 bytes; callers must not have to pad the buffer for it.
static inline uint64_t read_pad8(const uint8_t *p, const uint8_t *end) {
    uint64_t w=0; if(p>=end) return 0; size_t avail=(size_t)(end-p); if(avail>8) avail=8;
    memcpy(&w,p,avail); return w;
}

static void tans10_decompress(const uint8_t *in, size_t N, uint8_t *out) {
    if(in[0]==0xFF){ memset(out, in[1], N); return; }
    uint16_t norm[256]={0}, n_syms=(uint16_t)in[1]+1; size_t pos=2;
    for(uint16_t k=0;k<n_syms;k++){ uint8_t s=in[pos++]; norm[s]=(uint16_t)in[pos]|((uint16_t)in[pos+1]<<8); pos+=2; }
    uint8_t ts[L10]; uint32_t p=0;
    for(int s=0;s<256;s++) for(uint16_t k=0;k<norm[s];k++){ ts[p]=(uint8_t)s; p=(p+SPREAD10)&(L10-1); }
    uint32_t ns[256], tbl[L10]; for(int s=0;s<256;s++) ns[s]=norm[s];
    for(uint32_t i=0;i<L10;i++){ uint8_t s=ts[i]; uint32_t sub=ns[s]++; uint32_t nb=TLOG10-(bitlen32(sub)-1); tbl[i]=(((sub<<nb)-L10)<<20)|(nb<<16)|s; }

    uint8_t *hdrb=(uint8_t*)(in+pos), *lenb=(uint8_t*)(in+pos+16);
    const uint8_t *cur=in+pos+48, *ptrs[LANES], *ends[LANES]; uint32_t st[LANES], bp[LANES];
    for(int l=0;l<LANES;l++){ uint16_t hv; uint32_t lv; memcpy(&hv,hdrb+2*l,2); memcpy(&lv,lenb+4*l,4); ptrs[l]=cur; cur+=lv; ends[l]=cur; st[l]=hv&0x3FF; bp[l]=(hv>>11)&7; }
    size_t lane_n=N/LANES, step=0;
    while(step+5<=lane_n){
        uint64_t w0,w1,w2,w3,w4,w5,w6,w7;
        w0=read_pad8(ptrs[0],ends[0]); w1=read_pad8(ptrs[1],ends[1]); w2=read_pad8(ptrs[2],ends[2]); w3=read_pad8(ptrs[3],ends[3]);
        w4=read_pad8(ptrs[4],ends[4]); w5=read_pad8(ptrs[5],ends[5]); w6=read_pad8(ptrs[6],ends[6]); w7=read_pad8(ptrs[7],ends[7]);
        for(int k=0;k<5;k++){
            uint32_t e0=tbl[st[0]],e1=tbl[st[1]],e2=tbl[st[2]],e3=tbl[st[3]],e4=tbl[st[4]],e5=tbl[st[5]],e6=tbl[st[6]],e7=tbl[st[7]];
            *(uint64_t*)(out+(step+k)*8)=((uint64_t)(uint8_t)e0)|((uint64_t)(uint8_t)e1<<8)|((uint64_t)(uint8_t)e2<<16)|((uint64_t)(uint8_t)e3<<24)|
                ((uint64_t)(uint8_t)e4<<32)|((uint64_t)(uint8_t)e5<<40)|((uint64_t)(uint8_t)e6<<48)|((uint64_t)(uint8_t)e7<<56);
            uint32_t n0=(e0>>16)&0xF,n1=(e1>>16)&0xF,n2=(e2>>16)&0xF,n3=(e3>>16)&0xF,n4=(e4>>16)&0xF,n5=(e5>>16)&0xF,n6=(e6>>16)&0xF,n7=(e7>>16)&0xF;
            st[0]=(e0>>20)+(uint32_t)_bzhi_u64(w0>>bp[0],n0); bp[0]+=n0; st[1]=(e1>>20)+(uint32_t)_bzhi_u64(w1>>bp[1],n1); bp[1]+=n1;
            st[2]=(e2>>20)+(uint32_t)_bzhi_u64(w2>>bp[2],n2); bp[2]+=n2; st[3]=(e3>>20)+(uint32_t)_bzhi_u64(w3>>bp[3],n3); bp[3]+=n3;
            st[4]=(e4>>20)+(uint32_t)_bzhi_u64(w4>>bp[4],n4); bp[4]+=n4; st[5]=(e5>>20)+(uint32_t)_bzhi_u64(w5>>bp[5],n5); bp[5]+=n5;
            st[6]=(e6>>20)+(uint32_t)_bzhi_u64(w6>>bp[6],n6); bp[6]+=n6; st[7]=(e7>>20)+(uint32_t)_bzhi_u64(w7>>bp[7],n7); bp[7]+=n7;
        }
        for(int l=0;l<LANES;l++){ ptrs[l]+=(bp[l]>>3); bp[l]&=7; }
        step+=5;
    }
    if(step<lane_n){
        uint64_t wins[LANES]; for(int l=0;l<LANES;l++) wins[l]=read_pad8(ptrs[l],ends[l]);
        while(step<lane_n){
            uint64_t pk=0;
            for(int l=0;l<LANES;l++){ uint32_t e=tbl[st[l]]; pk|=((uint64_t)(uint8_t)e)<<(l*8); uint32_t nb=(e>>16)&0xF; st[l]=(e>>20)+(uint32_t)_bzhi_u64(wins[l]>>bp[l],nb); bp[l]+=nb; }
            memcpy(out+step*8,&pk,8); step++;
        }
    }
}

static size_t encode_mode2_i32_ar(const int32_t *x, size_t n_ints, uint8_t *out, uint8_t *work) {
    double s00=0,s01=0,s02=0,s11=0,s12=0,s22=0,r0=0,r1=0,r2=0;
    size_t fit_n=n_ints>8192?8192:n_ints;
    for(size_t i=2;i<fit_n;i++){ double x1=x[i-1],x2=x[i-2],y=x[i]; s00+=x1*x1;s01+=x1*x2;s02+=x1;s11+=x2*x2;s12+=x2;s22+=1.0;r0+=x1*y;r1+=x2*y;r2+=y; }
    double A[3][4]={{s00+1e-9,s01,s02,r0},{s01,s11+1e-9,s12,r1},{s02,s12,s22+1e-9,r2}};
    for(int c=0;c<3;c++){int piv=c;for(int r=c+1;r<3;r++)if(fabs(A[r][c])>fabs(A[piv][c]))piv=r;for(int k=c;k<4;k++){double t=A[c][k];A[c][k]=A[piv][k];A[piv][k]=t;}for(int r=0;r<3;r++)if(r!=c){double f=A[r][c]/A[c][c];for(int k=c;k<4;k++)A[r][k]-=f*A[c][k];}}
    int32_t qa=(int32_t)llround(256.0*(A[0][3]/A[0][0])), qb=(int32_t)llround(256.0*(A[1][3]/A[1][1])), qc=(int32_t)llround(256.0*(A[2][3]/A[2][2]));
    memcpy(out,&qa,4); memcpy(out+4,&qb,4); memcpy(out+8,&qc,4); memcpy(out+12,&x[0],4); memcpy(out+16,&x[1],4);
    size_t res_n=n_ints-2, pad_n=(res_n+7)&~7ULL;
    uint8_t *lanes[4]={work, work+pad_n, work+2*pad_n, work+3*pad_n}, *scratch=work+4*pad_n;
    for(size_t i=2;i<n_ints;i++){
        int64_t p=((int64_t)qa*x[i-1]+(int64_t)qb*x[i-2]+qc+128)>>8;
        uint32_t zz=zigzag32((int32_t)(x[i]-p)); size_t idx=i-2;
        lanes[0][idx]=zz&0xFF; lanes[1][idx]=(zz>>8)&0xFF; lanes[2][idx]=(zz>>16)&0xFF; lanes[3][idx]=(zz>>24)&0xFF;
    }
    for(size_t idx=res_n;idx<pad_n;idx++) for(int p=0;p<4;p++) lanes[p][idx]=0;
    size_t pos=36;
    for(int p=0;p<4;p++){ size_t sz=tans10_compress(lanes[p],pad_n,out+pos,scratch); uint32_t s32=(uint32_t)sz; memcpy(out+20+4*p,&s32,4); pos+=sz; }
    memset(out+pos,0,16); return pos;
}

static void decode_mode2_i32_ar(const uint8_t *in, size_t n_ints, int32_t *x_out, uint8_t *work) {
    int32_t qa,qb,qc; memcpy(&qa,in,4); memcpy(&qb,in+4,4); memcpy(&qc,in+8,4); memcpy(&x_out[0],in+12,4); memcpy(&x_out[1],in+16,4);
    size_t res_n=n_ints-2, pad_n=(res_n+7)&~7ULL;
    uint8_t *lanes[4]={work, work+pad_n, work+2*pad_n, work+3*pad_n};
    const uint8_t *pszb=in+20; size_t pos=36;
    for(int p=0;p<4;p++){ uint32_t psz; memcpy(&psz,pszb+4*p,4); tans10_decompress(in+pos,pad_n,lanes[p]); pos+=psz; }
    for(size_t i=2;i<n_ints;i++){
        size_t idx=i-2;
        uint32_t zz=(uint32_t)lanes[0][idx]|((uint32_t)lanes[1][idx]<<8)|((uint32_t)lanes[2][idx]<<16)|((uint32_t)lanes[3][idx]<<24);
        int64_t p=((int64_t)qa*x_out[i-1]+(int64_t)qb*x_out[i-2]+qc+128)>>8;
        x_out[i]=(int32_t)((uint32_t)(int32_t)p+(uint32_t)unzigzag32(zz));
    }
}

static inline float canon_pred(float p) { return (!isfinite(p) || p == 0.0f) ? 0.0f : p; } // deterministic bits for NaN/Inf/-0.0 across loops
static size_t encode_mode5_f32_ar(const float *x, size_t n_floats, uint8_t *out, uint8_t *work) {
    double s00=0,s01=0,s02=0,s11=0,s12=0,s22=0,r0=0,r1=0,r2=0;
    size_t fit_n=n_floats>8192?8192:n_floats;
    for(size_t i=2;i<fit_n;i++){ double x1=x[i-1],x2=x[i-2],y=x[i]; if(!isfinite(x1)||!isfinite(x2)||!isfinite(y)) continue; s00+=x1*x1;s01+=x1*x2;s02+=x1;s11+=x2*x2;s12+=x2;s22+=1.0;r0+=x1*y;r1+=x2*y;r2+=y; }
    double A[3][4]={{s00+1e-9,s01,s02,r0},{s01,s11+1e-9,s12,r1},{s02,s12,s22+1e-9,r2}};
    for(int c=0;c<3;c++){int piv=c;for(int r=c+1;r<3;r++)if(fabs(A[r][c])>fabs(A[piv][c]))piv=r;for(int k=c;k<4;k++){double t=A[c][k];A[c][k]=A[piv][k];A[piv][k]=t;}for(int r=0;r<3;r++)if(r!=c){double f=A[r][c]/A[c][c];for(int k=c;k<4;k++)A[r][k]-=f*A[c][k];}}
    float a=(float)(A[0][3]/A[0][0]), b=(float)(A[1][3]/A[1][1]), c=(float)(A[2][3]/A[2][2]);
    memcpy(out,&a,4); memcpy(out+4,&b,4); memcpy(out+8,&c,4); memcpy(out+12,&x[0],4); memcpy(out+16,&x[1],4);
    size_t res_n=n_floats-2, pad_n=(res_n+7)&~7ULL;
    uint8_t *lanes[4]={work, work+pad_n, work+2*pad_n, work+3*pad_n}, *scratch=work+4*pad_n;
    for(size_t i=2;i<n_floats;i++){
        float pred=canon_pred(fmaf(a,x[i-1],fmaf(b,x[i-2],c)));
        uint32_t zz=zigzag32((int32_t)((uint32_t)phi_f32(f32_to_u32(x[i]))-(uint32_t)phi_f32(f32_to_u32(pred))));
        size_t idx=i-2;
        lanes[0][idx]=zz&0xFF; lanes[1][idx]=(zz>>8)&0xFF; lanes[2][idx]=(zz>>16)&0xFF; lanes[3][idx]=(zz>>24)&0xFF;
    }
    for(size_t idx=res_n;idx<pad_n;idx++) for(int p=0;p<4;p++) lanes[p][idx]=0;
    size_t pos=36;
    for(int p=0;p<4;p++){ size_t sz=tans10_compress(lanes[p],pad_n,out+pos,scratch); uint32_t s32=(uint32_t)sz; memcpy(out+20+4*p,&s32,4); pos+=sz; }
    memset(out+pos,0,16); return pos;
}

static void decode_mode5_f32_ar(const uint8_t *in, size_t n_floats, float *x_out, uint8_t *work) {
    float a,b,c; memcpy(&a,in,4); memcpy(&b,in+4,4); memcpy(&c,in+8,4); memcpy(&x_out[0],in+12,4); memcpy(&x_out[1],in+16,4);
    size_t res_n=n_floats-2, pad_n=(res_n+7)&~7ULL;
    uint8_t *lanes[4]={work, work+pad_n, work+2*pad_n, work+3*pad_n};
    const uint8_t *pszb=in+20; size_t pos=36;
    for(int p=0;p<4;p++){ uint32_t psz; memcpy(&psz,pszb+4*p,4); tans10_decompress(in+pos,pad_n,lanes[p]); pos+=psz; }
    for(size_t i=2;i<n_floats;i++){
        float pred=canon_pred(fmaf(a,x_out[i-1],fmaf(b,x_out[i-2],c)));
        size_t idx=i-2;
        uint32_t zz=(uint32_t)lanes[0][idx]|((uint32_t)lanes[1][idx]<<8)|((uint32_t)lanes[2][idx]<<16)|((uint32_t)lanes[3][idx]<<24);
        x_out[i]=u32_to_f32(inv_phi_f32((int32_t)((uint32_t)phi_f32(f32_to_u32(pred))+(uint32_t)unzigzag32(zz))));
    }
}

static uint32_t detect_rgb_width(const uint8_t *img, size_t N) {
    if(N%3!=0||N<192) return 0;
    size_t npix=N/3; static const uint32_t cw[]={32,48,64,96,128,160,192,256,320,384,512,640,768,1024};
    uint32_t bw=0; double bs=1e18;
    for(size_t ci=0;ci<sizeof(cw)/sizeof(cw[0]);ci++){
        uint32_t W=cw[ci]; if(npix%W!=0||npix/W<8) continue;
        size_t H=npix/W, my=H>32?32:H; uint64_t dv=0, cnt=0;
        for(size_t y=1;y<my;y++) for(size_t x=0;x<W;x++){ dv+=abs((int)img[3*(y*W+x)+1]-(int)img[3*((y-1)*W+x)+1]); cnt++; }
        double sc=(double)dv/(double)cnt; if(sc<bs){ bs=sc; bw=W; }
    }
    return (bs<25.0)?bw:0;
}

static size_t encode_mode3_rgb2d(const uint8_t *img, uint32_t W, uint32_t H, uint8_t *out, uint8_t *work) {
    size_t npix=(size_t)W*H, pad_n=(npix+7)&~7ULL;
    uint8_t *ch[3]={work,work+pad_n,work+2*pad_n}, *res[3]={work+3*pad_n,work+4*pad_n,work+5*pad_n}, *scratch=work+6*pad_n;
    for(size_t i=0;i<npix;i++){ uint8_t R=img[3*i],G=img[3*i+1],B=img[3*i+2]; ch[0][i]=G; ch[1][i]=(uint8_t)(R-G); ch[2][i]=(uint8_t)(B-G); }
    for(int c=0;c<3;c++){
        const uint8_t *p=ch[c]; uint8_t *r=res[c];
        for(uint32_t y=0;y<H;y++) for(uint32_t x=0;x<W;x++){
            uint8_t a=x>0?p[y*W+x-1]:0, b=y>0?p[(y-1)*W+x]:0, d=(x>0&&y>0)?p[(y-1)*W+x-1]:0;
            uint8_t pred=(d>=(a>b?a:b))?(a<b?a:b):((d<=(a<b?a:b))?(a>b?a:b):(uint8_t)((int)a+(int)b-(int)d));
            r[y*W+x]=(uint8_t)(p[y*W+x]-pred);
        }
        for(size_t idx=npix;idx<pad_n;idx++) r[idx]=0;
    }
    memcpy(out,&W,4); memcpy(out+4,&H,4); uint32_t *csz=(uint32_t*)(out+8); size_t pos=20;
    for(int c=0;c<3;c++){ size_t sz=tans10_compress(res[c],pad_n,out+pos,scratch); csz[c]=(uint32_t)sz; pos+=sz; }
    memset(out+pos,0,16); return pos;
}

static void decode_mode3_rgb2d(const uint8_t *in, uint8_t *img_out, uint8_t *work) {
    uint32_t W,H; memcpy(&W,in,4); memcpy(&H,in+4,4);
    size_t npix=(size_t)W*H, pad_n=(npix+7)&~7ULL;
    uint8_t *ch[3]={work,work+pad_n,work+2*pad_n}, *res[3]={work+3*pad_n,work+4*pad_n,work+5*pad_n};
    const uint32_t *csz=(const uint32_t*)(in+8); size_t pos=20;
    for(int c=0;c<3;c++){
        tans10_decompress(in+pos,pad_n,res[c]); pos+=csz[c];
        uint8_t *p=ch[c]; const uint8_t *r=res[c];
        for(uint32_t y=0;y<H;y++) for(uint32_t x=0;x<W;x++){
            uint8_t a=x>0?p[y*W+x-1]:0, b=y>0?p[(y-1)*W+x]:0, d=(x>0&&y>0)?p[(y-1)*W+x-1]:0;
            uint8_t pred=(d>=(a>b?a:b))?(a<b?a:b):((d<=(a<b?a:b))?(a>b?a:b):(uint8_t)((int)a+(int)b-(int)d));
            p[y*W+x]=(uint8_t)(pred+r[y*W+x]);
        }
    }
    for(size_t i=0;i<npix;i++){ uint8_t G=ch[0][i]; img_out[3*i]=(uint8_t)(G+ch[1][i]); img_out[3*i+1]=G; img_out[3*i+2]=(uint8_t)(G+ch[2][i]); }
}

static size_t xeno_compress_auto(const uint8_t *in, size_t N, uint8_t *out, uint8_t *mode_used) {
    uint32_t counts[256]={0}; size_t ascii_cnt=0;
    for(size_t i=0;i<N;i++){ uint8_t b=in[i]; counts[b]++; if((b>=32&&b<=126)||b=='\n'||b=='\r'||b=='\t') ascii_cnt++; }
    int K=0; for(int s=0;s<256;s++) if(counts[s]>0) K++;
    double H0=0.0; for(int s=0;s<256;s++) if(counts[s]>0){ double p=(double)counts[s]/N; H0-=p*log2(p); }
    uint8_t *cand=malloc(N*2+4096), *work=malloc(N*6+65536);
    size_t best_sz=N; uint8_t best_mode=0;

    if (K<=16) {
        size_t sz=encode_mode1_small_alpha(in,N,cand);
        if(sz>0&&sz<best_sz){ best_sz=sz; best_mode=1; memcpy(out+9,cand,sz); }
    } else if ((double)ascii_cnt/N > 0.85) {
        size_t sz=encode_mode4_xeno_bwt(in,N,cand);
        if(sz>0&&sz<best_sz){ best_sz=sz; best_mode=4; memcpy(out+9,cand,sz); }
    } else {
        uint32_t W=detect_rgb_width(in,N);
        if (W>0) {
            size_t sz=encode_mode3_rgb2d(in,W,(uint32_t)((N/3)/W),cand,work);
            if(sz>0&&sz<best_sz){ best_sz=sz; best_mode=3; memcpy(out+9,cand,sz); }
        }
        if (N>=32 && N%4==0 && best_mode==0) {
            size_t n4=N/4, probe=n4>512?512:n4;
            const float *xf=(const float*)in; const int32_t *xi=(const int32_t*)in;
            double f_ok=0, f_sm=0, i_sm=0;
            for(size_t i=1;i<probe;i++){
                float v0=xf[i-1],v1=xf[i];
                if(isfinite(v0)&&isfinite(v1)&&fabsf(v1)>1e-12f&&fabsf(v1)<1e12f) f_ok++;
                f_sm+=fabsf(v1-v0); i_sm+=fabs((double)xi[i]-(double)xi[i-1]);
            }
            if(f_ok>0.9*(probe-1)&&f_sm<1e6*probe&&i_sm>1e5*probe){
                size_t sz=encode_mode5_f32_ar(xf,n4,cand,work);
                if(sz<best_sz){ best_sz=sz; best_mode=5; memcpy(out+9,cand,sz); }
            } else {
                size_t sz=encode_mode2_i32_ar(xi,n4,cand,work);
                if(sz<best_sz){ best_sz=sz; best_mode=2; memcpy(out+9,cand,sz); }
            }
        }
        if (best_mode==0 && H0<7.90) {
            size_t sz=encode_mode4_xeno_bwt(in,N,cand);
            if(sz>0&&sz<best_sz){ best_sz=sz; best_mode=4; memcpy(out+9,cand,sz); }
        }
    }
    if (best_mode==0) { memcpy(out+9,in,N); best_sz=N; }
    out[0]='X'; out[1]='N'; out[2]='2'; out[3]='7'; out[4]=best_mode;
    uint32_t n32=(uint32_t)N; memcpy(out+5,&n32,4); *mode_used=best_mode;
    free(cand); free(work); return 9+best_sz;
}

static size_t xeno_decompress_auto(const uint8_t *in, size_t clen, uint8_t *out) {
    if(clen<9||in[0]!='X'||in[1]!='N'||in[2]!='2'||in[3]!='7') return 0;
    uint8_t mode=in[4]; uint32_t orig_n=0; memcpy(&orig_n,in+5,4);
    const uint8_t *payload=in+9; size_t plen=clen-9;
    uint8_t *work=malloc((size_t)orig_n*6+65536);
    if(mode==0) memcpy(out,payload,orig_n);
    else if(mode==1) decode_mode1_small_alpha(payload,plen,orig_n,out);
    else if(mode==2) decode_mode2_i32_ar(payload,orig_n/4,(int32_t*)out,work);
    else if(mode==3) decode_mode3_rgb2d(payload,out,work);
    else if(mode==4) decode_mode4_xeno_bwt(payload,plen,out);
    else if(mode==5) decode_mode5_f32_ar(payload,orig_n/4,(float*)out,work);
    free(work); return orig_n;
}

// ============================================================================
// 5. MODE 6a : XENO-CPU v6 (tANS 11-bit + BMI2 zero-gap + AVX2 Weight-Plane)
// ============================================================================
#define TLOG11 11
#define L11 (1u << TLOG11)
#define SPREAD11 ((L11 >> 1) + (L11 >> 3) + 3)
#define SUB_ELEMS_V6 8192

typedef struct {
    uint32_t dec_table[L11];
    uint16_t enc_table[L11];
    int32_t  enc_deltaNbBits[256];
    int32_t  enc_deltaFindState[256];
} Tans11Tables;

static void build_tans11_enc(const uint16_t norm[256], Tans11Tables *t) {
    uint8_t ts[L11]; uint32_t pos=0;
    for(int s=0;s<256;s++) for(uint16_t k=0;k<norm[s];k++){ ts[pos]=(uint8_t)s; pos=(pos+SPREAD11)&(L11-1); }
    uint32_t tot=0, ss[256], ns[256];
    for(int s=0;s<256;s++){ ss[s]=tot; tot+=norm[s]; ns[s]=norm[s]; }
    for(uint32_t i=0;i<L11;i++){ uint8_t s=ts[i]; t->enc_table[ss[s]+(ns[s]++-norm[s])]=(uint16_t)(L11+i); }
    for(int s=0;s<256;s++){
        uint32_t f=norm[s]; if(!f){ t->enc_deltaNbBits[s]=0; t->enc_deltaFindState[s]=0; continue; }
        int m=TLOG11-(bitlen32(f)-1); t->enc_deltaNbBits[s]=(m<<16)-(int)(f<<m); t->enc_deltaFindState[s]=(int)ss[s]-(int)f;
    }
}

static inline void build_tans11_dec(const uint16_t norm[256], uint32_t dec_table[L11]) {
    uint8_t ts[L11]; uint32_t pos=0;
    for(int s=0;s<256;s++){ uint16_t f=norm[s]; if(!f)continue; for(uint16_t k=0;k<f;k++){ ts[pos]=(uint8_t)s; pos=(pos+SPREAD11)&(L11-1); } }
    uint32_t ns[256]; for(int s=0;s<256;s++) ns[s]=norm[s];
    for(uint32_t i=0;i<L11;i++){
        uint8_t s=ts[i]; uint32_t sub=ns[s]++; uint32_t nb=TLOG11-(bitlen32(sub)-1);
        dec_table[i]=(((sub<<nb)-L11)<<20)|(nb<<16)|(uint32_t)s;
    }
}

static void avx2_split_bf16(const uint16_t *restrict w, uint8_t *restrict exp_out, uint8_t *restrict sm_out, size_t n) {
    const __m256i mff=_mm256_set1_epi16(0x00FF), m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F);
    for(size_t i=0;i+32<=n;i+=32){
        __m256i w0=_mm256_loadu_si256((const __m256i*)(w+i)), w1=_mm256_loadu_si256((const __m256i*)(w+i+16));
        _mm256_storeu_si256((__m256i*)(exp_out+i), _mm256_permute4x64_epi64(_mm256_packus_epi16(
            _mm256_and_si256(_mm256_srli_epi16(w0,7),mff),_mm256_and_si256(_mm256_srli_epi16(w1,7),mff)),0xD8));
        _mm256_storeu_si256((__m256i*)(sm_out+i), _mm256_permute4x64_epi64(_mm256_packus_epi16(
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w0,8),m80),_mm256_and_si256(w0,m7f)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w1,8),m80),_mm256_and_si256(w1,m7f))),0xD8));
    }
}

static inline void avx2_merge_bf16(const uint8_t *restrict exp_in, const uint8_t *restrict sm_in, uint16_t *restrict w_out, size_t n) {
    const __m256i m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F);
    for(size_t i=0;i+32<=n;i+=32){
        __m256i e=_mm256_loadu_si256((const __m256i*)(exp_in+i)), s=_mm256_loadu_si256((const __m256i*)(sm_in+i));
        __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(e)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(e,1));
        __m256i sl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(s)), sh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(s,1));
        _mm256_storeu_si256((__m256i*)(w_out+i), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_and_si256(sl,m7f))));
        _mm256_storeu_si256((__m256i*)(w_out+i+16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh,m80),8),_mm256_or_si256(_mm256_slli_epi16(eh,7),_mm256_and_si256(sh,m7f))));
    }
}

static size_t encode_subtile_v6(const uint8_t *restrict exp_in, uint32_t n_elems, const Tans11Tables *restrict t, uint8_t *restrict out_buf, uint8_t *restrict scratch_rev) {
    uint32_t lane_n=n_elems/LANES;
    uint16_t *hdrs=(uint16_t*)out_buf, *lens=(uint16_t*)(out_buf+16);
    uint8_t *so=out_buf+32; size_t ts=0;
    for(int l=0;l<LANES;l++){
        uint32_t st=L11; uint64_t bb=0; int bc=0; uint8_t *rev=scratch_rev+(size_t)l*(lane_n+16); uint32_t rp=0;
        for(int32_t step=(int32_t)lane_n-1;step>=0;step--){
            uint8_t s=exp_in[(uint32_t)step*LANES+l];
            uint32_t nb=(uint32_t)((int32_t)st+t->enc_deltaNbBits[s])>>16;
            bb=(bb<<nb)|(st&((1u<<nb)-1u)); bc+=(int)nb;
            while(bc>=8){ bc-=8; rev[rp++]=(uint8_t)((bb>>bc)&0xFF); bb&=(1ULL<<bc)-1ULL; }
            st=t->enc_table[t->enc_deltaFindState[s]+(int32_t)(st>>nb)];
        }
        uint32_t ibp=0, sl=0;
        if(bc>0){ so[ts+sl++]=(uint8_t)((bb<<(8-bc))&0xFF); ibp=(uint32_t)(8-bc); }
        for(int32_t k=(int32_t)rp-1;k>=0;k--) so[ts+sl++]=rev[k];
        hdrs[l]=(uint16_t)(((st-L11)&0x7FF)|((ibp&7u)<<11)); lens[l]=(uint16_t)sl; ts+=sl;
    }
    return 32+ts;
}

static inline void decode_subtile_v6_8lanes(const uint8_t *restrict in_buf, uint32_t n_elems, const uint32_t *restrict tbl, uint8_t *restrict exp_out) {
    const uint16_t *hdrs=(const uint16_t*)in_buf, *lens=(const uint16_t*)(in_buf+16);
    const uint8_t *ptrs[LANES], *cur=in_buf+32; uint32_t st[LANES], bp[LANES];
    for(int l=0;l<LANES;l++){ ptrs[l]=cur; cur+=lens[l]; st[l]=hdrs[l]&0x7FF; bp[l]=(hdrs[l]>>11)&7; }
    uint32_t lane_n=n_elems/LANES, step=0;
    while(step+5<=lane_n){
        uint64_t w0=*(const uint64_t*)ptrs[0], w1=*(const uint64_t*)ptrs[1], w2=*(const uint64_t*)ptrs[2], w3=*(const uint64_t*)ptrs[3];
        uint64_t w4=*(const uint64_t*)ptrs[4], w5=*(const uint64_t*)ptrs[5], w6=*(const uint64_t*)ptrs[6], w7=*(const uint64_t*)ptrs[7];
        #pragma GCC unroll 5
        for(int k=0;k<5;k++){
            uint32_t e0=tbl[st[0]],e1=tbl[st[1]],e2=tbl[st[2]],e3=tbl[st[3]],e4=tbl[st[4]],e5=tbl[st[5]],e6=tbl[st[6]],e7=tbl[st[7]];
            *(uint64_t*)(exp_out+(step+k)*8)=((uint64_t)(uint8_t)e0)|((uint64_t)(uint8_t)e1<<8)|((uint64_t)(uint8_t)e2<<16)|((uint64_t)(uint8_t)e3<<24)|
                ((uint64_t)(uint8_t)e4<<32)|((uint64_t)(uint8_t)e5<<40)|((uint64_t)(uint8_t)e6<<48)|((uint64_t)(uint8_t)e7<<56);
            uint32_t n0=(e0>>16)&0xF,n1=(e1>>16)&0xF,n2=(e2>>16)&0xF,n3=(e3>>16)&0xF,n4=(e4>>16)&0xF,n5=(e5>>16)&0xF,n6=(e6>>16)&0xF,n7=(e7>>16)&0xF;
            st[0]=(e0>>20)+(uint32_t)_bzhi_u64(w0>>bp[0],n0); bp[0]+=n0; st[1]=(e1>>20)+(uint32_t)_bzhi_u64(w1>>bp[1],n1); bp[1]+=n1;
            st[2]=(e2>>20)+(uint32_t)_bzhi_u64(w2>>bp[2],n2); bp[2]+=n2; st[3]=(e3>>20)+(uint32_t)_bzhi_u64(w3>>bp[3],n3); bp[3]+=n3;
            st[4]=(e4>>20)+(uint32_t)_bzhi_u64(w4>>bp[4],n4); bp[4]+=n4; st[5]=(e5>>20)+(uint32_t)_bzhi_u64(w5>>bp[5],n5); bp[5]+=n5;
            st[6]=(e6>>20)+(uint32_t)_bzhi_u64(w6>>bp[6],n6); bp[6]+=n6; st[7]=(e7>>20)+(uint32_t)_bzhi_u64(w7>>bp[7],n7); bp[7]+=n7;
        }
        for(int l=0;l<LANES;l++){ ptrs[l]+=(bp[l]>>3); bp[l]&=7; }
        step+=5;
    }
    if(step<lane_n){
        uint64_t wins[LANES]; for(int l=0;l<LANES;l++) wins[l]=*(const uint64_t*)ptrs[l];
        while(step<lane_n){
            uint64_t pk=0;
            for(int l=0;l<LANES;l++){ uint32_t e=tbl[st[l]]; pk|=((uint64_t)(uint8_t)e)<<(l*8); uint32_t nb=(e>>16)&0xF; st[l]=(e>>20)+(uint32_t)_bzhi_u64(wins[l]>>bp[l],nb); bp[l]+=nb; }
            *(uint64_t*)(exp_out+step*8)=pk; step++;
        }
    }
}

// ============================================================================
// 6. MODE 6b : XENO-SIMD v7 (AVX2 vpshufb Top-15 + XENO-GEMV v7)
// ============================================================================
#define BLK_ELEMS 16384
typedef struct { uint8_t lut16[16]; uint32_t n_exc, exc_off, total_bytes; } __attribute__((packed)) XenoV7Hdr;
typedef struct { uint16_t idx; uint8_t exp_val; } __attribute__((packed)) XenoV7Exc;

static size_t encode_v7_block_avx2(const uint16_t *restrict w, uint8_t *restrict out, const uint8_t lut16[16], const __m256i v_lut[15]) {
    XenoV7Hdr *hdr=(XenoV7Hdr*)out; memcpy(hdr->lut16, lut16, 16);
    uint8_t *nib_out=out+sizeof(XenoV7Hdr), *sm_out=nib_out+(BLK_ELEMS/2);
    XenoV7Exc *exc_out=(XenoV7Exc*)(sm_out+BLK_ELEMS); uint32_t n_exc=0;
    const __m256i mff=_mm256_set1_epi16(0x00FF), m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F), v15=_mm256_set1_epi8(15);
    for(uint32_t i=0;i<BLK_ELEMS;i+=32){
        __m256i w0=_mm256_loadu_si256((const __m256i*)(w+i)), w1=_mm256_loadu_si256((const __m256i*)(w+i+16));
        __m256i exp32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(_mm256_srli_epi16(w0,7),mff),_mm256_and_si256(_mm256_srli_epi16(w1,7),mff)),0xD8);
        __m256i sm32=_mm256_permute4x64_epi64(_mm256_packus_epi16(
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w0,8),m80),_mm256_and_si256(w0,m7f)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w1,8),m80),_mm256_and_si256(w1,m7f))),0xD8);
        _mm256_storeu_si256((__m256i*)(sm_out+i), sm32);
        __m256i matched=_mm256_setzero_si256(), acc=_mm256_setzero_si256();
        #pragma GCC unroll 15
        for(int k=0;k<15;k++){ __m256i eq=_mm256_cmpeq_epi8(exp32,v_lut[k]); matched=_mm256_or_si256(matched,eq); acc=_mm256_or_si256(acc,_mm256_and_si256(eq,_mm256_set1_epi8((char)k))); }
        __m256i codes32=_mm256_or_si256(acc,_mm256_andnot_si256(matched,v15));
        uint32_t em=(uint32_t)(~_mm256_movemask_epi8(matched));
        if(__builtin_expect(em!=0,0)){ uint8_t te[32]; _mm256_storeu_si256((__m256i*)te,exp32);
            while(em){ int b=__builtin_ctz(em); exc_out[n_exc].idx=(uint16_t)(i+b); exc_out[n_exc].exp_val=te[b]; n_exc++; em&=em-1; } }
        _mm_storeu_si128((__m128i*)(nib_out+(i>>1)), _mm_or_si128(_mm256_castsi256_si128(codes32), _mm_slli_epi16(_mm256_extracti128_si256(codes32,1),4)));
    }
    hdr->n_exc=n_exc; hdr->exc_off=(uint32_t)(sizeof(XenoV7Hdr)+(BLK_ELEMS/2)+BLK_ELEMS);
    hdr->total_bytes=hdr->exc_off+n_exc*(uint32_t)sizeof(XenoV7Exc); return hdr->total_bytes;
}

static inline void decode_v7_block_avx2(const uint8_t *restrict in, uint16_t *restrict w_out) {
    const XenoV7Hdr *hdr=(const XenoV7Hdr*)in; const uint8_t *nib_in=in+sizeof(XenoV7Hdr), *sm_in=nib_in+(BLK_ELEMS/2);
    __m256i lut256=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)hdr->lut16));
    const __m128i m0f=_mm_set1_epi8(0x0F); const __m256i m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F);
    for(uint32_t i=0;i<BLK_ELEMS;i+=32){
        __m128i nibs=_mm_loadu_si128((const __m128i*)(nib_in+(i>>1)));
        __m256i exp32=_mm256_shuffle_epi8(lut256,_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nibs,4),m0f),_mm_and_si128(nibs,m0f)));
        __m256i sm32=_mm256_loadu_si256((const __m256i*)(sm_in+i));
        __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32,1));
        __m256i sl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32)), sh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32,1));
        _mm256_storeu_si256((__m256i*)(w_out+i), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_and_si256(sl,m7f))));
        _mm256_storeu_si256((__m256i*)(w_out+i+16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh,m80),8),_mm256_or_si256(_mm256_slli_epi16(eh,7),_mm256_and_si256(sh,m7f))));
    }
    if(__builtin_expect(hdr->n_exc>0,0)){
        const XenoV7Exc *exc=(const XenoV7Exc*)(in+hdr->exc_off);
        for(uint32_t k=0;k<hdr->n_exc;k++){ uint16_t idx=exc[k].idx, s=sm_in[idx]; w_out[idx]=(uint16_t)(((s&0x80)<<8)|((uint16_t)exc[k].exp_val<<7)|(s&0x7F)); }
    }
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo); lo=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,lo); lo=_mm_add_ss(lo,shuf); return _mm_cvtss_f32(lo);
}
static inline float bf16_to_f32(uint16_t b) { uint32_t u=(uint32_t)b<<16; float f; memcpy(&f,&u,4); return f; }

static void fused_gemv_v7_block(const uint8_t *restrict in, const float *restrict x, uint32_t cols, float *restrict y_rows) {
    const XenoV7Hdr *hdr=(const XenoV7Hdr*)in; const uint8_t *nib_in=in+sizeof(XenoV7Hdr), *sm_in=nib_in+(BLK_ELEMS/2);
    __m256i lut256=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)hdr->lut16));
    const __m128i m0f=_mm_set1_epi8(0x0F); const __m256i m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F);
    uint32_t rows=BLK_ELEMS/cols;
    for(uint32_t r=0;r<rows;r++){
        uint32_t base=r*cols;
        __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps(),a2=_mm256_setzero_ps(),a3=_mm256_setzero_ps();
        for(uint32_t c=0;c<cols;c+=32){
            uint32_t i=base+c;
            __m128i nibs=_mm_loadu_si128((const __m128i*)(nib_in+(i>>1)));
            __m256i exp32=_mm256_shuffle_epi8(lut256,_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nibs,4),m0f),_mm_and_si128(nibs,m0f)));
            __m256i sm32=_mm256_loadu_si256((const __m256i*)(sm_in+i));
            __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32,1));
            __m256i sl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32)), sh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32,1));
            __m256i wl=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_and_si256(sl,m7f)));
            __m256i wh=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh,m80),8),_mm256_or_si256(_mm256_slli_epi16(eh,7),_mm256_and_si256(sh,m7f)));
            a0=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wl)),16)),_mm256_loadu_ps(x+c),a0);
            a1=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wl,1)),16)),_mm256_loadu_ps(x+c+8),a1);
            a2=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wh)),16)),_mm256_loadu_ps(x+c+16),a2);
            a3=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wh,1)),16)),_mm256_loadu_ps(x+c+24),a3);
        }
        y_rows[r]=hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3)));
    }
    if(__builtin_expect(hdr->n_exc>0,0)){
        const XenoV7Exc *exc=(const XenoV7Exc*)(in+hdr->exc_off);
        for(uint32_t k=0;k<hdr->n_exc;k++){
            uint16_t idx=exc[k].idx; uint32_t r=idx/cols, c=idx%cols; uint16_t s=sm_in[idx];
            uint16_t wd=(uint16_t)(((s&0x80)<<8)|((uint16_t)hdr->lut16[15]<<7)|(s&0x7F));
            uint16_t wt=(uint16_t)(((s&0x80)<<8)|((uint16_t)exc[k].exp_val<<7)|(s&0x7F));
            y_rows[r]+=(bf16_to_f32(wt)-bf16_to_f32(wd))*x[c];
        }
    }
}

// ============================================================================
// 7. AUTO-TEST INTEGRAL DE VALIDATION (Modes 0..6b)
// ============================================================================
int main(void) {
    // 1) Auto-Router Modes 0..5
    uint8_t dna[8000], comp[16384], rec[8000], mode=0;
    const char b[4]={'A','C','G','T'}; for(int i=0;i<8000;i++) dna[i]=b[(i*7+i/13)&3];
    size_t csz = xeno_compress_auto(dna, 8000, comp, &mode);
    xeno_decompress_auto(comp, csz, rec);
    printf("[XENO-2765-C Auto m=%u] 8000B -> %zu B | memcmp=%s\n", mode, csz, memcmp(dna,rec,8000)==0?"OK":"FAIL");

    // 2) Mode 6a XENO-CPU v6 (tANS 11-bit + BMI2)
    uint16_t w[SUB_ELEMS_V6], wrec6[SUB_ELEMS_V6];
    uint8_t exp_b[SUB_ELEMS_V6], sm_b[SUB_ELEMS_V6], dec_exp[SUB_ELEMS_V6];
    for(int i=0;i<SUB_ELEMS_V6;i++) w[i]=(uint16_t)(((118+(i%14))<<7)|(i&0x7F));
    avx2_split_bf16(w, exp_b, sm_b, SUB_ELEMS_V6);
    uint32_t cnt[256]={0}; for(int i=0;i<SUB_ELEMS_V6;i++) cnt[exp_b[i]]++;
    uint16_t norm[256]; norm_tlog(cnt, norm, L11);
    Tans11Tables t11; build_tans11_enc(norm, &t11); build_tans11_dec(norm, t11.dec_table);
    uint8_t csub[SUB_ELEMS_V6*2], scratch[SUB_ELEMS_V6*2];
    memset(csub, 0, sizeof(csub));
    size_t ssz = encode_subtile_v6(exp_b, SUB_ELEMS_V6, &t11, csub, scratch);
    decode_subtile_v6_8lanes(csub, SUB_ELEMS_V6, t11.dec_table, dec_exp);
    avx2_merge_bf16(dec_exp, sm_b, wrec6, SUB_ELEMS_V6);
    printf("[Mode 6a XENO-v6 tANS] %zu B exp + %d B sm | memcmp=%s\n", ssz, SUB_ELEMS_V6, memcmp(w,wrec6,sizeof(w))==0?"OK":"FAIL");

    // 3) Mode 6b XENO-SIMD v7 (vpshufb + GEMV)
    uint16_t w7[BLK_ELEMS], wrec7[BLK_ELEMS];
    for(int i=0;i<BLK_ELEMS;i++) w7[i]=(uint16_t)(((118+(i%16))<<7)|(i&0x7F)); // inclut 1 exception volontaire!
    uint8_t lut16[16]={0}; __m256i vl[15];
    for(int k=0;k<15;k++){ lut16[k]=(uint8_t)(118+k); vl[k]=_mm256_set1_epi8((char)lut16[k]); }
    uint8_t cblk[BLK_ELEMS*5 + 64]; // worst case of one v7 block, not 2*n+margin
    size_t bsz = encode_v7_block_avx2(w7, cblk, lut16, vl);
    decode_v7_block_avx2(cblk, wrec7);
    float x[2048], y_fused[8]={0}, y_ref[8]={0};
    for(int i=0;i<2048;i++) x[i]=0.01f*(float)sin(i);
    for(int r=0;r<8;r++) for(int c=0;c<2048;c++) y_ref[r]+=bf16_to_f32(w7[r*2048+c])*x[c];
    fused_gemv_v7_block(cblk, x, 2048, y_fused);
    double md=0; for(int r=0;r<8;r++){ double d=fabs(y_ref[r]-y_fused[r]); if(d>md) md=d; }
    printf("[Mode 6b XENO-v7 vpshufb+GEMV] %zu B (%.2f%%) | memcmp=%s | max_diff=%.2e\n",
           bsz, 100.0*bsz/(BLK_ELEMS*2), memcmp(w7,wrec7,sizeof(w7))==0?"OK":"FAIL", md);
    return 0;
}
