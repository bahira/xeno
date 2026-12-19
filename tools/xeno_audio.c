// xeno_audio.c - WAV-aware lossless audio codec: FLAC-style prediction with a
// per-block choice between partitioned Rice and the XENO auto-router.
//
//   xeno_audio c in.wav out.xna    compress
//   xeno_audio d in.xna out.wav    decompress (bit for bit)
//   xeno_audio t in.wav           roundtrip proof + baseline XENO on the raw wav
//   xeno_audio i in.xna           info
//
// Container XNA3 keeps the WAV header/trailer verbatim, so the decoded file is
// byte-identical to the input. Per plane, per BLOCK frames: wasted-bit shift,
// a predictor (FLAC fixed order 0..4, or LPC via Levinson-Durbin up to order 32,
// whichever has the smallest sum |residual|), then the int32 residual stream is
// coded either with the XENO auto-router or with Rice (optimal k), whichever is
// smaller.
//
// Stereo (bits <= 24) is stored per block either as L/R or as mid/side
// (S = L - R, M = R + (S >> 1)), whichever encodes smaller; the choice is one
// flag bit (bit 7 of the first plane's t byte), so old streams decode as L/R.
//
// Build (from XENO-2765):
//   gcc -O3 -mavx2 -mbmi2 -mfma -fopenmp tools/xeno_audio.c -I core -o xeno_audio -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "xeno_core.h"
#include "../tests/sha256mini.h"

#define BLOCK 4096
static const char MAGIC[4] = {'X','N','A','3'};

static void sha_buf(const uint8_t *p, size_t n, uint8_t out[32]){
    sha256_ctx c; sha256_init(&c); if(n) sha256_update(&c, p, n); sha256_final(&c, out);
}
static void sha_mismatch(const uint8_t want[32], const uint8_t got[32]){
    char e[65], g[65];
    sha256_hex(want, e); sha256_hex(got, g);
    fprintf(stderr, "xeno_audio: SHA-256 mismatch (corrupted stream): expected %s got %s\n", e, g);
    exit(1);
}

static uint16_t rd16(const uint8_t *p){ return (uint16_t)(p[0] | p[1]<<8); }
static uint32_t rd32(const uint8_t *p){ return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24; }
static void wr16(uint8_t *p, uint16_t v){ p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); }
static void wr32(uint8_t *p, uint32_t v){ p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); p[3]=(uint8_t)(v>>24); }

static uint8_t *slurp(const char *path, size_t *n){
    FILE *f = fopen(path, "rb"); if(!f){ perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)sz + 1);
 if(!b){ fprintf(stderr, "OOM\n"); exit(1); }
    if(!b || fread(b, 1, (size_t)sz, f) != (size_t)sz){ fprintf(stderr, "read failed: %s\n", path); exit(1); }
    fclose(f); *n = (size_t)sz; return b;
}
static void spit(const char *path, const uint8_t *b, size_t n){
    FILE *f = fopen(path, "wb"); if(!f){ perror(path); exit(1); }
    if(n && fwrite(b, 1, n, f) != n){ fprintf(stderr, "write failed: %s\n", path); exit(1); }
    fclose(f);
}

typedef struct { uint16_t fmt, ch, bits; uint32_t rate, nframes; size_t data_off, data_len; int ok; } Wav;

static Wav wav_parse(const uint8_t *b, size_t n){
    Wav w; memset(&w, 0, sizeof w);
    if(n < 44 || memcmp(b, "RIFF", 4) || memcmp(b + 8, "WAVE", 4)) return w;
    size_t off = 12; int have_fmt = 0;
    while(off + 8 <= n){
        const uint8_t *id = b + off; uint32_t sz = rd32(b + off + 4);
        size_t avail = n - off - 8;
        if(sz > avail) sz = (uint32_t)avail;
        if(!memcmp(id, "fmt ", 4) && sz >= 16){
            w.fmt = rd16(b + off + 8); w.ch = rd16(b + off + 10);
            w.rate = rd32(b + off + 12); w.bits = rd16(b + off + 22);
            if(w.fmt == 0xFFFE && sz >= 40) w.fmt = rd16(b + off + 8 + 24); // PCM GUID
            have_fmt = 1;
        } else if(!memcmp(id, "data", 4)){
            w.data_off = off + 8; w.data_len = sz;
        }
        off += 8 + sz + (sz & 1);
    }
    int bps = w.bits / 8;
    if(have_fmt && w.data_len && w.ch && bps >= 1 && bps <= 4 && w.fmt == 1){
        w.nframes = (uint32_t)(w.data_len / ((size_t)w.ch * bps));
        w.ok = 1;
    }
    return w;
}

static int32_t get_sample(const uint8_t *p, int bits){
    switch(bits){
        case 8:  return (int32_t)p[0] - 128;
        case 16: return (int16_t)rd16(p);
        case 24: { uint32_t v = (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16;
                   if(v & 0x800000u) v |= 0xFF000000u; return (int32_t)v; }
        case 32: return (int32_t)rd32(p);
    }
    return 0;
}
static void put_sample(uint8_t *p, int bits, int32_t v){
    switch(bits){
        case 8:  p[0] = (uint8_t)(v + 128); break;
        case 16: wr16(p, (uint16_t)v); break;
        case 24: p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); break;
        case 32: wr32(p, (uint32_t)v); break;
    }
}

static inline int32_t sub_wrap(int32_t a, int32_t b){ return (int32_t)((uint32_t)a - (uint32_t)b); }
static inline int32_t add_wrap(int32_t a, int32_t b){ return (int32_t)((uint32_t)a + (uint32_t)b); }

// Fixed FLAC-style predictors (order 0..4) and LPC (Levinson-Durbin, order <= 32).
#define MAX_LPC 32
#define LPC_SHIFT 15
static int32_t pred(const int32_t *x, size_t i, int k){
    int64_t v;
    switch(k){
        case 0: return 0;
        case 1: return x[i-1];
        case 2: v = 2LL*x[i-1] - x[i-2]; break;
        case 3: v = 3LL*x[i-1] - 3LL*x[i-2] + x[i-3]; break;
        case 4: v = 4LL*x[i-1] - 6LL*x[i-2] + 4LL*x[i-3] - x[i-4]; break;
        default: return 0;
    }
    return (int32_t)v;
}
static int32_t lpc_pred(const int32_t *x, size_t i, const int32_t *q, int k){
    int64_t acc = 0;
    for(int j = 1; j <= k; j++) acc += (int64_t)q[j-1] * x[i-j];
    return (int32_t)(acc >> LPC_SHIFT);
}
// Levinson-Durbin on the block; quantized Q15 coefficients. 0 on failure.
static int lpc_coeffs(const int32_t *x, size_t n, int order, int32_t *q){
    double ac[MAX_LPC+1] = {0}, a[MAX_LPC+1] = {0}, tmp[MAX_LPC+1], e;
    if(order > MAX_LPC || (size_t)order >= n) return 0;
    // Tukey(0.5) window, as FLAC does: block edges must not skew the LPC fit.
    double *wx = malloc(n * sizeof *wx); if(!wx) return 0;
    if(!wx) return 0;
    for(size_t i = 0; i < n; i++){
        double t = (double)i / (double)(n - 1), wv = 1.0;
        if(t < 0.25)      wv = 0.5 * (1.0 + cos(3.14159265358979323846 * (4.0 * t - 1.0)));
        else if(t > 0.75) wv = 0.5 * (1.0 + cos(3.14159265358979323846 * (4.0 * t - 3.0)));
        wx[i] = (double)x[i] * wv;
    }
    for(int lag = 0; lag <= order; lag++){
        double s = 0;
        for(size_t i = (size_t)lag; i < n; i++) s += wx[i] * wx[i-lag];
        ac[lag] = s;
    }
    free(wx);
    if(ac[0] <= 0) return 0;
    e = ac[0]; a[0] = 1;
    for(int i = 1; i <= order; i++){
        double acc = ac[i], k;
        for(int j = 1; j < i; j++) acc -= a[j] * ac[i-j];
        k = acc / e;
        if(!(k > -1.0 && k < 1.0)) return 0;
        memcpy(tmp, a, sizeof tmp);
        for(int j = 1; j < i; j++) a[j] = tmp[j] - k * tmp[i-j];
        a[i] = k;
        e *= 1.0 - k * k;
        if(e <= 0) return 0;
    }
    for(int j = 1; j <= order; j++){
        double v = a[j] * (double)(1 << LPC_SHIFT);
        if(v > 2e9 || v < -2e9) return 0;
        q[j-1] = (int32_t)(v < 0 ? v - 0.5 : v + 0.5);
    }
    return 1;
}
static uint64_t cost_fixed(const int32_t *x, size_t n, int k){
    uint64_t c = 0;
    for(size_t i = 0; i < n; i++){
        int64_t v = (int64_t)x[i] - (i < (size_t)k ? 0 : pred(x, i, k));
        c += (uint64_t)(v < 0 ? -v : v);
    }
    return c;
}
static uint64_t cost_lpc(const int32_t *x, size_t n, const int32_t *q, int k){
    uint64_t c = 0;
    for(size_t i = 0; i < n; i++){
        int64_t v = (int64_t)x[i] - (i < (size_t)k ? 0 : lpc_pred(x, i, q, k));
        c += (uint64_t)(v < 0 ? -v : v);
    }
    return c;
}
// Returns the order; sets *lpc and coef[] when LPC wins.
static int choose_predictor(const int32_t *x, size_t n, int32_t coef[MAX_LPC], int *lpc){
    int best = 0, best_lpc = 0;
    uint64_t best_cost = UINT64_MAX;
    int32_t q[MAX_LPC];
    for(int k = 0; k <= 4; k++){
        if((size_t)k > n) break;
        uint64_t c = cost_fixed(x, n, k);
        if(c < best_cost){ best_cost = c; best = k; best_lpc = 0; }
    }
    for(int order = 4; order <= MAX_LPC; order += 4){
        if(!lpc_coeffs(x, n, order, q)) continue;
        uint64_t c = cost_lpc(x, n, q, order);
        if(c < best_cost){ best_cost = c; best = order; best_lpc = 1; memcpy(coef, q, sizeof(int32_t)*order); }
    }
    *lpc = best_lpc;
    return best;
}
static void predict_block(const int32_t *x, int32_t *r, size_t n, int k, int lpc, const int32_t *q){
    for(size_t i = 0; i < n; i++)
        r[i] = i < (size_t)k ? x[i]
             : sub_wrap(x[i], lpc ? lpc_pred(x, i, q, k) : pred(x, i, k));
}
static void restore_block(const int32_t *r, int32_t *x, size_t n, int k, int lpc, const int32_t *q){
    for(size_t i = 0; i < n; i++)
        x[i] = i < (size_t)k ? r[i]
             : add_wrap(r[i], lpc ? lpc_pred(x, i, q, k) : pred(x, i, k));
}

// Common trailing zero bits of a block (FLAC "wasted bits").
static int wasted_bits(const int32_t *x, size_t n){
    uint32_t acc = 0;
    for(size_t i = 0; i < n; i++) acc |= (uint32_t)x[i];
    return acc ? __builtin_ctz(acc) : 0;
}

static inline uint32_t zigzag(int32_t v){ return ((uint32_t)v << 1) ^ (0u - (uint32_t)(v < 0)); }
static inline int32_t unzigzag(uint32_t u){ return (int32_t)((u >> 1) ^ (0u - (u & 1))); }

typedef struct { uint8_t *b; size_t bitpos; } BitW;
static inline void bw_bit(BitW *w, int bit){
    if(bit) w->b[w->bitpos >> 3] |= (uint8_t)(1u << (7 - (w->bitpos & 7)));
    w->bitpos++;
}
static void bw_bits(BitW *w, uint32_t v, int n){
    for(int i = n - 1; i >= 0; i--) bw_bit(w, (int)((v >> i) & 1));
}
typedef struct { const uint8_t *b; size_t bitpos; } BitR;
static inline int br_bit(BitR *r){
    int bit = (r->b[r->bitpos >> 3] >> (7 - (r->bitpos & 7))) & 1;
    r->bitpos++;
    return bit;
}
static inline uint32_t br_bits(BitR *r, int n){
    uint32_t v = 0;
    while(n-- > 0) v = (v << 1) | (uint32_t)br_bit(r);
    return v;
}

// Optimal Rice k for one block: cost(k) = n*(k+1) + sum(u >> k).
static int rice_best_k(const uint32_t *u, size_t n){
    int best = 0;
    uint64_t best_cost = UINT64_MAX;
    for(int k = 0; k <= 30; k++){
        uint64_t c = (uint64_t)n * (uint64_t)(k + 1);
        for(size_t i = 0; i < n; i++) c += (uint64_t)(u[i] >> k);
        if(c < best_cost){ best_cost = c; best = k; }
    }
    return best;
}
static uint64_t rice_cost(const uint32_t *u, size_t n, int k){
    uint64_t c = (uint64_t)n * (uint64_t)(k + 1);
    for(size_t i = 0; i < n; i++) c += (uint64_t)(u[i] >> k);
    return c;
}
// FLAC-style partitioned Rice: each part gets its own k.
#define RMAX 8
static size_t rice_parts(size_t n){ return n >= 64 ? RMAX : 1; }
static void rice_split(size_t n, size_t p, size_t *off, size_t *sz){
    size_t base = n / p, rem = n % p, o = 0;
    for(size_t i = 0; i < p; i++){ off[i] = o; sz[i] = base + (i < rem); o += sz[i]; }
}
static uint64_t rice_choose(const uint32_t *u, size_t n, int *ks, size_t p){
    size_t off[RMAX], sz[RMAX];
    uint64_t c = 0;
    rice_split(n, p, off, sz);
    for(size_t i = 0; i < p; i++){
        ks[i] = rice_best_k(u + off[i], sz[i]);
        c += rice_cost(u + off[i], sz[i], ks[i]);
    }
    return c;
}
static void rice_encode(const uint32_t *u, size_t n, const int *ks, size_t p, uint8_t *out){
    BitW w = { out, 0 };
    size_t off[RMAX], sz[RMAX];
    rice_split(n, p, off, sz);
    for(size_t j = 0; j < p; j++){
        int k = ks[j];
        for(size_t i = off[j]; i < off[j] + sz[j]; i++){
            uint32_t q = u[i] >> k;
            while(q--) bw_bit(&w, 1);
            bw_bit(&w, 0);
            bw_bits(&w, u[i] & ((1u << k) - 1), k);
        }
    }
}
static void rice_decode(BitR *r, int32_t *out, size_t n, const int *ks, size_t p){
    size_t off[RMAX], sz[RMAX];
    rice_split(n, p, off, sz);
    for(size_t j = 0; j < p; j++){
        int k = ks[j];
        for(size_t i = off[j]; i < off[j] + sz[j]; i++){
            uint32_t q = 0;
            while(br_bit(r)) q++;
            out[i] = unzigzag((q << k) | br_bits(r, k));
        }
    }
}

typedef struct { uint8_t *b; size_t n, cap; } Buf;
static void buf_put(Buf *o, const void *p, size_t n){
    if(o->n + n > o->cap){ o->cap = (o->n + n) * 2 + 1024; o->b = realloc(o->b, o->cap); if(!o->b){ fprintf(stderr, "OOM\n"); exit(1); } }
    memcpy(o->b + o->n, p, n); o->n += n;
}
static void buf_u8(Buf *o, uint8_t v){ buf_put(o, &v, 1); }
static void buf_u16(Buf *o, uint16_t v){ uint8_t t[2]; wr16(t, v); buf_put(o, t, 2); }
static void buf_u32(Buf *o, uint32_t v){ uint8_t t[4]; wr32(t, v); buf_put(o, t, 4); }

// Encode one plane (BLOCK frames at most) and append it to the container.
static void encode_plane(Buf *o, int32_t *x, size_t bn, uint8_t *cb, int ms_flag,
                         uint64_t *st_rice_bits, uint64_t *st_xeno_bits,
                         size_t *st_rice, size_t *st_xeno){
    int t = wasted_bits(x, bn);
    if(t) for(size_t i = 0; i < bn; i++) x[i] >>= t;
    int32_t coef[MAX_LPC];
    int lpc = 0;
    int k = choose_predictor(x, bn, coef, &lpc);
    int32_t *r = malloc((bn + 1) * sizeof *r);
    uint32_t *u = malloc((bn + 1) * sizeof *u);
    if(!r || !u){ fprintf(stderr, "OOM\n"); exit(1); }
    predict_block(x, r, bn, k, lpc, coef);
    for(size_t i = 0; i < bn; i++) u[i] = zigzag(r[i]);
    int ks[RMAX];
    size_t np = rice_parts(bn);
    uint64_t rbits = rice_choose(u, bn, ks, np);
    uint8_t mode = 0;
    size_t cl = xeno_compress_auto((const uint8_t *)r, bn * 4, cb, &mode);
    buf_u8(o, (uint8_t)(lpc ? (0x80 | k) : k));
    buf_u8(o, (uint8_t)(t | (ms_flag ? 0x80 : 0)));
    if(lpc)
        for(int j = 0; j < k; j++){ uint8_t tt[4]; wr32(tt, (uint32_t)coef[j]); buf_put(o, tt, 4); }
    if(rbits < (uint64_t)cl * 8){                                  // Rice wins
        (*st_rice)++; *st_rice_bits += rbits;
        size_t rb = (size_t)((rbits + 7) / 8);
        uint8_t *rp = malloc(rb + 8);
        if(!rp){ fprintf(stderr, "OOM\n"); exit(1); }
        memset(rp, 0, rb + 8);
        rice_encode(u, bn, ks, np, rp);
        buf_u8(o, 1); buf_u8(o, (uint8_t)np);
        for(size_t j = 0; j < np; j++) buf_u8(o, (uint8_t)ks[j]);
        buf_u32(o, (uint32_t)rb); buf_put(o, rp, rb);
        free(rp);
    } else {                                                      // XENO wins
        (*st_xeno)++; *st_xeno_bits += (uint64_t)cl * 8;
        buf_u8(o, 0);
        buf_u32(o, (uint32_t)cl); buf_put(o, cb, cl);
    }
    free(r); free(u);
}

// Compress one WAV into an XNA3 container.
static size_t encode(const uint8_t *wav, size_t n, uint8_t **out){
    Wav w = wav_parse(wav, n);
    if(!w.ok){ fprintf(stderr, "xeno_audio: not a PCM WAV\n"); exit(1); }
    int bps = w.bits / 8, ch = w.ch;
    size_t nf = w.nframes;
    size_t trail_off = w.data_off + w.data_len;
    size_t trail = n > trail_off ? n - trail_off : 0;

    Buf o; memset(&o, 0, sizeof o);
    buf_put(&o, MAGIC, 4);
    buf_u8(&o, 0);                                                        // kind 0: audio blocks
    { uint8_t wsha[32]; sha_buf(wav, n, wsha); buf_put(&o, wsha, 32); }    // SHA-256 of the whole WAV
    buf_u32(&o, (uint32_t)w.data_off); buf_put(&o, wav, w.data_off);       // header verbatim
    buf_u32(&o, (uint32_t)trail);      buf_put(&o, wav + trail_off, trail); // trailer verbatim
    buf_u16(&o, BLOCK); buf_u16(&o, (uint16_t)ch); buf_u32(&o, (uint32_t)nf);

    int32_t *x = malloc((nf + 1) * sizeof *x), *r = malloc((nf + 1) * sizeof *r);
    uint32_t *u = malloc((nf + 1) * sizeof *u);
    if(!x || !r || !u){ fprintf(stderr, "OOM\n"); exit(1); }
    size_t cap = (nf + 1) * 4 * 2 + 65536;
    uint8_t *cb = malloc(cap);
 if(!cb){ fprintf(stderr, "OOM\n"); exit(1); }
    uint64_t st_rice_bits = 0, st_xeno_bits = 0;
    size_t st_rice = 0, st_xeno = 0;
    if(ch == 2 && w.bits <= 24){
        // Stereo is stored as mid/side (reversible lifting): S = L - R,
        // M = R + (S >> 1).  Correlated channels give a tiny side plane.
        // bits <= 24 keeps S = L - R inside int32; wider stereo stays plain.
        int32_t *y = malloc((nf + 1) * sizeof *y);
        int32_t *xa = malloc((nf + 1) * sizeof *xa), *ya = malloc((nf + 1) * sizeof *ya);
        if(!y || !xa || !ya){ fprintf(stderr, "OOM\n"); exit(1); }
        for(size_t b0 = 0; b0 < nf; b0 += BLOCK){
            size_t bn = nf - b0 < BLOCK ? nf - b0 : BLOCK;
            for(size_t i = 0; i < bn; i++){
                x[i] = get_sample(wav + w.data_off + ((b0 + i) * 2 + 0) * bps, w.bits);
                y[i] = get_sample(wav + w.data_off + ((b0 + i) * 2 + 1) * bps, w.bits);
            }
            // Exact per-block choice: encode plain L/R and mid/side into
            // scratch buffers and keep the smaller one.  The flag lives in
            // bit 7 of the first plane's t byte; old files decode as plain
            // L/R because they never set it.  Stereo encode pays 2x, decode
            // stays single-pass.
            Buf t0, t1;
            memset(&t0, 0, sizeof t0);
            memset(&t1, 0, sizeof t1);
            uint64_t r0 = 0, x0 = 0, r1 = 0, x1 = 0;
            size_t nr0 = 0, nx0 = 0, nr1 = 0, nx1 = 0;
            memcpy(xa, x, bn * sizeof *xa);
            memcpy(ya, y, bn * sizeof *ya);
            encode_plane(&t0, xa, bn, cb, 0, &r0, &x0, &nr0, &nx0);
            encode_plane(&t0, ya, bn, cb, 0, &r0, &x0, &nr0, &nx0);
            for(size_t i = 0; i < bn; i++){
                int32_t s = x[i] - y[i];
                x[i] = y[i] + (s >> 1);
                y[i] = s;
            }
            encode_plane(&t1, x, bn, cb, 1, &r1, &x1, &nr1, &nx1);
            encode_plane(&t1, y, bn, cb, 0, &r1, &x1, &nr1, &nx1);
            if(t1.n < t0.n){
                buf_put(&o, t1.b, t1.n);
                st_rice_bits += r1; st_xeno_bits += x1; st_rice += nr1; st_xeno += nx1;
            } else {
                buf_put(&o, t0.b, t0.n);
                st_rice_bits += r0; st_xeno_bits += x0; st_rice += nr0; st_xeno += nx0;
            }
            free(t0.b);
            free(t1.b);
        }
        free(y); free(xa); free(ya);
    } else {
        for(int c = 0; c < ch; c++){
            for(size_t b0 = 0; b0 < nf; b0 += BLOCK){
                size_t bn = nf - b0 < BLOCK ? nf - b0 : BLOCK;
                for(size_t i = 0; i < bn; i++)
                    x[i] = get_sample(wav + w.data_off + ((b0 + i) * ch + c) * bps, w.bits);
                encode_plane(&o, x, bn, cb, 0, &st_rice_bits, &st_xeno_bits, &st_rice, &st_xeno);
            }
        }
    }
    if(getenv("XNA_STATS"))
        fprintf(stderr, "  [stats] rice %zu blocs / %llu bits, xeno %zu blocs / %llu bits\n",
                st_rice, (unsigned long long)st_rice_bits, st_xeno, (unsigned long long)st_xeno_bits);
    free(x); free(r); free(u); free(cb);

    // Fallback: never lose to the raw codec on the whole file (e.g. synthetic tones).
    uint8_t *rb = malloc(n * 2 + 65536), rmode = 0;
 if(!rb){ fprintf(stderr, "OOM\n"); exit(1); }
    size_t rs = xeno_compress_auto(wav, n, rb, &rmode);
    if(13 + rs < o.n){
        Buf q; memset(&q, 0, sizeof q);
        buf_put(&q, MAGIC, 4); buf_u8(&q, 1);                              // kind 1: raw XENO
        { uint8_t wsha[32]; sha_buf(wav, n, wsha); buf_put(&q, wsha, 32); }
        buf_u32(&q, (uint32_t)n); buf_u32(&q, (uint32_t)rs);
        buf_put(&q, rb, rs);
        free(o.b); free(rb); *out = q.b; return q.n;
    }
    free(rb);
    *out = o.b; return o.n;
}

// Decode one plane from the container (advances *offp), verifying bounds.
static int decode_plane(const uint8_t *in, size_t n, size_t *offp, size_t bn,
                         int32_t *x, int32_t *r, uint8_t *cb, size_t block){
    size_t off = *offp;
#define NEED(k) do{ if((k) > n - off){ fprintf(stderr, "xeno_audio: truncated stream\n"); exit(1); } }while(0)
    NEED(2);
    uint8_t code = in[off++];
    int t = in[off++];
    int ms = (t >> 7) & 1; t &= 0x7F;
    int lpc = code >> 7, k = code & 0x7F;
    int32_t coef[MAX_LPC];
    if(lpc){
        if(k > MAX_LPC){ fprintf(stderr, "xeno_audio: bad LPC order\n"); exit(1); }
        NEED((size_t)k * 4);
        for(int j = 0; j < k; j++){ coef[j] = (int32_t)rd32(in + off); off += 4; }
    }
    NEED(1);
    uint8_t method = in[off++];
    if(method == 0){
        NEED(4);
        uint32_t cl = rd32(in + off); off += 4;
        if(cl > n - off || cl > (size_t)block * 4 * 2 + 65536){ fprintf(stderr, "xeno_audio: truncated stream\n"); exit(1); }
        memcpy(cb, in + off, cl); off += cl;
        xeno_decompress_auto(cb, cl, (uint8_t *)r);
    } else {
        NEED(1);
        int np = in[off++];
        int ks[RMAX];
        if(np < 1 || np > RMAX){ fprintf(stderr, "xeno_audio: bad rice partition count\n"); exit(1); }
        NEED((size_t)np + 4);
        for(int j = 0; j < np; j++) ks[j] = in[off++];
        uint32_t rb = rd32(in + off); off += 4;
        if(rb > n - off){ fprintf(stderr, "xeno_audio: truncated stream\n"); exit(1); }
        BitR br = { in + off, 0 };
        rice_decode(&br, r, bn, ks, (size_t)np);
        off += rb;
    }
    restore_block(r, x, bn, k, lpc, coef);
    // Shifting a negative value left is UB in C: multiply instead (the encoder
    // only shifted out trailing zero bits, so the value is exact).
    if(t) for(size_t i = 0; i < bn; i++) x[i] = (int32_t)((int64_t)x[i] * ((int64_t)1 << t));
    *offp = off;
#undef NEED
    return ms;
}

static size_t decode(const uint8_t *in, size_t n, uint8_t **out){
    if(n < 5 || memcmp(in, MAGIC, 4)){ fprintf(stderr, "xeno_audio: not an XNA3 stream\n"); exit(1); }
    size_t off = 4;
    uint8_t kind = in[off++];
    if(n - off < 32){ fprintf(stderr, "xeno_audio: truncated stream\n"); exit(1); }
    uint8_t want[32]; memcpy(want, in + off, 32); off += 32;
    // Every read below is bounds-checked: a truncated or corrupted stream is
    // rejected, and the SHA-256 of the rebuilt WAV must match the one stored
    // at encode time before anything is written.
    if(kind == 1){                                                        // whole file, raw XENO
        if(n - off < 8){ fprintf(stderr, "xeno_audio: truncated stream\n"); exit(1); }
        uint32_t orig = rd32(in + off); off += 4;
        uint32_t clen = rd32(in + off); off += 4;
        if(clen > n - off){ fprintf(stderr, "xeno_audio: truncated stream\n"); exit(1); }
        uint8_t *o = malloc((size_t)orig + 64);
        if(!o){ fprintf(stderr, "OOM\n"); exit(1); }
        xeno_decompress_auto(in + off, clen, o);
        uint8_t got[32]; sha_buf(o, orig, got);
        if(memcmp(got, want, 32)) sha_mismatch(want, got);
        *out = o; return orig;
    }
#define NEED(k) do{ if((k) > n - off){ fprintf(stderr, "xeno_audio: truncated stream\n"); exit(1); } }while(0)
    NEED(4);
    uint32_t pre = rd32(in + off); off += 4;
    NEED(pre);
    const uint8_t *prefix = in + off; off += pre;
    NEED(4);
    uint32_t trail = rd32(in + off); off += 4;
    NEED(trail);
    const uint8_t *suffix = in + off; off += trail;
    NEED(2);
    uint16_t block = rd16(in + off); off += 2;
    NEED(2);
    uint16_t ch = rd16(in + off); off += 2;
    NEED(4);
    uint32_t nf = rd32(in + off); off += 4;

    Wav w = wav_parse(prefix, pre);
    int bps = w.bits / 8;
    if(!w.ch || w.fmt != 1 || bps < 1 || bps > 4){ fprintf(stderr, "xeno_audio: bad stored WAV header\n"); exit(1); }
    if(block == 0 || ch == 0 || ch > 8){ fprintf(stderr, "xeno_audio: bad stored geometry\n"); exit(1); }
    size_t data_len = (size_t)nf * ch * bps;
    if(nf && data_len / nf != (size_t)ch * (size_t)bps){ fprintf(stderr, "xeno_audio: size overflow\n"); exit(1); }
    uint8_t *o = malloc(pre + data_len + trail + 1);
    if(!o){ fprintf(stderr, "OOM\n"); exit(1); }
    memcpy(o, prefix, pre);
    uint8_t *p = o + pre;

    int32_t *x = malloc((nf + 1) * sizeof *x), *r = malloc((nf + 1) * sizeof *r);
    uint8_t *cb = malloc((size_t)block * 4 * 2 + 65536);
    if(!x || !r || !cb){ fprintf(stderr, "OOM\n"); exit(1); }
    if(ch == 2 && w.bits <= 24){
        // Inverse of the encoder's lifting: R = M - (S >> 1), L = R + S.
        int32_t *y = malloc((nf + 1) * sizeof *y);
        if(!y){ fprintf(stderr, "OOM\n"); exit(1); }
        for(size_t b0 = 0; b0 < nf; b0 += block){
            size_t bn = nf - b0 < block ? nf - b0 : block;
            int mf = decode_plane(in, n, &off, bn, x, r, cb, block);
            decode_plane(in, n, &off, bn, y, r, cb, block);
            for(size_t i = 0; i < bn; i++){
                int32_t l = x[i], rr = y[i];
                if(mf){ int32_t s = y[i]; rr = x[i] - (s >> 1); l = rr + s; }
                put_sample(p + ((b0 + i) * 2 + 0) * bps, w.bits, l);
                put_sample(p + ((b0 + i) * 2 + 1) * bps, w.bits, rr);
            }
        }
        free(y);
    } else {
        for(int c = 0; c < ch; c++){
            for(size_t b0 = 0; b0 < nf; b0 += block){
                size_t bn = nf - b0 < block ? nf - b0 : block;
                decode_plane(in, n, &off, bn, x, r, cb, block);
                for(size_t i = 0; i < bn; i++)
                    put_sample(p + ((b0 + i) * ch + c) * bps, w.bits, x[i]);
            }
        }
    }
#undef NEED
    memcpy(p + data_len, suffix, trail);
    free(x); free(r); free(cb);
    size_t total = pre + data_len + trail;
    uint8_t got[32]; sha_buf(o, total, got);
    if(memcmp(got, want, 32)) sha_mismatch(want, got);
    *out = o; return total;
}

static double mbps(size_t n, double s){ return s > 0 ? (double)n / 1048576.0 / s : 0; }

int main(int argc, char **argv){
    if(argc < 3){
        fprintf(stderr, "xeno_audio - WAV lossless on the XENO core\n"
                        "  c in.wav out.xna   compress\n"
                        "  d in.xna out.wav   decompress (bit for bit)\n"
                        "  t in.wav           roundtrip proof + raw XENO baseline\n"
                        "  i in.xna           info\n");
        return 1;
    }
    size_t n; uint8_t *in = slurp(argv[2], &n);
    char cmd = argv[1][0];

    if(cmd == 'c' || cmd == 't'){
        Wav w = wav_parse(in, n);
        if(!w.ok){ fprintf(stderr, "not a PCM WAV\n"); return 1; }
        clock_t t0 = clock();
        uint8_t *comp; size_t cs = encode(in, n, &comp);
        clock_t t1 = clock();
        uint8_t *rec; size_t rn = decode(comp, cs, &rec);
        clock_t t2 = clock();
        int ok = rn == n && !memcmp(rec, in, n);
        char def[520]; snprintf(def, sizeof def, "%s.xna", argv[2]);
        if(cmd == 'c'){ spit(argc > 3 ? argv[3] : def, comp, cs); }
        printf("%s : %zu -> %zu o (%.2f%%) | %d ch %u Hz %u-bit | roundtrip %s | enc %.1f MiB/s dec %.1f MiB/s\n",
               argv[2], n, cs, 100.0 * cs / n, w.ch, w.rate, w.bits, ok ? "OK bit-exact" : "FAIL",
               mbps(n, (double)(t1 - t0) / CLOCKS_PER_SEC), mbps(n, (double)(t2 - t1) / CLOCKS_PER_SEC));
        if(cmd == 't'){
            uint8_t mode = 0; uint8_t *raw = malloc(n * 2 + 65536);
 if(!raw){ fprintf(stderr, "OOM\n"); exit(1); }
            size_t rs = xeno_compress_auto(in, n, raw, &mode);
            printf("  basel. XENO brut : %zu o (%.2f%%) mode %u | audio : %.2f%% | gain %.2fx\n",
                   rs, 100.0 * rs / n, mode, 100.0 * cs / n, (double)rs / cs);
            free(raw);
        }
        free(comp); free(rec); if(!ok) return 2;
    } else if(cmd == 'd'){
        uint8_t *out; size_t on = decode(in, n, &out);
        char def[520]; snprintf(def, sizeof def, "%s.wav", argv[2]);
        spit(argc > 3 ? argv[3] : def, out, on);
        printf("%s : %zu -> %zu o\n", argv[2], n, on);
        free(out);
    } else if(cmd == 'i'){
        if(n < 5 || memcmp(in, MAGIC, 4)){ fprintf(stderr, "not an XNA3 stream\n"); return 1; }
        uint8_t kind = in[4];
        if(kind == 1){
            if(n < 41) { fprintf(stderr, "truncated stream\n"); return 1; }
            printf("XNA3 raw : %zu o, %u o originaux, %u o compresses\n",
                   n, rd32(in + 37), rd32(in + 41));
        } else {
            if(n < 41) { fprintf(stderr, "truncated stream\n"); return 1; }
            uint32_t pre = rd32(in + 37);
            if(pre > n - 41) { fprintf(stderr, "truncated stream\n"); return 1; }
            size_t off = 41 + pre;
            if(off + 4 > n) { fprintf(stderr, "truncated stream\n"); return 1; }
            uint32_t trail = rd32(in + off); off += 4;
            if(trail > n - off) { fprintf(stderr, "truncated stream\n"); return 1; }
            off += trail;
            if(off + 8 > n) { fprintf(stderr, "truncated stream\n"); return 1; }
            uint16_t block = rd16(in + off); off += 2;
            uint16_t ch = rd16(in + off); off += 2;
            uint32_t nf = rd32(in + off);
            printf("XNA3 audio : %zu o, header %u o, %u ch, %u frames, bloc %u\n", n, pre, ch, nf, block);
        }
    } else {
        fprintf(stderr, "unknown command '%s'\n", argv[1]); return 1;
    }
    free(in);
    return 0;
}
