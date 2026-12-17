// xeno_audio.c - WAV-aware lossless audio codec on top of the XENO core.
//
//   xeno_audio c in.wav out.xna    compress
//   xeno_audio d in.xna out.wav    decompress (bit for bit)
//   xeno_audio t in.wav           roundtrip proof + baseline XENO on the raw wav
//   xeno_audio i in.xna           info
//
// Container XNA1 keeps the WAV header/trailer verbatim, so the decoded file is
// byte-identical to the input. Per channel, per BLOCK frames: a predictor
// (FLAC fixed order 0..4, or LPC via Levinson-Durbin up to order 12, whichever
// has the smallest sum |residual|) and the int32 residual stream entropy-coded
// with the XENO auto-router.
//
// Build (from XENO-2765):
//   gcc -O3 -mavx2 -mbmi2 -mfma -fopenmp tools/xeno_audio.c -I core -o xeno_audio -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "xeno_core.h"

#define BLOCK 4096
static const char MAGIC[4] = {'X','N','A','1'};

static uint16_t rd16(const uint8_t *p){ return (uint16_t)(p[0] | p[1]<<8); }
static uint32_t rd32(const uint8_t *p){ return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24; }
static void wr16(uint8_t *p, uint16_t v){ p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); }
static void wr32(uint8_t *p, uint32_t v){ p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); p[3]=(uint8_t)(v>>24); }

static uint8_t *slurp(const char *path, size_t *n){
    FILE *f = fopen(path, "rb"); if(!f){ perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)sz + 1);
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

// Fixed FLAC-style predictors (order 0..4) and LPC (Levinson-Durbin, order up to 12).
#define MAX_LPC 12
#define LPC_SHIFT 12
static int32_t pred(const int32_t *x, size_t i, int k){
    switch(k){
        case 0: return 0;
        case 1: return x[i-1];
        case 2: return 2*x[i-1] - x[i-2];
        case 3: return 3*x[i-1] - 3*x[i-2] + x[i-3];
        case 4: return 4*x[i-1] - 6*x[i-2] + 4*x[i-3] - x[i-4];
    }
    return 0;
}
static int32_t lpc_pred(const int32_t *x, size_t i, const int32_t *q, int k){
    int64_t acc = 0;
    for(int j = 1; j <= k; j++) acc += (int64_t)q[j-1] * x[i-j];
    return (int32_t)(acc >> LPC_SHIFT);
}
// Levinson-Durbin on the block; quantized Q12 coefficients. 0 on failure.
static int lpc_coeffs(const int32_t *x, size_t n, int order, int32_t *q){
    double ac[MAX_LPC+1] = {0}, a[MAX_LPC+1] = {0}, tmp[MAX_LPC+1], e;
    if(order > MAX_LPC || (size_t)order >= n) return 0;
    for(int lag = 0; lag <= order; lag++){
        double s = 0;
        for(size_t i = (size_t)lag; i < n; i++) s += (double)x[i] * x[i-lag];
        ac[lag] = s;
    }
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
        r[i] = x[i] - (i < (size_t)k ? 0 : (lpc ? lpc_pred(x, i, q, k) : pred(x, i, k)));
}
static void restore_block(const int32_t *r, int32_t *x, size_t n, int k, int lpc, const int32_t *q){
    for(size_t i = 0; i < n; i++)
        x[i] = r[i] + (i < (size_t)k ? 0 : (lpc ? lpc_pred(x, i, q, k) : pred(x, i, k)));
}

typedef struct { uint8_t *b; size_t n, cap; } Buf;
static void buf_put(Buf *o, const void *p, size_t n){
    if(o->n + n > o->cap){ o->cap = (o->n + n) * 2 + 1024; o->b = realloc(o->b, o->cap); }
    memcpy(o->b + o->n, p, n); o->n += n;
}
static void buf_u8(Buf *o, uint8_t v){ buf_put(o, &v, 1); }
static void buf_u16(Buf *o, uint16_t v){ uint8_t t[2]; wr16(t, v); buf_put(o, t, 2); }
static void buf_u32(Buf *o, uint32_t v){ uint8_t t[4]; wr32(t, v); buf_put(o, t, 4); }

// Compress one WAV into an XNA1 container.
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
    buf_u32(&o, (uint32_t)w.data_off); buf_put(&o, wav, w.data_off);       // header verbatim
    buf_u32(&o, (uint32_t)trail);      buf_put(&o, wav + trail_off, trail); // trailer verbatim
    buf_u16(&o, BLOCK); buf_u16(&o, (uint16_t)ch); buf_u32(&o, (uint32_t)nf);

    int32_t *x = malloc((nf + 1) * sizeof *x), *r = malloc((nf + 1) * sizeof *r);
    size_t cap = (nf + 1) * 4 * 2 + 65536;
    uint8_t *cb = malloc(cap);
    for(int c = 0; c < ch; c++){
        for(size_t b0 = 0; b0 < nf; b0 += BLOCK){
            size_t bn = nf - b0 < BLOCK ? nf - b0 : BLOCK;
            for(size_t i = 0; i < bn; i++)
                x[i] = get_sample(wav + w.data_off + ((b0 + i) * ch + c) * bps, w.bits);
            int32_t coef[MAX_LPC];
            int lpc = 0;
            int k = choose_predictor(x, bn, coef, &lpc);
            predict_block(x, r, bn, k, lpc, coef);
            uint8_t mode = 0;
            size_t cl = xeno_compress_auto((const uint8_t *)r, bn * 4, cb, &mode);
            buf_u8(&o, (uint8_t)(lpc ? (0x80 | k) : k));
            if(lpc)
                for(int j = 0; j < k; j++){ uint8_t t[4]; wr32(t, (uint32_t)coef[j]); buf_put(&o, t, 4); }
            buf_u32(&o, (uint32_t)cl);
            buf_put(&o, cb, cl);
        }
    }
    free(x); free(r); free(cb);

    // Fallback: never lose to the raw codec on the whole file (e.g. synthetic tones).
    uint8_t *rb = malloc(n * 2 + 65536), rmode = 0;
    size_t rs = xeno_compress_auto(wav, n, rb, &rmode);
    if(13 + rs < o.n){
        Buf q; memset(&q, 0, sizeof q);
        buf_put(&q, MAGIC, 4); buf_u8(&q, 1);                              // kind 1: raw XENO
        buf_u32(&q, (uint32_t)n); buf_u32(&q, (uint32_t)rs);
        buf_put(&q, rb, rs);
        free(o.b); free(rb); *out = q.b; return q.n;
    }
    free(rb);
    *out = o.b; return o.n;
}

static size_t decode(const uint8_t *in, size_t n, uint8_t **out){
    if(n < 5 || memcmp(in, MAGIC, 4)){ fprintf(stderr, "xeno_audio: not an XNA1 stream\n"); exit(1); }
    size_t off = 4;
    uint8_t kind = in[off++];
    if(kind == 1){                                                        // whole file, raw XENO
        uint32_t orig = rd32(in + off); off += 4;
        uint32_t clen = rd32(in + off); off += 4;
        uint8_t *o = malloc((size_t)orig + 64);
        xeno_decompress_auto(in + off, clen, o);
        *out = o; return orig;
    }
    uint32_t pre = rd32(in + off); off += 4;
    const uint8_t *prefix = in + off; off += pre;
    uint32_t trail = rd32(in + off); off += 4;
    const uint8_t *suffix = in + off; off += trail;
    uint16_t block = rd16(in + off); off += 2;
    uint16_t ch = rd16(in + off); off += 2;
    uint32_t nf = rd32(in + off); off += 4;

    Wav w = wav_parse(prefix, pre);
    int bps = w.bits / 8;
    if(!w.ch || w.fmt != 1 || bps < 1 || bps > 4){ fprintf(stderr, "xeno_audio: bad stored WAV header\n"); exit(1); }
    size_t data_len = (size_t)nf * ch * bps;
    uint8_t *o = malloc(pre + data_len + trail);
    memcpy(o, prefix, pre);
    uint8_t *p = o + pre;

    int32_t *x = malloc((nf + 1) * sizeof *x), *r = malloc((nf + 1) * sizeof *r);
    uint8_t *cb = malloc((size_t)block * 4 * 2 + 65536);
    for(int c = 0; c < ch; c++){
        for(size_t b0 = 0; b0 < nf; b0 += block){
            size_t bn = nf - b0 < block ? nf - b0 : block;
            uint8_t code = in[off++];
            int lpc = code >> 7, k = code & 0x7F;
            int32_t coef[MAX_LPC];
            if(lpc)
                for(int j = 0; j < k; j++){ coef[j] = (int32_t)rd32(in + off); off += 4; }
            uint32_t cl = rd32(in + off); off += 4;
            memcpy(cb, in + off, cl); off += cl;
            xeno_decompress_auto(cb, cl, (uint8_t *)r);
            restore_block(r, x, bn, k, lpc, coef);
            for(size_t i = 0; i < bn; i++)
                put_sample(p + ((b0 + i) * ch + c) * bps, w.bits, x[i]);
        }
    }
    memcpy(p + data_len, suffix, trail);
    free(x); free(r); free(cb);
    *out = o; return pre + data_len + trail;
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
        if(n < 5 || memcmp(in, MAGIC, 4)){ fprintf(stderr, "not an XNA1 stream\n"); return 1; }
        uint8_t kind = in[4];
        if(kind == 1){
            printf("XNA1 raw : %zu o, %u o originaux, %u o compresses\n",
                   n, rd32(in + 5), rd32(in + 9));
        } else {
            uint32_t pre = rd32(in + 5);
            size_t off = 9 + pre;
            uint32_t trail = rd32(in + off); off += 4 + trail;
            uint16_t block = rd16(in + off); off += 2;
            uint16_t ch = rd16(in + off); off += 2;
            uint32_t nf = rd32(in + off);
            printf("XNA1 audio : %zu o, header %u o, %u ch, %u frames, bloc %u\n", n, pre, ch, nf, block);
        }
    } else {
        fprintf(stderr, "unknown command '%s'\n", argv[1]); return 1;
    }
    free(in);
    return 0;
}
