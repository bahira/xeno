/*
 * tools/xeno_xpv4_mcp.c — Standalone C99 stdio MCP Server + CLI for XENO XPv4 & BF16 v7
 *
 * Exposes:
 *   CLI flags:
 *     --version    Print version info and exit
 *     --health     Print SIMD / feature JSON and exit
 *     --mcp        Run newline-delimited JSON-RPC 2.0 MCP server on stdin/stdout (default)
 *
 *   MCP Tools (protocolVersion 2024-11-05):
 *     1. xpv4_build_mmap         Build 4 KiB-paged .xpv4 index on disk from float32 binary file
 *     2. xpv4_search_mmap        Open .xpv4 via XPv4Mmap and run exact Top-K (with INT8 prefilter)
 *     3. xpv4_plato_search_mmap  Cross-model Adjoint Plato search via .plato header (0 rebuild)
 *     4. xeno_compress_check     Compress & memcmp==0 round-trip verify BF16 binary via core/xeno_cross.h
 *
 * Compile (Windows MinGW):
 *   gcc -O2 -mavx2 -mbmi2 -mfma -ffp-contract=off -std=c99 -Wall -Wextra -Icore tools/xeno_xpv4_mcp.c -o xeno_xpv4_mcp.exe -lm
 * Compile (Linux):
 *   gcc -O2 -mavx2 -mbmi2 -mfma -ffp-contract=off -std=c99 -Wall -Wextra -Icore tools/xeno_xpv4_mcp.c -o xeno_xpv4_mcp -lm
 */

#if !defined(_WIN32)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _ISOC11_SOURCE
#define _ISOC11_SOURCE
#endif
#endif

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

/* Include xeno_cross.h before xeno_xpv4_mmap.h so WIN32_LEAN_AND_MEAN is cleanly guarded. */
#include "xeno_cross.h"
#include "xeno_xpv4_mmap.h"

#define XENO_MCP_SERVER_NAME      "xeno-xpv4"
#define XENO_MCP_SERVER_VERSION   "1.0.0"
#define XENO_MCP_PROTOCOL_VERSION "2024-11-05"
#define XENO_MCP_MAX_LINE_BYTES   (16u * 1024u * 1024u)
#define XENO_MCP_MAX_JSON_DEPTH   64

/* ============================================================================
 * Dynamic String Buffer
 * ============================================================================ */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} StrBuf;

static int sb_reserve(StrBuf *sb, size_t extra) {
    if (extra > SIZE_MAX - sb->len - 1u) return -1;
    size_t need = sb->len + extra + 1u;
    if (need <= sb->cap) return 0;
    size_t ncap = sb->cap ? sb->cap : 256u;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2u) {
            ncap = need;
            break;
        }
        ncap *= 2u;
    }
    char *p = (char *)realloc(sb->data, ncap);
    if (!p) return -1;
    sb->data = p;
    sb->cap = ncap;
    return 0;
}

static void sb_init(StrBuf *sb) {
    sb->data = NULL;
    sb->len = 0;
    sb->cap = 0;
}

static void sb_free(StrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = 0;
    sb->cap = 0;
}

static int sb_append_n(StrBuf *sb, const char *s, size_t n) {
    if (sb_reserve(sb, n) != 0) return -1;
    if (n > 0u) memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return 0;
}

static int sb_append(StrBuf *sb, const char *s) {
    return sb_append_n(sb, s, strlen(s));
}

static int sb_append_ch(StrBuf *sb, char c) {
    return sb_append_n(sb, &c, 1u);
}

static int sb_appendf(StrBuf *sb, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        return -1;
    }
    if (sb_reserve(sb, (size_t)need) != 0) {
        va_end(ap2);
        return -1;
    }
    vsnprintf(sb->data + sb->len, sb->cap - sb->len, fmt, ap2);
    va_end(ap2);
    sb->len += (size_t)need;
    return 0;
}

static int sb_append_json_str(StrBuf *sb, const char *s, size_t len) {
    if (sb_append_ch(sb, '"') != 0) return -1;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  if (sb_append(sb, "\\\"") != 0) return -1; break;
            case '\\': if (sb_append(sb, "\\\\") != 0) return -1; break;
            case '\b': if (sb_append(sb, "\\b") != 0) return -1; break;
            case '\f': if (sb_append(sb, "\\f") != 0) return -1; break;
            case '\n': if (sb_append(sb, "\\n") != 0) return -1; break;
            case '\r': if (sb_append(sb, "\\r") != 0) return -1; break;
            case '\t': if (sb_append(sb, "\\t") != 0) return -1; break;
            default:
                if (c < 0x20u) {
                    if (sb_appendf(sb, "\\u%04x", (unsigned int)c) != 0) return -1;
                } else {
                    if (sb_append_ch(sb, (char)c) != 0) return -1;
                }
                break;
        }
    }
    return sb_append_ch(sb, '"');
}

/* ============================================================================
 * Minimal Bounds-Safe C99 JSON Parser & Serializer
 * ============================================================================ */

typedef enum {
    JSON_NULL = 0,
    JSON_BOOL,
    JSON_NUM,
    JSON_STR,
    JSON_ARR,
    JSON_OBJ
} JsonType;

typedef struct JsonVal JsonVal;

struct JsonVal {
    JsonType type;
    union {
        int bval;
        struct {
            double  dval;
            int64_t ival;
            int     is_int;
        } num;
        struct {
            char  *str;
            size_t len;
        } str;
        struct {
            JsonVal *items;
            size_t   len;
            size_t   cap;
        } arr;
        struct {
            char   **keys;
            JsonVal *vals;
            size_t   len;
            size_t   cap;
        } obj;
    } u;
};

static void json_free(JsonVal *v) {
    if (!v) return;
    switch (v->type) {
        case JSON_STR:
            free(v->u.str.str);
            break;
        case JSON_ARR:
            for (size_t i = 0; i < v->u.arr.len; i++) {
                json_free(&v->u.arr.items[i]);
            }
            free(v->u.arr.items);
            break;
        case JSON_OBJ:
            for (size_t i = 0; i < v->u.obj.len; i++) {
                free(v->u.obj.keys[i]);
                json_free(&v->u.obj.vals[i]);
            }
            free(v->u.obj.keys);
            free(v->u.obj.vals);
            break;
        default:
            break;
    }
    memset(v, 0, sizeof(*v));
}

typedef struct {
    const char *p;
    const char *end;
} JsonParser;

static void jp_skip_ws(JsonParser *jp) {
    while (jp->p < jp->end) {
        char c = *jp->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            jp->p++;
        } else {
            break;
        }
    }
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int jp_parse_hex4(JsonParser *jp, uint32_t *out) {
    if ((size_t)(jp->end - jp->p) < 4u) return -1;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int d = hex_val(jp->p[i]);
        if (d < 0) return -1;
        v = (v << 4) | (uint32_t)d;
    }
    jp->p += 4;
    *out = v;
    return 0;
}

static int sb_append_utf8(StrBuf *sb, uint32_t cp) {
    char buf[4];
    size_t n = 0;
    if (cp <= 0x7Fu) {
        buf[0] = (char)cp;
        n = 1;
    } else if (cp <= 0x7FFu) {
        buf[0] = (char)(0xC0u | (cp >> 6));
        buf[1] = (char)(0x80u | (cp & 0x3Fu));
        n = 2;
    } else if (cp <= 0xFFFFu) {
        buf[0] = (char)(0xE0u | (cp >> 12));
        buf[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        buf[2] = (char)(0x80u | (cp & 0x3Fu));
        n = 3;
    } else if (cp <= 0x10FFFFu) {
        buf[0] = (char)(0xF0u | (cp >> 18));
        buf[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        buf[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        buf[3] = (char)(0x80u | (cp & 0x3Fu));
        n = 4;
    } else {
        return -1;
    }
    return sb_append_n(sb, buf, n);
}

static int jp_parse_string_raw(JsonParser *jp, char **out_str, size_t *out_len) {
    if (jp->p >= jp->end || *jp->p != '"') return -1;
    jp->p++;

    StrBuf sb;
    sb_init(&sb);
    if (sb_reserve(&sb, 16u) != 0) return -1;
    sb.data[0] = '\0';

    while (jp->p < jp->end) {
        unsigned char c = (unsigned char)*jp->p++;
        if (c == '"') {
            *out_str = sb.data;
            *out_len = sb.len;
            return 0;
        }
        if (c < 0x20u) {
            sb_free(&sb);
            return -1;
        }
        if (c != '\\') {
            if (sb_append_ch(&sb, (char)c) != 0) {
                sb_free(&sb);
                return -1;
            }
            continue;
        }
        if (jp->p >= jp->end) {
            sb_free(&sb);
            return -1;
        }
        char esc = *jp->p++;
        switch (esc) {
            case '"':  if (sb_append_ch(&sb, '"') != 0) { sb_free(&sb); return -1; } break;
            case '\\': if (sb_append_ch(&sb, '\\') != 0) { sb_free(&sb); return -1; } break;
            case '/':  if (sb_append_ch(&sb, '/') != 0) { sb_free(&sb); return -1; } break;
            case 'b':  if (sb_append_ch(&sb, '\b') != 0) { sb_free(&sb); return -1; } break;
            case 'f':  if (sb_append_ch(&sb, '\f') != 0) { sb_free(&sb); return -1; } break;
            case 'n':  if (sb_append_ch(&sb, '\n') != 0) { sb_free(&sb); return -1; } break;
            case 'r':  if (sb_append_ch(&sb, '\r') != 0) { sb_free(&sb); return -1; } break;
            case 't':  if (sb_append_ch(&sb, '\t') != 0) { sb_free(&sb); return -1; } break;
            case 'u': {
                uint32_t cp = 0;
                if (jp_parse_hex4(jp, &cp) != 0) { sb_free(&sb); return -1; }
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if ((size_t)(jp->end - jp->p) >= 2u && jp->p[0] == '\\' && jp->p[1] == 'u') {
                        jp->p += 2;
                        uint32_t lo = 0;
                        if (jp_parse_hex4(jp, &lo) != 0 || lo < 0xDC00u || lo > 0xDFFFu) {
                            sb_free(&sb);
                            return -1;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else {
                        sb_free(&sb);
                        return -1;
                    }
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    sb_free(&sb);
                    return -1;
                }
                if (sb_append_utf8(&sb, cp) != 0) { sb_free(&sb); return -1; }
                break;
            }
            default:
                sb_free(&sb);
                return -1;
        }
    }
    sb_free(&sb);
    return -1;
}

static int jp_parse_number(JsonParser *jp, JsonVal *out) {
    const char *start = jp->p;
    int has_frac = 0;
    int has_exp = 0;

    if (jp->p < jp->end && *jp->p == '-') jp->p++;
    if (jp->p >= jp->end) return -1;

    if (*jp->p == '0') {
        jp->p++;
    } else if (*jp->p >= '1' && *jp->p <= '9') {
        while (jp->p < jp->end && isdigit((unsigned char)*jp->p)) jp->p++;
    } else {
        return -1;
    }

    if (jp->p < jp->end && *jp->p == '.') {
        has_frac = 1;
        jp->p++;
        if (jp->p >= jp->end || !isdigit((unsigned char)*jp->p)) return -1;
        while (jp->p < jp->end && isdigit((unsigned char)*jp->p)) jp->p++;
    }

    if (jp->p < jp->end && (*jp->p == 'e' || *jp->p == 'E')) {
        has_exp = 1;
        jp->p++;
        if (jp->p < jp->end && (*jp->p == '+' || *jp->p == '-')) jp->p++;
        if (jp->p >= jp->end || !isdigit((unsigned char)*jp->p)) return -1;
        while (jp->p < jp->end && isdigit((unsigned char)*jp->p)) jp->p++;
    }

    size_t n = (size_t)(jp->p - start);
    if (n == 0u || n > 128u) return -1;
    char tmp[129];
    memcpy(tmp, start, n);
    tmp[n] = '\0';

    errno = 0;
    char *endptr = NULL;
    double dv = strtod(tmp, &endptr);
    if (errno == ERANGE || endptr != tmp + n || !isfinite(dv)) return -1;

    out->type = JSON_NUM;
    out->u.num.dval = dv;
    out->u.num.is_int = 0;
    out->u.num.ival = 0;

    if (!has_frac && !has_exp) {
        errno = 0;
        char *iend = NULL;
        long long iv = strtoll(tmp, &iend, 10);
        if (errno == 0 && iend == tmp + n && iv >= INT64_MIN && iv <= INT64_MAX) {
            out->u.num.ival = (int64_t)iv;
            out->u.num.is_int = 1;
        }
    }
    return 0;
}

static int jp_parse_value(JsonParser *jp, JsonVal *out, int depth);

static int jp_parse_array(JsonParser *jp, JsonVal *out, int depth) {
    jp->p++; /* '[' */
    memset(out, 0, sizeof(*out));
    out->type = JSON_ARR;

    jp_skip_ws(jp);
    if (jp->p < jp->end && *jp->p == ']') {
        jp->p++;
        return 0;
    }

    for (;;) {
        if (out->u.arr.len == out->u.arr.cap) {
            size_t ncap = out->u.arr.cap ? out->u.arr.cap * 2u : 8u;
            JsonVal *ni = (JsonVal *)realloc(out->u.arr.items, ncap * sizeof(JsonVal));
            if (!ni) { json_free(out); return -1; }
            out->u.arr.items = ni;
            out->u.arr.cap = ncap;
        }
        JsonVal elem;
        memset(&elem, 0, sizeof(elem));
        if (jp_parse_value(jp, &elem, depth + 1) != 0) {
            json_free(out);
            return -1;
        }
        out->u.arr.items[out->u.arr.len++] = elem;

        jp_skip_ws(jp);
        if (jp->p >= jp->end) { json_free(out); return -1; }
        if (*jp->p == ']') { jp->p++; return 0; }
        if (*jp->p != ',') { json_free(out); return -1; }
        jp->p++;
    }
}

static int jp_parse_object(JsonParser *jp, JsonVal *out, int depth) {
    jp->p++; /* '{' */
    memset(out, 0, sizeof(*out));
    out->type = JSON_OBJ;

    jp_skip_ws(jp);
    if (jp->p < jp->end && *jp->p == '}') {
        jp->p++;
        return 0;
    }

    for (;;) {
        jp_skip_ws(jp);
        char *key = NULL;
        size_t klen = 0;
        if (jp_parse_string_raw(jp, &key, &klen) != 0) {
            json_free(out);
            return -1;
        }
        (void)klen;

        jp_skip_ws(jp);
        if (jp->p >= jp->end || *jp->p != ':') {
            free(key);
            json_free(out);
            return -1;
        }
        jp->p++;

        JsonVal val;
        memset(&val, 0, sizeof(val));
        if (jp_parse_value(jp, &val, depth + 1) != 0) {
            free(key);
            json_free(out);
            return -1;
        }

        if (out->u.obj.len == out->u.obj.cap) {
            size_t ncap = out->u.obj.cap ? out->u.obj.cap * 2u : 8u;
            char **nk = (char **)realloc(out->u.obj.keys, ncap * sizeof(char *));
            JsonVal *nv = (JsonVal *)realloc(out->u.obj.vals, ncap * sizeof(JsonVal));
            if (!nk || !nv) {
                if (nk) out->u.obj.keys = nk;
                if (nv) out->u.obj.vals = nv;
                free(key);
                json_free(&val);
                json_free(out);
                return -1;
            }
            out->u.obj.keys = nk;
            out->u.obj.vals = nv;
            out->u.obj.cap = ncap;
        }
        out->u.obj.keys[out->u.obj.len] = key;
        out->u.obj.vals[out->u.obj.len] = val;
        out->u.obj.len++;

        jp_skip_ws(jp);
        if (jp->p >= jp->end) { json_free(out); return -1; }
        if (*jp->p == '}') { jp->p++; return 0; }
        if (*jp->p != ',') { json_free(out); return -1; }
        jp->p++;
    }
}

static int jp_parse_value(JsonParser *jp, JsonVal *out, int depth) {
    if (depth > XENO_MCP_MAX_JSON_DEPTH) return -1;
    jp_skip_ws(jp);
    if (jp->p >= jp->end) return -1;

    char c = *jp->p;
    if (c == '{') return jp_parse_object(jp, out, depth);
    if (c == '[') return jp_parse_array(jp, out, depth);
    if (c == '"') {
        memset(out, 0, sizeof(*out));
        out->type = JSON_STR;
        return jp_parse_string_raw(jp, &out->u.str.str, &out->u.str.len);
    }
    if (c == 't' && (size_t)(jp->end - jp->p) >= 4u && memcmp(jp->p, "true", 4) == 0) {
        jp->p += 4;
        memset(out, 0, sizeof(*out));
        out->type = JSON_BOOL;
        out->u.bval = 1;
        return 0;
    }
    if (c == 'f' && (size_t)(jp->end - jp->p) >= 5u && memcmp(jp->p, "false", 5) == 0) {
        jp->p += 5;
        memset(out, 0, sizeof(*out));
        out->type = JSON_BOOL;
        out->u.bval = 0;
        return 0;
    }
    if (c == 'n' && (size_t)(jp->end - jp->p) >= 4u && memcmp(jp->p, "null", 4) == 0) {
        jp->p += 4;
        memset(out, 0, sizeof(*out));
        out->type = JSON_NULL;
        return 0;
    }
    if (c == '-' || isdigit((unsigned char)c)) {
        return jp_parse_number(jp, out);
    }
    return -1;
}

static int json_parse(const char *s, size_t len, JsonVal *out) {
    JsonParser jp;
    jp.p = s;
    jp.end = s + len;
    memset(out, 0, sizeof(*out));
    if (jp_parse_value(&jp, out, 0) != 0) {
        json_free(out);
        return -1;
    }
    jp_skip_ws(&jp);
    if (jp.p != jp.end) {
        json_free(out);
        return -1;
    }
    return 0;
}

static const JsonVal *json_obj_get(const JsonVal *obj, const char *key) {
    if (!obj || obj->type != JSON_OBJ || !key) return NULL;
    /* Last matching key wins, matching RFC 8259 duplicate-key convention. */
    for (size_t i = obj->u.obj.len; i > 0u; i--) {
        if (strcmp(obj->u.obj.keys[i - 1u], key) == 0) {
            return &obj->u.obj.vals[i - 1u];
        }
    }
    return NULL;
}

static int json_serialize(const JsonVal *v, StrBuf *sb) {
    if (!v) return sb_append(sb, "null");
    switch (v->type) {
        case JSON_NULL:
            return sb_append(sb, "null");
        case JSON_BOOL:
            return sb_append(sb, v->u.bval ? "true" : "false");
        case JSON_NUM:
            if (v->u.num.is_int) {
                return sb_appendf(sb, "%lld", (long long)v->u.num.ival);
            }
            return sb_appendf(sb, "%.17g", v->u.num.dval);
        case JSON_STR:
            return sb_append_json_str(sb, v->u.str.str, v->u.str.len);
        case JSON_ARR:
            if (sb_append_ch(sb, '[') != 0) return -1;
            for (size_t i = 0; i < v->u.arr.len; i++) {
                if (i > 0u && sb_append_ch(sb, ',') != 0) return -1;
                if (json_serialize(&v->u.arr.items[i], sb) != 0) return -1;
            }
            return sb_append_ch(sb, ']');
        case JSON_OBJ:
            if (sb_append_ch(sb, '{') != 0) return -1;
            for (size_t i = 0; i < v->u.obj.len; i++) {
                if (i > 0u && sb_append_ch(sb, ',') != 0) return -1;
                if (sb_append_json_str(sb, v->u.obj.keys[i], strlen(v->u.obj.keys[i])) != 0) return -1;
                if (sb_append_ch(sb, ':') != 0) return -1;
                if (json_serialize(&v->u.obj.vals[i], sb) != 0) return -1;
            }
            return sb_append_ch(sb, '}');
    }
    return -1;
}

/* ============================================================================
 * File & Argument Helpers
 * ============================================================================ */

static int get_file_size(FILE *fp, uint64_t *out_bytes) {
#if defined(_WIN32)
    if (_fseeki64(fp, 0, SEEK_END) != 0) return -1;
    __int64 pos = _ftelli64(fp);
    if (pos < 0) return -1;
    if (_fseeki64(fp, 0, SEEK_SET) != 0) return -1;
    *out_bytes = (uint64_t)pos;
    return 0;
#else
    if (fseeko(fp, 0, SEEK_END) != 0) return -1;
    off_t pos = ftello(fp);
    if (pos < 0) return -1;
    if (fseeko(fp, 0, SEEK_SET) != 0) return -1;
    *out_bytes = (uint64_t)pos;
    return 0;
#endif
}

static int read_exact_bytes(FILE *fp, void *dst, size_t nbytes) {
    uint8_t *p = (uint8_t *)dst;
    size_t rem = nbytes;
    while (rem > 0u) {
        size_t chunk = (rem > (16u * 1024u * 1024u)) ? (16u * 1024u * 1024u) : rem;
        size_t got = fread(p, 1u, chunk, fp);
        if (got != chunk) return -1;
        p += got;
        rem -= got;
    }
    return 0;
}

static int arg_get_str(const JsonVal *args, const char *key, const char **out) {
    const JsonVal *v = json_obj_get(args, key);
    if (!v || v->type != JSON_STR || v->u.str.len == 0u || strlen(v->u.str.str) != v->u.str.len) {
        return -1;
    }
    *out = v->u.str.str;
    return 0;
}

static int arg_get_i64(const JsonVal *args, const char *key, int64_t *out, int *present) {
    const JsonVal *v = json_obj_get(args, key);
    if (!v) {
        if (present) *present = 0;
        return present ? 0 : -1;
    }
    if (present) *present = 1;
    if (v->type != JSON_NUM || !v->u.num.is_int) return -1;
    *out = v->u.num.ival;
    return 0;
}

static int arg_get_ortho_seed(
    const JsonVal *args,
    uint64_t *out_seed,
    int *err_code,
    char *err_buf,
    size_t err_cap)
{
    int64_t seed_i64 = 0;
    int has_seed = 0;
    if (arg_get_i64(args, "ortho_seed", &seed_i64, &has_seed) != 0 ||
        (has_seed && seed_i64 < 0)) {
        *err_code = -32602;
        snprintf(err_buf, err_cap, "optional parameter 'ortho_seed' must be a non-negative integer");
        return -1;
    }
    *out_seed = has_seed ? (uint64_t)seed_i64 : 0ULL;
    return 0;
}

/* ============================================================================
 * Secret Orthogonal Walsh-Hadamard + Rademacher Sign Transform
 * ============================================================================ */

static uint32_t next_pow2_u32(uint32_t x) {
    if (x <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < x) {
        if (p > UINT32_MAX / 2u) return 0u;
        p <<= 1u;
    }
    return p;
}

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int fwht_orthogonal_transform(
    const float *src,
    float *dst,
    uint32_t src_dim,
    uint32_t d_rot,
    uint64_t ortho_seed)
{
    if (!src || !dst || ortho_seed == 0ULL ||
        src_dim == 0u || src_dim > d_rot ||
        d_rot == 0u || d_rot > XENO_XPV4_MAX_D ||
        (d_rot & (d_rot - 1u)) != 0u) {
        return -1;
    }

    double buf[XENO_XPV4_MAX_D];
    uint64_t rng_state = ortho_seed;
    for (uint32_t j = 0u; j < d_rot; j++) {
        double sign = (splitmix64_next(&rng_state) & 1ULL) ? -1.0 : 1.0;
        buf[j] = (j < src_dim) ? ((double)src[j] * sign) : 0.0;
    }

    for (uint32_t len = 1u; len < d_rot; len <<= 1u) {
        for (uint32_t i = 0u; i < d_rot; i += (len << 1u)) {
            for (uint32_t j = 0u; j < len; j++) {
                double u = buf[i + j];
                double v = buf[i + j + len];
                buf[i + j] = u + v;
                buf[i + j + len] = u - v;
            }
        }
    }

    double inv_sqrt_d = 1.0 / sqrt((double)d_rot);
    for (uint32_t j = 0u; j < d_rot; j++) {
        dst[j] = (float)(buf[j] * inv_sqrt_d);
    }
    return 0;
}

/* ============================================================================
 * MCP Tool Handlers
 * ============================================================================ */

static int tool_xpv4_build_mmap(
    const JsonVal *args,
    StrBuf *out_json,
    int *err_code,
    char *err_buf,
    size_t err_cap)
{
    const char *input_path = NULL;
    const char *output_path = NULL;
    int64_t rows_i64 = 0, dim_i64 = 0, pages_i64 = 0;
    int has_pages = 0;

    if (arg_get_str(args, "input_path", &input_path) != 0 ||
        arg_get_str(args, "output_path", &output_path) != 0 ||
        arg_get_i64(args, "rows", &rows_i64, NULL) != 0 ||
        arg_get_i64(args, "dim", &dim_i64, NULL) != 0) {
        *err_code = -32602;
        snprintf(err_buf, err_cap, "xpv4_build_mmap requires input_path, output_path, integer rows, integer dim");
        return -1;
    }

    if (arg_get_i64(args, "pages", &pages_i64, &has_pages) != 0 || (has_pages && pages_i64 <= 0)) {
        *err_code = -32602;
        snprintf(err_buf, err_cap, "optional parameter 'pages' must be a positive integer");
        return -1;
    }

    if (rows_i64 <= 0 || rows_i64 > (int64_t)UINT32_MAX ||
        dim_i64 <= 0 || dim_i64 > (int64_t)XENO_XPV4_MAX_D) {
        *err_code = -32602;
        snprintf(err_buf, err_cap, "rows must be >= 1 and dim must be in 1..%u", XENO_XPV4_MAX_D);
        return -1;
    }

    int build_i8 = 1;
    const JsonVal *vi8 = json_obj_get(args, "i8");
    if (vi8) {
        if (vi8->type != JSON_BOOL) {
            *err_code = -32602;
            snprintf(err_buf, err_cap, "optional parameter 'i8' must be boolean");
            return -1;
        }
        build_i8 = vi8->u.bval;
    }

    uint64_t ortho_seed = 0ULL;
    if (arg_get_ortho_seed(args, &ortho_seed, err_code, err_buf, err_cap) != 0) {
        return -1;
    }

    uint32_t rows = (uint32_t)rows_i64;
    uint32_t dim = (uint32_t)dim_i64;
    uint32_t build_dim = dim;

    if (ortho_seed != 0ULL) {
        uint32_t d_rot = next_pow2_u32(dim);
        if (d_rot == 0u || d_rot > XENO_XPV4_MAX_D) {
            *err_code = -32602;
            snprintf(err_buf, err_cap, "next_pow2(dim=%u) exceeds max dim (%u) for ortho_seed", dim, XENO_XPV4_MAX_D);
            return -1;
        }
        build_dim = d_rot;
    }

    uint64_t n_floats = (uint64_t)rows * (uint64_t)dim;
    if (n_floats > (uint64_t)SIZE_MAX / sizeof(float)) {
        *err_code = -32602;
        snprintf(err_buf, err_cap, "rows * dim overflows host address space");
        return -1;
    }
    size_t expected_bytes = (size_t)(n_floats * sizeof(float));

    FILE *fp = fopen(input_path, "rb");
    if (!fp) {
        *err_code = -32000;
        snprintf(err_buf, err_cap, "failed to open input_path: %s", input_path);
        return -1;
    }

    uint64_t file_bytes = 0;
    if (get_file_size(fp, &file_bytes) != 0 || file_bytes < (uint64_t)expected_bytes) {
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap,
                 "input file smaller than expected (%llu < %zu bytes)",
                 (unsigned long long)file_bytes, expected_bytes);
        return -1;
    }

    float *keys = (float *)malloc(expected_bytes);
    if (!keys) {
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "out of memory allocating %zu bytes for keys", expected_bytes);
        return -1;
    }

    if (read_exact_bytes(fp, keys, expected_bytes) != 0) {
        free(keys);
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "failed to read float32 vectors from %s", input_path);
        return -1;
    }
    fclose(fp);

    if (ortho_seed != 0ULL) {
        if (build_dim == dim) {
            for (uint32_t r = 0u; r < rows; r++) {
                float *row = keys + (size_t)r * (size_t)dim;
                if (fwht_orthogonal_transform(row, row, dim, build_dim, ortho_seed) != 0) {
                    free(keys);
                    *err_code = -32000;
                    snprintf(err_buf, err_cap, "fwht_orthogonal_transform failed");
                    return -1;
                }
            }
        } else {
            uint64_t rot_floats = (uint64_t)rows * (uint64_t)build_dim;
            if (rot_floats > (uint64_t)SIZE_MAX / sizeof(float)) {
                free(keys);
                *err_code = -32602;
                snprintf(err_buf, err_cap, "rows * ortho_dim overflows host address space");
                return -1;
            }
            size_t rot_bytes = (size_t)(rot_floats * sizeof(float));
            float *rot_keys = (float *)malloc(rot_bytes);
            if (!rot_keys) {
                free(keys);
                *err_code = -32000;
                snprintf(err_buf, err_cap, "out of memory allocating %zu bytes for rotated keys", rot_bytes);
                return -1;
            }
            for (uint32_t r = 0u; r < rows; r++) {
                const float *src_row = keys + (size_t)r * (size_t)dim;
                float *dst_row = rot_keys + (size_t)r * (size_t)build_dim;
                if (fwht_orthogonal_transform(src_row, dst_row, dim, build_dim, ortho_seed) != 0) {
                    free(rot_keys);
                    free(keys);
                    *err_code = -32000;
                    snprintf(err_buf, err_cap, "fwht_orthogonal_transform failed");
                    return -1;
                }
            }
            free(keys);
            keys = rot_keys;
        }
    }

    XenoXPv4Index idx;
    if (xeno_xpv4_build(&idx, keys, rows, build_dim) != 0) {
        free(keys);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "xeno_xpv4_build failed");
        return -1;
    }
    free(keys);

    if (build_i8 && xeno_xpv4_build_i8(&idx) != 0) {
        xeno_xpv4_free(&idx);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "xeno_xpv4_build_i8 failed");
        return -1;
    }

    if (xeno_xpv4_mmap_save(&idx, output_path) != 0) {
        xeno_xpv4_free(&idx);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "xeno_xpv4_mmap_save failed for %s", output_path);
        return -1;
    }

    uint32_t out_n = idx.n;
    uint32_t out_d = idx.d;
    uint32_t out_d_pad = idx.d_pad;
    uint32_t out_pages = idx.n_pages;
    uint32_t out_chunks = idx.n_chunks;
    int out_has_i8 = idx.use_i8 ? 1 : 0;
    xeno_xpv4_free(&idx);

    uint64_t out_file_bytes = 0;
    FILE *ofp = fopen(output_path, "rb");
    if (ofp) {
        (void)get_file_size(ofp, &out_file_bytes);
        fclose(ofp);
    }

    if (sb_append(out_json, "{\"status\":\"ok\",\"output_path\":") != 0 ||
        sb_append_json_str(out_json, output_path, strlen(output_path)) != 0 ||
        sb_appendf(
            out_json,
            ",\"rows\":%u,\"dim\":%u,\"d_pad\":%u,\"n_pages\":%u,\"n_chunks\":%u,"
            "\"page_bytes\":%llu,\"file_bytes\":%llu,\"has_i8\":%s",
            out_n, out_d, out_d_pad, out_pages, out_chunks,
            (unsigned long long)XENO_XPV4_MMAP_PAGE,
            (unsigned long long)out_file_bytes,
            out_has_i8 ? "true" : "false") != 0 ||
        (ortho_seed != 0ULL &&
         sb_appendf(
             out_json,
             ",\"ortho_seed\":%llu,\"ortho_dim\":%u",
             (unsigned long long)ortho_seed,
             build_dim) != 0) ||
        sb_append_ch(out_json, '}') != 0) {
        *err_code = -32000;
        snprintf(err_buf, err_cap, "out of memory formatting build response");
        return -1;
    }
    return 0;
}

static int arg_parse_float_array(
    const JsonVal *args,
    const char *key,
    float *out,
    uint32_t max_len,
    uint32_t *out_len,
    int *err_code,
    char *err_buf,
    size_t err_cap)
{
    const JsonVal *vq = json_obj_get(args, key);
    if (!vq || vq->type != JSON_ARR || vq->u.arr.len == 0u || vq->u.arr.len > max_len) {
        *err_code = -32602;
        snprintf(err_buf, err_cap, "%s must be a non-empty float array of length <= %u", key, max_len);
        return -1;
    }
    uint32_t q_len = (uint32_t)vq->u.arr.len;
    for (uint32_t i = 0; i < q_len; i++) {
        const JsonVal *elem = &vq->u.arr.items[i];
        if (elem->type != JSON_NUM || !isfinite(elem->u.num.dval)) {
            *err_code = -32602;
            snprintf(err_buf, err_cap, "%s[%u] must be a finite number", key, i);
            return -1;
        }
        out[i] = (float)elem->u.num.dval;
    }
    *out_len = q_len;
    return 0;
}

static int xpv4_run_mmap_search_with_query(
    const JsonVal *args,
    const char *index_path,
    int64_t k_i64,
    float *query,
    uint32_t q_len,
    StrBuf *out_json,
    int *err_code,
    char *err_buf,
    size_t err_cap)
{
    /* Optional prefilter: "auto" (default), "i8", "off", true, or false */
    int pref_mode = 0; /* 0=auto, 1=i8, 2=off */
    const JsonVal *vp = json_obj_get(args, "prefilter");
    if (vp) {
        if (vp->type == JSON_BOOL) {
            pref_mode = vp->u.bval ? 1 : 2;
        } else if (vp->type == JSON_STR) {
            if (strcmp(vp->u.str.str, "auto") == 0) pref_mode = 0;
            else if (strcmp(vp->u.str.str, "i8") == 0) pref_mode = 1;
            else if (strcmp(vp->u.str.str, "off") == 0) pref_mode = 2;
            else {
                *err_code = -32602;
                snprintf(err_buf, err_cap, "prefilter must be 'auto', 'i8', 'off', true, or false");
                return -1;
            }
        } else {
            *err_code = -32602;
            snprintf(err_buf, err_cap, "prefilter must be string or boolean");
            return -1;
        }
    }

    int64_t gamma_i64 = 0;
    int has_gamma = 0;
    if (arg_get_i64(args, "gamma", &gamma_i64, &has_gamma) != 0 ||
        (has_gamma && gamma_i64 != 0 && gamma_i64 != 1)) {
        *err_code = -32602;
        snprintf(err_buf, err_cap, "optional parameter 'gamma' must be 0 or 1");
        return -1;
    }
    int gamma = (int)gamma_i64;

    float score_scale = 1.0f;
    const JsonVal *vs = json_obj_get(args, "score_scale");
    if (vs) {
        if (vs->type != JSON_NUM || !isfinite(vs->u.num.dval) || vs->u.num.dval < 0.0) {
            *err_code = -32602;
            snprintf(err_buf, err_cap, "optional parameter 'score_scale' must be a finite number >= 0");
            return -1;
        }
        score_scale = (float)vs->u.num.dval;
    }

    uint64_t ortho_seed = 0ULL;
    if (arg_get_ortho_seed(args, &ortho_seed, err_code, err_buf, err_cap) != 0) {
        return -1;
    }

    XenoXPv4Mmap mm;
    if (xeno_xpv4_mmap_open(&mm, index_path) != 0) {
        *err_code = -32000;
        snprintf(err_buf, err_cap, "xeno_xpv4_mmap_open failed for %s", index_path);
        return -1;
    }

    if (ortho_seed == 0ULL) {
        if (mm.view.d != q_len) {
            uint32_t expected_d = mm.view.d;
            xeno_xpv4_mmap_close(&mm);
            *err_code = -32602;
            snprintf(err_buf, err_cap, "query length (%u) does not match index dim (%u)", q_len, expected_d);
            return -1;
        }
    } else {
        uint32_t d_rot = mm.view.d;
        if (d_rot == 0u || d_rot > XENO_XPV4_MAX_D || (d_rot & (d_rot - 1u)) != 0u) {
            xeno_xpv4_mmap_close(&mm);
            *err_code = -32602;
            snprintf(err_buf, err_cap, "index dim (%u) must be a power of 2 <= %u when ortho_seed is nonzero", d_rot, XENO_XPV4_MAX_D);
            return -1;
        }
        if (q_len > d_rot) {
            xeno_xpv4_mmap_close(&mm);
            *err_code = -32602;
            snprintf(err_buf, err_cap, "query length (%u) exceeds rotated index dim (%u)", q_len, d_rot);
            return -1;
        }
        if (fwht_orthogonal_transform(query, query, q_len, d_rot, ortho_seed) != 0) {
            xeno_xpv4_mmap_close(&mm);
            *err_code = -32000;
            snprintf(err_buf, err_cap, "fwht_orthogonal_transform failed on query");
            return -1;
        }
    }

    int k_eff = ((uint64_t)k_i64 > (uint64_t)mm.view.n) ? (int)mm.view.n : (int)k_i64;
    if (k_eff <= 0) {
        xeno_xpv4_mmap_close(&mm);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "index contains 0 vectors");
        return -1;
    }

    int use_i8 = 0;
    if (pref_mode == 1) {
        if (!mm.view.use_i8 && xeno_xpv4_mmap_build_i8(&mm) != 0) {
            xeno_xpv4_mmap_close(&mm);
            *err_code = -32000;
            snprintf(err_buf, err_cap, "xeno_xpv4_mmap_build_i8 failed");
            return -1;
        }
        use_i8 = (k_eff <= 64);
    } else if (pref_mode == 0) {
        use_i8 = (mm.view.use_i8 && k_eff <= 64);
    }

    XenoXPv4Hit *hits = (XenoXPv4Hit *)malloc((size_t)k_eff * sizeof(XenoXPv4Hit));
    if (!hits) {
        xeno_xpv4_mmap_close(&mm);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "out of memory allocating %d hits", k_eff);
        return -1;
    }

    XenoXPv4Stats st;
    memset(&st, 0, sizeof(st));
    int got = use_i8
        ? xeno_xpv4_mmap_topk_i8(&mm, query, k_eff, gamma, score_scale, hits, &st)
        : xeno_xpv4_mmap_topk(&mm, query, k_eff, gamma, score_scale, hits, &st);

    uint32_t n_vecs = mm.view.n;
    uint32_t dim = mm.view.d;
    xeno_xpv4_mmap_close(&mm);

    if (got < 0) {
        free(hits);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "xpv4 search failed with code %d", got);
        return -1;
    }

    int ok = 0;
    if (sb_append(out_json, "{\"ids\":[") != 0) ok = -1;
    for (int i = 0; i < got && ok == 0; i++) {
        if (i > 0 && sb_append_ch(out_json, ',') != 0) ok = -1;
        if (sb_appendf(out_json, "%u", hits[i].idx) != 0) ok = -1;
    }
    if (ok == 0 && sb_append(out_json, "],\"scores\":[") != 0) ok = -1;
    for (int i = 0; i < got && ok == 0; i++) {
        if (i > 0 && sb_append_ch(out_json, ',') != 0) ok = -1;
        if (sb_appendf(out_json, "%.9g", (double)hits[i].score) != 0) ok = -1;
    }
    if (ok == 0 && sb_appendf(
            out_json,
            "],\"k\":%d,\"n\":%u,\"d\":%u,\"prefilter_used\":%s,"
            "\"stats\":{\"pages_total\":%llu,\"pages_opened\":%llu,"
            "\"chunks_total\":%llu,\"chunks_opened\":%llu,\"vecs_evaluated\":%llu}",
            got, n_vecs, dim, use_i8 ? "true" : "false",
            (unsigned long long)st.pages_total,
            (unsigned long long)st.pages_opened,
            (unsigned long long)st.chunks_total,
            (unsigned long long)st.chunks_opened,
            (unsigned long long)st.vecs_evaluated) != 0) {
        ok = -1;
    }
    if (ok == 0 && ortho_seed != 0ULL &&
        sb_appendf(out_json, ",\"ortho_seed\":%llu", (unsigned long long)ortho_seed) != 0) {
        ok = -1;
    }
    if (ok == 0 && sb_append_ch(out_json, '}') != 0) {
        ok = -1;
    }

    free(hits);
    if (ok != 0) {
        *err_code = -32000;
        snprintf(err_buf, err_cap, "out of memory formatting search response");
        return -1;
    }
    return 0;
}

static int tool_xpv4_search_mmap(
    const JsonVal *args,
    StrBuf *out_json,
    int *err_code,
    char *err_buf,
    size_t err_cap)
{
    const char *index_path = NULL;
    int64_t k_i64 = 0;
    if (arg_get_str(args, "index_path", &index_path) != 0 ||
        arg_get_i64(args, "k", &k_i64, NULL) != 0 ||
        k_i64 <= 0 || k_i64 > (int64_t)INT_MAX) {
        *err_code = -32602;
        snprintf(err_buf, err_cap, "xpv4_search_mmap requires index_path, query float array, and positive integer k");
        return -1;
    }

    float query[XENO_XPV4_MAX_D];
    uint32_t q_len = 0;
    if (arg_parse_float_array(args, "query", query, XENO_XPV4_MAX_D, &q_len, err_code, err_buf, err_cap) != 0) {
        return -1;
    }
    return xpv4_run_mmap_search_with_query(args, index_path, k_i64, query, q_len, out_json, err_code, err_buf, err_cap);
}

static int tool_xpv4_plato_search_mmap(
    const JsonVal *args,
    StrBuf *out_json,
    int *err_code,
    char *err_buf,
    size_t err_cap)
{
    const char *index_path = NULL;
    const char *plato_key_path = NULL;
    int64_t k_i64 = 0;
    if (arg_get_str(args, "index_path", &index_path) != 0 ||
        arg_get_str(args, "plato_key_path", &plato_key_path) != 0 ||
        arg_get_i64(args, "k", &k_i64, NULL) != 0 ||
        k_i64 <= 0 || k_i64 > (int64_t)INT_MAX) {
        *err_code = -32602;
        snprintf(err_buf, err_cap, "xpv4_plato_search_mmap requires index_path, plato_key_path, query float array, and positive integer k");
        return -1;
    }

    float q_b[XENO_XPV4_MAX_D];
    uint32_t q_b_len = 0;
    if (arg_parse_float_array(args, "query", q_b, XENO_XPV4_MAX_D, &q_b_len, err_code, err_buf, err_cap) != 0) {
        return -1;
    }

    FILE *fp = fopen(plato_key_path, "rb");
    if (!fp) {
        *err_code = -32000;
        snprintf(err_buf, err_cap, "failed to open plato_key_path: %s", plato_key_path);
        return -1;
    }

    uint8_t hdr[16];
    if (fread(hdr, 1u, sizeof(hdr), fp) != sizeof(hdr) || memcmp(hdr, "PLTO", 4) != 0) {
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "invalid .plato magic header in %s", plato_key_path);
        return -1;
    }
    uint32_t d_A = 0, d_B = 0;
    float s_fit = 1.0f;
    memcpy(&d_A, hdr + 4, 4);
    memcpy(&d_B, hdr + 8, 4);
    memcpy(&s_fit, hdr + 12, 4);
    if (d_A == 0u || d_A > XENO_XPV4_MAX_D || d_B == 0u || d_B > XENO_XPV4_MAX_D || !isfinite(s_fit)) {
        fclose(fp);
        *err_code = -32602;
        snprintf(err_buf, err_cap, "invalid .plato dimensions (%u -> %u)", d_A, d_B);
        return -1;
    }
    if (q_b_len != d_B) {
        fclose(fp);
        *err_code = -32602;
        snprintf(err_buf, err_cap, "query length (%u) does not match .plato target dim d_B (%u)", q_b_len, d_B);
        return -1;
    }

    size_t n_floats = (size_t)d_A + (size_t)d_B + (size_t)d_B * (size_t)d_A;
    float *plato_buf = (float *)malloc(n_floats * sizeof(float));
    if (!plato_buf) {
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "out of memory reading .plato transform");
        return -1;
    }
    if (fread(plato_buf, sizeof(float), n_floats, fp) != n_floats) {
        free(plato_buf);
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "truncated .plato payload in %s", plato_key_path);
        return -1;
    }
    fclose(fp);

    const float *muA = plato_buf;
    const float *muB = plato_buf + (size_t)d_A;
    const float *R   = muB + (size_t)d_B; /* row-major d_B x d_A */
    const double inv_s = (s_fit > 0.0f) ? 1.0 / (double)s_fit : 1.0;
    float q_adj[XENO_XPV4_MAX_D];
    for (uint32_t j = 0; j < d_A; j++) {
        double acc = 0.0;
        for (uint32_t i = 0; i < d_B; i++) {
            acc += (double)R[(size_t)i * (size_t)d_A + (size_t)j] * ((double)q_b[i] - (double)muB[i]);
        }
        /* inverse of B ~= muB + s * (A - muA) R^T :  A_hat = R^T (q_B - muB) / s + muA */
        q_adj[j] = (float)(acc * inv_s + (double)muA[j]);
    }
    free(plato_buf);

    return xpv4_run_mmap_search_with_query(args, index_path, k_i64, q_adj, d_A, out_json, err_code, err_buf, err_cap);
}

static int tool_xeno_compress_check(
    const JsonVal *args,
    StrBuf *out_json,
    int *err_code,
    char *err_buf,
    size_t err_cap)
{
    const char *input_path = NULL;
    if (arg_get_str(args, "input_path", &input_path) != 0) {
        *err_code = -32602;
        snprintf(err_buf, err_cap, "xeno_compress_check requires string parameter 'input_path'");
        return -1;
    }

    int use_best = 1;
    const char *mode_name = "auto";
    const JsonVal *vm = json_obj_get(args, "mode");
    if (vm) {
        if (vm->type != JSON_STR) {
            *err_code = -32602;
            snprintf(err_buf, err_cap, "optional parameter 'mode' must be a string ('auto', 'best', or 'v7')");
            return -1;
        }
        if (strcmp(vm->u.str.str, "auto") == 0 || strcmp(vm->u.str.str, "best") == 0) {
            use_best = 1;
            mode_name = "auto";
        } else if (strcmp(vm->u.str.str, "v7") == 0) {
            use_best = 0;
            mode_name = "v7";
        } else {
            *err_code = -32602;
            snprintf(err_buf, err_cap, "unsupported mode '%s'; expected 'auto', 'best', or 'v7'", vm->u.str.str);
            return -1;
        }
    }

    FILE *fp = fopen(input_path, "rb");
    if (!fp) {
        *err_code = -32000;
        snprintf(err_buf, err_cap, "failed to open input_path: %s", input_path);
        return -1;
    }

    uint64_t raw_bytes_u64 = 0;
    if (get_file_size(fp, &raw_bytes_u64) != 0 || raw_bytes_u64 == 0ULL || (raw_bytes_u64 & 1ULL) != 0ULL) {
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "input file must be non-empty with even byte count (uint16 BF16)");
        return -1;
    }
    if (raw_bytes_u64 > (uint64_t)SIZE_MAX) {
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "input file exceeds SIZE_MAX");
        return -1;
    }

    size_t raw_bytes = (size_t)raw_bytes_u64;
    size_t n_weights = raw_bytes / 2u;
    size_t nblk = (n_weights + (size_t)XENO_V7_BLK - 1u) / (size_t)XENO_V7_BLK;

    /* Worst-case block output across v7 (all exceptions) and v7e4 */
    size_t blk_worst = 8u + sizeof(XenoV7E4Hdr) + (size_t)XENO_V7_BLK * 6u;
    if (nblk > SIZE_MAX / blk_worst) {
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "input size overflows compression buffer");
        return -1;
    }

    uint16_t *w_in  = (uint16_t *)xeno_alloc(64u, raw_bytes);
    uint16_t *w_out = (uint16_t *)xeno_alloc(64u, raw_bytes);
    uint8_t  *comp  = (uint8_t *)xeno_alloc(64u, nblk * blk_worst);
    size_t   *offs  = (size_t *)malloc(nblk * sizeof(size_t));
    if (!w_in || !w_out || !comp || !offs) {
        xeno_free(w_in);
        xeno_free(w_out);
        xeno_free(comp);
        free(offs);
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "out of memory allocating compression buffers");
        return -1;
    }

    if (read_exact_bytes(fp, w_in, raw_bytes) != 0) {
        xeno_free(w_in);
        xeno_free(w_out);
        xeno_free(comp);
        free(offs);
        fclose(fp);
        *err_code = -32000;
        snprintf(err_buf, err_cap, "failed to read BF16 input from %s", input_path);
        return -1;
    }
    fclose(fp);

    memset(w_out, 0, raw_bytes);
    size_t comp_bytes = 0;
    if (use_best) {
        comp_bytes = xeno_compress_bf16_best(w_in, n_weights, comp, offs);
        xeno_decompress_bf16_best(comp, offs, n_weights, w_out);
    } else {
        comp_bytes = xeno_compress_bf16(w_in, n_weights, comp, offs);
        xeno_decompress_bf16(comp, offs, n_weights, w_out);
    }

    int bit_exact = (memcmp(w_in, w_out, raw_bytes) == 0) ? 1 : 0;

    xeno_free(w_in);
    xeno_free(w_out);
    xeno_free(comp);
    free(offs);

    double ratio = (double)comp_bytes / (double)raw_bytes;
    if (sb_appendf(
            out_json,
            "{\"raw_bytes\":%llu,\"compressed_bytes\":%llu,\"n_weights\":%llu,"
            "\"n_blocks\":%llu,\"mode\":\"%s\",\"ratio\":%.6f,\"ratio_pct\":%.4f,\"bit_exact\":%s}",
            (unsigned long long)raw_bytes,
            (unsigned long long)comp_bytes,
            (unsigned long long)n_weights,
            (unsigned long long)nblk,
            mode_name,
            ratio,
            ratio * 100.0,
            bit_exact ? "true" : "false") != 0) {
        *err_code = -32000;
        snprintf(err_buf, err_cap, "out of memory formatting compression response");
        return -1;
    }
    return 0;
}

/* ============================================================================
 * MCP JSON-RPC 2.0 Server Loop
 * ============================================================================ */

static void send_rpc_result(const JsonVal *id, const char *result_json) {
    StrBuf sb;
    sb_init(&sb);
    sb_append(&sb, "{\"jsonrpc\":\"2.0\",\"id\":");
    json_serialize(id, &sb);
    sb_append(&sb, ",\"result\":");
    sb_append(&sb, result_json);
    sb_append(&sb, "}\n");
    fwrite(sb.data, 1u, sb.len, stdout);
    fflush(stdout);
    sb_free(&sb);
}

static void send_rpc_error(const JsonVal *id, int code, const char *msg) {
    StrBuf sb;
    sb_init(&sb);
    sb_append(&sb, "{\"jsonrpc\":\"2.0\",\"id\":");
    json_serialize(id, &sb);
    sb_appendf(&sb, ",\"error\":{\"code\":%d,\"message\":", code);
    sb_append_json_str(&sb, msg, strlen(msg));
    sb_append(&sb, "}}\n");
    fwrite(sb.data, 1u, sb.len, stdout);
    fflush(stdout);
    sb_free(&sb);
}

static const char *k_tools_list_json =
    "{\"tools\":["
      "{"
        "\"name\":\"xpv4_build_mmap\","
        "\"description\":\"Build a 4 KiB-paged out-of-core .xpv4 index file on disk from a float32 binary vector file.\","
        "\"inputSchema\":{"
          "\"type\":\"object\","
          "\"properties\":{"
            "\"input_path\":{\"type\":\"string\",\"description\":\"Path to raw float32 binary vector file\"},"
            "\"output_path\":{\"type\":\"string\",\"description\":\"Destination path for .xpv4 index file\"},"
            "\"rows\":{\"type\":\"integer\",\"minimum\":1,\"description\":\"Number of vectors (rows)\"},"
            "\"dim\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":512,\"description\":\"Vector dimension (1..512)\"},"
            "\"pages\":{\"type\":\"integer\",\"minimum\":1,\"description\":\"Optional page budget or super-page hint\"},"
            "\"i8\":{\"type\":\"boolean\",\"description\":\"Optional: persist INT8 prefilter tier (default true)\"},"
            "\"ortho_seed\":{\"type\":\"integer\",\"minimum\":0,\"description\":\"Optional: non-negative seed for Secret Orthogonal Walsh-Hadamard transform (0 = disabled)\"}"
          "},"
          "\"required\":[\"input_path\",\"output_path\",\"rows\",\"dim\"]"
        "}"
      "},"
      "{"
        "\"name\":\"xpv4_search_mmap\","
        "\"description\":\"Open a .xpv4 file via XPv4Mmap and execute exact dual-bound Top-K search with optional INT8 prefilter.\","
        "\"inputSchema\":{"
          "\"type\":\"object\","
          "\"properties\":{"
            "\"index_path\":{\"type\":\"string\",\"description\":\"Path to .xpv4 index file\"},"
            "\"query\":{\"type\":\"array\",\"items\":{\"type\":\"number\"},\"description\":\"Query float vector\"},"
            "\"k\":{\"type\":\"integer\",\"minimum\":1,\"description\":\"Number of top results to return\"},"
            "\"prefilter\":{\"type\":[\"string\",\"boolean\"],\"description\":\"Optional INT8 prefilter ('auto', 'i8', 'off', true, false)\"},"
            "\"gamma\":{\"type\":\"integer\",\"enum\":[0,1],\"description\":\"Optional metric: 0=IP (default), 1=isometric L2\"},"
            "\"score_scale\":{\"type\":\"number\",\"description\":\"Optional score multiplier (default 1.0; 0 uses 1/sqrt(dim))\"},"
            "\"ortho_seed\":{\"type\":\"integer\",\"minimum\":0,\"description\":\"Optional: non-negative seed for Secret Orthogonal Walsh-Hadamard query transform (0 = disabled)\"}"
          "},"
          "\"required\":[\"index_path\",\"query\",\"k\"]"
        "}"
      "},"
      "{"
        "\"name\":\"xpv4_plato_search_mmap\","
        "\"description\":\"Query a frozen space-A .xpv4 index from a different embedder space-B (d_B != d_A) via a binary .plato Procrustes adjoint key with zero rebuild.\","
        "\"inputSchema\":{"
          "\"type\":\"object\","
          "\"properties\":{"
            "\"index_path\":{\"type\":\"string\",\"description\":\"Path to .xpv4 index file built in space A\"},"
            "\"plato_key_path\":{\"type\":\"string\",\"description\":\"Path to binary PLTO .plato transform file\"},"
            "\"query\":{\"type\":\"array\",\"items\":{\"type\":\"number\"},\"description\":\"Query float vector in space B (length d_B)\"},"
            "\"k\":{\"type\":\"integer\",\"minimum\":1,\"description\":\"Number of top results to return\"},"
            "\"prefilter\":{\"type\":[\"string\",\"boolean\"],\"description\":\"Optional INT8 prefilter ('auto', 'i8', 'off', true, false)\"},"
            "\"gamma\":{\"type\":\"integer\",\"enum\":[0,1],\"description\":\"Optional metric: 0=IP (default), 1=isometric L2\"},"
            "\"score_scale\":{\"type\":\"number\",\"description\":\"Optional score multiplier (default 1.0; 0 uses 1/sqrt(dim))\"},"
            "\"ortho_seed\":{\"type\":\"integer\",\"minimum\":0,\"description\":\"Optional: non-negative seed for Secret Orthogonal Walsh-Hadamard transform (0 = disabled)\"}"
          "},"
          "\"required\":[\"index_path\",\"plato_key_path\",\"query\",\"k\"]"
        "}"
      "},"
      "{"
        "\"name\":\"xeno_compress_check\","
        "\"description\":\"Compress and round-trip verify (memcmp == 0) a uint16 BF16 raw binary file using core/xeno_cross.h.\","
        "\"inputSchema\":{"
          "\"type\":\"object\","
          "\"properties\":{"
            "\"input_path\":{\"type\":\"string\",\"description\":\"Path to raw uint16 BF16 binary file\"},"
            "\"mode\":{\"type\":\"string\",\"enum\":[\"auto\",\"best\",\"v7\"],\"description\":\"Compression mode ('auto'/'best' default or 'v7')\"}"
          "},"
          "\"required\":[\"input_path\"]"
        "}"
      "}"
    "]}";

static void handle_tools_call(const JsonVal *id, const JsonVal *params) {
    if (!params || params->type != JSON_OBJ) {
        send_rpc_error(id, -32602, "tools/call requires an object 'params'");
        return;
    }

    const JsonVal *vname = json_obj_get(params, "name");
    if (!vname || vname->type != JSON_STR || vname->u.str.len == 0u) {
        send_rpc_error(id, -32602, "tools/call requires string 'params.name'");
        return;
    }

    JsonVal empty_args;
    memset(&empty_args, 0, sizeof(empty_args));
    empty_args.type = JSON_OBJ;

    const JsonVal *args = json_obj_get(params, "arguments");
    if (!args) {
        args = &empty_args;
    } else if (args->type != JSON_OBJ) {
        send_rpc_error(id, -32602, "'params.arguments' must be an object");
        return;
    }

    StrBuf tool_out;
    sb_init(&tool_out);
    int err_code = -32602;
    char err_buf[512];
    err_buf[0] = '\0';

    int rc = -1;
    const char *tname = vname->u.str.str;
    if (strcmp(tname, "xpv4_build_mmap") == 0) {
        rc = tool_xpv4_build_mmap(args, &tool_out, &err_code, err_buf, sizeof(err_buf));
    } else if (strcmp(tname, "xpv4_search_mmap") == 0) {
        rc = tool_xpv4_search_mmap(args, &tool_out, &err_code, err_buf, sizeof(err_buf));
    } else if (strcmp(tname, "xpv4_plato_search_mmap") == 0) {
        rc = tool_xpv4_plato_search_mmap(args, &tool_out, &err_code, err_buf, sizeof(err_buf));
    } else if (strcmp(tname, "xeno_compress_check") == 0) {
        rc = tool_xeno_compress_check(args, &tool_out, &err_code, err_buf, sizeof(err_buf));
    } else {
        err_code = -32602;
        snprintf(err_buf, sizeof(err_buf), "unknown tool: %s", tname);
        rc = -1;
    }

    if (rc != 0) {
        sb_free(&tool_out);
        send_rpc_error(id, err_code, err_buf[0] ? err_buf : "tool execution failed");
        return;
    }

    StrBuf res;
    sb_init(&res);
    sb_append(&res, "{\"content\":[{\"type\":\"text\",\"text\":");
    sb_append_json_str(&res, tool_out.data ? tool_out.data : "{}", tool_out.len);
    sb_append(&res, "}],\"isError\":false}");
    send_rpc_result(id, res.data);
    sb_free(&res);
    sb_free(&tool_out);
}

static void handle_rpc_line(const char *line, size_t len) {
    /* Skip blank / whitespace-only lines */
    size_t i = 0;
    while (i < len && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) i++;
    if (i == len) return;

    JsonVal req;
    if (json_parse(line, len, &req) != 0) {
        send_rpc_error(NULL, -32700, "Parse error");
        return;
    }

    if (req.type != JSON_OBJ) {
        json_free(&req);
        send_rpc_error(NULL, -32600, "Invalid Request");
        return;
    }

    const JsonVal *id = json_obj_get(&req, "id");
    const JsonVal *ver = json_obj_get(&req, "jsonrpc");
    const JsonVal *meth = json_obj_get(&req, "method");

    if (!ver || ver->type != JSON_STR || strcmp(ver->u.str.str, "2.0") != 0 ||
        !meth || meth->type != JSON_STR) {
        send_rpc_error(id, -32600, "Invalid Request");
        json_free(&req);
        return;
    }

    const char *method = meth->u.str.str;

    /* Notifications (e.g. notifications/initialized) produce no response */
    if (strcmp(method, "notifications/initialized") == 0 || !id) {
        json_free(&req);
        return;
    }

    if (strcmp(method, "initialize") == 0) {
        char init_res[512];
        snprintf(
            init_res, sizeof(init_res),
            "{\"protocolVersion\":\"%s\",\"capabilities\":{\"tools\":{}},"
            "\"serverInfo\":{\"name\":\"%s\",\"version\":\"%s\"}}",
            XENO_MCP_PROTOCOL_VERSION,
            XENO_MCP_SERVER_NAME,
            XENO_MCP_SERVER_VERSION);
        send_rpc_result(id, init_res);
    } else if (strcmp(method, "ping") == 0) {
        send_rpc_result(id, "{}");
    } else if (strcmp(method, "tools/list") == 0) {
        send_rpc_result(id, k_tools_list_json);
    } else if (strcmp(method, "tools/call") == 0) {
        handle_tools_call(id, json_obj_get(&req, "params"));
    } else {
        send_rpc_error(id, -32601, "Method not found");
    }

    json_free(&req);
}

static int read_line_alloc(FILE *fp, StrBuf *line, int *too_long) {
    line->len = 0;
    if (line->data) line->data[0] = '\0';
    *too_long = 0;

    int c = fgetc(fp);
    if (c == EOF) return 0;

    for (;;) {
        if (c == '\n') break;
        if (c != '\r') {
            if (line->len >= XENO_MCP_MAX_LINE_BYTES) {
                *too_long = 1;
                while ((c = fgetc(fp)) != EOF && c != '\n') {}
                return 1;
            }
            if (sb_append_ch(line, (char)c) != 0) {
                *too_long = 1;
                while ((c = fgetc(fp)) != EOF && c != '\n') {}
                return 1;
            }
        }
        c = fgetc(fp);
        if (c == EOF) break;
    }
    return 1;
}

static int run_mcp_loop(void) {
#if defined(_WIN32)
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    StrBuf line;
    sb_init(&line);
    int too_long = 0;
    while (read_line_alloc(stdin, &line, &too_long)) {
        if (too_long) {
            send_rpc_error(NULL, -32700, "Request exceeds maximum line size");
            continue;
        }
        if (line.data && line.len > 0u) {
            handle_rpc_line(line.data, line.len);
        }
    }
    sb_free(&line);
    return 0;
}

/* ============================================================================
 * CLI Entrypoints (--version, --health, --mcp)
 * ============================================================================ */

static void print_health_json(void) {
#if defined(_WIN32)
    const char *plat = "windows";
#elif defined(__linux__)
    const char *plat = "linux";
#else
    const char *plat = "posix";
#endif
    int has_avx2 = 0, has_avx512 = 0, has_bmi2 = 0, has_fma = 0, has_neon = 0, force_scalar = 0, has_omp = 0;
#if defined(__AVX2__)
    has_avx2 = 1;
#endif
#if defined(__AVX512F__)
    has_avx512 = 1;
#endif
#if defined(__BMI2__)
    has_bmi2 = 1;
#endif
#if defined(__FMA__)
    has_fma = 1;
#endif
#if defined(__aarch64__) || defined(__ARM_NEON)
    has_neon = 1;
#endif
#if defined(XENO_FORCE_SCALAR)
    force_scalar = 1;
#endif
#if defined(_OPENMP)
    has_omp = 1;
#endif
    printf(
        "{\"status\":\"ok\",\"server\":\"%s\",\"version\":\"%s\",\"platform\":\"%s\","
        "\"simd\":{\"avx2\":%s,\"avx512\":%s,\"bmi2\":%s,\"fma\":%s,\"neon\":%s,\"force_scalar\":%s,"
        "\"xeno_have_avx2\":%d,\"xeno_have_neon\":%d,\"openmp\":%s},"
        "\"limits\":{\"max_dim\":%u,\"superpage_vecs\":%u,\"chunk_vecs\":%u,"
        "\"mmap_page_bytes\":%llu,\"v7_block_weights\":%u}}\n",
        XENO_MCP_SERVER_NAME,
        XENO_MCP_SERVER_VERSION,
        plat,
        has_avx2 ? "true" : "false",
        has_avx512 ? "true" : "false",
        has_bmi2 ? "true" : "false",
        has_fma ? "true" : "false",
        has_neon ? "true" : "false",
        force_scalar ? "true" : "false",
        XENO_HAVE_AVX2,
        XENO_HAVE_NEON,
        has_omp ? "true" : "false",
        XENO_XPV4_MAX_D,
        XENO_XPV4_SUPERPAGE,
        XENO_XPV4_CHUNK,
        (unsigned long long)XENO_XPV4_MMAP_PAGE,
        (unsigned int)XENO_V7_BLK);
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc <= 1) {
        return run_mcp_loop();
    }
    if (argc == 2) {
        if (strcmp(argv[1], "--mcp") == 0) {
            return run_mcp_loop();
        }
        if (strcmp(argv[1], "--version") == 0) {
            printf("%s %s\n", XENO_MCP_SERVER_NAME, XENO_MCP_SERVER_VERSION);
            return 0;
        }
        if (strcmp(argv[1], "--health") == 0) {
            print_health_json();
            return 0;
        }
    }
    fprintf(stderr, "Usage: %s [--mcp | --health | --version]\n", argv[0]);
    return 2;
}
