#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""XENO spec & conformance checker with mandatory --plant-fault controls.

Inspired by Morrowmake/fitq check_spec.py. Audits:
  1. FITQ (core/xeno_fitq.h): all 19 FORMAT.md §6.8 vectors on BOTH normative C99 ref
     and AVX2 tile decoder (memcmp == 0), unknown-name refusal, all-zero invariant,
     and pad-bit / ring-width rejection.
  2. XNF8 (core/xeno_fp8.c): CRC32C-protected FP8 E4M3 + UE8M0 group round-trip.
  3. XTFQ (xeno_py/xeno_py/tfq.py): lossless Tier-1 + Tier-2 XOR residual round-trip.
  4. drafter.target (xeno_py/xeno_py/pack_store.py): generic & pinned binding checks.

  5. FITQ2 (core/xeno_fitq2.h + xeno_py/xeno_py/fitq2.py): all 19 FITQ 2.0 vectors
     (15 full tiles + 4 short rings) on C99 scalar & AVX2, signed-i8 factored-centre,
     block-128 A8 ties-to-even + 1e-8 floor, pad-bit/V16/legacy-code refusals,
     normative float-free v2 weights_sha256 vector & single/sharded container round-trip.

Usage:
  python tools/check_xeno_spec.py
  python tools/check_xeno_spec.py --plant-fault all       # must exit 1
  python tools/check_xeno_spec.py --plant-fault fitq      # must exit 1
  python tools/check_xeno_spec.py --plant-fault fitq2     # must exit 1
  python tools/check_xeno_spec.py --plant-fault xnf8      # must exit 1
  python tools/check_xeno_spec.py --plant-fault xtfq      # must exit 1
  python tools/check_xeno_spec.py --plant-fault drafter   # must exit 1
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import platform
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xeno_py"))

from xeno_py import tfq  # noqa: E402
from xeno_py.fitq2 import (  # noqa: E402
    FITQ2_CODE_ORDER,
    FITQ2_CODES,
    ExactRecord,
    Fitq2FormatError,
    Fitq2Reader,
    Fitq2Writer,
    PackedRecord,
    SignRecord,
    decode_rings,
    logical_weights_sha256_v2,
    matrix_to_input_major,
    pack_sign_bits,
    quantize_a8_blocks,
    ring_word_counts,
)
from xeno_py.pack_store import (  # noqa: E402
    DrafterTargetRef,
    PackVerificationError,
    compute_config_sha256,
    compute_weights_sha256,
    compute_weights_sha256_v2,
    verify_drafter_pair,
)

CODES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")
FITQ2_SHORT_RINGS = (("fq0p5", 64), ("fq0p75", 192), ("fq1", 160), ("fq5p5", 128))
MADE_UP = ("t7", "t1", "T3", "t3 ", "unknown", "")
RULE_FAIL = {
    9: "unknown code name was not refused by fitq_code_by_name",
    11: "all-zero invariant failed",
    12: "planted pad-bit or ring-width fault was not rejected by fitq_check_pad_bits",
    13: "AVX2 tile decoder diverged from C99 reference decoder",
}


def _parse_vectors(txt: str) -> list[dict]:
    out, cur = [], None
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if p[0] == "code":
            cur = dict(code=p[1], ring=int(p[3]) if len(p) > 3 and p[2] == "ring" else 256)
            out.append(cur)
        elif p[0] == "unit":
            cur["unit"] = p[1]
        elif p[0] == "srow":
            cur["srow"] = int(p[1], 16)
        elif p[0] == "words":
            cur.setdefault("words", []).extend(int(x, 16) for x in p[1:])
        elif p[0] in ("q[0:64]", "q[0:32]"):
            cur.setdefault("q", []).extend(int(x) for x in p[1:])
        elif p[0] == "sum":
            cur["sum"] = int(p[1])
        elif p[0] == "check":
            cur["check"] = int(p[1], 16)
        elif p[0] == "w[0:8]":
            cur["w"] = [int(x, 16) for x in p[1:]]
        else:
            sys.exit(f"vector line not understood: {line}")
    return out


def _unit_c(u: str) -> str:
    kind, hx = u.split(":")
    if kind != "f32":
        sys.exit(f"unit {u}: expected f32:<hex>")
    return f"(double)u32f(0x{hx}u)"


def check_fitq(vectors_path: Path, plant_fault: bool) -> bool:
    vecs = _parse_vectors(vectors_path.read_text(encoding="utf-8"))
    if plant_fault:
        for v in vecs:
            if v["code"] == "t4" and v["ring"] == 256:
                v["words"][0] ^= 1
                break

    lines = [
        "#include <stdio.h>",
        "#include <string.h>",
        '#include "xeno_fitq.h"',
        "static float u32f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }",
        "int main(void) { uint8_t q[256]; const fitq_code_type *c; float x; uint32_t b;",
        "#if defined(__AVX2__)",
        "  uint8_t qa[256];",
        "#endif",
    ]
    for v in vecs:
        ws = ", ".join(f"0x{w:08X}u" for w in v["words"])
        n, nw = v["ring"], len(v["words"])
        lines += [
            f'  c = fitq_code_by_name("{v["code"]}"); if (!c) return 2;',
            f"  if ({n} == 256 && {nw} != c->W) return 3;",
            f"  if ({n} % 32 || {nw} != ({n} / c->V * c->kS + 31) / 32) return 4;",
            f"  {{ static const uint32_t ww[{nw}] = {{{ws}}};",
            f"     if (fitq_check_pad_bits(c, ww, {n}) != 0) return 5;",
        ]
        if n == 256:
            lines += [
                "     fitq_decode_tile_ref(c, ww, q);",
                "#if defined(__AVX2__)",
                "     fitq_decode_tile_avx2(c, ww, qa);",
                "     if (memcmp(q, qa, 256) != 0) return 13;",
                "#endif",
            ]
        else:
            lines.append(f"     fitq_decode_ring_ref(c, ww, {n}, q);")
        lines += [
            "  }",
            f'  printf("{v["code"]}/{n}");',
            f'  for (int i = 0; i < {n}; i++) printf(" %d", q[i]);',
            '  printf(" |");',
        ]
        if "w" in v:
            lines.append(
                f"  for (int i = 0; i < 8; i++) {{ x = fitq_packed_weight(c, q[i], {_unit_c(v['unit'])}, "
                f"0x{v['srow']:04X}); memcpy(&b, &x, 4); printf(\" %08X\", b); }}"
            )
        lines.append('  printf("\\n");')

    for bad_name in MADE_UP:
        lines.append(f'  if (fitq_code_by_name("{bad_name}")) return 9;')
    for sc in CODES:
        lines.append(
            f'  {{ static const uint32_t z[48] = {{0}}; c = fitq_code_by_name("{sc}"); '
            f'fitq_decode_tile_ref(c, z, q); for (int i = 0; i < 256; i++) if (q[i] != 0) return 11;\n'
            f"#if defined(__AVX2__)\n"
            f'     fitq_decode_tile_avx2(c, z, qa); if (memcmp(q, qa, 256) != 0) return 13;\n'
            f"#endif\n"
            f"  }}"
        )
    lines += [
        '  { uint32_t bad[3] = {0}; bad[2] = 1u; if (fitq_check_pad_bits(fitq_code_by_name("t2p5"), bad, 32) == 0) return 12; }',
        '  { uint32_t bad[4] = {0}; bad[1] = 1u; if (fitq_check_pad_bits(fitq_code_by_name("t3p5"), bad, 32) == 0) return 12; }',
        '  { uint32_t bad[18] = {0}; bad[7] = 1u; if (fitq_check_pad_bits(fitq_code_by_name("t3p5"), bad, 160) == 0) return 12; }',
        '  { uint32_t bad[4] = {0}; if (fitq_check_pad_bits(fitq_code_by_name("t5"), bad, 16) == 0) return 12; }',
        "  return 0; }",
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        src, exe = Path(d) / "fitq_chk.c", Path(d) / "fitq_chk.exe"
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        # Check strict C99 scalar first, then AVX2 parity
        arch = platform.machine().lower()
        for label, flags in (("C99-scalar", ["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]),
                             ("AVX2", ["-std=c99", "-O3", "-mavx2", "-Wall", "-Wextra", "-Werror"])):
            if label == "AVX2" and arch not in ("x86_64", "amd64"):
                print(f"[FITQ {label}] SKIP (host arch {arch}: AVX2 kernel not compiled in)")
                continue
            r = subprocess.run(
                ["gcc", *flags, f"-I{ROOT / 'core'}", str(src), "-o", str(exe)],
                capture_output=True, text=True,
            )
            if r.returncode:
                print(f"[FITQ {label}] COMPILE FAIL:\n{r.stderr}")
                return False
            res = subprocess.run([str(exe)], capture_output=True, text=True)
            if res.returncode in RULE_FAIL:
                print(f"[FITQ {label}] FAIL (rule {res.returncode}: {RULE_FAIL[res.returncode]})")
                return False
            if res.returncode != 0:
                print(f"[FITQ {label}] FAIL (exit {res.returncode})")
                return False
            out_lines = res.stdout.splitlines()
            fails = 0
            for v, line in zip(vecs, out_lines):
                _, rest = line.split(" ", 1)
                qs, ws = rest.split("|")
                q = [int(x) for x in qs.split()]
                w = [int(x, 16) for x in ws.split()]
                chk = sum((i + 1) * x for i, x in enumerate(q)) & 0xFFFFFFFF
                nq = min(64, len(q))
                ok = (q[:nq] == v["q"] and sum(q) == v["sum"] and chk == v["check"]
                      and ("w" not in v or w == v["w"]))
                fails += not ok
            if fails:
                print(f"[FITQ {label}] FAIL ({fails}/{len(vecs)} vectors mismatched)")
                return False
            print(f"[FITQ {label}] PASS ({len(vecs)}/{len(vecs)} vectors + invariants + ref==avx2)")
    return True


def check_xnf8(plant_fault: bool) -> bool:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        dll_name = "xeno_fp8_chk.dll" if sys.platform == "win32" else "libxeno_fp8_chk.so"
        dll = Path(d) / dll_name
        cmd = ["gcc", "-O3", "-std=c99", "-shared", f"-I{ROOT / 'core'}",
               str(ROOT / "core" / "xeno_fp8.c"), "-o", str(dll)]
        if sys.platform != "win32":
            cmd.extend(["-fPIC", "-lpthread"])
        else:
            cmd.append("-lpthread")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(f"[XNF8] COMPILE FAIL:\n{r.stderr}")
            return False
        lib = ctypes.CDLL(str(dll))
        lib.xnf8_max_compressed_size.argtypes = [ctypes.c_uint32]
        lib.xnf8_max_compressed_size.restype = ctypes.c_size_t
        lib.xnf8_compress_group.argtypes = [
            ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32
        ]
        lib.xnf8_compress_group.restype = ctypes.c_int
        lib.xnf8_decompress_group.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t
        ]
        lib.xnf8_decompress_group.restype = ctypes.c_int

        rows = 64
        row_bytes = 264
        rng = np.random.default_rng(12345)
        raw = rng.integers(0, 256, size=(rows, row_bytes), dtype=np.uint8)
        # realistic clustered UE8M0 scales + FP8 exponents
        raw[:, 256:] = rng.integers(120, 128, size=(rows, 8), dtype=np.uint8)
        raw_b = raw.tobytes()

        cap = lib.xnf8_max_compressed_size(rows)
        pkt_buf = ctypes.create_string_buffer(cap)
        n = lib.xnf8_compress_group(raw_b, rows, pkt_buf, cap, 1)  # CRC32C ON
        if n <= 0:
            print(f"[XNF8] COMPRESS FAIL (rc={n})")
            return False
        pkt = bytearray(pkt_buf.raw[:n])
        if plant_fault:
            pkt[len(pkt) - 1] ^= 0x01
        out_buf = ctypes.create_string_buffer(rows * row_bytes)
        rc = lib.xnf8_decompress_group(bytes(pkt), len(pkt), rows, out_buf, rows * row_bytes)
        if sys.platform == "win32":
            try:
                _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                _k32.FreeLibrary.argtypes = [ctypes.c_void_p]
                _k32.FreeLibrary(ctypes.c_void_p(lib._handle))
            except Exception:
                pass
        if rc != 0:
            print(f"[XNF8] FAIL (CRC32C/decoder rejected packet rc={rc})")
            return False
        if out_buf.raw[:len(raw_b)] != raw_b:
            print("[XNF8] FAIL (payload mismatch)")
            return False
        print(f"[XNF8] PASS (CRC32C round-trip {len(raw_b)} -> {n} B = {100.0 * n / len(raw_b):.2f}%)")
        return True


def check_xtfq(plant_fault: bool, corrupt_offset: bool = False) -> bool:
    rng = np.random.default_rng(7)
    w_f32 = (rng.standard_normal((32, 64)) * 0.2).astype(np.float32)
    w_u16 = (w_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    blob = bytearray(tfq.encode_tfq(w_u16, seed=42))
    if corrupt_offset:
        blob[-5] ^= 0x01
    elif plant_fault:
        t2_payload_off = tfq._HDR_STRUCT.size + 32 * 4 + 32 * (64 // 2) + tfq._T2_STRUCT.size
        blob[t2_payload_off + 32] ^= 0x01
    try:
        dec = tfq.decode_tfq_exact(bytes(blob))
    except Exception as exc:
        tag = "XTFQ-OFF" if corrupt_offset else "XTFQ"
        print(f"[{tag}] FAIL (decoder raised {type(exc).__name__}: {exc})")
        return False
    if not np.array_equal(dec, w_u16):
        tag = "XTFQ-OFF" if corrupt_offset else "XTFQ"
        print(f"[{tag}] FAIL (bit-exact BF16 mismatch after decode_tfq_exact)")
        return False
    print(f"[XTFQ] PASS (bit-exact BF16 round-trip, {len(blob)} B container)")
    return True


def check_drafter(plant_fault: bool) -> bool:
    cfg_sha = compute_config_sha256({"model_type": "qwen4_moe", "hidden_size": 2048})
    tensors = {"layers.0.w1": {"kind": "packed", "code": "t4"}}
    w_sha = compute_weights_sha256(tensors, payload_sha256="a" * 64)
    ref = DrafterTargetRef(model_type="qwen4_moe", config_sha256=cfg_sha, weights_sha256=w_sha)
    chk_w = (("0" if w_sha[0] != "0" else "1") + w_sha[1:]) if plant_fault else w_sha
    try:
        verify_drafter_pair(
            ref,
            target_model_type="qwen4_moe",
            target_config_sha256=cfg_sha,
            target_weights_sha256=chk_w,
        )
    except PackVerificationError as exc:
        print(f"[drafter.target] FAIL ({exc})")
        return False
    print("[drafter.target] PASS (pinned model_type + config_sha256 + weights_sha256)")
    return True


def _fitq2_det_words(code_name: str, ring_vals: int) -> list[int]:
    ct = FITQ2_CODES[code_name]
    ns = ring_vals // ct.V
    wc, wf = ring_word_counts(ns, ct)
    words = []
    for i in range(wc + wf):
        h = hashlib.sha256(f"fitq20-golden:{code_name}:{ring_vals}:{i}".encode()).digest()
        words.append(int.from_bytes(h[:4], "little"))
    cpad = 32 * wc - ns * ct.kS_c
    if cpad > 0:
        words[wc - 1] &= (~((1 << cpad) - 1)) & 0xFFFFFFFF
    if ct.f_bits == 1 and (ns % 8) == 4:
        words[wc + wf - 1] &= 0x0F0F0F0F
    elif ct.f_bits == 3 and (ns % 8) == 4:
        words[wc + wf - 2] &= 0x3F3F3F3F
        words[wc + wf - 1] &= 0x3F3F3F3F
    return words


def check_fitq2(plant_fault: bool) -> bool:
    import math as _math

    vectors = []
    cases = [(c, 256) for c in FITQ2_CODE_ORDER] + list(FITQ2_SHORT_RINGS)
    for cname, rvals in cases:
        words = _fitq2_det_words(cname, rvals)
        ct = FITQ2_CODES[cname]
        q_arr = decode_rings(np.asarray(words, dtype=np.uint32)[None, :], rvals, ct)[0]
        w_f32 = ((q_arr.astype(np.float32) - np.float32(ct.centre)) * np.float32(ct.unit_f32)) * np.float32(0.1375)
        w_u32 = [struct.unpack("<I", struct.pack("<f", float(x)))[0] for x in w_f32[:8]]
        vectors.append((cname, rvals, words, [int(x) for x in q_arr.tolist()], w_u32))

    # Block-128 A8 tie/spike/zero-floor test vector
    x_a8 = np.zeros(256, dtype=np.float32)
    x_a8[0], x_a8[1], x_a8[2], x_a8[3] = 127.0, 0.5, 1.5, 2.5
    x_a8[4], x_a8[5], x_a8[6], x_a8[7] = -0.5, -1.5, -2.5, -127.0
    for i in range(8, 128):
        x_a8[i] = np.float32(_math.sin(i * 1.3) * 37.25)
    a_ref, sc_ref, _ = quantize_a8_blocks(x_a8, block_size=128)
    sc_u32 = [struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in sc_ref.tolist()]
    x_hex = [struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in x_a8.tolist()]

    if plant_fault:
        c0, r0, w0, q0, wu0 = vectors[13]  # fq5p5
        w0 = list(w0)
        w0[0] ^= 1
        vectors[13] = (c0, r0, w0, q0, wu0)

    lines = [
        "#include <math.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "#include <string.h>",
        '#include "xeno_fitq2.h"',
        "int main(void) {",
        "  uint8_t q[256], qa[256];",
        "  const fitq2_code_type *c;",
        '  if (fitq2_code_by_name("t4") || fitq2_code_by_name("fq7") || fitq2_code_by_name("")) return 9;',
        "  for (int ci = 0; ci < XENO_FITQ2_NUM_CODES; ci++) {",
        "    static const uint32_t z[48] = {0};",
        "    fitq2_decode_tile_ref(&FITQ2_CODE_TYPES[ci], z, q);",
        "    fitq2_decode_tile_avx2(&FITQ2_CODE_TYPES[ci], z, qa);",
        "    for (int i = 0; i < 256; i++) if (q[i] != 0 || qa[i] != 0) return 11;",
        "  }",
        '  { uint32_t b[4] = {0}; if (fitq2_check_pad_bits(fitq2_code_by_name("fq0p5"), b, 32) == 0) return 12; }',
        '  { uint32_t b[4] = {0}; if (fitq2_check_pad_bits(fitq2_code_by_name("fq0p5"), b, 96) == 0) return 12; }',
        '  { uint32_t b[8] = {0}; b[7] = 1u; if (fitq2_check_pad_bits(fitq2_code_by_name("fq2p5"), b, 96) == 0) return 12; }',
        '  { uint32_t b[8] = {0}; b[5] = 1u; if (fitq2_check_pad_bits(fitq2_code_by_name("fq1p75"), b, 96) == 0) return 12; }',
        '  { uint32_t b[24] = {0}; if (fitq2_check_pad_bits(fitq2_code_by_name("fq5"), b, 112) == 0) return 12; }',
    ]
    for idx, (cname, rvals, words, q_ref, wu_ref) in enumerate(vectors):
        ws = ", ".join(f"0x{x:08X}u" for x in words)
        qs = ", ".join(str(x) for x in q_ref)
        wus = ", ".join(f"0x{x:08X}u" for x in wu_ref)
        lines += [
            f'  {{ static const uint32_t ww[{len(words)}] = {{{ws}}};',
            f'    static const uint8_t qref[{rvals}] = {{{qs}}};',
            f'    static const uint32_t wref[8] = {{{wus}}};',
            f'    c = fitq2_code_by_name("{cname}"); if (!c) return 2;',
            f'    if (fitq2_check_pad_bits(c, ww, {rvals}) != 0) return 5;',
            f'    fitq2_decode_ring_ref(c, ww, {rvals}, q);',
            f'    for (int i = 0; i < {rvals}; i++) if (q[i] != qref[i]) return {100 + idx};',
        ]
        if rvals == 256:
            lines += [
                "    fitq2_decode_tile_avx2(c, ww, qa);",
                "    if (memcmp(q, qa, 256) != 0) return 13;",
            ]
        lines += [
            "    float u = fitq2_u32_to_f32(c->unit_u32);",
            "    for (int i = 0; i < 8; i++) {",
            "      float wf = fitq2_packed_weight_f32(c, q[i], u, 0.1375f);",
            f"      if (fitq2_f32_to_u32(wf) != wref[i]) return {200 + idx};",
            "    }",
            "    int64_t dot_u = 0, dot_s = 0, sum_a = 0; int nx = fitq2_needs_signed_xor(c);",
            f"    for (int i = 0; i < {rvals}; i++) {{",
            "      int8_t av = (int8_t)((i * 7 - 31) % 61); if (av == 0) av = 1;",
            "      sum_a += av; dot_u += (int64_t)q[i] * av;",
            "      dot_s += (int64_t)(nx ? (int8_t)(q[i] ^ 0x80u) : (int8_t)q[i]) * av;",
            "    }",
            "    double eu = (double)dot_u - (double)c->centre * (double)sum_a;",
            "    double es = (double)dot_s - (double)(c->centre - (nx ? 128.0f : 0.0f)) * (double)sum_a;",
            "    if (fabs(eu - es) > 1e-9) return 30;",
            "    if (sum_a != 0 && fabs((double)dot_u - eu) < 1e-6) return 31;",
            "  }",
        ]
    xh_s = ", ".join(f"fitq2_u32_to_f32(0x{v:08X}u)" for v in x_hex)
    ar_s = ", ".join(str(int(v)) for v in a_ref.tolist())
    sr_s = ", ".join(f"0x{v:08X}u" for v in sc_u32)
    lines += [
        f"  {{ float xa[256] = {{{xh_s}}}; int8_t ao[256]; float so[2];",
        f"    static const int8_t aref[256] = {{{ar_s}}};",
        f"    static const uint32_t sref[2] = {{{sr_s}}};",
        "    fitq2_quantize_a8_block128(xa, 256, ao, so, NULL);",
        "    for (int i = 0; i < 256; i++) if (ao[i] != aref[i]) return 40;",
        "    for (int b = 0; b < 2; b++) if (fitq2_f32_to_u32(so[b]) != sref[b]) return 41;",
        "  }",
        "  return 0;",
        "}",
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        td = Path(d)
        src, exe = td / "fitq2_chk.c", td / "fitq2_chk.exe"
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        arch = platform.machine().lower()
        for label, flags in (
            ("C99-scalar", ["-DXENO_FORCE_SCALAR=1", "-DNDEBUG", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off"]),
            ("AVX2", ["-std=c99", "-O3", "-mavx2", "-Wall", "-Wextra", "-Werror"]),
        ):
            if label == "AVX2" and arch not in ("x86_64", "amd64"):
                print(f"[FITQ2 {label}] SKIP (host arch {arch})")
                continue
            r = subprocess.run(
                ["gcc", *flags, f"-I{ROOT / 'core'}", str(src), "-lm", "-o", str(exe)],
                capture_output=True, text=True,
            )
            if r.returncode:
                print(f"[FITQ2 {label}] COMPILE FAIL:\n{r.stderr}")
                return False
            res = subprocess.run([str(exe)], capture_output=True, text=True)
            if res.returncode != 0:
                print(f"[FITQ2 {label}] FAIL (exit {res.returncode})")
                return False
            print(f"[FITQ2 {label}] PASS ({len(vectors)}/{len(vectors)} vectors + signed-i8 + A8 ties + invariants)")

        # Normative float-free v2 weights_sha256 vector & container v2 single/sharded round-trip
        unit_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
        tsha_vec = {"L0.in.q": "11" * 32, "model.layers.0.self_attn.q_proj.weight": "22" * 32}
        tens_vec = {
            "L0.in.q": {"block": 16, "kind": "signs", "layer": 0, "n": 16, "parts": {"bits": "L0.in.q.signs"}, "role": "signs", "shape": [16], "shard": 0},
            "model.layers.0.self_attn.q_proj.weight": {
                "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
                "parts": {"s_row": "model.layers.0.self_attn.q_proj.weight.s_row", "streams": "model.layers.0.self_attn.q_proj.weight.streams"},
                "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16], "sign_in": "L0.in.q",
                "tile_order": "input_major", "unit": unit_f32, "shard": 1,
            },
        }
        want_sha = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"
        if logical_weights_sha256_v2(tsha_vec, tens_vec) != want_sha or compute_weights_sha256_v2(tsha_vec, tens_vec) != want_sha:
            print("[FITQ2 Container] FAIL (weights_sha256 vector mismatch)")
            return False

        w0 = np.asarray(_fitq2_det_words("fq0p5", 256), dtype=np.uint32)
        w1 = w0 ^ np.uint32(0xA5A55A5A)
        st_im = matrix_to_input_major(np.stack([w0, w1], axis=0).reshape(2, 1, 4), 32, 16)
        recs = [
            SignRecord(name="L0.in.k", layer=0, n=16, block=16, bits=pack_sign_bits(np.zeros(16, dtype=np.uint8))),
            PackedRecord(
                name="model.layers.0.k_proj.weight", layer=0, shape=(32, 16), code="fq0p5",
                streams_in_major=st_im, s_row=np.linspace(0.05, 0.25, 32, dtype=np.float32),
                role="attn", rot_in=16, rot_out=1, sign_in="L0.in.k",
            ),
            ExactRecord(name="model.layers.0.norm.weight", layer=0, dtype="BF16", data=np.full(32, 0x3F80, dtype="<u2")),
        ]
        d_s, d_sh = td / "v2_single", td / "v2_sharded"
        ws, wsh = Fitq2Writer(d_s, shard_bytes=0), Fitq2Writer(d_sh, shard_bytes=256)
        for rec in recs:
            ws.add(rec)
            wsh.add(rec)
        rs, rsh = ws.close(), wsh.close()
        if rs["weights_sha256"] != rsh["weights_sha256"]:
            print("[FITQ2 Container] FAIL (single != sharded weights_sha256)")
            return False
        with Fitq2Reader(d_sh) as rd:
            if rd.weights_sha256 != rs["weights_sha256"]:
                print("[FITQ2 Container] FAIL (reader weights_sha256 mismatch)")
                return False
        try:
            wdup = Fitq2Writer(d_sh, shard_bytes=256)
            wdup.add(recs[-1])
            wdup.close()
            print("[FITQ2 Container] FAIL (overwrite guard missed)")
            return False
        except Fitq2FormatError:
            pass
        print("[FITQ2 Container] PASS (v2 weights_sha256 + single/sharded invariance + overwrite guard)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", type=Path, default=ROOT / "tests" / "fitq_vectors.txt")
    ap.add_argument(
        "--plant-fault",
        choices=("none", "all", "fitq", "fitq2", "xnf8", "xtfq", "xtfq-off", "drafter"),
        default="none",
        help="Plant 1-bit fault in selected suite(s) (must exit 1).",
    )
    args = ap.parse_args()
    pf = args.plant_fault

    results = {
        "fitq": check_fitq(args.vectors, plant_fault=(pf in ("all", "fitq"))),
        "fitq2": check_fitq2(plant_fault=(pf in ("all", "fitq2"))),
        "xnf8": check_xnf8(plant_fault=(pf in ("all", "xnf8"))),
        "xtfq": check_xtfq(plant_fault=(pf in ("all", "xtfq"))),
        "drafter": check_drafter(plant_fault=(pf in ("all", "drafter"))),
    }
    if pf in ("all", "xtfq-off"):
        results["xtfq-off"] = check_xtfq(plant_fault=False, corrupt_offset=True)
    if pf == "all":
        caught = [k for k, ok in results.items() if not ok]
        missed = [k for k, ok in results.items() if ok]
        print(f"PLANT-FAULT SUMMARY: caught={caught}, missed={missed}")
        return 1 if results and not missed else 2
    if pf != "none":
        ok = results[pf]
        print(f"PLANT-FAULT ({pf}): {'CAUGHT (exit 1)' if not ok else 'MISSED (ERROR!)'}")
        return 1 if not ok else 2

    all_ok = all(results.values())
    print("CHECK_XENO_SPEC PASS" if all_ok else f"CHECK_XENO_SPEC FAIL: {results}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
