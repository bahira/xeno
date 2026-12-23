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

Usage:
  python tools/check_xeno_spec.py
  python tools/check_xeno_spec.py --plant-fault all       # must exit 1
  python tools/check_xeno_spec.py --plant-fault fitq      # must exit 1
  python tools/check_xeno_spec.py --plant-fault xnf8      # must exit 1
  python tools/check_xeno_spec.py --plant-fault xtfq      # must exit 1
  python tools/check_xeno_spec.py --plant-fault drafter   # must exit 1
"""
from __future__ import annotations

import argparse
import ctypes
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xeno_py"))

from xeno_py import tfq  # noqa: E402
from xeno_py.pack_store import (  # noqa: E402
    DrafterTargetRef,
    PackVerificationError,
    compute_config_sha256,
    compute_weights_sha256,
    verify_drafter_pair,
)

CODES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")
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

    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d) / "fitq_chk.c", Path(d) / "fitq_chk.exe"
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        # Check strict C99 scalar first, then AVX2 parity
        for label, flags in (("C99-scalar", ["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]),
                             ("AVX2", ["-std=c99", "-O3", "-mavx2", "-Wall", "-Wextra", "-Werror"])):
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
    if sys.platform == "win32":
        # core/xeno_fp8.c uses POSIX pread/pwrite/sysconf/fsync/posix_memalign;
        # audit portable XNF8 integrity primitive (core/xeno_crc32c_heal.h) on Windows.
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "crc_chk.c"
            exe = Path(d) / "crc_chk.exe"
            flip = "buf[17] ^= 0x01u;" if plant_fault else ""
            src.write_text(
                '#include <stdio.h>\n#include <stdint.h>\n#include "crc32c.h"\n'
                "int main(void) {\n"
                "  crc32c_init();\n"
                "  uint8_t buf[64];\n"
                "  for (int i = 0; i < 64; i++) buf[i] = (uint8_t)(i * 37u + 11u);\n"
                "  uint32_t want = crc32c(0u, buf, 64);\n"
                "  if (crc32c_sw(0u, buf, 64) != want) { printf(\"sw/hw mismatch\\n\"); return 2; }\n"
                f"  {flip}\n"
                "  uint32_t got = crc32c(0u, buf, 64);\n"
                "  if (got != want) { printf(\"crc mismatch want=%08X got=%08X\\n\", want, got); return 1; }\n"
                "  printf(\"crc=%08X\\n\", got);\n"
                "  return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            r = subprocess.run(
                ["gcc", "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror",
                 f"-I{ROOT / 'core'}", str(src), "-o", str(exe)],
                capture_output=True, text=True,
            )
            if r.returncode:
                print(f"[XNF8/CRC32C] COMPILE FAIL:\n{r.stderr}")
                return False
            res = subprocess.run([str(exe)], capture_output=True, text=True)
            if res.returncode != 0:
                print(f"[XNF8/CRC32C] FAIL ({res.stdout.strip()})")
                return False
            print(f"[XNF8/CRC32C] PASS (win32 portable integrity check, {res.stdout.strip()}; full xeno_fp8.c requires POSIX)")
            return True
    with tempfile.TemporaryDirectory() as d:
        dll = Path(d) / "xeno_fp8_chk.dll"
        cmd = ["gcc", "-O3", "-std=c99", "-shared", f"-I{ROOT / 'core'}",
               str(ROOT / "core" / "xeno_fp8.c"), "-o", str(dll)]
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
        if rc != 0:
            print(f"[XNF8] FAIL (CRC32C/decoder rejected packet rc={rc})")
            return False
        if out_buf.raw[:len(raw_b)] != raw_b:
            print("[XNF8] FAIL (payload mismatch)")
            return False
        print(f"[XNF8] PASS (CRC32C round-trip {len(raw_b)} -> {n} B = {100.0 * n / len(raw_b):.2f}%)")
        return True


def check_xtfq(plant_fault: bool) -> bool:
    rng = np.random.default_rng(7)
    w_f32 = (rng.standard_normal((32, 64)) * 0.2).astype(np.float32)
    w_u16 = (w_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    blob = bytearray(tfq.encode_tfq(w_u16, seed=42))
    if plant_fault:
        # Flip 1 bit inside the active Tier-2 compressed payload (right after header,
        # Tier-1 absmax+packed, and T2 length header) rather than padded BLK tail or off_bytes.
        # Note: flipping off_bytes exposes an unchecked OOB access violation in xeno_core.dll.
        t2_payload_off = tfq._HDR_STRUCT.size + 32 * 4 + 32 * (64 // 2) + tfq._T2_STRUCT.size
        blob[t2_payload_off + 32] ^= 0x01
    try:
        dec = tfq.decode_tfq_exact(bytes(blob))
    except Exception as exc:
        print(f"[XTFQ] FAIL (decoder raised {type(exc).__name__}: {exc})")
        return False
    if not np.array_equal(dec, w_u16):
        print("[XTFQ] FAIL (bit-exact BF16 mismatch after decode_tfq_exact)")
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", type=Path, default=ROOT / "tests" / "fitq_vectors.txt")
    ap.add_argument(
        "--plant-fault",
        choices=("none", "all", "fitq", "xnf8", "xtfq", "drafter"),
        default="none",
        help="Plant 1-bit fault in selected suite(s) (must exit 1).",
    )
    args = ap.parse_args()
    pf = args.plant_fault

    results = {
        "fitq": check_fitq(args.vectors, plant_fault=(pf in ("all", "fitq"))),
        "xnf8": check_xnf8(plant_fault=(pf in ("all", "xnf8"))),
        "xtfq": check_xtfq(plant_fault=(pf in ("all", "xtfq"))),
        "drafter": check_drafter(plant_fault=(pf in ("all", "drafter"))),
    }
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
