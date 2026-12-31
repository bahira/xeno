"""Pytest suite for zero-PyTorch ``xeno_py.kv_gauge`` with byte-exact C99 parity."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
XENO_PY_DIR = REPO_ROOT / "xeno_py"
CORE_DIR = REPO_ROOT / "core"
KV_GAUGE_PATH = XENO_PY_DIR / "xeno_py" / "kv_gauge.py"

if str(XENO_PY_DIR) not in sys.path:
    sys.path.insert(0, str(XENO_PY_DIR))

from xeno_py import kv_gauge  # noqa: E402


_C_HARNESS_SRC = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xeno_kv_gauge.h"

static uint8_t *read_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open rb failed: %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); exit(2); }
    uint8_t *buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (!buf) { fclose(f); exit(3); }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); exit(4);
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static void write_all(const char *path, const void *buf, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "open wb failed: %s\n", path); exit(5); }
    if (len > 0 && fwrite(buf, 1, len, f) != len) { fclose(f); exit(6); }
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 2) return 10;
    const char *cmd = argv[1];

    if (strcmp(cmd, "crc32c") == 0 && argc == 4) {
        size_t len = 0;
        uint8_t *in = read_all(argv[2], &len);
        if (!crc32c_ready) crc32c_init();
        uint32_t c = (len > 0) ? crc32c(0u, in, len) : 0u;
        uint8_t out[4];
        xeno_xgv1_wr_u32(out, c);
        write_all(argv[3], out, 4);
        free(in);
        return 0;
    }

    if (strcmp(cmd, "f32_to_f16") == 0 && argc == 4) {
        size_t len = 0;
        uint8_t *in = read_all(argv[2], &len);
        size_t n = len / 4u;
        uint16_t *out = (uint16_t *)malloc((n > 0 ? n : 1) * 2u);
        for (size_t i = 0; i < n; ++i) {
            float v;
            memcpy(&v, in + i * 4u, 4);
            out[i] = xeno_h8_f32_to_f16(v);
        }
        write_all(argv[3], out, n * 2u);
        free(out);
        free(in);
        return 0;
    }

    if (strcmp(cmd, "f16_to_f32") == 0 && argc == 4) {
        size_t len = 0;
        uint8_t *in = read_all(argv[2], &len);
        size_t n = len / 2u;
        float *out = (float *)malloc((n > 0 ? n : 1) * 4u);
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            memcpy(&h, in + i * 2u, 2);
            out[i] = xeno_h8_f16_to_f32(h);
        }
        write_all(argv[3], out, n * 4u);
        free(out);
        free(in);
        return 0;
    }

    if ((strcmp(cmd, "block_rot_fwd") == 0 || strcmp(cmd, "block_rot_inv") == 0) && argc == 8) {
        uint32_t n_rows = (uint32_t)strtoul(argv[2], NULL, 10);
        uint32_t hd = (uint32_t)strtoul(argv[3], NULL, 10);
        uint32_t bs = (uint32_t)strtoul(argv[4], NULL, 10);
        uint64_t seed = (uint64_t)strtoull(argv[5], NULL, 16);
        size_t len = 0;
        uint8_t *in = read_all(argv[6], &len);
        int rc = (strcmp(cmd, "block_rot_fwd") == 0)
            ? xeno_kv_block_rot_fwd_f32((float *)in, n_rows, hd, bs, seed)
            : xeno_kv_block_rot_inv_f32((float *)in, n_rows, hd, bs, seed);
        if (rc != 0) { free(in); return 20 + (-rc); }
        write_all(argv[7], in, len);
        free(in);
        return 0;
    }

    if ((strcmp(cmd, "rope_apply") == 0 || strcmp(cmd, "rope_unwind") == 0) && argc == 9) {
        uint32_t n_rows = (uint32_t)strtoul(argv[2], NULL, 10);
        uint32_t hd = (uint32_t)strtoul(argv[3], NULL, 10);
        uint32_t rd = (uint32_t)strtoul(argv[4], NULL, 10);
        size_t xl = 0, cl = 0, sl = 0;
        float *x = (float *)read_all(argv[5], &xl);
        float *c = (float *)read_all(argv[6], &cl);
        float *s = (float *)read_all(argv[7], &sl);
        float *out = (float *)malloc(xl);
        for (uint32_t r = 0; r < n_rows; ++r) {
            int rc = (strcmp(cmd, "rope_apply") == 0)
                ? xeno_kv_rope_apply_f32(x + (size_t)r * hd, c, s, hd, rd, out + (size_t)r * hd)
                : xeno_kv_rope_unwind_f32(x + (size_t)r * hd, c, s, hd, rd, out + (size_t)r * hd);
            if (rc != 0) { free(out); free(s); free(c); free(x); return 30; }
        }
        write_all(argv[8], out, xl);
        free(out); free(s); free(c); free(x);
        return 0;
    }

    if (strcmp(cmd, "identity_a") == 0 && argc == 8) {
        uint32_t n_q = (uint32_t)strtoul(argv[2], NULL, 10);
        uint32_t n_kv = (uint32_t)strtoul(argv[3], NULL, 10);
        uint32_t hd = (uint32_t)strtoul(argv[4], NULL, 10);
        size_t al = 0, ml = 0;
        float *a = (float *)read_all(argv[5], &al);
        float *m = (float *)read_all(argv[6], &ml);
        int rc = xeno_kv_identity_a_restore_f32(a, m, n_q, n_kv, hd);
        if (rc != 0) { free(m); free(a); return 31; }
        write_all(argv[7], a, al);
        free(m); free(a);
        return 0;
    }

    if (strcmp(cmd, "shift_rope") == 0 && argc == 10) {
        uint32_t n_rows = (uint32_t)strtoul(argv[2], NULL, 10);
        uint32_t hd = (uint32_t)strtoul(argv[3], NULL, 10);
        uint32_t rd = (uint32_t)strtoul(argv[4], NULL, 10);
        uint32_t full_rd = (uint32_t)strtoul(argv[5], NULL, 10);
        double base = strtod(argv[6], NULL);
        int64_t delta = (int64_t)strtoll(argv[7], NULL, 10);
        size_t len = 0;
        float *in = (float *)read_all(argv[8], &len);
        float *out = (float *)malloc(len > 0 ? len : 1);
        int rc = xeno_kv_shift_rope_prefix_f32(in, n_rows, hd, rd, full_rd, base, delta, out);
        if (rc != 0) { free(out); free(in); return 40 + (-rc); }
        write_all(argv[9], out, len);
        free(out); free(in);
        return 0;
    }

    if (strcmp(cmd, "shift_rope_rot") == 0 && argc == 12) {
        uint32_t n_rows = (uint32_t)strtoul(argv[2], NULL, 10);
        uint32_t hd = (uint32_t)strtoul(argv[3], NULL, 10);
        uint32_t rd = (uint32_t)strtoul(argv[4], NULL, 10);
        uint32_t full_rd = (uint32_t)strtoul(argv[5], NULL, 10);
        double base = strtod(argv[6], NULL);
        int64_t delta = (int64_t)strtoll(argv[7], NULL, 10);
        uint32_t rb = (uint32_t)strtoul(argv[8], NULL, 10);
        uint64_t seed = (uint64_t)strtoull(argv[9], NULL, 16);
        size_t len = 0;
        float *in = (float *)read_all(argv[10], &len);
        float *out = (float *)malloc(len > 0 ? len : 1);
        int rc = xeno_kv_shift_rope_prefix_rot_f32(in, n_rows, hd, rd, full_rd, base, delta, rb, seed, out);
        if (rc != 0) { free(out); free(in); return 50 + (-rc); }
        write_all(argv[11], out, len);
        free(out); free(in);
        return 0;
    }

    if (strcmp(cmd, "q3_pack") == 0 && argc == 5) {
        uint32_t n_blk = (uint32_t)strtoul(argv[2], NULL, 10);
        size_t len = 0;
        float *in = (float *)read_all(argv[3], &len);
        XenoKvQ3Block *blks = (XenoKvQ3Block *)malloc((n_blk > 0 ? n_blk : 1) * sizeof(XenoKvQ3Block));
        for (uint32_t b = 0; b < n_blk; ++b) {
            xeno_kv_q3_pack_block_f32(in + (size_t)b * 64u, &blks[b]);
        }
        write_all(argv[4], blks, (size_t)n_blk * sizeof(XenoKvQ3Block));
        free(blks); free(in);
        return 0;
    }

    if (strcmp(cmd, "q3_unpack") == 0 && argc == 5) {
        uint32_t n_blk = (uint32_t)strtoul(argv[2], NULL, 10);
        size_t len = 0;
        uint8_t *in = read_all(argv[3], &len);
        float *out = (float *)malloc((n_blk > 0 ? n_blk : 1) * 64u * sizeof(float));
        for (uint32_t b = 0; b < n_blk; ++b) {
            XenoKvQ3Block blk;
            memcpy(&blk, in + (size_t)b * sizeof(XenoKvQ3Block), sizeof(XenoKvQ3Block));
            xeno_kv_q3_unpack_block_f32(&blk, out + (size_t)b * 64u);
        }
        write_all(argv[4], out, (size_t)n_blk * 64u * sizeof(float));
        free(out); free(in);
        return 0;
    }

    if (strcmp(cmd, "e2m1_dequant") == 0 && argc == 4) {
        size_t len = 0;
        uint8_t *in = read_all(argv[2], &len);
        float *out = (float *)malloc((len > 0 ? len : 1) * sizeof(float));
        for (size_t i = 0; i < len; ++i) {
            out[i] = xeno_kv_e2m1_dequant_f32(in[i]);
        }
        write_all(argv[3], out, len * sizeof(float));
        free(out); free(in);
        return 0;
    }

    if (strcmp(cmd, "e2m1_quant") == 0 && argc == 4) {
        size_t len = 0;
        uint8_t *in = read_all(argv[2], &len);
        size_t n = len / 4u;
        uint8_t *out = (uint8_t *)malloc(n > 0 ? n : 1);
        for (size_t i = 0; i < n; ++i) {
            float v;
            memcpy(&v, in + i * 4u, 4);
            out[i] = xeno_kv_e2m1_quant_u8(v);
        }
        write_all(argv[3], out, n);
        free(out); free(in);
        return 0;
    }

    if (strcmp(cmd, "e4m3_unpack") == 0 && argc == 4) {
        size_t len = 0;
        uint8_t *in = read_all(argv[2], &len);
        float *out = (float *)malloc((len > 0 ? len : 1) * sizeof(float));
        for (size_t i = 0; i < len; ++i) {
            out[i] = xeno_kv_e4m3_scale_unpack_f32(in[i]);
        }
        write_all(argv[3], out, len * sizeof(float));
        free(out); free(in);
        return 0;
    }

    if (strcmp(cmd, "e4m3_pack") == 0 && argc == 4) {
        size_t len = 0;
        uint8_t *in = read_all(argv[2], &len);
        size_t n = len / 4u;
        uint8_t *out = (uint8_t *)malloc(n > 0 ? n : 1);
        for (size_t i = 0; i < n; ++i) {
            float v;
            memcpy(&v, in + i * 4u, 4);
            out[i] = xeno_kv_e4m3_scale_pack_u8(v);
        }
        write_all(argv[3], out, n);
        free(out); free(in);
        return 0;
    }

    if (strcmp(cmd, "fp4_g16_pack") == 0 && argc == 5) {
        uint32_t n_blk = (uint32_t)strtoul(argv[2], NULL, 10);
        size_t len = 0;
        float *in = (float *)read_all(argv[3], &len);
        XenoKvFp4G16Block *blks = (XenoKvFp4G16Block *)malloc((n_blk > 0 ? n_blk : 1) * sizeof(XenoKvFp4G16Block));
        for (uint32_t b = 0; b < n_blk; ++b) {
            xeno_kv_fp4_g16_pack_block_f32(in + (size_t)b * 16u, &blks[b]);
        }
        write_all(argv[4], blks, (size_t)n_blk * sizeof(XenoKvFp4G16Block));
        free(blks); free(in);
        return 0;
    }

    if (strcmp(cmd, "fp4_g16_unpack") == 0 && argc == 5) {
        uint32_t n_blk = (uint32_t)strtoul(argv[2], NULL, 10);
        size_t len = 0;
        uint8_t *in = read_all(argv[3], &len);
        float *out = (float *)malloc((n_blk > 0 ? n_blk : 1) * 16u * sizeof(float));
        for (uint32_t b = 0; b < n_blk; ++b) {
            XenoKvFp4G16Block blk;
            memcpy(&blk, in + (size_t)b * sizeof(XenoKvFp4G16Block), sizeof(XenoKvFp4G16Block));
            xeno_kv_fp4_g16_unpack_block_f32(&blk, out + (size_t)b * 16u);
        }
        write_all(argv[4], out, (size_t)n_blk * 16u * sizeof(float));
        free(out); free(in);
        return 0;
    }

    if (strcmp(cmd, "q4_spear") == 0 && argc == 6) {
        uint32_t n_rows = (uint32_t)strtoul(argv[2], NULL, 10);
        uint32_t hd = (uint32_t)strtoul(argv[3], NULL, 10);
        size_t len = 0;
        float *in = (float *)read_all(argv[4], &len);
        float *out = (float *)malloc(len > 0 ? len : 1);
        int rc = xeno_kv_gauge_quant_dequant_f32(in, NULL, out, n_rows, hd, XENO_KV_CODEC_Q4_SPEAR, 0u, 0u, 0);
        if (rc != 0) { free(out); free(in); return 60; }
        write_all(argv[5], out, len);
        free(out); free(in);
        return 0;
    }

    if (strcmp(cmd, "q2_spear") == 0 && argc == 7) {
        uint32_t n_rows = (uint32_t)strtoul(argv[2], NULL, 10);
        uint32_t hd = (uint32_t)strtoul(argv[3], NULL, 10);
        int lsq = (int)strtol(argv[4], NULL, 10);
        size_t len = 0;
        float *in = (float *)read_all(argv[5], &len);
        float *out = (float *)malloc(len > 0 ? len : 1);
        int cid = lsq ? XENO_KV_CODEC_Q2_SPEAR_LSQ : XENO_KV_CODEC_Q2_SPEAR;
        int rc = xeno_kv_gauge_quant_dequant_f32(in, NULL, out, n_rows, hd, cid, 0u, 0u, 0);
        if (rc != 0) { free(out); free(in); return 61; }
        write_all(argv[6], out, len);
        free(out); free(in);
        return 0;
    }

    if (strcmp(cmd, "xgv1_roundtrip") == 0 && argc == 4) {
        size_t len = 0;
        uint8_t *in = read_all(argv[2], &len);
        XenoXgv1Table tbl;
        int rc = xeno_xgv1_deserialize(in, len, &tbl);
        free(in);
        if (rc != 0) return 70 + (-rc);
        uint8_t *out = NULL;
        size_t out_len = 0;
        rc = xeno_xgv1_serialize(&tbl, &out, &out_len);
        xeno_xgv1_free(&tbl);
        if (rc != 0) return 80 + (-rc);
        write_all(argv[3], out, out_len);
        free(out);
        return 0;
    }

    if (strcmp(cmd, "xgv1_make_sample") == 0 && argc == 3) {
        float k0[8] = { -1.25f, 0.0f, 3.5f, -0.0f, 1e-6f, 42.0f, -99.5f, 0.125f };
        float v0[8] = { 0.5f, -2.0f, 1.0f, 2.0f, -0.25f, 7.75f, 0.0f, -12.5f };
        float k1[16];
        float v1[16];
        for (int i = 0; i < 16; ++i) {
            k1[i] = (float)(i - 8) * 0.375f;
            v1[i] = (float)(15 - i) * -0.5f;
        }
        XenoXgv1Record recs[2];
        recs[0].layer_id = -7; recs[0].n_kv = 2u; recs[0].head_dim = 4u; recs[0].mu_k = k0; recs[0].mu_v = v0;
        recs[1].layer_id = 39; recs[1].n_kv = 4u; recs[1].head_dim = 4u; recs[1].mu_k = k1; recs[1].mu_v = v1;
        XenoXgv1Table tbl;
        tbl.n_records = 2u;
        tbl.flags = XENO_XGV1_FLAG_K | XENO_XGV1_FLAG_V;
        tbl.records = recs;
        uint8_t *out = NULL;
        size_t out_len = 0;
        if (xeno_xgv1_serialize(&tbl, &out, &out_len) != 0) return 90;
        write_all(argv[2], out, out_len);
        free(out);
        return 0;
    }

    return 99;
}
"""


@pytest.fixture(scope="module")
def c99_harness():
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not found on PATH")
    td = tempfile.mkdtemp(prefix="xeno_kvg_c99_")
    try:
        src = Path(td) / "harness.c"
        exe = Path(td) / ("harness.exe" if os.name == "nt" else "harness")
        src.write_text(_C_HARNESS_SRC, encoding="utf-8")
        proc = subprocess.run(
            [
                gcc,
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                f"-I{CORE_DIR}",
                str(src),
                "-o",
                str(exe),
                "-lm",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"gcc failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        yield Path(td), exe
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _run_c(exe: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(exe), *args], capture_output=True, text=True, check=False)


# ----------------------------------------------------------------------------
# Torch-free isolation & lazy export tests
# ----------------------------------------------------------------------------

def test_kv_gauge_direct_module_torch_free() -> None:
    td = tempfile.mkdtemp(prefix="xeno_kvg_poison_mod_")
    try:
        (Path(td) / "torch.py").write_text(
            'raise RuntimeError("torch must not be imported")\n', encoding="utf-8"
        )
        code = (
            "import importlib.util, sys; "
            f"sys.path.insert(0, {td!r}); "
            f"spec = importlib.util.spec_from_file_location('kv_gauge_iso', {str(KV_GAUGE_PATH)!r}); "
            "mod = importlib.util.module_from_spec(spec); "
            "sys.modules[spec.name] = mod; "
            "spec.loader.exec_module(mod); "
            "assert mod.crc32c(b'123456789') == 0xE3069283; "
            "assert 'torch' not in sys.modules"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_no_torch_imported() -> None:
    # 1. Plain isolated package import with xeno_py on PYTHONPATH.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(XENO_PY_DIR)
    code_plain = (
        "import sys; import xeno_py; "
        "assert 'xeno_py.kv_gauge' not in sys.modules; "
        "from xeno_py import kv_gauge; "
        "assert kv_gauge.crc32c(b'123456789') == 0xE3069283; "
        "assert 'torch' not in sys.modules"
    )
    proc1 = subprocess.run(
        [sys.executable, "-c", code_plain], env=env, capture_output=True, text=True
    )
    assert proc1.returncode == 0, f"stdout={proc1.stdout}\nstderr={proc1.stderr}"

    # 2. Poisoned torch.py at sys.path[0] raising RuntimeError if imported.
    td = tempfile.mkdtemp(prefix="xeno_kvg_poison_pkg_")
    try:
        (Path(td) / "torch.py").write_text(
            'raise RuntimeError("torch must not be imported")\n', encoding="utf-8"
        )
        code_poison = (
            "import sys; "
            f"sys.path[:0] = [{td!r}, {str(XENO_PY_DIR)!r}]; "
            "import xeno_py; "
            "assert xeno_py.__version__ == '0.4.1'; "
            "assert 'kv_gauge' in xeno_py.__all__ and 'kv_gauge' in dir(xeno_py); "
            "assert 'xeno_py.kv_gauge' not in sys.modules; "
            "assert xeno_py.crc32c(b'123456789') == 0xE3069283; "
            "from xeno_py import kv_gauge; "
            "assert 'torch' not in sys.modules"
        )
        proc2 = subprocess.run([sys.executable, "-c", code_poison], capture_output=True, text=True)
        assert proc2.returncode == 0, f"stdout={proc2.stdout}\nstderr={proc2.stderr}"
    finally:
        shutil.rmtree(td, ignore_errors=True)


# ----------------------------------------------------------------------------
# CRC32C & FP16 bit-exact parity tests
# ----------------------------------------------------------------------------

def test_crc32c_parity(c99_harness) -> None:
    td, exe = c99_harness
    assert kv_gauge.crc32c(b"") == 0
    assert kv_gauge.crc32c(b"123456789") == 0xE3069283
    assert kv_gauge.crc32c(b"1234", 0) != 0
    assert kv_gauge.crc32c(b"56789", kv_gauge.crc32c(b"1234")) == 0xE3069283

    rng = np.random.default_rng(12345)
    cases = [b"", b"123456789", b"\x00", b"\xff" * 17, rng.bytes(4099)]
    for i, data in enumerate(cases):
        in_p = td / f"crc_{i}.in"
        out_p = td / f"crc_{i}.out"
        in_p.write_bytes(data)
        proc = _run_c(exe, "crc32c", str(in_p), str(out_p))
        assert proc.returncode == 0, proc.stderr
        c_val = struct.unpack("<I", out_p.read_bytes())[0]
        assert kv_gauge.crc32c(data) == c_val


def test_f16_conversion_parity(c99_harness) -> None:
    td, exe = c99_harness
    rng = np.random.default_rng(77)
    specials = np.array(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            np.inf,
            -np.inf,
            np.nan,
            -np.nan,
            1e-12,
            1e-10,
            5.9604645e-8,  # 2^-24 smallest fp16 subnormal
            2.9802322e-8,  # 2^-25 exact tie (round-half-up -> 0x0001!)
            -2.9802322e-8,
            6.097555e-5,   # largest subnormal
            6.100535e-5,   # tie between largest subnormal and smallest normal
            6.1035156e-5,  # smallest normal
            65504.0,
            65519.99,
            65520.0,
            -65520.0,
            1e30,
            1e-40,
        ],
        dtype=np.float32,
    )
    # Include bit-level subnormal ties across exp in [-11, 0] and random normals
    tie_bits = np.array(
        [
            ((e << 23) | m)
            for e in range(101, 116)
            for m in (0x000000, 0x000800, 0x001000, 0x001800, 0x002000, 0x003000, 0x3FFFFF, 0x400000, 0x7FFFFF)
        ],
        dtype=np.uint32,
    )
    rand_f32 = rng.standard_normal(512).astype(np.float32) * np.float32(3.7)
    # Non-canonical NaN payloads (positive & negative)
    nan_bits = np.array([0x7FC00001, 0x7F800001, 0xFFC00042, 0xFF801234], dtype=np.uint32)
    f32 = np.concatenate([specials, tie_bits.view(np.float32), nan_bits.view(np.float32), rand_f32])

    in_p = td / "f32.in"
    out_p = td / "f16.out"
    in_p.write_bytes(f32.astype("<f4").tobytes())
    proc = _run_c(exe, "f32_to_f16", str(in_p), str(out_p))
    assert proc.returncode == 0, proc.stderr
    py_h = kv_gauge.f32_to_f16_bits(f32).astype("<u2").tobytes()
    assert py_h == out_p.read_bytes()

    # Exhaustively test ALL 65536 uint16 bit patterns in f16_bits_to_f32!
    all_h = np.arange(65536, dtype=np.uint16)
    h_in = td / "all_h.in"
    f_out = td / "all_h.out"
    h_in.write_bytes(all_h.astype("<u2").tobytes())
    proc2 = _run_c(exe, "f16_to_f32", str(h_in), str(f_out))
    assert proc2.returncode == 0, proc2.stderr
    py_f = kv_gauge.f16_bits_to_f32(all_h).astype("<f4").tobytes()
    assert py_f == f_out.read_bytes()


# ----------------------------------------------------------------------------
# Block-FWHT + splitmix64 Rademacher parity tests
# ----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n_rows,hd,bs,seed",
    [
        (4, 64, 64, 0),
        (3, 256, 64, 0),
        (4, 256, 64, 64),
        (5, 256, 64, 0xCAFEBABE12345678),
        (2, 512, 128, 0xFFFFFFFFFFFFFFFF),
        (2, 64, 1, 0x58454E4F),
        (3, 64, 8, 64),
    ],
)
def test_block_rot_parity(c99_harness, n_rows: int, hd: int, bs: int, seed: int) -> None:
    td, exe = c99_harness
    rng = np.random.default_rng(1000 + hd + bs + (seed & 0xFFFF))
    x = rng.standard_normal((n_rows, hd)).astype(np.float32) * np.float32(5.0)
    in_p = td / "rot.in"
    out_p = td / "rot.out"
    in_p.write_bytes(x.astype("<f4").tobytes())

    py_fwd = kv_gauge.block_rot_fwd(x, bs, seed)
    proc_f = _run_c(exe, "block_rot_fwd", str(n_rows), str(hd), str(bs), f"{seed:x}", str(in_p), str(out_p))
    assert proc_f.returncode == 0, proc_f.stderr
    assert py_fwd.astype("<f4").tobytes() == out_p.read_bytes()

    in_p.write_bytes(py_fwd.astype("<f4").tobytes())
    py_inv = kv_gauge.block_rot_inv(py_fwd, bs, seed)
    proc_i = _run_c(exe, "block_rot_inv", str(n_rows), str(hd), str(bs), f"{seed:x}", str(in_p), str(out_p))
    assert proc_i.returncode == 0, proc_i.stderr
    assert py_inv.astype("<f4").tobytes() == out_p.read_bytes()
    assert np.max(np.abs(py_inv - x)) < 1e-4

    # 1D convenience matches row 0 bit-for-bit
    assert kv_gauge.block_rot_fwd(x[0], bs, seed).tobytes() == py_fwd[0].tobytes()
    assert kv_gauge.block_rot_inv(py_fwd[0], bs, seed).tobytes() == py_inv[0].tobytes()


# ----------------------------------------------------------------------------
# Split-half RoPE, Identity-A, and U(1) RoPE Prefix Shift parity tests
# ----------------------------------------------------------------------------

def test_rope_apply_unwind_and_identity_a_parity(c99_harness) -> None:
    td, exe = c99_harness
    rng = np.random.default_rng(2026)
    for hd, rd in ((64, 64), (256, 64), (512, 64), (64, 0)):
        n_rows = 4
        x = rng.standard_normal((n_rows, hd)).astype(np.float32) * np.float32(3.0)
        half = rd // 2
        ang = rng.standard_normal(half).astype(np.float32) * np.float32(10.0)
        cos_t = np.concatenate([np.cos(ang), np.cos(ang)]).astype(np.float32)
        sin_t = np.concatenate([np.sin(ang), np.sin(ang)]).astype(np.float32)

        xp, cp, sp, op = td / "rx.in", td / "rc.in", td / "rs.in", td / "ro.out"
        xp.write_bytes(x.astype("<f4").tobytes())
        cp.write_bytes(cos_t.astype("<f4").tobytes())
        sp.write_bytes(sin_t.astype("<f4").tobytes())

        py_a = kv_gauge.rope_apply(x, cos_t, sin_t, rd)
        assert _run_c(exe, "rope_apply", str(n_rows), str(hd), str(rd), str(xp), str(cp), str(sp), str(op)).returncode == 0
        assert py_a.astype("<f4").tobytes() == op.read_bytes()

        xp.write_bytes(py_a.astype("<f4").tobytes())
        py_u = kv_gauge.rope_unwind(py_a, cos_t, sin_t, rd)
        assert _run_c(exe, "rope_unwind", str(n_rows), str(hd), str(rd), str(xp), str(cp), str(sp), str(op)).returncode == 0
        assert py_u.astype("<f4").tobytes() == op.read_bytes()

    # Identity-A GQA restore parity
    n_q, n_kv, hd = 8, 2, 128
    attn = rng.standard_normal((n_q, hd)).astype(np.float32)
    mu_v = rng.standard_normal((n_kv, hd)).astype(np.float32) + np.float32(4.2)
    ap, mp, op = td / "ia.in", td / "im.in", td / "io.out"
    ap.write_bytes(attn.astype("<f4").tobytes())
    mp.write_bytes(mu_v.astype("<f4").tobytes())
    py_r = kv_gauge.identity_a_restore(attn, mu_v)
    assert _run_c(exe, "identity_a", str(n_q), str(n_kv), str(hd), str(ap), str(mp), str(op)).returncode == 0
    assert py_r.astype("<f4").tobytes() == op.read_bytes()


@pytest.mark.parametrize(
    "n_rows,hd,rd,full_rd,base,delta,rot_block,seed",
    [
        (4, 640, 128, 512, 1000000.0, 137, 0, 0),
        (4, 640, 128, 512, 1000000.0, -137, 0, 0),
        (3, 256, 64, 0, 10000.0, 73, 0, 0),
        (2, 64, 64, 0, 10000.0, 0, 0, 0),
        (2, 64, 0, 0, 10000.0, 19, 0, 0),
        (2, 1088, 1088, 0, 10000.0, 29, 0, 0),  # exercises C99 heap trig path (half > 512)
        (4, 640, 128, 512, 1000000.0, 137, 64, 0x58454E4F),
        (2, 640, 128, 512, 1000000.0, -41, 64, 0),
        (2, 1280, 1152, 0, 500000.0, 17, 64, 0xCAFEBABE),  # exercises C99 heap scratch (rot_dim > 1024)
    ],
)
def test_shift_rope_prefix_parity(
    c99_harness,
    n_rows: int,
    hd: int,
    rd: int,
    full_rd: int,
    base: float,
    delta: int,
    rot_block: int,
    seed: int,
) -> None:
    td, exe = c99_harness
    rng = np.random.default_rng(3000 + hd + rd + abs(delta) + rot_block)
    x = rng.standard_normal((n_rows, hd)).astype(np.float32) * np.float32(2.5)
    # Put negative zero in suffix to prove bit-for-bit suffix preservation
    if rd < hd:
        x[:, rd] = np.float32(-0.0)

    in_p = td / "sh.in"
    out_p = td / "sh.out"
    in_p.write_bytes(x.astype("<f4").tobytes())

    if rot_block == 0:
        py_out = kv_gauge.shift_rope_prefix(x, rd, full_rd, base, delta)
        proc = _run_c(
            exe, "shift_rope", str(n_rows), str(hd), str(rd), str(full_rd),
            repr(base), str(delta), str(in_p), str(out_p),
        )
        # Also verify rot_block=0 path of shift_rope_prefix_rot matches identically
        assert kv_gauge.shift_rope_prefix_rot(x, rd, full_rd, base, delta, 0, seed).tobytes() == py_out.tobytes()
    else:
        py_out = kv_gauge.shift_rope_prefix_rot(x, rd, full_rd, base, delta, rot_block, seed)
        proc = _run_c(
            exe, "shift_rope_rot", str(n_rows), str(hd), str(rd), str(full_rd),
            repr(base), str(delta), str(rot_block), f"{seed:x}", str(in_p), str(out_p),
        )
    assert proc.returncode == 0, proc.stderr
    assert py_out.astype("<f4").tobytes() == out_p.read_bytes()
    if rd < hd:
        assert py_out[:, rd:].tobytes() == x[:, rd:].tobytes()


# ----------------------------------------------------------------------------
# Q3-GAUSS, Q4-SPEAR, Q2-SPEAR byte-exact parity tests
# ----------------------------------------------------------------------------

def test_q3_gauss_pack_unpack_parity(c99_harness) -> None:
    td, exe = c99_harness
    rng = np.random.default_rng(4242)
    blocks = [
        rng.standard_normal(64).astype(np.float32),
        rng.standard_normal(64).astype(np.float32) * np.float32(10.0),
        np.zeros(64, dtype=np.float32),
        np.full(64, -0.0, dtype=np.float32),
        np.full(64, -3.25, dtype=np.float32),
        np.full(64, 1e-13, dtype=np.float32),     # below 1e-12 threshold
        np.full(64, 1e-11, dtype=np.float32),     # above 1e-12 threshold
        np.full(64, 1e-40, dtype=np.float32),     # FP32 subnormal
        np.array([((-1) ** i) * (5.96e-8 * (i + 1)) for i in range(64)], dtype=np.float32),
        np.array([((-1) ** i) * (1e30 if i % 2 == 0 else -1e29) for i in range(64)], dtype=np.float32),
        np.array([float(v) for v in np.linspace(-2.5, 2.5, 64)], dtype=np.float32),
        # Exact boundary values around Q3_BOUNDS
        np.tile(np.array([-1.7479274, -1.0499572, -0.5005497, 0.0, 0.5005497, 1.0499572, 1.7479274, 2.1519457], dtype=np.float32), 8),
        # Negative values + mixed extreme/subnormal
        np.array([-1e-38 if i % 3 == 0 else (-rng.exponential(1.5)) for i in range(64)], dtype=np.float32),
        # Extra random Gaussian blocks
        *[rng.standard_normal(64).astype(np.float32) * np.float32(0.01 * (2 ** k)) for k in range(10)],
    ]
    mat = np.stack(blocks, axis=0)
    n_blk = mat.shape[0]
    assert kv_gauge.Q3_BLOCK_BYTES == 26
    assert abs(kv_gauge.codec_bpe(kv_gauge.KvCodecId.Q3_GAUSS) - 3.25) < 1e-12

    py_packed = kv_gauge.q3_gauss_pack(mat)
    assert len(py_packed) == n_blk * 26

    in_p, pk_p, up_p = td / "q3.in", td / "q3.pk", td / "q3.up"
    in_p.write_bytes(mat.astype("<f4").tobytes())
    assert _run_c(exe, "q3_pack", str(n_blk), str(in_p), str(pk_p)).returncode == 0
    assert py_packed == pk_p.read_bytes()

    py_unpacked = kv_gauge.q3_gauss_unpack(py_packed, shape=mat.shape)
    assert _run_c(exe, "q3_unpack", str(n_blk), str(pk_p), str(up_p)).returncode == 0
    assert py_unpacked.astype("<f4").tobytes() == up_p.read_bytes()

    # Empty array edge cases
    assert kv_gauge.q3_gauss_pack(np.empty((0, 64), dtype=np.float32)) == b""
    assert kv_gauge.q3_gauss_unpack(b"", shape=(0, 64)).shape == (0, 64)
    with pytest.raises(ValueError):
        kv_gauge.q3_gauss_pack(np.zeros((2, 32), dtype=np.float32))
    with pytest.raises(ValueError):
        kv_gauge.q3_gauss_unpack(b"\x00" * 25)
    with pytest.raises(ValueError):
        kv_gauge.q3_gauss_unpack(b"\x00" * 26, shape=(128,))


def test_fp4_e2m1_g16_c99_parity(c99_harness) -> None:
    td, exe = c99_harness
    assert kv_gauge.FP4_G16_GROUP == 16
    assert kv_gauge.FP4_G16_BLOCK_BYTES == 9
    assert kv_gauge.KvCodecId.FP4_E2M1_G16 == 6
    assert abs(kv_gauge.codec_bpe(kv_gauge.KvCodecId.FP4_E2M1_G16) - 4.50) < 1e-12

    # All 16 E2M1 nibbles (exact bit-for-bit including -0.0f at nibble 8)
    nibs = np.arange(16, dtype=np.uint8)
    in_p, out_p = td / "e2m1_n.in", td / "e2m1_n.out"
    in_p.write_bytes(nibs.tobytes())
    assert _run_c(exe, "e2m1_dequant", str(in_p), str(out_p)).returncode == 0
    assert kv_gauge.e2m1_dequant(nibs).astype("<f4").tobytes() == out_p.read_bytes()

    # E2M1 quantize parity across midpoints, specials, NaN, ±0, ±Inf, random values
    rng = np.random.default_rng(6401)
    q_vals = np.concatenate([
        np.array(
            [
                0.0, -0.0, np.nan, -np.nan, np.inf, -np.inf,
                0.2499999, 0.25, -0.2499999, -0.25,
                0.7499999, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75,
                2.5, -2.5, 3.5, -3.5, 5.0, -5.0, 6.0, -6.0, 100.0, -100.0,
            ],
            dtype=np.float32,
        ),
        rng.standard_normal(512).astype(np.float32) * np.float32(3.5),
    ])
    in_p.write_bytes(q_vals.astype("<f4").tobytes())
    assert _run_c(exe, "e2m1_quant", str(in_p), str(out_p)).returncode == 0
    assert kv_gauge.e2m1_quant(q_vals).tobytes() == out_p.read_bytes()

    # All 128 unsigned 7-bit E4M3 scale codes: finite, non-negative, strictly monotone
    codes = np.arange(128, dtype=np.uint8)
    in_p.write_bytes(codes.tobytes())
    assert _run_c(exe, "e4m3_unpack", str(in_p), str(out_p)).returncode == 0
    py_sc = kv_gauge.e4m3_scale_unpack(codes)
    assert py_sc.astype("<f4").tobytes() == out_p.read_bytes()
    assert bool(np.all(np.isfinite(py_sc)))
    assert bool(np.all(py_sc >= 0.0))
    assert bool(np.all(np.diff(py_sc) > 0.0))
    assert py_sc[0] == 0.0 and py_sc[127] == 480.0

    # E4M3 scale pack parity across all 128 codes, midpoints, subnormals, negatives, NaN, ±Inf
    mids = ((py_sc[:-1] + py_sc[1:]) * np.float32(0.5)).astype(np.float32)
    s_vals = np.concatenate([
        py_sc,
        mids,
        np.array([0.0, -0.0, -1.5, np.nan, np.inf, -np.inf, 1e-12, 1e-3, 479.0, 480.0, 1000.0], dtype=np.float32),
        rng.exponential(25.0, size=256).astype(np.float32),
    ])
    in_p.write_bytes(s_vals.astype("<f4").tobytes())
    assert _run_c(exe, "e4m3_pack", str(in_p), str(out_p)).returncode == 0
    assert kv_gauge.e4m3_scale_pack(s_vals).tobytes() == out_p.read_bytes()

    # Block pack/unpack byte-exact parity on edge cases + random blocks
    blocks = [
        np.zeros(16, dtype=np.float32),
        np.full(16, -0.0, dtype=np.float32),
        np.full(16, np.nan, dtype=np.float32),
        np.full(16, 1e-40, dtype=np.float32),
        np.array([2880.0, -2880.0, np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-38, 0.5, -0.5, 1.0, 2.0, 3.0, 4.0, 6.0, -6.0], dtype=np.float32),
        np.array([1e6 if i == 0 else float(i - 8) for i in range(16)], dtype=np.float32),
        *[rng.standard_normal(16).astype(np.float32) * np.float32(0.01 * (2.0 ** k)) for k in range(16)],
        *[rng.standard_normal(16).astype(np.float32) * np.float32(10.0) for _ in range(16)],
    ]
    mat = np.stack(blocks, axis=0)
    n_blk = mat.shape[0]
    py_packed = kv_gauge.e2m1_g16_pack(mat)
    assert len(py_packed) == n_blk * 9
    pk_p, up_p = td / "fp4.pk", td / "fp4.up"
    in_p.write_bytes(mat.astype("<f4").tobytes())
    assert _run_c(exe, "fp4_g16_pack", str(n_blk), str(in_p), str(pk_p)).returncode == 0
    assert py_packed == pk_p.read_bytes()

    py_unpacked = kv_gauge.e2m1_g16_unpack(py_packed, shape=mat.shape)
    assert _run_c(exe, "fp4_g16_unpack", str(n_blk), str(pk_p), str(up_p)).returncode == 0
    assert py_unpacked.astype("<f4").tobytes() == up_p.read_bytes()
    assert bool(np.all(np.isfinite(py_unpacked)))

    assert kv_gauge.e2m1_g16_pack(np.empty((0, 16), dtype=np.float32)) == b""
    assert kv_gauge.e2m1_g16_unpack(b"", shape=(0, 16)).shape == (0, 16)
    with pytest.raises(ValueError):
        kv_gauge.e2m1_g16_pack(np.zeros((2, 20), dtype=np.float32))
    with pytest.raises(ValueError):
        kv_gauge.e2m1_g16_unpack(b"\x00" * 8)
    with pytest.raises(ValueError):
        kv_gauge.e2m1_g16_unpack(b"\x00" * 9, shape=(32,))


def test_q4_and_q2_spear_parity(c99_harness) -> None:
    td, exe = c99_harness
    rng = np.random.default_rng(5150)
    x = rng.standard_normal((16, 128)).astype(np.float32) * np.float32(2.3)
    x[0, :] = 0.0
    x[1, :] = 1e-13

    in_p, out_p = td / "sp.in", td / "sp.out"
    in_p.write_bytes(x.astype("<f4").tobytes())

    py_q4 = kv_gauge.q4_spear_quant_dequant(x)
    assert _run_c(exe, "q4_spear", "16", "128", str(in_p), str(out_p)).returncode == 0
    assert py_q4.astype("<f4").tobytes() == out_p.read_bytes()

    for lsq in (False, True):
        py_q2 = kv_gauge.q2_spear_quant_dequant(x, lsq=lsq)
        assert _run_c(exe, "q2_spear", "16", "128", "1" if lsq else "0", str(in_p), str(out_p)).returncode == 0
        assert py_q2.astype("<f4").tobytes() == out_p.read_bytes()


# ----------------------------------------------------------------------------
# XGV1 wire-format parity & hostile-input rejection tests
# ----------------------------------------------------------------------------

def test_xgv1_c99_roundtrip_and_signed_layer_id(c99_harness) -> None:
    td, exe = c99_harness
    sample_p = td / "sample.xgv1"
    rt_p = td / "rt.xgv1"

    assert _run_c(exe, "xgv1_make_sample", str(sample_p)).returncode == 0
    c_bytes = sample_p.read_bytes()

    tbl = kv_gauge.xgv1_deserialize(c_bytes)
    assert tbl.n_records == 2
    assert tbl.flags == (kv_gauge.XGV1_FLAG_K | kv_gauge.XGV1_FLAG_V)
    assert tbl.records[0].layer_id == -7
    assert tbl.records[1].layer_id == 39
    assert tbl.records[0].mu_k.shape == (2, 4)
    assert tbl.records[1].mu_v.shape == (4, 4)

    # Re-serialize in Python: must match C99 bytes identically
    py_bytes = kv_gauge.xgv1_serialize(tbl)
    assert py_bytes == c_bytes
    assert kv_gauge.xgv1_serialize(tbl.records, flags=tbl.flags) == c_bytes

    # Pass Python bytes back through C99 deserialize -> serialize
    sample_p.write_bytes(py_bytes)
    assert _run_c(exe, "xgv1_roundtrip", str(sample_p), str(rt_p)).returncode == 0
    assert rt_p.read_bytes() == c_bytes

    # Test flags = 0, K-only, V-only, and empty n_rec = 0
    r_empty_k = kv_gauge.Xgv1Record(layer_id=-1, n_kv=1, head_dim=2, mu_k=np.array([[1.0, -2.0]], dtype=np.float32))
    r_empty_v = kv_gauge.Xgv1Record(layer_id=0, n_kv=1, head_dim=2, mu_v=np.array([[3.0, 4.0]], dtype=np.float32))
    for flg, recs in (
        (0, []),
        (kv_gauge.XGV1_FLAG_K | kv_gauge.XGV1_FLAG_V, []),
        (0, [kv_gauge.Xgv1Record(layer_id=-2147483648, n_kv=1, head_dim=1)]),
        (kv_gauge.XGV1_FLAG_K, [r_empty_k]),
        (kv_gauge.XGV1_FLAG_V, [r_empty_v]),
    ):
        blob = kv_gauge.xgv1_serialize(recs, flags=flg)
        sample_p.write_bytes(blob)
        assert _run_c(exe, "xgv1_roundtrip", str(sample_p), str(rt_p)).returncode == 0
        assert rt_p.read_bytes() == blob
        parsed = kv_gauge.xgv1_deserialize(blob)
        assert parsed.flags == flg and parsed.n_records == len(recs)


def test_xgv1_hostile_rejections() -> None:
    k0 = np.array([[1.0, -2.0, 3.0, 4.0]], dtype=np.float32)
    v0 = np.array([[-5.0, 6.0, -7.0, 8.0]], dtype=np.float32)
    rec = kv_gauge.Xgv1Record(layer_id=-3, n_kv=1, head_dim=4, mu_k=k0, mu_v=v0)
    valid = kv_gauge.xgv1_serialize([rec], flags=kv_gauge.XGV1_FLAG_K | kv_gauge.XGV1_FLAG_V)

    def _patch_crc(buf: bytearray) -> bytes:
        pay = bytes(buf[kv_gauge.XGV1_HDR_SIZE :])
        struct.pack_into("<I", buf, 20, kv_gauge.crc32c(pay) if pay else 0)
        return bytes(buf)

    # 1. Bad magic & bad version
    b = bytearray(valid); b[0] ^= 0xFF
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(b)
    b = bytearray(valid); struct.pack_into("<I", b, 4, 2)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(b)

    # 2. Unknown flags (both deserialize and serialize)
    b = bytearray(valid); struct.pack_into("<I", b, 12, 0x07)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(b)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_serialize([rec], flags=0x04)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_serialize([rec], flags=-1)

    # 3. Truncated header, truncated payload, trailing byte (outside & inside pay_len)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(valid[:8])
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(valid[:-1])
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(valid + b"\x00")
    # Trailing byte inside pay_len with valid CRC32C
    b = bytearray(valid + b"\x00")
    struct.pack_into("<I", b, 16, len(b) - kv_gauge.XGV1_HDR_SIZE)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(_patch_crc(b))

    # 4. 1-bit flip CRC32C mismatch
    b = bytearray(valid); b[-5] ^= 0x01
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(b)

    # 5. NaN / +Inf / -Inf payload with valid recomputed CRC32C
    for bad_f in (float("nan"), float("inf"), float("-inf")):
        b = bytearray(valid)
        struct.pack_into("<f", b, kv_gauge.XGV1_HDR_SIZE + kv_gauge.XGV1_REC_HDR_SIZE, bad_f)
        with pytest.raises(ValueError):
            kv_gauge.xgv1_deserialize(_patch_crc(b))
        bad_k = k0.copy(); bad_k[0, 0] = np.float32(bad_f)
        with pytest.raises(ValueError):
            kv_gauge.xgv1_serialize(
                [kv_gauge.Xgv1Record(layer_id=0, n_kv=1, head_dim=4, mu_k=bad_k, mu_v=v0)],
                flags=kv_gauge.XGV1_FLAG_K | kv_gauge.XGV1_FLAG_V,
            )

    # 6. Oversize / zero / negative n_rec, n_kv, head_dim, and out-of-range layer_id
    b = bytearray(valid); struct.pack_into("<I", b, 8, kv_gauge.XGV1_MAX_RECORDS + 1)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(b)
    b = bytearray(valid); struct.pack_into("<I", b, kv_gauge.XGV1_HDR_SIZE + 4, 0)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(_patch_crc(b))
    b = bytearray(valid); struct.pack_into("<I", b, kv_gauge.XGV1_HDR_SIZE + 8, kv_gauge.XGV1_MAX_DIM + 1)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(_patch_crc(b))
    # n_rec == 0 with non-zero pay_len
    b = bytearray(struct.pack("<IIIIII", kv_gauge.XGV1_MAGIC, kv_gauge.XGV1_VERSION, 0, 0, 4, kv_gauge.crc32c(b"\x01\x02\x03\x04")) + b"\x01\x02\x03\x04")
    with pytest.raises(ValueError):
        kv_gauge.xgv1_deserialize(b)

    with pytest.raises(ValueError):
        kv_gauge.xgv1_serialize([rec] * (kv_gauge.XGV1_MAX_RECORDS + 1), flags=3)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_serialize([kv_gauge.Xgv1Record(layer_id=0, n_kv=0, head_dim=4)], flags=0)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_serialize([kv_gauge.Xgv1Record(layer_id=0, n_kv=1, head_dim=-4)], flags=0)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_serialize([kv_gauge.Xgv1Record(layer_id=0, n_kv=kv_gauge.XGV1_MAX_DIM + 1, head_dim=4)], flags=0)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_serialize([kv_gauge.Xgv1Record(layer_id=0, n_kv=1, head_dim=kv_gauge.XGV1_MAX_DIM + 1)], flags=0)
    with pytest.raises(ValueError):
        kv_gauge.xgv1_serialize([kv_gauge.Xgv1Record(layer_id=0x80000000, n_kv=1, head_dim=4)], flags=0)


# ----------------------------------------------------------------------------
# XGC1 tamper-proof KV cartridge & composition tests
# ----------------------------------------------------------------------------

def _make_xgc1_fixture(
    codec: kv_gauge.KvCodecId,
    *,
    center_mu: bool = True,
    rot_block: int = 0,
    rot_seed: int = 0x58454E4F12345678,
    has_bos: bool = True,
    n_layers: int = 2,
    layer_ids: tuple[int, ...] = (0, 3),
    n_kv: int = 2,
    n_tokens: int = 8,
    head_dim: int = 128,
    rot_dim: int = 64,
    rope_dim_full: int = 64,
    rope_base: float = 1000000.0,
    model_id: str = "qwen2.5-7b",
    swa_window: int = 16,
    seed: int = 9001,
) -> tuple[kv_gauge.CartridgeMeta, list[kv_gauge.CartridgeLayer]]:
    rng = np.random.default_rng(seed)
    meta = kv_gauge.CartridgeMeta(
        model_id=model_id,
        n_layers=n_layers,
        n_kv=n_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rope_dim_full=rope_dim_full,
        rope_base=rope_base,
        rot_block=rot_block,
        rot_seed=rot_seed,
        codec=codec,
        has_bos=has_bos,
        n_tokens=n_tokens,
        layer_ids=layer_ids,
        center_mu=center_mu,
        swa_window=swa_window,
    )
    layers = []
    for i, lid in enumerate(layer_ids):
        # Add DC channel bias to exercise center_mu meaningfully.
        bias_k = rng.standard_normal((n_kv, 1, head_dim)).astype(np.float32) * np.float32(5.0)
        bias_v = rng.standard_normal((n_kv, 1, head_dim)).astype(np.float32) * np.float32(-3.0)
        k_pre = bias_k + rng.standard_normal((n_kv, n_tokens, head_dim)).astype(np.float32) * np.float32(0.75 + 0.1 * i)
        v = bias_v + rng.standard_normal((n_kv, n_tokens, head_dim)).astype(np.float32) * np.float32(0.5 + 0.1 * i)
        layers.append(kv_gauge.CartridgeLayer(layer_id=lid, k_pre=k_pre, v=v))
    return meta, layers


@pytest.mark.parametrize(
    "codec",
    [
        kv_gauge.KvCodecId.FP16,
        kv_gauge.KvCodecId.Q4_SPEAR,
        kv_gauge.KvCodecId.Q3_GAUSS,
        kv_gauge.KvCodecId.Q2_SPEAR,
        kv_gauge.KvCodecId.Q2_SPEAR_LSQ,
        kv_gauge.KvCodecId.FP4_E2M1_G16,
    ],
)
@pytest.mark.parametrize("center_mu", [True, False])
@pytest.mark.parametrize("rot_block", [0, 64])
def test_xgc1_roundtrip_all_codecs_and_compact_sizes(
    codec: kv_gauge.KvCodecId,
    center_mu: bool,
    rot_block: int,
) -> None:
    meta, layers = _make_xgc1_fixture(codec, center_mu=center_mu, rot_block=rot_block)
    blob = kv_gauge.pack_cartridge(meta, layers)
    magic, version, flags, meta_len, pay_len, _, _ = struct.unpack_from("<IIIIII32s", blob, 0)
    assert magic == kv_gauge.XGC1_MAGIC == 0x31434758
    assert version == kv_gauge.XGC1_VERSION == 1
    assert kv_gauge.XGC1_HDR_SIZE == 56
    assert flags == ((kv_gauge.XGC1_FLAG_CENTER_MU if center_mu else 0) | kv_gauge.XGC1_FLAG_HAS_BOS)
    assert len(blob) == kv_gauge.XGC1_HDR_SIZE + meta_len + pay_len

    n_elems = meta.n_kv * meta.n_tokens * meta.head_dim
    n_blk = n_elems // kv_gauge.Q3_GROUP
    mu_bytes = (meta.n_kv * meta.head_dim * 4) if center_mu else 0
    expected_ten_bytes = {
        kv_gauge.KvCodecId.FP16: n_elems * 2,
        kv_gauge.KvCodecId.Q4_SPEAR: n_blk * 34,
        kv_gauge.KvCodecId.Q3_GAUSS: n_blk * 26,
        kv_gauge.KvCodecId.Q2_SPEAR: n_blk * 18,
        kv_gauge.KvCodecId.Q2_SPEAR_LSQ: n_blk * 18,
        kv_gauge.KvCodecId.FP4_E2M1_G16: (n_elems // 16) * 9,
    }[codec]
    expected_pay_len = meta.n_layers * (2 * mu_bytes + 2 * expected_ten_bytes)
    assert pay_len == expected_pay_len

    raw_fp32_bytes = meta.n_layers * 2 * n_elems * 4
    if codec in (
        kv_gauge.KvCodecId.Q4_SPEAR,
        kv_gauge.KvCodecId.Q3_GAUSS,
        kv_gauge.KvCodecId.Q2_SPEAR,
        kv_gauge.KvCodecId.Q2_SPEAR_LSQ,
        kv_gauge.KvCodecId.FP4_E2M1_G16,
    ):
        assert pay_len < raw_fp32_bytes
        assert len(blob) < raw_fp32_bytes

    out_meta, out_layers = kv_gauge.unpack_cartridge(blob)
    assert out_meta == meta
    assert len(out_layers) == len(layers)

    n_rows = meta.n_kv * meta.n_tokens
    apply_rot = codec != kv_gauge.KvCodecId.FP16 and rot_block > 0

    for src, dst in zip(layers, out_layers):
        assert dst.layer_id == src.layer_id
        if center_mu:
            ref_mu_k = np.mean(src.k_pre.astype(np.float64), axis=1).astype(np.float32)
            ref_mu_v = np.mean(src.v.astype(np.float64), axis=1).astype(np.float32)
            assert dst.mu_k_pre is not None and dst.mu_v is not None
            assert dst.mu_k_pre.tobytes() == ref_mu_k.tobytes()
            assert dst.mu_v.tobytes() == ref_mu_v.tobytes()
            k_work = src.k_pre - ref_mu_k[:, None, :]
            v_work = src.v - ref_mu_v[:, None, :]
        else:
            ref_mu_k = None
            ref_mu_v = None
            assert dst.mu_k_pre is None and dst.mu_v is None
            k_work = src.k_pre
            v_work = src.v

        def _ref_roundtrip(t: np.ndarray) -> np.ndarray:
            mat = t.reshape(n_rows, meta.head_dim)
            if apply_rot:
                mat = kv_gauge.block_rot_fwd(mat, meta.rot_block, meta.rot_seed)
            if codec == kv_gauge.KvCodecId.FP16:
                mat = kv_gauge.f16_bits_to_f32(kv_gauge.f32_to_f16_bits(mat))
            elif codec == kv_gauge.KvCodecId.Q4_SPEAR:
                mat = kv_gauge.q4_spear_quant_dequant(mat)
            elif codec == kv_gauge.KvCodecId.Q3_GAUSS:
                mat = kv_gauge.q3_gauss_unpack(kv_gauge.q3_gauss_pack(mat), shape=mat.shape)
            elif codec == kv_gauge.KvCodecId.Q2_SPEAR:
                mat = kv_gauge.q2_spear_quant_dequant(mat, lsq=False)
            elif codec == kv_gauge.KvCodecId.Q2_SPEAR_LSQ:
                mat = kv_gauge.q2_spear_quant_dequant(mat, lsq=True)
            elif codec == kv_gauge.KvCodecId.FP4_E2M1_G16:
                mat = kv_gauge.e2m1_g16_unpack(kv_gauge.e2m1_g16_pack(mat), shape=mat.shape)
            if apply_rot:
                mat = kv_gauge.block_rot_inv(mat, meta.rot_block, meta.rot_seed)
            return mat.reshape(src.k_pre.shape)

        ref_k = _ref_roundtrip(k_work)
        ref_v = _ref_roundtrip(v_work)
        if center_mu:
            assert ref_mu_k is not None and ref_mu_v is not None
            ref_k = (ref_k + ref_mu_k[:, None, :]).astype(np.float32)
            ref_v = (ref_v + ref_mu_v[:, None, :]).astype(np.float32)

        assert dst.k_pre.tobytes() == ref_k.tobytes()
        assert dst.v.tobytes() == ref_v.tobytes()


def test_xgc1_fp4_e2m1_g16_dims_and_tamper() -> None:
    meta48, layers48 = _make_xgc1_fixture(
        kv_gauge.KvCodecId.FP4_E2M1_G16, head_dim=48, rot_dim=32, rope_dim_full=32, rot_block=0
    )
    blob = kv_gauge.pack_cartridge(meta48, layers48)
    out_meta, out_layers = kv_gauge.unpack_cartridge(blob)
    assert out_meta == meta48
    assert len(out_layers) == len(layers48)
    _, _, _, _, pay_len, _, _ = struct.unpack_from("<IIIIII32s", blob, 0)
    n_elems = meta48.n_kv * meta48.n_tokens * 48
    assert pay_len == meta48.n_layers * (2 * meta48.n_kv * 48 * 4 + 2 * (n_elems // 16) * 9)

    bad_blob = bytearray(blob)
    bad_blob[-1] ^= 0x01
    with pytest.raises(ValueError):
        kv_gauge.unpack_cartridge(bad_blob)

    meta20, layers20 = _make_xgc1_fixture(
        kv_gauge.KvCodecId.FP4_E2M1_G16, head_dim=20, rot_dim=16, rope_dim_full=16, rot_block=0
    )
    with pytest.raises(ValueError):
        kv_gauge.pack_cartridge(meta20, layers20)

    # rot_block must still divide head_dim if non-zero
    meta48_bad_rot, layers48_bad_rot = _make_xgc1_fixture(
        kv_gauge.KvCodecId.FP4_E2M1_G16, head_dim=48, rot_dim=32, rope_dim_full=32, rot_block=64
    )
    with pytest.raises(ValueError):
        kv_gauge.pack_cartridge(meta48_bad_rot, layers48_bad_rot)


def test_xgc1_fp16_rot_block_does_not_apply_h64() -> None:
    meta = kv_gauge.CartridgeMeta(
        model_id="fp16-no-h64",
        n_layers=1,
        n_kv=1,
        head_dim=64,
        rot_dim=64,
        rope_dim_full=64,
        rope_base=10000.0,
        rot_block=64,
        rot_seed=0xDEADBEEF,
        codec=kv_gauge.KvCodecId.FP16,
        has_bos=False,
        n_tokens=2,
        layer_ids=(0,),
        center_mu=False,
    )
    # Non-dyadic impulse + small value: H64 smears energy into all 64 lanes and adds FP16 rounding error.
    k = np.zeros((1, 2, 64), dtype=np.float32)
    v = np.zeros((1, 2, 64), dtype=np.float32)
    k[0, 0, 0] = np.float32(1.0)
    k[0, 0, 1] = np.float32(0.3)
    k[0, 1, 7] = np.float32(-0.123)
    v[0, 0, 3] = np.float32(2.5)
    v[0, 1, 63] = np.float32(0.03125)

    blob = kv_gauge.pack_cartridge(meta, [kv_gauge.CartridgeLayer(layer_id=0, k_pre=k, v=v)])
    _, out_layers = kv_gauge.unpack_cartridge(blob)
    ref_k = kv_gauge.f16_bits_to_f32(kv_gauge.f32_to_f16_bits(k))
    ref_v = kv_gauge.f16_bits_to_f32(kv_gauge.f32_to_f16_bits(v))
    assert out_layers[0].k_pre.tobytes() == ref_k.tobytes()
    assert out_layers[0].v.tobytes() == ref_v.tobytes()

    # Confirm explicit H64+F16 differs (proving we genuinely skipped H64).
    h64_k = kv_gauge.block_rot_inv(
        kv_gauge.f16_bits_to_f32(kv_gauge.f32_to_f16_bits(kv_gauge.block_rot_fwd(k.reshape(2, 64), 64, 0xDEADBEEF))),
        64,
        0xDEADBEEF,
    ).reshape(1, 2, 64)
    assert out_layers[0].k_pre.tobytes() != h64_k.tobytes()
    assert not np.array_equal(out_layers[0].k_pre, h64_k)


def test_xgc1_validation_and_caller_mu() -> None:
    # Caller-provided mu round-trip
    meta, layers = _make_xgc1_fixture(kv_gauge.KvCodecId.FP16, center_mu=True, head_dim=48, rot_dim=32, rope_dim_full=32, rot_block=64)
    custom_mu_k = np.full((meta.n_kv, meta.head_dim), 1.5, dtype=np.float32)
    custom_mu_v = np.full((meta.n_kv, meta.head_dim), -2.25, dtype=np.float32)
    layers_custom = [
        kv_gauge.CartridgeLayer(layer_id=l.layer_id, k_pre=l.k_pre, v=l.v, mu_k_pre=custom_mu_k, mu_v=custom_mu_v)
        for l in layers
    ]
    _, out_layers = kv_gauge.unpack_cartridge(kv_gauge.pack_cartridge(meta, layers_custom))
    assert out_layers[0].mu_k_pre is not None and out_layers[0].mu_k_pre.tobytes() == custom_mu_k.tobytes()
    assert out_layers[0].mu_v is not None and out_layers[0].mu_v.tobytes() == custom_mu_v.tobytes()

    # Q3_GAUSS / Q4_SPEAR / Q2_SPEAR require head_dim % 64 == 0
    for qcodec in (
        kv_gauge.KvCodecId.Q3_GAUSS,
        kv_gauge.KvCodecId.Q4_SPEAR,
        kv_gauge.KvCodecId.Q2_SPEAR,
        kv_gauge.KvCodecId.Q2_SPEAR_LSQ,
    ):
        bad_meta, bad_layers = _make_xgc1_fixture(qcodec, head_dim=96, rot_dim=64, rope_dim_full=64)
        with pytest.raises(ValueError):
            kv_gauge.pack_cartridge(bad_meta, bad_layers)

    # Disallowed codec (Q2_H8) and malformed metadata / layer mismatches
    base_meta, base_layers = _make_xgc1_fixture(kv_gauge.KvCodecId.Q3_GAUSS)
    from dataclasses import replace

    for bad_meta in (
        replace(base_meta, codec=kv_gauge.KvCodecId.Q2_H8),
        replace(base_meta, model_id=""),
        replace(base_meta, n_layers=0),
        replace(base_meta, n_kv=0),
        replace(base_meta, head_dim=0),
        replace(base_meta, n_tokens=0),
        replace(base_meta, rot_dim=63),
        replace(base_meta, rot_dim=192),
        replace(base_meta, rope_dim_full=32),
        replace(base_meta, rope_base=0.0),
        replace(base_meta, rope_base=float("nan")),
        replace(base_meta, rope_base=float("inf")),
        replace(base_meta, rot_block=48),
        replace(base_meta, rot_seed=-1),
        replace(base_meta, rot_seed=1 << 64),
        replace(base_meta, swa_window=-1),
        replace(base_meta, layer_ids=(0, 0)),
        replace(base_meta, layer_ids=(3, 0)),
    ):
        with pytest.raises(ValueError):
            kv_gauge.pack_cartridge(bad_meta, base_layers)

    # Non-finite input tensors rejected
    nan_k = base_layers[0].k_pre.copy()
    nan_k[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        kv_gauge.pack_cartridge(
            base_meta,
            [kv_gauge.CartridgeLayer(layer_id=0, k_pre=nan_k, v=base_layers[0].v), base_layers[1]],
        )


def test_xgc1_tamper_traps() -> None:
    import hashlib

    meta, layers = _make_xgc1_fixture(
        kv_gauge.KvCodecId.Q3_GAUSS,
        center_mu=True,
        has_bos=True,
        model_id="qwen2.5-7b",
        rot_seed=0x123456789ABCDEF0,
        rope_base=1000000.0,
    )
    valid = kv_gauge.pack_cartridge(meta, layers)
    _, _, _, meta_len, pay_len, _, _ = struct.unpack_from("<IIIIII32s", valid, 0)
    meta_start = kv_gauge.XGC1_HDR_SIZE
    meta_end = meta_start + meta_len
    meta_raw = valid[meta_start:meta_end]

    def _recompute_both(buf: bytearray) -> bytes:
        _, _, _, mlen, plen = struct.unpack_from("<IIIII", buf, 0)
        signed = bytes(buf[:20]) + bytes(buf[kv_gauge.XGC1_HDR_SIZE : kv_gauge.XGC1_HDR_SIZE + mlen + plen])
        struct.pack_into("<I", buf, 20, kv_gauge.crc32c(signed))
        buf[24:56] = hashlib.sha256(signed).digest()
        return bytes(buf)

    # 1. 1-bit flip in header prefix, CRC field, and SHA-256 field
    for off in (0, 4, 8, 12, 16, 20, 24, 55):
        b = bytearray(valid)
        b[off] ^= 0x01
        with pytest.raises(ValueError):
            kv_gauge.unpack_cartridge(b)

    # 2. 1-bit flip inside JSON metadata fields (model_id, rot_seed, rope_base)
    for token in (b'"qwen2.5-7b"', b'"rot_seed":', b'"rope_base":'):
        idx = meta_raw.index(token)
        # Flip the last character of the value / field area
        flip_off = meta_start + idx + len(token) - (2 if token.endswith(b'"') else 0)
        b = bytearray(valid)
        b[flip_off] ^= 0x01
        with pytest.raises(ValueError):
            kv_gauge.unpack_cartridge(b)

    # 3. 1-bit flip inside payload (mu region and quantized tensor region)
    for off in (meta_end, meta_end + 10, len(valid) - 1):
        b = bytearray(valid)
        b[off] ^= 0x01
        with pytest.raises(ValueError):
            kv_gauge.unpack_cartridge(b)

    # 4. Truncation & trailing bytes
    for bad in (b"", valid[:55], valid[:-1], valid + b"\x00"):
        with pytest.raises(ValueError):
            kv_gauge.unpack_cartridge(bad)

    # 5. Forged valid CRC-32C with stale SHA-256
    b = bytearray(valid)
    b[-1] ^= 0x01
    signed = bytes(b[:20]) + bytes(b[meta_start:])
    struct.pack_into("<I", b, 20, kv_gauge.crc32c(signed))
    with pytest.raises(ValueError):
        kv_gauge.unpack_cartridge(b)

    # 6. Forged valid SHA-256 with stale CRC-32C
    b = bytearray(valid)
    b[-1] ^= 0x01
    signed = bytes(b[:20]) + bytes(b[meta_start:])
    b[24:56] = hashlib.sha256(signed).digest()
    with pytest.raises(ValueError):
        kv_gauge.unpack_cartridge(b)

    # 7. Valid CRC + SHA-256 but unknown flag bit
    b = bytearray(valid)
    struct.pack_into("<I", b, 8, kv_gauge.XGC1_KNOWN_FLAGS | 0x04)
    with pytest.raises(ValueError):
        kv_gauge.unpack_cartridge(_recompute_both(b))

    # 8. Valid CRC + SHA-256 but header flag disagrees with JSON metadata
    b = bytearray(valid)
    struct.pack_into("<I", b, 8, kv_gauge.XGC1_FLAG_CENTER_MU)  # clears HAS_BOS
    with pytest.raises(ValueError):
        kv_gauge.unpack_cartridge(_recompute_both(b))

    # 9. Valid CRC + SHA-256 but extra JSON metadata key
    import json
    extra_obj = json.loads(meta_raw.decode("utf-8"))
    extra_obj["extra"] = 1
    extra_meta = json.dumps(extra_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    b = bytearray(struct.pack("<IIIIII32s", kv_gauge.XGC1_MAGIC, kv_gauge.XGC1_VERSION, kv_gauge.XGC1_KNOWN_FLAGS, len(extra_meta), pay_len, 0, b"\x00" * 32) + extra_meta + valid[meta_end:])
    with pytest.raises(ValueError):
        kv_gauge.unpack_cartridge(_recompute_both(b))

    # 10. Valid CRC + SHA-256 but NaN injected in mu_k_pre
    b = bytearray(valid)
    struct.pack_into("<f", b, meta_end, float("nan"))
    with pytest.raises(ValueError):
        kv_gauge.unpack_cartridge(_recompute_both(b))

    # 11. Valid CRC + SHA-256 but Inf injected in FP16 payload
    fp16_meta, fp16_layers = _make_xgc1_fixture(kv_gauge.KvCodecId.FP16, center_mu=False)
    fp16_valid = kv_gauge.pack_cartridge(fp16_meta, fp16_layers)
    _, _, _, f_mlen, _, _, _ = struct.unpack_from("<IIIIII32s", fp16_valid, 0)
    b = bytearray(fp16_valid)
    struct.pack_into("<H", b, kv_gauge.XGC1_HDR_SIZE + f_mlen, 0x7C00)
    with pytest.raises(ValueError):
        kv_gauge.unpack_cartridge(_recompute_both(b))


@pytest.mark.parametrize(
    "head_dim,rot_dim,rope_dim_full,n_a,n_b,has_bos_b,skip_arg",
    [
        (64, 64, 64, 5, 6, False, None),
        (128, 128, 128, 4, 7, True, None),     # auto skip_b_prefix=1
        (64, 32, 64, 6, 5, True, None),       # partial RoPE
        (64, 32, 128, 2, 6, True, 3),         # proportional RoPE + negative delta_b = -1
        (64, 0, 0, 3, 4, True, None),         # rot_dim == 0
    ],
)
def test_xgc1_compose_cartridges_rope_equivalence(
    head_dim: int,
    rot_dim: int,
    rope_dim_full: int,
    n_a: int,
    n_b: int,
    has_bos_b: bool,
    skip_arg: int | None,
) -> None:
    rope_base = 1000000.0
    meta_a, layers_a = _make_xgc1_fixture(
        kv_gauge.KvCodecId.FP16,
        center_mu=False,
        has_bos=True,
        n_tokens=n_a,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rope_dim_full=rope_dim_full,
        rope_base=rope_base,
        seed=111,
    )
    meta_b, layers_b = _make_xgc1_fixture(
        kv_gauge.KvCodecId.FP16,
        center_mu=False,
        has_bos=has_bos_b,
        n_tokens=n_b,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rope_dim_full=rope_dim_full,
        rope_base=rope_base,
        seed=222,
    )
    bytes_a = kv_gauge.pack_cartridge(meta_a, layers_a)
    bytes_b = kv_gauge.pack_cartridge(meta_b, layers_b)
    _, unp_a = kv_gauge.unpack_cartridge(bytes_a)
    _, unp_b = kv_gauge.unpack_cartridge(bytes_b)

    res = kv_gauge.compose_cartridges(bytes_a, bytes_b, skip_b_prefix=skip_arg)
    exp_skip = (1 if has_bos_b else 0) if skip_arg is None else skip_arg
    assert res.skip_b_prefix == exp_skip
    assert res.delta_b == n_a - exp_skip
    assert res.swa_state is None
    assert res.meta.n_tokens == n_a + (n_b - exp_skip)
    assert len(res.layers) == len(layers_a)

    def _ref_rope_at(x_pre: np.ndarray, pos: int) -> np.ndarray:
        if rot_dim == 0:
            return x_pre.astype(np.float32, copy=True)
        half = rot_dim // 2
        denom = rope_dim_full
        j = np.arange(half, dtype=np.float64)
        theta = np.float64(pos) * np.power(np.float64(rope_base), j * (-2.0 / float(denom)))
        c = np.concatenate([np.cos(theta).astype(np.float32)] * 2)
        s = np.concatenate([np.sin(theta).astype(np.float32)] * 2)
        return kv_gauge.rope_apply(x_pre, c, s, rot_dim)

    for (lid, k_cat, v_cat), la, lb in zip(res.layers, unp_a, unp_b):
        assert lid == la.layer_id
        assert k_cat.shape == (meta_a.n_kv, n_a + (n_b - exp_skip), head_dim)
        assert v_cat.shape == k_cat.shape

        ref_k = np.empty_like(k_cat)
        for t in range(n_a):
            ref_k[:, t, :] = _ref_rope_at(la.k_pre[:, t, :], t)
        for i in range(n_b - exp_skip):
            ref_k[:, n_a + i, :] = _ref_rope_at(lb.k_pre[:, exp_skip + i, :], n_a + i)
        ref_v = np.concatenate([la.v, lb.v[:, exp_skip:, :]], axis=1)

        assert float(np.max(np.abs(k_cat - ref_k))) < 1e-4
        assert v_cat.tobytes() == ref_v.tobytes()


def test_xgc1_compose_swa_policy_and_rejections() -> None:
    from dataclasses import replace

    meta_a, layers_a = _make_xgc1_fixture(kv_gauge.KvCodecId.Q3_GAUSS, n_tokens=4, has_bos=True, seed=301)
    meta_b, layers_b = _make_xgc1_fixture(kv_gauge.KvCodecId.Q3_GAUSS, n_tokens=5, has_bos=True, seed=302)
    sentinel_swa = {"ring_pos": 4}

    # Tuple inputs + swa_policy="clear" MUST drop swa_b even when provided
    res_clear = kv_gauge.compose_cartridges(
        (meta_a, layers_a),
        (meta_b, layers_b),
        swa_policy="clear",
        swa_b=sentinel_swa,
    )
    assert res_clear.swa_state is None

    # swa_policy="keep_b_tail" returns swa_b and rejects None
    res_keep = kv_gauge.compose_cartridges(
        (meta_a, layers_a),
        (meta_b, layers_b),
        swa_policy="keep_b_tail",
        swa_b=sentinel_swa,
    )
    assert res_keep.swa_state is sentinel_swa
    with pytest.raises(ValueError):
        kv_gauge.compose_cartridges((meta_a, layers_a), (meta_b, layers_b), swa_policy="keep_b_tail", swa_b=None)
    with pytest.raises(ValueError):
        kv_gauge.compose_cartridges((meta_a, layers_a), (meta_b, layers_b), swa_policy="merge")

    # Invalid skip_b_prefix
    for bad_skip in (-1, meta_b.n_tokens, meta_b.n_tokens + 2):
        with pytest.raises(ValueError):
            kv_gauge.compose_cartridges((meta_a, layers_a), (meta_b, layers_b), skip_b_prefix=bad_skip)

    # Cross-model and incompatible metadata rejections
    mismatches = [
        (replace(meta_b, model_id="other-model"), layers_b),
        (replace(meta_b, rope_base=10000.0), layers_b),
        (replace(meta_b, layer_ids=(0, 4)), [layers_b[0], kv_gauge.CartridgeLayer(layer_id=4, k_pre=layers_b[1].k_pre, v=layers_b[1].v)]),
        (replace(meta_b, rot_dim=32), layers_b),
        (replace(meta_b, rope_dim_full=128), layers_b),
    ]
    for bad_meta_b, bad_layers_b in mismatches:
        with pytest.raises(ValueError):
            kv_gauge.compose_cartridges((meta_a, layers_a), (bad_meta_b, bad_layers_b))

    # Mismatched n_kv / head_dim
    m_nkv, l_nkv = _make_xgc1_fixture(kv_gauge.KvCodecId.Q3_GAUSS, n_kv=4, n_tokens=5, seed=303)
    with pytest.raises(ValueError):
        kv_gauge.compose_cartridges((meta_a, layers_a), (m_nkv, l_nkv))
    m_hd, l_hd = _make_xgc1_fixture(kv_gauge.KvCodecId.Q3_GAUSS, head_dim=64, rot_dim=64, rope_dim_full=64, n_tokens=5, seed=304)
    with pytest.raises(ValueError):
        kv_gauge.compose_cartridges((meta_a, layers_a), (m_hd, l_hd))

    # Tampered raw bytes rejected by compose_cartridges
    bytes_a = kv_gauge.pack_cartridge(meta_a, layers_a)
    bytes_b = bytearray(kv_gauge.pack_cartridge(meta_b, layers_b))
    bytes_b[-1] ^= 0x01
    with pytest.raises(ValueError):
        kv_gauge.compose_cartridges(bytes_a, bytes(bytes_b))


def test_xgc1_lazy_exports_torch_free() -> None:
    expected = (
        "XGC1_FLAG_CENTER_MU",
        "XGC1_FLAG_HAS_BOS",
        "XGC1_HDR_SIZE",
        "XGC1_KNOWN_FLAGS",
        "XGC1_MAGIC",
        "XGC1_VERSION",
        "CartridgeLayer",
        "CartridgeMeta",
        "ComposedCartridge",
        "compose_cartridges",
        "pack_cartridge",
        "unpack_cartridge",
    )
    td = tempfile.mkdtemp(prefix="xeno_xgc1_poison_")
    try:
        (Path(td) / "torch.py").write_text(
            'raise RuntimeError("torch must not be imported")\n', encoding="utf-8"
        )
        code = (
            "import sys; "
            f"sys.path[:0] = [{td!r}, {str(XENO_PY_DIR)!r}]; "
            "import xeno_py; "
            "assert xeno_py.__version__ == '0.4.1'; "
            f"assert all(s in xeno_py.__all__ and s in dir(xeno_py) for s in {expected!r}); "
            "assert 'xeno_py.kv_gauge' not in sys.modules; "
            "assert 'torch' not in sys.modules; "
            "assert xeno_py.XGC1_MAGIC == 0x31434758; "
            "assert callable(xeno_py.pack_cartridge); "
            "assert callable(xeno_py.unpack_cartridge); "
            "assert callable(xeno_py.compose_cartridges); "
            "assert 'torch' not in sys.modules"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    finally:
        shutil.rmtree(td, ignore_errors=True)
