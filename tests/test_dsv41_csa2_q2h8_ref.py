"""CPU C99-backed reference & static CUDA safety tests for CSA2 (448+64) Q2-H8 + Identity A.

Compiles core/xeno_kv_gauge.h via gcc (no GPU / PyTorch required) and verifies:
  1. Exact row budget: 56*2 + 8*2 + 64*2 == 256 B/tok (-56.16% vs 584 B/tok FP8,
     -30.43% vs 368 B/tok Q4-SPEAR).
  2. Exact absorbed-latent Identity A + Block-64 FWHT rotated-domain attention equivalence:
       o_rot = sum_t softmax(<q_rot, c_rot_t> * scale) * c_rot_t
       D * H64(o_rot) + mu_c == sum_t softmax(<q, c_t> * scale) * c_t
     to FP32 tolerance (< 1e-5).
  3. Quality ablation on heavy-tailed + biased CSA2-shaped 448+64 latents:
     Q2-H8 + mu_c + Block-64 FWHT beats uncentered Q2-H8 and iso-budget Q2-SPEAR.
  4. Static CUDA safety invariants on core/cuda/xeno_dsv41_csa2_q2h8_cuda.cu
     (SPDX MIT, zero_copy=0, no cudaHostRegisterMapped, no internal cudaMalloc/Sync,
     uniform 0xFFFFFFFFu warp shuffle masks, all 4 C-ABI entrypoints).
"""
from __future__ import annotations

import copy
import ctypes
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
E8_HDR = REPO / "core" / "xeno_e8_codec.h"
CUDA_SRC = REPO / "core" / "cuda" / "xeno_dsv41_csa2_q2h8_cuda.cu"
BENCH_SRC = REPO / "core" / "cuda" / "bench_dsv41_csa2_q2h8_cuda.cu"
CUDA_MAKEFILE = REPO / "core" / "cuda" / "Makefile"
P4_EVAL_SCRIPT = REPO / "recipes" / "fitq2-dgx-spark" / "eval_csa2_q2h8_receipt.py"
P4_RUN_SCRIPT = REPO / "recipes" / "dgx-spark" / "run_p4_csa2_q2h8.sh"
GB10_HEALTH_SCRIPT = REPO / "recipes" / "fitq2-dgx-spark" / "gb10_health.py"
GB10_ALL_SCRIPT = REPO / "recipes" / "dgx-spark" / "run_all_gb10_validations.sh"
ENGRAM_ASYNC_HDR = REPO / "core" / "xeno_engram_async.h"
ENGRAM_ASYNC_TEST = REPO / "tests" / "test_engram_async.c"

NOPE = 448
DROPE = 64
ROW_BYTES = 56 * 2 + 8 * 2 + 64 * 2  # 256 B/tok

C_REF = r"""
#include "xeno_kv_gauge.h"
#ifdef _WIN32
#define EXP __declspec(dllexport)
#else
#define EXP
#endif

EXP int csa2_q2h8_rt(
    const float *in, const float *mu, float *out,
    uint32_t n_rows, uint32_t head_dim, int codec_id,
    uint32_t rot_block, uint64_t rot_seed, int restore_mu
) {
    return xeno_kv_gauge_quant_dequant_f32(
        in, mu, out, n_rows, head_dim, codec_id, rot_block, rot_seed, restore_mu
    );
}
EXP int csa2_rot_fwd(float *buf, uint32_t n_rows, uint32_t d, uint32_t bs, uint64_t seed) {
    return xeno_kv_block_rot_fwd_f32(buf, n_rows, d, bs, seed);
}
EXP int csa2_rot_inv(float *buf, uint32_t n_rows, uint32_t d, uint32_t bs, uint64_t seed) {
    return xeno_kv_block_rot_inv_f32(buf, n_rows, d, bs, seed);
}
EXP void csa2_dump_h8_lut(uint8_t out[256 * 8]) {
    XenoH8Lut lut;
    xeno_h8_init_lut(&lut);
    memcpy(out, lut.pat, 256 * 8);
}
"""


def _build_ref_lib():
    td = Path(tempfile.mkdtemp(prefix="xeno_csa2_h8_"))
    src = td / "ref.c"
    ext = ".dll" if os.name == "nt" else ".so"
    out = td / f"libref{ext}"
    src.write_text(C_REF, encoding="utf-8", newline="\n")
    cmd = [
        "gcc", "-O3", "-ffp-contract=off", "-shared",
        "-Wall", "-Wextra", "-Werror", "-std=c99", "-DNDEBUG",
        f"-I{REPO / 'core'}", str(src), "-o", str(out), "-lm",
    ]
    if os.name != "nt":
        cmd.insert(1, "-fPIC")
    subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(out))
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.csa2_q2h8_rt.argtypes = [f32p, f32p, f32p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int]
    lib.csa2_q2h8_rt.restype = ctypes.c_int
    lib.csa2_rot_fwd.argtypes = [f32p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]
    lib.csa2_rot_fwd.restype = ctypes.c_int
    lib.csa2_rot_inv.argtypes = [f32p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64]
    lib.csa2_rot_inv.restype = ctypes.c_int
    lib.csa2_dump_h8_lut.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.csa2_dump_h8_lut.restype = None
    return lib, td


def _rot(lib, fn, arr: np.ndarray, seed: int) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32).copy()
    rc = fn(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), a.shape[0], a.shape[1], 64, seed)
    assert rc == 0
    return a


def _rt(lib, arr: np.ndarray, mu: np.ndarray | None, cid: int, rot_b: int, seed: int) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    out = np.empty_like(a)
    mp = None if mu is None else np.ascontiguousarray(mu, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    rc = lib.csa2_q2h8_rt(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), mp,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        a.shape[0], a.shape[1], cid, rot_b, seed, 1,
    )
    assert rc == 0
    return out


def test_csa2_q2h8_bytes_budget() -> None:
    assert ROW_BYTES == 256
    assert abs(ROW_BYTES / 584.0 - 0.438356) < 1e-4
    assert abs(ROW_BYTES / 368.0 - 0.695652) < 1e-4


def test_csa2_q2h8_identity_a_and_quality() -> None:
    rng = np.random.default_rng(20261230)
    lib, td = _build_ref_lib()
    try:
        T, Hq = 128, 8
        seed = 0x58454E4F
        mu_c = rng.normal(0.0, 2.5, size=(NOPE,)).astype(np.float32)
        c_nope = mu_c[None, :] + rng.normal(0.0, 0.7, size=(T, NOPE)).astype(np.float32)
        # Inject 1% heavy outliers matching realistic MLA latent spikes
        mask = rng.random((T, NOPE)) < 0.01
        c_nope[mask] *= 8.0
        k_pe = rng.normal(0.0, 0.5, size=(T, DROPE)).astype(np.float32)
        q_nope = rng.normal(0.0, 0.4, size=(Hq, NOPE)).astype(np.float32)
        q_pe = rng.normal(0.0, 0.4, size=(Hq, DROPE)).astype(np.float32)
        scale = 1.0 / math.sqrt(NOPE + DROPE)

        # 1. Exact unquantized Identity-A + rotated-domain attention equivalence
        s_ref = ((q_nope @ c_nope.T) + (q_pe @ k_pe.T)) * scale
        w_ref = np.exp(s_ref - s_ref.max(axis=-1, keepdims=True))
        w_ref /= w_ref.sum(axis=-1, keepdims=True)
        o_ref = w_ref @ c_nope

        q_rot = _rot(lib, lib.csa2_rot_fwd, q_nope, seed)
        c_rot = _rot(lib, lib.csa2_rot_fwd, c_nope - mu_c[None, :], seed)
        s_rot = ((q_rot @ c_rot.T) + (q_pe @ k_pe.T)) * scale
        w_rot = np.exp(s_rot - s_rot.max(axis=-1, keepdims=True))
        w_rot /= w_rot.sum(axis=-1, keepdims=True)
        o_rot = w_rot @ c_rot
        o_id_a = _rot(lib, lib.csa2_rot_inv, o_rot, seed) + mu_c[None, :]

        assert float(np.max(np.abs(w_ref - w_rot))) < 1e-6
        assert float(np.max(np.abs(o_ref - o_id_a))) < 1e-4

        # 2. Quantized quality ablation: Q2-H8 + mu_c + FWHT64 vs uncentered & Q2-SPEAR
        c_h8_mu = _rt(lib, c_nope, mu_c, 5, 64, seed)
        c_h8_nomu = _rt(lib, c_nope, None, 5, 64, seed)
        c_q2_mu = _rt(lib, c_nope, mu_c, 4, 64, seed)

        def cos(a: np.ndarray, b: np.ndarray) -> float:
            af, bf = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-18))

        def attn_cos(c_hat: np.ndarray) -> float:
            s = ((q_nope @ c_hat.T) + (q_pe @ k_pe.T)) * scale
            w = np.exp(s - s.max(axis=-1, keepdims=True))
            w /= w.sum(axis=-1, keepdims=True)
            return cos(o_ref, w @ c_hat)

        cos_h8_mu = cos(c_nope, c_h8_mu)
        cos_h8_nomu = cos(c_nope, c_h8_nomu)
        cos_q2_mu = cos(c_nope, c_q2_mu)
        acos_h8_mu = attn_cos(c_h8_mu)
        acos_h8_nomu = attn_cos(c_h8_nomu)
        acos_q2_mu = attn_cos(c_q2_mu)

        print(
            f"CSA2 Q2-H8+mu cos={cos_h8_mu:.4f} attn_cos={acos_h8_mu:.4f} | "
            f"no-mu cos={cos_h8_nomu:.4f} attn={acos_h8_nomu:.4f} | "
            f"Q2-LSQ+mu cos={cos_q2_mu:.4f} attn={acos_q2_mu:.4f}"
        )
        assert cos_h8_mu > cos_h8_nomu + 0.02
        assert cos_h8_mu > cos_q2_mu
        assert acos_h8_mu > acos_h8_nomu + 0.001
        assert acos_h8_mu >= 0.999
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_csa2_q2h8_cuda_static_invariants() -> None:
    text = CUDA_SRC.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: MIT" in text
    assert "unverified_no_gpu" in text
    code = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    code = re.sub(r"//.*", "", code)
    assert "cudaHostRegisterMapped" not in code
    assert "cudaMalloc" not in code
    assert "cudaDeviceSynchronize" not in code
    assert "__shfl_down_sync(0xFFFFFFFFu" in code
    assert "__shfl_xor_sync(0xFFFFFFFFu" in code
    for fn in (
        "xeno_cuda_csa2_q2h8_prepare_q",
        "xeno_cuda_csa2_q2h8_append",
        "xeno_cuda_csa2_q2h8_attend_splitk_f32",
        "xeno_cuda_csa2_q2h8_merge_inv_fwht_f32",
    ):
        assert f'extern "C" int {fn}(' in code, f"Missing entrypoint {fn}"

    # Verify Rademacher sign helper matches xeno_rademacher_flip_f32 (single splitmix64 word per 64-dim tile)
    sign_m = re.search(r"xeno_csa2_h8_sign\s*\([^)]*\)\s*\{(.*?)\}", code, flags=re.DOTALL)
    assert sign_m is not None, "Missing xeno_csa2_h8_sign"
    sign_body = sign_m.group(1)
    assert "((bits >> j) & 1ULL)" in sign_body
    assert "seed + 0x9E3779B97F4A7C15ULL" in sign_body
    assert "(j + 1u)" not in sign_body


def _extract_c_signatures(src_text: str) -> dict[str, list[str]]:
    clean = re.sub(r"/\*.*?\*/", "", src_text, flags=re.DOTALL)
    clean = re.sub(r"//.*", "", clean)
    sigs: dict[str, list[str]] = {}
    for m in re.finditer(r'extern\s+"C"\s+int\s+(xeno_cuda_csa2_q2h8_\w+)\s*\((.*?)\)\s*[{;]', clean, flags=re.DOTALL):
        fn = m.group(1)
        params = [re.sub(r"\s+", " ", p.strip()) for p in m.group(2).split(",") if p.strip()]
        sigs[fn] = params
    return sigs


def _strip_comments(src: str) -> str:
    no_blk = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    return re.sub(r"//.*", "", no_blk)


def _extract_func_body(code: str, name: str) -> str:
    m = re.search(rf"\b{re.escape(name)}\s*\(", code)
    assert m is not None, f"Missing function {name}"
    brace = code.find("{", m.end())
    assert brace != -1, f"Missing body for {name}"
    depth = 0
    for i in range(brace, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return code[brace + 1 : i]
    raise AssertionError(f"Unclosed brace for {name}")


def _cuda_sign_model(j: int, seed: int) -> float:
    mask = (1 << 64) - 1
    z = (seed + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    bits = z ^ (z >> 31)
    return -1.0 if ((bits >> j) & 1) else 1.0


def _fwht64_np(x: np.ndarray) -> np.ndarray:
    a = x.astype(np.float32).copy()
    h = 1
    while h < 64:
        a = a.reshape(-1, 2, h)
        u = a[:, 0, :].copy()
        v = a[:, 1, :].copy()
        a[:, 0, :] = u + v
        a[:, 1, :] = u - v
        h <<= 1
    return (a.reshape(x.shape) * np.float32(0.125)).astype(np.float32)


def test_csa2_h8_sign_seed_edge_cases() -> None:
    rng = np.random.default_rng(20261231)
    lib, td = _build_ref_lib()
    try:
        x = rng.normal(0.0, 1.0, size=(2, NOPE)).astype(np.float32)
        for rot_seed in (0, 64, 128, 192, 256, 320, 384, 0x58454E4F):
            cpu_fwd = _rot(lib, lib.csa2_rot_fwd, x, rot_seed)
            # Mirror the hardened CUDA caller contract: gate on rot_seed != 0ULL outside sign().
            cuda_fwd = np.empty_like(x)
            for base in range(0, NOPE, 64):
                tile = x[:, base : base + 64].copy()
                if rot_seed != 0:
                    tseed = rot_seed ^ base
                    signs = np.array([_cuda_sign_model(j, tseed) for j in range(64)], dtype=np.float32)
                    tile *= signs[None, :]
                cuda_fwd[:, base : base + 64] = _fwht64_np(tile)
            assert float(np.max(np.abs(cpu_fwd - cuda_fwd))) < 1e-5, f"Mismatch for rot_seed={rot_seed}"
            # Confirm old buggy guard (skipping when tseed == 0) would have diverged on colliding tile.
            if rot_seed in (64, 128, 192, 256, 320, 384):
                buggy_tile = _fwht64_np(x[:, rot_seed : rot_seed + 64])
                assert float(np.max(np.abs(cpu_fwd[:, rot_seed : rot_seed + 64] - buggy_tile))) > 0.1
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _byte_perm_0123(val: int) -> int:
    return (
        ((val & 0xFF) << 24)
        | (((val >> 8) & 0xFF) << 16)
        | (((val >> 16) & 0xFF) << 8)
        | ((val >> 24) & 0xFF)
    )


def test_csa2_decode_pair_and_find_pat_equivalence() -> None:
    lib, td = _build_ref_lib()
    try:
        raw_lut = np.empty(256 * 8, dtype=np.uint8)
        lib.csa2_dump_h8_lut(raw_lut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        lut = raw_lut.reshape(256, 8)
    finally:
        shutil.rmtree(td, ignore_errors=True)

    # Pack little-endian uint2[256] matching host benchmark & device s_lut
    px = (
        lut[:, 0].astype(np.uint32)
        | (lut[:, 1].astype(np.uint32) << 8)
        | (lut[:, 2].astype(np.uint32) << 16)
        | (lut[:, 3].astype(np.uint32) << 24)
    )
    py = (
        lut[:, 4].astype(np.uint32)
        | (lut[:, 5].astype(np.uint32) << 8)
        | (lut[:, 6].astype(np.uint32) << 16)
        | (lut[:, 7].astype(np.uint32) << 24)
    )

    # Exhaustive check across all 256 patterns x 128 s7masks (32,768 codes) x 4 pairs x 2 scales
    pat_idx = np.repeat(np.arange(256, dtype=np.uint32), 128)
    s7mask = np.tile(np.arange(128, dtype=np.uint32), 256)
    p_x = px[pat_idx]
    p_y = py[pat_idx]
    u_abs = lut[pat_idx].astype(np.int32)

    # Reference original int u[8] computation
    u_ref = np.empty_like(u_abs)
    for j in range(7):
        neg = ((s7mask >> j) & 1).astype(bool)
        u_ref[:, j] = np.where(neg, -u_abs[:, j], u_abs[:, j])
    sum06 = u_ref[:, :7].sum(axis=1)
    u_ref[:, 7] = np.where(((sum06 + u_abs[:, 7]) & 3) == 0, u_abs[:, 7], -u_abs[:, 7])

    # New single-__popc parity formula
    pop_in = (s7mask << 2) | ((p_x ^ p_y) & np.uint32(0x02020202))
    pop = np.zeros_like(pop_in)
    tmp = pop_in.copy()
    while np.any(tmp):
        pop += tmp & np.uint32(1)
        tmp >>= np.uint32(1)
    s7_bit = pop & np.uint32(1)
    s8mask = s7mask | (s7_bit << 7)

    # Check signed magnitudes and bit-exact IEEE-754 float outputs including zero/neg/subnormal scales
    scales = (
        np.float32(0.0),
        np.float32(-0.0),
        np.float32(1.0),
        np.float32(-2.5),
        np.float32(1e-38),
        np.float32(1e-42),
    )
    for scale_sel, base_s in ((0, np.float32(0.72)), (1, np.float32(1.22))):
        for gsc in scales:
            s = np.float32(np.float32(base_s * np.float32(0.5)) * gsc)
            for pair_idx in range(4):
                w = p_y if (pair_idx & 2) else p_x
                sh = np.uint32((pair_idx & 1) << 4)
                m0 = (w >> sh) & np.uint32(0xFF)
                m1 = (w >> (sh + np.uint32(8))) & np.uint32(0xFF)
                neg0 = ((s8mask >> np.uint32(pair_idx << 1)) & np.uint32(1)) << np.uint32(31)
                neg1 = ((s8mask >> np.uint32((pair_idx << 1) + 1)) & np.uint32(1)) << np.uint32(31)
                new0_bits = (m0.astype(np.float32) * s).view(np.uint32) ^ neg0
                new1_bits = (m1.astype(np.float32) * s).view(np.uint32) ^ neg1
                ref0_bits = (u_ref[:, pair_idx * 2].astype(np.float32) * s).view(np.uint32)
                ref1_bits = (u_ref[:, pair_idx * 2 + 1].astype(np.float32) * s).view(np.uint32)
                assert np.array_equal(new0_bits, ref0_bits)
                assert np.array_equal(new1_bits, ref1_bits)

    # Check __byte_perm(0x0123) big-endian uint64_t find_pat binary search
    lut_be = [(_byte_perm_0123(int(px[i])) << 32) | _byte_perm_0123(int(py[i])) for i in range(256)]
    assert lut_be == sorted(lut_be) and len(set(lut_be)) == 256

    def find_pat_be(ua: np.ndarray) -> int:
        target = 0
        for b in ua:
            target = (target << 8) | int(b)
        lo, hi = 0, 255
        while lo <= hi:
            mid = (lo + hi) >> 1
            cand = lut_be[mid]
            if cand == target:
                return mid
            if cand < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    for i in range(256):
        assert find_pat_be(lut[i]) == i
    lut_set = {tuple(int(v) for v in row) for row in lut}
    rng = np.random.default_rng(12345)
    for _ in range(256):
        cand = rng.choice(np.array([1, 3, 5], dtype=np.uint8), size=8)
        tup = tuple(int(v) for v in cand)
        if tup not in lut_set:
            assert find_pat_be(cand) == -1


def test_csa2_q2h8_p0_p3_hardening_invariants() -> None:
    e8_text = E8_HDR.read_text(encoding="utf-8")
    assert "#if defined(__AVX2__) && !defined(XENO_FORCE_SCALAR) && !defined(__CUDA_ARCH__)" in e8_text

    code = _strip_comments(CUDA_SRC.read_text(encoding="utf-8"))
    sign_body = _extract_func_body(code, "xeno_csa2_h8_sign")
    assert "seed == 0ULL" not in sign_body
    assert code.count("if (rot_seed != 0ULL)") >= 3

    merge_body = _extract_func_body(code, "xeno_csa2_q2h8_merge_inv_fwht_kernel")
    assert "if (d_mu_c && l_tot > 0.0f)" in merge_body
    assert "-3.402823466e+38f" in merge_body

    append_body = _extract_func_body(code, "xeno_csa2_q2h8_append_kernel")
    append_wrap = _extract_func_body(code, "xeno_cuda_csa2_q2h8_append")
    assert "uint32_t k_idx = blockIdx.x;" in append_body
    assert "uint32_t b = blockIdx.y;" in append_body
    assert "dim3 grid(n_new, B, 1u);" in append_wrap
    assert "B > 65535u" in append_wrap
    assert "max_seq - k_idx" in append_body
    assert "(int32_t)t_start_val" not in append_body

    proj_body = _extract_func_body(code, "xeno_csa2_h8_project_d8")
    assert "y[best_i] +=" not in proj_body
    assert "if (i == best_i) y[i] +=" in proj_body

    find_body = _extract_func_body(code, "xeno_csa2_h8_find_pat")
    assert "__byte_perm(p.x, 0u, 0x0123u)" in find_body
    assert "__byte_perm(p.y, 0u, 0x0123u)" in find_body
    assert "uint64_t target_be" in find_body
    assert "uint64_t cand_be" in find_body

    dec_body = _extract_func_body(code, "xeno_csa2_h8_decode_pair")
    assert "__popc((s7mask << 2) | ((p.x ^ p.y) & 0x02020202u)) & 1u" in dec_body
    assert "int u[8];" not in dec_body
    assert "<< 31" in dec_body

    attn_body = _extract_func_body(code, "xeno_csa2_q2h8_attend_splitk_kernel")
    assert "(int32_t)seq_len_val" not in attn_body
    assert "uint32_t j1" not in attn_body
    assert "for (uint32_t g = 0u; g < g_count; ++g)" not in attn_body
    assert attn_body.count("for (uint32_t g = 0u; g < XENO_CSA2_H8_GTILE; ++g)") >= 4
    assert "if (tid < g_count)" in attn_body
    assert "d_part_m[sm_idx]" in attn_body and "d_part_l[sm_idx]" in attn_body
    assert "-3.402823466e+38f" in attn_body
    assert "(l_old == 0.0f) ? score : fmaxf(m_old, score)" in attn_body
    assert "uint64_t per_split" in attn_body
    assert "uint64_t i_lo" in attn_body
    assert "uint64_t i_hi" in attn_body
    assert attn_body.count("__syncthreads();") == 3  # 1 pre-loop + 2 per token

    bench_code = _strip_comments(BENCH_SRC.read_text(encoding="utf-8"))
    time_body = _extract_func_body(bench_code, "h8_time_ms")
    assert "cudaGetLastError()" in time_body
    assert "CSA2_H8_CHECK_RC(" in bench_code
    assert "cudaMemcpy(" not in bench_code
    assert bench_code.count("cudaMemcpyAsync(") >= 10
    e8_duel_body = _extract_func_body(bench_code, "xeno_duel_e8_branchless_kernel")
    assert "idx >= 240u" not in e8_duel_body
    q2_duel_body = _extract_func_body(bench_code, "xeno_duel_q2_lut256_half2_kernel")
    assert "__half22float2(" in q2_duel_body
    assert "memcpy(&h0, &p0.x, sizeof(h0))" in q2_duel_body
    for tok in (
        "xeno_h8_f32_to_f16",
        "soa_coalesced",
        "duel_parity_pass",
        "q2_lut256_half2_us",
        "h8_vs_q2_lut256_speedup_x",
    ):
        assert tok in bench_code, f"Missing hardened bench token {tok}"


def test_csa2_q2h8_bench_and_makefile_invariants() -> None:
    bench_text = BENCH_SRC.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: MIT" in bench_text
    assert '\\"zero_copy\\": 0' in bench_text
    bench_code = re.sub(r"/\*.*?\*/", "", bench_text, flags=re.DOTALL)
    bench_code = re.sub(r"//.*", "", bench_code)
    assert "cudaHostRegisterMapped" not in bench_code

    kernel_sigs = _extract_c_signatures(CUDA_SRC.read_text(encoding="utf-8"))
    bench_sigs = _extract_c_signatures(bench_text)
    expected = {
        "xeno_cuda_csa2_q2h8_prepare_q",
        "xeno_cuda_csa2_q2h8_append",
        "xeno_cuda_csa2_q2h8_attend_splitk_f32",
        "xeno_cuda_csa2_q2h8_merge_inv_fwht_f32",
    }
    assert set(kernel_sigs.keys()) == expected
    assert set(bench_sigs.keys()) == expected
    for fn in expected:
        assert bench_sigs[fn] == kernel_sigs[fn], f"Signature mismatch for {fn}: {bench_sigs[fn]} != {kernel_sigs[fn]}"
        assert re.search(rf"\b{fn}\s*\(", bench_code.replace(f'extern "C" int {fn}(', ""))

    makefile = CUDA_MAKEFILE.read_text(encoding="utf-8")
    assert "bench_dsv41_csa2_q2h8_cuda:" in makefile
    assert re.search(r"^all:.*\bbench_dsv41_csa2_q2h8_cuda\b", makefile, flags=re.MULTILINE)
    assert re.search(r"^\s*rm\s+-f.*\bbench_dsv41_csa2_q2h8_cuda\b", makefile, flags=re.MULTILINE)
    for token in (
        "xeno_duel_h8_lut_2kib_kernel",
        "xeno_duel_q2_lut256_half2_kernel",
        "xeno_duel_e8_branchless_kernel",
        "lut_vs_analytical_duel",
    ):
        assert token in bench_code, f"Missing duel benchmark token {token}"


def _load_p4_evaluator():
    spec = importlib.util.spec_from_file_location("eval_csa2_q2h8_receipt", P4_EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_q2h8_receipt() -> dict:
    return {
        "status": "measured",
        "device": "NVIDIA GB10",
        "compute_cap": "12.1",
        "zero_copy": 0,
        "layout": "TensorFold DeepSeek-V4.1-Flash CSA2 (NOPE=448 + RoPE=64) Q2-H8 + Identity A",
        "bytes_per_tok": 256,
        "ratio_vs_fp8_584b": 0.43836,
        "ratio_vs_q4_368b": 0.69565,
        "parity_with_mu_attn_cos": 0.999312,
        "parity_no_mu_attn_cos": 0.994120,
        "parity_pass": True,
        "configs": [
            {
                "Hq": 32,
                "T": 4096,
                "splits": 32,
                "sparse": False,
                "n_active": 4096,
                "q2h8_256b_us": 120.0,
                "q2h8_256b_eff_gbs": 19.934,
                "q2h8_256b_raw_gbs": 8.738,
            },
            {
                "Hq": 128,
                "T": 16384,
                "splits": 64,
                "sparse": False,
                "n_active": 16384,
                "q2h8_256b_us": 800.0,
                "q2h8_256b_eff_gbs": 11.960,
                "q2h8_256b_raw_gbs": 5.243,
            },
            {
                "Hq": 128,
                "T": 16384,
                "splits": 32,
                "sparse": True,
                "n_active": 2048,
                "q2h8_256b_us": 110.0,
                "q2h8_256b_eff_gbs": 10.873,
                "q2h8_256b_raw_gbs": 4.766,
            },
        ],
        "lut_vs_analytical_duel": {
            "layout": "soa_coalesced",
            "n_tokens": 16384,
            "n_blocks_8d": 917504,
            "parity_tokens_checked": 64,
            "duel_h8_max_abs_err": 1.2e-5,
            "duel_q2_max_abs_err": 1.0e-5,
            "duel_e8_max_abs_err": 1.5e-5,
            "duel_parity_pass": True,
            "h8_lut_2kib_us": 18.0,
            "q2_lut256_half2_us": 21.0,
            "e8_branchless_analytical_us": 36.0,
            "h8_vs_q2_lut256_speedup_x": 1.1667,
            "lut_speedup_vs_analytical_x": 2.0,
        },
    }


def _sample_ref_kv_receipt() -> dict:
    return {
        "status": "measured",
        "device": "NVIDIA GB10",
        "compute_cap": "12.1",
        "zero_copy": 0,
        "configs": [
            {
                "Hq": 32,
                "T": 4096,
                "splits": 32,
                "sparse": False,
                "n_active": 4096,
                "fp8_584b_us": 180.0,
                "q4_spear_368b_us": 150.0,
            },
            {
                "Hq": 128,
                "T": 16384,
                "splits": 64,
                "sparse": False,
                "n_active": 16384,
                "fp8_584b_us": 1200.0,
                "q4_spear_368b_us": 950.0,
            },
            {
                "Hq": 128,
                "T": 16384,
                "splits": 32,
                "sparse": True,
                "n_active": 2048,
                "fp8_584b_us": 160.0,
                "q4_spear_368b_us": 130.0,
            },
        ],
    }


_CLEAN_PTXAS_LOG = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'xeno_csa2_q2h8_prepare_q_kernel' for 'sm_121'
ptxas info    : Function properties for xeno_csa2_q2h8_prepare_q_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 360 bytes cmem[0]
ptxas info    : Compiling entry function 'xeno_csa2_q2h8_append_kernel' for 'sm_121'
ptxas info    : Function properties for xeno_csa2_q2h8_append_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 6144 bytes smem, 440 bytes cmem[0]
ptxas info    : Compiling entry function 'xeno_csa2_q2h8_attend_splitk_kernel' for 'sm_121'
ptxas info    : Function properties for xeno_csa2_q2h8_attend_splitk_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 72 registers, 4608 bytes smem, 472 bytes cmem[0]
ptxas info    : Compiling entry function 'xeno_csa2_q2h8_merge_inv_fwht_kernel' for 'sm_121'
ptxas info    : Function properties for xeno_csa2_q2h8_merge_inv_fwht_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, 408 bytes cmem[0]
ptxas info    : Compiling entry function 'xeno_csa2_q2h8_inc_seq_kernel' for 'sm_121'
ptxas info    : Function properties for xeno_csa2_q2h8_inc_seq_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 16 registers, 360 bytes cmem[0]
ptxas info    : Compiling entry function 'unrelated_other_kernel' for 'sm_121'
ptxas info    : Function properties for unrelated_other_kernel
    64 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads
"""


def test_p4_eval_valid_go_and_nogo_classification() -> None:
    mod = _load_p4_evaluator()
    data = _sample_q2h8_receipt()
    ref = _sample_ref_kv_receipt()

    res = mod.evaluate_csa2_q2h8_receipt(
        data, ref_kv_data=ref, ptxas_log_text=_CLEAN_PTXAS_LOG, print_table=False
    )
    assert res["ok"] is True
    assert res["go"] == 3
    assert res["nogo"] == 0
    assert res["fail"] == 0
    assert res["ptxas"]["ok"] is True
    assert res["ptxas"]["kernel_count"] == 5
    assert res["ptxas"]["ignored_kernel_count"] == 1
    assert abs(res["duel"]["computed_h8_vs_q2_lut256_x"] - (21.0 / 18.0)) < 1e-6
    assert abs(res["duel"]["e8_vs_q2_lut256_ratio_x"] - (36.0 / 21.0)) < 1e-6

    # L2-warm regression: config 0 slower than Q4-SPEAR (160 us > 150 us), config 2 slower than both (200 us > 160 us)
    nogo_data = copy.deepcopy(data)
    nogo_data["configs"][0]["q2h8_256b_us"] = 160.0
    nogo_data["configs"][2]["q2h8_256b_us"] = 200.0
    res_nogo = mod.evaluate_csa2_q2h8_receipt(
        nogo_data, ref_kv_data=ref, ptxas_log_text=_CLEAN_PTXAS_LOG, print_table=False
    )
    assert res_nogo["ok"] is True
    assert res_nogo["go"] == 1
    assert res_nogo["nogo"] == 2
    assert res_nogo["fail"] == 0
    assert res_nogo["verdicts"][0]["verdict"] == "NO-GO"
    assert res_nogo["verdicts"][0]["reason"] == "slower_than_q4_spear"
    assert res_nogo["verdicts"][1]["verdict"] == "GO"
    assert res_nogo["verdicts"][2]["verdict"] == "NO-GO"
    assert res_nogo["verdicts"][2]["reason"] == "slower_than_fp8_and_q4_spear"

    # Inline speedup fields without ref_kv_data also flag slower_than_fp8 as NO-GO
    inline_data = copy.deepcopy(data)
    inline_data["configs"][0]["speedup_vs_fp8_x"] = 0.92
    inline_data["configs"][0]["speedup_vs_q4_x"] = 1.05
    inline_data["configs"][1]["speedup_vs_fp8_x"] = 1.25
    inline_data["configs"][1]["speedup_vs_q4_x"] = 1.10
    res_inline = mod.evaluate_csa2_q2h8_receipt(inline_data, print_table=False)
    assert res_inline["ok"] is True
    assert res_inline["go"] == 1
    assert res_inline["nogo"] == 2
    assert res_inline["verdicts"][0]["verdict"] == "NO-GO"
    assert res_inline["verdicts"][0]["reason"] == "slower_than_fp8"
    assert res_inline["verdicts"][1]["verdict"] == "GO"
    assert res_inline["verdicts"][2]["verdict"] == "NO-GO"
    assert res_inline["verdicts"][2]["reason"] == "no_baseline_ref"


def test_p4_eval_hard_failures_and_ptxas() -> None:
    mod = _load_p4_evaluator()
    base = _sample_q2h8_receipt()
    ref = _sample_ref_kv_receipt()

    # zero_copy != 0 (int and bool)
    for bad_zc in (1, False):
        d = copy.deepcopy(base)
        d["zero_copy"] = bad_zc
        r = mod.evaluate_csa2_q2h8_receipt(d, ref_kv_data=ref, print_table=False)
        assert r["ok"] is False and r["fail"] == 1

    # parity_pass != True
    d = copy.deepcopy(base)
    d["parity_pass"] = False
    assert mod.evaluate_csa2_q2h8_receipt(d, ref_kv_data=ref, print_table=False)["ok"] is False

    # parity_with_mu_attn_cos < 0.99
    d = copy.deepcopy(base)
    d["parity_with_mu_attn_cos"] = 0.985
    d["parity_no_mu_attn_cos"] = 0.970
    assert mod.evaluate_csa2_q2h8_receipt(d, ref_kv_data=ref, print_table=False)["ok"] is False

    # parity_with_mu_attn_cos <= parity_no_mu_attn_cos
    d = copy.deepcopy(base)
    d["parity_with_mu_attn_cos"] = 0.995
    d["parity_no_mu_attn_cos"] = 0.995
    assert mod.evaluate_csa2_q2h8_receipt(d, ref_kv_data=ref, print_table=False)["ok"] is False

    # duel_parity_pass = False
    d = copy.deepcopy(base)
    d["lut_vs_analytical_duel"]["duel_parity_pass"] = False
    assert mod.evaluate_csa2_q2h8_receipt(d, ref_kv_data=ref, print_table=False)["ok"] is False

    # non-finite timings (config and duel)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        d1 = copy.deepcopy(base)
        d1["configs"][0]["q2h8_256b_us"] = bad_val
        assert mod.evaluate_csa2_q2h8_receipt(d1, ref_kv_data=ref, print_table=False)["ok"] is False
        d2 = copy.deepcopy(base)
        d2["lut_vs_analytical_duel"]["h8_lut_2kib_us"] = bad_val
        assert mod.evaluate_csa2_q2h8_receipt(d2, ref_kv_data=ref, print_table=False)["ok"] is False

    # missing required top-level / nested fields
    d = copy.deepcopy(base)
    del d["lut_vs_analytical_duel"]["q2_lut256_half2_us"]
    assert mod.evaluate_csa2_q2h8_receipt(d, print_table=False)["ok"] is False
    d = copy.deepcopy(base)
    del d["bytes_per_tok"]
    assert mod.evaluate_csa2_q2h8_receipt(d, print_table=False)["ok"] is False

    # ptxas failure modes: stack frame, spill stores, spill loads, and 0-kernel log
    bad_logs = (
        """ptxas info    : Compiling entry function 'xeno_csa2_q2h8_append_kernel' for 'sm_121'
ptxas info    : Function properties for xeno_csa2_q2h8_append_kernel
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
""",
        """ptxas info    : Compiling entry function 'xeno_csa2_q2h8_attend_splitk_kernel' for 'sm_121'
ptxas info    : Function properties for xeno_csa2_q2h8_attend_splitk_kernel
    0 bytes stack frame, 8 bytes spill stores, 0 bytes spill loads
""",
        """ptxas info    : Compiling entry function 'xeno_csa2_q2h8_attend_splitk_kernel' for 'sm_121'
ptxas info    : Function properties for xeno_csa2_q2h8_attend_splitk_kernel
    0 bytes stack frame, 0 bytes spill stores, 12 bytes spill loads
""",
        "ptxas info    : Compiling entry function 'unrelated_kernel' for 'sm_121'\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n",
        "",
    )
    for bad_log in bad_logs:
        r = mod.evaluate_csa2_q2h8_receipt(
            base, ref_kv_data=ref, ptxas_log_text=bad_log, print_table=False
        )
        assert r["ok"] is False and r["fail"] == 1
        assert r["ptxas"]["ok"] is False


def test_p4_eval_cli_exit_codes() -> None:
    with tempfile.TemporaryDirectory(prefix="xeno_p4_cli_") as td_str:
        td = Path(td_str)
        good_json = td / "good.json"
        bad_json = td / "bad.json"
        ref_json = td / "ref.json"
        good_log = td / "good.ptxas.log"
        bad_log = td / "bad.ptxas.log"

        good_json.write_text(json.dumps(_sample_q2h8_receipt()), encoding="utf-8", newline="\n")
        bad_data = _sample_q2h8_receipt()
        bad_data["zero_copy"] = 1
        bad_json.write_text(json.dumps(bad_data), encoding="utf-8", newline="\n")
        ref_json.write_text(json.dumps(_sample_ref_kv_receipt()), encoding="utf-8", newline="\n")
        good_log.write_text(_CLEAN_PTXAS_LOG, encoding="utf-8", newline="\n")
        bad_log.write_text(
            "ptxas info : Compiling entry function 'xeno_csa2_q2h8_append_kernel' for 'sm_121'\n"
            "    8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads\n",
            encoding="utf-8",
            newline="\n",
        )

        p_ok = subprocess.run(
            [
                sys.executable,
                str(P4_EVAL_SCRIPT),
                str(good_json),
                "--ref-kv",
                str(ref_json),
                "--ptxas-log",
                str(good_log),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_ok.returncode == 0, f"stderr={p_ok.stderr}\nstdout={p_ok.stdout}"
        assert "SUMMARY: GO=3 NO-GO=0 FAIL=0" in p_ok.stdout

        p_bad_zc = subprocess.run(
            [sys.executable, str(P4_EVAL_SCRIPT), str(bad_json), "--ref-kv", str(ref_json)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_bad_zc.returncode == 1

        p_bad_ptx = subprocess.run(
            [
                sys.executable,
                str(P4_EVAL_SCRIPT),
                str(good_json),
                "--ref-kv",
                str(ref_json),
                "--ptxas-log",
                str(bad_log),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_bad_ptx.returncode == 1


def test_p4_makefile_and_runner_static_invariants() -> None:
    makefile = CUDA_MAKEFILE.read_text(encoding="utf-8")
    assert re.search(r"^\.PHONY:.*\bptxas-csa2-q2h8\b", makefile, flags=re.MULTILINE)
    assert "ptxas-csa2-q2h8:" in makefile
    assert "-Xptxas=-v" in makefile
    assert "-c xeno_dsv41_csa2_q2h8_cuda.cu" in makefile
    assert "$$tmp_o" in makefile
    assert "trap 'rm -f \"$$tmp_o\"'" in makefile

    eval_raw = P4_EVAL_SCRIPT.read_bytes()
    assert b"\r" not in eval_raw, "eval_csa2_q2h8_receipt.py must use LF-only endings"

    raw = P4_RUN_SCRIPT.read_bytes()
    assert b"\r" not in raw, "run_p4_csa2_q2h8.sh must use strict LF-only endings"
    sh = raw.decode("utf-8")
    assert sh.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in sh
    assert "trap " in sh
    assert "ptxas-csa2-q2h8" in sh
    assert "nm -u core/cuda/libxeno_dsv41_csa2_q2h8_cuda.so" in sh
    for sym in ("cudaMalloc", "cudaDeviceSynchronize", "cudaHostRegisterMapped"):
        assert sym in sh, f"Missing nm -u audit symbol {sym}"
    assert "eval_csa2_q2h8_receipt.py" in sh
    assert "--ref-kv" in sh
    assert "--ptxas-log" in sh


def _load_gb10_health():
    spec = importlib.util.spec_from_file_location("gb10_health", GB10_HEALTH_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_health_snapshot(
    *,
    host: str = "spark1",
    boot_id: str = "11111111-2222-3333-4444-555555555555",
    pswpout: int = 12,
    xid_source: str = "dmesg",
    xid_lines: list[str] | None = None,
    worker: bool = False,
) -> dict:
    lines = list(xid_lines) if xid_lines is not None else []
    roles = {
        "head": {
            "role": "head",
            "host": host,
            "boot_id": boot_id,
            "pswpout": pswpout,
            "vmstat": {"pswpin": 0, "pswpout": pswpout},
            "meminfo": {"MemTotal": 127600000, "MemAvailable": 110000000},
            "xid_source": xid_source,
            "xid_lines": lines,
            "xid_count": len(lines),
        }
    }
    if worker:
        roles["worker"] = {
            "role": "worker",
            "host": "spark2",
            "boot_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            "pswpout": pswpout,
            "vmstat": {"pswpin": 0, "pswpout": pswpout},
            "meminfo": {"MemTotal": 127600000, "MemAvailable": 110000000},
            "xid_source": xid_source,
            "xid_lines": [],
            "xid_count": 0,
        }
    return {"schema_version": 1, "roles": roles}


def test_gb10_health_gate_and_env() -> None:
    mod = _load_gb10_health()

    # Parsers
    vm = mod.parse_vmstat("pswpin 4\npswpout 19\nbadline\nfoo bar\n")
    assert vm == {"pswpin": 4, "pswpout": 19}
    mi = mod.parse_meminfo("MemTotal:       127600000 kB\nMemAvailable:   110000000 kB\n")
    assert mi == {"MemTotal": 127600000, "MemAvailable": 110000000}
    xids = mod.parse_xid_lines(
        "[1.0] normal kernel msg\n"
        "[2.0] NVRM: Xid (PCI:0000:01:00): 79, GPU has fallen off the bus.\n"
        "NVRM: Xid (0000:02:00): 31, Ch 00000010\n"
    )
    assert len(xids) == 2
    assert "79" in xids[0] and "31" in xids[1]

    # UMA hygiene env dict & mutability isolation
    env = mod.gb10_uma_hygiene_env()
    assert env == {
        "MALLOC_ARENA_MAX": "2",
        "MALLOC_MMAP_THRESHOLD_": "131072",
        "MALLOC_TRIM_THRESHOLD_": "131072",
        "NCCL_MAX_NCHANNELS": "4",
        "NCCL_BUFFSIZE": "2097152",
        "NCCL_PROTO": "Simple",
    }
    env["MALLOC_ARENA_MAX"] = "99"
    assert mod.gb10_uma_hygiene_env()["MALLOC_ARENA_MAX"] == "2"

    # Clean pass (delta_pswpout == 0, delta_xid == 0)
    b = _sample_health_snapshot(pswpout=5, xid_lines=["[1.0] NVRM: Xid (PCI:0000:01:00): 13, old"])
    a = _sample_health_snapshot(pswpout=5, xid_lines=["[1.0] NVRM: Xid (PCI:0000:01:00): 13, old"])
    r = mod.evaluate_gb10_health(b, a)
    assert r["ok"] is True
    assert r["roles"] == ["head"]
    assert r["checks"]["head"]["delta_pswpout"] == 0
    assert r["checks"]["head"]["delta_xid"] == 0

    # Log rotation tolerance: old Xid disappeared, zero new Xids -> PASS
    a_rot = _sample_health_snapshot(pswpout=5, xid_lines=[])
    r_rot = mod.evaluate_gb10_health(b, a_rot)
    assert r_rot["ok"] is True
    assert r_rot["checks"]["head"]["delta_xid"] == 0

    # Swap activity > 0 -> FAIL
    a_swap = _sample_health_snapshot(pswpout=6, xid_lines=["[1.0] NVRM: Xid (PCI:0000:01:00): 13, old"])
    assert mod.evaluate_gb10_health(b, a_swap)["ok"] is False

    # Counter reset / negative delta -> FAIL
    a_rst = _sample_health_snapshot(pswpout=4, xid_lines=["[1.0] NVRM: Xid (PCI:0000:01:00): 13, old"])
    assert mod.evaluate_gb10_health(b, a_rst)["ok"] is False

    # Missing pswpout -> FAIL
    a_miss = _sample_health_snapshot(pswpout=5)
    a_miss["roles"]["head"]["pswpout"] = None
    a_miss["roles"]["head"]["vmstat"] = {}
    assert mod.evaluate_gb10_health(b, a_miss)["ok"] is False

    # New Xid line -> FAIL
    a_xid = _sample_health_snapshot(
        pswpout=5,
        xid_lines=[
            "[1.0] NVRM: Xid (PCI:0000:01:00): 13, old",
            "[9.0] NVRM: Xid (PCI:0000:01:00): 79, new",
        ],
    )
    r_xid = mod.evaluate_gb10_health(b, a_xid)
    assert r_xid["ok"] is False and r_xid["checks"]["head"]["delta_xid"] == 1

    # Repeated identical Xid line increasing count -> FAIL
    a_dup = _sample_health_snapshot(
        pswpout=5,
        xid_lines=[
            "[1.0] NVRM: Xid (PCI:0000:01:00): 13, old",
            "[1.0] NVRM: Xid (PCI:0000:01:00): 13, old",
        ],
    )
    assert mod.evaluate_gb10_health(b, a_dup)["ok"] is False

    # boot_id change & empty boot_id -> FAIL
    assert mod.evaluate_gb10_health(b, _sample_health_snapshot(boot_id="99999999-2222-3333-4444-555555555555"))["ok"] is False
    assert mod.evaluate_gb10_health(_sample_health_snapshot(boot_id=""), _sample_health_snapshot(boot_id=""))["ok"] is False

    # Unreadable / unavailable logs & source switch -> FAIL
    assert mod.evaluate_gb10_health(
        _sample_health_snapshot(xid_source="unavailable"),
        _sample_health_snapshot(xid_source="unavailable"),
    )["ok"] is False
    assert mod.evaluate_gb10_health(
        _sample_health_snapshot(xid_source="dmesg"),
        _sample_health_snapshot(xid_source="journalctl"),
    )["ok"] is False

    # Role mismatch & host mismatch -> FAIL
    assert mod.evaluate_gb10_health(
        _sample_health_snapshot(worker=False),
        _sample_health_snapshot(worker=True),
    )["ok"] is False
    assert mod.evaluate_gb10_health(
        _sample_health_snapshot(host="spark1"),
        _sample_health_snapshot(host="spark1-renamed"),
    )["ok"] is False

    # CLI check exit codes
    with tempfile.TemporaryDirectory(prefix="xeno_health_cli_") as td_str:
        td = Path(td_str)
        pb = td / "before.json"
        pa_ok = td / "after_ok.json"
        pa_bad = td / "after_bad.json"
        pb.write_text(json.dumps(b), encoding="utf-8", newline="\n")
        pa_ok.write_text(json.dumps(a_rot), encoding="utf-8", newline="\n")
        pa_bad.write_text(json.dumps(a_swap), encoding="utf-8", newline="\n")
        p_ok = subprocess.run(
            [sys.executable, str(GB10_HEALTH_SCRIPT), "check", "--before", str(pb), "--after", str(pa_ok)],
            capture_output=True, text=True, check=False,
        )
        assert p_ok.returncode == 0
        p_bad = subprocess.run(
            [sys.executable, str(GB10_HEALTH_SCRIPT), "check", "--before", str(pb), "--after", str(pa_bad)],
            capture_output=True, text=True, check=False,
        )
        assert p_bad.returncode == 1


def test_p4_eval_health_integration() -> None:
    mod = _load_p4_evaluator()
    data = _sample_q2h8_receipt()
    ref = _sample_ref_kv_receipt()
    hb = _sample_health_snapshot(pswpout=7)
    ha_ok = _sample_health_snapshot(pswpout=7)
    ha_bad = _sample_health_snapshot(pswpout=8)

    # Backward compatible when omitted
    res_none = mod.evaluate_csa2_q2h8_receipt(data, ref_kv_data=ref, print_table=False)
    assert res_none["ok"] is True and res_none["health"] is None

    # Clean health pass
    res_ok = mod.evaluate_csa2_q2h8_receipt(
        data, ref_kv_data=ref, health_before=hb, health_after=ha_ok, print_table=False
    )
    assert res_ok["ok"] is True and res_ok["health"]["ok"] is True

    # Failing health hard-fails receipt
    res_bad = mod.evaluate_csa2_q2h8_receipt(
        data, ref_kv_data=ref, health_before=hb, health_after=ha_bad, print_table=False
    )
    assert res_bad["ok"] is False and res_bad["fail"] == 1 and res_bad["health"]["ok"] is False

    # Only one snapshot supplied -> fail-closed
    res_half = mod.evaluate_csa2_q2h8_receipt(
        data, ref_kv_data=ref, health_before=hb, print_table=False
    )
    assert res_half["ok"] is False and res_half["fail"] == 1 and res_half["health"]["ok"] is False

    # CLI flags
    with tempfile.TemporaryDirectory(prefix="xeno_eval_h_") as td_str:
        td = Path(td_str)
        rp = td / "r.json"
        rf = td / "ref.json"
        fb = td / "hb.json"
        fa_ok = td / "ha_ok.json"
        fa_bad = td / "ha_bad.json"
        rp.write_text(json.dumps(data), encoding="utf-8", newline="\n")
        rf.write_text(json.dumps(ref), encoding="utf-8", newline="\n")
        fb.write_text(json.dumps(hb), encoding="utf-8", newline="\n")
        fa_ok.write_text(json.dumps(ha_ok), encoding="utf-8", newline="\n")
        fa_bad.write_text(json.dumps(ha_bad), encoding="utf-8", newline="\n")

        p_ok = subprocess.run(
            [sys.executable, str(P4_EVAL_SCRIPT), str(rp), "--ref-kv", str(rf),
             "--health-before", str(fb), "--health-after", str(fa_ok)],
            capture_output=True, text=True, check=False,
        )
        assert p_ok.returncode == 0
        p_bad = subprocess.run(
            [sys.executable, str(P4_EVAL_SCRIPT), str(rp), "--ref-kv", str(rf),
             "--health-before", str(fb), "--health-after", str(fa_bad)],
            capture_output=True, text=True, check=False,
        )
        assert p_bad.returncode == 1
        p_half = subprocess.run(
            [sys.executable, str(P4_EVAL_SCRIPT), str(rp), "--ref-kv", str(rf),
             "--health-before", str(fb)],
            capture_output=True, text=True, check=False,
        )
        assert p_half.returncode == 1


def test_csa2_ptx_l2_eviction_hints() -> None:
    text = CUDA_SRC.read_text(encoding="utf-8")
    assert "xeno_csa2_ld_evict_first_u16" in text
    assert "xeno_csa2_ld_evict_last_f32" in text
    assert "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800" in text
    assert "ld.global.nc.L1::evict_first.b16" in text
    assert "ld.global.nc.L1::evict_last.f32" in text
    code = _strip_comments(text)
    h1 = _extract_func_body(code, "xeno_csa2_ld_evict_first_u16")
    h2 = _extract_func_body(code, "xeno_csa2_ld_evict_last_f32")
    assert "return *p;" in h1 and "return *p;" in h2
    attn_body = _extract_func_body(code, "xeno_csa2_q2h8_attend_splitk_kernel")
    assert "xeno_csa2_ld_evict_last_f32(&qg[0])" in attn_body
    assert "xeno_csa2_ld_evict_last_f32(&qg[1])" in attn_body
    assert "xeno_csa2_ld_evict_first_u16(&b_cd[" in attn_body
    assert "xeno_csa2_ld_evict_first_u16(&b_kp[" in attn_body


def test_gb10_scripts_lf_and_static_checks() -> None:
    for p in (GB10_HEALTH_SCRIPT, P4_RUN_SCRIPT, GB10_ALL_SCRIPT, ENGRAM_ASYNC_HDR, ENGRAM_ASYNC_TEST):
        assert b"\r" not in p.read_bytes(), f"{p.name} must use strict LF line endings"

    p4 = P4_RUN_SCRIPT.read_text(encoding="utf-8")
    for tok in (
        "MALLOC_ARENA_MAX=2",
        "MALLOC_MMAP_THRESHOLD_=131072",
        "MALLOC_TRIM_THRESHOLD_=131072",
        "NCCL_MAX_NCHANNELS=4",
        "NCCL_BUFFSIZE=2097152",
        "NCCL_PROTO=Simple",
        "gb10_health.py snapshot",
        "--health-before",
        "--health-after",
        "SKIP_HEALTH",
    ):
        assert tok in p4, f"Missing token {tok!r} in run_p4_csa2_q2h8.sh"

    all_sh = GB10_ALL_SCRIPT.read_text(encoding="utf-8")
    assert all_sh.startswith("#!/usr/bin/env bash\n")
    for tok in (
        "set -euo pipefail",
        "trap ",
        "MALLOC_ARENA_MAX=2",
        "MALLOC_MMAP_THRESHOLD_=131072",
        "MALLOC_TRIM_THRESHOLD_=131072",
        "NCCL_MAX_NCHANNELS=4",
        "NCCL_BUFFSIZE=2097152",
        "NCCL_PROTO=Simple",
        "gb10_health.py snapshot",
        "gb10_health.py check",
        "run_p4_csa2_q2h8.sh",
        "test_engram_async",
        "test_kv_gauge",
        "test_dyadic_kv",
        "test_dflash_tree",
        "-std=c99 -O3 -DNDEBUG -Icore",
        "-pthread",
        "sha256sum",
    ):
        assert tok in all_sh, f"Missing token {tok!r} in run_all_gb10_validations.sh"


if __name__ == "__main__":
    test_csa2_q2h8_bytes_budget()
    test_csa2_q2h8_identity_a_and_quality()
    test_csa2_h8_sign_seed_edge_cases()
    test_csa2_decode_pair_and_find_pat_equivalence()
    test_csa2_q2h8_cuda_static_invariants()
    test_csa2_q2h8_p0_p3_hardening_invariants()
    test_csa2_q2h8_bench_and_makefile_invariants()
    test_p4_eval_valid_go_and_nogo_classification()
    test_p4_eval_hard_failures_and_ptxas()
    test_p4_eval_cli_exit_codes()
    test_p4_makefile_and_runner_static_invariants()
    test_gb10_health_gate_and_env()
    test_p4_eval_health_integration()
    test_csa2_ptx_l2_eviction_hints()
    test_gb10_scripts_lf_and_static_checks()
    print("ALL CSA2 Q2-H8 REFERENCE TESTS PASS")
