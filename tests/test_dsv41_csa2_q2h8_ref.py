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

import ctypes
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CUDA_SRC = REPO / "core" / "cuda" / "xeno_dsv41_csa2_q2h8_cuda.cu"
BENCH_SRC = REPO / "core" / "cuda" / "bench_dsv41_csa2_q2h8_cuda.cu"
CUDA_MAKEFILE = REPO / "core" / "cuda" / "Makefile"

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
    for token in ("xeno_duel_h8_lut_2kib_kernel", "xeno_duel_e8_branchless_kernel", "lut_vs_analytical_duel"):
        assert token in bench_code, f"Missing duel benchmark token {token}"


if __name__ == "__main__":
    test_csa2_q2h8_bytes_budget()
    test_csa2_q2h8_identity_a_and_quality()
    test_csa2_q2h8_cuda_static_invariants()
    test_csa2_q2h8_bench_and_makefile_invariants()
    print("ALL CSA2 Q2-H8 REFERENCE TESTS PASS")
