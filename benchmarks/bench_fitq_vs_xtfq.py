"""Compare XENO FITQ AVX2 direct-INT8 (t2..t6) vs XTFQ scalar-Q4 (tfq.py) vs xeno_int8_gemv.

Uses locally cached Qwen/Qwen2.5-0.5B-Instruct (model.layers.0.mlp.down_proj [896, 4864])
for real-weight XTFQ and INT8 GEMV measurements, and exact-format FITQ bitstreams of the
same [896, 4864] shape for FITQ decode/fused-INT8 throughput (since no GPU Viterbi FITQ
encoder is run on this CPU-only machine).
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "xeno_py"))

from xeno_py import tfq  # noqa: E402


def _load_real_weight() -> tuple[np.ndarray, str]:
    hub = Path(os.environ.get("USERPROFILE", "")) / ".cache" / "huggingface" / "hub"
    snaps = sorted((hub / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots").glob("*"))
    if snaps:
        sf = snaps[-1] / "model.safetensors"
        if sf.is_file():
            try:
                from safetensors import safe_open
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    w = f.get_tensor("model.layers.0.mlp.down_proj.weight")
                    w_f32 = w.float().numpy()
                    # Convert to BF16 uint16 (RNE)
                    u32 = np.ascontiguousarray(w_f32, dtype=np.float32).view(np.uint32)
                    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
                    bf16_u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
                    return bf16_u16, "Qwen2.5-0.5B layers.0.mlp.down_proj [896, 4864]"
            except Exception as exc:
                print(f"[warn] safetensors read failed ({exc}), using synthetic N(0, 0.02)")
    rng = np.random.default_rng(42)
    w_f32 = (rng.standard_normal((896, 4864)) * 0.02).astype(np.float32)
    bf16_u16 = (w_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    return bf16_u16, "synthetic N(0, 0.02) [896, 4864]"


def main() -> int:
    w_u16, label = _load_real_weight()
    rows, cols = w_u16.shape
    n_weights = rows * cols
    print(f"Weight matrix: {label} ({n_weights:,} weights, {w_u16.nbytes / 1048576:.2f} MiB BF16)")

    # 1. XTFQ (FWHT scalar-Q4 Tier-1 + lossless v7 XOR Tier-2)
    t0 = time.perf_counter()
    blob = tfq.encode_tfq(w_u16, seed=42)
    t_enc = time.perf_counter() - t0

    best_t1 = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        w_t1 = tfq.decode_tfq_tier1(blob)
        dt = time.perf_counter() - t0
        if dt < best_t1:
            best_t1 = dt

    best_ex = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        w_ex = tfq.decode_tfq_exact(blob)
        dt = time.perf_counter() - t0
        if dt < best_ex:
            best_ex = dt

    assert np.array_equal(w_ex, w_u16), "XTFQ exact round-trip failed!"
    w_f32 = (w_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    rmse_t1 = float(np.sqrt(np.mean((w_t1 - w_f32) ** 2)))
    print(
        f"XTFQ Q4-scalar+v7: total={len(blob) / 1048576:.2f} MiB ({100.0 * len(blob) / w_u16.nbytes:.2f}% of BF16, "
        f"{len(blob) * 8 / n_weights:.2f} bpw) | enc={t_enc * 1e3:.1f} ms | "
        f"tier1_dec={best_t1 * 1e3:.2f} ms ({best_t1 * 1e9 / n_weights:.2f} ns/w) | "
        f"exact_dec={best_ex * 1e3:.2f} ms ({best_ex * 1e9 / n_weights:.2f} ns/w) | "
        f"tier1_rmse={rmse_t1:.6f} | exact=memcmp0"
    )

    # 2. FITQ AVX2 decode + direct-INT8 fused GEMV (same [896, 4864] shape)
    fitq_lib = ctypes.CDLL(str(HERE / "xeno_fitq.dll"))
    PU32 = ctypes.POINTER(ctypes.c_uint32)
    PU16 = ctypes.POINTER(ctypes.c_uint16)
    PU8 = ctypes.POINTER(ctypes.c_uint8)
    PF = ctypes.POINTER(ctypes.c_float)
    fitq_lib.xeno_fitq_decode_tiles_avx2.argtypes = [ctypes.c_char_p, PU32, ctypes.c_int, PU8]
    fitq_lib.xeno_fitq_decode_tiles_avx2.restype = ctypes.c_int
    fitq_lib.xeno_fitq_linear_avx2.argtypes = [
        ctypes.c_char_p, PU32, ctypes.c_float, PU16, PF,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, PF,
    ]
    fitq_lib.xeno_fitq_linear_avx2.restype = ctypes.c_int

    rng = np.random.default_rng(99)
    n_tiles = (rows // 16) * (cols // 16)
    s_row = np.full(rows, 0x3555, dtype=np.uint16)
    x = rng.standard_normal((1, cols)).astype(np.float32)
    y = np.empty((1, rows), dtype=np.float32)
    out_q = np.empty((n_tiles * 256,), dtype=np.uint8)

    print("\nFITQ AVX2 direct tile decode & fused INT8 GEMV (same [896, 4864] shape, M=1):")
    print(f"  {'code':<5} {'bpw':>4} {'MiB':>6} {'dec ms':>8} {'dec ns/w':>9} {'vs XTFQ-T1':>11} {'gemv ms':>9}")
    w_words_map = {"t2": 16, "t2p5": 20, "t3": 24, "t3p5": 28, "t4": 32, "t5": 40, "t6": 48}
    units_map = {
        "t2": 0.018788, "t2p5": 0.020539, "t3": 0.020900,
        "t3p5": 0.145465, "t4": 0.120199, "t5": 0.033017, "t6": 0.036778,
    }
    for code, W in w_words_map.items():
        streams = rng.integers(0, 0xFFFFFFFF, size=n_tiles * W, dtype=np.uint32)
        cb = code.encode("ascii")
        best_d = 1e9
        for _ in range(10):
            t0 = time.perf_counter()
            rc = fitq_lib.xeno_fitq_decode_tiles_avx2(
                cb, streams.ctypes.data_as(PU32), n_tiles, out_q.ctypes.data_as(PU8)
            )
            dt = time.perf_counter() - t0
            assert rc == 0
            if dt < best_d:
                best_d = dt
        best_g = 1e9
        for _ in range(10):
            t0 = time.perf_counter()
            rc = fitq_lib.xeno_fitq_linear_avx2(
                cb, streams.ctypes.data_as(PU32), ctypes.c_float(units_map[code]),
                s_row.ctypes.data_as(PU16), x.ctypes.data_as(PF), 1, cols, rows,
                y.ctypes.data_as(PF),
            )
            dt = time.perf_counter() - t0
            assert rc == 0
            if dt < best_g:
                best_g = dt
        dec_ns = best_d * 1e9 / n_weights
        print(
            f"  {code:<5} {W * 32 / 256:>4.1f} {streams.nbytes / 1048576:>6.2f} "
            f"{best_d * 1e3:>8.3f} {dec_ns:>9.3f} {best_t1 / best_d:>10.1f}x {best_g * 1e3:>9.3f}"
        )

    # 3. xeno_int8_gemv.dll baseline on the exact real weight
    gemv_dll = HERE / "xeno_int8_gemv.dll"
    if gemv_dll.is_file():
        gemv = ctypes.CDLL(str(gemv_dll))
        gemv.xeno_int8_linear_m.argtypes = [PU8, PF, PF, ctypes.c_int, ctypes.c_int, ctypes.c_int, PF]
        gemv.xeno_int8_linear_m8b.argtypes = [PU8, PF, PF, ctypes.c_int, ctypes.c_int, ctypes.c_int, PF]
        mx = np.maximum(np.max(np.abs(w_f32), axis=1), 1e-30).astype(np.float32)
        wsc = (mx / 127.0).astype(np.float32)
        wq = np.clip(np.round(w_f32 / wsc[:, None]), -127, 127).astype(np.int16)
        wq_u8 = (wq + 128).astype(np.uint8)
        y_i8 = np.empty((1, rows), dtype=np.float32)
        best_m7 = best_m8b = 1e9
        for _ in range(15):
            t0 = time.perf_counter()
            gemv.xeno_int8_linear_m(wq_u8.ctypes.data_as(PU8), wsc.ctypes.data_as(PF), x.ctypes.data_as(PF), 1, cols, rows, y_i8.ctypes.data_as(PF))
            best_m7 = min(best_m7, time.perf_counter() - t0)
        for _ in range(15):
            t0 = time.perf_counter()
            gemv.xeno_int8_linear_m8b(wq_u8.ctypes.data_as(PU8), wsc.ctypes.data_as(PF), x.ctypes.data_as(PF), 1, cols, rows, y_i8.ctypes.data_as(PF))
            best_m8b = min(best_m8b, time.perf_counter() - t0)
        w_i8_hat = (wq_u8.astype(np.float32) - 128.0) * wsc[:, None]
        rmse_i8 = float(np.sqrt(np.mean((w_i8_hat - w_f32) ** 2)))
        print(
            f"\nxeno_int8_gemv (real weight, 8.0 bpw = {wq_u8.nbytes / 1048576:.2f} MiB): "
            f"m7={best_m7 * 1e3:.3f} ms | m8b={best_m8b * 1e3:.3f} ms | rmse={rmse_i8:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
