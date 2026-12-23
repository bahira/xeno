"""Benchmark s2_col_s2 (spark.cu MIT) vs XNF8_SC_DELTA_SPAN / PALETTE (core/xeno_fp8.c)
on BOTH real UE8M0 block-32 scales derived from cached Qwen2.5-0.5B-Instruct weights
and synthetic KG=128 / KG=8 outlier sweeps. Bit-exact (memcmp == 0) enforced in C.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _to_ue8m0(w_f32: np.ndarray, block: int = 32) -> np.ndarray:
    """Compute true MXFP UE8M0 block-32 exponents: clamp(ceil(log2(max_abs)) + 127, 0, 254)."""
    rows, cols = w_f32.shape
    cols_trim = (cols // block) * block
    blk = np.abs(w_f32[:, :cols_trim]).reshape(rows, cols_trim // block, block)
    amax = np.maximum(np.max(blk, axis=2), np.float32(2.0 ** -126))
    exp = np.ceil(np.log2(amax)).astype(np.int32) + 127
    return np.clip(exp, 0, 254).astype(np.uint8)


def _load_qwen_ue8m0() -> list[tuple[str, np.ndarray, int]]:
    out = []
    hub = Path(os.environ.get("USERPROFILE", "")) / ".cache" / "huggingface" / "hub"
    snaps = sorted((hub / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots").glob("*"))
    if not snaps:
        return out
    sf = snaps[-1] / "model.safetensors"
    if not sf.is_file():
        return out
    from safetensors import safe_open
    targets = [
        ("Qwen L0 down_proj [896x4864 -> KG=152]", "model.layers.0.mlp.down_proj.weight", 64),
        ("Qwen L0 gate_proj [4864x896 -> KG=28]", "model.layers.0.mlp.gate_proj.weight", 64),
        ("Qwen L12 down_proj [896x4864 -> KG=152]", "model.layers.12.mlp.down_proj.weight", 64),
        ("Qwen L12 q_proj [896x896 -> KG=28]", "model.layers.12.self_attn.q_proj.weight", 64),
        ("Qwen L23 down_proj [896x4864 -> KG=152]", "model.layers.23.mlp.down_proj.weight", 64),
        # Also transposed (as in s2_col_s2!)
        ("Qwen L0 gate_proj.T [896x4864 -> KG=152]", "model.layers.0.mlp.gate_proj.weight", -64),
    ]
    with safe_open(str(sf), framework="pt", device="cpu") as f:
        for name, key, grp in targets:
            w = f.get_tensor(key).float().numpy()
            if grp < 0:
                w = np.ascontiguousarray(w.T)
                grp = -grp
            out.append((name, _to_ue8m0(w, block=32), grp))
    return out


def _synth_ue8m0(rows: int, kg: int, outlier_frac: float, span: int = 3, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(120, 126, size=(rows, 1), dtype=np.int32)
    mat = base + rng.integers(0, span + 1, size=(rows, kg), dtype=np.int32)
    if outlier_frac > 0:
        n_out = max(1, int(round(rows * outlier_frac)))
        idx = rng.choice(rows, size=n_out, replace=False)
        for r in idx:
            c = int(rng.integers(0, kg))
            mat[r, c] += int(rng.choice([-8, -5, 5, 10]))
    return np.clip(mat, 0, 254).astype(np.uint8)


def main() -> int:
    dll = HERE / "bench_ue8m0_scales.dll"
    lib = ctypes.CDLL(str(dll))
    PU8 = ctypes.POINTER(ctypes.c_uint8)
    PD = ctypes.POINTER(ctypes.c_double)
    lib.bench_ue8m0_matrix.argtypes = [PU8, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, PD]
    lib.bench_ue8m0_matrix.restype = ctypes.c_int

    cases = _load_qwen_ue8m0()
    cases += [
        ("Synth KG=128 span<=3 0% outliers", _synth_ue8m0(4096, 128, 0.00), 64),
        ("Synth KG=128 span<=3 2% outliers", _synth_ue8m0(4096, 128, 0.02), 64),
        ("Synth KG=128 span<=3 10% outliers", _synth_ue8m0(4096, 128, 0.10), 64),
        ("Synth KG=128 span<=3 30% outliers", _synth_ue8m0(4096, 128, 0.30), 64),
        ("Synth KG=8 (Engram) 2% outliers", _synth_ue8m0(8192, 8, 0.02), 64),
        ("Synth KG=8 (Engram) 0% span<=1", _synth_ue8m0(8192, 8, 0.00, span=1), 64),
    ]

    print(
        f"{'Dataset':<40} {'raw B':>8} | {'XNF8-grp':>9} {'dec':>6} | "
        f"{'XNF8-row':>9} {'dec':>6} {'D/P/R':>11} | {'s2_col_s2':>9} {'dec':>6} {'out%':>5} | {'Winner'}"
    )
    print("-" * 138)
    for name, mat, grp in cases:
        mat = np.ascontiguousarray(mat, dtype=np.uint8)
        rows, kg = mat.shape
        stats = (ctypes.c_double * 15)()
        rc = lib.bench_ue8m0_matrix(mat.ctypes.data_as(PU8), rows, kg, grp, 20, stats)
        assert rc == 0, f"bench failed rc={rc} on {name}"
        raw_b = int(stats[0])
        grp_b, grp_dec = int(stats[1]), stats[3]
        row_b, row_dec = int(stats[5]), stats[7]
        nd, np_, nr = int(stats[8]), int(stats[9]), int(stats[10])
        s2_b, s2_dec, s2_out = int(stats[11]), stats[13], int(stats[14])
        cands = {"XNF8-grp": grp_b, "XNF8-row": row_b, "s2_col_s2": s2_b}
        win = min(cands, key=cands.get)
        print(
            f"{name:<40} {raw_b:>8d} | {raw_b / grp_b:>8.2f}x {grp_dec:>5.2f}n | "
            f"{raw_b / row_b:>8.2f}x {row_dec:>5.2f}n {f'{nd}/{np_}/{nr}':>11} | "
            f"{raw_b / s2_b:>8.2f}x {s2_dec:>5.2f}n {100.0 * s2_out / rows:>4.1f}% | {win}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
