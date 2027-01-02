"""Clean-room QR-SVD LoRA spectral purifier & dual-orthogonal multi-LoRA merger.

Operates strictly on factorized LoRA matrices ``(A [r, d_in], B [d_out, r])``
representing ``Delta W = B @ A`` without materializing the dense ``d_out x d_in``
weight matrix. Pure NumPy FP64 internally (zero mandatory PyTorch dependency).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .spec import KV_FORBIDDEN_MODULE_SUBSTRINGS, is_kv_invariant_module

__all__ = [
    "KV_FORBIDDEN_MODULE_SUBSTRINGS",
    "is_kv_invariant_module",
    "orthonormalize_columns",
    "qr_svd_purify_lora",
    "purify_adapter_bundle",
    "merge_orthogonal_loras",
    "load_lora_npz",
    "save_lora_npz",
    "load_lora_gguf",
    "save_lora_gguf",
    "main",
]


def orthonormalize_columns(mat: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Return an FP64 orthonormal basis spanning the columns of ``mat`` via economy QR."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"expected 1D or 2D array for orthonormalization, got shape {arr.shape}")
    if arr.shape[1] == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)

    q_mat, r_mat = np.linalg.qr(arr, mode="reduced")
    diag = np.abs(np.diag(r_mat)) if r_mat.size else np.zeros((0,), dtype=np.float64)
    if diag.size == 0:
        return np.zeros((arr.shape[0], 0), dtype=np.float64)
    scale = max(float(np.max(diag)), 1.0)
    keep = diag > (float(tol) * scale)
    return np.ascontiguousarray(q_mat[:, keep], dtype=np.float64)


def _validate_ab(lora_a: np.ndarray, lora_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a64 = np.asarray(lora_a, dtype=np.float64)
    b64 = np.asarray(lora_b, dtype=np.float64)
    if a64.ndim != 2 or b64.ndim != 2:
        raise ValueError(f"LoRA factors must be 2D; got A={a64.shape}, B={b64.shape}")
    if b64.shape[1] != a64.shape[0]:
        raise ValueError(
            f"LoRA inner rank mismatch: B is {b64.shape}, A is {a64.shape}"
        )
    if a64.shape[0] < 1:
        raise ValueError("LoRA rank must be >= 1")
    return a64, b64


def _protected_leak(b_mat: np.ndarray, q_prot: np.ndarray) -> float:
    if q_prot.shape[1] == 0:
        return 0.0
    b_norm = float(np.linalg.norm(b_mat, ord="fro"))
    proj_norm = float(np.linalg.norm(q_prot.T @ b_mat, ord="fro"))
    if b_norm == 0.0:
        return proj_norm
    return proj_norm / b_norm


def qr_svd_purify_lora(
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    *,
    target_rank: int,
    soft_shrink_frac: float = 0.0,
    gain: float = 1.0,
    protected_basis: np.ndarray | None = None,
    layer_damp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Spectrally denoise, truncate, and optionally shield ``(A, B)`` via economy QR-SVD.

    Never forms the dense ``d_out x d_in`` product ``B @ A``: computes QR on ``B``
    and ``A^T``, runs SVD strictly on the small ``r x r`` core ``R_B @ R_A^T``, and
    returns symmetric ``float32`` factors ``(A_new [k, d_in], B_new [d_out, k])``.
    """
    a64, b64 = _validate_ab(lora_a, lora_b)
    if target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}")
    if not (0.0 <= soft_shrink_frac < 1.0):
        raise ValueError(f"soft_shrink_frac must be in [0.0, 1.0), got {soft_shrink_frac}")

    r_in, d_in = a64.shape
    d_out = b64.shape[0]
    q_prot = (
        orthonormalize_columns(protected_basis)
        if protected_basis is not None and np.asarray(protected_basis).size > 0
        else np.zeros((d_out, 0), dtype=np.float64)
    )
    if q_prot.shape[0] != d_out:
        raise ValueError(
            f"protected_basis row dim {q_prot.shape[0]} must match B out dim {d_out}"
        )

    if q_prot.shape[1] > 0:
        b64 = b64 - q_prot @ (q_prot.T @ b64)

    q_b, r_b = np.linalg.qr(b64, mode="reduced")
    q_a, r_a = np.linalg.qr(a64.T, mode="reduced")
    core = r_b @ r_a.T
    u_mat, s_vals, vt_mat = np.linalg.svd(core, full_matrices=False)

    s_sq = s_vals * s_vals
    total_energy = float(np.sum(s_sq))
    total_s4 = float(np.sum(s_sq * s_sq))
    participation_ratio = (
        (total_energy * total_energy) / (total_s4 + 1e-30) if total_energy > 0.0 else 0.0
    )

    k = min(int(target_rank), int(s_vals.size))
    s_kept = s_vals[:k].copy()
    if k < s_vals.size and soft_shrink_frac > 0.0:
        tau = float(soft_shrink_frac) * float(s_vals[k])
        s_kept = np.maximum(s_kept - tau, 0.0)

    kept_energy = float(np.sum(s_kept * s_kept))
    energy_retained_pct = (
        100.0 * kept_energy / total_energy if total_energy > 0.0 else 100.0
    )

    scale = float(gain) * float(layer_damp)
    s_scaled = np.maximum(s_kept * scale, 0.0) if scale >= 0.0 else np.abs(s_kept * scale)
    sign_b = -1.0 if scale < 0.0 else 1.0
    sqrt_s = np.sqrt(s_scaled)

    b_new = (q_b @ u_mat[:, :k]) * (sign_b * sqrt_s[None, :])
    a_new = (vt_mat[:k, :] @ q_a.T) * sqrt_s[:, None]

    if q_prot.shape[1] > 0:
        b_new = b_new - q_prot @ (q_prot.T @ b_new)

    leak_fp64 = _protected_leak(b_new, q_prot)
    a_out = np.ascontiguousarray(a_new, dtype=np.float32)
    b_out = np.ascontiguousarray(b_new, dtype=np.float32)
    leak_fp32 = _protected_leak(b_out.astype(np.float64), q_prot)

    in_elems = r_in * (d_in + d_out)
    out_elems = k * (d_in + d_out)
    stats: dict[str, Any] = {
        "rank_in": int(r_in),
        "rank_out": int(k),
        "d_in": int(d_in),
        "d_out": int(d_out),
        "participation_ratio": round(float(participation_ratio), 4),
        "energy_retained_pct": round(float(energy_retained_pct), 4),
        "compression_ratio": round(float(in_elems) / float(max(out_elems, 1)), 4),
        "max_protected_leak_fp64": float(leak_fp64),
        "max_protected_leak_fp32": float(leak_fp32),
        "soft_shrink_frac": float(soft_shrink_frac),
        "gain": float(gain),
        "layer_damp": float(layer_damp),
    }
    return a_out, b_out, stats


def _woodbury_fisher_precondition(
    a_blocks: list[np.ndarray],
    fisher_entry: tuple[np.ndarray, np.ndarray, float],
    rho: float,
) -> list[np.ndarray]:
    """Apply damped inverse benign Fisher metric via low-rank Woodbury identity.

    Solves ``(H_b + lam * I) z = a^T`` where ``H_b = V diag(ev) V^T`` and
    ``lam = max(rho * trace / d_in, 1e-12)``, normalized to preserve block scale.
    """
    vh, eigvals, trace = fisher_entry
    v64 = np.asarray(vh, dtype=np.float64)
    ev64 = np.maximum(np.asarray(eigvals, dtype=np.float64).ravel(), 0.0)
    if v64.ndim != 2 or v64.shape[1] != ev64.size:
        raise ValueError(
            f"fisher_lowrank shape mismatch: V={v64.shape}, eigvals={ev64.shape}"
        )
    d_in = v64.shape[0]
    lam = max(float(rho) * float(trace) / float(max(d_in, 1)), 1e-12)
    shrink = (ev64 / (lam + ev64))[:, None]

    out: list[np.ndarray] = []
    for a_mat in a_blocks:
        # a_mat is [r, d_in]; solve column-wise on u = a_mat.T [d_in, r]
        u = a_mat.T
        if u.shape[0] != d_in:
            raise ValueError(f"fisher dim {d_in} does not match A d_in {u.shape[0]}")
        z = (u - v64 @ (shrink * (v64.T @ u))) / lam
        # Match Gram energy so scaling stays controlled relative to lam
        z_scaled = z * lam
        out.append(z_scaled.T)
    return out


def merge_orthogonal_loras(
    adapters: Sequence[Mapping[str, tuple[np.ndarray, np.ndarray]]],
    *,
    weights: Sequence[float] | None = None,
    protected_bases: Mapping[str, np.ndarray] | None = None,
    fisher_lowrank: Mapping[str, tuple[np.ndarray, np.ndarray, float]] | None = None,
    rho: float = 1.5,
    target_rank: int | None = None,
    kv_invariant_only: bool = False,
    strict_kv_invariant: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Merge 2+ LoRA adapters with sequential Gram-Schmidt output de-interference.

    For each module, sequentially projects each adapter's output basis ``B_i``
    orthogonal to ``protected_bases[mod]`` and all prior adapter output bases
    ``Q_prev`` so ``Q_i^T Q_j = 0``, optionally applies low-rank Woodbury Fisher
    preconditioning on the right factors, and optionally compresses via QR-SVD.
    """
    if len(adapters) < 1:
        raise ValueError("merge_orthogonal_loras requires at least 1 adapter")
    if weights is None:
        w_list = [1.0] * len(adapters)
    else:
        if len(weights) != len(adapters):
            raise ValueError("weights length must match number of adapters")
        w_list = [float(w) for w in weights]

    all_modules = sorted({m for ad in adapters for m in ad.keys()})
    merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    skipped_forbidden: list[str] = []
    crosstalk_ratios: list[float] = []
    max_leak = 0.0
    module_stats: dict[str, dict[str, Any]] = {}

    for mod in all_modules:
        if (kv_invariant_only or strict_kv_invariant) and not is_kv_invariant_module(mod):
            if strict_kv_invariant:
                raise ValueError(f"kv_invariant violation: forbidden module {mod!r}")
            skipped_forbidden.append(mod)
            continue

        present: list[tuple[np.ndarray, np.ndarray, float]] = []
        for ad, w in zip(adapters, w_list):
            if mod in ad:
                a_raw, b_raw = ad[mod]
                a64, b64 = _validate_ab(a_raw, b_raw)
                present.append((a64, b64, w))
        if not present:
            continue

        d_out = present[0][1].shape[0]
        d_in = present[0][0].shape[1]
        acc_cols: list[np.ndarray] = []
        q_prot = (
            orthonormalize_columns(protected_bases[mod])
            if protected_bases and mod in protected_bases and np.asarray(protected_bases[mod]).size > 0
            else np.zeros((d_out, 0), dtype=np.float64)
        )
        if q_prot.shape[0] != d_out:
            raise ValueError(f"protected_bases[{mod!r}] row dim mismatch")
        if q_prot.shape[1] > 0:
            acc_cols.extend(q_prot[:, j] for j in range(q_prot.shape[1]))

        b_blocks: list[np.ndarray] = []
        a_blocks: list[np.ndarray] = []
        raw_cross_num = 0.0
        raw_cross_den = 0.0
        prior_q_only: list[np.ndarray] = []

        for a64, b64, w in present:
            if b64.shape[0] != d_out or a64.shape[1] != d_in:
                raise ValueError(f"shape mismatch across adapters for module {mod!r}")
            bw = b64 * w
            if prior_q_only:
                qp_prev = orthonormalize_columns(np.stack(prior_q_only, axis=1))
                raw_cross_num += float(np.linalg.norm(qp_prev.T @ bw, ord="fro"))
                raw_cross_den += float(np.linalg.norm(bw, ord="fro"))
            if acc_cols:
                q_block = orthonormalize_columns(np.stack(acc_cols, axis=1))
                bw_orth = bw - q_block @ (q_block.T @ bw)
            else:
                bw_orth = bw
            q_new = orthonormalize_columns(bw_orth)
            for j in range(q_new.shape[1]):
                col = q_new[:, j]
                acc_cols.append(col)
                prior_q_only.append(col)
            b_blocks.append(bw_orth)
            a_blocks.append(a64)

        if fisher_lowrank and mod in fisher_lowrank:
            a_blocks = _woodbury_fisher_precondition(a_blocks, fisher_lowrank[mod], rho=rho)

        b_cat = np.concatenate(b_blocks, axis=1)
        a_cat = np.concatenate(a_blocks, axis=0)

        if target_rank is not None:
            a_out, b_out, p_stats = qr_svd_purify_lora(
                a_cat,
                b_cat,
                target_rank=target_rank,
                protected_basis=q_prot if q_prot.shape[1] > 0 else None,
            )
            leak = p_stats["max_protected_leak_fp32"]
            rank_out = p_stats["rank_out"]
        else:
            if q_prot.shape[1] > 0:
                b_cat = b_cat - q_prot @ (q_prot.T @ b_cat)
            a_out = np.ascontiguousarray(a_cat, dtype=np.float32)
            b_out = np.ascontiguousarray(b_cat, dtype=np.float32)
            leak = _protected_leak(b_out.astype(np.float64), q_prot)
            rank_out = int(a_out.shape[0])

        max_leak = max(max_leak, float(leak))
        removed_ratio = (raw_cross_num / raw_cross_den) if raw_cross_den > 0.0 else 0.0
        crosstalk_ratios.append(removed_ratio)
        merged[mod] = (a_out, b_out)
        module_stats[mod] = {
            "adapters_combined": len(present),
            "rank_out": rank_out,
            "crosstalk_removed_ratio": round(float(removed_ratio), 6),
            "protected_leak_fp32": float(leak),
        }

    mean_crosstalk = (
        sum(crosstalk_ratios) / len(crosstalk_ratios) if crosstalk_ratios else 0.0
    )
    report: dict[str, Any] = {
        "modules_merged": len(merged),
        "skipped_forbidden_modules": skipped_forbidden,
        "mean_crosstalk_removed": round(float(mean_crosstalk), 6),
        "max_protected_leak": float(max_leak),
        "per_module": module_stats,
    }
    return merged, report


def save_lora_npz(path: str | Path, adapter: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Save a ``{module: (lora_A, lora_B)}`` mapping to a compressed ``.npz`` bundle."""
    payload: dict[str, np.ndarray] = {}
    for mod, (a_mat, b_mat) in sorted(adapter.items()):
        payload[f"{mod}::lora_A"] = np.asarray(a_mat, dtype=np.float32)
        payload[f"{mod}::lora_B"] = np.asarray(b_mat, dtype=np.float32)
    np.savez_compressed(str(path), **payload)


def load_lora_npz(path: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load a ``{module: (lora_A, lora_B)}`` mapping from an ``.npz`` bundle."""
    raw = np.load(str(path), allow_pickle=False)
    try:
        pairs: dict[str, dict[str, np.ndarray]] = {}
        for key in raw.files:
            if key.endswith("::lora_A"):
                mod = key[: -len("::lora_A")]
                pairs.setdefault(mod, {})["A"] = np.asarray(raw[key])
            elif key.endswith("::lora_B"):
                mod = key[: -len("::lora_B")]
                pairs.setdefault(mod, {})["B"] = np.asarray(raw[key])
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for mod, parts in sorted(pairs.items()):
            if "A" not in parts or "B" not in parts:
                raise ValueError(f"incomplete LoRA pair for module {mod!r} in {path}")
            out[mod] = (parts["A"], parts["B"])
        return out
    finally:
        raw.close()


_GGUF_MAGIC = b"GGUF"
_GGML_F32 = 0
_GGML_F16 = 1
_GGML_BF16 = 30
_GGUF_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<B", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:blk|layers)\.(\d+)\.")


def _parse_damp_layers(spec: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for tok in spec.split(","):
        s = tok.strip()
        if not s:
            continue
        if ":" not in s:
            raise ValueError(f"invalid --damp-layers entry {s!r}; expected LAYER:FACTOR")
        lk, lv = s.split(":", 1)
        out[int(lk.strip())] = float(lv.strip())
    return out


def purify_adapter_bundle(
    adapter: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    target_rank: int,
    soft_shrink_frac: float = 0.0,
    gain: float = 1.0,
    layer_damping: Mapping[int, float] | None = None,
    protected_bases: Mapping[str, np.ndarray] | None = None,
    kv_invariant_only: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Apply QR-SVD purification across every module in a ``{mod: (A, B)}`` adapter dict."""
    purified: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    stats_map: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []
    max_leak = 0.0
    for mod, (a_mat, b_mat) in sorted(adapter.items()):
        if kv_invariant_only and not is_kv_invariant_module(mod):
            skipped.append(mod)
            continue
        damp = 1.0
        if layer_damping:
            m = _LAYER_IDX_RE.search(mod)
            if m and int(m.group(1)) in layer_damping:
                damp = float(layer_damping[int(m.group(1))])
        prot = protected_bases.get(mod) if protected_bases else None
        a_new, b_new, st = qr_svd_purify_lora(
            a_mat,
            b_mat,
            target_rank=target_rank,
            soft_shrink_frac=soft_shrink_frac,
            gain=gain,
            protected_basis=prot,
            layer_damp=damp,
        )
        purified[mod] = (a_new, b_new)
        stats_map[mod] = st
        max_leak = max(max_leak, float(st["max_protected_leak_fp32"]))

    report: dict[str, Any] = {
        "modules_purified": len(purified),
        "skipped_forbidden_modules": skipped,
        "max_protected_leak_fp32": max_leak,
        "per_module": stats_map,
    }
    return purified, report


def _gguf_read_exact(fh, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise ValueError(f"truncated GGUF: expected {n} bytes, got {len(data)}")
    return data


def _gguf_read_str(fh) -> str:
    (slen,) = struct.unpack("<Q", _gguf_read_exact(fh, 8))
    if slen > 16 * 1024 * 1024:
        raise ValueError(f"GGUF string too large: {slen}")
    return _gguf_read_exact(fh, slen).decode("utf-8", errors="replace")


def _gguf_read_val(fh, vtype: int, depth: int = 0) -> Any:
    if depth > 8:
        raise ValueError("GGUF metadata nesting too deep")
    if vtype in _GGUF_FMT:
        fmt, sz = _GGUF_FMT[vtype]
        return struct.unpack(fmt, _gguf_read_exact(fh, sz))[0]
    if vtype == 8:
        return _gguf_read_str(fh)
    if vtype == 9:
        etype, count = struct.unpack("<IQ", _gguf_read_exact(fh, 12))
        if count > 16 * 1024 * 1024:
            raise ValueError(f"GGUF array too large: {count}")
        if etype in _GGUF_FMT:
            _, sz = _GGUF_FMT[etype]
            _gguf_read_exact(fh, sz * count)
        else:
            for _ in range(count):
                _gguf_read_val(fh, etype, depth + 1)
        return None
    raise ValueError(f"unknown GGUF metadata type: {vtype}")


def _gguf_pack_kv_str(key: str, val: str) -> bytes:
    kb, vb = key.encode("utf-8"), val.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb


def _gguf_pack_kv_u32(key: str, val: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, int(val))


def _gguf_pack_kv_f32(key: str, val: float) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<If", 6, float(val))


def _gguf_pack_kv_bool(key: str, val: bool) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IB", 7, 1 if val else 0)


def load_lora_gguf(path: str | Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Load a GGUF v2/v3 LoRA adapter (``F32``/``F16``/``BF16``) into ``{mod: (A [r,d_in], B [d_out,r])}``."""
    p = Path(path)
    file_size = p.stat().st_size
    if file_size < 24:
        raise ValueError(f"file too small to be a valid GGUF: {file_size}")

    meta: dict[str, Any] = {}
    alignment = 32
    tensors: list[dict[str, Any]] = []
    with p.open("rb") as fh:
        magic = _gguf_read_exact(fh, 4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"invalid GGUF magic: {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _gguf_read_exact(fh, 20))
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version: {version}")
        for _ in range(n_kv):
            key = _gguf_read_str(fh)
            (vtype,) = struct.unpack("<I", _gguf_read_exact(fh, 4))
            val = _gguf_read_val(fh, vtype)
            if val is not None:
                meta[key] = val
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val
        for _ in range(n_tensors):
            tname = _gguf_read_str(fh)
            (n_dims,) = struct.unpack("<I", _gguf_read_exact(fh, 4))
            if n_dims != 2:
                raise ValueError(f"expected 2D LoRA tensor, got {n_dims}D for {tname!r}")
            dims = struct.unpack("<2Q", _gguf_read_exact(fh, 16))
            gtype, rel_off = struct.unpack("<IQ", _gguf_read_exact(fh, 12))
            tensors.append({"name": tname, "dims": dims, "ggml_type": gtype, "offset": rel_off})
        header_end = fh.tell()
        data_start = ((header_end + alignment - 1) // alignment) * alignment

        pairs: dict[str, dict[str, np.ndarray]] = {}
        for ti in tensors:
            tname = ti["name"]
            if tname.endswith(".lora_a"):
                mod = tname[: -len(".lora_a")]
                slot = "A"
            elif tname.endswith(".lora_b"):
                mod = tname[: -len(".lora_b")]
                slot = "B"
            else:
                continue
            ne0, ne1 = int(ti["dims"][0]), int(ti["dims"][1])  # GGUF [cols, rows]
            n_elems = ne0 * ne1
            gtype = int(ti["ggml_type"])
            off = data_start + int(ti["offset"])
            fh.seek(off)
            if gtype == _GGML_F32:
                buf = _gguf_read_exact(fh, n_elems * 4)
                arr = np.frombuffer(buf, dtype="<f4").reshape(ne1, ne0).copy()
            elif gtype == _GGML_F16:
                buf = _gguf_read_exact(fh, n_elems * 2)
                arr = np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(ne1, ne0).copy()
            elif gtype == _GGML_BF16:
                buf = _gguf_read_exact(fh, n_elems * 2)
                u16 = np.frombuffer(buf, dtype="<u2").astype(np.uint32)
                arr = (u16 << 16).view(np.float32).reshape(ne1, ne0).copy()
            else:
                raise ValueError(f"unsupported LoRA GGML type {gtype} for {tname!r}")
            pairs.setdefault(mod, {})[slot] = arr

    adapter: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mod, parts in sorted(pairs.items()):
        if "A" not in parts or "B" not in parts:
            raise ValueError(f"incomplete GGUF LoRA pair for {mod!r}")
        adapter[mod] = (parts["A"], parts["B"])
    info = {
        "gguf_version": int(version),
        "architecture": meta.get("general.architecture", "unknown"),
        "lora_alpha": float(meta.get("adapter.lora.alpha", 1.0)),
        "alignment": int(alignment),
        "metadata": meta,
    }
    return adapter, info


def save_lora_gguf(
    path: str | Path,
    adapter: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    architecture: str = "llama",
    lora_alpha: float = 1.0,
    kv_invariant: bool = False,
    alignment: int = 32,
) -> dict[str, Any]:
    """Write a spec-compliant GGUF v3 LoRA adapter (``F32`` tensors, aligned data)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    kvs = [
        _gguf_pack_kv_str("general.architecture", str(architecture)),
        _gguf_pack_kv_str("general.type", "adapter"),
        _gguf_pack_kv_str("adapter.type", "lora"),
        _gguf_pack_kv_f32("adapter.lora.alpha", float(lora_alpha)),
        _gguf_pack_kv_u32("general.alignment", int(alignment)),
        _gguf_pack_kv_bool("xeno.kv_invariant", bool(kv_invariant)),
    ]
    t_table = bytearray()
    t_blobs = bytearray()
    tensors_written = 0

    for mod, (a_raw, b_raw) in sorted(adapter.items()):
        a_f32 = np.ascontiguousarray(a_raw, dtype="<f4")  # [r, d_in]
        b_f32 = np.ascontiguousarray(b_raw, dtype="<f4")  # [d_out, r]
        _validate_ab(a_f32, b_f32)
        for suffix, arr in ((".lora_a", a_f32), (".lora_b", b_f32)):
            pad = (-len(t_blobs)) % alignment
            t_blobs.extend(b"\x00" * pad)
            rel_off = len(t_blobs)
            t_blobs.extend(arr.tobytes(order="C"))
            tname_b = f"{mod}{suffix}".encode("utf-8")
            ne1, ne0 = arr.shape  # GGUF dims = [ne0 (cols), ne1 (rows)]
            t_table += struct.pack("<Q", len(tname_b)) + tname_b
            t_table += struct.pack("<IQQ", 2, ne0, ne1)
            t_table += struct.pack("<IQ", _GGML_F32, rel_off)
            tensors_written += 1

    header = bytearray()
    header += _GGUF_MAGIC
    header += struct.pack("<IQQ", 3, tensors_written, len(kvs))
    prefix = bytes(header) + b"".join(kvs) + bytes(t_table)
    pad_hdr = (-len(prefix)) % alignment
    blob = prefix + b"\x00" * pad_hdr + bytes(t_blobs)
    out.write_bytes(blob)
    return {
        "path": str(out),
        "size_bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "tensors_written": tensors_written,
    }


def _load_adapter_auto(path: str | Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    if str(path).lower().endswith(".gguf"):
        return load_lora_gguf(path)
    return load_lora_npz(path), {"architecture": "llama", "lora_alpha": 1.0}


def _save_adapter_auto(
    path: str | Path,
    adapter: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    meta: Mapping[str, Any] | None = None,
    kv_invariant: bool = False,
) -> dict[str, Any]:
    if str(path).lower().endswith(".gguf"):
        m = meta or {}
        return save_lora_gguf(
            path,
            adapter,
            architecture=str(m.get("architecture", "llama")),
            lora_alpha=float(m.get("lora_alpha", 1.0)),
            kv_invariant=kv_invariant,
        )
    save_lora_npz(path, adapter)
    p = Path(path)
    raw = p.read_bytes()
    return {
        "path": str(p),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "tensors_written": len(adapter) * 2,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pur = sub.add_parser("purify", help="QR-SVD denoise and truncate an .npz or .lora.gguf LoRA bundle")
    p_pur.add_argument("input", help="Input .npz or .gguf LoRA bundle")
    p_pur.add_argument("--out", required=True, help="Output .npz or .gguf LoRA bundle")
    p_pur.add_argument("--rank", type=int, required=True, help="Target rank")
    p_pur.add_argument("--soft-shrink", type=float, default=0.0)
    p_pur.add_argument("--gain", type=float, default=1.0)
    p_pur.add_argument("--damp-layers", default="", help="Optional comma-separated LAYER:FACTOR damping map")
    p_pur.add_argument("--kv-invariant-only", action="store_true")
    p_pur.add_argument("--sign-key-env", default="", help="Optional env var with base64 32-byte Ed25519 key to sign receipt")
    p_pur.add_argument("--json", action="store_true")

    p_mrg = sub.add_parser("merge", help="Orthogonally merge 2+ .npz or .lora.gguf LoRA bundles")
    p_mrg.add_argument("inputs", nargs="+", help="Input .npz or .gguf LoRA bundles")
    p_mrg.add_argument("--out", required=True, help="Output .npz or .gguf LoRA bundle")
    p_mrg.add_argument("--weights", default="", help="Comma-separated scaling weights")
    p_mrg.add_argument("--rank", type=int, default=0, help="Optional post-merge target rank")
    p_mrg.add_argument("--kv-invariant-only", action="store_true")
    p_mrg.add_argument("--sign-key-env", default="", help="Optional env var with base64 32-byte Ed25519 key to sign receipt")
    p_mrg.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "purify":
        src, meta = _load_adapter_auto(args.input)
        damps = _parse_damp_layers(args.damp_layers) if args.damp_layers else None
        purified, report = purify_adapter_bundle(
            src,
            target_rank=args.rank,
            soft_shrink_frac=args.soft_shrink,
            gain=args.gain,
            layer_damping=damps,
            kv_invariant_only=args.kv_invariant_only,
        )
        out_info = _save_adapter_auto(
            args.out, purified, meta=meta, kv_invariant=args.kv_invariant_only
        )
        report["command"] = "purify"
        report["output"] = args.out
        report["output_artifact"] = out_info
    else:
        loaded = [_load_adapter_auto(p) for p in args.inputs]
        bundles = [x[0] for x in loaded]
        meta0 = loaded[0][1] if loaded else {"architecture": "llama", "lora_alpha": 1.0}
        wts = (
            [float(x.strip()) for x in args.weights.split(",") if x.strip()]
            if args.weights
            else None
        )
        merged, report = merge_orthogonal_loras(
            bundles,
            weights=wts,
            target_rank=(args.rank if args.rank > 0 else None),
            kv_invariant_only=args.kv_invariant_only,
        )
        out_info = _save_adapter_auto(
            args.out, merged, meta=meta0, kv_invariant=args.kv_invariant_only
        )
        report["command"] = "merge"
        report["output"] = args.out
        report["output_artifact"] = out_info

    emitted: dict[str, Any] = report
    if args.sign_key_env:
        priv_b64 = os.environ.get(args.sign_key_env)
        if not priv_b64:
            raise ValueError(f"signing key env var {args.sign_key_env!r} is empty or unset")
        from .receipts import sign_receipt

        emitted = sign_receipt(report, private_key_b64=priv_b64)

    if args.json:
        print(json.dumps(emitted, indent=2, sort_keys=True))
    else:
        print(f"xeno_frontier.lora_purify {report['command']}: wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
