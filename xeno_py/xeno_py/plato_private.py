"""Zero-rebuild Private RAG Key Rotation (XPv4PrivateIndex + Adjoint Plato's Key).

Compose orthogonal Walsh-Hadamard client secrets (`H_seed`) with rectangular
Procrustes/adjoint rotation matrices (`R = H_{seed_new} @ H_{seed_old}^T`),
letting clients rotate cryptographic seeds (`seed_old -> seed_new`) or use a
query-side rotation without rewriting `.xpv4` server pages.
"""
import struct

import numpy as np

__all__ = [
    "PLTO_MAGIC",
    "fwht_signs",
    "fwht_rotate",
    "build_key_rotation_plato",
    "rotate_query",
]

PLTO_MAGIC = b"PLTO"
_PLTO_HDR = struct.Struct("<4sIIf")


def fwht_signs(d: int, seed: int) -> np.ndarray:
    """Deterministic +/-1 Rademacher diagonal matching XPv4PrivateIndex."""
    rng = np.random.default_rng(int(seed))
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=int(d))


def _padded_pow2(d: int) -> int:
    if d <= 0:
        raise ValueError(f"d must be > 0, got {d}")
    return max(2, 1 << (int(d) - 1).bit_length())


def _fwht_matrix_rows(x: np.ndarray, d_pad: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    rows, cols = arr.shape
    buf = np.zeros((rows, d_pad), dtype=np.float32)
    buf[:, :cols] = arr
    h = 1
    while h < d_pad:
        buf = buf.reshape(rows, d_pad // (2 * h), 2, h)
        a = buf[:, :, 0, :].copy()
        b = buf[:, :, 1, :]
        buf[:, :, 0, :] = a + b
        buf[:, :, 1, :] = a - b
        h *= 2
    out = buf.reshape(rows, d_pad) * np.float32(1.0 / np.sqrt(float(d_pad)))
    return out[0] if single else out


def fwht_rotate(vec_or_mat: np.ndarray, seed: int) -> np.ndarray:
    """Apply unitary secret Walsh-Hadamard rotation H_seed = H_norm @ diag(signs(seed))."""
    arr = np.asarray(vec_or_mat, dtype=np.float32)
    cols = arr.shape[-1]
    d_pad = _padded_pow2(cols)
    signs = fwht_signs(cols, seed)
    if arr.ndim == 1:
        return _fwht_matrix_rows(arr * signs, d_pad)
    return _fwht_matrix_rows(arr * signs[None, :], d_pad)


def fwht_unrotate(rot_vec_or_mat: np.ndarray, seed: int, orig_dim: int | None = None) -> np.ndarray:
    """Inverse orthogonal rotation H_seed^T = diag(signs(seed)) @ H_norm."""
    arr = np.asarray(rot_vec_or_mat, dtype=np.float32)
    d_pad = arr.shape[-1]
    cols = d_pad if orig_dim is None else int(orig_dim)
    signs = fwht_signs(cols, seed)
    plain_pad = _fwht_matrix_rows(arr, d_pad)
    if plain_pad.ndim == 1:
        return plain_pad[:cols] * signs
    return plain_pad[:, :cols] * signs[None, :]


def rotate_query(q_new: np.ndarray, seed_old: int, seed_new: int, orig_dim: int | None = None) -> np.ndarray:
    """Map a query rotated under `seed_new` directly back into frozen `seed_old` index space in O(D log D)."""
    plain = fwht_unrotate(q_new, seed_new, orig_dim=orig_dim)
    return fwht_rotate(plain, seed_old)


def build_key_rotation_plato(d: int, seed_old: int, seed_new: int, out_path: str | None = None) -> tuple[np.ndarray, bytes]:
    """Build exact orthogonal R = H_{seed_new} @ H_{seed_old}^T and optionally serialize as `.plato` (PLTO).

    When loaded by `xpv4_plato_search_mmap`, `R^T @ Q_new == H_{seed_old} @ Q_plain` with 0 index rebuilds.
    """
    d_pad = _padded_pow2(d)
    eye = np.eye(d_pad, dtype=np.float32)
    # Row i of H_new is H_{seed_new}(e_i); since H_old is orthogonal, columns of R = H_new @ H_old^T
    h_old = fwht_rotate(eye, seed_old)   # H_old applied to basis rows -> rows are (H_old e_i)
    h_new = fwht_rotate(eye, seed_new)   # H_new applied to basis rows
    # Wait: fwht_rotate applies row-wise v @ H^T -> v_rot = (H @ v); so H_mat = fwht_rotate(I).T
    H_old = h_old.T
    H_new = h_new.T
    R = (H_new @ H_old.T).astype(np.float32)
    mu = np.zeros(d_pad, dtype=np.float32)
    blob = b"".join((
        _PLTO_HDR.pack(PLTO_MAGIC, d_pad, d_pad, 1.0),
        mu.tobytes(),
        mu.tobytes(),
        np.ascontiguousarray(R, dtype=np.float32).tobytes(),
    ))
    if out_path is not None:
        with open(out_path, "wb") as f:
            f.write(blob)
    return R, blob
