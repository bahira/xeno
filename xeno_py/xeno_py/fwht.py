"""Shared Walsh-Hadamard butterfly for tfq, plato_private and exact_kv.

Only the transform is shared: sign generation stays in each module because the
seeds/sign semantics differ (Rademacher via default_rng vs SplitMix64).
"""
import numpy as np

__all__ = ["fwht_last_axis"]


def fwht_last_axis(x: np.ndarray, d_pad: int | None = None, *,
                   dtype=np.float32, normalize: bool = True) -> np.ndarray:
    """Hadamard butterfly along the last axis, zero-padded to `d_pad` (>= last dim).

    Leading dimensions are preserved. `normalize` scales by 1/sqrt(d_pad) so the
    transform is orthonormal (its own inverse).
    """
    arr = np.asarray(x, dtype=dtype)
    cols = arr.shape[-1]
    n = cols if d_pad is None else int(d_pad)
    if n < cols:
        raise ValueError(f"d_pad ({n}) smaller than last axis ({cols})")
    lead = arr.shape[:-1]
    m = int(np.prod(lead)) if lead else 1
    buf = np.zeros((m, n), dtype=dtype)
    buf[:, :cols] = arr.reshape(m, cols)
    h = 1
    while h < n:
        view = buf.reshape(m, n // (2 * h), 2, h)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :]
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        h *= 2
    if normalize:
        buf = buf * dtype(1.0 / np.sqrt(float(n)))
    out = buf.reshape(lead + (n,))
    return out
