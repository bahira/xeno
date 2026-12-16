"""Certified argmax under lossy weights: VocabHorizon certifies its INT8 engine,
not the original f32 model.

The hole (demonstrated below): the engine's argmax can DIFFER from the argmax of
the f32 weights it was built from.

The certificate (rigorous given the engine semantics in core/xeno_vocab_horizon.h:
per-row symmetric INT8 weights, query quantized to [-64, 63] with xsc = max|x|/64):
  L_j = w_hat_j . x_hat,  T_j = w_j . x,  dW = w - w_hat
  |T_j - L_j| <= ||dW_j|| ||x|| + ||w_hat_j|| ||x_hat - x||  <=  e
  e = max_j||dW_j|| * ||x|| + max_j||w_hat_j|| * sqrt(D) * xsc
If the engine's top-1/top-2 gap > 2e then T_1 > T_j for every j != 1: the f32
argmax is PROVEN, no false certificate is possible.
"""
import numpy as np

from xeno_py.vocab_horizon import VocabHorizon


def _q8_matrix(w):
    sc = np.abs(w).max(axis=1, keepdims=True) / 127.0
    sc[sc == 0] = 1.0
    return (np.clip(np.rint(w / sc), -127, 127) * sc).astype(np.float32)


def _q64_vector(x):
    sc = float(np.abs(x).max()) / 64.0
    if sc <= 0:
        return x.copy(), 1.0
    return (np.clip(np.rint(x / sc), -64, 63) * sc).astype(np.float32), sc


def test_vocab_horizon_lossy_weight_certificate():
    rng = np.random.default_rng(3)
    V, D = 2048, 64
    w = rng.standard_normal((V, D)).astype(np.float32)
    w[:, ::8] *= 6.0  # channel outliers, as in real LM heads
    w_hat = _q8_matrix(w)
    delta_norm = float(np.linalg.norm(w - w_hat, axis=1).max())
    what_norm = float(np.linalg.norm(w_hat, axis=1).max())

    vh = VocabHorizon(w)
    try:
        # Validate the engine model on one query: L == w_hat @ x_hat.
        x = rng.standard_normal(D).astype(np.float32)
        xh, _ = _q64_vector(x)
        assert np.allclose(vh.dense_logits(x), w_hat @ xh, rtol=1e-3, atol=1e-2)

        misses = certified = abstain = 0
        for _ in range(300):
            x = rng.standard_normal(D).astype(np.float32)
            _, xsc = _q64_vector(x)
            L = vh.dense_logits(x)
            true_best = int(np.argmax(w @ x))
            order = np.argsort(-L)
            gap = float(L[order[0]] - L[order[1]])
            e = delta_norm * float(np.linalg.norm(x)) + what_norm * np.sqrt(D) * xsc
            if int(order[0]) != true_best:
                misses += 1  # the naive INT8 argmax is wrong: the hole is real
            if gap > 2 * e:
                certified += 1
                assert int(order[0]) == true_best  # a certificate is never false
            else:
                abstain += 1
        print(f"misses={misses} certified={certified} abstain={abstain}")
        assert misses >= 1
        assert certified >= 1
        assert abstain >= 1
    finally:
        vh.close()
