import os
import struct
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "xeno_py"))

from xeno_py.plato_private import (
    PLTO_MAGIC,
    build_key_rotation_plato,
    fwht_rotate,
    rotate_query,
)


def test_zero_rebuild_private_key_rotation_chain():
    rng = np.random.default_rng(77)
    n_vecs, d = 512, 64
    bank_plain = rng.standard_normal((n_vecs, d)).astype(np.float32)

    # Server builds frozen index under secret seed_1
    seed_1, seed_2, seed_3 = 101, 202, 303
    bank_s1 = fwht_rotate(bank_plain, seed_1)

    q_plain = bank_plain[219] * 2.5 + rng.standard_normal(d).astype(np.float32) * 0.1
    oracle_scores = bank_plain @ q_plain

    # Client rotates query across seed_1 -> seed_2 -> seed_3 without touching bank_s1
    R12, blob12 = build_key_rotation_plato(d, seed_1, seed_2)
    assert blob12[:4] == PLTO_MAGIC
    magic, dA, dB, s = struct.unpack("<4sIIf", blob12[:16])
    assert (magic, dA, dB, s) == (PLTO_MAGIC, d, d, 1.0)
    orth_err = float(np.linalg.norm(R12.T @ R12 - np.eye(d, dtype=np.float32)))
    assert orth_err < 1e-4

    q_s2 = fwht_rotate(q_plain, seed_2)
    q_adj_12 = R12.T @ q_s2
    assert np.allclose(bank_s1 @ q_adj_12, oracle_scores, atol=1e-4, rtol=1e-4)
    assert int(np.argmax(bank_s1 @ q_adj_12)) == int(np.argmax(oracle_scores))

    # Fast O(D log D) multi-hop seed_3 -> seed_1 query rotation
    q_s3 = fwht_rotate(q_plain, seed_3)
    q_adj_13 = rotate_query(q_s3, seed_old=seed_1, seed_new=seed_3, orig_dim=d)
    assert np.allclose(bank_s1 @ q_adj_13, oracle_scores, atol=1e-4, rtol=1e-4)
    assert int(np.argmax(bank_s1 @ q_adj_13)) == int(np.argmax(oracle_scores))
