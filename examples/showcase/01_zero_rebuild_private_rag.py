#!/usr/bin/env python3
"""
XENO Showcase 01 — Zero-Rebuild Private RAG + Instant Key Rotation + Cross-Model Upgrade
========================================================================================
Real-world problem:
  1. You store an enterprise document index on an untrusted vector server, so raw query
     vectors must never leave the client (FWHT orthogonal encryption via `ortho_seed`).
  2. Security compliance mandates rotating encryption keys (seed_1 -> seed_2 -> seed_3)
     WITHOUT re-encrypting or rewriting the server's index on disk.
  3. You upgrade your client embedder from Model A (64D) to Model B (128D) WITHOUT
     re-embedding your existing document corpus (rectangular Adjoint Plato's Key).

Run:
  python examples/showcase/01_zero_rebuild_private_rag.py
"""
import os
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "xeno_py"))

from xeno_py.plato_private import fwht_rotate, rotate_query, build_key_rotation_plato
from xeno_py.kv_bridge import fit_kv_bridge

DOCS = [
    ("RUNBOOK-01", "Database failover procedure: promote replica us-east-2b and drain PgBouncer."),
    ("SEC-POL-04", "Cryptographic key rotation: rotate tenant FWHT seeds every 30 days with 0 downtime."),
    ("API-SPEC-9", "Rate-limiting middleware: 1,200 req/min sliding window per API key with 429 Retry-After."),
    ("INC-2026-7", "Postmortem: T4 PCIe contention resolved via pinned double-buffered H2D streaming."),
    ("ARCH-LLM-2", "Lossless BF16 model vault: XENO-TFQ packs 4-bit preview + exact v7 XOR residual."),
    ("BILLING-12", "Invoice reconciliation: verify Stripe webhook HMAC-SHA256 signatures before ledger commit."),
    ("K8S-OPS-03", "Pod eviction guard: set PriorityClass system-cluster-critical on ingress controllers."),
    ("ML-EVAL-08", "Exact pruning gate: assert 0 false negatives and 0 argmax drift against dense oracle."),
]


def main() -> None:
    print("=" * 74)
    print("XENO SHOWCASE 01: Zero-Rebuild Private RAG + Key Rotation + Model Upgrade")
    print("=" * 74)

    rng = np.random.default_rng(2765)
    n_docs = 2048
    d_a, d_b = 64, 128

    # Simulate Embedder A (64D) document corpus (first 8 are our named enterprise docs)
    docs_a = rng.standard_normal((n_docs, d_a)).astype(np.float32)
    docs_a /= np.linalg.norm(docs_a, axis=1, keepdims=True)

    # 1) Encrypt the server index ONCE under key seed_1 (1001)
    seed_1, seed_2, seed_3 = 1001, 2026, 9999
    t0 = time.perf_counter()
    server_index_enc = fwht_rotate(docs_a, seed=seed_1)
    t_enc_ms = (time.perf_counter() - t0) * 1e3
    server_bytes_hash = hash(server_index_enc.tobytes())
    print(f"\n[1] Encrypted server index ({n_docs} docs x {d_a}D) under seed_1={seed_1} in {t_enc_ms:.2f} ms")

    # 2) Client queries doc #1 ("SEC-POL-04") with noisy query, rotating keys seed_1 -> seed_2 -> seed_3
    target_idx = 1
    q_raw = (docs_a[target_idx] + 0.08 * rng.standard_normal(d_a)).astype(np.float32)
    q_raw /= np.linalg.norm(q_raw)

    # Ground-truth exact search on plaintext
    plain_scores = docs_a @ q_raw
    plain_top1 = int(np.argmax(plain_scores))

    # Client rotates to seed_2, then seed_3 — server index is NEVER touched!
    q_enc_s2 = fwht_rotate(q_raw, seed=seed_2)
    q_for_server_from_s2 = rotate_query(q_enc_s2, seed_old=seed_1, seed_new=seed_2, orig_dim=d_a)
    rot_scores_s2 = server_index_enc @ q_for_server_from_s2
    rot_top1_s2 = int(np.argmax(rot_scores_s2))

    q_enc_s3 = fwht_rotate(q_raw, seed=seed_3)
    q_for_server_from_s3 = rotate_query(q_enc_s3, seed_old=seed_1, seed_new=seed_3, orig_dim=d_a)
    rot_scores_s3 = server_index_enc @ q_for_server_from_s3
    rot_top1_s3 = int(np.argmax(rot_scores_s3))

    max_score_err = float(np.max(np.abs(plain_scores - rot_scores_s3)))
    assert rot_top1_s2 == plain_top1 == rot_top1_s3 == target_idx
    assert hash(server_index_enc.tobytes()) == server_bytes_hash

    with tempfile.TemporaryDirectory() as td:
        plato_path = os.path.join(td, "rotate_s1_to_s3.plato")
        build_key_rotation_plato(d_a, seed_old=seed_1, seed_new=seed_3, out_path=plato_path)
        plato_kb = os.path.getsize(plato_path) / 1024.0

    print(f"[2] Key rotation seed_1({seed_1}) -> seed_2({seed_2}) -> seed_3({seed_3}):")
    print(f"    Server index rewrites : 0 bytes (bit-identical frozen index)")
    print(f"    Top-1 hit             : doc #{rot_top1_s3} ({DOCS[rot_top1_s3][0]}) == plaintext #{plain_top1}")
    print(f"    Max inner-product err : {max_score_err:.2e}  (exact isometry!)")
    print(f"    .plato rotation header: {plato_kb:.1f} KiB")

    # 3) Cross-Model Upgrade: query frozen 64D Embedder-A corpus from a 128D Embedder-B client!
    # True unknown isometric embedding map M: R^64 -> R^128
    Q_true, _ = np.linalg.qr(rng.standard_normal((d_b, d_a)))
    docs_b_anchors = (docs_a[:256] @ Q_true.T).astype(np.float32)  # 256 calibration anchors
    bridge = fit_kv_bridge(docs_a[:256], docs_b_anchors)

    # New unseen query from Embedder B (128D) for doc #4 ("ARCH-LLM-2")
    target_b = 4
    q_b = (docs_a[target_b] @ Q_true.T + 0.05 * rng.standard_normal(d_b)).astype(np.float32)
    q_a_adj = bridge.adjoint_query(q_b)
    # Compose with private server key rotation!
    q_b_priv = fwht_rotate(q_a_adj, seed=seed_1)
    cross_top1 = int(np.argmax(server_index_enc @ q_b_priv))
    assert cross_top1 == target_b

    print(f"\n[3] Cross-Model Upgrade (Embedder B {d_b}D -> frozen Embedder A {d_a}D encrypted index):")
    print(f"    Index rebuild cost    : 0 vectors re-embedded")
    print(f"    Retrieved doc         : #{cross_top1} [{DOCS[cross_top1][0]}] {DOCS[cross_top1][1]}")
    print("\nPASS: Zero-rebuild private RAG + key rotation + cross-model upgrade verified.")


if __name__ == "__main__":
    main()
