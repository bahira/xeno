"""End-to-end eviction fidelity on real Qwen2.5-0.5B KV (q, k AND v).

Complements bench_spear_kv_evict.py, which only measures retained attention mass.
Here we measure the actual attention OUTPUT: for future queries (second half),
  out_full  = softmax(q.K_prefix^T) . V_prefix          (all prefix keys)
  out_kept  = softmax(q.K_kept^T)   . V_kept            (renormalized over kept)
and report cosine similarity and relative L2 error per (query, head).

Protocol mirrors xpv4_real_peel.py / bench_spear_kv_evict.py: real post-RoPE KV,
causal split at half = S/2, features (S, A, R) built from the PAST view only,
future view used for scoring - strictly causal, zero leakage.

Policies: spear (4.5*S + A + R), tail (4.5*S + A_tail + R with A_tail taken from the
last 64 prefix tokens only - the MFlashKV-style prefill warm-up), h2o (A), streaming
(sink+recent), random, oracle
(oracle ranks by the future mass it is allowed to see - an upper bound, not a policy).

Usage: python real-kv-validation/bench_spear_kv_fidelity.py [dir-with-npz]
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else HERE
LAYERS = ["kv_layer0.npz", "kv_layer12.npz", "kv_layer23.npz"]
KV_SINK = 4
RECENT_WIN = 40
TAIL_TOKENS = 64  # prefill tail used by the MFlashKV-style warm-up policy
GAMMAS = (0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95)  # the aging sweep
POLS = ("spear", "tail", "h2o") + tuple(f"decay{int(round(g * 100))}" for g in GAMMAS) + (
    "mix85_95", "d85+tail", "d90+tail", "streaming", "random", "oracle")


def head_attention(q, k, mask=None):
    """Per-head causal attention probabilities, GQA repeated: returns [Hq, S, S]."""
    S, Hq, D = q.shape
    Hk = k.shape[1]
    rep = Hq // Hk
    k_rep = np.repeat(k, rep, axis=1)
    scale = 1.0 / np.sqrt(float(D))
    out = np.empty((Hq, S, S), dtype=np.float32)
    for h in range(Hq):
        sc = (q[:, h, :] @ k_rep[:, h, :].T) * scale
        if mask is not None:
            sc = sc + mask
        sc -= sc.max(axis=1, keepdims=True)
        e = np.exp(sc)
        out[h] = e / e.sum(axis=1, keepdims=True)
    return out


def main():
    rng = np.random.default_rng(1234)
    for keep in (128, 256):
        print(f"\n=== REAL KV OUTPUT FIDELITY (prefix=1024, keep={keep} = {100.0*keep/1024:.1f}% / {1024/keep:.1f}x) ===")
        agg = {p: [] for p in POLS}
        for fname in LAYERS:
            path = os.path.join(SRC, fname)
            d = np.load(path)
            if "v" not in d.files:
                sys.exit(f"{path}: no v tensor - rerun the CI extraction (extract_kv_ci.py now saves v)")
            q, k, v = d["q"], d["k"], d["v"]
            S = q.shape[0]
            half = S // 2
            mask = np.triu(np.full((S, S), -1e9, dtype=np.float32), k=1)

            att = head_attention(q, k, mask)          # [Hq, S, S]
            past = att[:, :half, :half].mean(axis=(0, 1))   # key received mass (past view)
            future = att[:, half:, :half].mean(axis=(0, 1)) # key future mass (scoring only)
            tail = att[:, half - TAIL_TOKENS:, :half].mean(axis=(0, 1)) # last prefill tokens only

            A = (past / past.sum()) * half
            A_tail = (tail / tail.sum()) * half
            # aging: attention mass received from recent queries weighs more,
            # A_dec[t] = sum over past queries t' of att[t', t] * gamma^(half-1-t')
            # (the offline form of the online loop's A *= gamma each step).
            A_dec = {}
            wv = np.arange(half)
            for gam in GAMMAS:
                wgt = gam ** (half - 1 - wv)
                pw = (att[:, :half, :half] * wgt[None, :, None]).mean(axis=(0, 1))
                A_dec[gam] = (pw / pw.sum()) * half
            Sbin = np.zeros(half, dtype=np.float64)
            Sbin[:KV_SINK] = 1.0
            R = np.zeros(half, dtype=np.float64)
            R[half - RECENT_WIN:] = 1.0
            streaming = np.zeros(half, dtype=np.float64)
            streaming[: keep // 2] = 1.0
            streaming[half - (keep - keep // 2):] = 1.0

            policies = {
                "spear": 4.5 * Sbin + A + R,
                "tail": 4.5 * Sbin + A_tail + R,
                "h2o": A,
                **{f"decay{int(round(g * 100))}": 4.5 * Sbin + A_dec[g] for g in GAMMAS},
                # two-scale: half short (0.85) half long (0.95), no fitted lambda
                "mix85_95": 4.5 * Sbin + 0.5 * (A_dec[0.85] + A_dec[0.95]),
                # the two winners combined: prefill tail mass + recency aging
                "d85+tail": 4.5 * Sbin + A_tail + A_dec[0.85] + R,
                "d90+tail": 4.5 * Sbin + A_tail + A_dec[0.90] + R,
                "streaming": streaming,
                "random": rng.random(half),
                "oracle": future,
            }
            assert set(policies) == set(POLS), (sorted(policies), sorted(POLS))

            # future output reference: [Hq, nq, D] from all prefix keys
            Hq = q.shape[1]
            Hk = k.shape[1]
            rep = Hq // Hk
            k_rep = np.repeat(k[:half], rep, axis=1)   # [half, Hq, D]
            v_rep = np.repeat(v[:half], rep, axis=1)
            nq = S - half
            out_full = np.empty((Hq, nq, q.shape[2]), dtype=np.float32)
            w_fut = att[:, half:, :half]                # [Hq, nq, half]
            for h in range(Hq):
                out_full[h] = w_fut[h] @ v_rep[:, h, :]

            row = {}
            for name, sc in policies.items():
                idx = np.argpartition(-sc, keep - 1)[:keep]
                kk = k_rep[idx]                        # [keep, Hq, D]
                vv = v_rep[idx]
                cos, rel = [], []
                for h in range(Hq):
                    sc_f = (q[half:, h, :] @ kk[:, h, :].T) / np.sqrt(q.shape[2])
                    sc_f -= sc_f.max(axis=1, keepdims=True)
                    e = np.exp(sc_f)
                    w = e / e.sum(axis=1, keepdims=True)
                    out_k = w @ vv[:, h, :]
                    num = np.linalg.norm(out_k, axis=1)
                    den = np.linalg.norm(out_full[h], axis=1)
                    cos.append((out_k * out_full[h]).sum(axis=1) / (num * den + 1e-12))
                    rel.append(np.linalg.norm(out_k - out_full[h], axis=1) / (den + 1e-12))
                cos = np.concatenate(cos)
                rel = np.concatenate(rel)
                row[name] = (float(cos.mean()), float(rel.mean()))
                agg[name].append(cos.mean())
            print(
                f"  {fname:<15s} | " + " | ".join(
                    f"{n} cos {row[n][0]:.4f} rel {row[n][1]:.3f}" for n in POLS
                )
            )
        means = {p: float(np.mean(v)) for p, v in agg.items()}
        print(
            f"  {'MEAN (3 layers)':<15s} | " + " | ".join(f"{n} cos {means[n]:.4f}" for n in POLS)
        )
        aging = [f"decay{int(round(g * 100))}" for g in GAMMAS] + ["mix85_95"]
        best = max(aging, key=lambda n: means[n])
        rank = [
            f"best aging {best} {means[best]:.4f}",
            f"decay90-spear {means['decay90'] - means['spear']:+.4f}",
            f"decay85-spear {means['decay85'] - means['spear']:+.4f}",
            f"spear-h2o {means['spear'] - means['h2o']:+.4f}",
            f"tail-spear {means['tail'] - means['spear']:+.4f}",
            f"decay90-tail {means['decay90'] - means['tail']:+.4f}",
        ]
        if best != "decay90":
            rank.append(f"{best}-decay90 {means[best] - means['decay90']:+.4f}")
            rank.append(f"{best}-tail {means[best] - means['tail']:+.4f}")
        rank += [
            f"d85+tail-tail {means['d85+tail'] - means['tail']:+.4f}",
            f"d90+tail-tail {means['d90+tail'] - means['tail']:+.4f}",
            f"oracle {means['oracle']:.4f}",
            f"streaming {means['streaming']:.4f}",
            f"random {means['random']:.4f}",
        ]
        print(f"  RANK keep={keep} | " + " | ".join(rank))


if __name__ == "__main__":
    main()
