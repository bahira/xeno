"""Exercise the standalone SPEAR KV cache (xeno_kvcache_* in core/bf16/xeno_loopkv_v2.c)
on real Qwen2.5-0.5B KV-cache tensors (post-RoPE q, k AND v from extract_kv_ci.py).

Protocol (incremental, strictly causal - mirrors xpv4_real_peel.py's split):
  - prefix half of the sequence is fed token by token: each query attends the cache,
    then its KV pair is appended; the cache evicts only when full (online policy);
  - the future half is measured only: its queries attend the frozen cache and the
    output is compared (cosine, per query) against a full cache with the same prefix.
  - the full cache also checks xeno_kvcache_attention against a numpy softmax.

Policies compared (same code path, different parameters):
  spear = xeno_kvcache_new(keep, D, sink=4, recent=40)   -> 4.5*S + A + R
  h2o   = xeno_kvcache_new(keep, D, sink=0, recent=0)    -> A only
  lru   = xeno_kvcache_new(keep, D, 0, 0, policy=LRU)     -> pure recency baseline
  tail  = xeno_kvcache_new(keep, D, sink, recent, TAIL)   -> 4.5*S + A_tail + R

Usage: python real-kv-validation/test_kv_cache_spear.py <libloopkv.so|.dll> [npz-dir] [--quick]
"""
import ctypes
import os
import sys
import numpy as np

LIB = sys.argv[1]
SRC = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
QUICK = "--quick" in sys.argv
LAYERS = ["kv_layer0.npz", "kv_layer12.npz", "kv_layer23.npz"]
KV_SINK = 4
RECENT_WIN = 40
N_FUTURE = 16

lib = ctypes.CDLL(LIB)
F, FP = ctypes.c_float, ctypes.POINTER(ctypes.c_float)
SZ = ctypes.c_size_t
lib.xeno_kvcache_new.restype = ctypes.c_void_p
lib.xeno_kvcache_new.argtypes = [SZ, SZ, SZ, SZ, ctypes.c_int]
lib.xeno_kvcache_free.argtypes = [ctypes.c_void_p]
lib.xeno_kvcache_len.restype = SZ
lib.xeno_kvcache_len.argtypes = [ctypes.c_void_p]
lib.xeno_kvcache_evictions.restype = SZ
lib.xeno_kvcache_evictions.argtypes = [ctypes.c_void_p]
lib.xeno_kvcache_append.restype = SZ
lib.xeno_kvcache_append.argtypes = [ctypes.c_void_p, FP, FP]
lib.xeno_kvcache_attention.restype = SZ
lib.xeno_kvcache_attention.argtypes = [ctypes.c_void_p, FP, FP]


def fptr(a):
    return a.ctypes.data_as(FP)


def softmax_ref(q, K, V):
    s = (K @ q) / np.float32(np.sqrt(q.shape[0]))
    s -= s.max()
    p = np.exp(s).astype(np.float32)
    p /= p.sum()
    return p @ V


fails = 0
for keep in (128, 256):
    if QUICK and keep != 128:
        continue
    print(f"\n=== SPEAR KV CACHE on real KV (keep={keep} = {100.0*keep/1024:.1f}% of the prefix) ===")
    head_cos = {}
    cos = {"spear": [], "h2o": [], "lru": [], "tail": [], "infl": [], "hyb": [], "decay": []}
    for layer, fname in enumerate(LAYERS):
        if QUICK and layer != 0:
            continue
        d = np.load(os.path.join(SRC, fname))
        if "v" not in d.files:
            sys.exit(f"{fname}: no v tensor - rerun the CI extraction (extract_kv_ci.py saves v)")
        q, k, v = d["q"], d["k"], d["v"]
        S, Hq, D = q.shape
        Hkv = k.shape[1]
        group = Hq // Hkv
        half = S // 2
        future_idx = np.linspace(half, S - 1, N_FUTURE).astype(int)
        for hq in range(Hq):
            if QUICK and hq != 0:
                continue
            K = np.ascontiguousarray(k[:, hq // group, :])
            V = np.ascontiguousarray(v[:, hq // group, :])
            Q = np.ascontiguousarray(q[:, hq, :])

            full = lib.xeno_kvcache_new(S, D, KV_SINK, RECENT_WIN, 0)
            spear = lib.xeno_kvcache_new(keep, D, KV_SINK, RECENT_WIN, 0)
            h2o = lib.xeno_kvcache_new(keep, D, 0, 0, 0)
            lru = lib.xeno_kvcache_new(keep, D, 0, 0, 1)
            tail = lib.xeno_kvcache_new(keep, D, KV_SINK, RECENT_WIN, 2)
            infl = lib.xeno_kvcache_new(keep, D, 0, 0, 3)
            hyb = lib.xeno_kvcache_new(keep, D, KV_SINK, RECENT_WIN, 4)
            decay = lib.xeno_kvcache_new(keep, D, KV_SINK, RECENT_WIN, 5)
            assert full and spear and h2o and lru and tail and infl and hyb and decay
            out = np.empty(D, dtype=np.float32)
            for t in range(half):
                lib.xeno_kvcache_attention(full, fptr(Q[t]), fptr(out))
                lib.xeno_kvcache_append(full, fptr(K[t]), fptr(V[t]))
                for h in (spear, h2o, lru, tail, infl, hyb, decay):
                    lib.xeno_kvcache_attention(h, fptr(Q[t]), fptr(out))
                    assert lib.xeno_kvcache_len(h) <= keep, "cache exceeded its capacity"
                    lib.xeno_kvcache_append(h, fptr(K[t]), fptr(V[t]))
            assert lib.xeno_kvcache_len(spear) == keep
            assert lib.xeno_kvcache_evictions(spear) == half - keep, lib.xeno_kvcache_evictions(spear)

            for t in future_idx:
                ref = softmax_ref(Q[t], K[:half], V[:half])
                of = np.empty(D, dtype=np.float32)
                lib.xeno_kvcache_attention(full, fptr(Q[t]), fptr(of))
                err = float(np.max(np.abs(of - ref)))
                if err > 1e-4:
                    print(f"  FAIL attention vs numpy layer {layer} head {hq} t {t}: max err {err:.2e}")
                    fails += 1
                den = np.linalg.norm(ref) + 1e-12
                for name, h in (("spear", spear), ("h2o", h2o), ("lru", lru), ("tail", tail), ("infl", infl), ("hyb", hyb), ("decay", decay)):
                    o = np.empty(D, dtype=np.float32)
                    lib.xeno_kvcache_attention(h, fptr(Q[t]), fptr(o))
                    c_ = float(o @ ref) / (float(np.linalg.norm(o)) * den + 1e-12)
                    cos[name].append(c_)
                    if name == "spear":
                        head_cos.setdefault(hq, []).append(c_)
            for h in (full, spear, h2o, lru, tail, infl, hyb, decay):
                lib.xeno_kvcache_free(h)
        print(f"  {fname}: done")

    hm = sorted(float(np.mean(v)) for v in head_cos.values())
    if hm:
        print(f"  per-head spear cos: min {hm[0]:.4f} median {hm[len(hm)//2]:.4f} max {hm[-1]:.4f} spread {hm[-1]-hm[0]:.4f}")
    ms, mh, ml, mt = float(np.mean(cos["spear"])), float(np.mean(cos["h2o"])), float(np.mean(cos["lru"])), float(np.mean(cos["tail"]))
    mdec = float(np.mean(cos["decay"]))
    mi = float(np.mean(cos["infl"]))
    mhy = float(np.mean(cos["hyb"]))
    print(f"  MEAN cos over {len(cos['spear'])} queries | spear {ms:.4f} | decay {mdec:.4f} | decay-spear {mdec-ms:+.4f} | h2o {mh:.4f} | lru {ml:.4f} | tail {mt:.4f} | infl {mi:.4f} | hyb {mhy:.4f} | spear-h2o {ms-mh:+.4f} | spear-lru {ms-ml:+.4f} | tail-spear {mt-ms:+.4f} | infl-spear {mi-ms:+.4f} | hyb-spear {mhy-ms:+.4f} | hyb-tail {mhy-mt:+.4f} | decay-tail {mdec-mt:+.4f}")
    if ms < mh - 0.02:
        print("  FAIL: spear is worse than h2o beyond tolerance")
        fails += 1
    if mdec < ms - 0.02:
        print("  FAIL: decay85 is worse than spear beyond tolerance (item 8)")
        fails += 1

print("\nKV CACHE TEST", "FAILED" if fails else "PASS")
sys.exit(1 if fails else 0)
