"""Privacy-preserving exact search by secret orthogonal rotation (roadmap jewel #3).

The server stores R*K and receives R*Q, where R is a secret orthogonal matrix:
every inner product <RQ, RK_t> = <Q, K_t> is preserved exactly, so the argmax
must be identical. This measures, on the 1M clustered manifold:
  - argmax under rotation vs FP64 on the original (must be exact),
  - chunks opened rotated vs unrotated (the int8 quantisation is NOT rotation
    invariant, so the bound may be slightly looser or tighter),
  - query time rotated vs unrotated.

Usage: python test_xpv4_rotation.py [log2N]
XPV4_DLL overrides the engine path (CI builds the core engine from
core/xpv4/xeno_xpv4.c; the default stays the legacy libxpv4.dll).
Exits 1 when the rotation exactness gate fails.
"""
import ctypes
import os
import sys
import time

import numpy as np

DLL = os.environ.get("XPV4_DLL", r"C:\Users\Yuri\Documents\xeno-repos\xeno-photon\code\libxpv4.dll")
for dep in (r"C:\ProgramData\mingw64\mingw64\bin",):
    if os.path.isdir(dep) and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(dep)
lib = ctypes.CDLL(DLL)
F, FP = ctypes.c_float, ctypes.POINTER(ctypes.c_float)
lib.xpv4_init.restype = ctypes.c_void_p
lib.xpv4_init.argtypes = [FP, FP, ctypes.c_int, ctypes.c_int]
lib.xpv4_query.argtypes = [ctypes.c_void_p, FP, F, FP, FP,
                          ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
lib.xpv4_destroy.argtypes = [ctypes.c_void_p]


def fptr(a):
    return a.ctypes.data_as(FP)


def run(K, V, Q, label):
    N, D = K.shape
    t0 = time.perf_counter()
    hp = lib.xpv4_init(fptr(K), fptr(V), N, 0)
    t_init = time.perf_counter() - t0
    assert hp, "init failed"
    out = np.empty(D, dtype=np.float32)
    mx, arg, ck = ctypes.c_float(), ctypes.c_int(), ctypes.c_int()
    best = 1e9
    for _ in range(20):
        t0 = time.perf_counter()
        lib.xpv4_query(hp, fptr(Q), F(5.0), fptr(out), ctypes.byref(mx), ctypes.byref(arg), ctypes.byref(ck))
        best = min(best, time.perf_counter() - t0)
    lib.xpv4_destroy(hp)
    print(f"{label:10s} build {t_init*1e3:7.1f} ms | query {best*1e3:7.3f} ms | chunks {ck.value}/{N//16} | argmax {arg.value}")
    return best, ck.value, arg.value


N, D = 1 << int(sys.argv[1] if len(sys.argv) > 1 else 20), 64
rng = np.random.default_rng(0)
NC = 4096
centers = rng.normal(size=(NC, D)).astype(np.float32)
K = (centers[rng.integers(NC, size=N)] + 0.02 * rng.normal(size=(N, D))).astype(np.float32)
K[77] = rng.normal(size=D).astype(np.float32) * 3.0
Q = (K[77] + 0.01 * rng.normal(size=D)).astype(np.float32)
V = np.zeros_like(K)

# secret orthogonal rotation R = Q factor of a Gaussian matrix
G = rng.normal(size=(D, D))
R, _ = np.linalg.qr(G)
assert np.allclose(R @ R.T, np.eye(D), atol=1e-5)

t_plain, ck_plain, arg_plain = run(K, V, Q, "plain")
t_rot, ck_rot, arg_rot = run((K @ R.T).astype(np.float32), V, (Q @ R.T).astype(np.float32), "rotated")
exact = int(np.argmax(K.astype(np.float64) @ Q.astype(np.float64)))
print(f"fp64 exact argmax: {exact}")
print(f"plain argmax exact: {arg_plain == exact}   rotated argmax exact: {arg_rot == exact}")
print(f"argmax rotated == plain: {arg_rot == arg_plain}   chunks rotated/plain: {ck_rot}/{ck_plain}   "
      f"query time ratio: {t_rot/t_plain:.2f}x")

gate = (arg_plain == exact) and (arg_rot == exact) and (arg_rot == arg_plain)
print(f"ROTATION GATE: {'PASS' if gate else 'FAIL'}")
sys.exit(0 if gate else 1)
