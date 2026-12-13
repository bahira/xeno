"""pytest bootstrap for the xeno repo.

Why this file exists
--------------------
``xeno_py`` is a *source tree*, not an installed package: the real package is
``xeno_py/xeno_py/``. When pytest runs from the repo root, ``sys.path`` starts
with the root directory, so ``import xeno_py`` resolves to the *outer* folder
``<repo>/xeno_py`` as an implicit namespace package ("unknown location"), and
``from xeno_py import VectorDB`` fails with::

    ImportError: cannot import name 'VectorDB' from 'xeno_py' (unknown location)

That error only shows up when several test modules run in one session (a
previous module may also have inserted the repo root), which is exactly what
CI does, so the fix is to put ``<repo>/xeno_py`` first on ``sys.path`` once,
before any test module is imported.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.join(_ROOT, "xeno_py")

if os.path.isdir(os.path.join(_PKG, "xeno_py")):
    if _PKG in sys.path:
        sys.path.remove(_PKG)
    sys.path.insert(0, _PKG)

# The compiled CUDA/OpenMP wheels of torch and the MinGW/OpenMP build of the
# codec both ship a libgomp/libiomp: letting both run with the default thread
# count makes the fused kernels 10-50x slower (see tests/test_fused_adamw_binding.py).
# Tests are correctness tests here, not throughput tests, so default to 1.
os.environ.setdefault("OMP_NUM_THREADS", "1")
