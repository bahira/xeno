"""Build hook: ship a working shared library on every platform.

The source tree already contains ``xeno_core.dll`` (Windows, prebuilt), but on
Linux/macOS ``xeno_py`` expects ``libxeno_core.so``; the published wheel only
contained the DLL, so ``import xeno_py`` fell back to compiling the header-only
codec with ``gcc`` at import time -- i.e. it failed outright on any machine
without a C compiler. This ``build_py`` hook compiles the same header-only codec
from ``xeno_py/xeno_cross.h`` while the wheel is built and drops the result next
to the Python modules, so the wheel is self-contained.

Fallback: the Python code still tries ``_build`` then a gcc build at import, so a
missing compiler at *build* time degrades gracefully instead of breaking the
wheel.
"""
import os
import platform
import subprocess
import sys

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

HERE = os.path.dirname(os.path.abspath(__file__))
LIBNAME = "xeno_core.dll" if sys.platform == "win32" else ("libxeno_core.dylib" if sys.platform == "darwin" else "libxeno_core.so")


class build_py(_build_py):
    def run(self):
        super().run()
        if sys.platform == "win32":
            return  # the prebuilt DLL is already packaged by package-data
        header = os.path.join(HERE, "xeno_py", "xeno_cross.h")
        target = os.path.join(self.build_lib, "xeno_py", LIBNAME)
        if not os.path.exists(header):
            print("warning: xeno_cross.h missing, cannot build " + LIBNAME)
            return
        cc = os.environ.get("CC", "clang" if sys.platform == "darwin" else "gcc")
        arch = platform.machine().lower()
        cmd = [cc, "-O3"]
        if arch in ("x86_64", "amd64") and not os.environ.get("XENO_FORCE_SCALAR"):
            cmd += ["-mavx2", "-mbmi2", "-mfma"]
        if sys.platform != "darwin":
            cmd.append("-fopenmp")
        cmd += ["-shared", "-fPIC", "-I", os.path.join(HERE, "xeno_py"),
                os.path.join(self.build_lib, "xeno_py", "_xeno_api.c"),
                "-o", target, "-lm"]
        api = os.path.join(self.build_lib, "xeno_py", "_xeno_api.c")
        with open(api, "w") as f:
            f.write('#include "xeno_cross.h"\n')
        try:
            subprocess.check_call(cmd)
        except (OSError, subprocess.CalledProcessError) as exc:
            print("warning: could not build %s (%s); the wheel will build it at "
                  "import time on machines that have a C compiler" % (LIBNAME, exc))
        else:
            print("built " + target)
        finally:
            try:
                os.remove(api)
            except OSError:
                pass


setup(cmdclass={"build_py": build_py})
