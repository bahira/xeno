"""Shared Windows/POSIX native DLL loader helper."""
import ctypes
import os
import shutil
import sys

_DLL_DIR_HANDLES = []


def ensure_win_dll_dirs(lib_path):
    """Register the library directory and MinGW runtime directory on Windows."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    dirs = [os.path.dirname(os.path.abspath(lib_path))]
    gcc_path = shutil.which("gcc")
    if gcc_path:
        dirs.append(os.path.dirname(os.path.abspath(gcc_path)))
    for d in dirs:
        if os.path.isdir(d):
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(d))
            except OSError:
                pass


def load_cdll(lib_path):
    """Load a ctypes.CDLL cleanly across Windows (with MinGW OpenMP deps) and POSIX."""
    ensure_win_dll_dirs(lib_path)
    try:
        return ctypes.CDLL(lib_path)
    except OSError:
        if sys.platform == "win32":
            return ctypes.CDLL(lib_path, winmode=0)
        raise
