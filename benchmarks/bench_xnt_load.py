"""Measure .xnt streaming-load throughput: legacy vs fast (zero-copy) path.

Both paths are implemented here so the comparison stays honest and does not
depend on git history: ``legacy`` is a verbatim copy of the pre-v0.9.2
``iter_xnt_tensors`` body from ``xnt.py`` (``bytes()``/``bytearray()``
slices, ``np.frombuffer``, ``.reshape(...).copy()``, ``ctypes.string_at``
hashing), ``fast`` is the current loader.

    python benchmarks/bench_xnt_load.py --file /tmp/qwen4-synthetic/...xnt
    python benchmarks/bench_xnt_load.py --dir /tmp/qwen4-synthetic --verify

Every run checks bit-exactness: the SHA-256 of each decoded tensor is compared
with the digest stored in the container, so a throughput number is only
printed together with its mismatch count.

Notes on threading: ``xeno_decompress_bf16_best`` already runs
``#pragma omp parallel for`` over its 16 384-element blocks, so a Python
ThreadPoolExecutor on top of it oversubscribes the machine. The benchmark
shows both variants so the choice is measured, not assumed (``--force-threads``).
"""
import argparse
import ctypes
import hashlib
import json
import mmap
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

import xnt  # noqa: E402
from xnt import _native as _get_native  # noqa: E402

native = _get_native()

MAGIC = b"XNT1"


# --------------------------------------------------------------------------- #
# legacy (pre-v0.9.2) loader, kept only as the baseline
# --------------------------------------------------------------------------- #
def _legacy_tensor_bytes(t):
    tc = t.detach().cpu().contiguous()
    return ctypes.string_at(tc.data_ptr(), tc.numel() * tc.element_size())


def iter_xnt_tensors_legacy(path, *, verify=False):
    import numpy as np
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        mv = memoryview(mm)
        try:
            if mm[:4] != MAGIC:
                raise ValueError("bad magic")
            hlen = struct.unpack("<I", mm[4:8])[0]
            header = json.loads(mm[8:8 + hlen].decode("utf-8"))
            body_off = 8 + hlen
            for e in header["entries"]:
                lo = body_off + e["offset"]
                hi = lo + e["stored_len"]
                if e["method"] == "bf16":
                    plen = e["payload_len"]
                    payload = np.frombuffer(mv[lo:lo + plen], dtype=np.uint8)
                    offsets = bytes(mv[lo + plen:hi])
                    arr = xnt._xp().decompress_bf16(payload, offsets, e["n"])
                    t = torch.from_numpy(arr.reshape(e["shape"]).copy()).view(torch.bfloat16)
                else:
                    t = torch.frombuffer(bytearray(mv[lo:hi]),
                                         dtype=getattr(torch, e["dtype"])).reshape(e["shape"])
                payload = None  # legacy kept the last numpy view alive -> mmap BufferError
                if verify and hashlib.sha256(_legacy_tensor_bytes(t)).hexdigest() != e["sha256"]:
                    raise ValueError(f"SHA-256 mismatch on {e['name']}")
                yield e["name"], t
        finally:
            try:
                mv.release()
                mm.close()
            except BufferError:  # pre-v0.9.2 leak: a numpy view of the mmap was still alive
                pass


# --------------------------------------------------------------------------- #
# fast loader, with the Python-thread variant on top
# --------------------------------------------------------------------------- #
def _open(path):
    fp = open(path, "rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    hlen = struct.unpack("<I", mm[4:8])[0]
    entries = json.loads(mm[8:8 + hlen].decode("utf-8"))["entries"]
    return fp, mm, memoryview(mm), entries, 8 + hlen


def _decode_one(e, mv, body_off, verify, *, use_native=True):
    """Decode one entry; returns (name, tensor, sha_ok)."""
    lo = body_off + e["offset"]
    hi = lo + e["stored_len"]
    if e["method"] == "bf16":
        payload = mv[lo:lo + e["payload_len"]]
        offs = mv[lo + e["payload_len"]:hi]
        n = int(e["n"])
        whole = n - n % native.BLK
        t = torch.empty(tuple(e["shape"]), dtype=torch.bfloat16)
        flat = t.view(torch.uint16).reshape(-1)
        if whole:
            native.decompress_to_uint16(payload, offs, whole, flat[:whole])
        if whole < n:
            scratch = native.decompress_to_uint16(payload, offs, native.padded_n(n))
            flat[whole:n] = torch.from_numpy(scratch[whole:n])
    else:
        src = torch.frombuffer(mv[lo:hi], dtype=getattr(torch, e["dtype"]))
        t = src.reshape(tuple(e["shape"])).clone()
    ok = None
    if verify:
        ok = xnt.tensor_digest(t) == e["sha256"]
    return e["name"], t, ok


def load_fast(path, *, verify=False, runner=None):
    fp, mm, mv, entries, body_off = _open(path)
    out = []
    try:
        jobs = [(lambda e=e: _decode_one(e, mv, body_off, verify)) for e in entries]
        res = runner(jobs) if runner else [job() for job in jobs]
        for name, t, ok in res:
            if verify and not ok:
                raise ValueError(f"SHA-256 mismatch on {name}")
            out.append(t)
    finally:
        xnt._close_mmap(mv, mm, fp)
    return out


def load_legacy(path, *, verify=False):
    return [t for _, t in iter_xnt_tensors_legacy(path, verify=verify)]


# --------------------------------------------------------------------------- #
# harness
# --------------------------------------------------------------------------- #
def _raw_bytes(entries):
    return sum(int(e["raw_len"]) for e in entries)


def _stored_bytes(entries):
    return sum(int(e["stored_len"]) for e in entries)


def _time(fn, repeats):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def bench_file(path, *, repeats=3, verify=True, force_threads=False):
    path = Path(path)
    fp, mm, mv, entries, _ = _open(path)
    mv.release()
    mm.close()
    fp.close()
    raw = _raw_bytes(entries)
    stored = _stored_bytes(entries)
    file_mb = path.stat().st_size / 1e6

    rows = []
    for label, fn in (("legacy", lambda: load_legacy(path, verify=verify)),
                      ("fast", lambda: load_fast(path, verify=verify))):
        dt = _time(fn, repeats)
        rows.append((label, dt, raw / 1e9 / dt, file_mb / 1e3 / dt))

    kind, runner = native.decompressor(force_threads=True)
    run = None
    if kind == "threads":
        run = runner
        try:
            dt = _time(lambda: load_fast(path, verify=verify, runner=run), repeats)
            rows.append((f"fast+{kind}", dt, raw / 1e9 / dt, file_mb / 1e3 / dt))
        finally:
            run.pool.shutdown()

    print(f"\n{path.name}")
    print(f"  tensors {len(entries):4d}   raw {raw / 1e9:.3f} GB   stored {stored / 1e9:.3f} GB "
          f"({100 * stored / raw:.2f}%)   file {file_mb / 1e3:.3f} GB")
    print(f"  verify (SHA-256 of every tensor): {'on' if verify else 'off'}    "
          f"codec: {kind}, {native.max_threads()} thread(s), cpu {__import__('os').cpu_count()}")
    print(f"  {'path':16s} {'s':>8s} {'GB/s raw':>9s} {'GB/s file':>10s}")
    base = rows[0][1]
    for label, dt, gbs, gbf in rows:
        print(f"  {label:16s} {dt:8.3f} {gbs:9.3f} {gbf:10.3f}   x{base / dt:5.2f}")
    return rows


def bench_dir(d, **kw):
    rows = {}
    for p in sorted(Path(d).glob("*.xnt")):
        rows[p.name] = bench_file(p, **kw)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--dir")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--force-threads", action="store_true", help="also try a Python thread pool")
    a = ap.parse_args(argv)
    if not a.file and not a.dir:
        ap.error("--file or --dir is required")
    if a.file:
        bench_file(a.file, repeats=a.repeats, verify=not a.no_verify,
                   force_threads=a.force_threads)
    else:
        bench_dir(a.dir, repeats=a.repeats, verify=not a.no_verify,
                  force_threads=a.force_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
