"""Integrity/robustness checks for xeno_video.dll (xv_decode_frame / xv_decompress_plane).

Build first (from the repo root):
    gcc -O2 -shared -I tests video/xeno_video.c -o video/xeno_video.dll -lm

The frame format carries no checksum, so corruption *inside* a tANS stream cannot be
detected; these checks cover what the header can validate: mismatched dimensions,
impossible stream sizes and truncation must be rejected without reading out of bounds.
Run: python video/verify_integrity.py
"""
import ctypes
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "xeno_video.dll"))
u8 = ctypes.POINTER(ctypes.c_ubyte)

lib.xv_encode_frame.argtypes = [u8, ctypes.c_int, ctypes.c_int, u8, u8, ctypes.c_int]
lib.xv_encode_frame.restype = ctypes.c_int
lib.xv_decode_frame.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, u8, u8]
lib.xv_decode_frame.restype = ctypes.c_int
lib.xv_compress_plane.argtypes = [u8, ctypes.c_int, ctypes.c_int, u8, ctypes.c_int]
lib.xv_compress_plane.restype = ctypes.c_int
lib.xv_decompress_plane.argtypes = [u8, ctypes.c_int, ctypes.c_int, ctypes.c_int, u8]
lib.xv_decompress_plane.restype = ctypes.c_int
lib.xv_max_frame.argtypes = [ctypes.c_int, ctypes.c_int]
lib.xv_max_frame.restype = ctypes.c_int


def buf(data):
    return (ctypes.c_ubyte * len(data)).from_buffer_copy(data)


def main() -> int:
    w, h = 64, 48
    raw = w * h * 3
    frame = bytes((x * 7 + y * 13) & 0xFF for y in range(h) for x in range(w) for _ in range(3))
    cap = lib.xv_max_frame(w, h)
    enc = (ctypes.c_ubyte * cap)()
    n = lib.xv_encode_frame(buf(frame), w, h, None, enc, cap)
    assert n > 0, "encode failed"
    payload = bytes(enc[:n])
    dec = (ctypes.c_ubyte * raw)()

    assert lib.xv_decode_frame(buf(payload), n, w, h, None, dec) == 0, "valid frame rejected"
    assert bytes(dec) == frame, "roundtrip mismatch"

    # Header-level corruption must be rejected, never decoded.
    assert lib.xv_decode_frame(buf(payload), n, w, h + 1, None, dec) == -1, "bad dims accepted"
    assert lib.xv_decode_frame(buf(payload), n - 7, w, h, None, dec) == -1, "truncation accepted"
    bad = bytearray(payload)
    bad[13:17] = (0xFFFFFFF0).to_bytes(4, "little")  # csz[0] impossible
    assert lib.xv_decode_frame(buf(bytes(bad)), n, w, h, None, dec) == -1, "oversized stream accepted"
    bad = bytearray(payload)
    bad[13:17] = (0).to_bytes(4, "little")  # csz[0] == 0
    assert lib.xv_decode_frame(buf(bytes(bad)), n, w, h, None, dec) == -1, "empty stream accepted"

    # In-stream bit flips cannot be detected without a checksum: must not crash.
    for off in (25, n // 2, n - 1):
        flip = bytearray(payload)
        flip[off] ^= 0xFF
        lib.xv_decode_frame(buf(bytes(flip)), n, w, h, None, dec)

    # Plane API: same header validation, plus w/h must match the stream.
    plane = (ctypes.c_ubyte * (raw + 64))()
    pn = lib.xv_compress_plane(buf(frame), w, h, plane, raw + 64)
    assert pn > 0, "plane compress failed"
    pblob = bytes(plane[:pn])
    out = (ctypes.c_ubyte * raw)()
    assert lib.xv_decompress_plane(buf(pblob), pn, w, h, out) == raw, "plane roundtrip failed"
    assert lib.xv_decompress_plane(buf(pblob), pn, w, h + 1, out) == -1, "plane bad dims accepted"
    assert lib.xv_decompress_plane(buf(pblob), pn - 4, w, h, out) == -1, "plane truncation accepted"

    print("PASS: header validation rejects corrupt frames, valid roundtrip intact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
