# M3 - Video decoder integrity (issue #53)

Done:
- `video/xeno_video.c`, `xv_decode_frame`: validates the three per-channel stream sizes
  (non-zero, `20 + c0 + c1 + c2 <= psz`) before decoding. A corrupt header can no longer
  drive an out-of-bounds read.
- `video/xeno_video.c`, `xv_decompress_plane`: also validates the stream `W,H` against the
  caller's `w,h` and the stream sizes against `len` (previously a mismatched stream could
  overflow the caller-sized work buffer).
- `video/verify_integrity.py` added (assert-based, reproducible).

Verified (old DLL, before the fix): the oversized-stream case produced an
`OSError: access violation` - the out-of-bounds read was real.
Verified (rebuilt DLL): `gcc -O2 -shared -mavx2 -mbmi2 -mfma -I tests video/xeno_video.c -o video/xeno_video.dll -lm`
then `python video/verify_integrity.py` -> PASS (corrupt frames rejected, roundtrip intact,
in-stream bit flips do not crash).

Not checked: in-stream corruption is still undetectable (the frame format has no checksum);
adding one would be a format change and is not done here. The DLL is rebuilt locally and
differs from the committed one.

Residual risk: no checksum means silent wrong pixels on bit flips; only structural
corruption is rejected.
