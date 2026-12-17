# TOP 10 must-have, by aspect (Socratic compilation)

> **Status note (2026-12-17):** `v1.0.0` is shipped on GitHub and PyPI (`xenocodec==1.0.0`).
> Shipped & verified milestones: `XPv4Mmap` 1M/2M (`314×` RAM cut, `0` recall misses),
> Dinkelbach exact softmax parity, `XPv4PrivateIndex` (`ortho_seed` FWHT),
> `Qwen4-35B-A3B` `33/33` BF16 shards (`66.32%` on Hugging Face), and the **2026-12-16 Colab T4
> Master Suite** (`docs/data/t4_master_2026-12-16.json`). Open tracking lives in milestone `v1.1` (`#68`, `#69`, `#71`).

Each line is a question and the measured answer that closes it. Nothing here is a
hope: every answer is backed by a run recorded in `real-kv-validation/RESULTS.md`,
`SPEAR-FAST-SLOTS.md`, or the `xeno-llamacpp` notes. Where the answer is "not
measured", it says so.

## Aspect 1 - Retrieval & exactness (XPv4)

1. **Does pruning work on real KV, not just synthetic?** Yes: real Qwen KV, 24,576 keys, 12/1536 chunks opened (0.78%), argmax exact - but only 1.0x at that N.
2. **At what N does the x200 appear?** Only at millions: 8M keys measured 117x-209x; at 24k it is 1.0x.
3. **Is the multiplier stable?** No: the same 1M manifold gave 78.4x one session and 37.5x another. Quote bands, never a point.
4. **Does the manifold structure matter?** No for chunk count: clustered and uniform both open 1 chunk with exact argmax.
5. **Does batching raise the ratio?** At 1M yes (37.5x -> 67.3x at B=8); at 4M no, it falls (104x -> ~53-60x).
6. **Can the index itself be compressed?** Barely: 91.29% (145 -> 133 B/key); the int8 planes are near-incompressible.
7. **Can we pass 8M keys?** Yes via out-of-core `XPv4Mmap` (shipped in `v1.0.0`: `314×` RAM cut — `0.88 MiB` at 1M / `1.75 MiB` at 2M, `0` recall misses); in-RAM remains bounded by host memory.
8. **Is exact softmax feasible?** Yes — Dinkelbach + dual bounds exact softmax parity is implemented and verified (`0` misses).
9. **Can exact search be private?** Yes — secret orthogonal FWHT rotation (`ortho_seed`) is shipped in `XPv4PrivateIndex` and `xeno-xpv4-mcp` (`0/4` drift on real Qwen2.5-0.5B).
10. **What is the biggest evidence gap?** Real KV at scale - real KV is proven exact, not yet scaled.

## Aspect 2 - Dense inference quality

1. **Is there any lossless dense path above 1x?** No: v7 0.59-0.71x, 2-row 0.54x, Top7 0.35-0.42x, bucket 0.04x.
2. **Why?** Two-core Kaby Lake, no VNNI and no AVX512: compressed-domain compute has no hardware to stand on.
3. **What about lossy int8?** Yes: 8b gives 1.02x prefill / 2.10x generation at top-1 0.903. Per-channel x equalization lifts it: 8bs top-1 0.943, 8bsh 0.951 (PPL test, 1.020x / 1.019x).
4. **Is that quality enough?** Closer: 0.951 top-1 and +1.9% PPL with 8bsh (per-channel x, lm_head fp32); without equalization 0.903 top-1 and 5.6e-1 relative logit error.
5. **Does keeping lm_head fp32 help?** +0.019 top-1 (0.922), but generation drops 1.69x -> 1.09x.
6. **Do SPEAR fast activations help?** 2.4x faster as a bare op, but 0.66x in-model (torch overhead) and top-1 0.612.
7. **Where is the int8 win really coming from?** The fused C kernel with 8-row blocking, not the expression.
8. **Next quality lever?** Per-channel activation scaling (done: top-1 0.903 -> 0.951 with 8bsh) and per-token asymmetric x quantization (still open).
9. **VNNI?** Absent here, present on every modern CPU - the code path is worth writing behind `#ifdef` with the AVX2 fallback tested.
10. **Honest ceiling on this machine?** Lossless <=0.71x; lossy 2-2.5x at 0.87-0.90 top-1 (0.94-0.95 with per-channel x equalization, PPL test).

## Aspect 3 - Compression frontier

1. **Does XENO beat the best-ratio codec?** Yes: 66.29% vs lzma-9's 70.34%, at 167-204 MB/s vs 0.9 MB/s (~186x-340x faster encode).
2. **Is that speedup stable?** Ratios are deterministic; speeds swing (186x-340x band).
3. **On a real KV cache?** 69.38% -> 8.33 KB/token, against the paper's 8.09.
4. **On int8 planes?** Near-incompressible: 91.7%.
5. **On int4?** Incompressible: 25.00%.
6. **On the retrieval index?** 91.29% - not a lever past 8M.
7. **Does a contextual mag|sign split help?** ~0.24 point, confirmed on two slices.
8. **10-bit tANS?** 66.07% but about 2x slower decode - a loss for now.
9. **Next real lever?** Block-context modelling of the int8 planes (the 91.7% floor).
10. **Honest floor?** Int8 data is already quantized; XENO's advantage lives on BF16-like data.

## Aspect 4 - Integration & reproducibility

1. **Are our numbers stable?** No: timings swing 1.3-2x with machine load.
2. **Why?** The HF upload shares cores and brute-force BLAS timing varies.
3. **Solution?** One harness running the 10 key benches with medians, upload pinned to Idle.
4. **llama.cpp integration?** Not applied - llama.cpp is not vendored here; the sidecar prototype is.
5. **Custom GGML type or sidecar?** Sidecar is less intrusive and survives upstream bumps (the PHOTON Rebuilt lesson).
6. **Container format?** `.xnt` is already close to `.photon`; 4 KiB alignment and sha256-on-reuse are worth adopting.
7. **Worker protocol?** stdin JSON Lines, as their runtime does - language-agnostic.
8. **HF publication?** All `33/33` shards of `ichibanm/Qwen4-35B-A3B-XENO` are published and `SHA-256` / `memcmp == 0` verified (`66.32%` storage).
9. **Documentation?** `RESULTS.md`, `SPEAR-FAST-SLOTS.md`, `docs/PHOTON-REBUILT-NOTES.md`.
10. **What must never be claimed?** A single-point x200. Bands only.
