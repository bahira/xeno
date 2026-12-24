# Top7 GEMV WGSL on a real WebGPU adapter

`web/xeno_top7_gemv.wgsl` was executed for the first time on a real GPU
(integrated Intel Gen-9, WebGPU in Chromium on Windows) by
`web/top7_gemv_webgpu.html`. The host generates the same weight layout as the C
check (`usecases/part3/xeno_top7_gemv_check.c`): Top7 exponent LUT, 3-bit codes,
sign/mantissa bytes and a CSR exception delta pass.

Correctness is an independent FP64 accumulation over the exact BF16 weights,
not a comparison with the shader's own decode.

| case | weights | exceptions | max abs(dy) vs FP64 | GPU ms | Gweight/s |
|---|---:|---:|---:|---:|---:|
| 64 x 256 | 16 384 | 2.12 % | 4.8e-8 | 0.046 | 0.36 |
| 2048 x 2048 | 4 194 304 | 2.12 % | 2.1e-7 | 0.983 | 4.27 |
| 4096 x 4096 | 16 777 216 | 2.13 % | 3.7e-7 | 4.500 | 3.73 |

Raw numbers: `docs/data/top7_gemv_webgpu.json`. GPU time comes from timestamp
queries around both passes; wall time per GEMV includes submission overhead.

Run it: `python -m http.server` in `web/`, then open
`http://localhost:8765/top7_gemv_webgpu.html` in a WebGPU browser and read
`window.__result`.

Caveats: one integrated GPU on one machine, no BF16 baseline in the same run,
so this is an execution proof plus a throughput order of magnitude, not a
speedup claim.
