# Archived claims (generated - do not edit)

Generated from `claims_*.json` by `docs/data/gen_claims_md.py`.
Edit the JSON, not this file. Each number is checked against its
`expected_range` by `tests/test_bench_regression.py`.

## `claims_2026-12-18.json` - 2026-12-18 (commit b8b062a)

Machine: local low-end box (saturated) - deterministic claims only; throughput is never claimed from this machine

| metric | value | unit | expected range | command |
|---|---:|---|---|---|
| `cli_text_ratio_readme` | 2.37 | x | [2.0, 2.8] | `bin/xeno.exe t README.md` |
| `cli_text_ratio_license` | 1.65 | x | [1.4, 1.9] | `bin/xeno.exe t LICENSE` |
| `int8_dynamic_ppl_fp32` | 62.357 | PPL | [60.0, 65.0] | `python benchmarks/bench_int8_quality.py` |
| `int8_dynamic_ppl_int8` | 405.782 | PPL | [380.0, 430.0] | `python benchmarks/bench_int8_quality.py` |
| `int8_dynamic_top1_agreement` | 0.0 | fraction | [0.0, 0.05] | `python benchmarks/bench_int8_quality.py` |
| `audio_ratio_t1_2_wav` | 20.07 | % | [19.0, 21.0] | `./xeno_audio t /tmp/t1_2.wav` |
| `audio_ratio_t2_3_wav` | 13.72 | % | [13.0, 14.5] | `./xeno_audio t /tmp/t2_3.wav` |
| `xpv4_mmap_ram_superpage_kib` | 224.0 | KiB | [180, 300] | `python benchmarks/bench_xpv4_int8_mmap_repro.py` |
| `xpv4_mmap_disk_mib` | 86.72 | MiB | [80.0, 95.0] | `python benchmarks/bench_xpv4_int8_mmap_repro.py` |
| `xpv4_clustered_misses` | 0 | count | [0, 0] | `python benchmarks/bench_xpv4_int8_mmap_repro.py` |
| `xnt_linear_ram_pct` | 71.71 | % | [70.0, 74.0] | `python benchmarks/bench_xpv4_int8_mmap_repro.py` |
| `xnt_forward_max_err` | 1.91e-06 | abs | [0.0, 1e-05] | `python benchmarks/bench_xpv4_int8_mmap_repro.py` |

## `claims_2026-12-19.json` - 2026-12-19

Machine: local low-end box (saturated) - deterministic claims only; throughput is never claimed from this machine

| metric | value | unit | expected range | command |
|---|---:|---|---|---|
| `int8_gemv_ppl_8b` | 32.231 | PPL | [30.0, 35.0] | `python benchmarks/bench_int8_ppl.py 8b 8bh` |
| `int8_gemv_ppl_8bh` | 32.141 | PPL | [30.0, 35.0] | `python benchmarks/bench_int8_ppl.py 8b 8bh` |
| `int8_gemv_top1_8b` | 0.891 | fraction | [0.85, 0.93] | `python benchmarks/bench_int8_ppl.py 8b 8bh` |
| `int8_gemv_top1_8bh` | 0.914 | fraction | [0.88, 0.95] | `python benchmarks/bench_int8_ppl.py 8b 8bh` |
| `xeno_unified4k_weight_ratio_qwen05` | 67.21 | % | [64.0, 70.0] | `xeno r qwen05_bf16.raw (169 BF16 tensors >=4096 from Qwen2.5-0.5B-Instruct, 493,961,216 weights)` |
| `xeno_unified4k_weight_memcmp_ok` | 1 | bool | [1, 1] | `xeno r qwen05_bf16.raw (169 BF16 tensors >=4096 from Qwen2.5-0.5B-Instruct, 493,961,216 weights)` |

## `claims_2026-12-24.json` - 2026-12-24 (commit ef34630)

Machine: NVIDIA DGX Spark GB10 (sparks-1), 20-core aarch64, 121 GiB unified, sm_121, CUDA 13.0.88

| metric | value | unit | expected range | command |
|---|---:|---|---|---|
| `bandwidth_read_512MB` | 233.7 | GB/s | [180.0, 280.0] | `/tmp/bw_bench (512 MB, best-of-5)` |
| `neon_decode_128MB` | 8.54 | GB/s | [5.0, 12.0] | `NEON bench 128 MB (xeno_py/xeno_cross.h)` |
| `xpv4_cuda_d128_argmax` | 704246 | argmax | [704246, 704246] | `./xp_d128 (sm_121) SIGMA=0.1 CHUNK=16` |
| `xpv4_cuda_d128_chunk_fraction_sigma01` | 1.158 | % | [1.1, 1.2] | `./xp_d128 SIGMA=0.1 CHUNK=16` |
| `xeno_gpu_top7_vram` | 270.0 | GB/s | [200.0, 320.0] | `./top7 (sm_121)` |
| `xeno_gpu_holder_kv_pruned` | 97.5 | % | [95.0, 99.0] | `./holder_kv (sm_121)` |
| `lfm2_350m_cuda_v3_decode` | 304.5 | tok/s | [200.0, 450.0] | `./xeno_v3_bench /tmp/xeno_lfm_bench/lfm2-350m.xeno 1,1098,5706,803,4481,856 6` |
| `lfm2_350m_pytorch_cuda` | 149.4 | tok/s | [50.0, 200.0] | `torch_lfm2_bench.py (bf16 CUDA, causal_conv1d fallback)` |
| `xpv4_cuda_d128_batch_b4` | 9372.0 | q/s | [7000.0, 12000.0] | `./xp_d128_batch (sm_121, B=4 streams, 1M keys)` |

## `claims_2026-12-25.json` - 2026-12-25 (commit 85d7b57)

Machine: NVIDIA DGX Spark GB10 (sparks-1), 20-core aarch64, 121.7 GiB unified, sm_121, CUDA 13.0.88, driver 580.178.04

| metric | value | unit | expected range | command |
|---|---:|---|---|---|
| `xnt_quick_3shards_ratio` | 66.45 | % | [64.0, 69.0] | `XENO_DGX_Spark.ipynb cell 3 (RUN_MODE='quick', shards 1, 17, 33 of 33) header audit` |
| `xnt_shard01_verify_tensors` | 12 | tensors | [12, 12] | `iter_xnt_tensors('model-00001-of-00033.safetensors.xnt', device='cpu', verify=True)` |
| `xnt_shard17_verify_tensors` | 5 | tensors | [5, 5] | `iter_xnt_tensors('model-00017-of-00033.safetensors.xnt', device='cpu', verify=True)` |
| `xnt_shard33_verify_tensors` | 617 | tensors | [617, 617] | `iter_xnt_tensors('model-00033-of-00033.safetensors.xnt', device='cpu', verify=True)` |
| `xnt_quick_3shards_sha256_mismatch` | 0 | count | [0, 0] | `iter_xnt_tensors verify=True on shards 1, 17, 33 (634 tensors, 8.84 GB BF16)` |

Total: 32 claims.
