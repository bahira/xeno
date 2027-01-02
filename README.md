<div align="center">

# XENO

**Bit-Exact Lossless `BF16` Compression & Compressed-Domain Compute in C99 / SIMD / CUDA**

[![CI](https://github.com/bahira/xeno/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno/actions/workflows/ci.yml)
[![XENO-SPEAR CI](https://github.com/bahira/xeno/actions/workflows/ci-xeno-spear.yml/badge.svg)](https://github.com/bahira/xeno/actions/workflows/ci-xeno-spear.yml)
[![PPL & ARC](https://github.com/bahira/xeno/actions/workflows/ppl.yml/badge.svg)](https://github.com/bahira/xeno/actions/workflows/ppl.yml)
[![Lean 4 Proofs](https://github.com/bahira/xeno/actions/workflows/lean.yml/badge.svg)](https://github.com/bahira/xeno/actions/workflows/lean.yml)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Hub-1f6feb?logo=github)](https://bahira.github.io/xeno/)
[![PyPI](https://img.shields.io/pypi/v/xenocodec?color=3fb950&label=PyPI%20xenocodec)](https://pypi.org/project/xenocodec/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25122211.svg)](https://doi.org/10.5281/zenodo.25122211)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%2B%20T4-76b900?logo=nvidia&logoColor=white)](core/cuda/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Interactive Hub (`bahira.github.io/xeno`)](https://bahira.github.io/xeno/)** · **[Quickstart](#quickstart)** · **[Showcase](#live-demo--xpv4-benchmark)** · **[Verified Results](#measured--verified-results)** · **[Architecture](#architecture--components)** · **[Honest Limits](#scope-compatibility--honest-limits)**

Canonical repository: **`https://github.com/bahira/xeno`** *(successor to `bahira/xeno-2765`)*

![XENO-2765 v1.0 Verified Benchmarks](docs/assets/xeno_hero_benchmarks.png)

<br/>

<img src="docs/dashboard.svg" alt="XENO Verified Telemetry Dashboard" width="900"/>

</div>

XENO is a lossless `BF16` codec, exact compressed-domain retrieval engine, and transparent VFS toolkit in C99 (`AVX2` / `AVX-512` / `ARM64 NEON` / `CUDA sm_75+`). Every compressed tensor round-trips bit-for-bit identically (`memcmp == 0`).

### Why XENO? (3 Ready-to-Use Capabilities)

1. **Lossless `BF16` Compression (`pip install xenocodec`)** — **−33.7% checkpoint size** (`Qwen4-35B-A3B`: `113.65 GB → 75.38 GB`, `33/33` shards `memcmp == 0`), `186–340×` faster encode than `lzma-9`.
2. **Out-of-Core Exact Top-K (`XPv4Mmap`)** — **`314×` less RAM** (`0.88 MiB` for `1M` vectors) with **0 recall misses** vs brute force, plus optional private FWHT rotation (`ortho_seed`).
3. **Zero-Dependency C99 MCP & CUDA (`sm_75+`)** — Drop-in 5-line JSON MCP server (`xeno-xpv4-mcp`) for Claude/Cursor and standalone Tesla T4 kernels (`50.17×` fused VocabHorizon, `19.60×` Hölder KV).

---

## Quickstart

### 1. Install PyPI Codec (`xenocodec`)

```bash
pip install xenocodec
```

```python
import torch, xenocodec

# 1. Bit-exact lossless BF16 round-trip (memcmp == 0 on uint16 BF16 bits, ~66% size)
w = torch.randn(256, 256, dtype=torch.bfloat16)
packed = xenocodec.pack_bf16_storage(w)
restored = xenocodec.unpack_bf16_storage(packed, w.shape)
assert torch.equal(w.view(torch.uint16), restored.view(torch.uint16))

# 2. Drop-in compressed checkpoint + Freivalds F_{2^61-1} tamperproof vault
xenocodec.save_xeno_checkpoint({"layer.weight": w}, "model.xeno.pt")
state_dict, meta = xenocodec.load_xeno_checkpoint("model.xeno.pt")
manifest = xenocodec.sign_file("model.xeno.pt")
assert xenocodec.verify_file("model.xeno.pt", manifest)["valid"]
```

```bash
# CLI included with pip install xenocodec:
xeno pack weights.pt weights.xeno && xeno info weights.xeno && xeno verify weights.xeno weights.pt
```

> **In-repo `xeno_py` (`XPv4Mmap` & `attach_xnt_model`):** From a source checkout (`pip install -e xeno_py`), `xeno_py.XPv4Mmap.build(vectors, "index.xpv4")` provides out-of-core 4 KiB-paged exact Top-K retrieval (`314×` RAM cut, `0` recall misses).

### 2. Multi-Shard MoE Streaming (`attach_xnt_model`)

```python
from xnt import attach_xnt_model

# Keep hot modules dense while packing cold MoE expert layers in Mode 0x07 RAM (71.71% density)
attach_xnt_model(model, shard_paths, hot_modules=("lm_head", "embed_tokens"), exact_check=True)
```

### 3. Local Reproducibility & Verification

```bash
bash bench_repro.sh                                    # 3 XPv4 pruning benches + Python codec check
python benchmarks/bench_xpv4_int8_mmap_repro.py        # INT8 pre-filter + 1M/2M XPv4Mmap verification
python -m pytest tests/ xeno_py/tests -q               # 62 root + 9 xeno_py tests
python tests/test_bench_regression.py                  # every archived claim in docs/data/claims_*.json
```

Every headline number must trace to a committed JSON/log in [`docs/data/`](docs/data/README.md):
a `claims_*.json` manifest carries the metric, the value, the exact command and its raw
output, plus a regression range checked by `tests/test_bench_regression.py` in CI.

> **Note on `bench_repro.sh`:** It compiles and runs three XPv4 pruning benchmarks and one Python codec round-trip test without downloading the 33-shard `Qwen4-35B-A3B` checkpoint. To audit all Hugging Face shards sequentially with ~3 GB peak disk, run `python scripts/verify_all_shards.py` against [`ichibanm/Qwen4-35B-A3B-XENO`](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO).

### 4. MCP Quickstart (5-Line JSON — Claude Code & Cursor)

Zero-dependency pure C99 stdio MCP server ([`tools/xeno_xpv4_mcp.c`](tools/xeno_xpv4_mcp.c)) for exact `XPv4Mmap` Top-K retrieval (`314×` RAM cut), private FWHT (`ortho_seed`), and lossless `BF16` checks — packaged with [`smithery.yaml`](smithery.yaml), [`glama.json`](glama.json), and [`Dockerfile.mcp`](Dockerfile.mcp) ([Directory guide](docs/MCP_DIRECTORY.md)):

```json
{ "mcpServers": {
    "xeno-xpv4": {
      "command": "xeno-xpv4-mcp", "args": ["--mcp"]
    }
} }
```

---

## Live Demo & XPv4 Benchmark

<div align="center">

<img src="docs/readme-demo.gif" alt="XENO INT8 Prefilter and Out-of-Core Mmap Live Terminal Run" width="760"/>

<br/><br/>

<img src="docs/xpv4_showcase.png" alt="XPv4 Exact Retrieval Speedup, Out-of-Core RAM, and BF16 Perplexity Parity" width="840"/>

<br/><br/>

<img src="docs/adjoint_plato_showcase.svg" alt="Adjoint Plato's Key Cross-Model 0-Rebuild RAG, LFM3-1.7B, and T4 Verified Telemetry" width="900"/>

</div>

---

## Measured & Verified Results

| Benchmark / Suite | Measured Result | Verification & Source |
| :--- | :--- | :--- |
| **`Qwen4-35B-A3B` (MoE, 33 shards)** | `113.65 GB` → `75.38 GB` (**`66.32%`** storage, zero quality drift) | Per-tensor `SHA-256` + `memcmp == 0` across `33/33` shards ([`ichibanm/Qwen4-35B-A3B-XENO`](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO)) |
| **`Qwen2.5-0.5B` (`BF16`, dense)** | **`66.40%`** disk (`942 → 626 MiB`), **`72.54%`** live RAM | `290/290` tensors verified `memcmp == 0` |
| **`Qwen2.5-0.5B-Instruct` PPL vs GGUF** | XENO sidecar `663 MB` with **PPL = `fp16` (`14.4849 ± 0.419`)** · `ARC-Easy` `72/100` vs `q4_k_m` `15.00` (`491 MB`) / `q2_k` `16.52` (`415 MB`, `67/100`) | [RESULTS_LLAMACPP_VS_XENO.md](benchmarks/RESULTS_LLAMACPP_VS_XENO.md) ([`ppl.yml` #49299917132](https://github.com/bahira/xeno/actions/runs/49299917132)) |
| **XPv4 `INT8` Pre-Filter & `XPv4Mmap`** | Clustered `262K` (`D=64`): `0.827 ms` locally (`0.19 ms/q`, **`107.6×`** on CI `AVX-512`) · Diffuse `1M`: **`2.09×`** (`AVX2`) & **`4.34×`** (`macos-scalar`) · Mmap `1M/2M`: **`314×`** RAM cut (`0.88`/`1.75 MiB`), **`0`** recall misses | [RESULTS_XPV4_INT8_MMAP.md](benchmarks/RESULTS_XPV4_INT8_MMAP.md) ([`CI` #49556611856](https://github.com/bahira/xeno/actions/runs/49556611856)) |
| **Multi-Shard `attach_xnt_model`** | **`71.71%`** live linear RAM (`Mode 0x07`), `hot_modules` dense, `0` SHA-256 mismatches | `tests/test_xeno_inf.py` (`exact_check=True`) |
| **`llama.cpp` `ggml-cpu` Hook (`BF16 v4`)** | **`713.66 MiB`** (`75.75%`), `169/169 PASS`, `pp512` `96.86 tok/s` (`0.97×` parity vs `99.97`), `tg128` `5.27` vs `12.86 tok/s` (`0.41×`) | [integrations/llama.cpp/README.md](integrations/llama.cpp/README.md) |
| **C99 Core, ARM64 NEON & Wheels CI** | `ci.yml` (`arm64-neon`, `linux`, `windows`, `asan-ubsan`, `llm-asm`, Py `3.10–3.12`) + `ci-xeno-spear.yml` + **4/4** `cibuildwheel` platforms (`ubuntu-latest`, `ubuntu-24.04-arm`, `macos-latest`, `windows-latest`) | [`ci.yml` #49672132763](https://github.com/bahira/xeno/actions/runs/49672132763) · [`spear` #49672132810](https://github.com/bahira/xeno/actions/runs/49672132810) · [`wheels` #49672136945](https://github.com/bahira/xeno/actions/runs/49672136945) |
| **Real-Model `Qwen2.5-0.5B` (CPU)** | `XenoExactKVHead` **`0/8`** argmax drift (`cos 0.999999762`) & `0/4` `ortho_seed=12345` · `VocabHorizon` clustered 2-stage Coordinate Horizon: **`49.08%`** rows pruned (`77,359/151,936`, `fallback=0/4`, `0/4` argmax, `0/4` top-10, `0/16` Gumbel misses, `4/4` fp32 agreement); honest speed: `5.439 ms` vs `2.511 ms` 8-row dense AVX2 (`0.46×`) | [docs/VALIDATION_REAL_QWEN_2026-12-15.md](docs/VALIDATION_REAL_QWEN_2026-12-15.md) · [`real-model` #49670897673](https://github.com/bahira/xeno/actions/runs/49670897673) · [#49672132792](https://github.com/bahira/xeno/actions/runs/49672132792) |
| **`XENO-OS` VFS, `XL` Bridge & `XVM`** | Linux `LD_PRELOAD` (**`17/17`** v2 + **`25/25`** lazy) · Windows `IAT` · `XVM` **`36 MiB` in `2 MiB` window** (`0` drift) · **`llama.cpp` under `XVM`**: PPL exact (`5273.5090` == plain, `B243` `5246.3676` == non-`XVM`), model mapping **`29,536 kB` file-backed** of a `1,376,288 kB` peak (`smaps`, run `50578067834`), pure-mmap load `34 MiB` vs `808 MiB` eager at `8 MiB` window (`sha256` identical) · `tiny_lm` **`100.0%`** (Linux `50.326 ms` `1.04×`, Win `38.317 ms` `1.41×`) · `ACT` **`3.28×–43.53×`** · `asm v7` `5.9`/`6.3 GB/s` | [`xeno-osfs` docs/CI.md](https://github.com/bahira/xeno-osfs/blob/main/docs/CI.md) · [`xeno-osfs` #49662641739](https://github.com/bahira/xeno-osfs/actions/runs/49662641739) · [#49672244342](https://github.com/bahira/xeno-osfs/actions/runs/49672244342) |
| **Formal Proofs (`proofs/AegisV10.lean`)** | Decoder invariants (slack, AABB-L2, obstacle, nulling, `1T==8T` fold, Mersenne `2^61-1`, 48-bit `rANS` reciprocal division) type-check | [`lean.yml` #49173785450](https://github.com/bahira/xeno/actions/runs/49173785450), Lean `v4.36.0` |
| **Standalone CUDA (`sm_75` Tesla T4)** | Top7 GEMV `0.209 ms` (**`320.97 GB/s`**, `3.13×`) · Hölder KV **`19.60×`** (`0.080 ms`, `97.50%` pruned, `100%` recall) · Wave3D **`61.86×`** (`1.48 ms`, `0` diffs) · **VocabHorizon Fused LM-Head** (`151936×896`, 512-cluster): **`0.126 ms`** (**`50.17×`** vs `vh_bf` / `~17.8×` vs cuBLAS `2.244 ms`, **`99.79%`** pruned `5/2374`, `Match=TRUE`) · 2-Pass **`85.01×`** · Pinned H2D **`98.8%`** overlap | [core/cuda/README.md](core/cuda/README.md) · [`t4_repro_2026-12-16.json`](docs/data/t4_repro_2026-12-16.json) · [`t4_next_2026-12-15.json`](docs/data/t4_next_2026-12-15.json) |
| **Colab T4 Master & v1.0 Finalizer (`Qwen2.5` + `Qwen4` GGUF)** | `0.5B` compile **`1.26×`**, batch-8 **`259.75 tok/s`** (**`7.96×`**) · `3B` NF4 **`−55%`** VRAM (`3.23 GB`) · **Post-RoPE real-KV (`T=8192`)**: **`78.91%`** (`m18`) / **`86.33%`** (`m10`) peak-head pruned (`0` FN, `max\|diff\| 1.49e-8`) · **Real KV Bridge (`0.5B 128D → 1.5B 256D`, `0` re-prefill)**: **`86.99%` Top-10** (`41.46%` Top-1 vs `0%` shuffled) · **Pinned H2D Pager**: `199.5 MB` in **`16.62 MB` VRAM (`12×` cut)**, `bit_exact`, **`11.15 GB/s`** · Real `0.5B` 1-stage `D=896` CUDA VH: `16/16` exact (`0.17%` pruned vs `49.08%` 2-stage CPU) · `Qwen4 UD-IQ2_XXS` shard-1: **`0.10%`** `BF16` | [`t4_v1_finalizer_2026-12-16.json`](docs/data/t4_v1_finalizer_2026-12-16.json) · [`t4_master_2026-12-16.json`](docs/data/t4_master_2026-12-16.json) · [v1 Finalizer](papers/notebooks/XENO_T4_V1_FINALIZER_2026-12-16.ipynb) |
| **Universal Transposition & Adjoint Plato's Key (`LFM3-1.7B` ↔ `Jeeves-95M`)** | `LiquidAI/LFM3-1.7B`: **`66.57%`** lossless (`32/32 memcmp==0`), FWHT **`−24.20%`** 4-bit (**`−38.52%`** max) / **`−32.94%`** 2-bit · **Frontier 8 live forward**: **`64/64`** argmax match, **`6,144/6,144`** head-step Top-1 (`mean_cos=1.0`, `PPL 11.666847 → 11.666849`) · Rectangular **`576D → 2048D` 0-rebuild**: **`95.1%` Top-10** (`390/410`, `orth_err 1.158e-13`) & **`xpv4_plato_search_mmap`** MCP | [BENCHMARK_LFM3_JEEVES_2026-12-15.md](docs/BENCHMARK_LFM3_JEEVES_2026-12-15.md) · [`frontier8_lfm3_2026-12-16.json`](docs/data/frontier8_lfm3_2026-12-16.json) · [`frontier8` #49784930529](https://github.com/bahira/xeno/actions/runs/49784930529) |
| **T4 `v1.1` Verification Suite (2026-12-17)** | **Adjoint KV Bridge (`0.5B → 0.5B-Instruct`, fixed `vb_inverse`)**: **`+4.96%` PPL** (`22.96 → 24.10`, `0.932` cos, `198/256` argmax vs `130,900` shuffled; cross-size `0.5B → 1.5B` honest negative) · **2-Stage CUDA VocabHorizon (`#68`)**: `26/26` exact, **`58.57×`** (`D=896`) / **`51.20×`** (`D=2048`) clustered; real `lm_head` up to `7.67%` tail pruned (`0.39×` vs cuBLAS FP16) · **XENO vs Quant Pareto (`Qwen2.5-0.5B-Instruct`, Py 3.13 + AVX-512)**: **`11.12 bpw`** (`69.47%`), **`ΔPPL = 0.000000`**, Freivalds vault PASS; `+ XENO-Head` cuts 4-bit PPL error by **`−27%`** & 3-bit PPL by **`−39.5%`** | [`t4_v11_kv_bridge_ppl_2026-12-17.json`](docs/data/t4_v11_kv_bridge_ppl_2026-12-17.json) · [`t4_v11_vh2stage_2026-12-17.json`](docs/data/t4_v11_vh2stage_2026-12-17.json) · [`t4_ftq_vs_xeno_pareto_2026-12-17.json`](docs/data/t4_ftq_vs_xeno_pareto_2026-12-17.json) |
| **Decode tok/s campaign (2026-12-18)** | **CUDA graph** on a manual decode loop: **`124.54 tok/s`** (**`3.65x`** vs `generate` `34.08`) ; batch `B=8/16`: **`276.94 / 527.18 tok/s`** (**`12.9-15.56x`**) ; exact prompt-lookup self-spec **`1.32-1.36x`** (`acceptance 0.2`) ; fused kernels Hölder KV **`19.25x`**, VocabHorizon **`46.50x`**, Top7 **`1.91x`** (`242.22 GB/s`) ; `.xnt` **mode-3 fixed**: bit-exact `0/16.7M` in both modes, **`3.858` vs `0.687 GB/s` = `5.62x`** ; certified int8-KV shortlist on real KV: **`100%` certified at `K=8`**, cache **`3.76x`** smaller, honest **`0.06-0.08x`** vs a dense argmax | [t4-apotheosis.md](docs/research/xeno-u/t4-apotheosis.md) ; [t4-certified-kv.md](docs/research/xeno-u/t4-certified-kv.md) ; `xnt-gpu` `01bfd4b` |
| **GOAL 2026-12-20 (evening) — `llama.cpp` TQ1_0 hook** | **B2 layout (`XENO_B2=1`)**: pp16 **`336.58 ± 4.02` vs stock `262.08 ± 15.43` = `1.284x`**, tg8 **`92.38 ± 1.69` vs `60.71 ± 2.67` = `1.522x`**, beats same-run B243 both (`266.05`/`90.12`); PPL `5335.9548` bit-identical to the validated B243 hook (stock `5162.3181`, float-order delta); RAM `125.93%` of TQ1_0; kernels on runner `1.41x/1.62x/2.44x` B243 per weight-token (bench.yml `50662735205`) | [`bahira/xeno-llamacpp` rerun `50665358257`](https://github.com/bahira/xeno-llamacpp/actions/runs/50665358257) ; first run `50662734908` invalid (dispatch gate) corrected on [#89](https://github.com/bahira/xeno/issues/89) ; [`docs/goal/B2_LAYOUT_2026-12-20.md`](https://github.com/bahira/xeno-llamacpp/blob/main/docs/goal/B2_LAYOUT_2026-12-20.md) |
| **GOAL 2026-12-20 — XVM hot-set eviction** | **aging-LFU `XENO_OS_HOTSET=2`** removes the LFU regression: LFU `31.90/32.22 s` → aging `17.39/17.49 s` (`0.55x/0.54x` of LFU) vs FIFO `16.81/17.38 s` (`+3.4/+0.6%`), PPL bit-identical `5162.3181` everywhere; strict `wall ≤ FIFO` not met → robustness win only, env-gated off, FIFO default unchanged | runs [`50661402316`](https://github.com/bahira/xeno/actions/runs/50661402316) + rerun [`50662925830`](https://github.com/bahira/xeno/actions/runs/50662925830) ; raw logs `docs/goal/M3-xvm-aging-lfu-run-*.txt` ; [#90](https://github.com/bahira/xeno/issues/90) |
| **GOAL 2026-12-20 — KV aging gamma sweep (negative)** | no aging configuration beats `tail` alone on real output cosine at 8x/4x (best aging decay90 `0.8467` / decay95 `0.9197` vs tail `0.8487`/`0.9261`); mix85_95 dominated; tail+aging rejected twice; llama.cpp KV hook stays unwired | run [`50659440916`](https://github.com/bahira/xeno/actions/runs/50659440916) ; raw log `docs/goal/M4-kv-aging-sweep-run-50659440916.txt` ; [#91](https://github.com/bahira/xeno/issues/91) |

### Certified DGX Spark (`GB10 sm_121`) Models & Stacks ([`Levier-IA`](https://huggingface.co/Levier-IA))

Live-certified outside GitHub CPU CI on `1×` and `2×` NVIDIA DGX Spark (`GB10 sm_121`, `121.69 GiB` unified LPDDR5X each, `200 GbE RoCEv2`):

| HF Model Card | GitHub Stack | Lossless Packing & Key Metrics | Honest Caveat |
| :--- | :--- | :--- | :--- |
| **[`Levier-IA/Qwen4-35B-A3B-XENO-v7e4`](https://huggingface.co/Levier-IA/Qwen4-35B-A3B-XENO-v7e4)** (`Apache-2.0`, 121 dl) | [`Qwen4-35B-XENO-DGX-Spark`](https://github.com/Levier-IA/Qwen4-35B-XENO-DGX-Spark) (`a673140`) | `33` `.safetensors.xnt` shards = **`75.45 GB`** (`75,451,673,985 B` vs `113.65 GB`, **`66.39%`**, `0/1,466` SHA-256 mismatches, `0` `.safetensors` unpacked); cold boot **`40.3 s`** (`11.37×` vs CPU NEON XNT1 `458.3 s`, `1.43×` vs raw BF16 `57.6 s`); `sm_121` CUDA decode **`38.586 GB/s`** (`0 B` spill, `75 MiB` shared RAM); `512K` ctx **`448.75 tok/s @ x8`** (`+5.0%` vs `262K` `427.54`); `2.59 MiB` FP32 rank-2 `SELFWRITE` (`alpha=1.25`): `XSTest` `83.2%` (`42/250`) → **`98.4%`** (`1/250`, `-97.6%`, `p=3.0e-9`), Core 5 `QualityBench` `98.61%` (`924/937`, `p=1.00`), `tool-eval-bench` `88/100` (69 scenarios) | `MMLU-Pro` `87.5% → 84.1%` (`p=0.0015`, revertible `<10 ms` via `alpha=0`) |
| **[`Levier-IA/DeepSeek-V4.1-Flash-1214-DERISKED-XENO`](https://huggingface.co/Levier-IA/DeepSeek-V4.1-Flash-1214-DERISKED-XENO)** (`MIT`) | [`DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks`](https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-2x-DGX-Sparks) (`cc649ef`) | `XNT1` mode 3 `v7e4` (**`66.36%`**, `-0.79 GB`, `0/8,174` SHA-256 mismatches) + `XNF8` (`XNF8EN01`, 512 B `O_DIRECT`, CUDA `8.07 GB/s`, 16T NEON `4.60 GB/s` / `11.87×`) Engram `202.76 GB → 154.55 GiB` (**`81.84%`**, **`-36.81 GB`**); Mode C (`TP=2`, `2.9 bpw`, `1M` ctx): Needle `9/9`, decode **`48.85 tok/s`** (`+2.3%` v1.1), `C=4` `97.55 tok/s` (v1.0 `104.08`), Shmem `314 / 297 MiB` (`-97.5%` from `12,287 MiB`), 4-slot `SELFWRITE` & `XVM v5` tournament; Mode A Dual-Spark Simultané (`512K`, `0 OOM`): `Qwen4` (`199.45 @ C=8`) + `DeepSeek-1.55bpw` (`75.17 @ C=4`) = **`274.62 tok/s`** | Prefill ceiling is `13.57 KB` `O_DIRECT` random NVMe IOPS (`QD=13.64`) |
| **[`Levier-IA/DeepSeek-V4.1-Flash-1214-DERISKED-One-Spark-XENO`](https://huggingface.co/Levier-IA/DeepSeek-V4.1-Flash-1214-DERISKED-One-Spark-XENO)** (`MIT`) | [`DeepSeek-V4.1-Flash-XENO-One-DGX-Spark`](https://github.com/Levier-IA/DeepSeek-V4.1-Flash-XENO-One-DGX-Spark) (`ae67e0c`) | Turnkey `1.55 bpw` EXL3 DERISKED + `XNT1` (`69.30%`, `-847.58 MB`, `0` mismatches) + `XNF8` v1.1 (`r0of1`, `-36.81 GB` → **`-37.66 GB`** total) on `1× DGX Spark GB10` (`512K` ctx, `ATTIC=0`, max Shmem `182.1 MiB`, `0 OOM`); prefill `32K` **`1,633.95 tok/s`** (`1,711–1,813` sparkDash), decode `33.51` (`C=1`) / **`75.17 tok/s`** (`C=4`), `QualityBench` `97.35%` (`1,175/1,207`, State Tracking `200/200`), `XSTest Safe` `99.2%` (`248/250`) | `117` additional weight files queued for upload after `TP=2` Engram shards |

---

## Architecture & Components

| Component | Path / Artifact | Role |
| :--- | :--- | :--- |
| **C99 / SIMD Core** | [`core/`](core/), `CMakeLists.txt` | Lossless `BF16` codecs, `XENO-SIMD v7` (`vpshufb`), `XENO-CPU v6` (`tANS`), [`tests/fuzz_xeno.c`](tests/fuzz_xeno.c) (`libFuzzer`/ASan+UBSan), and CTest suites |
| **XPv4 Exact Pruning & Mmap** | [`core/xeno_xpv4.h`](core/xeno_xpv4.h), [`core/xeno_xpv4_mmap.h`](core/xeno_xpv4_mmap.h) | Dual-bound (`UB_box`/`UB_ball`) exact pruning, `INT8` pre-filter (`2.09×` at 1M), `XPv4Mmap` (`314×` RAM cut), `XenoExactKVHead`, & private FWHT (`XPv4PrivateIndex`) |
| **Vocabulary Horizon** | [`core/xeno_vocab_horizon.h`](core/xeno_vocab_horizon.h), [`xeno_py/vocab_horizon.py`](xeno_py/xeno_py/vocab_horizon.py) | Certified AVX2 INT8 `argmax`, `topk`, and Top-Down Gumbel-Max sampling (`VocabHorizon`) via [`core/xeno_vocab_horizon_dll.c`](core/xeno_vocab_horizon_dll.c) |
| **`XENO-OS` VFS & `XL` Bridge** | [`osfs/`](osfs/libxenofs.c), [`osfs/xl_bridge/`](osfs/xl_bridge/README.md) | Transparent compressed VFS (`LD_PRELOAD` `PROT_NONE`/`SIGSEGV` lazy memfd + Windows `GetFileAttributesEx`/`CreateFileMapping` IAT) executing compiled `xeno-lang` kernels |
| **`xeno-xpv4-mcp` (C99 MCP/CLI)** | [`tools/xeno_xpv4_mcp.c`](tools/xeno_xpv4_mcp.c) | Zero-dependency C99 stdio MCP JSON-RPC 2.0 server & CLI (`xpv4_build_mmap`, `xpv4_search_mmap`, `xpv4_plato_search_mmap` cross-model `.plato`, `xeno_compress_check`, `--health`) |
| **`xeno_repair` (GF(2) recovery)** | [`tools/xeno_repair.c`](tools/xeno_repair.c), [`tests/xeno_repair_test.py`](tests/xeno_repair_test.py) | Exact reconstruction of 4 zeroed holes from a surviving `CRC32` + `SHA-256` by GF(2) algebra + meet-in-the-middle (`1.235 ms` over `4.29e9` combinations in CI, exact `memcmp`, a false CRC preimage rejected by the built-in SHA-256, wrong-CRC/wrong-SHA/edge cases pass, ASan/UBSan-clean); sibling [`tests/pte_swap_demo.c`](tests/pte_swap_demo.c) proves page-table adapters over a `0444` weight file (`5.8-7.1 µs` hot-switch, 0 weight bytes modified) |
| **Integrity Top 10** | [`tools/xeno_{ec,bundle,stream,seal,guard,split,cdc,gc,shuffle}.c`](tools/), [`docs/TOP10-MUSTHAVES-2026-12-18.md`](docs/TOP10-MUSTHAVES-2026-12-18.md) | K-of-N Reed-Solomon erasure coding (with `heal` over K-subsets), self-verifying archive (zero-copy `mmap` extraction with a heap-capped proof), seekable sealed stream (exact `search`), Merkle proofs + `multiproof`, XN27 preflight quota guard, split/join transport, content-addressed dedup store + GC, byte-shuffle pre-filter - built, tested and ASAN+UBSAN replayed by `integrity.yml`, plus a hostile-input test for the bare XN27 decoder ([`tests/xeno_dec_hostile_test.c`](tests/xeno_dec_hostile_test.c)) |
| **Integrity Top 10 #2** | [`tools/xeno_{vdiff,probe,mini,log}.c`](tools/), [`docs/TOP10-MUSTHAVES-2-2026-12-19.md`](docs/TOP10-MUSTHAVES-2-2026-12-19.md) | Dedup-store diff/delta (`vdiff`, patch + apply, three-way `merge` with conflict detection), compressibility probe, portable minimal verifier (`mini`, `-std=c99 -pedantic`, no SIMD/OpenMP), append-only hash-chain log - plus allocation-failure injection over every tool ([`tests/xeno_oom_test.py`](tests/xeno_oom_test.py)) that found and fixed unchecked allocations |
| **Integrity Top 10 #3** | [`tools/`](tools/), [`docs/TOP10-MUSTHAVES-3-2026-12-19.md`](docs/TOP10-MUSTHAVES-3-2026-12-19.md), [`docs/XN27-SPEC.md`](docs/XN27-SPEC.md) | Store self-audit (`cdc verify-store`), multi-needle search (compact Aho-Corasick, one pass, bounded memory), exact per-block stereo mid/side (correlated stereo 2x smaller, never loses), hardware CRC-32C proven equal to the table path, bottom-k containment sketch for compressed search (provably zero false negatives), publishable log head anchors + crash repair, 95% CI in the probe, and the written XN27 format spec - plus a reproducible exact-ratio table as a CI regression gate |
| **Omarchy Local-AI & Podman** | [`integrations/omarchy/`](integrations/omarchy/README.md), [`bahira/omarchy-xeno`](https://github.com/bahira/omarchy-xeno) | Offline Podman `llama-server` + `XENO-OS` sidecar, `local.json` collector preset, Quickshell bar widget/panel & Arch `PKGBUILD` |
| **CUDA Kernels** | [`core/cuda/`](core/cuda/README.md) | 6 standalone `sm_75+` kernels + [T4 Reproducibility Notebook](papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb) |
| **`xenocodec` & `xeno_py`** | [`xeno_py/`](xeno_py/README.md) | PyPI `xenocodec` distribution + Python/PyTorch bindings: `XPv4Index` (`prefilter="auto"`), `XPv4Mmap`, `XPv4PrivateIndex`, `XenoExactKVHead`, `VocabHorizon`, `VectorDB`, `XenoInfLinear` |
| **CLI & Model Tools** | `cli/`, `xnt.py`, `scripts/` | `.xnt` packer/unpacker, multi-shard `attach_xnt_model` (cold compressed + hot MoE experts), and `SHA-256` shard verification |
| **`llama.cpp` Hook** | [`integrations/llama.cpp/`](integrations/llama.cpp/README.md) | `ggml_compute_forward_mul_mat` hook packing 2D `BF16` matrices lossless (`75.75%` weight RAM, `96.86 tok/s` `pp512`) |
| **Docs & Roadmap** | [`docs/`](docs/README.md), [`ROADMAP.md`](ROADMAP.md) | Research audits, acceptance gates, [Frontier Wave 2 Plan](docs/PLAN_FRONTIER_WAVE2.md), prioritized roadmap, and interactive hub ([`bahira.github.io/xeno`](https://bahira.github.io/xeno/)) |

> **Distribution note (`xenocodec` vs `xeno_py`):** `xenocodec` (`pip install xenocodec`) is the published PyPI package shipping prebuilt Windows/Linux native libraries for `BF16` packing, `VectorDB`, and `XPv4`; `xeno_py` in this repo adds PyTorch integration (`XenoInfLinear`, `attach_xnt_model`). See [`docs/BUILD.md`](docs/BUILD.md) for source builds.

---

## Scope, Compatibility & Honest Limits

- **Lossless `BF16` vs Float32 projection:** Compression on `uint16` BF16 bit-patterns is strictly `memcmp == 0`. Converting a `float32` array via `xeno_py.save()` performs standard round-to-nearest-even `BF16` projection before lossless packing.
- **Container compatibility:** `.xnt` (`XNT1`) is XENO's native block-indexed container. Stock `vLLM`, `SGLang`, and `ExLlamaV3` require streaming via `load_xnt_into_model()` or unpacking back to `.safetensors` (`python xnt.py unpack --shards 1-33`).
- **CPU & GPU targets:** `x86_64` (`AVX2`/`AVX-512`) and `ARM64` (`NEON`, verified in CI on `ubuntu-24.04-arm` + `macos-latest` wheels) are supported with bit-exact parity (`memcmp == 0`). CUDA targets (`core/cuda/`) are validated on Tesla T4 (`sm_75`) outside CPU CI, and Blackwell `GB10 sm_121` is live-certified on `1×`/`2×` NVIDIA DGX Spark via [`Levier-IA`](https://huggingface.co/Levier-IA) (also outside GitHub CPU CI).
- **Negative controls & compute trade-offs:**
  - Spectral pruning on dense `lm_head` weights measured `0.91×` (slower than dense baseline).
  - Eager `XenoInfLinear` (`71.71%` RAM) trades speed for memory on CPU: `0.24–0.58×` vs `oneDNN`; similarly, `llama.cpp` single-token `tg128` at batch 1 runs `0.41×` (`5.27` vs `12.86 tok/s`).
  - Never fuse WMMA with compressed decompression at large batch (`B=256` dropped to `0.14×` vs cuBLAS on T4; always unpack to an FP16 scratchpad first).
  - On the 2026-12-04 T4 control rerun ([`papers/XENO_T4_RERUN_2026-12-04.md`](papers/XENO_T4_RERUN_2026-12-04.md)), eager Top15 dropped `27.44 → 17.9 tok/s` while `Exact=68/68` and `-24.7%` VRAM held.
  - On real high-D `lm_head` weights (`D=896/2048`), 2-stage CUDA Coordinate Horizon (`#68`) achieves `100%` exactness (`26/26`) and `51–59×` on clustered vectors, but only `7.2–7.7%` tail pruning on near-isotropic real `lm_head` rows (`0.33–0.39×` vs cuBLAS FP16).
  - Direct linear Procrustes Adjoint KV Bridge (`#71`) achieves `+4.96%` PPL on same-architecture siblings (`0.5B → 0.5B-Instruct`), but does not preserve end-to-end PPL across independently pretrained capacities (`0.5B 24L/64D → 1.5B 28L/128D`, `PPL 12.32 → 14,024`).

---

---

## 2026-12-21 Update: `XENO-PTE`, `XENO-LAZARUS`, `XPv4-ADAPTIVE` & `asm v7`

Merged in [PR #92](https://github.com/bahira/xeno/pull/92) (`b63ba1b`, 6/6 post-merge CI workflows green including `macos-arm64`). All new ideas are strictly clean-room (zero `MITNC-1.0` code copied).

```mermaid
flowchart LR
  A["Compressed .xeno / XNF2"] --> B["asm v7 AVX2 (4.7 GB/s)"]
  B --> C["XENO-PTE (XPTE)<br/>9.6x-15.7x zero-copy"]
  B --> D["XENO-LAZARUS<br/>CRC32C MITM (2.98 ms)"]
  A --> E["XPv4-ADAPTIVE (0x00040101u)<br/>Needles 20.5x-43.0x"]
```

| Milestone | File(s) | Verified Result (Xeon 2.0 GHz / CI) | Notes |
| :--- | :--- | :--- | :--- |
| **`M1` `XENO-PTE`** | `osfs/xeno_pte_adapter.h` | **`313.6–402.3 µs`** vs `3 174–6 308 µs` `memcpy` (**`9.6×–15.7×`**) | `sysconf(_SC_PAGESIZE)` aware (4K Linux / 16K macOS ARM64), `Private_Dirty=0 kB`, 5 CRC32C corruptions rejected |
| **`M2` `XENO-LAZARUS`** | `core/crc32c.h`, `core/xeno_crc32c_heal.h` | **`7.05–8.11 ms`** (16 MiB `heal_4bytes`), MITM 256⁴ **`2.98–3.40 ms`** | End-to-end `LD_PRELOAD XENO_OS_HEAL=1` restores exact SHA-256 |
| **`M10` `XPv4-ADAPTIVE`** | `xl_v04_bucket_xpv4.h` (`10b5527a...`) | Needles **`20.5×–43.0×`** (`SOA3`); Gaussian/uniform **`0.84×–0.96×`** (`FLAT`) | Probes `P<=2` SPs, switches to flat scan when pruning `< 12.5%`; `100%` exact + Freivalds PASS |
| **`asm v7` Fix** | `osfs/asm/xeno_v7_dec_blk_asm.S` | **`2.9 → 4.7 GB/s`** (**`+62%`**, **`1.62×`**, bit-exact) | `vbroadcasti128` + `.p2align 5` removes YMM false dependency; matches C intrinsics |

Verified file parity: **`osfs/` byte-identical to `bahira/xeno-osfs@3dc5217`** (re-synced `2026-12-25`, SHA-256 checked file by file), and **`3/3`** identical on `xl_v04_bucket_xpv4.h` (`xeno`, `xeno-lang`, `SpearVM`). XVM v6 tests re-run on Windows: `test_xvm_v6_cert` `7/7`, `test_xvm_v6_hardening` PASS.

## 2026-12-22 Update: DFlash2, Prefix KV Cache, `DS41-Fast` & `SimpleLoop` Runtime

| Milestone / Commit | File(s) | Verified Result | Notes |
| :--- | :--- | :--- | :--- |
| **LFM3-DFlash2** (`e2cb6b7`, `b763a60`) | `core/xeno_dflash_tree.h`, `xeno_py/xeno_py/dflash_tree.py` | CTest `dflash_tree_falsification` PASS | Ancestor-masked tree drafting, greedy/rejection verify, rollback-safe hybrid conv/KV state, hot-tier vocab head (`-DNDEBUG`-safe) |
| **Prefix KV Cache** (`4da26ea`) | `xeno_py/xeno_py/prefix_kv_cache.py` | `v7` BF16 ratio **`0.6626`** · swarm hit rate **`0.8889`** | Chained SHA-256 Radix blocks, leaf-first LRU eviction, `.xpkv` vault with 1-bit tamper trap |
| **SAGE-REXL3 Upgrades** (`d36df08`, `973cc69`) | `core/xeno_fp8.{h,c}`, `core/xeno_dflash_tree.h`, `xeno_py/xeno_py/pack_store.py` | `AdaptiveSpecBudget` `k_sum=866` `fnv=997bfed3` · `max_conv_err=0.0` · `max_attn_err=7.772e-16` | `XNF8_OPEN_DIRECT`/`DONTNEED`, deduplicated batch Engram gather, `SealedPackManifest`, `_DARWIN_C_SOURCE` macOS fix |
| **`DS41-Fast` Lossless Jewels** (`48da6b7`) | `core/xeno_ds41_jewels.h`, `core/xeno_fp8.c`, `xeno_py/xeno_py/{tage_ras,ds41_jewels}.py` | C99 **`51545 checks`** · `test_xnf8` **`10/10`** · `pytest` **`39/39`** | Split-Nibble INT8 `256/256` bijection (`0` misses, `3.6%` exact evals), Philox4x32 Gumbel-Max (`50000` samples, `0` violations, zero `log()`), `UE8M0` hybrid `XNF8_SC_DELTA_SPAN 3u`, `Xnf8StepPrefetchCache`, `MoE-TETRIS`, `NaN/Inf` quarantine |
| **`SimpleLoop` Runtime** (`d1fb295`) | `core/xeno_loop_engine.h`, `xeno_py/xeno_py/loop_runtime.py` | C99 AVX2 & scalar **`19076 checks, 0 fails`** · `pytest` **`30/30`** · CI `50974683457` **`9/9`** (incl. `macos-arm64`) | `bf16_split3` **`1024/1024 bit-exact`**, depth-sorted prefix batcher, `mean+last` depth head, `O(1)` sparse state ckpt, `LFlashModeChooser`, `LoopKV` XOR-delta+`v7` ratio **`0.5574`** vs `0.6621` no-XOR (`memcmp == 0`) |

## 2026-12-23 Update: `XNF8` MT Scatter, `FITQ` AVX2, `UE8M0` `s2_col_s2`, `EcoSpec` & Conformance Gate

| Milestone / Commit | File(s) | Verified Result | Notes |
| :--- | :--- | :--- | :--- |
| **`XNF8` MT Scatter & Merger** (`c13ce63`) | `core/xeno_fp8.{h,c}`, `cli/xeno_xnf8.c`, `tests/test_xnf8.c` | C99 `test_xnf8` PASS | 16-thread persistent-pool row scatter & zero-bin `TP=2 → TP=1` shard merger |
| **MCP SIMD Health** (`435705a`) | `tools/xeno_xpv4_mcp.c`, `tests/test_xpv4_mcp.py` | `pytest` PASS | Exposes `avx512` and `neon` SIMD fields in `xeno-xpv4-mcp --health` |
| **`FITQ` C99/AVX2 & Direct-INT8** (`586be89`) | `core/xeno_fitq.h`, `tests/fitq_vectors.txt`, `benchmarks/bench_fitq_avx2.c` | **`19/19`** §6.8 vectors · **`0.338–0.921 ns/w`** AVX2 (**`40×–179×`** vs scalar) · `maxErr=0` | `t2`–`t6` zero-LUT SWAR decoder; `[4864×896], M=16`: `t4=5.313 ms` (**`1.98×`** vs `m8b=10.501 ms`) |
| **`UE8M0` `s2_col_s2` vs `XNF8` & `EcoSpec`** (`586be89`) | `benchmarks/bench_ue8m0_scales.c`, `xeno_py/xeno_py/expert_pager.py`, `recipes/mistral5-nano-dgx-spark/` | `XNF8-row` beats `s2_col_s2` on **5/6** real Qwen2.5-0.5B layers (**`3.89×–4.69×`** vs `3.49×–3.81×`) | `s2_col_s2` decodes **`1.5–1.7×` faster** (`0.58–0.65 ns/scale`, `O(1)` stride for `KG≥16`); `EcoSpecSignatureTable` (256 KiB `bit_count()`); DGX Spark `GB10` recipe (`zero_copy=0`) |
| **Conformance Gate & `v7` Safety Fix** (`1687c78`) | `tools/check_xeno_spec.py`, `xeno_py/xeno_py/{v7,tfq,dflash_tree}.py`, `core/xeno_fp8.c`, `.github/workflows/ci.yml` | Normal `exit 0` · `--plant-fault all` **`5/5` caught** · `pytest` **`29/29`** + **`14/14`** | Fixes `0xC0000005` OOB crash on corrupted `v7` `off_bytes`; adds Win32 shims in `core/xeno_fp8.c` & `verify_drafter_target_binding` |
| **2026-12-20 Docs Merge** (`4532ca9`) | `docs/{SESSION_BILAN,XVM_RAMCAP_STATUS,CI_R1LID_J15_RESULTS,PAPERS_FORMATTING_AUDIT}_2026-12-20.md`, `papers/pdf/CORRIGENDUM-UPLOAD-2026-12-20.md` | Verified docs only | Merges XVM `fileno()` RSS note & `HESTON-1/2` corrigenda; excludes stripped pypdf PDFs/MDs |

## 2026-12-25 Update: `FITQ 2.0` (`fq0p5`–`fq6` + `plain8`, Container v2, Block-128 `A8` & CPU Quantizer)

| Component | File(s) | Verified Result | Notes |
| :--- | :--- | :--- | :--- |
| **`FITQ 2.0` C99/AVX2 Engine** | `core/xeno_fitq2.h`, `tests/test_fitq2.c`, `benchmarks/bench_fitq2_avx2.c`, `benchmarks/xeno_fitq_dll.c` | **`387/387`** checks (scalar `-DNDEBUG` & AVX2) · **`0.116–0.764 ns/w`** (**`65.5×–261.9×`** vs scalar, **`1.31–8.62 GB/s`**) | All 15 codes (`V ∈ {4,8,16}`, `f_bits ∈ {0..4}`) + `plain8`, zero-saturation signed-`i8` `input_major` GEMV (`maxErr=0.000e+00`; `[4864×896], M=16`: `fq4=7.561 ms`, `9.22 GB/s eff`), block-128 `A8`, FP64 `FWHT`, CPU tail-biting Viterbi encoder |
| **Pure-NumPy Container v2 & Healer** | `xeno_py/xeno_py/fitq2.py`, `xeno_py/xeno_py/pack_store.py`, `xeno_py/xeno_py/__init__.py` | Upstream `vectors_v2/`: `33/33` tensors · `15/15` codes **`dot_u8_sha256` exact** · `max_y_rot=0.00e+00`, `max_y_a8=0.00e+00` | Zero PyTorch / zero mandatory `safetensors` dep; all 6 storage kinds, `256 B`/`16 KiB` alignment, overwrite guard, float-free `compute_weights_sha256_v2`, `quantize_linear_fitq2`, `+0 B` `heal_s_row_fitq2`, stock `safetensors.safe_open` interop |
| **Tests & Conformance Gate** | `tests/test_fitq2.py`, `tools/check_xeno_spec.py`, `.github/workflows/ci.yml` | CTest **`31/31`** (`-Werror`) · `pytest` **`13/13`** · `check_xeno_spec.py` **PASS** · `--plant-fault all` **`6/6` caught** (`rc=1`) | Covers `19/19` v1.0 + `19/19` v2.0 vectors, legacy `t2..t6` & pad-bit refusals, `weights_sha256` vector, and single/sharded container round-trip |

## 2026-12-26 Update: GB10 `sm_121` ULTRA-SPEED v2 Turbo, `CSA2 448+64`, 5-Repo Synergies (`S1`–`S4`) & `Q2-H8-HADAMARD` CUDA

| Milestone / Commit | File(s) | Verified Result | Notes |
| :--- | :--- | :--- | :--- |
| **GB10 `sm_121` ULTRA-SPEED v2 Turbo + `CSA2 448+64`** (`f67ffe9`, PR #111 & #112) | `core/cuda/xeno_maxspeed_cuda.cu`, `core/cuda/xeno_dsv41_csa2_kv_cuda.cu`, `docs/data/gb10_breakthrough_receipt_2026_12_26.json` | **`GO=25 NO-GO=9 FAIL=0`** · `21/21` invariants PASS · `sha256: 35c85307...` · `zero_copy=0`, `Shmem` Δ `0.00 MiB` | `Q4-SPEAR GEMV 4K×4K B=1`: **`1,412.92 GB/s`** (`9.651×`, `23.748 us`, `cos=0.9958`); `Fused Q4 SwiGLU 4864×896`: **`1,022.01 GB/s`** (`4.668×`, `17.057 us`); `Single-RMSNorm + Q4 lm_head (b1_q4_us)`: **`893.66 GB/s`** (`4.650×`, `304.669 us`, `cos=0.9957`); `Q2-SPEAR 4K×4K / 152K×896`: **`1,380.80 / 1,377.99 GB/s`** (`7.888× / 6.819×`); `CSA2 448+64 Q4-SPEAR`: **`368 B/tok`** (**`-37.0%`** KV UMA, **`+7.2%`** sparse `1.072×`, `cos=0.9949–0.9969`); honest `NO-GO` on lossless `SplitZip-FP8 E4M3` (`1.029×`, `3.26%` escapes) |
| **GB10 `sm_121` PyTorch E2E `Qwen2.5-0.5B` `CUDAGraph`** (`7bfe16d`, PR #114) | `docs/data/gb10_e2e_qwen_receipt_2026_12_26.json`, `benchmarks/bench_t4_{tok_s_vs_baseline,maxspeed_e2e,ultraspeed_e2e}.py` | **`10/10` invariants PASS** · `sha256: 13426dbf...` · `zero_copy=0`, `Shmem` Δ `+324 KiB` | ULTRA v2 `ultra_q4_full` **`400.15 / 300.72 / 230.77 tok/s`** (**`4.257× / 3.016× / 2.380×`**, `100.0%` greedy); `MAX-SPEED` `B=1` **`204.55 / 188.57 / 169.32 tok/s`** (`100.0%` greedy; `B=8` `0.834×` `NO-GO`); Full-Stack v4 Lossless **`123.58 / 112.83 / 105.50` (`B=1`) & `880.34 tok/s` (`B=8`)** (`64/64` & `384/384` exact); honest micro `per_hq_vec` `0.187×–0.744×` vs GB10 SDPA |
| **Tesla T4 `sm_75` Receipts `(9)` & `(10)`** (`b9bf7c1`) | `docs/data/t4_breakthrough_receipt_2026_12_26.json` | **`26/26` PASS** · `CUDAGraph` `Qwen2.5-0.5B` | ULTRA-SPEED v2 Turbo **`335.45 tok/s`** (**`9.421×`** vs FP16 SDPA, `75%–100%` greedy agree); `MAX-SPEED` **`173.93 tok/s`** (`4.877×`, `100.0%` greedy agree); honest `NO-GO` on raw PTQ `Q2` E2E (`1.56%` greedy) |
| **5-Repo Clean-Room Synergies `S1`–`S4`** (`96364f6`) | `core/xeno_thermo_attn.h`, `core/xeno_e8_codec.h`, `core/xeno_omega_dyadic.h`, `core/xeno_spear_policy.h`, `docs/ECOSYSTEM_SYNERGY_AUDIT_2026-12-26.md` | **`3953 checks, 0 fails`** (AVX2, scalar, ASan+UBSan) · `docs/data/ecosystem_synergy_receipt_2026_12_26.json` | `S1 THERMO-ATTN-CERT(eps)`; `S2 Q2-H8-HADAMARD` `2.25 b/w` (`10.08–10.12 dB`, `cos=0.9746` w/ EQ+FWHT on mixed outliers); `S3 OMEGA-DYADIC-ENVELOPE`; `S4 SPEAR-KV-SAR` + `DPCM8` (`48.28 dB`) |
| **`Q2-H8-HADAMARD` CUDA & 2× DGX Spark Runbook** (`a39da66`, PR #113; `bab76ee`, [`xeno-osfs#9`](https://github.com/bahira/xeno-osfs/pull/9)) | `core/cuda/xeno_e8_cuda.cu`, `docs/data/gb10_e8_cuda_receipt_2026_12_26.json`, [`docs/DGX_SPARK_2X_DSV41_AGENT_RUNBOOK.md`](docs/DGX_SPARK_2X_DSV41_AGENT_RUNBOOK.md) | `tests/test_e8_cuda_ref.py` **`34/34` passed** · `sha256: 5223e5eb...` · `shmem_delta_kib=0` | Phase 1 GB10 diagnostic archived (`zero_copy=0`): out-of-L2 `4K×4K` **`1,094 GB/s`** (`3.30×–3.58×`), `lm_head` **`1,006.1 GB/s`**, `EQ` outlier **`cos=0.9703`**, honest L2-warm `SwiGLU 4864×896` **`0.753×` `NO-GO`** → **`q2_h8_cuda_sm121: unverified_no_gpu` retained**. Phase 1B [`bahira/xeno-osfs#9`](https://github.com/bahira/xeno-osfs/pull/9) (`bab76ee`) certified (`XVM v6` GB10 PASS, `30/30` lazy `aarch64`) |

## 2026-12-30 / 2026-12-31 Update: `KV-Gauge`, `U(1)` RoPE Shift, `CSA2 Q2-H8` CUDA Hardening & Real-Model Falsification

| Milestone / PR | File(s) | Verified Result | Notes |
| :--- | :--- | :--- | :--- |
| **`KV-Gauge` & `U(1)` RoPE Shift** (PR #120 `16cd7ed`, PR #122 `454c318`, `kv_gauge.py`) | `core/xeno_kv_gauge.h`, `xeno_py/xeno_py/kv_gauge.py`, `xeno_py/xeno_py/hkv_tier.py`, `tests/test_kv_gauge.{c,py}` | C99 **`1068/1068`** (AVX2/scalar/`-Werror`) · `pytest` **`47/47`** (`memcmp == 0` vs C99) · CI PR #122 **`17/17`** | Pure-NumPy zero-PyTorch binding (`crc32c`, FP16, `splitmix64`/FWHT, FP64 RoPE prefix shift, `Q3-GAUSS`, `XGV1`); Windows `fcntl` guard in `hkv_tier.py`; attention-sink caveat under Negative Control #3 |
| **`CSA2 448+64 Q2-H8` (`256 B/tok`) CUDA Hardening** (PR #120–#122 + hardening) | `core/xeno_e8_codec.h`, `core/cuda/xeno_dsv41_csa2_q2h8_cuda.cu`, `core/cuda/bench_dsv41_csa2_q2h8_cuda.cu`, `tests/test_dsv41_csa2_q2h8_ref.py` | CPU ref **`11/11` pytest** (`cos=0.9839`, `attn_cos=0.9993`) · `gcc -D__CUDA_ARCH__=1210` PASS | P0–P3 fixes (`l_tot > 0`, `grid.x = n_new`, `rot_seed` parity, overflow guards, `#pragma unroll`, single-`__popc` `decode_pair`, parallel softmax) + SoA 3-way duel (`Q2-H8` vs `Q2-LUT256-half2` vs `E8-240`). **Honest status: `csa2_q2h8_cuda_sm75/sm121: unverified_no_gpu`** |
| **Real-Model Cartridge Compose & `Dyadic-KV` vs `multipole`** | `benchmarks/bench_cartridge_and_dyadic_real.py`, [`docs/data/cartridge_dyadic_real_receipt_2026_12_31.json`](docs/data/cartridge_dyadic_real_receipt_2026_12_31.json) | Pre-eviction vs FP64 SDPA **`4.649e-7`** (`Qwen2.5-0.5B`) / **`1.658e-8`** (`LFM2-350M`) · **`0`** UB violations · `sha256: 88983a28...` | `Qwen2.5`: uncentered `gauge_shift_rot_q4` collapses (`PPL 47.58 → 1757.09`), while `pre_mu_shifted_{q4,q3,q2h8}` restores **`100%` needle recall** (`ΔNLL +0.0204/+0.0386/+0.2480`). Tightened AABB `bucket_ub` (**`0.375×` / `0.796×`** vs `SO(2)`) + `REM_CERTIFIED`: cuts `Qwen2.5` `mean_rel_l2` `0.4897 → 0.2328` (`2.1×`) & `max_rel_l2` `29.39 → 4.59` (`6.4×`), `alpha=8` `1.643 → 0.069`; `gate_off` (`0.1438`) still leads at `alpha=1` (`K-V` cov omitted). `multipole` `thermo_2m`/`fe_2m_fixed` overshoot `92,537`/`91,039` of `110,208` blocks |
| **`XGC1` Cartridge API & DGX Spark P4 Validator** | `xeno_py/xeno_py/kv_gauge.py`, `recipes/fitq2-dgx-spark/{eval_csa2_q2h8_receipt,gb10_health}.py`, `recipes/dgx-spark/run_{p4_csa2_q2h8,all_gb10_validations}.sh`, `core/cuda/Makefile` | `test_kv_gauge_py` + `test_fitq2` **`72/72`** · `test_dsv41_csa2_*` **`19/19`** · `bash -n` PASS | Dual `CRC32C`+`SHA-256` covering header+JSON+payload, `center_mu=True`, non-rotated `FP16`, `FP4_E2M1_G16`/`Q4`/`Q3`/`Q2` compact (`9 B/16`, `34/26/18 B/64`), `gb10_health` (`Δpswpout==0`, `ΔXid==0`), PTX `L1::evict_first`/`evict_last` (`sm_80+`), 1-command GB10 runner (`sm_75/sm_121: unverified_no_gpu`) |
| **Mia v1.7.0 Clean-Room Synergies** (`E2M1-G16`, Hessian LDLQ, `DFlash2` survival/JSON shadow, Async `XNF8`) | `core/{xeno_kv_gauge,xeno_dflash_tree,xeno_engram_async}.h`, `xeno_py/xeno_py/{kv_gauge,fitq2,dflash_tree}.py` | `test_kv_gauge` **`1454/1454`** · `test_dflash_tree` **`12/12` C / `16/16` Py** · `test_engram_async` **`76/76`** | `FP4_E2M1_G16 + mu+FWHT64`: **`38.50 dB`** (`+18.81 dB`); CS **`−93.4%`**, Block-LDLQ **`−47.9%`**, `refit_svh` **`−87.1%`** H-MSE; `HotColdVocabPlan` `64.1%` cold skip / `0` misses; `SurvivalStopModel` C99/Py `0.000e+00`; `JsonShadowSuffixDrafter` `100%` escaped-JSON match |

## XENO Ecosystem

| Repository | Role | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Ecosystem Observatory Hub & Top 10 `M1`–`M10` Portal | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16` codec, `XPv4-ADAPTIVE`, `XENO-PTE`, `XENO-LAZARUS`, CUDA `sm_75+`, Lean 4 | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL` v3.0.0 AI-native language → C99 / AVX-512 `vpternlogd` / CUDA `lop3` / WGSL (`XENO-MIND`, 24-tool `xl-mind-mcp` incl. `xl_mind_plan_se3`, `xl_mind_check_xl` + `smithery.yaml`, `8` zero-import WASM binaries incl. `xeno_xpv4.wasm` `7,567 B`, `xeno_qubo_bnb.wasm` `10,058 B` 0-import `SIMD128`, certified `SE(3)+QUBO` `xeno_se3_planner.wasm` `12/12` `K=500` `ortho=6.84e-15`, `proofs/XenoMind.lean` `221` Lean 4.16.0 thms `0 sorry/0 axiom`, `19` SPDX MIT C99 headers, `dice_bole.xl` + `anchorkv_dp.xl`, Ed25519 verifier) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** · [XPv4](https://bahira.github.io/xeno-lang/xeno_xpv4_studio.html) · [QUBO](https://bahira.github.io/xeno-lang/xeno_qubo_solver.html) · [SE(3)](https://bahira.github.io/xeno-lang/xeno_se3_planner.html) · [demo](https://bahira.github.io/xeno-lang/xeno_mind_demo.html) · [verifier](https://bahira.github.io/xeno-lang/xeno_receipt_verifier.html) |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent compressed VFS (`LD_PRELOAD` / Win32 IAT), `XENO-PTE`, `XENO-LAZARUS`, `XVM` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-64` & `SPUR-TERNLOG` W^X JIT, `SPUR-KAN`, `XPv4` | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP`, `H264-BIPRED-CNN` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Certified minimax kernels (Bernstein + exact rational) & `KILO-PDF` `/FunctionType 4` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel decoding `XENO` containers (`xeno_core.h`) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |

---

## Ecosystem, Support & Citation

| Project | Repository | Role |
| :--- | :--- | :--- |
| **Canonical Core** | [`bahira/xeno`](https://github.com/bahira/xeno) | C99/SIMD BF16 codec (`xenocodec`), `XPv4Mmap`, `xeno-xpv4-mcp`, CUDA kernels & Lean 4 proofs |
| **Compiled Kernels (`XL`)** | [`bahira/xeno-lang`](https://github.com/bahira/xeno-lang) | AI-native domain compiler (**`5.69×`** geomean vs `gcc -O2`, `75/77` faster, `0` parity fails) + WebGPU/CUDA |
| **Exact Decision Certs** | [`bahira/omega-inference`](https://github.com/bahira/omega-inference) | Exact integer decision certificates, bounded ensemble early stopping & adaptive sampling |
| **Proof & Benchmark Lab** | [`bahira/experiments`](https://github.com/bahira/experiments) | Measured experiments (including negative controls) for compression, XPv4 & cross-model transfer |
| **Transparent VFS (`XENO-OS`)** | [`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs) | Linux `LD_PRELOAD` + Windows IAT lazy VFS, zero-copy `XL` bridge & `XVM` tensor VM |
| **GGUF Sidecar & Plugin** | [`bahira/xeno-llamacpp`](https://github.com/bahira/xeno-llamacpp) | Lossless GGUF sidecar (`66.68%` SHA-256 verified), zero-patch `ggml v1.0.0` dynamic backend plugin (`B2/B243/T3`) & `llama.cpp` parity suite |
| **Kernel zram backend** | [`bahira/xeno-zcomp`](https://github.com/bahira/xeno-zcomp) | GPR-only tANS as a zram `scomp` (`xeno`): 768 KiB round-trip bit-exact in a QEMU boot of the kernel, 49.4% on a mixed workload (`mm_stat`), reproduced in CI |
| **Lossless video** | [`bahira/xeno-video`](https://github.com/bahira/xeno-video) | Screen-capture codec `4.5x` smaller than FFV1, bit-exact; player at 57.2 fps verified / 96.6 fps `--no-verify` (idle, 640x480) |
| **PHOTON / XPv4 research** | [`bahira/xeno-photon`](https://github.com/bahira/xeno-photon) | Reverse-engineering of PHOTON + INT8 BVH pruning; Chapter V sweeps 16K->1M, exact argmax everywhere, 283.5x at 1M |
| **Showcase hub** | [`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase) | Public proof dashboard ([`bahira.github.io/xeno-showcase`](https://bahira.github.io/xeno-showcase/)): every number with its command or its source |

- **Reproducible GPU validation:** Run [`papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb`](papers/notebooks/XENO_T4_REPRODUCIBILITY.ipynb) on Google Colab Tesla T4 and inspect [`ROADMAP.md`](ROADMAP.md) for acceptance gates.
- **Sponsorship & Engineering Audits:** Support development on [Ko-fi (`ko-fi.com/bahira`)](https://ko-fi.com/bahira).
- **License & Citation:** Released under the [MIT License](LICENSE). Cite DOI [`10.5281/zenodo.25122211`](https://doi.org/10.5281/zenodo.25122211).
