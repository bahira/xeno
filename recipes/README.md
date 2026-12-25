# Recipes

Runnable setups for the XENO artifacts, each honest about what works on which
hardware.

| Recipe | Target | What it shows |
|---|---|---|
| [dgx-spark](dgx-spark/README.md) | DGX Spark (GB10, 128 GB unified, Arm64) | inspect the `.xnt` artifact, serve, benchmark, charts, Arm64 status |
| [mistral5-nano-dgx-spark](mistral5-nano-dgx-spark/README.md) | DGX Spark (GB10, `sm_121a`, 128 GB unified) | Mistral 5 Nano (`95B-A7B`) + `spark.cu v9` test protocol, `s2_col_s2` vs `XNF8`, lossless/lossy matrix & GB10 staging rules |
| [fitq2-dgx-spark](fitq2-dgx-spark/README.md) | DGX Spark (GB10, `sm_121`, 128 GB unified, Arm64) | FITQ 2.0 (`fq0p5`–`fq6` + `plain8`) CUDA `__dp4a` kernels (`zero_copy=0`), `vectors_v2` & real checkpoint verification harness |
| [quantization](quantization/README.md) | any machine, from a 16 GB laptop to a 141 GB H100 | which quantization fits which memory budget, how to produce it, and where XENO stops helping |

`quantization/plan.py` answers "what can I run with N GB?" without downloading
anything:

```bash
python recipes/quantization/plan.py --memory 16
```
