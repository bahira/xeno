# Contradictions entre les anciens résultats T4 et les récents

Source ancienne : `bahira/xeno-papers` (`XENO_T4_RERUN_2026-12-04.md`,
`XENO_PAPER_CODEX_v3.md`, `XENO_PAPER_CODEX_v2.md`), relue au 17/12/2026.
Source récente : `docs/goal/t4-gpu-results.md`, `docs/goal/t4-xeno61.md`.
Les deux colonnes sont des chiffres consignés ; **aucune n'a été re-mesurée ici**.
Un désaccord de docs n'est pas un désaccord de kernels : chaque ligne reste
UNRESOLVED tant qu'un même kernel n'a pas tourné avec les mêmes compteurs.

| # | mesure | ancien | récent | lecture |
|---|---|---|---|---|
| 1 | Top7-3Bit GPU | 0.209 ms, 222.2 GB/s VRAM, 320.4 GB/s eff | 76.75 GB/s total, 138.7 GB/s cœur (8M) ; 76.01 / 139.0 (32M) | **TRANCHÉ le 17/12** : le kernel de `xeno-gpu` re-mesuré sur T4 donne 222.77 GB/s VRAM / 321.25 eff - l'ancien chiffre est reproduit. Les 76.75 GB/s venaient du décodage seul dans xeno-u, un autre chemin. Les deux sont vrais. |
| 2 | lm_head 151936x896 vs cuBLAS | 1786.5 us vs 1979.8 us = **1.11x plus rapide** (Top15-4Bit) | 2.6433 ms vs 1.7532 ms = **0.66x** (v3 CSR fusionné) | Verdict opposé sur la même forme. Le XENO récent est aussi 48 % plus lent que l'ancien. |
| 3 | cuBLAS en général | q_proj 1.26x plus rapide que cuBLAS (v3 §3.2) | 0.54x (4096²), 0.66x (lm_head), 0.48x vs BF16 brut | Même direction d'écart que #2. |
| 4 | Top7 CPU AVX2 | 15.34 GB/s in-register (v2), 23.88 NT | 1.09-1.84 GB/s | ~10x. GEMV complet vs décodage seul : pas la même chose, mais à réconcilier. |

## Une affirmation depuis démentie

`XENO_PAPER_CODEX_v3` II.1 dit « dépasse les 320 GB/s théoriques ». Le « eff » compte
les octets décompressés, pas la bande passante réelle : le baseline brut du rerun était
97.9 GB/s et cuBLAS atteint 239 GB/s sur T4. Les 3.27x sont donc mesurés contre un
baseline faible. La formulation anglaise « Eff. BF16 BW » du dépôt xeno garde cette
convention ; elle ne devient pas de la bande passante pour autant.

## Ce qui n'a pas d'équivalent ancien

Le LM-head XPv4, `decode_rows` et le streaming `.xnt` n'ont **aucun** chiffre T4 ancien
dans `xeno-papers` : ce sont des mesures nouvelles, elles ne peuvent pas contredire.

## Anciens résultats utiles jamais réutilisés depuis

- Hölder KV fusionné : 97.50 % élagué, recall 100 %, 1.582 -> 0.096 ms (16.5x) - recoupé
  par le 19.60x du dépôt xeno.
- WAVE 3D : 98.61 % élagué, 1536 -> 24.3 MiB, 0 diff (55.7x) - recoupé par 61.86x.
- dp4a exact par buckets 9 bits : Run1 == Run2, max\|dy\| 8.2e-08 ; Kulisch exact 3.140625.
- Hybrid unpack+cuBLAS à B >= 256 : 262.9 us vs WMMA 1245 us (4.7x) - la seule
  architecture qui battait WMMA.
- Moteur INT8 : 16.5k dense, 25.5k MoE en décodage ; plafond TDP 17.6 TFLOPS FP16 /
  21.8 TOPS INT8 qui explique le ~22k.
- Qwen4-35B-A3B GGUF sur T4 : 38.46 tok/s à chaud (10.3 GiB), IQ3 4.19 limité par le PCIe ;
  XENO-Q6/Q8 CUDA cos 0.994-0.9996 à -62/-50 % de VRAM.
- SIGSEGV arena 500/500 (80.7 us/faille, 839x VmHWM) ; JIT W^X 10042 ; ADN 10/10 réparé ;
  CUDAGraph XENO B=1024 15 356 tok/s (-7 % vs FP16).

## Ce qu'il faudrait pour trancher

Un seul run T4, même kernel, mêmes compteurs, qui rejoue les deux versions : Top7 v2.1 et
v2, lm_head Top15-4Bit et v3 CSR, avec les octets VRAM et les octets de sortie affichés
séparément. Le notebook `notebooks/xeno_t4_unused_assets.ipynb` en couvre une partie
(core/cuda), pas les anciens kernels archivés.
