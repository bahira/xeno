# Top 10 de ce qui nous manque (incontournable) - tok/s

Mis à jour le 17/12/2026 (v2) à partir des audits tok/s, du run champion, du balayage
`experiments`/`cortex`/`xeno-lang` et de l'essai à blanc D10.
Statut : FAIT (exécuté ici), NOTEBOOK (prêt à lancer sur T4), BLOQUÉ (ressource externe).

| # | Manque | Pourquoi c'est incontournable | Ce qui le tranche | Statut |
|---|---|---|---|---|
| 1 | Un run comparatif unique des kernels | Trois contradictions vivent encore : lm_head 1.11x vs 0.66x, cuBLAS 1.26x vs 0.54x, Top7 CPU 15.34 vs 1.09-1.84 GB/s. Chaque chiffre cité reste contestable. | Un seul processus, mêmes données, même kernel, compteurs VRAM et octets de sortie séparés. | BLOQUÉ : le harnais `gemv_bench.c` segfault sous MinGW (même -O0, mono-thread, worker OpenMP de `raw_gemv_blk`) - pas tranché localement |
| 2 | SDPA vs eager tranché | 1.24x (run du matin) vs 0.49x (run champion), même modèle, même T4. | Alternance contrôlée dans un processus, 5 rounds. | FAIT (18/12) : 17.03 vs 13.82 = **1.23x**, reproduit 1.24x - le 0.49x Ǹtait un accident |
| 3 | Graph + boucle maison combinés | Graph 5.28x et boucle HF ~38 % du temps mesurés séparément, jamais ensemble. | 4 variantes, même step_fn (le champion corrigé le fait déjà). | NOTEBOOK (`xeno_t4_gaps` B) |
| 4 | XPv4 sur la sortie attention complète à long contexte | Probe d'argmax 30.5x (experiments, T=8960, rerank FP32) vs sortie complète 1.0x à 24K / 0.3x à 196K (XenoExactKVHead). Les deux mesures ne portent pas sur la même chose. | XenoExactKVHead sur vrai KV Qwen 1K/2K/4K : temps, cos, survivants. | NOTEBOOK (`xeno_t4_gaps` D) |
| 5 | Mode-3 `.xnt` sur T4 | Prédiction falsifiable ~2.5x (occupancy 2 -> 5 blocks/SM), jamais mesurée. | Run du notebook T4_verify avec un tenseur mode 3 (cellule 5c). | À FAIRE (shard mode 3 requis) |
| 6 | Qwen4 sans High-RAM | Le plus petit quant (IQ1_S) fait 21.27 GB pour 12.7 GB de RAM : paging possible, tok/s réel inconnu. | Champion `QUANT="UD-IQ1_S"`, sweep n-cpu-moe. | FAIT (18/12) : IQ2_XXS a tourné sur T4 nue, **15.87 tok/s** à ncmoe=8 (3.50 à 41), prefill 84.17 |
| 7 | VocabHorizon : substitut ou vérificateur ? | Mesuré : exact 8/8 pour sa tête INT8, 0/8 vs la tête BF16, 48.36x kernel, 0.33-0.46x sur la vraie tête. Aucune décision écrite. | Décision documentée. | FAIT : **vérificateur uniquement**, jamais substitut |
| 8 | Self-speculation en conditions réelles | 1.32x à 20 % d'acceptance, une seule config. Le sweep gamma sur texte répétitif peut doubler l'acceptance. | Gamma 2/4/8 x prose vs répétitif. | NOTEBOOK (`xeno_t4_gaps` C) |
| 9 | Resynchronisation du ledger HF | Le token est maintenant validé (compte `ichibanm`, accès lecture OK, dry run : 49 ajouts + 3 fichiers modifiés + 21 distants seuls). | Accord explicite pour l'upload (écriture publique). | BLOQUÉ : accord |
| 10 | Publication PyPI du CLI | Action publique. | Accord explicite. | BLOQUÉ : accord |

## Fermé depuis la v1

- Token HF fourni : whoami OK (`ichibanm`), dataset `ichibanm/xeno-u-proof-ledger` lisible,
  dry run D10 exécuté. La cellule D10 lit le secret Colab `HF_TOKEN`, jamais `getpass`.
- `experiments` auditée : XPv4 vrai Qwen T=8960 = 30.5x exact avec rerank FP32 (probe),
  kernels T4 exacts (tree 25.9x, minp 10.27x, scan 2500x), twin-selectivity x10.6 à 0 ulp,
  XENO decompress compute-bound ~0.4 GB/s ; pièges : dual-bound 6.8-16.6x plus lent,
  int8-seul jamais exact, 42/233 claims pleine échelle.
- `cortex-artificial-cognition` auditée : seul `gguf_xray.py` est réutilisable (testé :
  6.1628 bpw sur un vrai GGUF sans chargement) ; rien pour le tok/s.
- `xeno-lang` : question tranchée - pas "tout plus rapide" (0.66-0.74x in-model en torch),
  mais une brique de kernels exacts pour une boucle C maison (DLL C : 1.70x gén à top-1 0.612).
- Qwen4 : tailles des quants documentées (IQ1_S 21.27 GB le plus petit, shard 2 partagé),
  champion paramétrable et gate assoupli.
- Le run champion : batch 15.67x à B=16 (551.29 tok/s), self-spec 1.32x exacte sur GPU,
  Hölder 19.25x, VocabHorizon 48.36x, pinned 2.85x, KV exact PASS.
