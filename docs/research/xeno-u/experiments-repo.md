# bahira/experiments - ce qui est utile pour nous

Clone `d495a7b` (2026-12-17). Laboratoire CPU reproductible : compression de poids,
index d'attention XPv4, Plato's Key, + 56 expériences scientifiques. Chaque chiffre vient
d'un run ; les négatifs sont gardés. Tous les chiffres ci-dessous sont copiés des docs du repo.

## Utile pour le décodage / tok/s

1. **XPv4 sur vraies Q,K,V Qwen2.5-0.5B, T=4096-8960, B=16** (`docs/G-2-xpv4-longer-context.md`,
   `docs/J02-int4-vs-int8.md`) : l'argmax XPv4 en int8 pur donne 4/16 hits, **16/16 avec rerank
   FP32** (`min_cos` 1.0000, `dlogZ` 6e-5), speedup B=16 **30.5x à T=8960** (31.5x en int8), contre
   ~3.5x à T=4096 : le pruning paie de plus en plus avec le contexte. L'échec int8 est
   indépendant de T. L'int4 sans rerank est 0/16 ; avec rerank 16/16.
2. **Kernels exacts mesurés sur T4** (`docs/J-T4-gpu-results.md`, `notebooks/nb_t4_all.*`,
   `nb_j37_gpu_latency.*`) : scan 2500.03x (L_inf 6.02e-07), min-p 10.27x (masque identique),
   tree attention 25.90x, RMSNorm Triton 2.07x (le papier disait 5.39x - kernel non tuné), Amdahl
   1.82x. Chaque speedup porte un invariant fini.
3. **Twin selectivity J-55** (`docs/J-batch12-goal-ideas.md`) : Dinkelbach pruné sur 1M de
   ratios bilinéaires - lambda = brute à **0 ulp**, 4 itérations, 31.7 % de blocs, **x10.6** :
   le premier vrai speedup d'un pruning exact.
4. **I-06** (`docs/I-06-l3-vs-dram-result.md`) : la décompression XENO reste plate à ~0.4 GB/s
   quand le raw tombe de 5.81 à 2.99 GB/s (L3->DRAM) : elle est **compute-bound par le range
   decoder**, pas memory-bound. C'est la raison structurelle pour laquelle le codec-in-decode
   ne peut pas gagner en tok/s.
5. **Plato's Key** : cos 0.9968 base<->instruct (top-8 99.8 %), **0.99999 sur de vrais états
   cachés Qwen à D = 64/128/256**, 0.854 cross-famille, 0.62 sur images IRM encodées.

## Pièges documentés (négatifs)

- **Dual-bound pruning kernel** : 6.8-16.6x plus lent que la force brute - la borne coûte plus
  qu'elle ne rapporte (`docs/J03-dual-bound.md`).
- **XPv4 int8-seul n'est jamais exact** : M-02 a essayé 5 variantes (marge, échelle par
  dimension, probe FP32...) - la meilleure reste 4/16 ; l'erreur int8 est un biais de sélection
  (winner's curse), pas un offset constant (`docs/M02-int8-exact.md`, `M02-int8-probe.md`).
- **XPv4 exact au coût int8 via shortlist top-K** : 16/16 hits mais jamais plus rapide que
  l'int8, et K=16 donne 0/16 sur un second jeu de données.
- **Consolidation honnête** (`docs/CONSOLIDATION-39-PAPERS.md`) : sur 233 claims de papier
  confrontés aux runs, 42 atteints, 67 écarts documentés, 6 écarts silencieux, 109 non testés -
  les mécanismes d'exactitude se reproduisent, les chiffres de tête (latences, speedups)
  presque jamais à échelle réduite.
- **XENO vs ZipNN** : ratio 0.6664 vs 0.6661 (égalité) et ZipNN plus rapide (296 MB/s) - le
  gain de ratio XENO ne vaut que contre zstd/lzma.

## Conditions d'usage

Tout est CPU-only dans ce repo sauf les kernels T4 des notebooks ; les chiffres XPv4 viennent
d'un harnais qui mesure le probe d'argmax (pas la sortie attention pondérée complète).
