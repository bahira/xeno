# Top 10 de ce qui nous manque (incontournable) - tok/s

Établi le 17/12/2026 à partir des audits tok/s (Top 10/25), du run champion et des
notebooks déjà exécutés. Classé par ce qui débloque le plus de chiffres à la fois.
Statut : FAIT (exécuté ici), NOTEBOOK (prêt à lancer sur T4), BLOQUÉ (ressource externe).

| # | Manque | Pourquoi c'est incontournable | Ce qui le tranche | Statut |
|---|---|---|---|---|
| 1 | Un run comparatif unique des kernels | Trois contradictions vivent dans nos docs : lm_head 1.11x vs 0.66x, cuBLAS 1.26x vs 0.54x, Top7 CPU 15.34 vs 1.09-1.84 GB/s. Tant qu'elles sont ouvertes, chaque chiffre cité est contestable. | Un seul processus, mêmes données, même kernel, compteurs VRAM et octets de sortie affichés séparément. | BLOQUÉ par le harnais C (les kernels n'ont pas tous un `main`) - à écrire |
| 2 | SDPA vs eager tranché | C'est le défaut de l'inférence : 1.24x (run du matin) vs 0.49x (run champion), même modèle, même T4. | Même processus, alternance des deux implémentations, 5 repeats, médiane. | NOTEBOOK (`xeno_t4_gaps`) |
| 3 | Graph + boucle maison combinés | On a mesuré le graph (5.28x) et la boucle HF (38 % du temps) séparément, jamais ensemble. C'est la configuration "max tok/s à B=1". | 4 variantes : generate, manuelle sync, manuelle async, graph ; même step_fn. | NOTEBOOK (`xeno_t4_gaps`) |
| 4 | XPv4 sur la sortie attention complète à long contexte | Le repo experiments mesure le probe d'argmax : 30.5x à T=8960 avec rerank FP32. Notre XenoExactKVHead mesure la sortie : 1.0x à 24K, 0.3x à 196K. Les deux sont vrais mais portent sur des choses différentes. | XenoExactKVHead sur vrai KV Qwen à T=2K/4K/8K : temps XPv4 vs dense, cos, survivants. | NOTEBOOK (`xeno_t4_gaps`) |
| 5 | Mode-3 `.xnt` sur T4 | Prédiction falsifiable : ~5 blocks/SM au lieu de 2 => ~2.5x. Jamais mesuré ; l'index est validé en Python. | Run du notebook T4_verify avec un tenseur mode 3 (cellule 5c). | À FAIRE (nécessite un shard .xnt mode 3) |
| 6 | Qwen4 IQ1_S sans High-RAM | Le plus petit quant fait 21.27 GB pour 12.7 GB de RAM : ça tourne en paging, mais le tok/s réel n'est pas mesuré. | Champion avec `QUANT="UD-IQ1_S"` sur T4 standard, sweep n-cpu-moe. | NOTEBOOK (champion mis à jour) |
| 7 | VocabHorizon : substitut ou vérificateur ? | Le fait est mesuré (exact 8/8 pour sa tête INT8, 0/8 vs la tête BF16, 48.36x sur le kernel, 0.33-0.46x sur la vraie tête) mais aucune décision n'est écrite. | Décision documentée. | FAIT ICI : **vérificateur uniquement**, jamais substitut de la lm_head BF16 |
| 8 | Self-speculation en conditions réelles | On a 1.32x à 20 % d'acceptance sur un prompt court. Sur du texte répétitif (code, JSON) l'acceptance peut monter beaucoup. | Gamma 2/4/8 x prompt prose vs répétitif, acceptance et tok/s. | NOTEBOOK (`xeno_t4_gaps`) |
| 9 | Le token HF | Bloque l'essai à blanc D10 et la resynchronisation du dataset `ichibanm/xeno-u-proof-ledger`. | Un `HF_TOKEN` fourni. | BLOQUÉ (secret) |
| 10 | Publication PyPI du CLI | Action publique. | Accord explicite de l'utilisateur. | BLOQUÉ (accord) |

## Ce que le run champion a déjà fermé

- Self-speculation exacte sur GPU : **1.32x** (46.16 vs 27.36 tok/s), exact=True, acceptance 0.2
  (U11 : le vérificateur batché paie).
- Batch : 551.29 tok/s à B=16 = **15.67x** (meilleur débit enregistré).
- Hölder KV 19.25x, VocabHorizon 48.36x, Top7 1.95x, pinned 2.85x, KV exact PASS.
- XenoInfLinear au batch : perd sur 2 vCPU à tous les batchs (0.31-0.50x) - fermé pour la vitesse CPU.

## Notes

- Le manque #1 est le seul qui demande d'écrire du harnais C : c'est le prix pour sortir
  définitivement des contradictions.
- Les manques #2-#4 et #8 sont couverts par `notebooks/xeno_t4_gaps.ipynb`.
