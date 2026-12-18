# Top 10 des prochaines actions, par valeur attendue (16/12/2026)

Classement par « information gagnée par heure dépensée ». `FAIT` = livré et poussé aujourd'hui ;
`TOI` = demande une exécution Colab (je n'ai pas de GPU) ; `BLOQUÉ` = attend une décision.

## 1. Lancer `T4_verify` (mode 3) - FAIT côté notebook, TOI côté exécution

`bahira/xnt-gpu` `e9e571c`. Le correctif d'occupation (`62f19d6`) ne touche que le mode 3 ; le
tenseur déjà mesuré (`in_proj_qkv`) est en mode 1, donc **le temps ne doit pas bouger** : c'est la
prédiction. La cellule 5c balaie les modes pour trouver un tenseur mode 3 à chronométrer.
Falsifie l'hypothèse « occupancy-bound » si le mode 3 ne gagne rien : la piste suivante serait le
range coder lui-même (checkpoint du flux), pas la mémoire.

## 2. Faire tourner Qwen4-35B-A3B UD-IQ2_XXS sur la T4 - FAIT

`notebooks/xeno_qwen4_iq2_t4.ipynb` (nouveau). 23.4 GB en 2 shards, runtime **High-RAM**
obligatoire (12.7 GB ne suffisent pas), build llama.cpp `sm_75` sans `LLAMA_CURL`, sha256 des
shards comparés aux sommes publiées, une génération chronométrée, puis balayage de `--n-cpu-moe`
(48/40/32/24). Répond à « ça tourne et à quelle vitesse » avec des tok/s réels au lieu des chiffres
de la discussion HF. Corrige au passage trois bugs de l'ancienne cellule : `set -e` + `grep -q`
qui tuait le script, `-DLLAMA_CURL=ON` sans en-têtes libcurl, et un `-hf` qui téléchargeait 23 GB
sans vérifier la RAM.

## 3. Relancer le notebook tok/s - FAIT côté notebook, TOI côté exécution

`notebooks/xeno_t4_tokens_per_second.ipynb` (`c110c85`) installe `bitsandbytes` et protège la
cellule NF4. Il manque deux chiffres : NF4 et le décodage spéculatif. Déjà mesuré : SDPA 1.24x
eager, `torch.compile` 0.91x (inutile ici), batch 3.9x à B=4 et 4.55x à B=8 en débit total.

## 4. Rendre `xeno-kv` compilable - FAIT

`bahira/xeno-kv` `e0cad9c` : `xeno_common.h` vendé dans le dépôt, `-mbmi2` documenté. Les ratios
publiés se reproduisent exactement (56.28 %, 73.39 %, 508/512 pages, 0/10 vs 10/10) ; les débits
non. Détail dans `docs/goal/ecosystem-reverify.md`.

## 5. Arrêter d'essayer de xenoifier les modèles déjà quantifiés - FAIT

Mesuré : un GGUF BF16 passe de 994 MB à 663 MB (**66.68 %**), un GGUF Q8 de 832 MB à 833 MB
(**100.04 %**). Le codec compresse des charges BF16 ; un IQ2_XXS n'en a pas. La cible utile est
BF16 ou NF4, jamais un format déjà entropie-compressé. La cellule 6 du nouveau notebook refait la
mesure sur le fichier Qwen4 lui-même.

## 6. Abandonner `xeno-moe` comme levier - FAIT (mesure négative)

Compilé et exécuté : 0.84x / 0.43x / 1.00x / 0.70x, routage Top-2 exact à chaque run. Le 2.20x du
README ne se transpose pas sur cette machine. Ne pas y remettre d'heures sans une mesure GPU qui
montre le contraire.

## 7. Attaquer l'overhead du GEMV fusionné - TOI (besoin d'un GPU)

C'est la seule piste mesurée qui peut dépasser cuBLAS : le décodage va à 135-139 GB/s au cœur mais
le chemin complet perd (0.54x sur 4096², 0.66x/0.48x sur le lm_head réel) à cause de ~0.39 ms de
surcoût hors-cœur sur 67 MB. À instrumenter sur T4 avec des compteurs (pas des chronos muraux).

## 8. XPv4 sur vrai KV : le verdict était trop dur - CORRIGÉ

Le diagnostic du 16/12/2026 montre que les 6 têtes « en désaccord » ont un déficit de score
**nul** : 21 à 86 clés partagent exactement le score maximal, donc le choix est arbitraire mais
pas faux (cosinus 0.999974). Aucune tête ne choisit une clé mesurablement pire. Détail dans
`kv-real.md`. Reste à faire avant de le brancher dans un modèle : refaire la mesure sur d'autres
couches et d'autres positions (une seule couche, une seule position ici), et décider si
`use_int4 = 1` (INT4) tient le même verdict.

## 9. Décision Qwen4 IQ2 (a/b/c) - TRANCHÉE par mesure

Mesuré le 16/12/2026 en lisant seulement l'en-tête GGUF du shard 1 par requête HTTP range
(16 MB au lieu de 11.9 GB) : sur 911 tenseurs, **0.597 % des octets sont F16/BF16**
(70.78 MB de BF16 + 0.07 MB de F16), le reste étant IQ2_XXS 28.0 %, IQ2_XS 26.2 %,
IQ2_S 17.4 %, Q4_K 8.4 %, IQ3_XXS 6.9 %, Q6_K 3.6 %, Q5_K 2.9 %, Q8_0 2.7 %, IQ4_NL 2.4 %,
F32 0.8 %.

Conséquence : le codec XENO n'a rien à compresser dans IQ2 - le sidecar sortirait à ~100 %,
comme mesuré sur le Q8 (100.04 %). IQ2 est une **cible runtime** (tok/s, VRAM), pas une cible
XENO. Le test est refait par `notebooks/xeno_t4_decisions.ipynb` (cellule D1), et la règle de
verdict y était fixée d'avance (< 2 % -> rien à compresser).

## 10. Resynchroniser le dataset HF `ichibanm/xeno-u-proof-ledger` - DÉBLOQUÉ (CI)

Le token HF est désormais un secret du repo (`HF_TOKEN`) et la synchro passe par le workflow
`.github/workflows/hf-ledger.yml` : chaque run imprime d'abord un essai à blanc (identité,
liste des fichiers distants, taille locale de `docs/`), et l'upload ne part que si on le
dispatche avec `confirm_upload=true` :

```
gh workflow run hf-ledger.yml --repo bahira/xeno -f confirm_upload=false   # dry run
gh workflow run hf-ledger.yml --repo bahira/xeno -f confirm_upload=true    # sync
```

Plus besoin de Colab ni de `getpass` : la cellule D10 de `notebooks/xeno_t4_decisions.ipynb`
reste comme historique de la solution manuelle.

---

## Ce qu'il ne faut pas faire

- Ne pas re-mesurer les tok/s absolus d'une VM Colab à l'autre : seuls les ratios se transposent.
- Ne pas ajouter de kernel avant d'avoir le résultat du point 1 : deux optimisations empilées sans
  mesure ne disent plus laquelle a payé.
- Ne pas retenter la publication PyPI de `tools/xeno_cli.py` sans accord explicite : c'est une
  action publique et irréversible.
