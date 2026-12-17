# Qwen2.5-0.5B de bout en bout sur T4 avec XENO

Source : `notebooks/xeno_qwen05_end_to_end_t4.ipynb` exécuté sur Colab T4 (14.56 GiB,
sm_75, torch 2.14.1+cu130, transformers 5.24.1, numpy 2.4.6), `bahira/xeno` à `24d9365`.
Tous les chiffres sortent des cellules, aucun n'est estimé.

## Baseline dense (BF16 sur T4)

Prompt de 28 tokens : prefill **779 ms**, décodage **18.44 tok/s**, VRAM de pointe
**967 MiB**. 16 tokens gloutons de référence consignés.

## Sidecar XENO sur les vrais poids : 72.54 %, bit-exact

**169 tenseurs**, 942.2 -> 683.5 MiB (**72.54 %**), `exact=True` partout via `rehydrate()`
- ce n'est pas un ratio annoncé, c'est une comparaison `uint16` avec l'original. Les
meilleurs tenseurs sont les `v_proj`/`k_proj` (73.2-74.2 %), les `down_proj` à 71.8 %.
C'est le même chiffre que le hook llama.cpp (72.54 %), ce qui se recoupe.

## XENO de bout en bout : -690 MiB de VRAM, mais 0.16x en vitesse

168 couches remplacées (lm_head exclu), poids empaquetés 682.5 -> 494.6 MiB.
**VRAM 958.3 -> 268.3 MiB** (-72 %) : le gain mémoire est réel et mesuré.
En vitesse : prefill 357 ms (deuxième appel, donc à chaud - non comparable au 779 ms),
**décodage 2.96 tok/s = 0.16x** du dense. Le décodage hôte par token domine.

**Les tokens ne sont pas identiques : première divergence à l'index 0.** C'est attendu et
important : les poids empaquetés sont bit-exacts, mais les logits ne le sont pas (l'ordre
d'accumulation et la précision diffèrent de cuBLAS BF16). Bit-exact sur les poids
n'implique pas bit-exact sur la sortie.

## LM-head certifié VocabHorizon sur la vraie tête : exact pour la tête quantifiée, pas pour le modèle

Tête 151936 x 896, 8 vrais états cachés :

- argmax exact **8/8** et top-10 exact **8/8** contre les logits denses du moteur lui-même ;
- **0/8** d'accord avec l'argmax du modèle BF16 ;
- élagage **5.5-31.4 %** (moyenne 15.29 %, 104k-144k lignes évaluées sur 151 936), aucun fallback.

Deux lectures. Le moteur est exact pour sa propre tête INT8, pas pour la tête flottante :
la quantification INT8 retourne le gagnant d'un argmax à 152K voies. Et sur la vraie tête
Qwen il n'élague que 15 %, là où la tête synthétique clusterisée du banc en élaguait 80.94 % :
la vraie tête est moins clusterisable. Le kernel CUDA fusionné, lui, atteint 99.79 % mais
avec une tolérance `delta` (28 nats) et des bornes par page de 64 lignes - ce n'est pas la
même garantie.

## KV exact sur le vrai cache : PASS

Couche 12, T=28, 2 têtes KV : top-1 **2/2**, cos **0.99999999 / 1.00000004** (1.0 à
l'arrondi près), 28 vecteurs survivants sur 56 évalués. C'est la première fois que cette
gate est verte sur du vrai KV - les deux runs précédents échouaient sur des bugs de harnais.

## Verdicts

- Sidecar sur vrais poids : **PASS**, 72.54 %, bit-exact.
- VRAM : **PASS**, 958.3 -> 268.3 MiB.
- Vitesse de bout en bout : **FALSE**, 0.16x en décodage.
- Parité de tokens dense/XENO : **FALSE** (divergence dès le premier token) - bit-exact sur
  les poids, pas sur les logits.
- LM-head certifié : **PASS** pour l'exactitude interne, **FALSE** comme substitut de la
  tête BF16 du modèle (0/8).
- KV exact réel : **PASS**.
