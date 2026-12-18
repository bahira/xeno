# weird-silicon : ce qu'on récupère, implémente ou garde comme inspiration

Source : `https://github.com/alesha-pro/weird-silicon` (MIT, 189 stars, créé le 16/12/2026,
Python), lu à distance via l'API GitHub (aucun clone local de travail). C'est le repo du même
auteur que `alesha-pro/llm.asm`, déjà intégré chez nous (`integrations/llm.asm` : notre greffe
BF16/XNF2 sur son moteur NASM).

Cinq expériences « silicium détourné » plus une expérience tuée (TEX-KAN, NO-GO assumé - même
discipline que nos résultats négatifs conservés).

## Triage par projet

### 02-pte-tuning : RÉCUPÉRÉ (xeno-osfs / pager)
Les adaptateurs vivent dans des permutations de pages 4 KiB : fichier de poids 0444,
`mmap(MAP_SHARED|MAP_FIXED)`, zéro octet de poids modifié (SHA-256 identique), hot-switch en
1.9-38 ms, plusieurs adaptateurs partageant les mêmes pages physiques. C'est notre paging
paresseux XENO-OS poussé un cran plus loin : remapper les PTEs au lieu de copier.
**Implémenté** : `tests/pte_swap_demo.c` - 4 MiB base en 0444 partagée, 64 pages remappées
sur un fichier adaptateur, vérification du vu hybride octet par octet, timing du hot-switch,
preuve que le fichier de poids est identique avant/après, fork montrant les pages partagées.
Exécuté par `.github/workflows/silicon.yml` (job `pte`).

### 04-lazarus-crc : IMPLÉMENTÉ (outil de réparation exacte)
Résurrection d'un fichier troué : zones à zéro, CRC32 + SHA-256 survivants, jointure GF(2)
meet-in-the-middle. Notre couche d'intégrité savait seulement vérifier, pas réparer.
**Implémenté** : `tools/xeno_repair.c` - CRC32 affine sur GF(2), delta par trou via carte
du suffixe précalculée (32 passes), table de hachage à chaînage des paires gauches, sonde
des paires droites, vérification CRC complète avant écriture. Test `tests/xeno_repair_test.py`
(4 trous x 256 candidats = 4.29e9 combinaisons conjointes, le chiffre de leur papier) :
récupération exacte (`memcmp` contre l'original) + cas négatif (mauvais CRC -> NO SOLUTION,
rien d'écrit). Job `repair` du workflow, doublé sous ASAN+UBSAN.
Implementé indépendamment : CRC32 standard zlib (0xEDB88320), pas leur code.

### 03-lop3-net : INSPIRATION (kernels, exige un GPU)
Réseau compilé en 6 493 `LOP3.LUT` SASS, 0 octet de poids en VRAM, 114.2 KiB de L1 I-cache.
Astuces à réutiliser dans nos kernels bitsliced : SWAR 32 échantillons par registre,
additionneurs carry-save en `LOP3` (0x96 somme, 0xE8 retenue), comparateur 0xB2, mux 0xCA
pour l'argmax. Vérifiable seulement sur GPU -> à porter au prochain run T4.

### 01-silicon-bframe : INSPIRATION (xeno-video)
Une CNN 32 couches exécutée par le décodeur H.264 matériel via la biprediction pondérée
(`pred_weight_table` aliasée par `RPLM`, poids INT8), 0 coefficient résiduel, bit-exact sur
7 décodeurs (0/25.95M pixels). C'est du calcul caché dans un codec, pas de la compression :
pas de gain tok/s, mais la discipline d'audit est la nôtre (`memcmp == 0`).

### 05-codec-puppet : INSPIRATION (démo pour le player xeno-video)
Tête parlante à 7.4 kbps, purs vecteurs de mouvement, 0 résidu DCT, 450/450 P-frames à CBP=0.
Lossy par construction, hors du chemin sans perte ; bon cas de démo pour le player.

## Ce qui est vérifié et où

- `silicon.yml` (CI GitHub) : jobs `repair` (test exact, ASAN inclus) et `pte` - les logs
  bruts sont en artefact. Aucun run local lourd.
- Les chiffres CI sont consignés dans `docs/VERIFIED.md` (section 8) quand le run est vert.

## Limites

- `xeno_repair` vérifie par CRC32 seul avant écriture (2^-32 de faux positif par hit) : le
  test fait ensuite un `memcmp` complet, et un appelant doit comparer le SHA-256 de sortie.
- La démo PTE est Linux x86-64 seulement (MAP_FIXED, /proc/smaps_rollup) ; rien de tout
  ça n'est portable Windows.
- LOP3 et les techniques H.264 ne sont pas mesurables ici (pas de GPU) : rien n'est affirmé
  avant le prochain run T4.
