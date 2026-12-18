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
**Implémenté** : `tools/xeno_repair.c` - CRC32 affine sur GF(2), delta par trou = état du
candidat propagé à travers des **octets nuls** (linéarité du CRC sur le couple état/octet),
carte précalculée par exponentiation matricielle en O(log n), table de hachage à chaînage des
paires gauches, sonde des paires droites, vérification CRC complète + SHA-256 (FIPS 180-4
intégré, zéro dépendance) avant écriture. Test `tests/xeno_repair_test.py` : récupération
exacte (`memcmp` contre l'original, 4 trous x 256 candidats = 4.29e9 combinaisons, le chiffre
de leur papier) + CRC faux (8^4) -> NO SOLUTION + SHA faux avec CRC juste -> les préimages CRC
sont rejetées + géométrie limite (trou à l'offset 0, trou de 2 octets en fin de fichier,
longueurs 1/8/3/2). Jobs `repair` du workflow, doublé sous ASAN+UBSAN. Implémenté
indépendamment : CRC32 standard zlib (0xEDB88320), pas leur code.

Deux pièges trouvés par la CI et corrigés :

1. La première version propageait à travers le vrai suffixe du fichier : la CI l'a tuée (1
   seul hit, faux, puis NO SOLUTION). C'est un piège de linéarité - la différence CRC entre
   l'original et l'endommagé est une fonction linéaire de la différence des octets, et le
   coefficient d'un octet est sa propagation à travers des **zéros**, pas à travers les octets
   voisins réels. Vérifié par simulation Python avant le patch (5/5 tirages).
2. À 2^32 combinaisons pour un CRC 32 bits, une cible a ~1 préimage en moyenne (~63 % de
   chance d'une seconde préimage) : le test positif a d'abord reçu une **fausse** préimage qui
   passait le CRC. D'où `--sha256` (optionnel, requis pour du sérieux) qui continue la
   recherche jusqu'à une combinaison qui matche aussi le digest ; sans lui, un match CRC est
   un candidat, pas une reconstruction.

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

## Résultats mesurés en CI (18/12/2026)

Run `silicon.yml` 50373860521 (ubuntu-latest, 4 threads), logs en artefact :

- `xeno_repair`, gcc -O3 : 4 trous x 256 candidats, 65 536 paires gauches en table (131 072
  seaux), 65 536 sondes droites, **1.235 ms** de recherche (2 ms au total), 1 hit, 1 match
  CRC, 1 hash SHA-256, sortie identique à l'original (`memcmp`), crc32 0xf107619d.
- SHA faux + CRC juste : 2 préimages CRC trouvées (la fausse et la vraie), les 2 rejetées
  par SHA-256, `NO SOLUTION`, rien d'écrit, 1.331 ms.
- CRC faux (8^4 = 4096 combinaisons) : 0 hit, 0.003 ms, `NO SOLUTION`, rien d'écrit.
- Géométrie limite `[0,+1) [500,+8) [777,+3) [1022,+2)` (trou à l'offset 0, 2 octets à la
  fin, 1.02e6 combinaisons) : exact en **0.019 ms**.
- Le tout sous ASAN+UBSAN (-O1) : 2.418 / 5.629 / 0.374 ms, **0 fuite** (la première version
  fuyait 1 083 273 octets en 1017 allocations - trouvé et corrigé).
- `pte_swap_demo` : vu hybride 64 pages adaptateur + 960 pages base exact, hot-switch
  **5.82-7.06 µs/cycle** (1000 cycles, `mmap(MAP_FIXED)` aller-retour, 2 runs), fichier 0444
  identique avant/après, fork avec pages partagées, `ALL PASS: 0 failure(s)`.

Run `silicon-upstream.yml` 50371242241 (leurs démos CPU au commit pinné 063d4e4) :

- 01-silicon-bframe : 1536x512, 32 B-frames, 98 304 MBs, 0 coefficient résiduel, 33 frames
  (25 952 256 px) décodées en 85.9 ms. `backend=none` : pas de décodeur matériel sur le
  runner, donc la bit-exactitude entre décodeurs n'est pas reproduite.
- 02-pte-tuning : 96 MiB BF16, 24 576 pages, SHA-256 du backing file identique avant/après,
  adaptateurs A/B = 660/722 pages remappées (1.62/1.66 ms), hot-switch in-place 2.0408 ms,
  0 mismatch vs copie memcpy, 3 processus avec PSS 59 312 / 19 748 / 19 748 kB.
- 04-lazarus-crc : `Ranks [1, 2, 5, 1] CRC32 8908c7a8 SHA256 True` ; rangs faux -> SHA256
  False ; wheel entière identique, diff 0 octet.
- 05-codec-puppet : 450/450 P-frames à zéro résidu, 7.395 kbps P-only, `OVERALL PASS: True` ;
  NVDEC indisponible (`ok=False`), vérification CPU seule.

## Limites

- `xeno_repair` : CRC32 seul ambigu à 2^32 combinaisons (~1 préimage par cible) - passer
  `--sha256` pour la reconstruction exacte ; le format candidat est ligne par ligne (0x0A/0x0D
  impossibles dans un candidat).
- La démo PTE est Linux x86-64 seulement (MAP_FIXED, /proc/smaps_rollup) ; rien de tout
  ça n'est portable Windows.
- LOP3 et les techniques H.264 ne sont pas mesurables ici (pas de GPU) : rien n'est affirmé
  avant le prochain run T4. La bit-exactitude inter-décodeurs de 01 reste UNVERIFIABLE en CI
  (pas de NVDEC).
