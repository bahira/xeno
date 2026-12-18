# Top 10 must-haves inédits - 2026-12-18 (implémentés)

Une nouvelle liste de dix briques, volontairement **disjointe** des listes
existantes (`TOP10-NEXT-2026-12-18.md`, `NOSLEEP_CYBERPUNK_TOP50_MUST_HAVES.md`,
`OMNIBRIDGE_TOP50_MUST_HAVES.md`, `PLAN_SSS_TOP25_2026-12-16.md`,
`ROADMAP_INNOVATION.md`). Les dix items sont **implémentés** dans `tools/` et
**mesurés en CI** (bahira/xeno, workflow `integrity.yml`, run **50386917681**,
Linux gcc, chaque outil rejoué une seconde fois sous **ASAN+UBSAN**). Tous les
chiffres ci-dessous viennent des logs de ce run ; aucun n'est estimé.

## Résumé

| # | Outil | Rôle | Verdict CI | Chiffre clé (run 50386917681) |
|---|---|---|---|---|
| 1 | `xeno_ec` | Reed-Solomon K-of-N sur GF(256), header `XEC1` | TRUE | 1 000 000 o reconstruits depuis 4/6 shards (stocké 1 500 336 o) ; 600 001 o depuis 6/9 (900 513 o) |
| 2 | `xeno_bundle` | archive multi-fichiers auto-vérifiante `XNB1` | TRUE | 5 entrées : 180 072 o bruts -> 134 098 o stockés (74.47 %), archive 134 659 o ; entrée corrompue localisée |
| 3 | `xeno_stream` | flux scellé seekable `XBS1` | TRUE | 5/5 blocs SHA-256 OK ; plages [65 000,+9 000), [131 000,+50 000), [279 990,+10) décodées par bloc ; bloc corrompu localisé |
| 4 | `xeno_seal` | sceau Merkle par pages `XSL1` + preuves d'inclusion | TRUE | 100 003 o -> 25 chunks x 4096 o, manifest 868 o, racine `2f8271bc...`, preuve = 5 siblings, spot lit 4096 o sur 100 003 o |
| 5 | `xeno_guard` | préflight de quotas XN27 (lecture d'en-tête seule) | TRUE | bombe déclarant 2^40 o rejetée sans allocation ; u64 max sans overflow ; ratio 1000x accepté sous 2000, rejeté à 500 |
| 6 | vecteurs golden + gate de déterminisme multi-builds | détecte L'UB et la dérive FP | TRUE | 6 cas (modes 0..5) bit-identiques sur gcc -O0/-O2/-O3 et clang -O2, plus build ASAN |
| 7 | `xeno_split` | transport split/join `XSP1` avec manifeste | TRUE | 250 003 o -> 3 parties de 100 000 o, manifeste 188 o, join bit-exact ; partie corrompue localisée, join refusé sans écriture |
| 8 | `xeno_cdc` | store dédupliqué content-addressed `XCM1` | TRUE | rev2 (361 234 o) = 55 chunks dont 2 nouveaux (70 739 o) = 19.6 % des octets ; re-add rev1 : 0 nouveau |
| 9 | `xeno_gc` | GC du store `XCM1` (marquage par manifestes) | TRUE | store 61 chunks (257 166 o) -> 24 non référencés (97 989 o) supprimés ; rev2 restaure bit-exact après GC |
| 10 | `xeno_shuffle` | filtre byte-shuffle à stride fixe `XFS1` devant XN27 | TRUE | sine16 65 536 o : stride 1 = 54 769 o vs stride 2 = 30 711 o (56.1 %) ; `auto <= forcé` partout |

## Détail par item

### 1. `xeno_ec` - erasure coding K-of-N réparable

- **Problème** : un fichier stocké sur N shards doit survivre à la perte de
  N-K d'entre eux sans faire confiance à un RAID matériel.
- **Mécanisme** : Reed-Solomon systématique K-of-N sur GF(256) (polynôme
  0x11D), matrice de Cauchy, header `XEC1` de 56 o portant K, N, tailles et
  SHA-256 de l'original. La reconstruction exige K shards et vérifie le
  SHA-256 avant d'écrire quoi que ce soit.
- **Mesures CI** : `ec4x2` 1 000 000 o reconstruits depuis 4/6 shards (2 perdus),
  stocké 1 500 336 o ; `ec6x3` 600 001 o depuis 6/9 (3 perdus), stocké
  900 513 o ; avec 5/9 (< K) : rejet, rien d'écrit ; shard survivant corrompu :
  rejeté par SHA-256, rien d'écrit ; header hostile déclarant des shards de
  2^40 o : rejeté avant allocation.
- **Limites** : le surcoût est N/K (1.5x pour 6/9) ; ce n'est pas un code
  réparable localement (une corruption se détecte, on remplace le shard, on ne
  le répare pas à partir de voisins).
- **Effort** : M.

### 2. `xeno_bundle` - archive multi-fichiers auto-vérifiante

- **Problème** : regrouper plusieurs fichiers compressés dans une archive dont
  chaque entrée est vérifiable indépendamment, sans tar/gzip externe.
- **Mécanisme** : format `XNB1` ; par entrée : nom, taille brute, taille
  stockée, offset, SHA-256 des octets stockés **et** SHA-256 des octets bruts,
  mode XN27 ou raw. `verify` recalcule, `extract` par nom ou index.
- **Mesures CI** : 5 entrées, 180 072 o bruts -> 134 098 o stockés (74.47 %),
  table 529 o, archive 134 659 o ; pack/list/verify/extract bit-exacts ;
  `verify` localise l'entrée corrompue et certifie les 4 autres ; une entrée
  endommagée refuse d'écrire tandis qu'une entrée saine s'extrait encore.
- **Gates hostiles** (tous rejetés) : header vide/tronqué, nombre d'entrées
  énorme, `raw_size` au-delà du quota, `stored_off` au-delà de l'EOF, archive
  tronquée, offsets de payload qui se chevauchent.
- **Effort** : M.

### 3. `xeno_stream` - flux scellé seekable

- **Problème** : décoder/accéder à une plage aléatoire d'un gros fichier sans
  tout décompresser, tout en sachant qu'un bloc est corrompu.
- **Mécanisme** : `XBS1` : header 80 o, index d'entrées de 80 o (offset,
  taille stockée, taille brute, SHA-256 du bloc), blocs XN27 scellés
  individuellement plus un SHA-256 global.
- **Mesures CI** : 5/5 blocs décodés, SHA-256 global OK ; extractions
  [0,+1), [65 000,+9 000), [131 000,+50 000), [279 990,+10) et [280 000,+0)
  bit-exactes en ne lisant que 1 ou 2 blocs ; bloc 1 corrompu détecté par son
  SHA-256 pendant que le bloc 0 s'extrait encore ; fichier vide OK.
- **Gates hostiles** : magic invalide, `block_size` 0, nombre de blocs
  énorme, `index_off` au-delà de l'EOF, tailles d'index incohérentes, archive
  tronquée, offsets d'index qui se chevauchent, `stored_len` bombe.
- **Effort** : M.

### 4. `xeno_seal` - sceau Merkle par pages avec preuves d'inclusion

- **Problème** : prouver qu'un chunk précis appartient à un fichier sans le
  relire en entier, et sans refaire confiance au hash global seul.
- **Mécanisme** : `XSL1` : feuille = SHA-256(0x00 || chunk), nœud =
  SHA-256(0x01 || L || R), nœud impair porté au niveau suivant, manifeste de
  68 o d'en-tête + racine. Commandes `seal`, `verify`, `spot`, `proof`,
  `check-proof`.
- **Mesures CI** : 100 003 o scellés en 25 chunks de 4096 o, manifeste 868 o,
  racine `2f8271bc150105c1934fc99fb02cef8745e536404f7a1335b222cf8222dd5cb8`,
  identique à une implémentation Python de référence indépendante ; `verify`
  25/25 ; `spot` du chunk 0 et du chunk 12 : preuve d'inclusion de 5 siblings
  en ne lisant que 4096 o sur 100 003 o ; `check-proof` accepte le chemin
  correct et rejette un chemin faux.
- **Nuance d'« inédit »** : `proof_ledger.py` calcule déjà une racine Merkle
  sur des shards, mais sans preuves d'inclusion ni spot-check vérifiable ; le
  spot-check aléatoire noté dans `ANALYSIS_SWARM_2026-12-16.md` a une soundness
  ~1/N alors qu'une preuve d'inclusion est exacte.
- **Effort** : S/M.

### 5. `xeno_guard` - préflight de quotas avant décodage

- **Problème** : un header XN27 peut déclarer une taille décompressée énorme
  et faire allouer/OOM avant même de décoder (`xeno_decompress_auto` ne borne
  pas `on`).
- **Mécanisme** : lit uniquement l'en-tête et applique des quotas (défaut
  8 GiB et ratio 4096), modes 0..5 validés, refus si taille brute déclarée
  != payload en mode raw. CLI : `xeno_guard <in> [max_out_bytes] [max_ratio]`.
- **Mesures CI** : header 1000x accepté sous 2000 et rejeté à 500 ; bombe
  5000x rejetée par le défaut 4096 ; bombe 2^40 rejetée sans allocation ;
  u64 max rejeté sans overflow ; taille déclarée incohérente en mode raw
  rejetée ; magic invalide, modes 6/127, header tronqué/vide, limites CLI
  invalides (0, -1, abc) rejetés.
- **Limite** : c'est un garde-fou *préflight* ; le durcissement du décodeur nu
  est fait dans la suite ci-dessous.
- **Effort** : S.

### 5b. Durcissement du décodeur nu (suite directe de `xeno_guard`)

- **Problème** : `xeno_decompress_auto` faisait confiance à la taille déclarée
  dans l'en-tête XN27 (copie brute `on` octets sans vérifier le payload,
  allocation workspace non bornée) et les décodeurs lisaient des champs non
  fiables : `sn`/`pidx` BWT, `W*H` image, longueurs de lanes tANS.
- **Correctifs** (`core/xeno_core.h`) :
  - `xeno_decompress_auto` rejette mode > 5, taille déclarée qui déborderait
    le workspace, mode raw avec `on > pln`, modes 2/5 avec `on` non multiple
    de 4 ; vérifie l'échec d'allocation ; retourne 0 si un décodeur rejette le
    flux au lieu de prétendre avoir décodé `on` octets.
  - tANS : chaque lecture est bornée par la longueur du flux (`ilen`), la
    somme des lanes doit tenir dans le payload, la table de fréquences doit
    sommer à L=1024, l'index de table est masqué et les décalages de bits sont
    bornés (UB sur flux corrompus).
  - BWT (`m4`) : `sn` borné par la taille de sortie, `pidx < sn`, allocations
    vérifiées, LZP borné en sortie et en références arrière.
  - Image (`m3`) : `W*H` sans overflow et `W*H*3` dans la taille déclarée.
  - Lanes (`m2`/`m5`) : chaque longueur de lane doit tenir dans le payload.
  - Les anciennes signatures restent disponibles en wrappers (benches, CLI,
    libxenofs inchangés).
- **Test hostile** : `tests/xeno_dec_hostile_test.c` - 8 en-têtes forgés
  (taille brute > payload, u64 max, mode 6, `on` non multiple de 4, `W*H`
  overflow, `sn` > sortie, `pidx` hors `sn`, lane > payload), roundtrip
  bit-exact, puis sweep de 122 troncatures et 108 corruptions d'un octet sur
  un flux réel, le tout rejoué sous ASAN+UBSAN en CI.
- **Mesures CI** : integrity run **50400030796** - hostile test vert en normal
  et ASAN+UBSAN, golden XN27 inchangés, les 9 outils verts. Le premier run du
  test (50399395603) a exposé un vrai UB de décalage sur flux corrompu,
  corrigé par `7dc8780`.
- **Limite restante** : `xeno_dec_m1` (range coder) reste void et hors de ce
  test ; `decompress_auto` retourne `on` pour un flux m1 tronqué (contenu
  rejeté en aval par SHA-256).
- **Effort** : M.

### 6. Vecteurs golden + gate de déterminisme multi-builds

- **Problème** : le codec doit produire exactement les mêmes octets quel que
  soit le compilateur et le niveau d'optimisation ; sinon les hashes stockés
  dans les manifests, archives et ledgers deviennent faux selon la machine.
- **Mécanisme** : `tests/xeno_det_driver.c` produit 6 cas (modes 0..5) et
  `tests/xeno_determinism_test.py` vérifie que tous les builds produisent des
  SHA identiques à `tests/xeno_golden_vectors.json`.
- **Mesures CI** : 6 cas bit-identiques sur gcc -O0, -O2, -O3 et clang -O2
  (stub `omp.h` fourni en CI car clang n'a pas libomp ici), plus le build
  ASAN+UBSAN.
- **Ce que le gate a réellement trouvé** (valeur prouvée, pas théorique) :
  - des stores/loads non alignés (`uint16/uint32/uint64`) dans le tANS10
    décodé par UBSAN -> remplacés par `memcpy` (commit `139cb88`, hashes
    golden inchangés) ;
  - une dépendance à la contraction FMA dans les encodeurs m2/m5 : les
    sommes flottantes sont désormais forcées opération par opération
    (`volatile`, helpers `xfp_*`), ce qui rend gcc -O0/-O2/-O3 et clang -O2
    identiques ;
  - une lecture de 8 octets au-delà du buffer comprimé en fin de tANS10,
    signalée par ASAN -> copie des lanes dans un buffer paddé de 8 octets
    (commit `d68aae3`).
- **Nuance d'« inédit »** : `top50.md` #38 « Codec determinism » (DONE)
  teste le même input deux fois dans un binaire ; ce gate compare plusieurs
  compilateurs et options.
- **Effort** : S.

### 7. `xeno_split` - transport split/join vérifiable

- **Problème** : découper un fichier pour un transport par morceaux, avec
  détection d'une partie manquante, tronquée ou corrompue.
- **Mécanisme** : `XSP1` : en-tête 68 o (magic, version, flags, n_parts,
  part_size u64, orig_size u64, SHA-256 global) + entrées de 40 o
  (part_len u64, SHA-256). Parties nommées `<prefix>.00000`.. sur 5 chiffres.
  `split`, `verify`, `join`.
- **Mesures CI** : 250 003 o -> 3 parties de 100 000 o, manifeste 188 o,
  hashes OK ; verify 3/3 + SHA global ; join bit-exact ; partie 1 corrompue
  localisée, join refusé sans écriture partielle ; partie 2 tronquée rejetée
  par la taille ; partie 0 manquante détectée ; fichier vide = 0 partie ;
  `part_size` de 1 à 1 TiB accepté, les autres valeurs rejetées ; manifestes
  hostiles (magic, limites) rejetés.
- **Effort** : S/M.

### 8. `xeno_cdc` - store dédupliqué content-addressed

- **Problème** : deux révisions d'un même fichier ne devraient écrire que ce
  qui a changé, sans dépendre d'alignements fixes.
- **Mécanisme** : chunking content-defined (gear 64-bit, MIN 2048, MAX 65536),
  store plat nommé par hash hex, manifeste `XCM1` (60 o d'en-tête, SHA-256
  global, liste de hashes). `add`, `get`.
- **Mesures CI** : rev1 360 000 o -> 55 chunks tous nouveaux ; rev2 361 234 o
  -> 55 chunks dont **2 nouveaux (70 739 o)** et 53 dupliqués : 19.6 % des
  octets stockés pour une révision 0.34 % plus grosse ; re-add de rev1 : 0
  nouveau chunk, 55 réutilisés ; chunk corrompu, chunk zéro-longueur ou
  manquant rejetés, rien d'écrit ; manifeste hostile rejeté.
- **Effort** : M.

### 9. `xeno_gc` - GC du store dédupliqué

- **Problème** : un store content-addressed dédupliqué accumule des chunks
  orphelins ; les supprimer sans casser un manifeste vivant est délicat.
- **Mécanisme** : marquage depuis un ou plusieurs manifestes `XCM1`, balayage
  du store plat. Dry-run par défaut ; `--delete` pour supprimer ; refus
  (sans rien supprimer) si un manifeste est absent/invalide ou si aucun
  manifeste n'est donné ; ignore les entrées non-chunk et les sous-dossiers.
- **Mesures CI** : store de 61 chunks (257 166 o) issu de 2 manifests et
  d'un manifeste orphelin ; dry-run marque 24 chunks non référencés
  (97 989 o) et ne supprime rien ; `--delete` supprime ces 24 en gardant les
  référencés et 2 entrées non-chunk ; rev2 restaure bit-exact après GC ;
  idempotent ; manifests invalides et invocation sans manifeste refusés
  avant tout scan.
- **Effort** : S/M.

### 10. `xeno_shuffle` - byte-shuffle à stride fixe devant XN27

- **Problème** : les prédicteurs XN27 travaillent sur des mots ; un flux
  entrelacé (audio 16-bit, capteurs, matrices) mélange octets de poids fort et
  faible, ce qui casse la localité.
- **Mécanisme** : `XFS1` : header 52 o (magic, version, stride u32 parmi
  {1,2,4,8}, longueur originale u64, SHA-256 du flux brut) + flux XN27. Le
  unpack inverse le shuffle après décodage XN27 et vérifie le SHA-256 brut.
  En mode `auto`, essaie les strides et garde le plus petit XN27.
- **Mesures CI** : sine 16-bit quantifié, 65 536 o : stride 1 = 54 769 o
  (83.57 %), stride 2 = 30 711 o (46.86 %, soit 56.1 % du XN27 simple) ;
  unpack bit-exact dans les deux cas ; sur int32/f32/texte/aléatoire, le mode
  natif XN27 gagne ou fait égalité (`auto <= forcé`) ; fichier existant
  écrasé proprement.
- **Limite** : gain dépendant des données (aucun gain sur du random ou du
  texte) ; c'est un filtre, pas un codec autonome.
- **Effort** : S.

## Disjonction avec les listes existantes

- `TOP10-NEXT-2026-12-18.md` proposait déjà du delta compression de fine-tunes
  (#1) : `xeno_delta` a donc été écarté au profit de `xeno_gc` et
  `xeno_shuffle`, qui ne recollent à aucun item existant après grep des docs.
- `ROADMAP_INNOVATION.md` #20 couvre la déduplication de tenseurs dans un
  `.xnt` ; `xeno_cdc` déduplique des fichiers entiers dans un store
  content-addressed séparé - adjacent, mais outil et format distincts.
- `PLAN_FRONTIER_WAVE2.md` #10 (Freivalds ledger) concerne la vérification
  probabiliste de calculs matriciels ; `xeno_seal` prouve l'inclusion d'un
  chunk dans un fichier - mécanisme et objet différents.
- `top50.md` #38 (Codec determinism) : voir la nuance à l'item 6.
- `ANALYSIS_SWARM_2026-12-16.md` : voir la nuance à l'item 4.

## Preuves CI

- bahira/xeno, workflow `integrity.yml`, run **50386917681** (commit
  `aa28e31`) : 9 builds `-Werror`, 9 tests + 9 tests ASAN+UBSAN, gate golden
  gcc -O0/-O2/-O3 + clang -O2 et dét driver ASAN - tous verts ; logs en
  artefacts du run.
- bahira/xeno, workflow `integrity.yml`, run **50400030796** (commit `7dc8780`) :
  durcissement du décodeur nu - hostile test (`tests/xeno_dec_hostile_test.c`)
  vert en normal et sous ASAN+UBSAN, golden XN27 inchangés, 9 outils verts ;
  runs `CI` 50400030865, `XENO-SPEAR` 50400030847 et `silicon` 50400030836
  verts sur le même commit.
- Run **50386390355** : premier run avec `pipefail`, il a exposé deux vrais
  défauts que le run précédent **50385177010** (rapporté `success` par
  GitHub) masquait : le `tee` avalait le code de sortie des tests, alors que
  ses logs ASAN contenaient un heap-buffer-overflow (lecture 8 octets
  au-delà du buffer tANS10) et un échec de `xeno_gc_test.py` sur Linux
  (`Path('./xeno_gc')` perd le `./` et le binaire n'est plus cherché dans le
  cwd). Corrigés par `d68aae3` et `aa28e31`.

## Verdicts

| Élément | Verdict |
|---|---|
| 10 outils, roundtrip bit-exact, cas hostiles rejetés | TRUE (CI 50386917681) |
| 10 outils sous ASAN+UBSAN sans erreur | TRUE (CI 50386917681) |
| Déterminisme XN27 modes 0..5 sur gcc -O0/-O2/-O3 + clang -O2 | TRUE (CI 50386917681) |
| Déduplication CDC mesurée (19.6 % d'octets pour +0.34 % de taille) | TRUE sur ces données (data-dependent) |
| Gain shuffle (56.1 % du XN27 sur sine16) | TRUE sur ces données (data-dependent) |
| Décodeur nu borné (tailles, géométrie, BWT, lanes, tANS) | TRUE (CI 50400030796, hostile test sous ASAN+UBSAN) |
| Le run 50385177010 était réellement vert | FALSE : il était vert au sens de GitHub, mais ses logs ASAN contenaient un débordement réel |
