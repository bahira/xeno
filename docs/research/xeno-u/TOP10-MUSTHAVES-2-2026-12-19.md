# Top 10 must-haves inédits #2 - 2026-12-19 (implémentés, mesurés en CI)

Deuxième liste, disjointe des précédentes (`TOP10-MUSTHAVES-2026-12-18.md`,
`TOP10-NEXT-2026-12-18.md`, `ROADMAP_INNOVATION.md`, `PLAN_SSS_TOP25`,
`NOSLEEP_CYBERPUNK_TOP50`, `OMNIBRIDGE_TOP50`, `top50.md`, `top10-manques.md`,
`tok-s-top10-top25.md`) - vérifié par grep des docs avant de proposer chaque
item. 8 des 10 sont implémentés et mesurés en CI ; 2 sont parkés avec leur
raison (voir §Parkés).

Référence CI : bahira/xeno, workflow `integrity.yml`, run **50415159615**
(commit `efaddf6`) - 13 outils builds `-Werror`, 13 tests + 13 replays
ASAN+UBSAN, 11 variantes d'injection d'échec d'allocation, gate golden XN27
gcc -O0/-O2/-O3 + clang -O2, test hostile du décodeur, tous verts ; logs en
artefacts du run.

## Résumé

| # | Item | Statut | Chiffre CI (run 50415159615) |
|---|---|---|---|
| 1 | Recherche exacte dans un flux compressé | Partiel : `xeno_stream search` livré, index Bloom parké | match à 1000 lu 1/4 blocs, à 65530 (à cheval) 2/4 blocs, count 2 sur doublon, SHA global OK en mode count |
| 2 | `xeno_heal` - artéfact auto-réparable | Livré : `xeno_ec heal` | 2 shards corrompus sur 9 : bit-exact après 42/84 K-subsets ; 8 shards (1 manquant) : 26/28 ; 4 corrompus : refusé après 84/84 |
| 3 | KV cache à parité | Parké : vraie KV + GPU requis | - |
| 4 | Vault chiffré + crypto-erasure | Parké : primitive crypto éprouvée absente ici | - |
| 5 | Multiproof Merkle | Livré : `xeno_seal multiproof` | 3 indices : 11 nœuds partagés (512 o) vs 12 siblings séparés ; 1 indice : 5 nœuds (264 o) |
| 6 | `xeno_probe` - oracle de compressibilité | Livré | 6.38 % échantillonné, mode prédit = mode réel sur le corpus, estimation conservatrice (texte 101 %, ramp 2204 %, random 0.01 %) |
| 7 | `xeno_log` - journal append-only | Livré | 100 entrées, head `6ad7b67e...`, rollback indétectable sans ancre / rejeté avec l'ancre |
| 8 | `xeno_vdiff` - diff/delta dans le store | Livré | patch de 348 o (5 ops) vs 322 700 o = 0.11 % ; B reconstruit bit-exact |
| 9 | `xeno_oom` - injection d'échec malloc | Livré | 11 outils × chaque site : bundle 19, shuffle 14, stream 11, seal 10, vdiff 9, probe 8, split 7, cdc 5, gc 4, ec 3, guard 0 - 0 crash, 0 fuite |
| 10 | `xeno_mini` - vérificateur minimal | Livré | vérifie XSL1/XNB1/XBS1/XSP1/XCM1 produits par les outils, rejette chaque corruption ; compilé `-std=c99 -pedantic` sans AVX2 ni OpenMP |

## Détail

### 1. Recherche exacte dans un flux compressé

- **Problème** : trouver une aiguille dans une archive XBS1 sans tout matérialiser.
- **Mécanisme** : `xeno_stream search <in> <needle> [--count]` décode bloc par
  bloc (mémoire bornée à un bloc), garde les `n-1` derniers octets pour les
  matches à cheval sur deux blocs, vérifie chaque SHA de bloc avant usage.
  Sans `--count` : sortie au premier match. Avec `--count` : passe complète et
  vérifie le SHA-256 global du fichier.
- **Mesures CI** : offsets 1000 (1/4 blocs lus), 65530 (2/4, à cheval sur la
  frontière 65536), 199000 (4/4) ; doublon compté 2 ; aiguille absente : "no
  match" ; aiguille vide ou > 1024 o rejetée ; bloc corrompu rejeté.
- **Partie parkée** : l'index Bloom par bloc. Un filtre Bloom qui garantit zéro
  faux négatif sur des n-grams arbitraires doit être dimensionné ~O(n bits) par
  bloc pour ne pas saturer (4 grammes sur 64 KiB saturent 512 bits) ; la piste
  correcte est un sketch de containment bottom-k, à concevoir et mesurer avant
  de changer le format XBS1. Voir TOP25 #1.

### 2. `xeno_ec heal` - artéfact auto-réparable

- **Problème** : un shard corrompu est détecté par SHA-256 mais on ne sait pas
  lequel ; `decode` prend les K premiers et échoue.
- **Mécanisme** : essaie les K-subsets des shards disponibles jusqu'à ce que la
  reconstruction passe le SHA-256 de l'original ; refuse au-delà de 20 000
  combinaisons (pas de force brute déguisée) ; n'écrit que sur succès.
- **Mesures CI** : 2 shards corrompus sur 9 (K=6, M=3) → succès au 42e essai
  sur 84 ; 8 shards fournis (1 manquant) → 26/28 ; 4 corrompus (5 valides) →
  84/84 épuisés, rien d'écrit.
- **Limite** : coût C(N,K) × reconstruction ; pour de gros shards, préférer
  `decode` quand on sait quels shards sont sains.

### 5. Multiproof Merkle

- **Problème** : k chunks prouvés = k chemins qui répètent les mêmes nœuds.
- **Mécanisme** : `xeno_seal multiproof <manifest> <out> <index...>` écrit un
  XMP1 (union des chemins, triée par (niveau, position)) ;
  `check-multiproof <proof> <index:leaf_hex>...` recalcule la racine depuis les
  feuilles fournies et exige que chaque nœud de preuve soit consommé exactement
  une fois et cohérent avec l'arbre.
- **Mesures CI** : 25 feuilles, indices {0, 12, 24} → 11 nœuds (512 o) là où 3
  preuves séparées portent 12 siblings ; 1 indice → 5 nœuds (264 o) identiques
  à `proof`. Le vérificateur rejette : mauvaise feuille, feuille manquante,
  feuille en trop, nœud falsifié (y compris un nœud dupliqué d'un autre chemin,
  que la première version acceptait - corrigé), compteur de nœuds gonflé,
  preuve tronquée, index dupliqué ou hors borne à la création.
- **Effort** : S/M.

### 6. `xeno_probe` - oracle de compressibilité

- **Problème** : router ou refuser un fichier de 100 GB avant de payer l'encodage.
- **Mécanisme** : échantillon déterministe (64 KiB tous les 1 MiB, plafond
  4 MiB), encode l'échantillon avec le vrai auto-routeur, met à l'échelle.
  `--check` encode tout et compare.
- **Mesures CI** : mode prédit = mode réel sur les 4 cas du corpus ; l'estimation
  est conservatrice sur les cas hautement compressibles (le codec adaptatif fait
  mieux sur le fichier entier que sur l'échantillon) et à 0.01 % sur du random.
- **Limite** : un fichier non homogène (préfixe compressible + queue aléatoire)
  trompe l'échantillon ; `--check` le dit, pas la prédiction.

### 7. `xeno_log` - journal append-only

- **Problème** : un flux XBS1 est immuable ; logs et journaux d'audit s'ajoutent.
- **Mécanisme** : XLG1, chaîne de hachage `head_i = SHA-256(0x01 || head_{i-1}
  || SHA-256(0x00 || payload))` ; l'entrée est écrite avant la mise à jour du
  header (compteur, offset, head), donc un crash laisse une queue non validée
  que le prochain append écrase ; l'append est en place, O(1) par entrée.
- **Mesures CI** : 100 appends, verify non ancré, get de l'entrée 42 ; payload
  modifié, entrées échangées, fichier tronqué, compteur hostile : rejetés ;
  rollback (couper à 50, réécrire un header cohérent, ré-appender) :
  **indétectable sans ancre**, rejeté avec le head publié.
- **Limite** : sans publication externe du head, une troncature cohérente reste
  indétectable - c'est intrinsèque, pas un bug.

### 8. `xeno_vdiff` - diff/delta dans le store

- **Problème** : comparer deux révisions d'un store dédupliqué sans décompresser.
- **Mécanisme** : alignement glouton des chunks par hash ; opérations copy
  (plages de A) et data (chunks de B) ; XDF1 ; `apply` reconstruit B depuis A +
  patch, vérifie chaque chunk lu par son SHA et le SHA global de B.
- **Mesures CI** : A/B 320 000 o, patch de 124 o pour A=B (1 op) ; révision
  éditée+insérée : 5 ops, 3 chunks data (153 461 o), patch 348 o = 0.11 % de B ;
  apply bit-exact ; base fausse, patch corrompu, tronqué ou gonflé, chunk du
  store corrompu : tous rejetés sans rien écrire.

### 9. `xeno_oom` - injection d'échec d'allocation

- **Problème** : un décodeur qui plante quand `malloc` échoue est un DoS.
- **Mécanisme** : `tests/xeno_malloc_fail.c` (allocateur compté, `XENO_FAIL_AT`)
  + compilation des outils avec `-Dmalloc=xeno_fail_malloc` ; le driver rejoue
  un petit workload par outil en échouant chaque allocation une à une sous
  ASAN+LSAN, et exige un code de sortie normal, aucun rapport sanitizer, aucune
  fuite.
- **Ce que le harnais a trouvé** (pas de la décoration) :
  - `xeno_compress_auto` allouait `cand`/`wk` sans vérifier NULL → crash sur
    `xeno_bundle pack` et `xeno_shuffle pack` ; idem dans `lzp_enc`, `bwt_fwd`,
    `bwt_inv`, `enc_m4` : corrigé dans le cœur (vérification à chaque site) ;
  - `xeno_seal`/`xeno_stream` ne supprimaient pas la destination avant
    `rename` (échec sous Windows quand le fichier existe) : corrigé.
- **Mesures CI** : 11 outils, de 0 (guard n'alloue pas) à 19 sites (bundle),
  chacun injecté un par un - 0 crash, 0 fuite.

### 10. `xeno_mini` - vérificateur minimal

- **Problème** : vérifier un artefact téléchargé sans notre toolchain ni AVX2.
- **Mécanisme** : un fichier C99, `sha256mini.h` seulement, aucun
  `xeno_core.h` ; détection par magic et re-hachage des octets **stockés** :
  XSL1 (racine Merkle), XNB1 (SHA stocké par entrée), XBS1 (SHA stocké par bloc
  + bornes), XSP1 (SHA par partie + global), XCM1 (structure).
- **Mesures CI** : chaque artefact produit par les outils est accepté,
  chaque corruption d'un octet / troncature / partie manquante est rejetée ;
  compilé `-std=c99 -pedantic -Wall -Wextra -Werror` sans `-mavx2` ni
  `-fopenmp`.
- **Limite** : ne peut pas vérifier le côté brut (SHA raw, SHA original) sans
  décodeur XN27 - il détecte toute corruption des octets sur disque, ce qui est
  le cas d'un téléchargement.

## Bonus livré depuis le Top 25

- **#13 régénération d'un shard EC unique** : `xeno_ec regen <out> <index> <shards...>` -
  la ligne du générateur de la cible est une combinaison linéaire des K lignes
  disponibles, donc le shard cible est la même combinaison des shards, sans
  reconstruire le fichier. Mesuré : shards 0 (donnée), 3 (donnée) et 5
  (parité) reconstruits bit-identiques depuis les 5 autres ; index hors borne
  et < K shards rejetés.
- **#15 multiplication GF(256) AVX2** : `pshufb` avec tables construites par le
  `gmul` scalaire (exact pour tout polynôme de corps), dispatch runtime
  (`__builtin_cpu_supports`), utilisée par encode/rebuild/regen. `xeno_ec
  selfcheck` compare exhaustivement les deux chemins : 256 coefficients ×
  (301 longueurs + 65 536) - identiques. Aucun gain de vitesse revendiqué
  sans mesure stable.

## Parkés (avec la raison et l'endroit où ils revivent)

- **#3 KV cache à parité** : la vraie KV nécessite un modèle chargé et, pour la
  perplexité, un GPU (T4) absent ici ; sur des pages synthétiques ce serait
  juste `xeno_ec` rejoué. Revit dans TOP25 #3.
- **#4 Vault chiffré + crypto-erasure** : pas de primitive AEAD éprouvée
  installée localement (OpenSSL absent du MinGW, libsodium absent) ; écrire de
  la crypto maison est hors de question. L'enveloppe (clé par chunk dans le
  manifeste, GC = destruction de clé) est spécifiée et revit dans TOP25 #2 dès
  qu'une primitive vetted est disponible en CI et en local.

## Verdicts

| Élément | Verdict |
|---|---|
| 8 items livrés, 13 outils verts en CI (normaux + ASAN+UBSAN) | TRUE (CI 50415159615) |
| Multiproof : plus petite preuve que k preuves séparées pour k >= 2 | TRUE sur 25 feuilles (11 vs 12 siblings à k=3) |
| Heal reconstruit après corruption de shards | TRUE (2 corrompus sur 9, SHA-256 de l'original) |
| Search exact sans matérialisation | TRUE (matches et comptage, SHA global vérifié en count) |
| Index de recherche en domaine compressé | UNVERIFIABLE pour l'instant : pas de conception à zéro faux négatif de taille raisonnable (parké) |
| KV cache à parité / vault chiffré | UNVERIFIABLE ici (GPU absent / primitive crypto absente) |
