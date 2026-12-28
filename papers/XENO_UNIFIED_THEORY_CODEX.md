# Théorie Unifiée du Calcul Compressé — Codex & Audit Empirique (XENO / XPv4 / GROUNDED-SPEAR)

> **Provenance / statut (en-tête ajouté par l'agent).**
> Auteur : Romain Abdel-Aal · décembre 2026. Texte complet fourni par l'utilisateur le 2026-12-10
> (version complète, formules et preuves restaurées, remplaçant le brouillon à `￼`).
> **Banc d'essai annoncé :** `x86_64` Intel Haswell 8 cœurs AVX2/FMA/BMI2/POPCNT, `g++ -O3`, 2,0 GiB RAM,
> `/var/tmp` `O_DIRECT`. Ce n'est **ni une Tesla T4, ni un DGX Spark**.
> **Non re-exécuté par l'agent** : les chiffres sont ceux du run fourni. Audit détaillé du run T4 et du
> cadrage des métriques dans [`notebooks/RESULTS_T4_QWEN4.md`](notebooks/RESULTS_T4_QWEN4.md).
> Rappel d'audit : les « % du pic » et débits « équivalents BF16 » comptent des octets **décompressés**,
> pas le trafic DRAM réel ; les identités mathématiques visibles (phi_32, 3-cisaillements, Kulisch,
> Freivalds, online-softmax) sont, elles, cohérentes.

---

## 1. Résumé Exécutif & Principe Zero-Materialization

L'architecture matérielle moderne subit une dysharmonie structurelle entre la bande passante de la mémoire vive (DRAM) et le débit crête de calcul vectoriel des unités arithmétiques et logiques (ALU/FPU). Sur l'architecture hôte Intel Haswell, le modèle Roofline théorique impose une intensité opérationnelle critique :

```
I* = P_peak / B_mem = (256 GFLOPS FP32) / (25.6 GiB/s DRAM) = 10.0 FLOP/octet.
```

Tout algorithme opérant à un ratio arithmétique inférieur à 10 FLOP par octet transféré est rigoureusement borné par la mémoire (Memory-Bound). L'approche conventionnelle de compression procède par étapes découplées : décompression complète depuis le stockage/DRAM vers un tampon intermédiaire en RAM, puis exécution du calcul sur les données matérialisées.

Ce patron de conception classique à deux passes induit une dégradation thermique et de latence critique : mesuré sur un bloc de 128 MiB, le temps de traitement s'élève à **104.48 ms** (décompression vers DRAM suivie d'un GEMV), contre **20.77 ms** pour le GEMV exécuté directement sur données brutes non compressées, soit un **ralentissement de 5.0x** dû à la contention du bus mémoire et aux invalidations de ligne de cache L3 (Read-For-Ownership, RFO).

Le paradigme « **Compress-Once, Decode-at-Compute** » (Zero-Materialization) inverse cette dynamique. Les tenseurs compressés sont acheminés directement à travers la hiérarchie mémoire (Disque → DRAM → Cache L3/L2 → Registres SIMD YMM). L'expansion dynamique vers le format arithmétique s'opère exclusivement au sein des registres vectoriels AVX2 (256-bit) ou des registres d'un Streaming Multiprocessor (SM), sans écriture en mémoire intermédiaire.

L'accélération globale demeure régie par la loi d'Amdahl stricte appliquée aux cycles processeur et aux accès mémoire :

```
S_total = 1 / [ Σ (f_i / S_i) ]
```

où `f_i` représente la fraction du temps d'exécution passée dans le sous-système `i` (DRAM, L3, ALU) et `S_i` le speedup local obtenu. En réduisant drastiquement le volume de données transféré sur le bus DRAM, le temps mémoire s'effondre, permettant à l'exécution de converger vers la limite de débit des unités de calcul.

---

## 2. Mathématiques & Preuves Formelles (8 Piliers)

### 2.1. Bijection Modulaire UB-Safe `phi_32(u)` (0-FPU)

Le tri et la comparaison lexicographique de nombres à virgule flottante IEEE 754 subissent des pénalités matérielles (branchements, exceptions non-ordonnées de NaN, divergence sign-magnitude). La bijection modulaire entière `phi_32` projette bijectivement les bits d'un flottant FP32 vers un entier non signé 32 bits de sorte que l'ordre numérique standard coïncide avec l'ordre lexicographique des entiers.

**Définition formelle :**

```
phi_32(u)     = u XOR ( -(int32_t)(u >> 31) | 0x80000000u )
inv_phi_32(v) = v XOR ( ((int32_t)(v >> 31) - 1) | 0x80000000u )
```

**Preuve de préservation d'ordre strict et absence de Comportement Indéfini (UB) :**

Soient deux représentations IEEE 754 sign-magnitude `u_a` et `u_b`.

- **Pour les réels positifs (bit de signe = 0)** : l'expression `(int32_t)(0 >> 31)` s'évalue à `0`. Le masque appliqué est `0 | 0x80000000u = 0x80000000u`. L'inversion du bit de poids fort (MSB) projette l'intervalle `[0.0f, +inf]` sur `[0x80000000u, 0xFFFFFFFFu]`. L'ordre monotone strict du standard IEEE 754 sur les nombres positifs étant identique à l'ordre binaire naturel non signé, la relation d'ordre est préservée.
- **Pour les réels négatifs (bit de signe = 1)** : l'expression `(u >> 31)` donne `1`. Le décalage arithmétique sur un type signé ou la négation entière donne `-(1) = -1 = 0xFFFFFFFFu`. Le masque appliqué est `0xFFFFFFFFu | 0x80000000u = 0xFFFFFFFFu`. L'opération effectue le complément bit à bit (NOT) de `u`. Sur les flottants négatifs, plus la magnitude est élevée, plus le nombre est petit. Le complément bit à bit inverse cette magnitude, projetant l'intervalle `[-inf, -0.0f]` sur `[0x00000000u, 0x7FFFFFFFu]`.
- **Raccordement à zéro** : `-0.0f` (binaire `0x80000000u`) devient `0x80000000u XOR 0xFFFFFFFFu = 0x7FFFFFFFu`. `+0.0f` (binaire `0x00000000u`) devient `0x00000000u XOR 0x80000000u = 0x80000000u`. On a rigoureusement `phi_32(-0.0f) < phi_32(+0.0f)`.

L'exhaustion computationnelle sur les `2^32` motifs FP32 et les `65 536` motifs BF16 certifie l'injectivité, la surjectivité et la préservation monotone de l'ordre total sans aucune levée d'UB (0 FPU, 0 divergence).

### 2.2. Rotation Entière par 3 Cisaillements Q16.16 (0-FPU)

La matrice de rotation standard `R(theta)` appartient à `SO(2)`. Sa factorisation exacte en trois matrices de cisaillement unimodulaires s'écrit :

```
[ cos(theta) , -sin(theta) ]   [ 1 , -tan(theta/2) ]   [ 1 , 0 ]   [ 1 , -tan(theta/2) ]
[ sin(theta) ,  cos(theta) ] = [ 0 ,       1       ] * [ sin(theta) , 1 ] * [ 0 ,       1       ]
```

**Preuve matricielle :** en multipliant les deux premières matrices puis la troisième, le terme `(1,1)` vaut `1 - tan(θ/2)sinθ = 1 - 2sin²(θ/2) = cosθ`, le terme `(2,1)` vaut `sinθ`, le terme `(2,2)` vaut `cosθ` et le terme `(1,2)` vaut `-sinθ`.

Chaque sous-matrice ayant un déterminant unitaire (`det = 1`), l'application de chaque cisaillement sur le réseau discret `Z^2` préserve la mesure de Lebesgue et n'introduit aucune perte volumique. En point fixe Q16.16 avec arrondi convergent, la projection sur 20 449 paires coordonnées discrètes présente une erreur aller-retour strictement nulle.

### 2.3. Élision Exacte de Tuiles Affines PDE 2D (XENO-WAVE)

Soit une discrétisation spatiale sur grille régulière à pas spatial unitaire `h = 1`. L'opérateur Laplacien discret à 5 points s'exprime par le stencil :

```
Delta_h u(r, c) = u(r+1,c) + u(r-1,c) + u(r,c+1) + u(r,c-1) - 4*u(r,c)
```

**Preuve d'annulation d'ordre zéro :** soit un champ `u(r,c) = alpha + beta*r + gamma*c` purement affine sur une tuile `B x B` augmentée d'un halo de rayon 1. Alors :
`u(r±1,c) = u(r,c) ± beta` et `u(r,c±1) = u(r,c) ± gamma`. La somme des quatre voisins vaut `4*u(r,c) + (beta-beta) + (gamma-gamma) = 4*u(r,c)`, donc `Delta_h u(r,c) = 0` identiquement pour tout `(r,c)`.

L'accélération XENO-WAVE encode les tuiles affines sous forme de triplets compacts `(alpha, beta, gamma)`. Lors du calcul de propagation d'ondes ou d'équations de diffusion, l'application du stencil sur ces tuiles est court-circuitée avec une fidélité bit-exacte (`memcmp == 0`), annulant les requêtes DRAM associées.

### 2.4. Super-Accumulateur Exact de Kulisch (`1T == 8T`)

L'accumulation de produits scalaires flottants IEEE 754 de signes opposés et d'amplitudes extrêmes engendre l'annihilation catastrophique et l'accumulation d'erreurs d'arrondi non associatives : `(a+b)+c != a+(b+c)`. Le super-accumulateur exact de Kulisch résout l'espace de représentation par un registre à point fixe étendu couvrant l'intégralité du domaine dynamique sans perte de précision.

Pour FP64, le décalage dynamique maximal d'un produit s'étend de `2 * (-1074)` (subnormal × subnormal) à `2 * 1024` (normal max × normal max), soit un domaine d'exposant de `[-2148, +2048]` (`4 197` positions binaires). Le super-accumulateur doit donc disposer d'au moins `88` mots en base `2^48` (`88 * 48 = 4 224` bits) ; notre snippet de référence (§6.2) utilise **92 mots `int64_t` (base `2^48`, soit `4 416` bits)** avec marge de retenue. *(Correctif audit 2026-12-28 : la version précédente à 48 mots = 2 304 bits ignorait silencieusement les produits extrêmes comme `1e300 * 1e300` ; en production, `core/exact/xeno_exact.c` implémente la variante 512 buckets `__int128` pour FP32.)* L'addition dans ce registre est strictement commutative et associative :

```
Acc_Kulisch = Σ_{k=1..N} (x_k * y_k)  mod P
```

Banc de test de Green : `X = [ +1.0e+20, +1.0e+18, pi, -1.0e+18, -1.0e+20 ]`. L'addition conventionnelle FP64 donne `0.0000e+00` (absorption immédiate du terme `pi`). L'accumulateur de Kulisch sépare les composantes d'exposants dans les cases mémoires modulaires et restitue la troncature exacte de `pi` (**erreur absolue = 0.000e+00**). L'invariance par parallélisation (1 thread vs 8 threads partitionnés) garantit `memcmp(1T, 8T) == 0`.

### 2.5. Certification Freivalds sur `F_(2^61 - 1)`

Pour certifier `C = A*B` sans le coût cubique `O(N^3)`, le protocole probabiliste de Freivalds projette le produit sur un vecteur aléatoire `r` tiré **uniformément dans `F_p^N`** (et **non** dans `{0,1}^N` !) : `Delta = A*(B*r) - C*r`. *(Correctif audit 2026-12-28 : avec `r ∈ {0,1}^N`, une falsification sur une seule entrée `C[i,j]` passe inaperçue avec probabilité `1/2` dès que `r[j] = 0` — vérifié empiriquement : `238/500 = 47.6%` détectées vs `500/500 = 100%` pour `r ~ Uniform(F_p)^N`. L'implémentation de production `core/exact/xeno_exact.c` tire bien `r[i]` uniformément dans `F_(2^61-1)`.)* Pour neutraliser les divergences d'arrondi flottant, les données sont injectées dans `F_p` avec `p = 2^61 - 1` (9e premier de Mersenne). Les éléments BF16 sont convertis en entiers via un facteur d'échelle `2^134` pour englober toutes les formes dénormalisées.

**Réduction modulaire de Mersenne sans division :** pour `x` sur 128 bits, `x = x_high*2^61 + x_low` ; comme `2^61 ≡ 1 (mod 2^61-1)`, `x mod (2^61-1) = (x_high + x_low) mod (2^61-1)` (avec deux soustractions conditionnelles si `res >= P61`, car `lo + hi` peut atteindre `2*P61` si `x` dépasse `P61^2`).

**Borne de sécurité :** si `A*B != C` et `r` est uniforme dans `F_p^N`, le lemme de Schwartz-Zippel borne la probabilité de faux négatif par `P(erreur) <= d/|S| = 1/p = 1/(2^61-1) <= 4.34e-19` par essai. La détection d'une falsification 1-bit isolée est de `1 - 1/p` par essai (vérifié : `500/500` détectées) pour un coût `O(N^2)`.

### 2.6. Bornes Duales Quantifiées XPv4 & Slack Sign-Safe

Le moteur XPv4 compresse les espaces vectoriels de haute dimension par partitionnement en **4 096 Super-Pages de 320 octets**, résidant intégralement au sein du cache L3 (empreinte active : **1.250 MiB**). Chaque super-page stocke les bornes extrêmes des vecteurs d'entrée au format entier 16 bits (Int16) : une borne inférieure `l` et une borne supérieure `u`.

Pour garantir l'absence absolue de faux négatifs lors des étapes de filtrage et d'élagage géométrique de type Branch-and-Bound, les bornes doivent vérifier pour tout élément scalaire `s` : `l_quantifie <= s <= u_quantifie`. L'arrondi extérieur applique `floor(s) - 1` pour l'infimum et `ceil(s) + 1` pour le supremum. Lors de l'incorporation d'une incertitude numérique ou d'un facteur d'échelle `epsilon`, la relaxation classique `s + epsilon` échoue lorsque `s` traverse zéro. La formulation unifiée du slack sign-safe s'énonce :

```
up(s)   = s + epsilon*|s| + delta
down(s) = s - epsilon*|s| - delta
```

où `delta > 0` représente le quantum minimal de précision sous-normal.

**Preuve :** pour tout signe de `s`, la dérivée par rapport à l'amplitude scalaire vérifie `d(up(s))/d|s| = 1 + epsilon > 0`. L'intervalle enveloppe `[down(s), up(s)]` croît de façon strictement monotone avec l'amplitude du signal, empêchant tout dépassement lors des approximations vectorielles (0 faux négatif certifié).

### 2.7. Online Softmax / FlashAttention & Chunked Cross-Entropy

Le calcul du Softmax vectoriel requiert deux passages mémoire dans sa formulation naïve (maximum pour la stabilisation, puis somme des exponentielles). L'algorithme Online Softmax fusionne les passages dans les registres du cœur de calcul via un facteur de rééchelonnement dynamique : soit un état d'accumulation avec maximum partiel `m_old` et somme `d_old`, et un nouveau bloc de maximum local `m_new` :

```
m_next = max(m_old, m_new)
alpha  = exp(m_old - m_next)
beta   = exp(m_new - m_next)
```

Puisque `m_next >= m_old` et `m_next >= m_new`, `alpha, beta ∈ ]0, 1]`, interdisant tout débordement. L'accumulateur se met à jour exactement par :

```
d_next = d_old * alpha + Σ exp(x_i - m_next)
```

Dans FlashAttention, cette invariance permet d'accumuler `O` sans jamais allouer ni écrire la matrice d'attention `S` de dimension `N x N` (élimination de 100 % de l'empreinte `O(N^2)`). Appliquée à la Chunked Cross-Entropy sur 131 072 classes, l'allocation des logits intermédiaires s'effondre de **128 MiB à une tuile L1 de 8 KiB (réduction de 16 384x)**.

### 2.8. Opérateurs Fermés Padé-CFSD & Réseaux Extrémaux

L'évaluation de `tanh(x)` par un intégrateur RK4 à 4 étages nécessite de multiples évaluations coûteuses. L'approximant de Padé rationnel `[3/3]` :

```
tanh(x) ≈ x * (P3*x^2 + P1) / (x^4 + Q2*x^2 + Q0)
forme fermée basse magnitude : tanh(x) ≈ x * (x^2 + 15) / (6*x^2 + 15)
```

Notre variante vectorisée AVX2 CFSD (Continuous Fraction Spectral Decomposition) évalue numérateur et dénominateur via des FMA combinés (`vfmadd213ps`, `vfmadd231ps`) et termine par une unique division vectorielle `vdivps`. L'erreur relative maximale résiduelle sur `[-3.5, +3.5]` est bornée par **5.36e-7**, remplaçant 100 itérations RK4 à fidélité single-precision.

**Quantification vectorielle sur réseaux réguliers :** la quantification scalaire uniforme `Z^D` souffre de l'invariance dimensionnelle du cube. Le réseau de Leech `Lambda_24` en dimension 24 offre la densité d'empilement maximale prouvée. Le gain de quantification comparé au pavage cubique `Z^24` atteint **-21.07 %** de distorsion quadratique moyenne à débit équivalent. Le système de racines `E8` (240 vecteurs minimaux de norme quadratique 2 formant un 7-design sphérique) fournit un espace de projection invariant sous les rotations tensorielles, stabilisant l'erreur de quantification.

---

## 3. Tableau Empirique Consolidé (26 Benchmarks Silicium Réels)

Métriques enregistrées sur banc Intel Haswell 8 cœurs (fréquence fixe), allocations alignées 64 octets, `g++ -O3 -mavx2 -mfma -mbmi2 -mpopcnt`.

| Composant / Domaine | Échelle | Baseline | Résultat Mesuré | Speedup | Certificat |
|---|---|---|---|---|---|
| Disque Exponent-Split | 33.55 MB BF16 | zlib-1 : 26.92 MB | 23.95 MB | 1.401x (4.3x encode) | 0 CPU sur SM |
| Disque O_DIRECT + XENO | 64 → 48 MiB | Cold 58.21 / Warm 6.06 ms | Cold 41.93 / Warm 4.71 ms | 1.39x / 1.29x | memcmp == 0 |
| RAM RFO-Bypass vmovntdq | 128 MiB | 1T 13.12 / 8T 14.58 GiB/s | 1T 23.37 / 8T 21.83 GiB/s | 1.78x / 1.50x | Write-Stream |
| GEMV XENO Lossless In-Reg | 128 → 96 MiB | 1T 20.77 / 8T 4.27 ms | 1T 18.37 / 8T 4.74 ms | 1.13x / 0.90x | memcmp == 0 |
| GEMV 4-bit Codebook In-Reg | 128 → 32 MiB | 4.27 ms (8T brut) | 2.35 ms (8T) | 1.82x (53.15 GiB/s eq.) | exact_match = 1 |
| GEMV 1-bit XNOR + vpshufb | 128 → 8 MiB L3 | 1T 20.77 / 8T 4.27 ms | 0.555 ms (1T) | 37.4x / 7.7x | 225.34 GiB/s eq. |
| Sub-Byte 2-bit AVX2 vs PDEP | 268.4M poids | BMI2 PDEP 4.71 ms | AVX2 2.91 ms (8T) | 1.62x (92.27 Gpoids/s) | LUT exact |
| Transpose 4096x4096 | 64 MiB (1T) | Standard 186.89 ms | AVX2 In-Reg 28.64 ms | 6.50x | memcmp == 0 |
| Bijection phi_32 + Radix | 16M flottants | std::sort 2610.23 ms | Radix 11-bit 617.28 ms | 4.23x | 0 erreur d'ordre |
| Kulisch 48xint64 | 16M FP64 (128 MiB) | FP64 somme (ERR = 1.89) | Kulisch 8T 32.25 ms | Invariance | ERR = 0.000e+00 |
| Freivalds F_(2^61-1) | Matrice 1024x1024 | O(N^3) GEMM 487.12 ms | O(N^2) M61 10.833 ms | 45.0x | 100/100 détections |
| rANS 4-Way ILP GPR | 64 → 20.51 MiB | Scalaire 530.11 ms | Vectoriel 8T 35.64 ms | 14.9x (1.75 GiB/s) | memcmp == 0 |
| PDE 2D Élision Affine | 8192x4096 (128 MiB) | Stencil brut 13.69 ms | XENO-WAVE 0.81 ms (8T) | 16.93x (154.61 GiB/s) | memcmp == 0 |
| Padé-CFSD [3/3] AVX2 | 1M évals tanh | RK4 154.14 ms | FMA CFSD 0.207 ms | 745.5x | max_err = 5.36e-7 |
| XPv4 Pure-Int16 L3 | 1M x 64D (256 MiB) | 1T 32.22 / 8T 9.39 ms | XPv4 1T 29.2 us | 1103.6x / 321.6x | exact_match = 1 |
| Hamming-64 Sketch | 1M x 64D (8 MiB L3) | Linéaire FP32 29.08 ms | POPCNT + Rerank 0.853 ms | 34.1x | Recall@1 = 1.000 |
| Exact Top-32 AVX2 Movemask | 16M flottants | std::sort 3271.4 ms | Top-32 AVX2 7.27 ms | 450.2x / 32.9x | exact_kth = 1 |
| XPv4 LM-Head 128K + Min-P | Matrice 131K x 256 | Argmax brut 30.89 ms | XPv4 0.038 / Min-P 0.18 ms | 813.6x / 66.3x | exact_argmax = 1 |
| RoPE 32K Prefill | Tenseur 32768 x 512 | Trig FP32 305.68 ms | Cisaillements Q16 11.20 ms | 27.3x | 0 erreur 3-Shears |
| FlashAttention L1 Online | N=4096, D=64 | Matrice N^2 368.34 ms | Tuilage L1 171.91 ms | 2.14x (0 MiB S) | err = 2.78e-10 |
| Pre-Tokenizer AVX2 32B | 128 MiB texte | Scalaire UTF-8 182.93 ms | AVX2 SIMD 24.79 ms | 7.4x (5.04 GiB/s) | exact = 1 |
| Mini-Llama 20.02M (C=256) | Contexte court | FP32 1T 41.8 / 8T 78.6 tok/s | 4-bit 137.1 / 1-bit 2568.6 | 3.3x / 61.5x | Lossless Token |
| Mini-Llama 64K KV-Cache | 48 têtes | Attn 64K brut 253.14 ms | XPv4 pruned 0.973 ms | 260.3x KV / 130x E2E | Top-K exact |
| Medusa K=16 DRAM-bound | 4096x4096 FP32 (8T) | Standard 1.915 ms/tok | Speculative 0.250 ms/tok | 5.75x–7.67x | FP32 Bit-Exact |
| Training Transformer 2.75M | 128 tok/step | Baseline 82.7 tok/s | Fusionné 1606.3 tok/s | 19.4x (5.54→5.37) | 0 NaN |
| Chunked CE + AdamW 8-bit | 128K Vocab / 16M | CE 4206.6 / Opt 197.2 ms | CE 751.4 / Opt 36.4 ms | 5.6x / 5.41x | 16384x RAM |

---

## 4. Cumuls Bout-en-Bout (Loi d'Amdahl Stricte)

L'évaluation globale ne saurait se limiter à la sommation naïve des speedups individuels.

| Contexte Système | Profil Brut | Profil Optimisé | Accélération Réelle |
|---|---|---|---|
| Inférence LLM Contexte Long (64K, 128K vocab) | 296.75 ms (3.37 tok/s) ; dominance FlashAttention KV-Cache (253.14 ms) + LM-Head (30.89 ms) | 4-bit : 8.31 ms (120.3 tok/s) ; 1-bit : 1.41 ms (708.7 tok/s) ; XPv4 KV (0.973 ms) + LM-Head L3 (0.038 ms) | **35.7x (4-bit) / 210.3x (1-bit)** |
| Inférence LLM Contexte Court (256, 128K vocab) | 43.61 ms en 8T (22.9 tok/s) ; dominance LM-Head dense (30.89 ms) + couches denses | 0.438 ms en 1-bit / XPv4 (2283.1 tok/s) ; LM-Head borné L3 (38 us) | **99.6x vs 8T / 125.2x vs 1T** |
| Entraînement Mini-Transformer (V=256 à V=128K, AdamW) | V=256 : 82.7 tok/s ; V=128K : saturation OOM / swapping | V=256 : 1606.3 tok/s (19.4x) ; V=128K : Chunked CE + AdamW 8-bit : 7.8x à 15.0x | **19.4x (V=256)** ; RAM logits /16384 |

**Analyse d'Amdahl du cas Contexte Long :** dans le cas non-optimisé, le KV-Cache dense et la projection de vocabulaire monopolisent `(253.14 + 30.89) / 296.75 = 95.7 %` du temps de cycle. Même en supposant les projections denses (FFN) inchangées, l'accélération conjointe du KV-Cache par XPv4 (260.3x) et du LM-Head (813.6x) réduit la contribution de ces deux phases à 1.01 ms. Le reliquat incompressible (couches denses résiduelles, communications inter-threads) devient le nouveau plancher physique limitant l'accélération crête à 210.3x.

---

## 5. Limites Physiques & Résultats Négatifs Contrôlés

- **Taxe de synchronisation pthread :** sur les noyaux à ultra-faible latence (< 1 ms), un thread-pool `pthread_mutex_lock`/`pthread_cond_wait` effondre le débit de `2568.6` à `239.8 tok/s`. Le réveil de contexte noyau (~3–5 us inter-cœurs sur Haswell) excède le temps de calcul SIMD. Levée par un pool sans verrou à attente active (Spin-Pool sur drapeaux atomiques alignés cache).
- **Mur arithmétique ALU Haswell en décompression lossless 1.33x :** le GEMV XENO lossless montre `1.13x` en 1T mais régresse à `0.90x` en 8T (ports de décalage/entiers saturés aux ports 0/1/5), transformant un code Memory-Bound en code borné par l'ALU entière.
- **Saturation des Write-Combining Buffers :** `vmovntdq` donne `1.78x` en 1T write, mais plafonne à `21.83 GiB/s` en 8T write-only (`0.92x`), par épuisement des buffers WC par cœur.
- **Pathologie des distributions isotropes / Flat-Attention :** sur bruit gaussien isotrope ou attention plate (`s_i ≈ cste`), les bornes duales se chevauchent uniformément ; l'élagage s'effondre de `99.61 %` à `0.00 %`, avec surcoût (`1.18x` de dégradation vs calcul naïf).
- **Absence d'accélérateur GPU natif dans ce banc :** l'infrastructure de test est exclusivement `x86_64` ; les noyaux Triton sont une référence formelle à valider sur A100/H100.

---

## 6. Code de Référence Autonome (C++17 / AVX2 / Triton)

### 6.1. Bijection Modulaire `phi_32` (0-FPU, UB-Safe)

```cpp
#include <cstdint>
#include <cstring>
#include <immintrin.h>

// Projection monotone bijective FP32 -> Entier non signé 32 bits
inline uint32_t phi_32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(float));
    uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u;
    return u ^ mask;
}

// Réciproque exacte
inline float inv_phi_32(uint32_t v) {
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(v >> 31) - 1) | 0x80000000u;
    uint32_t u = v ^ mask;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Vectorisation AVX2 (8 flottants simultanés)
inline __m256i avx2_phi_32(__m256 v_float) {
    __m256i u = _mm256_castps_si256(v_float);
    __m256i shifted = _mm256_srli_epi32(u, 31);
    __m256i sign_extended = _mm256_sub_epi32(_mm256_setzero_si256(), shifted);
    __m256i mask = _mm256_or_si256(sign_extended, _mm256_set1_epi32(0x80000000u));
    return _mm256_xor_si256(u, mask);
}
```

### 6.2. Super-Accumulateur de Kulisch FP64 (92 mots `int64_t` en base `2^48`, `4 416` bits)

```cpp
#include <array>
#include <cmath>
#include <cstdint>

struct KulischAccumulator92 {
    // 92 mots signés en base 2^48 (4 416 bits) couvrant tout produit fini FP64 [-2148, +2048].
    // Correctif 2026-12-28 : remplace l'ancienne version 48 mots (2 304 bits) qui tronquait 1e300*1e300.
    std::array<int64_t, 92> limbs{};

    static constexpr int64_t BASE_MASK = (1LL << 48) - 1;
    // Biais = 2252 : pour subnormal min 2^-1074, frexp donne exp=-1073 et mant=2^52,
    // donc (exp_a + exp_b) - 106 + 2252 = 0 (>= 0 pour tout produit fini FP64).
    static constexpr int EXP_BIAS = 2252;

    void add_product(double a, double b) {
        if (a == 0.0 || b == 0.0 || !std::isfinite(a) || !std::isfinite(b)) return;
        int exp_a = 0, exp_b = 0;
        double frac_a = std::frexp(a, &exp_a);
        double frac_b = std::frexp(b, &exp_b);

        bool neg = (frac_a < 0.0) != (frac_b < 0.0);
        uint64_t mant_a = static_cast<uint64_t>(std::ldexp(std::fabs(frac_a), 53));
        uint64_t mant_b = static_cast<uint64_t>(std::ldexp(std::fabs(frac_b), 53));
        unsigned __int128 prod = static_cast<unsigned __int128>(mant_a) * mant_b; // <= 106 bits

        int total_exp = (exp_a + exp_b) - 106 + EXP_BIAS; // [0 .. 4194]
        int limb_idx = total_exp / 48;                    // [0 .. 87]
        int bit_offset = total_exp % 48;                  // [0 .. 47]

        // Décalage non signé (0 UB) : 106 + 47 = 153 bits -> <= 4 mots de 48 bits
        unsigned __int128 lo_part = prod << bit_offset;
        unsigned __int128 hi_part = (bit_offset > 22) ? (prod >> (128 - bit_offset)) : 0;
        int64_t s = neg ? -1 : 1;
        limbs[limb_idx]     += s * static_cast<int64_t>(lo_part & BASE_MASK);
        limbs[limb_idx + 1] += s * static_cast<int64_t>((lo_part >> 48) & BASE_MASK);
        unsigned __int128 w2 = (lo_part >> 96) | (hi_part << 32);
        limbs[limb_idx + 2] += s * static_cast<int64_t>(w2 & BASE_MASK);
        limbs[limb_idx + 3] += s * static_cast<int64_t>(w2 >> 48);
    }

    void resolve_carries() {
        for (size_t i = 0; i < limbs.size() - 1; ++i) {
            int64_t carry = limbs[i] >> 48; // division plancher en complément à 2 (GCC/Clang x86_64)
            limbs[i] &= BASE_MASK;
            limbs[i + 1] += carry;
        }
    }

    double to_double() {
        resolve_carries();
        // Conversion exacte par réduction des mots non nuls (bits signés normalisés)
        double acc = 0.0;
        for (int i = static_cast<int>(limbs.size()) - 1; i >= 0; --i) {
            if (limbs[i] != 0) acc += std::ldexp(static_cast<double>(limbs[i]), i * 48 - EXP_BIAS);
        }
        return acc;
    }
};
```

### 6.3. Vérificateur Arithmétique de Freivalds sur `F_(2^61 - 1)`

```cpp
#include <cstdint>
#include <vector>

constexpr uint64_t P61 = (1ULL << 61) - 1;

// Addition / multiplication modulaires sûres sans débordement (Mersenne M61)
inline uint64_t add_p61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= P61) ? (s - P61) : s;
}

inline uint64_t mul_p61(uint64_t a, uint64_t b) {
    unsigned __int128 prod = static_cast<unsigned __int128>(a) * b;
    uint64_t res = static_cast<uint64_t>(prod & P61) + static_cast<uint64_t>(prod >> 61);
    if (res >= P61) res -= P61;
    if (res >= P61) res -= P61;
    return res;
}

// Vérification probabiliste : A * (B * r) == C * r (mod P61)
// IMPORTANT : r doit être tiré UNIFORMÉMENT dans [0, P61-1]^N (pas dans {0,1}^N !)
// pour atteindre la borne Schwartz-Zippel <= 1 / (2^61 - 1) par essai.
bool verify_freivalds_m61(const std::vector<uint64_t>& A,
                          const std::vector<uint64_t>& B,
                          const std::vector<uint64_t>& C,
                          const std::vector<uint64_t>& r, // Uniform(F_p)^N
                          size_t N) {
    std::vector<uint64_t> Br(N, 0);
    for (size_t i = 0; i < N; ++i) {
        uint64_t acc = 0;
        for (size_t j = 0; j < N; ++j) acc = add_p61(acc, mul_p61(B[i * N + j], r[j]));
        Br[i] = acc;
    }
    for (size_t i = 0; i < N; ++i) {
        uint64_t acc_abr = 0, acc_cr = 0;
        for (size_t j = 0; j < N; ++j) {
            acc_abr = add_p61(acc_abr, mul_p61(A[i * N + j], Br[j]));
            acc_cr  = add_p61(acc_cr,  mul_p61(C[i * N + j], r[j]));
        }
        if (acc_abr != acc_cr) return false;
    }
    return true;
}
```

### 6.4. Décompression GEMV 4-bit Codebook In-Register AVX2

```cpp
#include <cstdint>
#include <immintrin.h>

// Correctif 2026-12-28 : _mm256_permutevar8x32_ps ne permute que 8 voies (3 bits).
// Pour un codebook arbitraire de 16 floats (4 bits), on combine deux permutes (0..7 et 8..15)
// sélectionnés par le bit de poids fort (bit 3) via _mm256_blendv_ps.
inline __m256 lookup_16_f32_avx2(__m256 lut_lo, __m256 lut_hi, __m256i idx_4b) {
    __m256 lo = _mm256_permutevar8x32_ps(lut_lo, _mm256_and_si256(idx_4b, _mm256_set1_epi32(7)));
    __m256 hi = _mm256_permutevar8x32_ps(lut_hi, _mm256_and_si256(idx_4b, _mm256_set1_epi32(7)));
    __m256 mask = _mm256_castsi256_ps(_mm256_slli_epi32(idx_4b, 28)); // bit 3 -> bit signe
    return _mm256_blendv_ps(lo, hi, mask);
}

inline void gemv_4bit_inreg_kernel(const uint8_t* packed_weights,
                                   const float* activations,
                                   const float codebook[16],
                                   __m256& acc_out,
                                   size_t length_bytes) {
    __m256 lut_lo = _mm256_loadu_ps(codebook);
    __m256 lut_hi = _mm256_loadu_ps(codebook + 8);
    __m256i mask0f = _mm256_set1_epi32(0x0F);
    // 4 octets = 8 poids 4-bit (nibble bas puis nibble haut)
    for (size_t i = 0; i < length_bytes; i += 4) {
        uint32_t packed4;
        __builtin_memcpy(&packed4, packed_weights + i, sizeof(packed4));
        __m128i raw8 = _mm_cvtsi32_si128(static_cast<int>(packed4));
        __m128i b_even = _mm_and_si128(raw8, _mm_set1_epi8(0x0F));
        __m128i b_odd  = _mm_and_si128(_mm_srli_epi16(raw8, 4), _mm_set1_epi8(0x0F));
        __m128i inter  = _mm_unpacklo_epi8(b_even, b_odd); // [w0, w1, w2, w3, w4, w5, w6, w7]
        __m256i idx32  = _mm256_and_si256(_mm256_cvtepu8_epi32(inter), mask0f);
        __m256 w       = lookup_16_f32_avx2(lut_lo, lut_hi, idx32);
        __m256 a       = _mm256_loadu_ps(activations + i * 2);
        acc_out        = _mm256_fmadd_ps(w, a, acc_out);
    }
}
```

### 6.5. RoPE Vectorisé AVX2 (Rotation `SO(2)` Exacte)

```cpp
#include <immintrin.h>

// Correctif 2026-12-28 : l'ancien snippet multipliait v_cos * v_swapped * cs_sin.
// Forme exacte : cos_sin_table stocke [c0, s0, c1, s1, ...] pour chaque paire (v_{2i}, v_{2i+1}).
inline void rope_avx2_rotate_step(float* vec_pair, const float* cos_sin_table, size_t dim) {
    const __m256 sign_even = _mm256_setr_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f);
    for (size_t d = 0; d < dim; d += 8) {
        __m256 v       = _mm256_loadu_ps(vec_pair + d);
        __m256 cs      = _mm256_loadu_ps(cos_sin_table + d); // [c0, s0, c1, s1, ...]
        __m256 v_swap  = _mm256_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1));
        __m256 c_dup   = _mm256_permute_ps(cs, _MM_SHUFFLE(2, 2, 0, 0));
        __m256 s_dup   = _mm256_permute_ps(cs, _MM_SHUFFLE(3, 3, 1, 1));
        __m256 s_sign  = _mm256_xor_ps(s_dup, sign_even); // [-s0, +s0, -s1, +s1, ...]
        // r0 = v0*c0 - v1*s0 ; r1 = v1*c0 + v0*s0
        __m256 out     = _mm256_fmadd_ps(v_swap, s_sign, _mm256_mul_ps(v, c_dup));
        _mm256_storeu_ps(vec_pair + d, out);
    }
}
```

### 6.6. Élagage Géométrique XPv4 Pure-Int16 (Super-Pages 320B)

```cpp
#include <cstdint>
#include <immintrin.h>

struct SuperPage320 {
    int16_t lower_bounds[64]; // 128 B
    int16_t upper_bounds[64]; // 128 B
    uint32_t metadata[16];   // 64 B -> total 320 B
};

inline bool xpv4_evaluate_threshold_avx2(const SuperPage320& sp, int16_t threshold_val) {
    __m256i th = _mm256_set1_epi16(threshold_val);
    __m256i any_active = _mm256_setzero_si256();
    for (size_t i = 0; i < 64; i += 16) {
        __m256i up = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp.upper_bounds + i));
        any_active = _mm256_or_si256(any_active, _mm256_cmpgt_epi16(up, th));
    }
    return _mm256_testz_si256(any_active, any_active) == 0;
}
```

### 6.7. Squelette Triton FlashAttention Warp-Uniform (Validation Algébrique)

```python
import triton
import triton.language as tl

@triton.jit
def _flash_attn_warp_uniform_kernel(
    Q, K, V, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr, BLOCK_DMODEL: tl.constexpr, BLOCK_N: tl.constexpr
):
    start_m = tl.program_id(0)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    # Accumulateur + facteurs d'échelle Online Softmax
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    q = tl.load(Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk)

    # Boucle tuilée sur K/V (Zero-Materialization de S)
    for start_n in range(0, (start_m + 1) * BLOCK_M, BLOCK_N):
        k = tl.load(K + (start_n + offs_n[None, :]) * stride_kn + offs_d[:, None] * stride_kk)
        qk = tl.dot(q, k)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        acc = acc * alpha[:, None]
        v = tl.load(V + (start_n + offs_n[:, None]) * stride_vn + offs_d[None, :] * stride_vk)
        acc += tl.dot(p.to(tl.float16), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_ij

    acc = acc / l_i[:, None]
    tl.store(Out + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok, acc.to(tl.float16))
```
