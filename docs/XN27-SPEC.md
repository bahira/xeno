# XN27 - spécification du format (v1)

Statut : document normatif pour toute implémentation tierce. L'implémentation
de référence est `core/xeno_core.h` (header-only) ; toute divergence entre ce
document et le code est un bug de l'un ou de l'autre, pas une variante.

Prérequis d'exécution (le format les suppose) : `int` de 32 bits, IEEE-754
binary32/binary64, arithmétique little-endian (les int32/float/int64 sont
relus par `memcpy` de l'hôte). Le décodeur n'exige ni AVX2, ni OpenMP : seul le
mode 6b (hors XN27) et certains outils en ont besoin.

## 1. Conteneur

```
offset 0 : 'X' 'N' '2' '7'
offset 4 : u8 mode_byte
offset 5 : taille d'origine, u64 LE si (mode_byte & 0x80), sinon u32 LE
puis     : payload
```

`mode_byte & 0x7F` est le mode (0..5), le bit 7 annonce l'en-tête étendu
(taille u64, ce qui lève la limite historique de 4 Gio). Taille d'en-tête :
13 octets si étendu, 9 sinon. Le payload occupe le reste exactement ; un
décodeur ne doit rien lire au-delà.

| Mode | Nom | Payload |
|---|---|---|
| 0 | brut | les octets d'origine |
| 1 | small-alpha | §2 |
| 2 | int32-predict | §3 |
| 3 | image RGB | §4 |
| 4 | BWT/LZP | §5 |
| 5 | float-predict | §3 (mêmes règles, floats) |

## 2. Mode 1 - small-alpha

```
u8 K (1..16)
u8 alphabet[K]
données codées par l'encodeur arithmétique (§6)
```

Modèle : K symboles, contexte de 12 bits `ctx = ((ctx << 4) | s) & 0xFFF`
(4096 contextes). Chaque contexte a K fréquences `u16` initialisées à 1 et un
total. Après chaque symbole : `f[s] += 8`, `total += 8` ; si `total >= 16384`,
recadrage `f[k] = (f[k] >> 1) | 1` et nouveau total. K == 1 : les données sont
remplacées par `memset(out, alphabet[0], N)`, aucun octet codé.

## 3. Modes 2 et 5 - prédiction d'ordre 2 + tANS

En-tête du payload (36 octets) :

```
0  : qa, qb, qc        3 x 4 octets (coefficients Q8.8 en mode 2, float en mode 5)
12 : x0, x1            premières valeurs (4 octets chacune)
20 : len0..len3       4 x u32 LE, longueurs des 4 flux tANS
36 : flux tANS        len0 || len1 || len2 || len3
```

Les coefficients sont résolus par moindres carrés sur les 8192 premiers
échantillons (matrice 3x3 symétrique + epsilon 1e-9, élimination de Gauss avec
pivot partiel, opérations `volatile` : aucune contraction FMA du compilateur
ne peut changer les octets produits). Pour `i` de 2 à n-1 :

- mode 2 : `pred = (qa*x[i-1] + qb*x[i-2] + qc + 128) >> 8` (int64, shift
  arithmétique), `zz = zigzag32(x[i] - pred)` ;
- mode 5 : `pred = canon(fmaf(a, x[i-1], fmaf(b, x[i-2], c)))` où `canon(p)` vaut
  `0.0f` si p est NaN/Inf/-0.0, puis
  `zz = zigzag32(phi_f32(bits(x[i])) - phi_f32(bits(pred)))` avec
  `phi_f32(u) = (u & 0x80000000) ? -(int32)(u & 0x7FFFFFFF) - 1 : (int32)u`.

Les `zz` sont découpés en 4 plans d'octets (octet 0, 1, 2, 3 de chaque valeur),
chacun étendu à un multiple de 8 octets et codé par le moteur tANS (§7).
Décodage : reconstruire `base` comme à l'encodage puis
`x[i] = base + unzigzag32(zz)` (`unzigzag32(z) = (z>>1) ^ -(z&1)`), ou pour le
mode 5 le chemin inverse de `phi_f32`.

## 4. Mode 3 - image RGB

```
0 : W, H u32 LE
8 : len0..len2  3 x u32 LE
20 : flux tANS des canaux plans G, (R-G), (B-G)
```

Chaque canal est prédit par un filtre de Paeth (`a` = gauche, `b` = haut,
`d` = diagonale, prédicteur de Paeth standard sur u8) puis codé en tANS sur
`W*H` échantillons étendus à un multiple de 8. Reconstruction : dé-prédire
chaque canal, puis `R = G + c1`, `B = G + c2` (modulo 256).

## 5. Mode 4 - BWT

```
u8 ul (0/1 : LZP appliqué ou non)
u8 esc          présent seulement si ul == 1
u32 sn          taille BWT (après LZP éventuel)
u32 pidx        index primaire du BWT
données codées par l'encodeur arithmétique (§6)
```

Pipeline à l'encodage : LZP optionnel (gardé seulement si `ls*2 < N`), BWT
(tri de suffixes par doublement de préfixe), MTF, RLE, codage arithmétique à
16 symboles.

LZP : symbole d'échappement = octet le moins fréquent ; table de 65536
entrées indexée par `(contexte 4 octets * 2654435761) >> 16` ; les 4 premiers
octets sont émis bruts (un échappement littéral s'écrit `esc, 0`) ; une
répétition de m >= 3 octets s'écrit `esc, m-2` (m <= 257), reconstruite depuis
la table.

Codage MTF+RLE : alphabet de 16 symboles `fr[16]` init 1, adaptation `+16`,
recadrage à 16384 (`(f>>1)|1`). Un index MTF `idx > 0` termine une suite de
zéros `rz` : on émet d'abord les chiffres binaires LSB-first de `rz-1`
(symbole = chiffre+1, 0 ou 1), puis `idx+1` si `idx <= 13`, sinon
`15, (idx-14)>>4, (idx-14)&0xF`. `idx == 0` incrémente simplement `rz`.

BWT inverse : table de fréquences cumulées, `lf[i] = base[c]++`, puis
`pos = pidx; for i = sn-1..0 { out[i] = in[pos]; pos = lf[pos]; }`.

## 6. Encodeur arithmétique (Subbotin « carryless »)

État encodeur : `low:u32 = 0`, `range:u32 = 0xFFFFFFFF`.

```
normalize(enc):
  tant que ((low XOR (low+range)) < 2^24) ou (range < 2^16, puis range = -low & 0xFFFF) :
      émettre (low >> 24) ; range <<= 8 ; low <<= 8

encode(cum, freq, total):
  range /= total ; low += cum * range ; range *= freq ; normalize

finish : émettre 4 octets (low >> 24) avec low <<= 8 après chaque octet
```

Décodeur : lire 4 octets dans `code` (les octets manquants comptent 0 - un flux
tronqué produit du bruit, il ne dépasse jamais le buffer).

```
freq(total)      : range /= total ; retourne (code - low) / range
update(cum,freq) : low += cum * range ; range *= freq ; normalize (lire un octet)
```

## 7. Moteur tANS 8 voies (TLOG = 10)

Constantes : `L = 1024`, `SP = 643` (pas de propagation de table, 643 premier).

**Distribution de la table** : pour s de 0 à 255, répéter `norm[s]` fois :
`ts[p] = s ; p = (p + 643) & 1023`.

**Normalisation des fréquences** (`norm`) : `f = counts[s] * L / total` (au
moins 1 pour tout symbole présent), puis redistribution du reste : tant que
`rem > 0` incrémenter le symbole qui maximise `counts[s] / norm[s]` ;
tant que `rem < 0` décrémenter le plus grand `norm[s] > 1`.

**En-tête d'un flux tANS** :

```
u8 : 0x01, ou 0xFF suivi d'un u8 (cas run : une seule valeur, N copies)
u8 : ns - 1
ns x (u8 symbole, u16 norm LE)
8 x u16 : état initial (bits 0..9) et position de bit (bits 11..13)
8 x u32 : longueur des données de chaque voie
données des 8 voies, concaténées
```

**Table de décodage** : `sub = norm[s]` par symbole ; pour i de 0 à 1023 :
`s = ts[i] ; sub_i = nsub[s]++ ; nb = 10 - (bitlen(sub_i) - 1)` ;
`tbl[i] = ((sub_i << nb) - L) << 20 | nb << 16 | s`.

**Encodage** (voie l) : état initial `L` ; pour les symboles en ordre inverse :
`nb = (state + dNb[s]) >> 16` avec `dNb[s] = (m << 16) - (f << m)`,
`m = 10 - (bitlen(f) - 1)` ; émettre les `nb` bits bas de l'état (MSB d'abord,
via l'accumulateur bit), puis `state = et[dFS[s] + (state >> nb)]` avec
`dFS[s] = ss[s] - f` et `et` rempli à `L + i` pour chaque sous-valeur.

**Décodage** : les 8 voies sont décodées en parallèle, `N/8` symboles chacune ;
chaque voie lit `nb` bits (bits de poids fort d'abord, à travers des mots de 64
bits chargés par `memcpy`), `s = tbl[state & 1023] & 0xFF`, puis
`state = (tbl[...] >> 20) + (bits & ((1 << nb) - 1))`. La sortie entrelace :
symbole k de la voie l va à `out[k*8 + l]`.

**Taille non multiple de 8** : l'encodeur étend à `Np = N arrondi au multiple de
8` en répétant le dernier octet ; le décodeur DOIT être appelé avec le même N
(la taille étendue n'est pas stockée dans le flux tANS). Dans XN27, tous les
appels sont déjà multiples de 8 (plans d'octets étendus, `W*H` étendu).

## 8. Auto-routeur (politique d'encodeur, non normative)

Un décodeur n'utilise que `mode_byte`. L'encodeur de référence choisit ainsi :
K <= 16 symboles distincts -> mode 1 ; sinon texte ASCII > 85 % -> mode 4 ;
sinon détection d'image (largeur parmi 32..1024, gradient vertical < 25) ->
mode 3 ; sinon, pour N multiple de 4 et >= 32, heuristique float (valeurs
finies, variation régulière) -> mode 5, sinon mode 2 ; sinon entropie H0 < 7.9
-> mode 4 ; sinon mode 0 (brut).

## 9. Limites et décodage hostile

Le décodeur de référence applique, dans cet ordre :

- `on` (taille déclarée) est non fiable : rejet si `on > (SIZE_MAX - 65536) / 6`
  avant tout calcul de taille d'espace de travail ;
- mode 0 : rejet si `on > longueur du payload` ;
- modes 2/5 : rejet si `on % 4 != 0` ;
- chaque décodeur de mode revérifie ses longueurs internes : somme des flux
  <= payload, `sn <= capacité de sortie`, `pidx < sn`, `W*H` sans débordement
  et `W*H*3 <= capacité`, table tANS sommant exactement à L, `total64` des
  voies <= `2*N + 1024` ;
- aucune écriture au-delà de `on` octets de sortie, aucune lecture au-delà du
  payload (les octets manquants du range coder comptent 0).

## 10. Déterminisme

Les octets produits sont identiques pour gcc -O0/-O2/-O3 et clang -O2 sur
x86-64 : les calculs flottants sensibles passent par des helpers `volatile`
(`xfp_add`, `xfp_sub`, `xfp_mul`, `xfp_div`), et le mode 5 utilise `fmaf`
explicitement. Aucun choix ne dépend de l'ordre d'évaluation, du nombre de
threads ou de l'hôte.

## 11. Vecteurs de test

`tests/xeno_golden_vectors.json` (généré par `tests/xeno_det_driver.c`, rejoué
en CI contre gcc et clang) :

| cas | mode | entrée | sortie | SHA-256 |
|---|---|---|---|---|
| raw_random | 0 | 8192 | 8205 | `11ec13cf...48503e` |
| small_alphabet | 1 | 4096 | 1524 | `a41e2386...eccd603` |
| ascii_text | 4 | 5312 | 111 | `b72148ca...97942b` |
| rgb_gradient | 3 | 3072 | 401 | `9e151730...c769c793` |
| float_ramp | 5 | 16384 | 57 | `75b2d673...c2f75` |
| int32_ramp | 2 | 16384 | 121 | `ddccc9a4...d7cd1` |

Une implémentation tierce est conforme si elle décode ces vecteurs à l'octet
près et si son encodeur produit, pour ces entrées, les mêmes octets (le second
point est plus strict que le format : un encodeur différent reste valide).

Les paires réelles (entrée, XN27) sont dans `tests/vectors/` : 12 fichiers
(`<cas>.in` + `<cas>.xn27`), générés par `xeno_det_driver --dump tests/vectors`
et re-diffés à chaque CI, donc jamais désynchronisés du code.

## 12. Versionnement

Le conteneur ne porte pas de numéro de version : la compatibilité est
implicite (v1 = tout ce document). Tout changement du payload d'un mode, du
moteur tANS ou de l'encodeur arithmétique invaliderait les flux existants et
exigerait un nouveau mode ou une nouvelle magie ; les extensions se font par
de nouveaux bits du `mode_byte` (bit 7 déjà pris par la taille u64).
