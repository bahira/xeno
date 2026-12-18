# Mise à jour du survey - 18/12/2026 (nouveaux commits des repos bahira)

Chiffres recopiés des docs des repos, aucun estimé. Le survey principal reste
`repo-survey.md` ; ceci en est le delta du jour.

## `SpearVM` `ad7b5f7` (encore avancé depuis `c3c0279`)

- **safetensors reader/writer** (`spur_math/safetensors.py`) + **container round-trip
  réel** : les 291 tenseurs du même Qwen (630M éléments) reviennent exactement via
  safetensors (4.07 GB en f32) et via `.xnt` (sha256 vérifié) - l'interop avec notre
  conteneur XNT1 est maintenant prouvée de bout en bout.
- **XL pilot** : le kernel d'attention de xeno-lang compilé en C99 par son propre
  compilateur, parité max abs **4.8e-07** vs référence float64 et **7.2e-07** vs
  `spur_attn_f32`, **9.0 GFLOP/s** en isolation.
- Benchs attention dh=32 vs dh=64, timings XL/SpearVM entrelacés (le bruit du runner
  touche les deux), `OMP_WAIT_POLICY=ACTIVE` testé.
- Toujours CPU-only : c'est une brique de référence, pas un levier tok/s GPU.

## `xeno-photon` `7ae7959` - les sweeps du Chapitre V sont mesurés

Attention XPv4 exacte, kernel portable C, 2 threads :

| T | Vanilla | XPv4-i8 | XPv4-i4 |
|---:|---:|---:|---:|
| 16K | 0.545 ms | 37.3x cos 0.99999 | 36.8x cos 0.99640 |
| 64K | 1.826 ms | 84.5x cos 0.99998 | 94.6x cos 0.99538 |
| 256K | 9.683 ms | 81.9x cos 0.99998 | 50.3x cos 0.99282 |
| 512K | 55.181 ms | **470.4x** cos 0.99998 | 465.7x cos 0.99484 |
| 1M | 48.563 ms | 283.5x cos 0.99997 | 227.2x cos 0.98976 |

- Batch multi-requêtes à 1M : XPv4-i8 **2739 q/s à B=8, 2914 q/s à B=16**
  (146 MiB vs 512 MiB FP32), hits 8/8 et 16/16.
- 256K adversarial sans aiguille : 4.98 ms (3.44x), cos 1.00000, 16384/16384 chunks
  ouverts - l'absence d'élagage est le comportement correct.
- 4 aiguilles décroissantes : 72.0x, arg exact. Forces 6/8/10/12 : 11.6/24.2/24.7/24.9x,
  arg exact à chaque fois.
- **La hiérarchie grossière PHOTON perd l'aiguille** : cos 0.0284 contre 0.99999 pour les
  bornes exactes XPv4 - la borne exacte est ce qui tient.
- XPv3 : 0/20000 violations d'invariant (UB >= vrai max), 40.8x -> 270.2x.
- Mémoire crête du processus : 889.7 MiB.

À intégrer : ces chiffres confirment XPv4 comme le levier long contexte (à citer dans
`levers.md`) - 37-470x de 16K à 1M, exact, et le batch partagé 2.7-2.9k q/s.

## `xeno-zcomp` `96e122a` - tANS dans le noyau

- Compresseur tANS-11 GPR-only pour zram (aucun état FPU, sûr en contexte atomique).
- Codec vérifié : `memcmp == 0` sur 5 corpus, ratios text 54.72 %, page 75 % zéros
  35.09 %, basse entropie 37.51 %, zéros 0.00 %, aléatoire 100.08 %.
  Débit ici : enc 54-173 MB/s, dec 115-286 MB/s.
- Module kernel compilé ; **preuve QEMU** (zram + zsmalloc builtin) : `xeno`
  sélectionnable, round-trip **bit-exact 786432 octets**, `mm_stat` 388394 B (49.4 %
  sur un mélange texte+zéros+urandom). Le chargement dans le noyau qui tourne n'est pas
  prouvé (CRCs de Microsoft non reproductibles) - contourné par QEMU.
- Rien pour le décodage LLM : c'est de la mémoire compressée noyau.

## `xeno-video` `907be7a` - codec vidéo écran lossless

- 4.5x plus petit que FFV1 (3.60 % du brut contre 16.2 %, utvideo 26.6 %), bit-exact.
- Au repos re-mesuré : **57.2 fps vérifié / 96.6 no-verify / 98.8 keyint 300** - le
  24.8 fps antérieur était sous charge machine. Caméra : 35.9 % (x264rgb gagne sur les pans).
- Hors tok/s LLM, mais solide.

## `xeno-showcase` `dee5207`

README + ROADMAP + `docs/BUILT-2026-12-18.md` : les chiffres du jour sourcés (dont
torch dynamic int8 **+550.7 %** de perplexité - à comparer avec notre noyau int8 XENO
à **×1.027** de PPL et 91 % d'accord top-1 : c'est là que notre int8 est intéressant).

## Bilan pour nous

- À intégrer aux docs de leviers : les sweeps XPv4 exacts (long contexte) et le batch
  partagé de xeno-photon ; le round-trip `.xnt` de SpearVM comme preuve d'interop.
- Rien de ces repos ne débloque de tok/s GPU supplémentaire : les leviers restent
  batch + graph (déjà à ~1850 tok/s à B=16) et XPv4 pour le long contexte.
