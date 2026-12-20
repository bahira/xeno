# XENO-OS v3 — VFS « lazy » sous Linux : lire des modèles plus gros que la RAM

`osfs/libxenofs.so` (LD_PRELOAD) sert un fichier virtuel `modele.bin` à partir du seul
`modele.bin.xeno` présent sur disque. En v2 le décodage était **complet à l'`open`**
(memfd plein) : impossible au-delà de la RAM. La v3 décode **à la demande**, avec une
mémoire bornée quel que soit l'ordre des accès.

Tout ce qui suit est mesuré dans ce sandbox (noyau 6.1, 3,5 Go de RAM disponible, sans root)
et rejouable par `tests/osfs_lazy_test.sh`.

## 1. Utilisation

```bash
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp -shared -fPIC osfs/libxenofs.c -o osfs/libxenofs.so -ldl
LD_PRELOAD=osfs/libxenofs.so python3 mon_loader.py modele.gguf     # seul modele.gguf.xeno existe
```

| Variable | Défaut | Effet |
|---|---|---|
| `XENO_OS_LAZY_MIN` | `96` (Mo) | taille virtuelle à partir de laquelle on passe en lazy ; `0` = toujours |
| `XENO_OS_LAZY` | `1` | `0` interdit le lazy (comportement v2 : décodage complet) |
| `XENO_OS_LAZY_WINDOW_MB` | `64` | budget de données décodées résidentes **par fichier** |

Conteneurs lazy : `XNF2` (v7 BF16, unité = bloc de 32 Kio) et `XN2G` (générique, unité =
chunk de 2 Mio). `XNFS` v1 et `XN27` monolithique restent eager.

## 2. Mécanique

- **Conteneur mappé, pas chargé.** Le `.xeno` est `mmap`é en lecture seule (page cache,
  évictable) ; même un conteneur plus gros que la RAM fonctionne. Les octets compressés déjà
  consommés sont relâchés (`MADV_DONTNEED`).
- **File de résidence.** Une unité est *résidente* quand ses octets décodés sont dans le memfd.
  Les résidentes forment une file FIFO bornée par le budget. Évincer une unité = (1) re-garder
  en `PROT_NONE` toutes les pages qui la recouvrent, dans tous les mappings, (2)
  `FALLOC_FL_PUNCH_HOLE` exact à l'octet, (3) la démarquer. L'ordre (rendre invisible *puis*
  libérer) garantit qu'une donnée non résidente n'est jamais lisible.
- **read / pread** : découpés en morceaux ≤ ½ budget ; le verrou est tenu entre « rendre
  résident » et le `pread` réel, donc aucune éviction concurrente ne peut s'intercaler.
- **mmap** : le mapping est posé en `PROT_NONE` ; chaque faute `SIGSEGV` rend résidentes les
  unités qui recouvrent les *pages entières* de l'unité fautive (avec `shift=1`, un GGUF
  désaligné, les frontières d'unités ne tombent pas sur des pages), puis `mprotect(PROT_READ)`.
  Le décodage dans le handler utilise des répliques sans `malloc` des décodeurs du core.
  Les fautes hors de nos régions sont renvoyées au handler de l'application.
- **stdio** : glibc lit via un `__read` interne qu'on ne peut pas intercepter. `fopen` /
  `fdopen` d'un fichier lazy renvoient donc un flux `fopencookie` dont la lecture passe par le
  chemin lazy : `fread`, `fgets`, `getc`, `fscanf`… sont tous couverts. Contrepartie :
  `fileno()` vaut `-1` sur ce flux.
- **Échec bruyant.** Les décodeurs du core sont optimisés pour la vitesse et ne vérifient pas
  les bornes. Chaque décodage tourne sous une garde `sigsetjmp` : un conteneur corrompu donne
  `EIO` sur `read`/`pread`/`open` et `SIGBUS` sur un accès mmap (comme un disque en erreur).
  Jamais de zéros silencieux, jamais de crash sur un `read`.

Pourquoi pas `userfaultfd` (issue #18) : `vm.unprivileged_userfaultfd=0` et `/dev/userfaultfd`
réservé à root sur ce noyau. `PROT_NONE` + `SIGSEGV` marche sans privilège et donne les mêmes
garanties ; seul le coût par faute est un peu plus élevé.

## 3. Résultats (sandbox, 3,5 Go de RAM disponible)

| Test | Taille virtuelle | Résultat |
|---|---|---|
| XN2G, `sha256sum` / `cat` / `dd` / `getc` / `pread` | 4180 Mio | bit-exact (sha256 du manifeste) |
| XN2G, mémoire décodée allouée au pic (budget 8 Mio) | 4180 Mio lus | **8 Mio** |
| XNF2, `mmap` balayage complet | 4400 Mio | bit-exact, memfd au pic **8 Mio** (budget 8 Mio) |
| XNF2, `mmap` RSS processus au pic (budget 64 Mio) | 4400 Mio | **508 Mo** (3 Go avant la relâche du conteneur) |
| XNF2 `shift=1`, 3000 accès mmap aléatoires + balayage, budget 1 Mio | 6 Mio | bit-exact |
| Conteneur corrompu (chunk 5) | — | `pread` → `EIO`, chunks sains lisibles ; `open` eager → `EIO` ; mmap → `SIGBUS` |
| Batterie v2 (14 tests) rejouée en lazy forcé, budget 1 Mio | — | 14/14 |

Débit de décodage lazy (XN27 auto, mono-thread) : **338 Mo/s** sur du BF16 dense, **1,7 Go/s**
sur des tenseurs creux. Pour `sha256sum` sur 4180 Mio (22,7 s), c'est le hash lui-même qui
domine : la lecture brute prend environ 3,1 s.

Note honnête : le générateur de test `xnf2-gauss` produit du bruit gaussien que v7 ne
compresse pas (conteneur de 6,7 Go pour 4,6 Go virtuels). Ce test vérifie la **mécanique**
mmap au-delà de la RAM, pas le taux de compression. Les taux réels sont dans
`docs/XENO_OS_llm_asm.md` §3.

## 4. Défauts trouvés et corrigés pendant la validation

1. Entrée enregistrée au mauvais index de table → aucun hook ne la retrouvait (lecture = zéros).
2. `sha256sum` lit via `fread_unlocked` → `__read` interne non intercepté (zéros) → flux `fopencookie`.
3. `dd` fait `dup2(fd, 0)` puis `close(fd)` → les écritures internes visaient un fd fermé
   (`EBADF`, zéros) → fd interne dédié (`own_fd`).
4. `close()` interne sous verrou → auto-deadlock → `real_close`.
5. Le conteneur compressé était lu en entier en RAM (et `stat` le relisait en entier pour 13
   octets d'en-tête) → `mmap` en lecture seule + `pread` de l'en-tête.
6. L'éviction utilisait un curseur monotone → mémoire non bornée après un accès aléatoire, et
   des bornes inversées laissaient des pages libérées mappées (zéros sous mmap) → file FIFO.
7. Crash (segfault) sur conteneur corrompu → garde `sigsetjmp`, `EIO` / `SIGBUS`.
8. Une faute mmap non décodable bouclait à l'infini → `SIGBUS`.

## 5. Limites connues

- Un `mprotect` fait par l'application sur une région lazy pourrait exposer des pages non
  résidentes (on n'intercepte pas `mprotect`) ; les loaders courants (llama.cpp, safetensors)
  ne le font pas.
- Une lecture dont le buffer de destination est lui-même un mapping lazy d'un autre fichier
  virtuel renvoie `EFAULT` au lieu de fauter (le noyau ne lève pas de signal dans un syscall).
- Les mappings inscriptibles (`PROT_WRITE`) basculent le fichier en matérialisation complète.
- Chemin eager `XNFS`/`XNF2` parallèle (OpenMP) : désormais durci par `v7_blk_safe()` (validation stricte d'en-tête, bornes `n_exc` et indices `< XENO_V7_BLK`) + garde `sigsetjmp` par thread (`EIO` propre sur bloc corrompu).
- Windows (`osfs/win/xenofs_win.c`) : hooks IAT sur `CreateFileW/A`, `GetFileAttributesW/A/Ex`, `CreateFileMappingW/A`, `ReadFile` et `CloseHandle` (testés bit-à-bit sur Python `stat`/`mmap`, `certutil` et `XL`), sans l'éviction `PROT_NONE`+`SIGSEGV` multi-Go complète de Linux.
- Binaires statiques à syscalls bruts (ex. `llm.asm`) : LD_PRELOAD ne peut pas s'y accrocher.
  Voir `docs/XENO_OS_llm_asm.md` pour l'intégration directe dans le loader.

## 6. Reproduire

```bash
bash tests/osfs_lazy_test.sh            # ~200 Mo virtuels, < 30 s (CI)
bash tests/osfs_xl_test.sh              # Kernel XL (xeno-lang) sur conteneur XNF2 supprimé (eager + lazy)
BIG=1 bash tests/osfs_lazy_test.sh      # 4180 + 4400 Mio, ≈ 5 min, ≈ 7 Go de disque libre
XENO_OS_LAZY_MIN=0 XENO_OS_LAZY_WINDOW_MB=1 bash tests/osfs_test.sh   # v2 en lazy forcé
```

## 7. llama.cpp sous XVM (mesuré en CI, run 50577059332)

`llama-perplexity` ouvre le modèle via `fopen` : le flux fopencookie lazy rendait
`fileno() == -1`, donc `posix_fadvise` puis `mmap` échouaient en EBADF et le modèle ne
chargeait jamais (exit 1, RSS 86 Mo). Depuis l'interposition de `fileno` (commit
`628d1df`, il rend le memfd sous-jacent), le run passe :

| mesure | plain | sous XVM (fenêtre 8 MiB) |
|---|---:|---:|
| PPL stock | 5273,5090 | **5273,5090** (identique) |
| PPL XENO-B243 | 5246,3676 (run t3 hors XVM) | **5246,3676** (identique, `mul_mat_calls=213`) |
| RSS max (KB) | 1 581 028 | **1 222 388** (-22,7 %) |

- Le mapping du modèle est bien borné par la fenêtre : la différence plain-XVM
  (≈ 360 Mo) est du même ordre que la taille du modèle.
- Ventilation smaps_rollup échantillonnée pendant le run (run 50578067834, PPL 5162,3180) :
  **pic Rss 1 376 288 kB dont 1 346 752 kB anonymes et 29 536 kB file-backed**. Le
  mapping du modèle plafonne donc à ~30 Mo (fenêtre 8 MiB + binaire/libs/.xeno) ; les
  ~1,35 Go restants sont les tampons de calcul et KV de llama.cpp (anonymes, `n_ctx`
  arrondi à 4096, batch 2048) que XVM ne peut pas réduire - les diminuer relève des
  options llama.cpp (`-b`, `-ub`, contexte), pas du VFS.
- Charge puremmap (touches aléatoires sur 4 GiB, `hwm.py`) : VmHWM 34 Mo en fenêtre
  8 MiB, 117 Mo en 64 MiB, 808 Mo en eager ; sha256 pleine lecture bit-identique dans
  les deux modes.
- `.xnt` servi par XVM (run 50590911480) : un shard `model.safetensors` réel
  (4,13 MB, tiny Llama) packé en `.xnt` puis compressé en `.xnt.xeno` (XN2G,
  2 chunks de 2 MiB), dépaqueté à travers le VFS en fenêtre 3 MiB (éviction
  réelle) : 21 tenseurs, **0 mismatch** (sha256 par tenseur). Le fichier
  safetensors reconstruit diffère au niveau octets (le header est réécrit par
  `save_file`) - le critère correct est par tenseur, pas le sha du conteneur.

