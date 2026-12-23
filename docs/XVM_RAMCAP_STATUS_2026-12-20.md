# XVM RAM-cap — status 2026-12-20 (montage end-to-end vérifié)

Payload atomique : {status: OK (vérification/documentation uniquement, 0 ligne de code changée),
evidence_ref: ce fichier + runs locaux WSL cités ci-dessous,
delta: correctif `fileno` commit 628d1df déjà atterri avant cette session ; rien de neuf à coder,
residual_risk: voir §6}.

## 1. Mécanique confirmée (locale, WSL2 XenoUbuntu 6.18.58.1, 7,9 Go RAM)

- `bash tests/osfs_lazy_test.sh` (petit) : **25 ✅ / 0 ❌** — bit-exact sha256sum/cat/dd/getc/splice/copy_file_range/sendfile,
  pread aléatoire bit-exact, memfd pic **8 Mio** pour 128 Mio lus (budget 8), 4 threads concurrents, mmap lazy 64 Mio
  bit-exact pic memfd 8 Mio, shift=1 budget 1 Mio bit-exact, EIO/SIGBUS/ENOENT bruyants.
- `BIG=1 bash tests/osfs_lazy_test.sh` : **22 ✅ / 2 ❌**, les 2 échecs sont environnementaux, pas libxenofs (§4).
  Parties >RAM tenues : XN2G 4180 Mio bit-exact, memfd pic **8 Mio** pour 4180 Mio lus ; XNF2 4400 Mio mmap
  bit-exact pic memfd **8 Mio** (budget 8) ; eager (XENO_OS_LAZY=0) sauté en BIG par construction ✅ attendu.
- Sonde montage « chemin llama.cpp » end-to-end (fopen → fileno → posix_fadvise SEQUENTIAL → mmap PROT_READ,
  256 Mio de touches aléatoires sur 4,38 Go virtuels XN2G, fenêtre 8 Mio) :
  `VmHWM_inprocess 21 120 KiB == ru_maxrss 21 120 KiB, memfd_peak 8 Mio` (protocole os.fstat(fd).st_blocks*512).
  Variant fadvise WILLNEED : identique (21 228 KiB / 8 Mio). **Le montage borne RSS end-to-end aujourd'hui.**
- Accounting gate : ru_maxrss (externe `/usr/bin/time -v`) == VmHWM lu **dans le processus** (21 120 == 21 120) ;
  memfd pages ne comptent en RSS que mappées, et l'éviction MADV_DONTNEED+PROT_NONE+punch les relâche (pic memfd 8 Mio).
  Une fois le lazy engagé, les deux métriques concordent ; le gate `/usr/bin/time -v` est donc valide, pas besoin de
  corriger l'accounting — mais la recette CI §5 garde la mesure VmHWM **dans le processus** comme preuve primaire.

## 2. Diagnostic du gate RSS raté (real-kv-validation/RESULTS.md:10, run CI 50568966440)

Chiffres : Maximum resident **1 580 844 kbytes plain vs 1 580 720 kbytes XVM** (fenêtre 8 Mio censée retrancher ~le modèle).
Cause racine : à ce run, `fileno()` n'était **pas** interposé → le flux fopencookie lazy rendait `fileno() == -1`
→ `posix_fadvise(fileno(f))` puis `mmap(fileno(f))` échouaient en EBADF → le loader basculait sur un chemin
eager/matérialisé → RSS ≈ plain malgré LD_PRELOAD. Bit-exactness inchangée (décodage complet = même octets).
Preuve : commit **628d1df** « fix(xvm): interpose fileno()… » (2026-12-20 04:41) est postérieur au commit du résultat
7f65e2f (03:21) ; docs/XENO_OS_lazy.md §7 run **50577059332** post-fix : RSS max **1 222 388 kbytes (-22,7 %)**
plain 1 581 028, et run smaps 50578067834 : Rss 1 376 288 kB dont **29 536 kB file-backed** = mapping du modèle
plafonné ~30 Mo (fenêtre 8 Mio) ; le reste (~1,35 Go) est anonyme (tampons/KV llama.cpp) que XVM ne peut réduire.

Chemins eager/lazy vérifiés dans `osfs/libxenofs.c` (l.586) : lazy seulement kinds 1 (XNF2) / 2 (XN2G) et
`e->orig >= lazy_min()` (Mo, défaut 96 ; **XENO_OS_LAZY_MIN=0 force tout lazy**, seuil=0 ⇒ toujours lazy) ;
kind 0 XNFS v1 et kind 3 XN27 **toujours eager même >RAM** ⇒ monter avec `-g` (XN2G) ou v7 (XNF2).
Déclencheurs de matérialisation complète (eager involontaire) : mmap **PROT_WRITE** sur le memfd (l.957,
`materialize_all`, plus aucune éviction ensuite) et fd hors table (l.678). Punch/fenêtre : éviction FIFO
guard_pages→punch→xbuf_release MADV_DONTNEED vérifiée par le protocole memfd (pic 8 Mio partout) ⇒ **fenêtre punchée**,
pas le défaut.

## 3. Correctif minimal

**Déjà atterri** : 628d1df (interposition fileno) — c'est lui qui fait passer le gate (run 50577059332, §7 docs).
Rien de neuf à coder dans osfs/libxenofs.c pour le cap end-to-end ; les 2 ❌ BIG sont environnementaux (§4).
Consigne utilisateur confirmée : vérifier/documenter seulement.

## 4. Les 2 ❌ BIG=1 : environnementaux (WSL), pas libxenofs

1. **eager OpenMP XNF2 corrompu → EIO** : le helper de corruption du test slurpe le conteneur de 6,7 Go en bytearray
   → OOM-kill (7,9 Go WSL) → fichier corrompu jamais créé → ENOENT. Infeasible localement à BIG (RAM) ;
   le même check **✅ au petit** (V_MIB=64) couvre le code path OpenMP/v7_blk_safe. Re-run BIG non concluant
   (cp disk-full pendant ma re-valide) ⇒ marqué UNVERIFIABLE à BIG local, ✅ small.
2. **mmap chunk corrompu → SIGBUS (timeout 60 s)** : `raise(SIGBUS)` → core dump pipe
   `core_pattern = |/wsl-capture-crash` bloque l'écriture du core (processus S en anon_pipe_write, SigPnd=1).
   Avec `echo core > /proc/sys/kernel/core_pattern` : **3/3 runs rc=135 SIGBUS en ~1 s** sur le même conteneur BIG
   corrompu. Artefact WSL uniquement (CI ubuntu : core_pattern non pipe WSL).

## 5. Recette j09@100M (montage concret + gate)

Harnais : `bahira/experiments science/j09_bitbucket.py`, N=100 663 296 vecteurs × 64 bits = **768 Mio heap**
(matérialisé aujourd'hui → SIGTERM CI). Patch minimal côté amont (**NON appliqué**, feu vert requis, repo amont) :
les gros arrays (`codes`/big buffers N×int64) passent de `np.empty/np.zeros`+fill en **`np.memmap(path, dtype, mode='r')`**
vues read-only ; aucune écriture in-place sur ces vues (mode 'r+' est refusé : seul le `.xeno` existe, open O_RDWR
tombe ENOENT avant tout hook ; et mmap PROT_WRITE sur le memfd déclencherait materialize_all = anti-cap, l.957).
Montage retenu (B) : conteneur `.xeno` généré **chunked sans matérialiser l'original** (writer streamé genre
`tests/xenofs_genpack.c` XN2G chunk 2 Mio, ou pack one-pass ; `xenofs_pack -g` slurpe+accumule tous les chunks en RAM
≈ taille originale à 805 Mio, acceptable en setup CI mais streamer est plus propre), seul `codes.bin.xeno` présent,
puis sous LD_PRELOAD :

```
J09_N=100663296 XENO_OS_LAZY_MIN=0 XENO_OS_LAZY_WINDOW_MB=8 \
LD_PRELOAD=osfs/libxenofs.so python science/j09_bitbucket.py --N $J09_N ...
```
(fenêtre 8 Mio pour le cap strict ; 64 Mio par défaut si le thrash re-décode ralentit trop — RSS borné par la fenêtre
dans tous les cas). Variante (A) fichier raw sur scratch runner + np.memmap mode 'r' sans XVM : kernel evictable mais
ru_maxrss high-water compte toutes les pages touchées ⇒ XVM reste le vrai RAM-capper borné.

Test local échelle réduite **N=4M** (Linux dispo ⇒ exécuté, pas seulement documenté) :
- heap : VmHWM **94 516 KiB** (attribuable ≈63 Mio pour 32 Mio d'array ; baseline numpy 31,4 Mio), 0,5 s ;
- memmap sous XVM fenêtre 8 Mio (conteneur XN2G 5,65 %, original supprimé) : VmHWM **43 404 KiB** total,
  **attribuable ≈12 Mio < 32 Mio virtuels**, ru_maxrss identique 43 404, memfd borné ; 2506 s en WSL (tempête de
  fautes + re-décode fenêtre 8 Mio sur accès 1 Mio aléatoires — en CI natif et/ou fenêtre 64 Mio, l'ordre de grandeur
  du temps redescend ; le cap RSS est le fait vérifié, pas la vitesse WSL).
À N=100M l'heap scala avec N (~800 Mio+) alors que le memmap XVM reste plat ≈ fenêtre+slack+buffer app ⇒ le SIGTERM
OOM disparaît si les gros arrays sont memmap read-only sous LD_PRELOAD.

Gate end-to-end (workflow dispatch bench j09, runner ubuntu) : lire **VmHWM dans le processus**
(`/proc/self/status` VmHWM, ou resource.ru_maxrss lu par le script lui-même) **et** le pic memfd par le protocole
`os.fstat(fd).st_blocks*512` échantillonné pendant le run — pas seulement st_blocks, pas seulement le RSS externe ;
sujet : XVM ≤ plain − (taille modèle/arrays) à fenêtre donnée, bit-exactness du flux inchangée (sha256 manifeste).
Workflow dédié `.github/workflows/xvm-rss-gate.yml` **non créé** : Linux local dispo ⇒ la condition « si Linux
indisponible » ne s'applique pas ; la recette ci-dessus + `xvm-b243.yml` existant suffisent (sa step gate RSS
plain-vs-XVM avec `/usr/bin/time -v` est valide une fois lazy engagé, §1).

## 6. Ce qui reste / risques résiduels

- Re-run CI `xvm-b243` pour mettre RESULTS.md:10 à jour avec le gate tenu post-628d1df (run 50577059332 déjà -22,7 %,
  mais RESULTS.md cite encore le run raté 50568966440).
- Patch amont j09_bitbucket.py (np.memmap read-only) **non appliqué** sans feu vert (repo amont push) ; sans lui la
  recette ne peut pas tourner à N=100M.
- Container >RAM en eager (XNFS v1/XN27, PROT_WRITE, fd hors table) reste non borné par construction — recette impose
  XN2G/XNF2 lazy + read-only.
- BIG eager-OpenMP corrompu UNVERIFIABLE localement (RAM helper) ; small ✅.
- WSL `core_pattern` pipe : les checks SIGBUS locaux peuvent timeout-124 flaky tant que `|/wsl-capture-crash` est actif ;
  CI ubuntu non concerné.
