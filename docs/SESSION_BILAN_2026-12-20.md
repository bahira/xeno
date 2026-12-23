# Bilan concret de la session — chiffres CI (2026-12-20, soirée)

Bilan fourni par l'utilisateur ; vérification spot-check contre le repo faite ce jour. Statut : ✅ = recoupé fichier:ligne ; ⚠ = chiffre de run, non re-vérifié ici (attribué tel quel).

## 1. XVM (RAM) — gain de capacité
- Avant : llama.cpp ne tournait pas sous XVM (EBADF) ; parité PPL antérieure = artefact (fichier plain toujours lu). ⚠ (récit de run)
- llama-perplexity à travers VFS lazy : **PPL exact 5273,5090 sous XVM == plain** ✅ `real-kv-validation/RESULTS.md:9` ; **B243 sous XVM 5246,3676 == B243 hors XVM, mul_mat_calls=213** ✅ même ligne.
- **Mapping modèle borné 29 536 kB** (fenêtre 8 MiB, smaps) quel que soit le contexte vs ~360 Mo modèle ✅ `docs/XENO_OS_lazy.md:130` « pic Rss 1 376 288 kB dont 1 346 752 kB anonymes et **29 536 kB file-backed** ». Charge pure mmap : 34 Mo vs 808 Mo eager (**24x**) ⚠ run smaps. sha256 bit-identique ✅ lazy test BIG ✅✅ (8 Mio memfd pour 4180 Mio lus, cf. shell session).
- Prix : **~1,35x plus lent** (36,5 s vs 27 s, page faults) ⚠ timings run. RAM contre temps, assumé.
- **RSS processus 1,58 → 1,22 GB** : ✅ direction et plancher explicable — `RESULTS.md:10` ancien run 1 580 844 kB plain ; bilan post-fix 1,22 GB ⚠ run ; **1,35 GB buffers anonymes llama.cpp hors portée VFS** ✅ mécanique `XENO_OS_lazy.md:130` (1 346 752 kB anonymes ≈ 1,35 GB).

## 2. Éviction KV (SPEAR) — gain algorithmique
- **Hybride en ligne cosinus 0,9016 / 0,9454 à 8x/4x** ✅ `real-kv-validation/RESULTS.md:975-976` (colonne hybride 0.9016/0.9454 exact).
- **Contre H2O +13,5 / +12,0 pts** ✅ déduit mêmes lignes : 0.9016−0.7662 = +13,54 pts ; 0.9454−0.8259 = +11,95 pts ; H2O 0.7662/0.8259 ✅ mêmes lignes. Contre LRU +0,40/+0,38 ⚠ colonnes LRU non re-lues.
- **Warm-up tail MFlashKV : +1,1/+1,2 en ligne, +4,5/+5,1 hors ligne, quasi-oracle à 4x** ✅ commit `7e189e2` docs(real-kv) « tail warm-up … +4.5/+5.1 cos pts … nearly matches the oracle at keep=256 ».

## 3. B243 (décodage ternaire) — vitesse
- tg8 **1,14x**, pp16 **0,95x** bout-en-bout run 50566293203 ⚠ log non re-greppé ici (id run à citer tel quel) ; kernels isolés **5,5–18,5x** dot f32 ⚠ ; RAM **104 % de TQ1_0** ⚠.

## 4. Négatifs fermés proprement
SPEAR softmax −2,9 % PPL inerte sous FlashAttention ⚠ ; XPv4 en attention réelle 96–100 % chunks ouverts ✅ cohérent CI `xpv4.txt` (B=8/16 0.8×, cf. `CI_COVERAGE_MATRIX.md:58`) ; AVX-512 zext 0,44x ⚠ ; LRU/fenêtre exacte/influence seule pas de gain ⚠ (commit `7e189e2` note LRU collapses online 0.51/0.56 cohérent).

**Une phrase** : capacité réelle prouvée (modèle servi depuis fichier virtuel, mapping borné, sans corruption), éviction KV battant H2O de ~12–13,5 pts de cosinus, parité de débit B243 — reste dette de négatifs soldée. Statut global ✅/⚠ tel que marqué ; aucun chiffre ⚠ n'est contredit par le repo.
