# Matrice de couverture CI — bundle alphaxiv (papers vs runs GitHub) — 2026-12-20

**Question : « on a déjà tout prouvé ou presque ? »** — Réponse courte : **non, pas « presque tout » au sens CI** : les runs sont massivement verts (les deux repos), mais la couverture claim-par-claim des 12 papers du bundle est très inégale. Les vérifications CHECK réelles en CI sont plus étroites que les headline papers ; plusieurs claims reposent sur des runs machine-dépendants non ré-exécutés, des notebooks GPU-only, ou des chiffres sans source repo. 4 papers ont déjà un verdict FIX-AVANT-UPLOAD dans les crosschecks du 2026-12-20 (40Q logZ, Ricci †, DP-Oracle accélération, Blind-Isometry Zero-Overhead) — la CI ne les couvre pas.

Sources : `gh run list/view` (read-only) sur `bahira/xeno-2765` et `bahira/experiments` ; workflows lus dans le repo et le clone read-only `C:\Users\Yuri\AppData\Local\Temp\opencode\exp3` ; outputs CI commités `docs/bench/actions/*.txt` ; crosschecks déjà écrits cités sans re-refaire : `docs/research/JEWELS_CROSSCHECK_SCALE_2026-12-20.md`, `JEWELS_CROSSCHECK_FINANCE_2026-12-20.md`, `MPPI_RE-RUN_2026-12-20.md`, `CODEX_V8_XPV4_VERIFICATION.md`, `SCHROEDINGER_FLOW_REFORMAT_2026-12-20.md`.

---

## 1. État des runs (bahira/xeno-2765)

`gh run list --limit 300` + filtre failure/cancelled. Dernières 24–48 h : **CI #749 vert 2026-12-20T02:21Z** (jobs linux/windows/asan-ubsan/arm64/macos/python/llm-asm), XENO-SPEAR v3-v6 vert, silicon vert, pages-build vert. Benchmarks hebdo : runs 1–5 **tous success** (5 = 2026-12-19T01:09Z), `bench-data` branch `runs/50423215460` = dernier, **ALL CORRECTNESS TESTS PASSED (0 MISSES)** + budget régression vs run précédent ≤ 0.25 vert (job success).

Runs FAILED/cancelled récents et cause visible :
- **CI #740 (2026-12-19T22:08Z) FAILED** — job `linux`, step 11 « Base-243 packing in torch (GPU path of the T4 notebook) » : `RuntimeError: NumPy is not available` dans le venv frais `/tmp/tv` (`pip install torch --index-url .../cpu` sans numpy) → **échec environnement, pas régression code** ; steps suivants skipped. Autres jobs (# windows/asan-ubsan/arm64/macos/python/llm-asm) verts.
- **integrity runs 32–42 (2026-12-19 03:08–12:22) FAILED** — job integrity step « Same tests under ASAN+UBSAN » : `LeakSanitizer: detected memory leaks` (Direct leak 65536 B, alloc asan_malloc) ; **fixé : runs 43–46 verts** (43 dès 12:24).
- **CI burst 650–659 (2026-12-19T00:01–00:22) FAILED** — fenêtre dev : #659 job linux step « Roundtrip & CLI » exit 1 juste après `rc 0 ./xeno showcase` (check `rc 1` sur mauvais usage, commit intermédiaire) et windows « Build & roundtrip » ; runs suivants verts.
- **XENO-SPEAR runs 490–530 cancelled** en rafales 2026-12-19 (concurrency/superseded, chaque batch suivi d'un run vert même minute) ; **pages-build cancelled** = déploiements concurrents.
- hf-ledger runs 1–3 FAILED 12-18T19:11–19:15 (push/publish HF ? non inspecté cause), Publish .xnt runs 1–2 FAILED 12-19T02:00 (publish non autorisé à creuser ici).

## 2. État des runs (bahira/experiments)

- **ci.yml : 40/40 success** sur les 40 derniers runs (feed/marginals/dashboard/pytest légers verts).
- **bench (heavy-scripts) : runs 4/6/7/9/11/12 FAILED le 12-13** (ex. #12 : `##[error] runner shutdown … exit code 143` pendant sweep J33, infra ; push retries) parmi des verts (5/8/10) ; **depuis run 13 (12-14) tous verts jusqu'au dernier run 29 (12-15T19:42Z)** — aucun run bench depuis le 12-15. Tous les outputs commités `docs/bench/actions/*.txt` : **aucun `FAILED with exit`** dans aucun fichier (grep 63 fichiers).
- **plato run 6 FAILED 12-18T23:49** (commit/push concurrent, `exit 1` retry) ; **run 7 vert 12-19T01:00** (plato_D128 PASS) ; plato_D1024 vert 12-15 PASS.
- **activity run 14 FAILED 12-18T19:57** step « Commit if changed » (push conflict) ; runs 15–21 verts ensuite.
- xpv4 runs 8/9 verts (12-18/12-19) ; zipnn/compress/ratio verts.

**Conclusion runs : rien de rouge bloquant aujourd'hui ; les rougeurs sont environnementales/push-conflits/dev-window, corrigées en quelques runs.** Un run vert ne prouve pourtant rien sur les chiffres papers (voir matrice).

---

## 3. Matrice paper × claim × verdict CI

Légende : **COUVERT** = run vert + output/test commité qui montre le chiffre ou un CHECK équivalent ; **PARTIEL** = CI loose (autre N/machine/baseline, tolérance lâche, run sans assert) ; **NON-COUVERT** = GPU notebook-only, claims sans source repo, timings machine-dépendants sans assert, surrogate coefficients absents.

### XENOTRUEPAPER (papers/XENOTRUEPAPER.md/pdf)
| Claim headline | Verdict CI | Preuve CI |
|---|---|---|
| Codec roundtrips bit-exact CLI (c/d/i, pipe stdin/stdout, cmp) | **COUVERT** | ci.yml linux step « Roundtrip & CLI » green #749 ; windows « Build & roundtrip » green |
| Exit codes 0/1, déterminisme deux runs identiques (« control deterministic OK ») | **COUVERT** | même step, rc checks assertés |
| t.bf16 xv7 p/u roundtrip cmp, xeno r modes, urandom t/b | **COUVERT** | même step green |
| xeno_audio roundtrips 1/2 ch 2/3 width | **COUVERT** | step green |
| xeno_t3 self-test + corruption rejetée (flip byte → reject) | **COUVERT** | step green ; ASAN/UBSAN t3 green |
| Ternary throughput bench_t3 median-of-3 | **PARTIEL** | step green mais `benchmarks/bench_t3.c` **sans aucun assert/exit** → chiffres imprimés seulement, machine-dépendants |
| v6 tANS 65.98–66.22 % @ 5.93–6.86 GiB/s ; Top7-3Bit 71.94 % @ 19.32–23.88 GB/s ; RFO 1.72× | **NON-COUVERT** (timings machine-dépendants, aucun bench CI n'imprime ces ratios avec assert) | aucun step CI ne rejoue ces benches |
| phi32 « verified across all 2^32 patterns 0 errors » | **NON-COUVERT par CI** | repo : `usecases/xeno_apotheosis` #01 = phi16 exhaustif 65536 + phi32 **edge cases seulement**, non exécuté en CI ; source = monographie.html |
| 1T == 8T associatif bit-exact, Freivalds F_{2^61-1} | **NON-COUVERT** (pas de test CI identifié reproduisant le chiffre) | grep tests/ 0 hit « 1T==8T » |
| Act certifiés dans bornes (test_act_certified, bench_silu bound) | **COUVERT** | steps green avec -Werror + run |
| Claims manifest SSS-D3 (nombres archivés en range) | **COUVERT** | `python tests/test_bench_regression.py` + `docs/data/gen_claims_md.py --check` green |
| Trust ledger replay par le vrai CLI | **COUVERT** | `tools/trust_ledger.py --xeno-bin ./xeno` green + artifact upload |

### XPv4 (papers/XPv4.md/pdf, Codex v8)
| Claim | Verdict CI | Preuve |
|---|---|---|
| Thms 1–3 UB_box∩UB_ball 0 violations 80k/102.4k adversarial | **COUVERT** | CTest `xpv4_codex_v8_verification` + `xpv4_unprecedented_engines` sous ASAN/UBSAN green #749 (ci.yml asan job `ctest -R …`) ; bench_xpv4_cpu [1A] viol=0 PASS |
| Exactness 1M clustered EXACT vs brute | **COUVERT** (runner hebdo) | bench.yml run 5 green : bench_xpv4_cpu.txt 1M rows `EXACT`, correctness suite 0 misses |
| 25–35 µs B=1 D=64 @1M, ~750×–1029× vs 26.1 ms FP32 | **PARTIEL** | CI runner mesure 0.072 ms Top-8 IP vs BruteSIMD 9.47 ms = 130.9× (baseline SIMD différente) ; ratio baseline-dépendant |
| B=16 0.507 ms ~75–80× batched fair baseline | **NON-COUVERT / contredit en partie** | exp3 CI `xpv4.txt` (réel QKV D128 T4096) : B=1 **1.4×**, B=8 **0.8×**, B=16 **0.8× plus lent** que Van FP32 ; avec rerank `xpv4_rerank_T4096.txt` : B=1 1.1×, B=8/16 0.8×, hits 16/16 exact (J-02 résolu) |
| Adjoint Plato's Key 0-rebuild, Procrustes s=1.85 | **COUVERT** | exp3 `plato_D1024.txt` / `plato_D128.txt` RESULT PASS (orth_err 2.3e-10, agree=1, bounds 0 viol) runs 7 vert |
| Dinkelbach ROCS/Sharpe exact idx | **COUVERT (CHECK)** | CTest #20 green ; bench_xpv4_cpu [1E] Dinkelbach ratio err 1.67e-16 PASS |
| O2 softmax erreurs | **COUVERT** | bench [1D] PASS green hebdo |
| KD-Quickselect négatifs, SU(4) 1.78e-15, MitM 32Q | **PARTIEL** | CTest #20/#21 green mais CHECKs étroits (doc CODEX_V8 §2) ; 32Q/SU(4) chiffres du --full-1m non rejoués en CI (fast suite seulement sous ASAN) |
| Negative boundaries §6.2 | **PARTIEL** | bench hebdo montre isotrope 0.00 % pruned 0.58–1.23× (confirme l'enveloppe) green |

### XENO-SCHRÖDINGER-FLOW
| Claim | Verdict CI | Preuve |
|---|---|---|
| §4 run C/OpenMP 8-core taux ouverture 0.061–1.68 %, sub-ms | **NON-COUVERT** (single run machine-dépendant, non re-runt) | reformat doc : port NumPy `N=2^16` reproduit exactitude lnZ bit-identique, err D* ≤ 1e-14, collapse N_eff **mais pas** les taux (16–100 %) |
| Flow-matching two-moons : energy distance 97.5–97.6 % closer | **COUVERT (J-12 via r4)** | exp3 `docs/bench/actions/r4_flow_matching.txt` (run vert 12-13) : energy dist 0.0057 vs noise 0.2360, +0.2303 (97.6 %), mean/std match target, plateau Euler ~50 pas |
| Manifolds toroïdaux synthétiques 16 modes, VAE-latents réels | **NON-COUVERT** | reformat doc : benchmarks réels VAE-latents non mesurés nulle part dans le repo ; headline synthétique only |
| Limites durcies (KD-Quickselect 2–5× réel, ρ=−0.048 E5) | **PARTIEL** | E5 vérifié chiffre-à-chiffre (SCALE doc :53) mais pas re-runt en CI |

### XENO-MPPI
| Claim | Verdict CI | Preuve |
|---|---|---|
| CartPole swing-up CPU K-sweep 12 seeds | **PARTIEL** | exp3 `r2_mppi_cartpole.txt` (run vert 12-15, 2494 s) : K=100 +0.026±0.717, K=400 +0.225±0.695, K=800 +0.220±0.703, min −0.84/max +0.998 → variance domine, quelques seeds réussissent, feed J-19 « 45 deg residual at K=400 », T4 10-seed all NEGATIVE |
| Contrôleur C/OpenMP 333–6186 Hz, 2.999/0.598/0.162 ms/pas, build 1748 ms, ASAN Linux GCC12 | **NON-COUVERT** | MPPI_RE-RUN P1–P4 NON-RERUNABLE : bench C/OpenMP absent du repo, toolchain Linux 8-core ; fréquences arithmétique cohérente seulement |
| « Stabilized » sharp β=180 table | **RÉFUTÉ hors CI** (port repo) | MPPI_RE-RUN P7 REFUTE/NON REPRODUIT ; CI r2 ne montre pas de closed-loop stabilize assert |
| Pruning BVH e⁻²⁸ 96.5–99.35 % rollouts, 0.646 % chunks | **PARTIEL/NON REPRODUIT à l'échelle** | port ouvre 3.17–4.98 % chunks (R1) vs papier 0.646 % ; CI r2 sans assert chunks |
| u_pruned==u_brute 1e-15 exactitude embedding isométrique | **COUVERT hors CI** (R1 live) / CI r2 ne l'asserte pas | MPPI_RE-RUN R1 reproduit ; CI r2 output K-sweep only |
| Joyau III surrogate 15×/R² 0.969/0.99897, K_LQR 10.4×, 60-pas (−0.6026,−0.1028) | **NON-COUVERT** | coefficients/bench absents repo (J1/J4/J5 NON-RERUNABLE) ; K_LQR=+βCov identité **reproduite localement** R3 mais pas en CI |

### XENO-100M-BITBUCKET (« Exact Continuous-Query Retrieval over 100M.pdf »)
| Claim | Verdict CI | Preuve |
|---|---|---|
| exact argmax O1 + Gibbs O2 à 100 663 296 vecteurs, 3.108 % chunks 41.61 ms, m_err 0.00 logZ_err 1.42e-14 | **PARTIEL** | CI j09 à **N=16M seulement** : argmax exact=True clustered ET uniform, logZ err=0.0e+00, Gibbs 17.47 %/46.38 % ouverts ; échelle 100.66M jamais re-runt repo/CI (repo 4.19M live) ; ratio machine-dépendant (454× ici vs 3863× audit) |
| caveat uniform-random honnête | corroboré | j09 uniform random argmax exact=True à 16M |

### XENO-GIGA-1B (« Sub-11 ms … 1 GiB RAM.pdf »)
| Claim | Verdict CI | Preuve |
|---|---|---|
| N=1.074B 1 GiB codes 1 B/vec, exact lookup lattice quantifié | **PARTIEL** | CI j10 à **N=8.4M** : m_best err 0.00e+00, lnZ err 1.78e-15 (= chiffre papier à 4.19M), top-1 agreement 100 %, exp() ≤1 047 649 vs N ; échelle 1.074B non re-runt CI |
| O1+O2 10.39 ms 8-core, ouvre 1/65 536 buckets | **PARTIEL** | CI runner : time ratio O1+O2/brute 0.09× → s1 1.259 + s2 3.682 = **4.94 ms < 11 ms titre tient sur runner** ; gain vs brute vectorisé ~11× (baseline-dépendant) |

### XENO-TRILLION-40Q (« Exact 40-Qubit… »)
| Claim | Verdict CI | Preuve |
|---|---|---|
| E_min exact 40Q prunes 99.99128 % 374 584 pairs | **PARTIEL** | CI j33 24q : Emin match=True exact −56.839049, chunk pairs 0.04 % kept (99.96 % pruned) ; repo test 18Q err=0 live ; **36Q/40Q E_min sans oracle asserté** (CHECK seulement >99 % pruned) |
| partition function exact ln Z(4.0)=113.543826 avec élagage 99.99 % | **RÉFUTÉ famille-mesurée / NON-COUVERT tel quel** | SCALE doc §3 : J-33 β=4 Gibbs 100 % paires ouvertes pour lnZ err=0 (CI j33 : `Gibbs pairs opened 100.00 % lnZ err=0.00e+00`) ; logZ-non-exact registre ; correctif exigé avant upload |
| dual bounds sound rotation-invariant | **COUVERT** | CI `j04_dual_bounds.txt` VERDICT TRUE (FN 0, slack ≥0, ball shift 1.78e-15, AABB non-invariant attendu) green |

### TOP10-REPORT.pdf (E5/E8/E9/E10)
| Claim | Verdict CI | Preuve |
|---|---|---|
| E5 LID ρ=−0.048 p=0.38 336 têtes | vérifié chiffre-à-chiffre (SCALE doc) **hors CI** | extraction TOP10.txt vs audit fidèle ; pas de re-run CI |
| E8 wikitext PPL 6.83, pool x2 2 124 796, drop x2 26.0 | idem **hors CI** | SCALE doc :54 exacts contextes ok |
| E9 int8 344.8/67.4 %, int4 86.1/33.6 %, eff rank 20.6/64 | idem **hors CI** | SCALE doc :55 |
| E4/E10 synapse-lora latence 4.9–9 s vs paper 1.45–1.93 ms ~3000× gap | **PARTIEL** | CI `j39_synapse_lora.txt` (vert) mesure variante synth : retrieval BEATS SGD 1.2× full-rank / **9.7×** intrinsic-8 (mean 5 seeds) — direction cohérente, mais N=65536 jouet, pas la latence N=1M 4.9 s (celle-ci est dans TOP10-REPORT lui-même, non re-runt CI) |

### XENO-HESTON-COV
| Claim | Verdict CI | Preuve |
|---|---|---|
| jewel grad Cov single-pass identity FD=beta·Cov diff 3.02e-13 | **COUVERT (CHECK CI)** | CTest #15 dans `xpv4_codex_v8_verification` green #749 asan job ; live err0 5.64e-5 err1 9.95e-7 < 1e-4, ck 256/256 (FINANCE doc :24) |
| 3 prix Asian 7.408/Barrier 3.968/Vanilla 11.532 en 3.02 ms/quote, N=1M Heston, ASAN rc=0 papier | **NON-COUVERT** | FINANCE doc :25 : aucun CHECK #15 n'asserte prix/ms/N ; chiffres absents repo (VERIFIED.md:253 caveat AI Studio) |
| closed-form vs MC cohérence | **COUVERT (j-experiment)** | exp3 `r3_heston.txt` vert : BS limit |diff| 7.23e-6, closed 8.637773 vs MC 8.657108 ±0.018 (+1.07 SE) VERDICT consistent <3 SE ; bias audit −2.20 SE |

### XENO-RICCI-DIMENSION
| Claim | Verdict CI | Preuve |
|---|---|---|
| d̂ 1.99/3.97/5.97/7.62 quatre sous-variétés N=1M | **NON-COUVERT par CI experiments** | J-13/r1_lid.py : **aucun output CI commité** (`docs/bench/actions/` sans r1_lid.txt) ; runs locaux docs/M19-lid-2models.md seulement ; substitution Levina-Bickel ≠ estimateur Ricci (feed.json:302 scope reduction) |
| OOD void lnZ(s1)=−173.81 3.01 ms, sparsity biais 11.45, 6.48–7.36 ms/query chunks 20.96–25 % | **NON-COUVERT** | rien asserté CI ; test #16 CHECK lâche (tolérances 0.25/0.35/−50) variétés 2D/4D seulement, 6D/8D non testés (FINANCE doc :34) |
| citation † vide p.2 | **N/A papier** | correctif exigé avant upload (FINANCE doc :38) |
| KD-Quickselect réel caveat | **PARTIEL** | real-kv RESULTS.md 2–5× dégradation, règle PAPERS_MATH doc :105 ; pas re-runt CI |

### XENO-DP-ORACLE
| Claim | Verdict CI | Preuve |
|---|---|---|
| Laplace DP ratio ≤ e^eps exact grid, std sqrt2/eps, MAE 1/eps | **COUVERT** | exp3 `j22_dp_oracle.txt` VERDICT TRUE green (max ratio 1.1052 ≤ e^0.1…, emp std ≈ sqrt2/eps) |
| cutoff Δcut=ε+ln(N/δ) formule | **COUVERT (CHECK CI)** | CTest #17 green #749 : dcut 21.361 == ref exact ; emp P(top) 0.8780 vs 0.8808 diff 0.0028 < tol 0.035 (lâche) |
| « BVH pruning accélère régimes high-ε » | **NON-COUVERT / en tension** | papier table propre : 100.00 % chunks toutes lignes même ε=24 (FINANCE doc :45) ; CI j22 ne mesure pas chunks/latence ; négatif dual-bound 6.8–16.6× survey-research.md:23 |
| 26–139 ms N=1M 16D 0 erreurs table | **NON-COUVERT** | test #17 N=256 jouet seulement ; rien à 1M en CI |

### XENO-BLIND-ISOMETRY
| Claim | Verdict CI | Preuve |
|---|---|---|
| argmax bit-for-bit identique sous rotation secrète | **COUVERT hors CI / PARTIEL CI** | CI python job green `tests/test_private_key_rotation.py` (chaîne rotation 0 rewrites/0 recall misses) ; `test_xpv4_rotation.py` **pas dans les workflows CI** (local bench_all.ps1) ; live re-run exactness 77/77 rotated==plain (FINANCE doc :53) |
| UB_ball « 0.00e+00 bound shift identiquement invariant » | **CONTREDIT** | docstring test `int8 quantisation is NOT rotation invariant` ; CI j04 ball shift 1.78e-15 fp64 **sans quant int8** ; papier int8 quantifié non couvert |
| « Zero-Overhead » titre | **CONTREDIT par toute mesure** | papier 1.64× lui-même ; repo 1.26×–19.2× (live 4.69×) ; NON-COUVERT comme claim positif |
| sélectivité 3.136 vs 3.130 % chunks 2.25 vs 1.37 ms | **NON-COUVERT** | J-15 `j15_blind_isometry.py` **aucun output CI commité** (docs/M32-j15-noise.md local) ; feed J-15 metric argmax invariant cos=1.0 R recoverable 5e-14 run local 12-11 |
| |ΔlnZ|/|ΔE[V]| chiffres en images p.1 | **NON-COUVERT/illisible** OCR impossible |

---

## 4. j-experiments sans output CI commité pour papers du bundle

- **XENO-RICCI-DIMENSION** → `science/r1_lid.py` (J-13/R-1/M-19, spec_crosscheck.py:49) : **pas de `r1_lid.txt`** dans docs/bench/actions ; runs locaux documentés docs/M19-lid-2models.md, docs/consolidation/SPEC-part5.md:15.
- **XENO-BLIND-ISOMETRY** → `science/j15_blind_isometry.py` (J-15) : **pas de `j15_blind_isometry.txt`** ; local docs/M32-j15-noise.md.
- **XENO-SCHRÖDINGER-FLOW** → J-12 : **`r4_flow_matching.txt` existe** (vert 12-13) mais couvre le port NumPy two-moons, pas le run C/OpenMP §4 du paper.
- **XENO-MPPI** → J-19/R-2 : `r2_mppi_cartpole.txt` existe (vert) ; J-19 feed detail T4-GPU négatifs non commités en CI (Colab).
- Ricci LID substitution : feed.json J-13 = Levina-Bickel LID 809→2.46, **pas** l'estimateur Ricci du paper (scope reduction signalée).

## 5. Réponse à la question

« On a déjà tout prouvé ou presque ? » — **Non.** Les CI sont verts (xeno-2765 #749 et 40/40 ci experiments), mais « run vert » ≠ « paper prouvé » :
- **COUVERT par CI** : XPv4 exactness/borne/Dinkelbach/Plato (CTest #20/#21 + bench hebdo + plato PASS), GIGA-1B exactitude 8.4M + sub-11 ms runner, Bitbucket exactitude 16M, 40Q E_min 24q + dual bounds j04, DP Laplace grid j22 + cutoff #17, Heston closed-vs-MC r3 + grad #15, Schrödinger two-moons r4 (partiel), XENOTRUEPAPER roundtrips/claims-manifest/trust-ledger.
- **PARTIEL** : toutes les latences/ratios machine-dépendants (baseline différente change 252×→11×, 3863×→131×), N réduits (16M/8.4M/24q vs 100M/1.074B/40Q), CHECKs lâches (#16/#17 tolérances), bench_t3 sans assert.
- **NON-COUVERT / à corriger avant upload** (déjà FIX-AVANT-UPLOAD dans les crosschecks du jour) : 40Q « logZ exact avec 99.99 % pruning » réfuté famille β=4 ; Ricci † vide + variétés 6/8D + ms jamais en CI ; DP-Oracle « pruning accélère » sans baseline ; Blind-Isometry « Zero-Overhead/0.00e+00 » contredit ; MPPI « Stabilized » + bench C/OpenMP 333–6186 Hz non re-runnable ; Heston pricing 3.02 ms sans source ; XENOTRUEPAPER phi32 2^32 / 1T==8T / GiB/s sans assert CI.

Résidu : OCR formules-images impossible (ΔlnZ/ΔE[V] Blind p.1, † Ricci) ; causes exactes des rougeurs 12-18 soirée non toutes inspectées run-par-run (échantillon #740/#659/#42 + bursts) ; bench runs experiments après 12-15 non relancés (aucun run bench depuis run 29 le 12-15 — les outputs du bundle datent tous de 12-13/12-15).
