# Bundle alphaxiv — brief complet : dispo, prouvé, formules clés (2026-12-20)

Sources : audits `docs/research/PAPERS_MATH_JEWELS_AUDIT.md`, `PAPERS_PDF_42_JEWELS_AUDIT.md`, crosschecks du jour
(`JEWELS_CROSSCHECK_SCALE_2026-12-20.md`, `JEWELS_CROSSCHECK_FINANCE_2026-12-20.md`, `MPPI_RE-RUN_2026-12-20.md`,
`CI_COVERAGE_MATRIX_2026-12-20.md`, `SCHROEDINGER_FLOW_REFORMAT_2026-12-20.md`), re-runs live du 2026-12-20,
CI GitHub verts (#749 xeno-2765, 40/40 experiments ci, bench runs 1–5 + dispatch r1_lid/j15 en cours).

---

## 1. Ce qu'on a de dispo (le bundle upload alphaxiv)

Papers (md + pdf regénérés pour les édités) : `papers/XENOTRUEPAPER`, `XPv4`, `XENO-SCHRÖDINGER-FLOW` (reformaté),
`XENO-MPPI` (corrigé), `XENO_2765_WHITEPAPER_2026` (DOI à réconcilier avant citation), et dans `papers/pdf/` :
Bitbucket 100M, GIGA-1B, 40Q Ising, TOP10-REPORT, Heston-COV, Ricci-DIMENSION, DP-ORACLE, Blind-Isometry.
Code de preuve : `core/bf16/`, `core/xpv4/` (+ `xeno_xpv4_scale.c`), `core/exact/`, `scripts/xeno_mppi_pendulum.py`,
`scripts/xeno_schrodinger_flow.py`, tests CTest #14–#17/#20/#21, CI workflows `.github/workflows/` (xeno-2765) et
`bahira/experiments` bench dispatchable (`gh workflow run bench.yml -f scripts="..."`).

## 2. Verdicts upload (final)

| Paper | Verdict |
|---|---|
| XENOTRUEPAPER, XPv4†, WHITEPAPER, TOP10-REPORT, Bitbucket, GIGA-1B, Heston-COV | UPLOAD-READY (réserves machine/baseline à porter) — Heston : pricing/latence basculées en claims via corrigendum HESTON-1/2 |
| Schrödinger-Flow, MPPI | PRÊT après correctifs appliqués ce jour (reformatage/claims) ; Joyau III MPPI (surrogate 15×/10.4×/60-pas) à attacher ou rétracter **avant** upload |
| **40Q Ising, Ricci-DIMENSION, DP-ORACLE, Blind-Isometry** | **FIX-AVANT-UPLOAD** (deltas §5) |
† XPv4 : ajouter caveat B=16 réel 0.8× (CI `xpv4.txt`) au claim « ~75–80× » avant upload.

## 3. Ce qui est prouvé — formules clés et preuves

### Compression BF16 (XENOTRUEPAPER) — vérifié bit-exact sur Qwen2.5-0.5B réel, 290 tenseurs, `memcmp==0`
- Factorisation buckets : $w_i = 2^{E_i-134}\tilde m_i$, $\tilde m=(-1)^S(128+M)$ exact 9-bit ⇒ $\langle W,x\rangle=\sum_{a,b}2^{E_a+F_b-268}B_{a,b}+\text{Exc}$, $B_{a,b}\in\mathbb Z$ ⇒ **1T==8T bit-identique**, Kulisch `0.0` sur [+1e18, π, −1e18], Freivalds $\mathbb F_{2^{61}-1}$ ($P_{miss}\le2^{-61}$, ε=0, 100/100 cheats caught).
- Top7-3Bit 4-op AVX2 sans `vpsrlvd` : 8 codes 3-bit aux décalages $s_j=(3j)\bmod8$, `vpshufb`+`vpmullw`×$2^{7-s_j}$+`vpsrlw 7`+`vpand 0x07` ; masquage escape obligatoire (`lut[escape]=0` insuffisant, max|dy|=0.597 sinon). Mode 0x07 réel Qwen : **72.54 %** RAM lossless (v0.9, memcmp==0).
- tANS-11 zero-gap 5-lanes GPR : borne single-load $b_{pos}+\sum n_{b,w}\le7+5\times11=62<64$ ; zero-aware plan réel 32.21 % exposants ⇒ **66.40 %** archive sur Qwen réel (Shannon 65.55 %, à 0.85 pt), `290/290 memcmp==0`+CRC32.
- Traffic DRAM : cached $(2+\alpha)N$, `vmovntdq` $(1+\alpha)N$, fused GEMV $\alpha N$ ; RFO bypass mesuré **1.58× (2C) / 1.72× (8C)** sur poids réels.
- Softmax dual-slot Pareto : $\hat e_{fast}(x)=(1-0.24103x+0.04144x^2)^{-4}\ge e^x$ sur [−28,0] MSE 1.333e-6, 0 violation /10 001 ; précis MSE 8.182e-9. Cumulant-2 $\hat Z_p=256\exp(\bar s_p+\tfrac12\sigma^2)$ : erreur partition ÷474.9× vs Jensen.
- **Limites prouvées (négatifs)** : WHT-128 +0.10 pt seulement ; Fractal-L1 s'effondre 55.96→31.34 % synthétique mais **+0.01–0.12 pt sur poids réels** ; bucket-GEMV CPU 0.040× (25× lent) — audit/déterminisme seulement ; Q6/Q8 lossy PPL ×14.86/22.50 ; `silu.fast` top-1 0.612 inversion sémantique ; AR(2) KV réel ×1.73 σ, poids ×267 % ; compression INT4/INT8 déjà quantifiés 100.01 %/91.3–91.7 % plancher.

### XPv4 retrieval — vérifié CTest #14–#17/#20/#21 + bench hebdo runner
- Dual bounds quantifiés int16/int8, $\eta=1+10^{-5}$ : **0 violations sur 80 000–102 400 adversariaux** (CI vert), overflow-free ≤ D=516.
- Isométrique $\gamma=1$ : $d_{\min}(Q,B)=\max(0,\sqrt{\max(0,\|Q\|_2^2-2\,UB_\mu(Q)+\|\hat\mu_B\|_2^2)}-R_B)$, $\max_{t\in B}s_t\le-\frac\beta2 d_{\min}^2$ ; **seule borne ayant élagué du KV réel post-RoPE Qwen** (0.78 % L0 … 21.48 % L23 à σ=0.025). Règle : **ordre temporel, pas KD-Quickselect** sur KV réel (2–5× pire).
- 1-Spike Peel réduit rayon page outlier 7.97→1.19 (**6.72×**) ; Spear-Slab 93.8 % serrage ; éviction SPEAR `4.5S+A+R` **+1.69 pts@8×, +2.77 pts@4× vs H2O sur KV réel Qwen2.5-0.5B**.
- Thermodynamique 1-passe : $S=\ln W+\Delta E_{avg}$, $N_{eff}=e^S$, $C_V=\Delta E_2-(\Delta E_{avg})^2$, $d_{int}\approx2C_V$ ; garde-fou flat-attention réel sharp 13.7 vs flat 1023.7.
- **Contredit/partiel** : B=16 « ~75–80× » → CI réel QKV D128 T4096 **0.8×** vs Van FP32 (rerank hits 16/16) ; γ=0 ouvre 100 % chunks T=2048 ; KD-Quickselect 2–5× ; rotation secrète ×19.2 requêtes ; isotrope 0.00 % pruned 0.58–1.23×.

### Échelle exacte (papers/pdf scale) — CTest #21 re-runt live failures=0
- Bitbucket : N=4.19M live **454.6×** ici (3863× audit machine), `m_err=1.52e-7`, `logZ_err=1.37e-7`, ck 0.20 % ; CI 16M clustered **et** uniform argmax exact, logZ err 0.0 ; **échelle 100.66M jamais re-runt**.
- GIGA-1B : lattice 1 B/vec quantifié (disclaimeré « exact ») ; live `m_err=0.00e+00`, `logZ_err=2.84e-14` ; CI runner **4.94 ms < 11 ms titre tient**, gain vs brute vectorisé ~11× (252× scalaire audit).
- 40Q : Kronecker bilinéaire dual-bounds ; **E_min exact** 18Q err=0 live, 24q CI match=True 99.96 % pruned ; **logZ « exact avec pruning 99.99 % » RÉFUTÉ famille β=4** (Gibbs 100 % paires ouvertes pour lnZ err=0, `xeno_xpv4_scale.c:882` fenêtre $E_t\le E_{best}+margin_E$ tronque queue Boltzmann ; test :313 n'assert aucun oracle 36Q). Correctif §5.
- TOP10-REPORT : E5 LID ρ=−0.048 (p=0.38, 336 têtes) **≠ prédicteur entropie/élagage** ; E8 pool x2 PPL **6.83→2 124 796** vs drop x2 26.0 (naive-reading, pas réfutation PHOTON) ; E9 int8 512 bits vs 344.8 nécessaires (67.4 %), int4 256 vs 86.1 (33.6 %), eff rank 20.6/64 (range 3.6–29.6) ; E4/E10 latence **4.9–9 s vs 1.45–1.93 ms claimé ~3000×**, chunks ~100 % vs 7.24 %, β~1 vs 40, 4.9× vs 19.6×.

### Finance jewels — CTest #14–#17 live green
- Heston : $\nabla_Q\mathbb E_\beta[V_c]=scale\cdot\beta(\mathbb E_\beta[K V_c]-\mathbb E_\beta[K]\mathbb E_\beta[V_c])$ ; live grad err0 5.64e-5 / err1 **9.95e-7** < CHECK 1e-4 ; closed-vs-MC r3 CI consistent <3 SE ; **pricing 3.02 ms/quote sans source repo** (caveat).
- Ricci : $\hat d(x)=\frac{\ln Z(\sigma_2)-\ln Z(\sigma_1)}{\ln(\sigma_2/\sigma_1)}$ ; live d=2→2.015, d=4→3.820, OOD void lnZ1=−1142.39 vs +5.54 ; CHECK lâche (0.25/0.35/−50), 6D/8D non testés, † vide p.2.
- DP : $\Delta_{cut}(\varepsilon,\delta)=\varepsilon+\ln(N/\delta)$ ; live dcut 21.361 exact, freq 0.8780 vs 0.8808 diff 0.0028 < tol 0.035 (lâche ≈4.8σ) ; grid j22 TRUE ; **claim « pruning accélère high-ε » non étayé** (table propre 100 % chunks même ε=24).
- Blind : argmax rotation bit-exact live 77/77 rotated==plain ; **« Zero-Overhead » contredit** (papier 1.64×, repo 1.26×–19.2×, live 4.69×) ; int8 **pas** rotation-invariant (`0.00e+00 bound shift` faux) ; |ΔlnZ|/|ΔE[V]| en images illisibles p.1 ; boundary sécurité honnête (Gram KK⊤ leak, pas IND-CPA).

### Schrödinger-Flow (reformaté ce jour) — diagnostic exact, limites durcies
- $D^*(x_\sigma,\sigma)=\frac{\sum e^{-\|x_\sigma-K_t\|^2/2\sigma^2}K_t}{\sum e^{\dots}}$ ; 1-passe : $W=\sum_{open}e^{s_t-m_{best}}$, $\ln Z=m_{best}+\ln W$, $S=\ln W+\Delta E_{avg}$, $N_{eff}=e^S\in[1,N]$ ; cutoff certifié $\Delta_{cut}=28$ ⇒ poids < e^{−28}≈6.9e-13.
- Port NumPy N=2¹⁶ : **lnZ bit-identique (err 0)**, D* err ≤1e-14, collapse N_eff 10511→1.49 reproduit qualitatif ; **taux d'ouverture NON reproduits** (16–100 % vs 0.061–1.68 %) — tree/query-dépendant ; transverse-noise saturation 1/16 floor ; **VAE-latents réels jamais mesurés** ; KD-Quickselect KV réel 2–5× ; LID ρ=−0.048 ≠ sparsité.
- r4 flow-matching CI vert : energy dist 0.0057 vs noise 0.2360 (97.6 % closer).

### MPPI (corrigé ce jour)
- REPRODUIT : embedding isométrique u_pruned==u_brute ≤1e-15 (R1, 4 états) ; $K_{LQR}=\nabla_x u^*(x)=+\beta\,Cov_p(u_0,x_0)$ FD-vs-formule 5.7e-10, formule-vs-βCov ≤1.2e-13 (R3) ; Split-Bound $UB_{hybrid}=-\frac\beta2 d_{min}(x_{now},B)^2+UB_{box}(-\beta\alpha(t),B_J)$ **0 rebuild α∈[0.01,0.5] sur arbre α0=0.05 : 0/15360 violations**, u* err 2.6e-13 (borne lâche sur-ensemble sûr).
- NON REPRODUIT/RÉFUTÉ : « Stabilized » (croise 0, oscille ; retiré) ; timings C/OpenMP 333–6186 Hz non re-runnable (bench absent repo) ; chunks 0.646 % papier vs 3.17–4.98 % port ; Joyau III surrogate 15×/R²/10.4×/60-pas coefficients absents (LQR-over-ZOH direction favorable **24.7–28.2×** protocole propre, facteur 10.4× ni confirmé ni infirmé) ; r2 CI cartpole K-sweep variance domine (min −0.84/max +0.998, feed J-19 résidu 45°).

## 4. Ce qui reste NON prouvé par CI (delta upload)
phi32 « all 2^32 » (repo phi16 exhaustif + edge cases) ; 1T==8T/Freivalds chiffré sans test CI ; GiB/s ratios imprimés sans assert ; B=16 XPv4 réel 0.8× ; échelles 100M/1.074B/40Q-sans-oracle ; pricing Heston sans source ; Ricci 6D/8D/ms/† ; DP accélération/baseline ; Blind overhead/sélectivité/j15-output (CI lancé) ; MPPI bench C + surrogate ; GPU notebook-only v3 (17.9 tok/s −35 % inexpliqué).

## 5. Correctifs exigés avant upload des 4 FIX
1. **40Q** : scoper logZ à full-Gibbs sans élagage ou fenêtre avec borne de masse tronquée publiée ; garder E_min-exact-élagué (vérifié). Audit `PAPERS_PDF_42_JEWELS_AUDIT.md:21` déjà corrigé.
2. **Ricci** : citer ou retirer † p.2 ; baseline brute-force ou borner le claim vitesse ; caveat KD-Quickselect réel obligatoire.
3. **DP-Oracle** : supprimer/qualifier « pruning accélère high-ε » (ou baseline brute-force + fraction élaguée mesurée).
4. **Blind** : renommer/qualifier titre+abstract (overhead mesuré), remplacer « 0.00e+00 bound shift » par constat quantifié int8, réinsérer |ΔlnZ|/|ΔE[V]| en texte.

## 6. Trucs utils
- Regénérer PDF : `C:\Python310\python.exe scripts/md2pdf.py papers/X.md papers/X.pdf` (Edge headless) ; syncopier `papers/pdf/`.
- Re-runs rapides : `C:\Python310\python.exe scripts/xeno_mppi_pendulum.py`, `scripts/xeno_schrodinger_flow.py`, `usecases/xeno_spear/verify_spear.py` ; tests CTest : `tests/test_xpv4_codex_v8.c` (#14–#17), `tests/test_xpv4_unprecedented.c` (#21) via cmake/ctest ou gcc direct (re-runs live ce jour, failures=0).
- CI dispatch experiments : `gh workflow run bench.yml --repo bahira/experiments -f scripts="r1_lid j15_blind_isometry" -f repeats="3"` (lancé 02:46Z, outputs commités sur main docs/bench/actions).
- CI xeno-2765 : `.github/workflows/ci.yml` tout-vert #749 ; bench hebdo `bench.yml` → branch `bench-data/runs/<id>` (dernier 50423215460, 0 misses).
- Papers déjà publics : `https://bahira.github.io/bahira/papers/<NAME>.pdf` ; DOI Zenodo **à réconcilier** (3 valeurs : 25120890 README / 25120889 CITATION.cff / 25122211 brief, aucune confirmée) avant citation.
- Licence : root MIT (Romain Abdel-Aal/bahira), services commerciaux optionnels `LICENSE-COMMERCIAL.md` — diffusion publique avec attribution couverte ; confirmer author avant upload.
