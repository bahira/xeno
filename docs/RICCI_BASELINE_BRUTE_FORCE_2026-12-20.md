# Ricci — baseline brute-force des claims vitesse (P0 item 2) — 2026-12-20

Mission : P0 item 2 du plan `docs/IMPROVEMENT_PLAN_FROM_AUDITS_2026-12-20.md` (« Ricci : † à citer/retirer ;
baseline brute-force à mesurer (CI j22-style) ; caveat KD-Quickselect réel »). Paper = `papers/pdf/XENO-RICCI-DIMENSION.pdf`
(PDF-only, texte extrait pypdf 6.19.0 → `C:\Users\Yuri\AppData\Local\Temp\opencode\corrigenda-tmp\ricci_paper.txt`).

## 1. Claims vitesse extraits du paper (p.1–2, verbatim pypdf)

- Abstract p.1 : « Across [N] points spanning four embedded submanifolds ([dims]), XPv4 recovers [d̂] in **6.48–7.36 ms per query
  (20.96%–25.00% chunks opened, -fsanitize=address,undefined clean)**, while flagging off-manifold OOD queries via abrupt
  density collapse (**ln Z(s1) = -173.81 in 3.01 ms**). »
- §3 table p.2 (N = 1 048 576, 64D, ASAN/UBSAN rc = 0 ; 262 144 pts/manifold × 4, true dims 2/4/6/8) : CPU Latency par probe
  **7.36 / 7.23 / 6.75 / 6.48 ms**, Chunks Opened (O2_ch) **25.00 / 24.41 / 22.96 / 20.96 %**, OOD Void Probe **3.01 ms**,
  ln Z(s1) = -173.81. Conclusion p.2 : « recovers local intrinsic dimensions in 6.48–7.36 ms at 1M-point scale while flagging
  OOD voids in 3.01 ms ».
- Bandwidths (σ1,σ2) par manifold, offsets des 4 sous-variétés et centres exacts des probes sont dans des images/formules
  non extraites par pypdf († p.2 citation vide déjà signalée) ; le bench ci-dessous utilise des paires type test #16.

## 2. Correspondance moteur repo (step 2)

- Le claim vitesse = moteur **`xpv4_ricci_lid_f64`** (`core/xpv4/xeno_xpv4.c:2223`) = **2 appels à
  `xpv4_fgt_query_logkde(idx, K_lift_raw, x, d_in, beta, 20.0f, &ck)`** (delta_cut=20.0f dur, lignes 2232–2233),
  lift FGT 63→64D (`xpv4_fgt_lift_keys`), score = beta·<q_lift,k_t>, accumulation Level-3 max-shift double,
  `logkde = log_z − 0.5·beta·||q||²`. « Per query » = dual-scale = **2 évaluations** (σ1 puis σ2).
- Test **#16** = `tests/test_xpv4_codex_v8.c:1090–1130` : N=16384, 2 variétés seulement (2D/4D), CHECK lâche
  (0.25/0.35/−50) ; **ms, chunks %, variétés 6D/8D, sparsity 11.45 ne sont pas assertés** (déjà dans
  `docs/research/JEWELS_CROSSCHECK_FINANCE_2026-12-20.md:34`). `--full-1m` du même test ne touche pas test #16 (vérifié lignes 1170–1192).
- grep Ricci repo : moteur + test #16 + docs audits seulement ; pas de bench vitesse Ricci publié ailleurs.

## 3. exp3/science (step 1) — pas de script Ricci brute-force → CI dispatch NON lancé

- `bahira/experiments` cloné read-only `C:\Users\Yuri\AppData\Local\Temp\opencode\exp3` @ main 10018ed (snapshot 2026-12-19).
- **`science/r1_lid.py` = Levina-Bickel LID MLE sur hidden states Qwen2.5-0.5B** (k=5/10/20, LID 809→2.46) — **pas** l'estimateur
  Ricci du paper (substitution scope reduction, `exp3/docs/feed.json:302`, J-13). Ce n'est **pas** une baseline brute-force Ricci.
- grep Ricci exp3/science : 0 hit. Aucun script science équivalent Ricci brute-force (`grep -r Ricci science/` vide).
- `.github/workflows/bench.yml` dispatch `gh workflow run bench.yml --repo bahira/experiments -f scripts=...` ne lance que des
  `science/*.py` sur ubuntu-latest. **Aucun script Ricci brute-force n'existe → pas lancé au nom de Ricci** (règle mission step 4).
  Le bench CI à faire plus tard (si un script Ricci brute-force est écrit) : `gh workflow run bench.yml -f scripts=<ricci_bf> -f repeats=3`.

## 4. Mesure locale (step 3) — baseline brute-force paper-scale, machine locale

Machine : **Windows 11, Intel i7-7660U @2.50GHz, 2 cœurs / 4 threads logiques, L2 512K L3 4M, RAM 16.7 GB (2.5 GB libre au run)**,
MinGW gcc 15.2.0, flags mirror CMake Release du repo : `-O3 -DNDEBUG -fopenmp` (OpenMP ON comme build-win, Phase-1 SP bounds
parallélisé sur 2 threads). **≠ machine paper : docs P4.2 « timings C/Linux 8-core GCC12 »** — comparaison absolue invalide,
seul l'ordre de grandeur et le ratio pruned/brute même-machine comptent.

Setup bench = paper §3 : N = 1 048 576 pts, lift 63→64D, 4 sous-variétés séparées (centres coord10 ∈ {−9,−3,+3,+9}),
true dims {2,4,6,8}, 262 144 pts chacune, boîtes uniformes [-1,1]^d, LCG seed 0x41CC12D0 (comme test #16).
Probes : centre de chaque variété (coord10 = centre) + OOD void (coord20=6, style test #16). Paires (σ1,σ2) :
(0.14,0.24) sauf M1 d=4 (0.24,0.34) type test #16 — **bandwidths paper inconnus (images)** ; le coût brute en est insensible.
Reps = 5, min retenu. Brute force = scan intégral répliquant la math Level-3 sur **tous** les tokens (pas d'élagage, pas de bounds).

Commande exacte reproductible (driver source complet en annexe ; chemins repo read-only) :

```
gcc -O3 -DNDEBUG -fopenmp ricci_bf_bench.c <repo>/core/xpv4/xeno_xpv4.c ^
    -I<repo>/core/xpv4 -I<repo>/core/bf16 -o bench.exe
bench.exe 5        # reps=5
```

### Raw stdout (run 2026-12-20, local)

```
index build 2665.3 ms tokens=1048576 chunks=65536 sp=4096 mem=81.5 MiB

probe                  pruned_ms_dual    chunks% brute_ms_scan  brute_ms_dual   ratio_dual
M0 d=2 interior                133.97    25.00%       451.50         903.00         6.74
    lnZ1 eng 8.9914 brute 8.9914 | lnZ2 eng 10.0727 brute 10.0727 | ck1=16384 ck2=16384 of 65536
M1 d=4 interior                288.41    25.00%       349.96         699.92         2.43
    lnZ1 eng 7.6791 brute 7.6791 | lnZ2 eng 9.0556 brute 9.0556 | ck1=16384 ck2=16384 of 65536
M2 d=6 interior                155.18    21.47%       362.69         725.38         4.67
    lnZ1 eng 2.0140 brute 2.0140 | lnZ2 eng 5.2631 brute 5.2631 | ck1=11755 ck2=16384 of 65536
M3 d=8 interior                213.60    24.34%       343.92         687.83         3.22
    lnZ1 eng -0.8623 brute -0.8623 | lnZ2 eng 2.8889 brute 2.8889 | ck1=15514 ck2=16384 of 65536
OOD void probe                 353.82    43.86%       426.92         853.84         2.41
    lnZ1 eng -1142.3933 brute -1142.3933 | lnZ2 eng -382.8604 brute -382.8604 | ck1=24716 ck2=32768 of 65536
```

### Ce que ça dit

- **Baseline brute-force locale** (scan intégral, 1 thread) : **344–452 ms par bandwidth**, **690–903 ms/query dual** à N=1M 64D
  sur i7-7660U. Le moteur élagué local : **134–354 ms/query dual** aux mêmes probes, **chunks ouverts 21.5–25.0 %** sur les
  variétés — **la fraction chunks du paper (20.96–25.00 %) se reproduit localement**, mais pas la latence absolue
  (6.48–7.36 ms/query paper vs 134–354 ms local pruned, écart machine ~20–40× attendu 8-core GCC12 Linux vs 2-core laptop Win).
- Ratio brute/pruned même-machine : **2.4–6.7×** (dual). Si linéaire en chunks ouverts (~21–25 %), paper-machine brute ≈ 4–5×
  le pruned paper → baseline brute paper-machine ≈ **26–37 ms/query dual** estimé (non mesurable ici, machine différente).
- Re-run de vérification (reps=3, même binaire) : lnZ et chunks **bit-identiques** (8.9914/10.0727/…, ck 16384/11755/15514/24716),
  timings dans le même ordre mais bruités laptop partagé (brute dual 531–1174 ms/query, pruned dual 172–324 ms/query, ratio 1.7–5.4×)
  → chiffres absolus ±40 %, fractions chunks et exactitude stables.
- Sanity exactness locale : lnZ engine == lnZ brute à 4 décimales sur les 5 probes (élagage exact ici, pas de divergence).
- OOD probe local : lnZ1 = −1142.39 (setup test-#16-like, coord20=6) ≠ paper −173.81 (géométrie/bandwidths paper inconnus) ;
  chunks OOD 43.9 % > variétés — paper ne cite pas de chunks OOD.

## 5. Verdict / résidu

- Claim vitesse 6.48–7.36 ms/query **non reproductible localement** (machine mismatch 20–40×) ; la baseline brute-force locale
  existe maintenant : 690–903 ms/query dual (scan intégral). À publier en CI (ubuntu-latest) **avec un script science Ricci
  brute-force à écrire dans bahira/experiments science/ avant tout dispatch** — aujourd'hui aucun n'existe (step 4 : non lancé).
- † p.2 citation vide reste à citer/retirer (autre item) ; bandwidths paper inconnus (images pypdf) → bench approximé type test #16 ;
  caveat KD-Quickselect réel 2–5× obligatoire avant upload (plan P0 déjà listé) ; ASAN/UBSAN non re-runt localement (paper rc=0 cité).

## Annexe — driver `ricci_bf_bench.c`

```c
/* Ricci baseline brute-force bench (local Windows) - paper XENO-RICCI-DIMENSION scale
 * N = 1,048,576 points, lift 63 -> 64D, four submanifolds true dims {2,4,6,8}.
 * Repo engine pruned path: xpv4_fgt_query_logkde(..., delta_cut=20.0f) exactly as called
 *   twice inside xpv4_ricci_lid_f64 (two bandwidths s1<s2 -> dual-scale query).
 * Baseline brute force: full-scan replication of the engine Level-3 token math over ALL tokens.
 */
#include "xeno_xpv4.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

static double wall_ms(void) {
    static LARGE_INTEGER f; static int init = 0;
    LARGE_INTEGER c;
    if (!init) { QueryPerformanceFrequency(&f); init = 1; }
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)f.QuadPart;
}

static inline uint32_t lcg_next(uint32_t *s) { *s = (*s) * 1664525u + 1013904223u; return *s; }
static inline float lcg_u01(uint32_t *s) { return (float)(lcg_next(s) >> 8) * (1.0f / 16777216.0f); }

static double bf_logkde(const float *K_lift, int N, int dim, const float *q_lift, double qn2, float beta) {
    double gm = -1e308, gl = 0.0;
    for (int t = 0; t < N; t++) {
        const float *kt = K_lift + (size_t)t * (size_t)dim;
        double acc = 0.0;
        for (int d = 0; d < dim; d++) acc += (double)q_lift[d] * (double)kt[d];
        float sc = (float)acc;
        float s = beta * sc;
        double sd = (double)s;
        if (sd > gm) { double r = exp(gm - sd); gl *= r; gm = sd; }
        double w = exp(sd - gm);
        gl += w;
    }
    double log_z = (gl > 0.0) ? (gm + log(gl)) : gm;
    return log_z - 0.5 * (double)beta * qn2;
}

int main(int argc, char **argv) {
    const int N = 1 << 20;
    const int D_IN = 63, DIM = D_IN + 1;
    int reps = (argc > 1) ? atoi(argv[1]) : 5;
    float *X = (float *)malloc((size_t)N * D_IN * sizeof(float));
    float *K64 = (float *)malloc((size_t)N * DIM * sizeof(float));
    if (!X || !K64) { printf("OOM data\n"); return 1; }
    uint32_t s = 0x41CC12D0u;
    int per = N / 4;
    int dims[4] = {2, 4, 6, 8};
    float cents[4] = {-9.0f, -3.0f, 3.0f, 9.0f};
    for (int t = 0; t < N; t++) {
        int m = t / per; if (m > 3) m = 3;
        int d = dims[m];
        float *row = X + (size_t)t * D_IN;
        memset(row, 0, D_IN * sizeof(float));
        for (int dd = 0; dd < d; dd++) row[dd] = (lcg_u01(&s) - 0.5f) * 2.0f;
        row[10] = cents[m];
    }
    xpv4_fgt_lift_keys(X, N, D_IN, K64);
    double t0 = wall_ms();
    xpv4_index_t *idx = xpv4_create(K64, NULL, N, DIM, 0);
    printf("index build %.1f ms tokens=%d chunks=%d sp=%d mem=%.1f MiB\n", wall_ms() - t0,
           xpv4_num_tokens(idx), N / XPV4_CHUNK_SIZE, N / XPV4_SUPERPAGE_SIZE,
           xpv4_memory_bytes(idx) / 1048576.0);
    float probes[5][63];
    memset(probes, 0, sizeof(probes));
    for (int m = 0; m < 4; m++) probes[m][10] = cents[m];
    probes[4][20] = 6.0f;
    const char *pname[5] = {"M0 d=2 interior", "M1 d=4 interior", "M2 d=6 interior",
                            "M3 d=8 interior", "OOD void probe"};
    double s1s[5] = {0.14, 0.24, 0.14, 0.14, 0.14};
    double s2s[5] = {0.24, 0.34, 0.24, 0.24, 0.24};
    printf("\n%-22s %14s %10s %12s %14s %12s\n", "probe", "pruned_ms_dual", "chunks%", "brute_ms_scan", "brute_ms_dual", "ratio_dual");
    for (int p = 0; p < 5; p++) {
        float q[63]; memcpy(q, probes[p], 63 * sizeof(float));
        double qn2 = 0.0;
        float q_lift[64];
        for (int d = 0; d < D_IN; d++) { q_lift[d] = q[d]; qn2 += (double)q[d] * (double)q[d]; }
        q_lift[D_IN] = 1.0f;
        float b1 = (float)(1.0 / (s1s[p] * s1s[p]));
        float b2 = (float)(1.0 / (s2s[p] * s2s[p]));
        int ck1 = 0, ck2 = 0;
        double pbest = 1e18, lz1e = 0, lz2e = 0;
        for (int r = 0; r < reps; r++) {
            double a = wall_ms();
            lz1e = xpv4_fgt_query_logkde(idx, K64, q, D_IN, b1, 20.0f, &ck1);
            lz2e = xpv4_fgt_query_logkde(idx, K64, q, D_IN, b2, 20.0f, &ck2);
            double dt = wall_ms() - a;
            if (dt < pbest) pbest = dt;
        }
        int nch = N / XPV4_CHUNK_SIZE;
        double ckf = 100.0 * ((double)ck1 + (double)ck2) / (2.0 * nch);
        double bs1 = 1e18, bs2 = 1e18, lz1b = 0, lz2b = 0;
        for (int r = 0; r < reps; r++) {
            double a = wall_ms();
            lz1b = bf_logkde(K64, N, DIM, q_lift, qn2, b1);
            double dt = wall_ms() - a; if (dt < bs1) bs1 = dt;
        }
        for (int r = 0; r < reps; r++) {
            double a = wall_ms();
            lz2b = bf_logkde(K64, N, DIM, q_lift, qn2, b2);
            double dt = wall_ms() - a; if (dt < bs2) bs2 = dt;
        }
        double bdual = bs1 + bs2;
        printf("%-22s %14.2f %8.2f%% %12.2f %14.2f %12.2f\n", pname[p], pbest, ckf, (bs1 + bs2) / 2.0, bdual, bdual / pbest);
        printf("    lnZ1 eng %.4f brute %.4f | lnZ2 eng %.4f brute %.4f | ck1=%d ck2=%d of %d\n",
               lz1e, lz1b, lz2e, lz2b, ck1, ck2, nch);
        fflush(stdout);
    }
    xpv4_destroy(idx);
    free(K64); free(X);
    return 0;
}
```
