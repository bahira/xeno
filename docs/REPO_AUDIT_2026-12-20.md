# Audit bahira/* 2026-12-20 — tout le compte, ce qui sert XENO decode ternaire CPU

Méthode: `gh repo list bahira` complet (~300 repos), audits read-only par groupes (README + API
GitHub + CI runs), re-runs locaux documentés par les README eux-mêmes signalés comme tels.
Hors scope: SaaS perso (immo/score-quartier/marches-publics...), jeux, sentinel bots — rien à
prendre pour l'inférence ternaire. `xpv3-*`/`xpv2-*`: **absents du compte** (404; seulement la
famille `xpv4-*`). `bahira/papers-analysis`: introuvable public (supprimé/privé).

## La loi qui ressort (garde-fou pour tout ce qui suit)

Les chiffres spectaculaires (MoE ×2,2-3,56 xeno-moe; GEMV 88,5 % xenocc; 3,9× T4 xnt-gpu) **ne
reproduisent pas sur 2 cœurs / hardware local**; seuls ratios intra-run, memcmp et counts sont
machine-indépendants. CI verte seulement sur xeno-showcase validate #24, xnt-gpu #17 (archivé),
xeno-audit-cli #11, exact-prune ci 2 runs, bitcompute 1 push, xen0 ci. Le reste: 0 runs CI —
les chiffres README sont des runs locaux non reproductibles publiquement.

## Rang par utilité pour le decode ternaire CPU bande-mémoire (hook B243 baseline run 50566293203: pp16 0.95x, tg8 1.14x stock)

### 1. TensorFold (fork bahira, resync en cours) — le plus riche
- VNNI int8 GEMV decode CPU **×2,29 vs OpenBLAS fp32** (75 vs 171 ns, cos 0.99994) parce que
  « moves 4× less weight » — loi à transposer au ternaire déjà compact; MLP VNNI+GELU-alg ×2,35;
  decode DistilGPT2-shaped fp32 67,1 → int8+alg 83,0 tok/s ×1,24 → **96,8 ×1,44 avec n-gram drafts k=4 byte-identical**.
- Multi-row verify **à arithmétique row-indépendante** + acceptation exacte Gumbel hash(seed,p,token):
  drafted decoding byte-identical au serial — le mécanisme exact que xeno-selfspec déclare manquant sur CPU.
- Lane kernels check at load que drafted rows reproduisent one-row decoding.
- Garde-fou GLM EXL3: experts non-packing 10,7 GB/token vs 5,0 → gain 1,8-2,1× → 1,2-1,5×.
- `kernels/spear/v1/` = SuperSpear champion GELU/SiLU/sigmoid AVX-512 + VNNI GEMV, `tensorfold bench-cpu --model tiny` sur CPU box.
- Fork bahira: synchro 2026-10-04 vs upstream push 2026-12-20; 3 commits propres bahira (SuperSpear CPU #1).

### 2. xeno-selfspec — KV-prune utilisable, self-spec CPU contre-indiqué
- System B RoPE-KV+Prune T=32768: **KV ratio 73,39 %, memcmp=OK, Pruned 508/512 pages, FalsePruned=0** — transférable tel quel dans un cache KV llama.cpp.
- Draft T0 accept 68,8 % K=1 mais verify coûte forward plein: CPU **0,48×** mesuré — contre-indiqué sans multi-row verify (cf. TensorFold lane).
- Honest scope exemplaire; xeno_system.c dépend de xeno_common.h externe (pas self-contained).

### 3. xeno-quantum miracle #10 — RoPE KV Hölder pruning 32K ctx D=64 **98,44 % pruned, Recall 8/8** (top20.c [#10]); attention: recall sur leur seul test; Grover README non reproductible identifié.

### 4. xpv4-reasoner-6hop — attention associative exacte softmax-weighted mean retrieval sur 1M clés: 6/6 arêtes cos 0.99998 en 20-30 ms sur 2 cœurs (beta=3.5/5.5). Retrieval synthétique, pas inférence apprise.

### 5. xeno-exact-numerics — Kulisch int64 buckets + Freivalds GF(2^61-1) 2^-61 + GEMV AVX2 zéro float; le piège FMA-contraction GCC vs JIT documenté (#19) → forcer `-ffp-contract=off` partout. Exactitude kernels, pas vitesse (bucket plus lent bandwidth-bound).

### 6. xpv4-avx512 — box dot `_mm512_dpwssd_epi32` bit-identique AVX2 0/100000 mismatches vs scalaire; float×int8 L0 dot `_mm512_fmadd_ps`; AVX-512 compilé objdump EVEX confirmé **non exécuté** (machine auteure sans AVX-512). GitHub ubuntu-latest = Ice Lake AVX-512 → exécutable en CI.

### 7. xpv4-cuda-d128 hostsim — pruning exact host-validé: arg match=1 oracle, **pages 88/4096, chunks 759/65536 (1,158 %) scannés, 0 viol bounds**, 7,6 ms. CUDA lui-même compile-unverified.

### 8. xeno-prototypes — entropy SIMD prête: tANS 5-way fractal L1 Dec 757 MiB/s 8 cœurs (04), range coder 8-lane dec 59,6 MiB/s 1,28× (10), AVX2 v7 32 poids/lane (01). Rien ternaire-spécifique dans l'org (grep vide).

### 9. xeno-cli / xeno-showcase — le CPU bit-exact prouvé: core header-only ASan/UBSan clean, corpus 31,75 %, round-trips memcmp==0; showcase VERIFIED.md ledger stdout exact (attention PHOTON 1M tokens 16,01× latency quoté mais recall needles détruit cos 0,025-0,113).

### 10. bitcompute/xen0/exact-prune — infra GGUF CPU swarm (sandbox 1 GiB/30 s CPU), atlas Pages live; xen0 M1 Gibbs exact sans matérialiser 3,9/4096 keys/draw; exact-prune A* ML decoding cuts certifiés + CI vert. Rien ternaire.

## Liste des trucs possibles (rangé par coût/bénéfice, falsifiable en CI gratuite)

- **P1 (aujourd'hui)**: AVX-512 path du kernel B243 (`vpdpwssd` dot int16×int8 32-lanes, bit-exactness à vérifier par execution runner Ice Lake) — double les lanes du dot ternaire exact; bench.yml sur runner AVX-512.
- **P2**: resync TensorFold puis `bench-cpu --model tiny` sur runner → reproduire ou réfuter VNNI GEMV ×2,29; si oui porter le GEMV VNNI + n-gram drafts byte-identical autour du hook (verify multi-row row-indépendant).
- **P3**: KV-prune RoPE Hölder 98,44 % Recall 8/8 (xeno-quantum #10) + selfspec system B 73,39 % FalsePruned=0 branché dans un cache KV llama.cpp — test exact top-k vs brute force sur KV réel (protocole xpv4_real_peel.py, qui a montré 0 missed partout).
- **P4**: Freivalds runtime attestation des kernels SIMD B243 (xeno-exact-numerics GF(2^61-1)) en CI: triche 1-bit catchée p=1-2^-61.
- **P5**: attention associative exacte 6-hop (xpv4-reasoner-6hop) comme RAG/retrieval CPU 2 cœurs 20-30 ms — standalone, pas decode.

## Ce qui est déjà exclu par mesure (ne pas rouvrir)
XPv4 inner-product sur attention réelle Qwen2.5-0.5B: run 50568476449 **0 missed partout, 96-100 % chunks ouverts**, peel inerte → attention exacte sparse via bornes classiques = non. PHOTON pooling détruit needles (cos 0,025). Self-spec CPU 0,48×. xenocc fusion decode+FMA 0,31-0,33× hand AVX2 sur 2 cœurs.
