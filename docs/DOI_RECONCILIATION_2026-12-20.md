# DOI Zenodo — vérification live (2026-12-20)

Question : trois valeurs circulaient (README 25120890 / CITATION.cff 25120889 / whitepaper 25122211, signalé UNVERIFIABLE dans docs/goal/M3-community.md:36-42).

Vérification via API zenodo.org (live, ce jour) :
- `10.5281/zenodo.25120890` → record 25120890, version record du concept, files = CITATION.cff seulement, titre « XENO-BF16: Bit-Exact Lossless BF16 Neural Weight Compression & Zero-Materialization GEMV Kernels », creator Abdel-Aal Romain, pub 2026-12-12. conceptdoi = 10.5281/zenodo.25120889.
- `10.5281/zenodo.25122211` → record 25122211, **version 0.9.1**, files = XENO_PAPER_CODEX_v2.pdf + xenocodec-0.9.1.tar.gz + CITATION.cff, même titre/creator/pubdate. conceptdoi = 10.5281/zenodo.25120889.
- `10.5281/zenodo.25120889` → **concept DOI** : https://zenodo.org/records/25120889 redirige (HTTP 200, url_effective) vers le record 25122211.

Conclusion : les trois valeurs sont **valides et cohérentes** — 25120889 = concept (stable, toutes versions), 25122211 = version DOI v0.9.1 avec les fichiers, 25120890 = autre version record du même concept (à ne pas citer en headline).
Repo actuel déjà cohérent : README.md:13 badge + :205 citation = 25122211 ; CITATION.cff:6 doi = 25122211 ; whitepaper papers/XENO_2765_WHITEPAPER_2026.md:6 = 25122211 ✓.
Recommandation citation : `10.5281/zenodo.25122211` (version) ou concept `10.5281/zenodo.25120889` pour toutes versions. Aucune édition nécessaire ; le verdict UNVERIFIABLE de M3-community.md:36-42 est obsolète (les valeurs concordent via conceptdoi).
