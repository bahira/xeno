# Run gaps T4 + statut des publications

## `xeno_t4_gaps.ipynb` (run du 18/12)

Source : `bahira/xeno` à `c442770`, T4 (torch 2.14.1+cu130, transformers 5.24.1).

- **SDPA vs eager contrôlé** : SDPA 34.48 vs eager 28.27 tok/s = **1.22x**, même processus,
  alterné sur 5 rounds. Quatrième mesure concordante (1.24 / 1.24 / 1.23 / 1.22) : la
  contradiction est tranchée en faveur de SDPA. `same tokens: False` (tie-breaks fp16).
- **Latence B=1** : generate 30.25 | eager 27.51 (1.10x) | manuel sync 32.60 (1.08x) |
  manuel async 20.53 | **graph 129.66 tok/s = 4.29x** | replay pur 125.49. Le graph est
  très stable d'un run à l'autre (124.5-129.7), c'est le levier B=1 reproductible.
- **Sweep gamma de la spec exacte** : acceptance **0.0** partout sur le vrai Qwen
  (0.93-1.23x, pas un gain fiable) ; répétitif exact True, prose exact False (fp16).
  Les 1.32-1.36x du champion venaient d'un prompt où l'acceptance était 0.2.
- **KV réel long** : FAIL (BatchEncoding passé au modèle) - corrigé dans le notebook
  (`model(enc.input_ids)`), à relancer.

## Publications (18/12, tokens fournis par l'utilisateur)

- **Hugging Face : FAIT.** `docs/` synchronisé vers `ichibanm/xeno-u-proof-ledger`
  (commit `ead9c22`, 103 fichiers au total ; seuls les documents et sources, pas les
  binaires). Le dry run préalable annonçait 49 ajouts + 3 fichiers modifiés.
- **PyPI : RIEN À PUBLIER.** `xenocodec` 1.0.1 est déjà en ligne (publié le 17/12 à
  14:22) et `pyproject.toml` dit 1.0.1 ; aucun commit de code du package depuis. Une
  nouvelle version serait vide et irréversible : on garde le token pour la prochaine
  vraie release (le workflow `publish-pypi.yml` est prêt, avec `PYPI_API_TOKEN` à poser
  en secret du repo).
