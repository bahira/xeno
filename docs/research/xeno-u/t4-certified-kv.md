# Notebook certifié KV : ledger des runs (T4)

Source : `notebooks/xeno_t4_certified_kv.ipynb`, runs successifs sur Colab T4. Chaque
verdict vient d'un run ; les échecs sont gardés.

## Shortlist certifiée (kv8 + certification à K adaptatif)

| run | résultat |
|---|---|
| 1-2 | crash (orientation KV, puis masque créé sur CPU) |
| 3 | T=128/256 : match 1.00, 100 % certifié, K=8, **kv8 3.76x plus petit** ; T=512 : crash (prompt de 449 tokens) |
| 5 | T=128/256/449 : match 1.00, **100 % certifié à K=8**, kv8 3.76x - mais **0.06-0.07x d'un argmax dense** |

Verdict : la borne exacte de SpearVM tient sur de vrais KV Qwen (certification 100 % en un
round supplémentaire), le cache int8 est 3.76x plus petit, mais **la certification coûte
plus qu'elle ne rapporte en vitesse** à cette taille (boucle Python + scatter).

## Fenêtre certifiée + repli vs delta_cut fixe

- Run 3 : PASS - cos 1.00000003 avec 100 % de repli dense, masse jetée 0.0 ; le delta_cut
  fixe gardait 249/512 puis 386/898 vecteurs à cos 0.99999997. Sur de vrais KV plats, la
  fenêtre certifiée ne peut rien élaguer sans casser l'exactitude : le repli est correct
  mais lent.
- Run 5 : FAIL (forme de la requête piquée - corrigé : kv head 0, (dh,)).

## Attention linéaire O(N) vs quadratique (T4)

| T | runs mesurés (speedup) |
|---|---|
| 1024 | 0.49 / 0.41 / 0.70 / 0.64 |
| 2048 | 1.04 / 0.73 / 0.98 / 0.94 |
| 4096 | **1.54 / 1.59 / 1.59 / 1.30 / 1.07** |

Exacte en f64 à chaque run (diff ≤ 1.42e-10). Verdict : sur T4, le O(N) ne gagne qu'au-delà
de ~2-4K tokens et de façon variable (1.07-1.59x à 4096, jamais < 1 à 1024), contrairement
au CPU 2 cœurs où le quadratique s'écroule.

## `.xnt` CUDA (xnt-gpu)

Bit-exact à chaque run (1024 blocs mode 1), CUDA 0.606-0.848 GB/s vs CPU 0.098-0.102 GB/s
(**6-8.6x** selon le tenseur).

## Mode 3 : diagnostic et correctif (résolu côté source)

Mêmes 1024 blocs de poids encodés en mode 1 et mode 3, décodés sur GPU :

| mode | bit-exact | ms | GB/s |
|---|---|---:|---:|
| 1 | **0/16,777,216 mismatch** | 40.39 | 0.831 |
| 3 | **13,478,932 mismatch (80 %)** | 8.12 | **4.132 (4.97x)** |

- Les erreurs sont réparties uniformément sur les 4 streams (3.1-3.6M chacun), et le
  premier écart (poids 1) ne diffère que par l'exposant, mantisse identique.
- **Le payload est valide** : le décodeur CPU de référence (`xeno_v7e4_dec_blk`) le
  reconstruit à la perfection (1 bloc, 0 valeur fausse) une fois appelé correctement
  (`blk + 8`, après l'en-tête de 8 octets - mon premier test passait le bloc entier et
  bouclait à l'infini dans la renormalisation).
- **Cause trouvée par un miroir CPU du kernel CUDA** (mêmes fonctions rc, copiées du
  `.cu` ; 52 838 valeurs fausses reproduites) : le layout des nibbles v7 est entrelacé
  par 16 - le poids e vit à l'octet `(e>>5)*16 + (e&15)`, nibble `(e>>4)&1` - et le
  stream k porte les indices séquentiels `4i+k`, pas les poids `4i+k`. L'ancien code
  décodait les bons symboles mais les assignait aux mauvais poids.
- **Correctif** : `seq = ((e>>5)<<5) + 2*(e&15) + ((e>>4)&1)` puis `nibk[seq & 3][seq>>2]`.
  Vérifié dans le miroir : **52 838 -> 0 valeur fausse sur 4 blocs**. Poussé dans
  `xnt-gpu` (`01bfd4b`, repo ré-archivé après le push).
- **RE-TESTÉ SUR T4 (run 6) : CONFIRMÉ.** Mode 1 : 0/16,777,216 mismatch, 48.81 ms,
  0.687 GB/s. Mode 3 : **0/16,777,216 mismatch**, 8.70 ms, **3.858 GB/s = 5.62x**.
  Le gain d'occupancy (2 vs ~5 blocs/SM, prédit ~2.5x) est mesuré à **5.62x**,
  bit-exact des deux côtés.

## Next

- Re-tester le mode 3 sur T4 (le notebook certifié clone xnt-gpu à neuf : il prendra le correctif).
- La fenêtre certifiée : ne rien changer, elle est exacte ; l'élagage ne viendra que sur
  des têtes piquées.
