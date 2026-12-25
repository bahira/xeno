# Bpifrance — Concours i-Lab (29e édition) · Blueprint de dossier Deeptech
### + modules réutilisables Bourse French Tech (BFT) / BFT Émergence (BFTe)

> [!IMPORTANT]
> **Romain — à lire avant tout.** Ce document est une **trame + fiche de faits** à réécrire avec tes
> propres mots. Vérifie le **cahier des charges / règlement officiel de la 29e édition** sur
> `bpifrance.fr` (taux d'aide, plafonds, dépenses éligibles, pièces obligatoires) : les chiffres
> ci-dessous sont indicatifs et doivent être confirmés.

| Élément | Valeur |
|---|---|
| Programme | Concours d'innovation **i-Lab** (France 2030, MESR + Bpifrance) — 29e édition, ouverte le 26/11/2026 |
| Date limite | **28 janvier 2027 à 12h00** (viser un dépôt le 21/01) |
| Montant | jusqu'à 600 k€ ; ordre de grandeur réaliste **150–300 k€** de subvention |
| Porteur | Romain Abdel-Aal (Paris) — **personne physique avec projet de création** OU SAS/SASU < 2 ans |
| Projet | **XENO** — moteur d'inférence et de recherche IA souverain, exact et sans GPU (C99/AVX2) |
| Dépôt | `https://github.com/bahira/xeno-2765` |
| Preuve vérifiable par le jury | Une seule commande rejoue les 4 suites complètes 1M/2M/152K en `~9 min (534,5 s)` sur 2C/4T (`< 60 s` / `55,7 s` pour `XPv4 CPU` seul), `0 misses` : `powershell -ExecutionPolicy Bypass -File bench_repro.ps1` (Windows) / `bash bench_repro.sh` (Linux/macOS) |
| Actifs prêts | `docs/sponsor_landing.html` (page vitrine/sponsors), `.github/FUNDING.yml` (GitHub Sponsors) |

> [!CAUTION]
> **Règle d'or : zéro dépense avant le dépôt.** Aucune dépense engagée (devis signé, facture,
> embauche, achat matériel) avant la date de dépôt ne sera éligible — c'est vrai pour i-Lab,
> BFT, BFTe et l'Aide Faisabilité Innovation. Créer la SASU elle-même (frais de greffe) n'est pas
> une dépense de programme, mais ne lance aucune prestation R&D facturée avant le dépôt.

---

## 1. Résumé du projet (≈ 10 lignes — à réécrire)

XENO est une bibliothèque logicielle en C99/AVX2 qui rend l'IA générative et la recherche
sémantique **exécutables sur des processeurs standards** (portables, serveurs x86 existants,
cloud souverain CPU), **sans GPU, hors ligne, avec des résultats exacts**. Grâce à des bornes
mathématiques certifiées, XENO écarte sans erreur les calculs inutiles : projection de vocabulaire
d'un LLM **12,8× plus rapide** (vocabulaire 152k, forme Qwen2.5-0.5B), recherche vectorielle
**32× plus rapide** et index sur disque utilisant **314× moins de RAM** — avec **0 erreur** par
rapport au calcul exhaustif. Objectif : industrialiser ce socle en SDK pour les entreprises et
acteurs publics français/européens qui ne peuvent ou ne veulent pas dépendre de GPU et de clouds
extra-européens.

## 2. Verrous scientifiques et technologiques levés

| Verrou | État de l'art / limite | Ce que XENO a démontré (vérifié) | Reste à lever (programme) |
|---|---|---|---|
| **V1 — Recherche exacte rapide sur CPU** | Index approchés (HNSW, IVF-PQ) : rappel < 100 % sans signal d'erreur ; recherche exacte = force brute lente | XPv4 : élagage par bornes certifiées (boule/boîte) → résultat **identique** à la force brute ; 256K vecteurs D=64 : **6,18 vs 200,26 ms/req (32,38×)**, 99,61 % élagué, 0 erreur | Bornes sur embeddings réels, haute dimension (768–1024), multi-thread |
| **V2 — Mémoire : index plus gros que la RAM** | Index graphes en RAM ; `mmap` naïf → tempêtes de défauts de page | XPv4 out-of-core (`mmap`/`MapViewOfFile`) : 2M vecteurs, 549,8 MiB sur disque, **1,75 MiB en RAM (314×)**, 99,95 % des super-pages jamais lues, **bit-exact** vs RAM (11/11 tests) | Passage à 100M+ vecteurs, stockage objet, NVMe |
| **V3 — Goulot du LM-head (grands vocabulaires)** | Produit `V×D` dense à chaque token ; approximations (top-k approché) faussent l'échantillonnage | Vocabulary Horizon : argmax/top-k/**échantillonnage Gumbel-max exact** certifié ; 152k×896 : **56,94 → 4,44 ms/tok (12,83×)** ; 32k : jusqu'à **17×** ; 0 erreur ; repli automatique sur dense si données non structurées | Validation sur poids réels de modèles ouverts, intégration llama.cpp, ARM |
| **V4 — Sûreté numérique des bornes** | Erreurs d'arrondi flottant → élagage erroné possible | Bornes **arrondies vers l'extérieur**, `-ffp-contract=off`, compilation `-Werror` 0 warning, audit indépendant | Preuve formelle / tests de propriété, fuzzing |
| **V5 — Poids des modèles** | Compression sans perte BF16 inefficace (gzip ≈ 80 %) | Codec XENO-2765 : **74,1–75,1 %** sur Qwen2.5-0.5B réel, bit-exact (`memcmp == 0`), décodage 60–113 GB/s, GEMV sur poids compressés | Format de diffusion (safetensors/GGUF), streaming |

Plateforme de mesure : Intel i7-7660U (2 cœurs/4 threads, AVX2), GCC 15.2, aucun GPU —
résultats re-vérifiés indépendamment, et **reproductibles par tout expert du jury en une seule commande**
via `bench_repro.ps1` / `bench_repro.sh` (4 suites complètes 1M/2M/152K en `~9 min` / `534,5 s` sur 2C/4T, `< 60 s` pour `XPv4 CPU` seul, sortie `0 misses`). **Limites assumées** : données de test majoritairement
synthétiques groupées ; sur données « plates » le gain disparaît (mais l'exactitude demeure).
Ces limites *justifient* le programme R&D.

Antériorité scientifique : ~50 notes/articles techniques dans `papers/` (répertoire du dépôt) +
code exécutable reproduisant chaque chiffre. → Sélectionner 5–8 travaux clés en annexe, avec
dates de commit comme preuve d'antériorité.

## 3. Propriété intellectuelle & barrière à l'entrée

- **Code** : auteur unique, historique Git horodaté (preuve d'antériorité). Licence actuelle : MIT.
- **Stratégie recommandée** : *open core*. Noyau de recherche ouvert (adoption, crédibilité, NLnet) ;
  éditions industrielles (bibliothèques statiques C++/Rust, AVX-512/NEON optimisées, multi-thread,
  support/SLA, certification) sous **licence commerciale**. À trancher avant le dépôt : garder le cœur et les nouveaux modules sous licence MIT,
  avec prestations d'intégration/SLA séparées.
- **Brevets** : évaluer avec un conseil en PI (pré-diagnostic PI Bpifrance/INPI possible) un
  dépôt sur le procédé d'élagage certifié appliqué à l'échantillonnage LM-head. ⚠️ Toute
  publication ouverte détruit la nouveauté : décider **avant** de publier de nouveaux résultats.
- **Barrières** : savoir-faire SIMD/bas niveau rare ; garanties d'exactitude (difficiles à copier
  sans la théorie des bornes) ; jeu de benchmarks et suite de tests de parité ; marque XENO
  (dépôt INPI à prévoir, ~190 € pour 1 classe).

## 4. Marché & souveraineté IA France / UE

- **Problème client** : coût et rareté des GPU, dépendance à des clouds extra-UE (Cloud Act),
  confidentialité des données (santé, défense, juridique, administration), exigences de
  reproductibilité et d'auditabilité (AI Act).
- **Cibles prioritaires** (liste détaillée : board #54) :
  - *Cloud souverain / infra* : OVHcloud, Scaleway, Clever Cloud — baisse du TCO d'inférence et de recherche vectorielle sur nœuds CPU/SecNumCloud.
  - *Éditeurs IA/recherche* : Mistral AI, Hugging Face, Meilisearch, Dust, Giskard, Kyutai.
  - *Bases vectorielles UE* : Qdrant, Weaviate, Vespa.
  - *Industriels & secteur public* (défense, santé, collectivités) : IA hors ligne sur parc existant.
- **Positionnement** : non pas « un modèle de plus » mais une **brique d'infrastructure** qui rend
  les modèles existants exploitables sur CPU — complémentaire des acteurs français du modèle.
- **Taille de marché** : à chiffrer avec des sources citables (marché européen de l'inférence IA
  et des bases vectorielles). Présenter une approche *bottom-up* : nb. de clients cibles × prix
  moyen (cf. §5) plutôt qu'un TAM générique.

## 5. Modèle économique

| Brique | Offre | Prix indicatif |
|---|---|---|
| **Services (dès J0, via Levier IA)** | Audit « goulot inférence CPU / RAG » (5 j) | 3 500 € HT |
| | Sprint PoC intégration XPv4 / XENO-2765 (2–3 sem.) | 9 000–15 000 € HT |
| **Licences** | Double licence / édition entreprise (SDK, AVX-512/NEON, multi-thread) | 500–2 000 €/mois/org ou 10–25 k€/an |
| **Sponsoring OSS** | GitHub Sponsors facturé (Bronze/Silver/Gold) | 500 / 1 500 / 5 000 €/mois |
| **PoC industriels** | Co-développement (éligible CIR côté client) | 30–80 k€ |

Trajectoire cible (à ajuster honnêtement) : 2027 = 3–5 PoC payants + 2 licences pilotes →
lettres d'intention (LOI) → amorçage 0,5–1,5 M€ ou croissance autofinancée par licences.
**Joindre au dossier toute LOI / lettre de soutien obtenue d'ici le 28/01** (même 1–2 suffisent à
crédibiliser fortement).

## 6. Plan R&D 18–24 mois

| Lot | Durée | Contenu | Livrables / jalons |
|---|---|---|---|
| **L1 — Validation sur données réelles** | M1–M4 | Poids réels (Qwen, Llama, Mistral ouverts), corpus d'embeddings publics (BEIR, MS MARCO, SIFT/Deep1B) ; cartographie des cas favorables / défavorables | Rapport + scripts reproductibles ; **Go/No-Go 1** |
| **L2 — Passage à l'échelle** | M3–M10 | Multi-thread, haute dimension, 100M+ vecteurs out-of-core, NVMe/stockage objet | Bench 100M vecteurs exact, RAM < 1 % de l'index |
| **L3 — Portabilité & sûreté** | M6–M14 | ARM NEON, AVX-512, fuzzing, sanitizers, spécification du format, tests de propriété des bornes | SDK multi-plateforme certifié CI |
| **L4 — Intégrations produit** | M9–M18 | Plugin llama.cpp (LM-head certifié), connecteurs Python/Rust, backend pour 1–2 bases vectorielles partenaires | 2 PoC clients en conditions réelles ; **Go/No-Go 2** |
| **L5 — Industrialisation & mise sur le marché** | M15–M24 | Édition entreprise, documentation, packaging, support, PI | V1.0 commerciale, 2 licences signées |

## 7. Budget prévisionnel (programme 24 mois — exemple à recalibrer)

| Poste | Détail | Montant |
|---|---|---|
| Frais de personnel | Porteur (CTO) 24 mois + 1 ingénieur systèmes C/SIMD (dès M6, 18 mois) | 260 000 € |
| Frais généraux | Forfait sur frais de personnel (taux selon règlement) | 52 000 € |
| Prestations externes | Conseil PI / brevet, audit sécurité, aide juridique licences | 35 000 € |
| Matériel & cloud | Serveurs de bench x86/ARM (AVX-512, NEON), NVMe, instances cloud souverain | 25 000 € |
| Valorisation / déplacements | Salons (VivaTech, FOSDEM), publication open access | 8 000 € |
| **Total dépenses** | | **380 000 €** |
| **Aide i-Lab demandée** | ≈ 60 % des dépenses éligibles (taux à confirmer) | **≈ 225 000 €** |
| Cofinancement | Fonds propres / BFTe / PoC clients / prêt d'honneur (Réseau Entreprendre, Initiative) | ≈ 155 000 € |

## 8. Équipe

- **Romain Abdel-Aal** — porteur, architecte & auteur unique du code XENO (C99, AVX2, assembleur
  x86, codage entropique), ~50 travaux techniques ; co-fondateur de **Levier IA** (Paris, formation
  IA en entreprise → accès direct aux PME/ETI clientes).
- **Recrutements prévus** : ingénieur systèmes C/Rust SIMD (M6) ; à terme un profil commercial B2B.
- **Comité scientifique** : identifier 1–2 chercheurs (INRIA, CNRS, Sorbonne/ENS, Télécom Paris)
  pour une lettre de soutien ou un partenariat de laboratoire — fortement valorisé par le jury.
- **Accompagnement** : incubateur parisien (Agoranov, Wilco, Station F Founders, PSL-Lab…) —
  quasi indispensable pour BFT/BFTe, très apprécié pour i-Lab.

---

## 9. Modules réutilisables BFT (≤ 30 k€) / BFTe (≤ 90 k€)

Conditions (à confirmer) : **SAS/SASU de moins d'un an** (pas de personne physique) ; aide
couvrant ~50–70 % des dépenses ; BFTe = deeptech, souvent conditionnée à des fonds propres
(15–30 k€ capital ou CCA bloqué) ; dépôt au fil de l'eau ; **zéro dépense avant dépôt**.

| Module | Réutiliser | Adaptation |
|---|---|---|
| Présentation projet | §1 | Raccourcir à 5 lignes |
| Innovation / verrous | §2 (V1–V3 suffisent) | BFT : faisabilité ; BFTe : insister sur la rupture deeptech + antériorité papiers |
| Programme | L1 + début L4 de §6 | BFT 12 mois : « validation données réelles + 1 PoC client » ; BFTe 12–18 mois : L1+L2+L4 partiel |
| Budget BFT | Porteur 9 mois (~30 k€) + PI (5 k€) + matériel (5 k€) + 1 prestation (5 k€) ≈ 45 k€ | Aide ≈ 30 k€ |
| Budget BFTe | Porteur 12 mois + ingénieur 6 mois + PI + matériel ≈ 140 k€ | Aide ≈ 90 k€ ; fonds propres requis |
| Marché & modèle | §4 + §5 | Mettre en avant les premières factures Levier IA / LOI |

**Séquence recommandée** : (1) déposer i-Lab en personne physique ou SASU avant le 28/01/2027 ;
(2) en parallèle, contacter un incubateur + le chargé d'affaires Bpifrance Paris ; (3) créer la
SASU puis déposer BFTe (ou BFT) **avant toute dépense** ; (4) Aide Faisabilité Innovation /
Innov'up (Île-de-France) ensuite.

## 10. Checklist de dépôt

- [ ] Règlement 29e édition relu ; formulaire en ligne créé tôt (comptes, pièces).
- [ ] Texte réécrit par Romain ; chiffres §2 identiques à ceux du dépôt `https://github.com/bahira/xeno-2765`, `bench_repro.ps1` / `bench_repro.sh` relancés la veille du dépôt (code retour 0, `0 misses`).
- [ ] `docs/sponsor_landing.html` en ligne + `.github/FUNDING.yml` actif (preuve de traction / modèle économique).
- [ ] Annexes : CV, 5–8 papiers clés, captures de benchmark, LOI/lettres de soutien.
- [ ] Budget cohérent avec le planning (jalons Go/No-Go).
- [ ] Aucune dépense engagée avant dépôt.
- [ ] Dépôt avant **28/01/2027 12h00** (pas le jour même).
