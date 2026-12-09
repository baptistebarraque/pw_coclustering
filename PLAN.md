# Plan du code et des expériences — Parameter-wise co-clustering

Ce document dit **quoi coder, dans quel ordre, et quelles figures/tableaux en sortir** pour la soutenance.
Les squelettes du dépôt suivent ce plan : les utilitaires sont écrits (simulation, critères, ARI,
alignement des étiquettes), le cœur de l'algorithme (`sem_gibbs.py`) est laissé en `TODO`
avec les formules vectorisées en docstring, pour que tu l'écrives toi-même et puisses l'expliquer.

---

## 0. Ce que le code doit prouver (lien avec la grille d'évaluation)

| Attendu de la consigne | Ce qui y répond dans le dépôt |
|---|---|
| Lister les implémentations existantes | Aucun code des auteurs ; `blockcluster` (R) fait le LBM classique, pas le parameter-wise → README, section « Implémentations » |
| Reproduire les résultats | E1 (Sim. 1), E2 (Sim. 2), E3 (Sim. 3 réduite), E5 (Fashion-MNIST, protocole complet) |
| Proposer sa propre implémentation | `pwcoclust` : SEM-Gibbs en numpy, modes `independent`, `joint`, `tied` (= LBM classique) |
| Suites / extensions | E6 (loi jointe face au modèle de l'article : (a, b) à tailles connues, (c) sélection des tailles et de la structure, (d) Fashion-MNIST, (e) dépendance progressive), E9 (Jester) |
| Avis critique | E1 bis (étape M), E8 (sensibilité à l'initialisation), LBM vs PW dans E5 et E6 (c), temps de calcul partout |

Principe : **un seul code de SEM-Gibbs** avec trois modes. Le mode `tied` (w^μ = w^Σ) donne le LBM
gaussien classique : c'est ta validation interne (à défaut de `blockcluster`) et ton comparateur.

---

## 1. Architecture

```
parameter-wise-coclustering/
├── README.md               # commande → résultat (tableau), installation, implémentations existantes
├── PLAN.md                 # ce fichier
├── requirements.txt
├── src/pwcoclust/
│   ├── __init__.py
│   ├── simulate.py         # ÉCRIT : tirage de (x, z, wμ, wΣ) en mode indépendant ou joint
│   ├── utils.py            # ÉCRIT : one-hot, tirage catégoriel vectorisé, log-sum-exp, Hungarian
│   ├── criteria.py         # ÉCRIT : ARI, MCR, erreurs Δ, nb de paramètres, ICL-BIC
│   ├── init.py             # ÉCRIT : initialisations (k-means lignes / moyennes / log-variances de colonnes)
│   ├── sem_gibbs.py        # À ÉCRIRE : SE-step (3 tirages), M-step, boucle, estimation finale
│   └── selection.py        # À ÉCRIRE (court) : recherche exhaustive et gloutonne sur (G, Lμ, LΣ)
├── experiments/            # un script = un résultat ; écrit dans results/ et figures/
│   ├── e1_sim1.py  e2_sim2.py  e3_sim3_selection.py
│   ├── e5_fashion_mnist.py  e6_joint_vs_independent.py  e8_init_sensitivity.py
│   └── common.py           # paramètres des simulations de l'article, sauvegarde JSON/CSV
├── tests/test_core.py      # tests rapides (formes, M-step exact, cohérence mode tied)
├── data/  (non versionné)  results/  figures/  notebooks/
```

API unique (pour que tous les scripts se ressemblent) :

```python
fit = SEMGibbs(G=3, Lmu=2, Lsig=3, mode="independent", n_burn=20, n_iter=100, n_final=20,
               n_init=5, seed=0).fit(x)
fit.z, fit.wmu, fit.wsig          # partitions finales (vote majoritaire)
fit.theta                          # dict: pi, rho_mu, rho_sig (ou rho_joint), mu (G×Lμ), sig2 (G×LΣ)
fit.trace                          # liste des θ par itération (pour les figures de convergence)
fit.icl, fit.n_params, fit.time
```

---

## 2. Algorithmes : ce qu'il faut coder

### 2.1 SEM-Gibbs (cœur, priorité 1)

Notations code : `x` (n×p), `z` (n,) entiers, `wmu` (p,), `wsig` (p,), `mu` (G×Lμ), `sig2` (G×LΣ).
Matrices « dépliées » : `M = mu[:, wmu]` (G×p) et `S = sig2[:, wsig]` (G×p).

**Tirage de z | wμ, wΣ** (n×G), une ligne à la fois mais vectorisé :

log t_ig = log π_g − ½ Σ_j log S_gj − ½ [ (x²)(1/S)ᵀ − 2 x (M/S)ᵀ + Σ_j M²_gj/S_gj ]_ig

**Statistiques exhaustives par groupe de lignes** (recalculées après le tirage de z) :
n_g, s1_gj = Σ_{i∈g} x_ij, s2_gj = Σ_{i∈g} x²_ij.

**Tirage de wμ | z, wΣ** (p×Lμ) :

log u_jl = log ρμ_l − ½ Σ_g ( s2_gj − 2 μ_gl s1_gj + n_g μ²_gl ) / S_gj

(le terme en s2 ne dépend pas de l, on peut l'omettre).

**Tirage de wΣ | z, wμ** (p×LΣ), avec R_gj = s2_gj − 2 M_gj s1_gj + n_g M²_gj :

log v_jm = log ρΣ_m − ½ Σ_g [ n_g log σ²_gm + R_gj / σ²_gm ]

**Mode joint** : tirer le **couple** (wμ_j, wΣ_j) d'un seul coup parmi les Lμ·LΣ combinaisons
(`logp_wpair`, `col_sampler="pair"`, défaut en mode joint). Raison (fil théorie) : si ρ a des cases nulles,
le tirage alterné wμ_j | wΣ_j puis wΣ_j | wμ_j ne peut pas passer d'une combinaison occupée à une autre qui
diffère sur les deux coordonnées, et la chaîne reste bloquée. Le tirage alterné reste disponible
(`col_sampler="alternate"`) pour le comparer en E6 (taux de changement de combinaison, ICL final).
Le tirage par couple est aussi valide en mode indépendant (Gibbs par blocs).
**Mode tied** (LBM) : une seule partition w, log u_jl = log ρ_l + somme des deux termes (moyenne et variance).

**M-step** (Z, Wμ, WΣ one-hot) :
- π = Z.mean(0), ρμ = Wμ.mean(0), ρΣ = WΣ.mean(0) ; joint : ρ = Wμᵀ WΣ / p
- article (`m_rule="paper"`) : μ = (Zᵀ x Wμ) / (n_g ⊗ dμ_l), moyenne simple du super-bloc
- σ² = (Zᵀ (x − μ[z][:, wmu])² WΣ) / (n_g ⊗ dΣ_m)

**Correction de l'étape M (remarque du fil théorie, `m_rule="ecm"`, défaut).** Dans un super-bloc (g, lμ),
les colonnes ont des variances σ²_{g,wΣ_j} différentes, donc le vrai maximiseur en μ est une moyenne
**pondérée par 1/σ²** : μ = ((s1/S) Wμ) / ((n_g/S) Wμ) avec S = σ²[:, wΣ]. Comme μ dépend de σ² et σ² de μ,
on fait un ECM : quelques cycles {μ | σ² ; σ² | μ}, chacun augmentant la vraisemblance complétée.
Vérifié numériquement sur Sim. 1 avec les vraies partitions : un cycle suffit, la log-vraisemblance
complétée gagne ≈ 0,9 et μ bouge de ≈ 0,01. L'effet est donc petit quand les groupes sont bien séparés,
mais l'étape M de l'article n'est pas un vrai M-step : c'est un point critique de plus (et en mode tied/LBM
les deux règles coïncident). À montrer en **E1 bis** : Δμ et log-vraisemblance complétée, `paper` vs `ecm`,
sur Sim. 1 et 2, et sur un scénario où les variances d'un même groupe de lignes sont très contrastées.

**Garde-fous** (points critiques 2 et 5) : plancher sur σ² (ex. 1e-6 × var(x)) ; si un groupe se vide,
on relance l'itération depuis l'état précédent ou on réinitialise ce groupe (consigne + compteur dans `fit.n_empty`).

**Estimation finale** : moyenne des θ après chauffe **après alignement des étiquettes**
(Hungarian sur μ pour les lignes et colonnes-moyennes, sur σ² pour colonnes-variances, par rapport à
l'état de fin de chauffe). C'est ta réponse au point critique 3 : l'article moyenne sans le dire.
Puis 20 SE-steps à θ fixé, vote majoritaire.

**Initialisation** (point critique 2, l'article ne la décrit pas) : `n_init` départs : le premier =
k-means sur les lignes → z, puis à z fixé k-means sur les profils de moyennes intra-groupe des colonnes → wμ
et sur leurs profils de log-variances intra-groupe → wΣ ; les autres = aléatoires. (La variance brute des
colonnes donne un mauvais wΣ de départ, mais E8 montre que la chaîne le corrige en quelques itérations : seul le départ des lignes compte.) On garde le départ de plus grande log-vraisemblance complétée.

### 2.2 ICL-BIC et sélection (priorité 2)

ICL = log p(x, ẑ, ŵμ, ŵΣ; θ̂) − (G−1)/2 log n − (Lμ+LΣ−2)/2 log p − G(Lμ+LΣ)/2 log(np)
(joint : remplacer (Lμ+LΣ−2) par (LμLΣ−1) ; tied : (L−1) et G·2L… voir `criteria.py`).

`selection.py` : `exhaustive(x, G, Lμ, LΣ, mode)` (fait) renvoie la table (G, Lμ, LΣ, ICL, n_params,
temps), parallélisée avec joblib ; `starts=` ajoute des chaînes parties de partitions données (fait,
indispensable au mode `joint` sur Fashion-MNIST, voir E6 (d)). `greedy` (Sim. 4) : pas fait, seulement
si E3 le demande.

### 2.3 VEM : abandonné

Le VEM (ancienne E7) n'est pas traité : le temps restant va à l'étude de la loi jointe (E6 c, d, e et E9).

---

## 3. Expériences

**Temps de calcul (mesuré)** : j'ai vérifié les formules vectorisées de `sem_gibbs.py` avec une implémentation
brouillon (non fournie, pour que tu écrives la tienne). Une chaîne de 140 itérations prend **≈ 0,2 s** sur
Sim. 1 comme sur Sim. 2 (CPU d'un conteneur standard), et retrouve les partitions (Sim. 2, 3 jeux :
ARI_r = 1, ARI_cμ ≈ 0,99, ARI_cΣ ≈ 0,91–0,98, proche des 0,98 / 0,96 de l'article).
Conséquence : **pas besoin de réduire** Sim. 1, 2 et même Sim. 3 (27 modèles × 50 jeux, n=2000, p=500 :
de l'ordre de 30–60 min avec joblib). Seuls Fashion-MNIST (grille 6×6) et Jester restent à réduire si besoin.

**Simulation à tailles exactes** : les Δρ ≈ 1e-15 de l'article (Tables 1 et 3) ne sont possibles que si les
proportions empiriques des données simulées égalent exactement les vraies, donc les auteurs fixent les
tailles de groupes au lieu de les tirer. `simulate(..., exact_sizes=True)` fait de même (défaut) ;
`exact_sizes=False` donne le vrai tirage multinomial. Petit point critique à mentionner : avec un vrai
tirage, Δρ est de l'ordre de 0,05–0,1 et ne dit rien de l'algorithme.

| # | Expérience | Réglages | Sorties | Prio |
|---|---|---|---|---|
| **E1** | Reproduction Sim. 1 | n=1000, p=100, G=3, Lμ=2, LΣ=3, 50 jeux, 20+100+20 it. | **T1** : Δμ, ΔΣ, Δπ, Δρ (moy. ± é.-t.) vs article ; **T2** : ARI_r, ARI_cμ, ARI_cΣ vs article ; **F1** : traces de θ (5 panneaux, comme Fig. 1) ; **F2** : heatmap réordonnée (données brutes / blocs moyennes / blocs variances / combiné) | 1 |
| **E1 bis** | Étape M de l'article vs ECM | Sim. 1, Sim. 2 et un scénario à variances très contrastées, `m_rule` ∈ {paper, ecm} | Δμ, ARI, log-vraisemblance complétée finale | 2 |
| **E2** | Reproduction Sim. 2 | n=200, p=500, G=3, Lμ=3, LΣ=2, 50 jeux | **T3**, **T4** comme E1 | 1 |
| **E3** | Sélection (Sim. 3) + glouton (Sim. 4) | n=2000, p=500, 50 jeux (10 si pressé), grille {2,3,4}³ ; Sim. 4 : 25 jeux, glouton jusqu'à 5 | **T5** : fréquences de (G, Lμ, LΣ) choisis ; + glouton sur les mêmes jeux (compare fréquences et temps). Résultat (10 jeux, sans glouton) : (3, 3, 3) choisi 10/10, ARI = 1 ; 2e modèle (3, 4, 3) ou (3, 3, 4) à ≈ 23 d'ICL = une pénalité (le groupe en trop ne gagne rien en vraisemblance) ; 15 min CPU par jeu | fait (réduit) |
| **E4** | PW vs LBM classique (critique 8) | données de Sim. 1 et 2 ; LBM `tied` avec L ∈ {2..6}, PW au vrai (G, Lμ, LΣ) | **F3** : ARI lignes et ICL des deux modèles ; nb de paramètres ; temps. En grande partie couvert par E6 (c) et E5, qui comparent déjà au LBM | abandonné (pas de script) |
| **E5** | Fashion-MNIST (fait) | protocole complet de l'article : t-shirt vs sandale, 500+500, 25 tirages, G=2, grille 3..8, pixels /255 ; ≈ 65 min avec E6 (d) | **T7** : ARI, MCR, nb paramètres (PW vs LBM) ; **F4** : image 28×28 des groupes de colonnes ; nb de combinaisons occupées. Résultat : ordre de l'article inversé (LBM 0,83 > PW 0,71), ICL au bord de la grille | fait |
| **E6 (a, b)** | **Loi jointe vs indépendance, tailles connues** (extension) | (G, Lμ, LΣ) fixés aux vraies valeurs ; (a) données simulées avec ρ jointe creuse (Lμ=LΣ=3, 4 combinaisons sur 9 occupées), joint `pair` vs joint `alternate` vs indépendant ; (b) données de Sim. 1 (indépendance vraie) | **T8** : ICL indep. vs joint, ARI, nb paramètres ; **F5** : matrice ρ̂ estimée (heatmap Lμ×LΣ) vs vraie | fait |
| **E6 (c)** | **Sélection des tailles et de la structure** (extension) | scénario (a) difficile ; grille de tailles par ICL pour indépendant, joint et LBM `tied` (L = 4 représente exactement les 4 combinaisons occupées) ; contrôle sur le scénario (b) | modèle et tailles choisis (fréquences), ARI, ICL | fait |
| **E6 (d)** | **Loi jointe sur Fashion-MNIST** (extension) | données de E5 ; sélection de (Lμ, LΣ) et de la structure par ICL, sans vrai modèle | ICL indep. vs joint, ARI lignes vs classes, ρ̂ estimée (fond : moyenne et variance faibles → loi jointe creuse attendue). Résultat : joint préféré 25/25, ρ̂ creuse, lignes inchangées ; piège des cases vides (départ depuis le modèle de l'article nécessaire) | fait |
| **E6 (e)** | **Intensité de la dépendance** (extension) | scénario (a), ρ_t = (1−t) ρμ⊗ρΣ + t ρ_creuse, 10 niveaux × 20 jeux, tailles vraies | ICL joint − ICL indep. et ARI selon l'information mutuelle ; seuil prévu I > 2 log p / p | fait |
| **E8** | Sensibilité à l'initialisation (critique 2) | Sim. 2, 10 jeux de E2 ; par jeu 30 départs aléatoires, 10 k-means (profils), 10 k-means (variance brute) | **F7** (`e8_init`) : distribution de la log-vraisemblance complétée finale et des ARI ; nb de groupes vidés. Résultat : 5–16 % des chaînes ratent ; pour k-means l'échec vient des lignes (deux groupes fusionnés), pas du départ de wΣ ; 7 % des chaînes aléatoires figées par le garde-fou des groupes vides | fait |
| **E9** | **Jester** (extension) | LBM L=6, PW (11,6,6) et (12,5,3), joint aux mêmes tailles, LBM L=K (K = combinaisons occupées) ; 5 répétitions ; aucune vérité | combinaisons occupées contre permutation, information mutuelle contre seuil E6 (e), ICL. Résultat : 17/36 occupées (27,8 attendues), I = 0,69 > 0,58, joint > article 5/5 (+140) ; LBM L=K meilleur ICL (+2 225) ; ICL ~16 000 sous l'article | fait |

### Détails à ne pas rater

- **Erreurs Δ** : calculées **après alignement** des groupes estimés sur les vrais (Hungarian sur la
  table de contingence de z puis de wμ, wΣ). Sinon Δμ n'a pas de sens. Note : les écarts-types de
  l'article (0,70 pour une moyenne de 0,14) trahissent quelques jeux ratés (maxima locaux / label switching) :
  à commenter si tu observes la même chose.
- **Graines** : `seed = 1000 * id_expérience + id_jeu`. Chaque script écrit un CSV par jeu dans `results/eX/`, puis un
  script d'agrégation fait le tableau ; un crash au jeu 37 ne fait pas perdre les 36 premiers.
- **Temps de calcul** : toujours enregistré (critique 8 : l'article n'en donne aucun).
- **Fashion-MNIST** : `sklearn.datasets.fetch_openml("Fashion-MNIST", parser="liac-arff")` (le parseur pandas
  échoue), classes 0 = t-shirt, 5 = sandale. Choix fait : pixels divisés par 255 (l'article ne dit rien), bruit
  N(0, 0,01²) sur les zéros comme l'article. Non fait (si le temps) : ce qui se passe **sans** bruit (lien avec la
  dégénérescence, revue §4.4).
- **Jester** : jeu 1 de Goldberg (Berkeley). Les 7200 utilisateurs de l'article sont ceux du fichier 1 (`jester-data-1.xls`)
  qui ont noté les 100 blagues (vérifié : 7200 exactement ; le fichier 2 en a 6 916 autres).

---

## 4. Figures et tableaux pour les slides (cible)

| Slide (plan A) | Contenu issu du code |
|---|---|
| 8. Reproduction | T1+T2 fusionnés (article vs moi), F2 heatmap Sim. 1 |
| 8 bis (annexe) | F1 traces, T3/T4 Sim. 2, T5 sélection |
| 9. Critique | T7 (E5 : ordre de l'article inversé, ICL au bord de la grille, ICL peu corrélé à l'ARI), F7 (initialisation), temps de calcul |
| 10–11. Loi jointe | F5 matrice ρ̂ (`e6_rho`), T8 ICL indep. vs joint, sélection E6 (c) (`e6c_selection`), seuil E6 (e) (`e6e_dependence`) |
| 12. Loi jointe sur données réelles | `e6d_rho` (ρ̂ creuse contre produit des marges), piège des cases vides |
| 12 bis. Jester | `e9_rho` (17/36 combinaisons, ρ̂ jointe), `e9_jokes`, LBM L=K meilleur ICL |
| Poster | F2 + F4 (`e5_column_clusters`) + F5 / `e6d_rho` : les visuels les plus lisibles |

Style : une palette pour les groupes, même ordre de groupes partout, police ≥ 14 pt, export PDF vectoriel.

---

## 5. Ordre de travail (calé sur le calendrier)

**Dim. 6 (soir)** — installer l'environnement, lancer `pytest tests/` (les tests des utilitaires passent, ceux du SEM échouent),
lire `sem_gibbs.py`.

**Lun. 7** — `sem_gibbs.py` :
1. `m_step` + test « données simulées avec les vraies partitions → θ̂ ≈ θ » ;
2. `sample_z`, `sample_wmu`, `sample_wsig` + test « vérifier une ligne contre une boucle naïve en Python » ;
3. boucle + alignement + vote ; E1 sur 3 jeux, puis les 50 en tâche de fond ;
4. E2 en tâche de fond.

**Mar. 8** — mode `joint` avec `logp_wpair` (≈ 25 lignes de plus), `m_rule="ecm"` si pas fait lundi, `selection.py`, E6(a,b), E5 réduit, E3 réduit en fond.

**Mar. 8 – Mer. 9 (fait)** — E6 (c) et son contrôle, E6 (e), E5 complet et E6 (d) ; README à jour.

**Mer. 9 (reste)** — E3 réduit (10 jeux, sans glouton) : fait ; E8 : fait ; slides en parallèle.

**Jeu. 10** — README (commande → résultat), push git, figures intégrées aux slides.

Règle d'or : si une étape bloque plus d'1 h, on coupe dans l'ordre E9 → E4 → E8 → E3. (E4 coupé : couvert par E5 et E6 (c), squelette supprimé ; idem pour le squelette VEM / E7.)
Vu les temps de calcul, le goulot sera ton temps d'écriture, pas la machine : E1+E2 complets dès lundi soir sont réalistes.

---

## 6. Tests minimaux (dans `tests/test_core.py`)

1. `m_step` avec les vraies partitions sur gros n, p retrouve θ à 0,05 près.
2. Les log-probabilités vectorisées de `sample_z` / `sample_wmu` / `sample_wsig` égalent une boucle naïve (n, p petits).
3. Mode `tied` avec Lμ = LΣ et wμ = wΣ : la log-vraisemblance complétée égale celle du LBM écrite à la main.
4. `n_params` : 47 pour LBM (G=4, L=5) et 31 pour PW (G=4, Lμ=LΣ=3) (exemple du contexte).
5. Mode joint avec ρ = ρμ ⊗ ρΣ : mêmes probabilités que le mode indépendant.
6. `logp_wpair` égale une boucle naïve sur les couples (l, m).
7. L'étape M `ecm` donne une log-vraisemblance complétée ≥ celle de l'étape `paper`.
