### Tailles choisies par l'ICL dans chaque famille (20 jeux, scénario (a) difficile)

| Famille | grille | tailles choisies (nb de jeux) | vraies tailles choisies |
|---|---|---|---|
| indépendant (article) | (G, Lμ, LΣ) ∈ {2, 3, 4}³ | (3, 2, 3) : 17 ; (3, 3, 3) : 3 | 3 / 20 (3, 3, 3) |
| joint | (G, Lμ, LΣ) ∈ {2, 3, 4}³ | (3, 3, 3) : 20 | 20 / 20 (3, 3, 3) |
| LBM classique | G ∈ {2, 3, 4}, L ∈ {2, 3, 4, 5, 6} | (G = 3, L = 4) : 20 | 20 / 20 (G = 3, L = 4) |

Tailles notées (G, Lμ, LΣ) ; vraie structure : G = 3, Lμ = LΣ = 3 avec 4 combinaisons occupées, soit un LBM à L = 4 groupes de colonnes.

### Modèle choisi dans chaque famille

| Famille | ICL − ICL joint choisi | nb param. | combinaisons occupées | ARI lignes | ARI μ | ARI Σ | ARI colonnes combinées |
|---|---|---|---|---|---|---|---|
| indépendant (article) | -111.1 (10.) | 20.6 (1.5) | 5.2 (1.0) | 0.998 (0.007) | 0.555 (0.061) | 0.938 (0.024) | 0.899 (0.043) |
| joint | 0 (0) | 28.0 (0) | 4.1 (0.31) | 0.998 (0.007) | 0.949 (0.025) | 0.961 (0.018) | 0.954 (0.022) |
| LBM classique | -12.7 (2.1) | 29.0 (0) | 4.0 (0) | 0.998 (0.007) | 0.783 (0.020) | 0.751 (0.019) | 0.957 (0.021) |

Meilleur ICL toutes familles confondues : indépendant (article) **0 / 20** ; joint **20 / 20** ; LBM classique **0 / 20**.

### Pour référence : chaque famille aux vraies tailles

Indépendant et joint en (3, 3, 3), LBM en (G = 3, L = 4). L'écart d'ICL est toujours mesuré par rapport au modèle joint *choisi* sur le même jeu.

| Famille | ICL − ICL joint choisi | nb param. | combinaisons occupées | ARI lignes | ARI μ | ARI Σ | ARI colonnes combinées |
|---|---|---|---|---|---|---|---|
| indépendant (article) | -120.1 (6.4) | 24.0 (0) | 6.8 (0.89) | 1.000 (0.000) | 0.667 (0.053) | 0.936 (0.026) | 0.821 (0.032) |
| joint | 0 (0) | 28.0 (0) | 4.1 (0.31) | 0.998 (0.007) | 0.949 (0.025) | 0.961 (0.018) | 0.954 (0.022) |
| LBM classique | -12.7 (2.1) | 29.0 (0) | 4.0 (0) | 0.998 (0.007) | 0.783 (0.020) | 0.751 (0.019) | 0.957 (0.021) |

Moyenne (écart-type) sur les jeux. « ARI colonnes combinées » : ARI entre la partition des colonnes par couple (wμ_j, wΣ_j) (ou w_j pour le LBM) et la vraie partition en 4 combinaisons ; c'est la seule partition des colonnes que les trois familles estiment toutes. « combinaisons occupées » : nombre de couples (wμ, wΣ) distincts dans la partition finale (L pour le LBM).
