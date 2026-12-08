### Tailles choisies par l'ICL dans chaque famille (20 jeux, scénario (b), indépendance vraie (Sim. 1))

| Famille | grille | tailles choisies (nb de jeux) | vraies tailles choisies |
|---|---|---|---|
| indépendant (article) | (G, Lμ, LΣ) ∈ {2, 3, 4}³ | (3, 2, 3) : 20 | 20 / 20 (3, 2, 3) |
| joint | (G, Lμ, LΣ) ∈ {2, 3, 4}³ | (3, 2, 3) : 20 | 20 / 20 (3, 2, 3) |
| LBM classique | G ∈ {2, 3, 4}, L ∈ {2, 3, 4, 5, 6, 7, 8} | (G = 3, L = 6) : 20 | 20 / 20 (G = 3, L = 6) |

Tailles notées (G, Lμ, LΣ) ; vraie structure : G = 3, Lμ = 2, LΣ = 3, loi produit (les 6 combinaisons occupées), soit un LBM à L = 6 groupes de colonnes.

### Modèle choisi dans chaque famille

| Famille | ICL − ICL joint choisi | nb param. | combinaisons occupées | ARI lignes | ARI μ | ARI Σ | ARI colonnes combinées |
|---|---|---|---|---|---|---|---|
| indépendant (article) | 2.9 (1.6) | 20.0 (0) | 6.0 (0) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| joint | 0 (0) | 22.0 (0) | 6.0 (0) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| LBM classique | -111.3 (2.9) | 43.0 (0) | 6.0 (0) | 1.000 (0.000) | 0.330 (0.009) | 0.591 (0.014) | 1.000 (0.000) |

Meilleur ICL toutes familles confondues : indépendant (article) **18 / 20** ; joint **2 / 20** ; LBM classique **0 / 20**.

### Pour référence : chaque famille aux vraies tailles

Indépendant et joint en (3, 2, 3), LBM en (G = 3, L = 6). L'écart d'ICL est toujours mesuré par rapport au modèle joint *choisi* sur le même jeu.

| Famille | ICL − ICL joint choisi | nb param. | combinaisons occupées | ARI lignes | ARI μ | ARI Σ | ARI colonnes combinées |
|---|---|---|---|---|---|---|---|
| indépendant (article) | 2.9 (1.6) | 20.0 (0) | 6.0 (0) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| joint | 0 (0) | 22.0 (0) | 6.0 (0) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) | 1.000 (0.000) |
| LBM classique | -111.3 (2.9) | 43.0 (0) | 6.0 (0) | 1.000 (0.000) | 0.330 (0.009) | 0.591 (0.014) | 1.000 (0.000) |

Moyenne (écart-type) sur les jeux. « ARI colonnes combinées » : ARI entre la partition des colonnes par couple (wμ_j, wΣ_j) (ou w_j pour le LBM) et la vraie partition en combinaisons ; c'est la seule partition des colonnes que les trois familles estiment toutes. « combinaisons occupées » : nombre de couples (wμ, wΣ) distincts dans la partition finale (L pour le LBM).
