### E9 : Jester (7200 × 100), 5 répétitions de chaque ajustement

| Modèle | (G, Lμ, LΣ) | nb param. | ICL article | ICL ce dépôt (meilleure répétition) | ICL − ICL article (6, 6), même répétition | combinaisons occupées | temps (s) |
|---|---|---|---|---|---|---|---|
| LBM classique, L = 6 | (11, L = 6) | 147 | -2 029 196 | -2 044 846 | -1079.5 (319.5) | 6 | 42 |
| article, (6, 6) | (11, 6, 6) | 152 | -2 027 419 | -2 043 857 | 0 | 17 | 43 |
| article, (5, 3), G = 12 | (12, 5, 3) | 113 | -2 027 378 | -2 044 388 | -500.0 (400.7) | 11 | 38 |
| loi jointe, (6, 6) | (11, 6, 6) | 177 | — | -2 043 751 | 140.4 (77.5) | 17 | 41 |
| loi jointe, (5, 3), G = 12 | (12, 5, 3) | 121 | — | -2 044 189 | -333.6 (506.5) | 11 | 40 |
| LBM classique, L = K | (11, L = 17) ; K = 17, 20 | 400 | — | -2 041 713 | 2225.0 (435.7) | 17 | 37 |

Moyenne (écart-type) sur les répétitions pour l'écart d'ICL ; ICL, nombre de paramètres et combinaisons occupées de la meilleure répétition. « combinaisons occupées » : couples (wμ, wΣ) distincts dans la partition finale (L pour le LBM). Article : 17 combinaisons pour (11, 6, 6), 11 pour (12, 5, 3).

**Départs du modèle joint.** Sans la chaîne partie de la solution du modèle de l'article, ICL − ICL du modèle de l'article :
- loi jointe, (6, 6) : -642.4 (375.7) ; la chaîne partie du modèle de l'article l'emporte sur 5 / 5 répétitions.
- loi jointe, (5, 3), G = 12 : -889.0 (520.4) ; la chaîne partie du modèle de l'article l'emporte sur 5 / 5 répétitions.

### Dépendance entre wμ et wΣ (meilleure répétition)

| Partition des colonnes | combinaisons occupées | sous indépendance (permutation, IC 95 %) | p | information mutuelle (nats) | sous indépendance | p | seuil ICL (Lμ−1)(LΣ−1) log p / 2p |
|---|---|---|---|---|---|---|---|
| article, (6, 6) | 17 | 27.8 [25 ; 30] | 0.0005 | 0.694 | 0.139 | 0.0005 | 0.576 |
| loi jointe, (6, 6) | 17 | 27.8 [25 ; 30] | 0.0005 | 0.694 | 0.139 | 0.0005 | 0.576 |
| article, (5, 3), G = 12 | 11 | 14.7 [14 ; 15] | 0.0005 | 0.449 | 0.043 | 0.0005 | 0.184 |
| loi jointe, (5, 3), G = 12 | 11 | 14.7 [14 ; 15] | 0.0005 | 0.449 | 0.043 | 0.0005 | 0.184 |

Permutation : wΣ est permuté entre les colonnes (2000 tirages), ce qui garde les tailles des groupes et casse l'association. L'information mutuelle est celle de la table de contingence (wμ, wΣ) / p de la partition finale. Seuil : gain de log-vraisemblance complétée ≈ p · I contre pénalité supplémentaire (Lμ−1)(LΣ−1)/2 · log p (voir E6 e).

### Accord entre les partitions (ARI, meilleure répétition)

| Comparaison | lignes z | colonnes |
|---|---|---|
| LBM L = 6 / article (6, 6) | 0.833 | wμ : 0.809 ; wΣ : 0.293 |
| loi jointe (6, 6) / article (6, 6) | 0.867 | wμ : 1.000 ; wΣ : 1.000 ; combinées : 1.000 |
| LBM L = K / article (6, 6) | 0.728 | w / combinées : 0.590 |
| article (5, 3) / article (6, 6) | 0.518 | wμ : 0.764 ; wΣ : 0.629 |
