### E5 : reproduction de la Table 7 (25 sous-échantillons, G = 2, modèle choisi par l'ICL)

| Modèle | ARI article | ARI ce dépôt | taux d'erreur article | taux d'erreur ce dépôt | nb param. article | nb param. ce dépôt |
|---|---|---|---|---|---|---|
| LBM classique (article : « Traditional ») | 0.62 (0.14) | 0.826 (0.140) | 0.11 (0.044) | 0.047 (0.042) | 38.6 (5.9) | 39.4 (1.7) |
| parameter-wise, indépendant (article) | 0.80 (0.15) | 0.708 (0.199) | 0.056 (0.046) | 0.083 (0.059) | 44.4 (5.5) | 43.6 (3.5) |

### Tailles choisies et structure (E5 et E6 d)

| Famille | tailles choisies (nb de sous-échantillons) | au bord de la grille (8) | combinaisons occupées | ICL − ICL indépendant | ARI lignes | taux d'erreur | meilleur ICL des 3 |
|---|---|---|---|---|---|---|---|
| LBM classique (article : « Traditional ») | L = 8 : 22 ; L = 7 : 3 | 22 / 25 | 7.9 (0.33) | -32883.7 (11655.5) | 0.826 (0.140) | 0.047 (0.042) | 0 / 25 |
| parameter-wise, indépendant (article) | (8, 8) : 9 ; (7, 8) : 5 ; (8, 7) : 4 ; (6, 8) : 2 ; (5, 8) : 1 ; (5, 7) : 1 ; (7, 7) : 1 ; (8, 5) : 1 ; (6, 7) : 1 | 22 / 25 | 23.2 (2.5) | 0 (0) | 0.708 (0.199) | 0.083 (0.059) | 0 / 25 |
| parameter-wise, loi jointe (E6 d) | (8, 8) : 8 ; (7, 8) : 5 ; (8, 7) : 3 ; (6, 8) : 2 ; (5, 8) : 2 ; (6, 7) : 2 ; (5, 7) : 1 ; (7, 7) : 1 ; (8, 5) : 1 | 21 / 25 | 21.8 (3.4) | 862.7 (754.9) | 0.697 (0.191) | 0.086 (0.057) | 25 / 25 |

**Piège des cases vides (loi jointe).** Sans la chaîne partie de la solution du modèle de l'article, le meilleur ICL du modèle joint est inférieur de 9339.2 (8206.8) à celui du modèle de l'article (en dessous sur 22 / 25 sous-échantillons). Cette chaîne l'emporte sur les 5 autres pour 27.0 (2.8) des 36 tailles de la grille.


Moyenne (écart-type) sur les sous-échantillons. Tailles (Lμ, LΣ) pour les modèles parameter-wise, L pour le LBM ; grille 3 à 8 comme dans l'article. « au bord de la grille » : l'ICL choisit la plus grande valeur permise pour au moins une des tailles. « combinaisons occupées » : nombre de couples (wμ, wΣ) distincts dans la partition finale (L pour le LBM).
