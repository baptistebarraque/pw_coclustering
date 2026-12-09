### Tailles choisies par l'ICL-BIC, Simulation 3 (vraies tailles G = Lμ = LΣ = 3)

Nombre de jeux où chaque valeur est choisie, recherche exhaustive sur (G, Lμ, LΣ) ∈ {2, 3, 4}³ (27 modèles par jeu).

| | Article : 2 / 3 / 4 (50 jeux) | Ce dépôt : 2 / 3 / 4 (10 jeux) |
|---|---|---|
| G | 0 / 49 / 1 | 0 / 10 / 0 |
| Lμ | 0 / 48 / 2 | 0 / 10 / 0 |
| LΣ | 0 / 48 / 2 | 0 / 10 / 0 |

Modèle exact (3, 3, 3) choisi : **10 / 10** jeux. Modèles choisis : (3, 3, 3) : 10.

| | moyenne (écart-type) |
|---|---|
| ARI lignes, modèle choisi | 1.000 (0.000) |
| ARI colonnes (μ), modèle choisi | 1.000 (0.000) |
| ARI colonnes (Σ), modèle choisi | 1.000 (0.000) |
| écart d'ICL entre le 1er et le 2e modèle | 23.4 (1.6) |
| temps d'une recherche exhaustive (27 modèles × 5 chaînes, s, un cœur) | 901.7 (43.5) |
| temps d'un modèle (5 chaînes, s) | 33.4 (4.4) |

Deuxième modèle le plus fréquent : (3, 4, 3) : 7 ; (3, 3, 4) : 3.

Article : 50 jeux ; ici version réduite à 10 jeux (PLAN.md), même plan de simulation, même étape M (`m_rule="paper"`), 20 + 100 + 20 itérations, 5 chaînes par modèle (première initialisée par k-means). L'article ne donne ni le nombre de départs ni les temps de calcul.
