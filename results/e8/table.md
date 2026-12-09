### Sensibilité au départ, Simulation 2 (10 jeux, chaînes uniques de 20 + 100 + 20 itérations)

| Départ | chaînes | au meilleur maximum | écart de log-vrais. (si raté) | ARI départ lignes | ARI départ μ | ARI départ Σ | ARI final lignes | ARI final μ | ARI final Σ | tirages rejetés (groupe vide) |
|---|---|---|---|---|---|---|---|---|---|---|
| aléatoire | 300 | 252 / 300 (84 %) | médiane 1828, max 4678 | -0.000 | -0.000 | 0.000 | 0.939 | 0.936 | 0.936 | 98.6 (336.1) |
| k-means, profils intra-groupe | 100 | 92 / 100 (92 %) | médiane 7036, max 7069 | 0.815 | 0.735 | 0.651 | 0.965 | 0.994 | 0.902 | 0.27 (1.4) |
| k-means, variance brute | 100 | 95 / 100 (95 %) | médiane 5101, max 7164 | 0.877 | 0.819 | 0.029 | 0.990 | 0.993 | 0.936 | 0.13 (1.3) |

« au meilleur maximum » : log-vraisemblance complétée finale à moins de 10 de la meilleure chaîne du même jeu (toutes catégories confondues). ARI : moyennes sur les chaînes. Tirages rejetés : moyenne (écart-type) par chaîne.

Part des chaînes au meilleur maximum, par jeu :

| jeu | aléatoire | k-means, profils intra-groupe | k-means, variance brute |
|---|---|---|---|
| 0 | 0.83 | 0.90 | 0.90 |
| 1 | 0.87 | 1.00 | 0.90 |
| 2 | 0.93 | 0.90 | 0.90 |
| 3 | 0.93 | 0.90 | 1.00 |
| 4 | 0.70 | 0.90 | 1.00 |
| 5 | 0.80 | 1.00 | 1.00 |
| 6 | 0.90 | 0.90 | 1.00 |
| 7 | 0.93 | 0.80 | 0.90 |
| 8 | 0.73 | 1.00 | 0.90 |
| 9 | 0.77 | 0.90 | 1.00 |

Départs k-means selon la qualité de la partition des lignes de départ :

| ARI lignes au départ | chaînes | au meilleur maximum |
|---|---|---|
| ≤ 0,5 (deux groupes fusionnés) | 17 | 4 / 17 |
| > 0,5 | 183 | 183 / 183 |

Chaînes figées par le garde-fou (au moins 1000 tirages rejetés sur ≈ 1320 possibles : les étiquettes ne bougent presque plus) : aléatoire 21 / 300 ; k-means, profils intra-groupe 0 / 100 ; k-means, variance brute 0 / 100 ; dont 0 au meilleur maximum.

Plus petit écart d'une chaîne ratée : 83 ; plus grand écart d'une chaîne réussie : 3.2.

Jeux où les trois types de départ atteignent le meilleur maximum : 10 / 10 (les chaînes réussies sont à égalité, au bruit de Monte-Carlo près).

Temps moyen d'une chaîne (s, processus parallèles) : aléatoire 0.68 ; k-means, profils intra-groupe 0.81 ; k-means, variance brute 0.63.
