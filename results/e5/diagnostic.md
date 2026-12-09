### E5, diagnostic : l'ICL préfère-t-il la partition en classes ?

| échelle | sous-éch. | modèle | taille | choisie par l'ICL | ARI | ICL | ARI départ classes | ICL départ classes − ICL | sandales avec les t-shirts | intensité de ces sandales / des autres | meilleur ARI de la grille |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 | 15 | modèle de l'article | (8, 8) | oui | 0.355 | 393401 | 0.968 | -1648 | 202 | 0.172 / 0.112 | 0.976 |
| 0-1 | 15 | LBM classique | L = 8 | oui | 0.925 | 363303 | 0.933 | +2878 | 19 | 0.218 / 0.133 | 0.925 |
| 0-1 | 3 | modèle de l'article | (5, 8) | oui | 0.470 | 398373 | 0.968 | -91057 | 157 | 0.181 / 0.121 | 0.941 |
| 0-1 | 3 | modèle de l'article | (8, 8) | non | 0.899 | 362299 | 0.906 | +269 | 26 | 0.193 / 0.137 | 0.941 |
| 0-1 | 3 | LBM classique | L = 8 | oui | 0.803 | 341403 | 0.821 | +122 | 52 | 0.187 / 0.134 | 0.925 |
| 0-1 | 0 | modèle de l'article | (8, 8) | oui | 0.922 | 390584 | 0.953 | +475 | 20 | 0.198 / 0.133 | 0.956 |
| 0-1 | 0 | LBM classique | L = 8 | oui | 0.960 | 356651 | 0.956 | +266 | 10 | 0.184 / 0.135 | 0.960 |
| 255 | 15 | modèle de l'article | (8, 5) | oui | 0.544 | -3621931 | 0.593 | -52026 | 131 | 46.240 / 30.699 | 0.828 |
| 255 | 15 | modèle de l'article | (8, 8) | non | 0.705 | -3634082 | 0.705 | +4742 | 80 | 48.519 / 32.152 | 0.828 |
| 255 | 15 | LBM classique | L = 6 | oui | 0.501 | -3690157 | 0.666 | -102935 | 146 | 46.190 / 30.061 | 0.937 |
| 255 | 3 | modèle de l'article | (5, 8) | oui | 0.425 | -3535802 | 0.593 | -91713 | 174 | 46.310 / 29.971 | 0.774 |
| 255 | 3 | modèle de l'article | (8, 8) | non | 0.689 | -3827960 | 0.968 | -140076 | 0 | nan / 35.657 | 0.774 |
| 255 | 3 | LBM classique | L = 8 | oui | 0.593 | -3682559 | 0.556 | +43128 | 115 | 46.005 / 32.566 | 0.722 |
| 255 | 0 | modèle de l'article | (3, 5) | oui | 0.407 | -3642822 | 0.719 | -167537 | 181 | 45.203 / 28.620 | 0.854 |
| 255 | 0 | modèle de l'article | (8, 8) | non | 0.803 | -3775066 | 0.788 | +34533 | 52 | 47.875 / 33.085 | 0.854 |
| 255 | 0 | LBM classique | L = 8 | oui | 0.715 | -3751310 | 0.778 | -47781 | 77 | 45.092 / 32.717 | 0.729 |

« départ classes » : une chaîne partie des vraies classes (colonnes du fit de la grille), mêmes réglages. Un écart d'ICL négatif signifie que le critère préfère la partition retenue à la partition en classes. Intensité : moyenne des pixels de l'image (échelle de la ligne).
