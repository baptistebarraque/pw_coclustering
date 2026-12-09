# Données

Ce dossier n'est pas versionné (sauf ce fichier). Les données simulées sont régénérées par les
scripts à partir des graines ; les jeux réels sont téléchargés au premier lancement.

| Jeu | Source | Utilisé par |
|---|---|---|
| Fashion-MNIST (Xiao et al., 2017) | `sklearn.datasets.fetch_openml("Fashion-MNIST")`, mis en cache ici | E5, E6 |
| Jester, jeu 1 (Goldberg et al., 2001) | <https://goldberg.berkeley.edu/jester-data/> (fichier `jester-data-1.zip` ; le site eigentaste.berkeley.edu ne répond plus), utilisateurs ayant noté les 100 blagues (7200 × 100), mis en cache dans `jester/jester1.npz` | E9 |
