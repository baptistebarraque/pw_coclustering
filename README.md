# Parameter-wise co-clustering : réimplémentation et revue critique

Réimplémentation en Python de

> M. P. B. Gallaugher, C. Biernacki, P. D. McNicholas (2023). *Parameter-wise co-clustering for
> high-dimensional data*. Computational Statistics 38(3), 1597–1619.
> [doi:10.1007/s00180-022-01289-2](https://doi.org/10.1007/s00180-022-01289-2) ·
> prépublication en accès libre : [arXiv:1808.08366](https://arxiv.org/abs/1808.08366)

Travail réalisé pour la lecture critique d'article du cours *Apprentissage non supervisé avancé*
(M2 Mathématiques et IA, Université Paris-Saclay, 2026–2027). Le dépôt contient une
implémentation du modèle et de son algorithme d'estimation (SEM-Gibbs), les scripts qui
reproduisent les expériences de l'article et ceux des extensions que nous proposons.

## Le modèle en bref

Le modèle des blocs latents (LBM) gaussien classique partitionne les lignes en $G$ groupes et les
colonnes en $L$ groupes, et suppose $x_{ij} \sim \mathcal N(\mu_{g\ell}, \sigma^2_{g\ell})$ dans
chaque bloc. Le modèle *parameter-wise* découple les colonnes en **deux partitions** : l'une
($w^\mu$, $L_\mu$ groupes) porte les moyennes, l'autre ($w^\Sigma$, $L_\Sigma$ groupes) les
variances :

$$
x_{ij} \mid z_i = g,\ w^\mu_j = \ell_\mu,\ w^\Sigma_j = \ell_\Sigma \ \sim\ \mathcal N\big(\mu_{g\ell_\mu},\ \sigma^2_{g\ell_\Sigma}\big),
\qquad z_i \sim \mathcal M(\pi),\ w^\mu_j \sim \mathcal M(\rho^\mu),\ w^\Sigma_j \sim \mathcal M(\rho^\Sigma).
$$

Les colonnes forment ainsi jusqu'à $L_\mu L_\Sigma$ groupes « combinés » pour seulement
$G - 1 + L_\mu - 1 + L_\Sigma - 1 + G(L_\mu + L_\Sigma)$ paramètres, nombre qui ne dépend pas
de la dimension $p$. L'estimation se fait par SEM-Gibbs (tirages alternés de $z$, $w^\mu$, $w^\Sigma$
puis étape M), la sélection de $(G, L_\mu, L_\Sigma)$ par ICL-BIC.

## Contenu

- **`pwcoclust`**, notre implémentation (numpy, entièrement vectorisée) : SEM-Gibbs en trois
  modes, `independent` (le modèle de l'article), `joint` (extension : loi jointe de
  $(w^\mu_j, w^\Sigma_j)$) et `tied` ($w^\mu = w^\Sigma$, c'est-à-dire le LBM gaussien classique,
  qui sert de référence) ; simulation, critères (ARI, taux d'erreur, ICL-BIC, erreurs
  d'estimation), figures.
- **`experiments/`** : un script par résultat. Chaque script écrit ses résultats dans `results/`
  et ses figures dans `figures/` (PDF vectoriel pour les slides, PNG pour ce README).
- **`tests/`** : formules vectorisées comparées à des boucles naïves, étape M, nombre de
  paramètres, comportement de bout en bout.
- **`PLAN.md`** : le plan de travail détaillé (expériences, priorités, points critiques).

## Installation

```bash
git clone https://github.com/baptistebarraque/pw_coclustering.git
cd pw_coclustering
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -e ".[dev]"
pytest                           # ~3 s
```

## Utilisation

```python
from pwcoclust import SEMGibbs, simulate, ari

# Données de la Simulation 1 de l'article
sim = simulate(n=1000, p=100,
               mu=[[1, -1], [2, -2], [3, -3]],
               sig2=[[1, 0.5, 0.75], [2, 1.75, 0.25], [1.5, 2.25, 2.5]],
               pi=[0.3, 0.3, 0.4], rho_mu=[0.4, 0.6], rho_sig=[0.3, 0.3, 0.4], seed=0)

fit = SEMGibbs(G=3, Lmu=2, Lsig=3, mode="independent", n_burn=20, n_iter=100, n_final=20,
               n_init=5, seed=0).fit(sim.x)

fit.z, fit.wmu, fit.wsig      # partitions finales (vote majoritaire sur les 20 dernières SE-étapes)
fit.theta                     # pi, rho_mu, rho_sig, mu (G x Lmu), sig2 (G x Lsig)
fit.trace                     # valeurs de theta et log-vraisemblance complétée à chaque itération
fit.icl, fit.n_params, fit.time
ari(sim.z, fit.z)
```

Le LBM classique s'obtient avec `SEMGibbs(G, L, L, mode="tied")`, la loi jointe avec
`mode="joint"`.

## Résultats

Réglages de l'article : 20 itérations de chauffe, 100 itérations moyennées, 20 SE-étapes finales,
étape M de l'article (`m_rule="paper"`). Nous lançons 5 chaînes par jeu (une initialisée par
k-means, quatre aléatoires) et gardons la meilleure. Moyenne (écart-type) sur 50 jeux simulés.

### Reproduction des résultats de l'article

#### E1 : Simulation 1 ($n = 1000$, $p = 100$, $G = 3$, $L_\mu = 2$, $L_\Sigma = 3$), Tables 1–2 de l'article

| | Article | Ce dépôt |
|---|---|---|
| Δμ | 0.14 (0.70) | 0.042 (0.014) |
| ΔΣ | 0.24 (0.75) | 0.14 (0.031) |
| Δπ | 0.012 (0.082) | 1.78e-15 (0) |
| Δρμ | 1.44e-15 (5.61e-16) | 1.78e-15 (0) |
| ΔρΣ | 1.33e-15 (4.59e-16) | 1.78e-15 (0) |
| ARI lignes | 0.99 (0.068) | 1.000 (0.000) |
| ARI colonnes (μ) | 1.00 (0) | 1.000 (0.000) |
| ARI colonnes (Σ) | 1.00 (0) | 1.000 (0.000) |

![Traces de SEM-Gibbs, Simulation 1](figures/e1_traces.png)

![Co-clustering estimé, Simulation 1](figures/e1_coclustering.png)

#### E2 : Simulation 2 ($n = 200$, $p = 500$, $G = 3$, $L_\mu = 3$, $L_\Sigma = 2$), Tables 3–4 de l'article

| | Article | Ce dépôt |
|---|---|---|
| Δμ | 0.15 (0.50) | 0.084 (0.023) |
| ΔΣ | 0.085 (0.046) | 0.081 (0.025) |
| Δπ | 1.29e-15 (3.91e-16) | 1.78e-15 (0) |
| Δρμ | 0.015 (0.088) | 0.0024 (0.0020) |
| ΔρΣ | 0.0079 (0.0054) | 0.0067 (0.0049) |
| ARI lignes | 1.00 (0) | 1.000 (0.000) |
| ARI colonnes (μ) | 0.98 (0.080) | 0.995 (0.006) |
| ARI colonnes (Σ) | 0.96 (0.018) | 0.957 (0.020) |

![Traces de SEM-Gibbs, Simulation 2](figures/e2_traces.png)

![Co-clustering estimé, Simulation 2](figures/e2_coclustering.png)

#### Ce que l'on retient de E1 et E2

- **Les résultats de l'article sont reproduits**, et les partitions sont même retrouvées sur
  tous les jeux. Dans l'article, les écarts-types de Δμ (0,70 pour une moyenne de 0,14 en
  Sim. 1) et des ARI (0,068 en lignes en Sim. 1, 0,080 pour $w^\mu$ en Sim. 2) trahissent
  quelques jeux ratés. Nous n'en avons aucun : la différence vient vraisemblablement de
  l'initialisation, que l'article ne décrit pas.
- **L'initialisation compte.** Sur les 200 chaînes parties d'une partition aléatoire, 6 (Sim. 1)
  et 22 (Sim. 2) finissent dans un maximum local, avec une log-vraisemblance complétée inférieure
  de 46 à 11 700 à celle de la meilleure chaîne. La chaîne initialisée par k-means n'est battue
  qu'une fois sur les 100 jeux. À approfondir dans E8.
- **Δπ et Δρ valent ≈ 10⁻¹⁵**, comme dans l'article : ce sont des erreurs d'arrondi, possibles
  seulement parce que les tailles des groupes simulés sont fixées (voir plus bas). Ces lignes des
  tables ne mesurent donc pas la qualité de l'algorithme.
- **Une chauffe de 20 itérations suffit largement** : partie d'une partition aléatoire, la chaîne
  se stabilise en 3 à 5 itérations (figures de traces).
- **Pas de changement d'étiquettes après la chauffe** sur les 100 jeux (`n_switches = 0`) :
  l'alignement que nous ajoutons avant de moyenner $\hat\theta$ est un garde-fou qui n'a pas servi
  ici.
- **Temps de calcul** (absent de l'article) : en séquentiel, une chaîne complète
  (20 + 100 + 20 itérations) prend 0,07 s en Sim. 1 et 0,35 s en Sim. 2, plus 0,13 à 0,18 s pour
  l'initialisation k-means (portable, Python 3.11, numpy 2.4). Les temps enregistrés dans
  `results/` (≈ 1 s par chaîne) ont été mesurés avec 11 processus en parallèle et sont gonflés
  par la concurrence entre processus.

Tableaux complets et résultats par jeu : `results/e1/`, `results/e2/`, `results/e1bis/`.

#### E3 : sélection par ICL-BIC, Simulation 3 ($n = 2000$, $p = 500$, $G = L_\mu = L_\Sigma = 3$), Table 5 de l'article

Recherche exhaustive sur $(G, L_\mu, L_\Sigma) \in \{2, 3, 4\}^3$ (27 modèles par jeu), modèle et
réglages de l'article (étape M `paper`, 20 + 100 + 20 itérations, 5 chaînes par modèle). Version
réduite : 10 jeux au lieu de 50 (`--n-datasets 50` complète sans refaire les 10 premiers).
Nombre de jeux où chaque valeur est choisie :

| | Article : 2 / 3 / 4 (50 jeux) | Ce dépôt : 2 / 3 / 4 (10 jeux) |
|---|---|---|
| $G$ | 0 / 49 / 1 | 0 / 10 / 0 |
| $L_\mu$ | 0 / 48 / 2 | 0 / 10 / 0 |
| $L_\Sigma$ | 0 / 48 / 2 | 0 / 10 / 0 |

![ICL des 27 modèles relativement au vrai modèle, Simulation 3](figures/e3_icl_gap.png)

- **Le vrai modèle (3, 3, 3) est choisi sur les 10 jeux**, avec des partitions exactes
  (ARI = 1 en lignes, en $w^\mu$ et en $w^\Sigma$). Le résultat de l'article est reproduit.
- **Les modèles sous-paramétrés sont hors jeu** : il leur manque au moins 10⁴ d'ICL. **Les
  modèles sur-paramétrés sont proches** : le deuxième est toujours (3, 4, 3) (7 jeux) ou
  (3, 3, 4) (3 jeux), à 23 ± 2 d'ICL seulement.
- **Cet écart, c'est la pénalité.** Un groupe de colonnes de plus coûte
  $\tfrac12 \log p + \tfrac{G}{2}\log(np) \approx 23{,}8$ et un groupe de lignes de plus
  $\tfrac12 \log n + \tfrac{L_\mu + L_\Sigma}{2}\log(np) \approx 45{,}2$. En moyenne, le groupe en
  trop ne fait pas gagner de vraisemblance complétée : −4 (± 12) pour (3, 4, 3), +1 (± 3) pour
  (4, 3, 3). Le choix repose donc entièrement sur la pénalité, avec une marge d'environ une
  pénalité face à un bruit de Monte-Carlo de l'ordre de 12. On s'attend alors à quelques erreurs
  vers le haut sur 50 jeux, et c'est exactement ce que montre la Table 5 de l'article
  ($G = 4$ une fois, $L_\mu = 4$ et $L_\Sigma = 4$ deux fois chacun), jamais vers le bas.
- **Temps de calcul** (absent de l'article) : 33 s par modèle (5 chaînes), soit 15 min de CPU
  pour une recherche exhaustive sur un jeu. Les 270 ajustements ont pris 16 min sur 11 processus.
  Avec 50 jeux, comme dans l'article, il faudrait 12,5 h de CPU, d'où l'intérêt de la recherche
  gloutonne (Sim. 4, non faite ici).

Tableau complet et ajustements par jeu : `results/e3/`.

#### E5 : Fashion-MNIST, reproduction de la Table 7

Protocole de l'article (section 5.1) : 500 t-shirts (classe 0) et 500 sandales (classe 5) tirés
au hasard parmi les images d'entraînement, soit une matrice $1000 \times 784$ ; un bruit
$\mathcal N(0, 0{,}01^2)$ sur chaque pixel nul ; $G = 2$ ; recherche exhaustive par ICL de 3 à 8
groupes de colonnes ; 25 sous-échantillons. L'article ne dit pas si les intensités sont remises à
l'échelle : nous les divisons par 255.

| Modèle choisi par l'ICL | ARI article | ARI ce dépôt | taux d'erreur article | taux d'erreur ce dépôt | nb param. article | nb param. ce dépôt |
|---|---|---|---|---|---|---|
| LBM classique (« Traditional ») | 0.62 (0.14) | 0.826 (0.140) | 0.11 (0.044) | 0.047 (0.042) | 38.6 (5.9) | 39.4 (1.7) |
| parameter-wise, indépendant (article) | 0.80 (0.15) | 0.708 (0.199) | 0.056 (0.046) | 0.083 (0.059) | 44.4 (5.5) | 43.6 (3.5) |

Moyenne (écart-type) sur les 25 sous-échantillons.

- **Nous ne retrouvons pas la conclusion de l'article.** L'article trouve le modèle
  parameter-wise meilleur que le LBM classique (ARI 0,80 contre 0,62). Chez nous, c'est
  l'inverse : 0,83 pour le LBM, 0,71 pour le modèle de l'article. Le LBM l'emporte sur 15
  sous-échantillons sur 25 et perd sur 9. Les nombres de paramètres, eux, concordent (39,4 contre
  38,6 et 43,6 contre 44,4) : les tailles choisies sont les mêmes.
- **L'ICL choisit presque toujours le bord de la grille** : 8 groupes de colonnes sur au moins
  une des tailles, pour 22 sous-échantillons sur 25 dans chaque famille. Les nombres de
  paramètres de la Table 7 indiquent la même chose chez les auteurs : pour le LBM,
  $38{,}6 \approx 5L$ donne $L \approx 7{,}7$. Avec 784 colonnes, la grille 3–8 est trop étroite,
  et c'est elle qui fixe les tailles retenues.
- **L'ICL décrit les pixels plus que les images.** Sur sa meilleure taille de la grille, le
  modèle de l'article atteint en moyenne un ARI de 0,94 (0,84 pour la taille médiane), mais l'ICL
  retient une taille à 0,71. La corrélation de rang entre l'ICL et l'ARI sur la grille n'est que
  de 0,41 (0,55 pour le LBM). Le critère est dominé par la description des 784 colonnes ; avec
  $G = 2$, la partition des lignes y pèse peu. À taille fixée, on retrouve d'ailleurs le sens de
  l'article : à $(8, 8)$, le modèle de l'article atteint un ARI moyen de 0,90, contre 0,84 pour le
  LBM à $L = 8$. L'inversion vient de la sélection.

![Groupes de colonnes repliés en images 28 × 28](figures/e5_column_clusters.png)

Repliés en images $28 \times 28$, les groupes de colonnes dessinent des couronnes autour des
silhouettes du t-shirt et de la sandale. $w^\Sigma$ sépare surtout le fond (variance du bruit
seul) des pixels de l'objet, $w^\mu$ distingue en plus les zones propres à chaque classe.

**Pourquoi ne retrouve-t-on pas la Table 7 ?** Le jeu de données et le protocole écrit sont les
mêmes : images d'entraînement, mêmes classes, même bruit, même grille, même $G$, et les nombres de
paramètres concordent. Restent les choix que l'article ne précise pas : échelle des intensités,
initialisation, nombre de chaînes, étape M. Le diagnostic ci-dessous montre pourquoi ils
suffisent à changer l'ARI. Sur trois sous-échantillons (deux mal classés, un bien classé), on
relance une chaîne partie des vraies classes et on compare son ICL à celui du modèle retenu.

| sous-éch. | modèle (taille) | ARI retenu | ARI départ classes | ICL départ classes − ICL retenu |
|---|---|---|---|---|
| 15 | article (8, 8), choisi | 0.355 | 0.968 | **−1 648** |
| 3 | article (5, 8), choisi | 0.470 | 0.968 | **−91 057** |
| 3 | article (8, 8) | 0.899 | 0.906 | +269 |
| 0 | article (8, 8), choisi | 0.922 | 0.953 | +475 |
| 15, 3, 0 | LBM ($L = 8$), choisi | 0.925, 0.803, 0.960 | 0.933, 0.821, 0.956 | +2 878, +122, +266 |

- **Le critère ne préfère pas toujours la partition en classes.** Sur les sous-échantillons 15
  et 3, la partition retenue a un ICL nettement plus élevé que celle partie des classes : ce
  n'est pas l'algorithme qui rate les classes, c'est le modèle qui leur préfère autre chose.
  L'erreur est toujours la même : le groupe des t-shirts absorbe les sandales les plus claires
  (202 et 157 sandales, d'intensité moyenne 0,17–0,18 contre 0,11–0,12 pour les autres). Avec
  deux groupes de lignes et des blocs gaussiens, regrouper les images par quantité d'encre est
  parfois plus vraisemblable que les séparer par classe.
- **Les maxima locaux sont très éloignés.** Sur le sous-échantillon 3, le fit à $(8, 8)$ a un ICL
  inférieur de 36 000 à celui à $(5, 8)$, alors que le modèle $(8, 8)$ contient le modèle
  $(5, 8)$ : la chaîne est restée dans un maximum local bien plus bas. À l'inverse, sur le
  sous-échantillon 0, la chaîne partie des classes trouve un ICL plus élevé que les 5 chaînes
  habituelles.
- **Conséquence.** L'ARI final dépend du maximum local atteint et de la taille que l'ICL en
  déduit, donc précisément des choix non précisés par l'article. Les auteurs ont pu tomber plus
  souvent sur des maxima alignés sur les classes ; on ne peut pas désigner la cause exacte. La
  conclusion « le modèle parameter-wise classe mieux » repose donc sur un résultat instable,
  pas sur une supériorité établie du modèle.
- **L'échelle des intensités n'explique pas l'écart à elle seule.** Sur les mêmes trois
  sous-échantillons à l'échelle brute 0–255 (le bruit de sd 0,01 devient alors négligeable), les
  deux modèles se dégradent (ARI 0,50–0,72 pour le LBM, 0,41–0,54 pour le modèle de l'article)
  et le modèle de l'article ne repasse pas devant. Les tailles choisies y varient beaucoup plus,
  de $(3, 5)$ à $(8, 5)$ pour le modèle de l'article, comme le suggèrent les écarts-types des
  nombres de paramètres de la Table 7 (5,9 et 5,5, contre 1,7 et 3,5 ici) ; trois
  sous-échantillons ne suffisent pas à conclure.

Tableau complet (deux échelles, intensité des sandales mal classées) :
`results/e5/diagnostic.md`, produit par `python experiments/e5_diagnostic.py` (environ 15 min
avec 11 processus).

### Critique de l'algorithme

#### E1 bis : étape M de l'article contre ECM

L'étape M de l'article estime $\mu_{g\ell_\mu}$ par la moyenne simple du super-bloc, alors que
les colonnes de ce super-bloc n'ont pas toutes la même variance : le vrai maximiseur est la
moyenne pondérée par $1/\sigma^2$ (`m_rule="ecm"`). Mêmes données et mêmes graines pour les
deux règles ; le 3ᵉ scénario reprend Sim. 1 avec des variances très contrastées dans chaque
groupe de lignes ($\sigma^2_{1\cdot} = (0{,}1;\ 1;\ 4)$, rapport jusqu'à 40), sur 20 jeux.

| Scénario | Δμ article | Δμ ECM | gain de log-vrais. complétée (ECM − article) | jeux où ECM l'emporte |
|---|---|---|---|---|
| Sim. 1 | 0.042 (0.014) | 0.034 (0.014) | 1.4 (1.5) | 50 / 50 |
| Sim. 2 | 0.084 (0.023) | 0.082 (0.023) | 0.23 (0.15) | 50 / 50 |
| Sim. 1, variances contrastées | 0.060 (0.021) | 0.027 (0.0092) | 18.7 (10.5) | 20 / 20 |

- ECM donne toujours une log-vraisemblance complétée plus haute (c'est garanti par construction)
  et une erreur sur $\mu$ plus faible : de 20 % en Sim. 1, de 55 % quand les variances sont
  contrastées. $\Delta\sigma^2$ ne change pas.
- **Sur ces trois scénarios, les partitions sont identiques** (ARI = 1 partout, et ARI colonnes Σ
  = 0,957 contre 0,958 en Sim. 2). Mais ces jeux sont faciles : l'erreur sur $\mu$ (≈ 0,01 par
  coefficient) est minuscule devant l'écart entre groupes (≈ 1).

![Gain d'ECM sur l'estimation de μ](figures/e1bis_gain.png)

**Et quand le co-clustering est difficile ?** On reprend le scénario contrasté en multipliant les
moyennes par $c$ (de 1 à 0,02), pour $n = 1000$ et $n = 200$, 20 jeux par niveau. Pour un jeu
donné, les partitions et le bruit sont les mêmes à tous les niveaux : seules les moyennes se
rapprochent.

- L'erreur relative sur $\mu$ est **2 à 4 fois plus faible avec ECM à tous les niveaux**.
- Tant que les partitions sont bien retrouvées, les deux règles donnent les mêmes partitions. Un
  écart n'apparaît que lorsque le co-clustering est déjà dégradé, et il reste faible :
  ARI lignes 0,845 contre 0,820 et ARI $w^\mu$ 0,17 contre 0,05 pour $n = 200$, $c = 0{,}02$
  (ECM meilleur sur 15 jeux sur 20, moins bon sur 3). Pour $n = 1000$, l'écart reste
  négligeable même au niveau le plus dur.
- Les variances, elles, suffisent toujours à retrouver $w^\Sigma$ (ARI = 1 partout), et elles
  portent une bonne partie de l'information sur les lignes, ce qui borne l'ARI lignes
  vers 0,83.

![ECM et étape M de l'article quand les moyennes se rapprochent](figures/e1bis_difficulte.png)

**Et si les variances ne séparent pas les lignes ?** Même expérience avec les mêmes variances
$(0{,}1;\ 1;\ 4)$ pour les trois groupes de lignes : les lignes ne se distinguent plus que par
leurs moyennes, et l'estimation de $\mu$ pèse directement sur $z$. L'écart devient net dans la
zone de transition :

| n | c | ARI lignes article | ARI lignes ECM | jeux où ECM est meilleur / pire |
|---|---|---|---|---|
| 200 | 0,2 | 0,728 | **0,871** | 14 / 5 |
| 1000 | 0,1 | 0,397 | **0,435** | 17 / 3 |
| 1000 | 0,05 | 0,051 | **0,135** | 19 / 1 |

- Pour $n = 200$, $c = 0{,}2$, l'étape M de l'article fait échouer 8 jeux sur 20 (ARI lignes
  entre 0,46 et 0,74), alors qu'ECM reste entre 0,82 et 0,94 sur tous les jeux. Une moyenne
  simple, dominée par les colonnes de grande variance, estime mal $\mu$ ; le tirage de $z$, qui
  dépend de $\hat\mu$, s'en trouve dégradé, et la chaîne s'enlise dans une mauvaise partition.
- Loin de la transition, rien ne change : quand le signal est fort, les deux règles retrouvent
  tout ; quand il est trop faible, aucune ne retrouve rien.
- **Conclusion** : l'étape M de l'article est sous-optimale pour estimer $\mu$ dans tous les cas,
  et elle peut aussi coûter des partitions quand les lignes ne sont séparées que par les moyennes
  et que le signal est proche du seuil de détection.

![ECM et étape M de l'article, variances identiques entre groupes de lignes](figures/e1bis_difficulte_egales.png)

- Coût : environ +10 % de temps par chaîne (5 cycles ECM par étape M).

#### E8 : sensibilité au départ (l'article ne décrit pas l'initialisation)

Mêmes données que E2 (Simulation 2, 10 premiers jeux), chaînes uniques de 20 + 100 + 20
itérations (étape M de l'article). Par jeu : 30 départs aléatoires, 10 départs k-means (défaut
du dépôt : $w^\Sigma$ par k-means sur les profils de log-variances intra-groupe) et 10 départs
k-means où $w^\Sigma$ vient de la variance brute de chaque colonne. Une chaîne « atteint le
meilleur maximum » si sa log-vraisemblance complétée finale est à moins de 10 de la meilleure
chaîne du jeu. Les chaînes réussies en sont à 3,2 au plus, les ratées à 83 au moins.

| Départ | chaînes au meilleur maximum | écart si ratée (médiane) | ARI départ lignes / μ / Σ | chaînes figées |
|---|---|---|---|---|
| aléatoire | 252 / 300 (84 %) | 1 828 | 0,00 / 0,00 / 0,00 | 21 / 300 |
| k-means, profils intra-groupe | 92 / 100 (92 %) | 7 036 | 0,82 / 0,74 / 0,65 | 0 / 100 |
| k-means, variance brute | 95 / 100 (95 %) | 5 101 | 0,88 / 0,82 / 0,03 | 0 / 100 |

![Sensibilité au départ, Simulation 2](figures/e8_init.png)

- **Une chaîne seule ne suffit pas**, quel que soit le départ : 5 à 16 % des chaînes finissent
  dans un maximum local, à des centaines ou des milliers d'unités de log-vraisemblance. Avec
  5 chaînes (une k-means, quatre aléatoires, réglage de E1–E3), la probabilité de tout rater
  est de l'ordre de $0{,}08 \times 0{,}16^4 \approx 5 \cdot 10^{-5}$. Cela explique que E2
  retrouve les partitions sur ses 50 jeux, alors que l'article a des jeux ratés.
- **Pour k-means, tout se joue sur les lignes.** Toutes les chaînes k-means ratées partent
  d'une partition des lignes où k-means a fusionné deux groupes (ARI de départ ≤ 0,5). Sur
  ces départs, 13 sur 17 échouent ; avec un ARI de départ > 0,5, les 183 chaînes réussissent.
  k-means ne voit que les moyennes, alors que les groupes de lignes de la Sim. 2 diffèrent
  aussi par leurs variances.
- **La partition de départ des colonnes ne compte pas.** Partie de $w^\Sigma$ à ARI 0,03
  (variance brute), la chaîne le reconstruit en quelques itérations et finit aussi bien que
  partie des profils (panneau central). L'intuition du plan, selon laquelle il faudrait de
  bons profils de variances pour initialiser, est donc fausse pour le résultat final.
- **Les départs aléatoires ratent de trois façons** : $w^\mu$ avec deux groupes fusionnés
  (ARI ≈ 0,44, écart ≈ 1 300), lignes fausses (ARI ≈ 0,54, écart ≈ 1 800), ou **chaîne figée
  par le garde-fou des groupes vides** (21 chaînes sur 300). Dans ce dernier cas, après le
  premier balayage, un groupe de lignes de quelques individus « veut » se vider. Tous les
  tirages de $z$ sont alors rejetés (≈ 1 309 sur ≈ 1 320) et $z$ ne bouge plus de toute la
  chaîne ($\hat\pi$ reste à (0,295 ; 0,65 ; 0,055)), tandis que les colonnes continuent
  d'évoluer. Au vote final, sans garde-fou, le groupe se vide tout de même : la partition
  rendue n'a que 2 groupes de lignes. L'article ne dit pas comment il traite les groupes
  vides. Notre garde-fou ne sauve pas ces chaînes, il les fige : c'est un argument de plus
  pour lancer plusieurs départs.
- Une chaîne bloquée peut s'échapper tard (panneau de droite : une chaîne k-means rejoint le
  bon maximum à l'itération ≈ 102). Une chauffe de 20 itérations ne garantit donc pas que
  les 100 itérations moyennées dans $\hat\theta$ appartiennent au même régime : il faut
  regarder les traces, ce que l'article ne fait que pour une chaîne (Fig. 1).

Tableau complet et chaînes : `results/e8/` (`--sim sim1` pour la Simulation 1).

### Extension : la loi jointe de $(w^\mu_j, w^\Sigma_j)$

#### E6 (a, b) : loi jointe de $(w^\mu_j, w^\Sigma_j)$ contre indépendance

L'article suppose $w^\mu$ et $w^\Sigma$ indépendants : $P(w^\mu_j = \ell, w^\Sigma_j = m) =
\rho^\mu_\ell\,\rho^\Sigma_m$. Le mode `joint` remplace ce produit par une table libre
$\rho_{\ell m}$ ($L_\mu L_\Sigma - 1$ paramètres au lieu de $L_\mu + L_\Sigma - 2$). Quatre
variantes par jeu (mode × échantillonneur des colonnes), même graine pour les quatre, étape M
ECM, 5 chaînes, 20 jeux par scénario. $G = 3$ ; (a) : $L_\mu = L_\Sigma = 3$, loi jointe creuse
(4 cases occupées sur 9) ; (b) : Sim. 1, où l'indépendance est vraie.

**Portée de cette expérience.** Les tailles $(G, L_\mu, L_\Sigma)$ sont **fixées aux vraies
valeurs** du scénario : il n'y a pas de sélection de modèle sur les tailles. L'ICL ne sert ici
qu'à comparer deux structures (indépendante ou jointe) à tailles connues. La sélection conjointe
des tailles et de la structure est traitée en
[E6 (c)](#e6-c--sélection-des-tailles-et-de-la-structure-par-icl), les données réelles dans la
[suite](#suite--la-loi-jointe-face-au-modèle-de-larticle).

| Scénario | Variante | ICL − ICL article | ARI μ | ARI Σ |
|---|---|---|---|---|
| (a) difficile, n = 100, p = 200, moyennes / 2 | indépendant, alterné (article) | 0 | 0.687 | 0.935 |
| | indépendant, par couple | +0,6 | 0.680 | 0.933 |
| | joint, par couple | **+121** | **0.950** | **0.963** |
| | joint, alterné | +119 | 0.937 | 0.956 |
| (a) facile, n = 500, p = 300 | indépendant (les deux) | 0 | 1 | 1 |
| | joint (les deux) | **+229** | 1 | 1 |
| (b) indépendance vraie (Sim. 1) | indépendant (les deux) | 0 | 1 | 1 |
| | joint (les deux) | −2,9 | 1 | 1 |

Jeux où l'ICL préfère le mode joint (l'un ou l'autre échantillonneur) au mode indépendant :
**20 / 20** en (a) difficile, **20 / 20** en (a) facile, **2 / 20** en (b). Le tableau complet
(`results/e6/table.md`) compte aussi les victoires par variante ; les deux échantillonneurs
aboutissent souvent à la même partition, et les égalités y sont attribuées à la première
variante listée : ces décomptes ne départagent donc pas les échantillonneurs.

- **Quand la loi jointe est creuse, le mode joint retrouve mieux les colonnes** : ARI $w^\mu$
  0,95 contre 0,69, et l'ICL le préfère sur les 20 jeux. L'explication : en mode indépendant,
  le tirage de $w^\mu_j$ ignore $w^\Sigma_j$ ; avec la loi jointe, $P(w^\mu_j \mid w^\Sigma_j)$
  est presque déterministe, et la partition par variances, bien retrouvée, transmet son
  information à la partition par moyennes. Le modèle indépendant, lui, répartit les colonnes
  sur 6,8 combinaisons $(\ell_\mu, \ell_\Sigma)$ en moyenne, alors que seules 4 existent. Les
  lignes sont retrouvées dans tous les cas.
- **Quand les partitions sont faciles**, toutes les variantes les retrouvent, mais seul l'ICL
  distingue les modèles (+229 pour le joint sur les 20 jeux). À partitions égales, le gain de
  log-vraisemblance complétée vient du seul terme $\sum_j \log \rho(w^\mu_j, w^\Sigma_j)$ : il
  vaut environ $p$ fois l'information mutuelle entre $w^\mu$ et $w^\Sigma$, soit
  $300 \times 0{,}80 \approx 241$, contre 240,6 observé. La pénalité des 4 paramètres en plus
  ($2 \log p \approx 11$) en retranche peu.
- **Quand l'indépendance est vraie**, le joint ne fait pas mieux et son ICL est plus bas de 2,9
  en moyenne (2 paramètres de plus, pénalité de $\log p \approx 4{,}6$). L'ICL choisit tout de
  même le joint sur 2 jeux sur 20.
- L'échantillonneur des colonnes compte peu ici : « par couple » et « alterné » donnent des
  résultats proches, et le tirage par couple n'apporte rien en mode indépendant.

![Loi jointe vraie et estimée](figures/e6_rho.png)

![ARI des colonnes par variante](figures/e6_ari.png)

**Le piège des cases vides.** En mode joint, une case de $\rho$ qui se vide pendant la chaîne
reçoit $\rho_{\ell m} = 0$, donc $\log \rho_{\ell m} = -\infty$ : elle n'est plus jamais tirée.
C'est voulu pour les cases vraiment vides (elles meurent toutes, ≈ 5 par chaîne dans le
scénario difficile), mais une vraie case peut mourir aussi. Sur 100 chaînes uniques parties
d'une partition aléatoire (scénario difficile), **11 perdent une vraie case**, quel que soit
l'échantillonneur ; leur ARI $w^\mu$ tombe à 0,63–0,70 (contre 0,91–0,93 pour les autres). La
case meurt pendant la chauffe, quand deux groupes de colonnes sont encore mélangés (dès les
itérations 3 à 5 dans l'exemple examiné). Ces chaînes ont toujours une log-vraisemblance plus
basse que la meilleure des 5 : aucune n'est gardée, et aucune vraie case n'est perdue dans les
ajustements finaux. Plusieurs départs sont donc indispensables en mode joint ; un plancher sur
$\rho$ pendant la chauffe serait un correctif possible (non testé).

Les quatre variantes ont le même coût (≈ 0,7 s par chaîne en (a) difficile au premier passage).
Les temps enregistrés dans `results/e6/` viennent d'une relance sur une machine plus chargée
(environ 5 fois plus lente) et ne servent qu'à comparer les variantes entre elles.

#### E6 (c) : sélection des tailles et de la structure par ICL

Mêmes 20 jeux que le scénario (a) difficile, mais les tailles ne sont plus fixées : l'ICL les
choisit dans chacune des trois familles de modèles, puis entre les familles.

- **indépendant** (article) et **joint** : $(G, L_\mu, L_\Sigma) \in \{2, 3, 4\}^3$ ;
- **LBM classique** (`tied`) : $G \in \{2, 3, 4\}$, $L \in \{2, \dots, 6\}$.

Le LBM est un concurrent sérieux. Avec $L = 4$ groupes de colonnes, il représente exactement les
4 combinaisons occupées, chacune avec ses propres moyennes et variances. Il lui faut pour cela
$2 \times 3 \times 4 = 24$ paramètres de blocs, contre $3 \times (3 + 3) = 18$ pour le modèle
joint.

Pour comparer les colonnes entre familles, on utilise l'**ARI des colonnes combinées** : la
partition par couple $(w^\mu_j, w^\Sigma_j)$, ou $w_j$ pour le LBM, comparée à la vraie partition
en 4 combinaisons. Les trois familles estiment toutes cette partition.

| Famille | tailles choisies par l'ICL | ICL − ICL joint | ARI μ | ARI colonnes combinées | meilleur ICL |
|---|---|---|---|---|---|
| indépendant (article) | (3, 2, 3) sur 17 jeux, (3, 3, 3) sur 3 | −111 | 0.555 | 0.899 | 0 / 20 |
| joint | **(3, 3, 3) sur 20 jeux** (les vraies) | 0 | **0.949** | **0.954** | **20 / 20** |
| LBM classique | **G = 3, L = 4 sur 20 jeux** | −12,7 | (0.783) | **0.957** | 0 / 20 |

- **Le modèle joint retrouve les vraies tailles sur les 20 jeux et a toujours le meilleur ICL.**
  Le résultat de E6 (a) tient donc sans connaître les tailles.
- **Le modèle de l'article choisit presque toujours $L_\mu = 2$ au lieu de 3** : il fusionne deux
  groupes de moyennes. C'est une façon de limiter les dégâts. Aux vraies tailles, il placerait les
  colonnes dans 6,8 combinaisons en moyenne au lieu de 4 (ARI combinées 0,82). Avec
  $L_\mu = 2$, il n'en utilise plus que 5,2 (ARI combinées 0,90). Mais la partition par
  moyennes est perdue (ARI μ 0,56), et son ICL reste inférieur de 111 à celui du joint.
- **Le LBM retrouve aussi bien les colonnes que le modèle joint** (ARI combinées 0,957 contre
  0,954), et l'ICL choisit toujours le bon $L = 4$. Le joint l'emporte par sa **parcimonie**.
  Le LBM a 6 paramètres de blocs de plus, ce qui lui vaut une pénalité plus forte de 16,5. Il
  ne regagne que 3,8 de log-vraisemblance complétée en moyenne. Le joint a donc un ICL
  supérieur sur les 20 jeux (de 7 à 15 points, 12,7 en moyenne). Le joint est aussi plus **lisible** : il dit quels groupes de colonnes partagent leurs
  moyennes et lesquels partagent leurs variances, ce que le LBM ne dit pas.
- L'ARI μ du LBM (entre parenthèses) n'est pas une erreur du LBM. Le LBM a 4 groupes de colonnes
  quand la vraie partition par moyennes en a 3, donc même une partition parfaite en 4
  combinaisons donne un ARI μ < 1.
- Les lignes sont retrouvées par tous les modèles choisis (ARI lignes 0,998).

En résumé, sur ce scénario, la loi jointe apporte deux choses. Face au modèle de l'article, elle
retrouve les bonnes partitions et les bonnes tailles. Face au LBM, elle retrouve les mêmes
colonnes avec moins de paramètres et une structure interprétable.

![Sélection par ICL dans chaque famille](figures/e6c_selection.png)

**Contrôle : quand l'indépendance est vraie.** Même sélection sur les 20 jeux du scénario (b)
(Sim. 1). Les vraies tailles y sont (3, 2, 3) et les 6 combinaisons sont occupées, ce qui
correspond à un LBM à $L = 6$. La grille du LBM va ici jusqu'à $L = 8$.

| Famille | tailles choisies par l'ICL | ICL − ICL joint | ARI lignes, μ, Σ, combinées | meilleur ICL |
|---|---|---|---|---|
| indépendant (article) | **(3, 2, 3) sur 20 jeux** | **+2,9** | 1 | **18 / 20** |
| joint | (3, 2, 3) sur 20 jeux | 0 | 1 | 2 / 20 |
| LBM classique | G = 3, L = 6 sur 20 jeux | −111 | 1 (combinées) | 0 / 20 |

- **L'ICL choisit le modèle de l'article sur 18 jeux sur 20.** Les trois familles trouvent les
  vraies tailles et des partitions parfaites. Ce sont les paramètres en trop qui départagent les
  modèles. Le joint a 2 paramètres de proportions de plus et perd 2,9 points en moyenne, comme
  en E6 (b). Le LBM, qui a besoin de 6 groupes de colonnes avec chacun sa moyenne et sa
  variance, a 23 paramètres de plus et perd 111 points.
- La sélection par ICL ne pousse donc pas vers la loi jointe quand elle est inutile. Avec le
  scénario (a), cela forme un contrôle dans les deux sens : l'ICL choisit le joint quand la loi
  est creuse et le modèle de l'article quand l'indépendance est vraie. Sur 2 jeux sur 20, il se
  trompe en faveur du joint, mais les partitions restent parfaites.

![Sélection par ICL, indépendance vraie](figures/e6c_selection_b_indep.png)

Tableaux complets, y compris chaque famille aux vraies tailles : `results/e6c/table.md` et
`results/e6c_b_indep/table.md` ; tous les ajustements de la grille : `all_fits.csv` dans les
mêmes dossiers. Calcul : 5 chaînes par modèle, 69 modèles par jeu en (a) et 75 en (b), environ
4 min 30 s pour les 20 jeux de chaque scénario avec 11 processus.

#### E6 (e) : à partir de quelle dépendance la loi jointe vaut-elle la peine ?

Scénario (a) difficile, mais la loi de $(w^\mu_j, w^\Sigma_j)$ va progressivement de
l'indépendance à la loi creuse de E6, à marges fixées :
$\rho_t = (1 - t)\,\rho^\mu \otimes \rho^\Sigma + t\,\rho_{\text{creuse}}$. On mesure la dépendance
par l'information mutuelle $I(w^\mu; w^\Sigma)$ de $\rho_t$. Les tailles sont fixées aux vraies
valeurs (3, 3, 3), et on ajuste sur chaque jeu le modèle de l'article et le modèle joint. 10
niveaux de $t$, 20 jeux par niveau.

| t | I (nats) | ICL joint − ICL article | jeux où l'ICL préfère le joint | ARI μ article | ARI μ joint |
|---|---|---|---|---|---|
| 0 | 0 | −9,7 | 0 / 20 | 0.779 | 0.781 |
| 0,2 | 0,027 | −5,0 | 2 / 20 | 0.779 | 0.780 |
| 0,3 | 0,060 | +0,6 | 9 / 20 | 0.750 | 0.755 |
| 0,4 | 0,107 | +10,4 | 19 / 20 | 0.752 | 0.771 |
| 0,6 | 0,241 | +31,9 | 20 / 20 | 0.720 | 0.787 |
| 0,75 | 0,386 | +55,7 | 20 / 20 | 0.719 | 0.828 |
| 1 | 0,802 | +120,3 | 20 / 20 | 0.693 | 0.958 |

- **L'ICL bascule vers le joint dès une dépendance faible, et la règle est prévisible.** À
  partitions égales, le joint gagne environ $p \cdot I$ de log-vraisemblance complétée, et ses 4
  paramètres de proportions en plus coûtent $\frac{(L_\mu - 1)(L_\Sigma - 1)}{2} \log p = 2 \log p
  \approx 10{,}6$. Il est donc préféré quand $I > 2 \log p / p \approx 0{,}053$ nat. On observe
  la bascule entre $t = 0{,}2$ et $t = 0{,}4$, autour de $I \approx 0{,}06$ (9 jeux sur 20).
  Cette règle dépend de $p$ : plus il y a de colonnes, plus une faible dépendance suffit.
- **Le gain en partitions vient plus tard que le gain en ICL.** L'ARI μ du joint ne se détache
  qu'à partir de $t \approx 0{,}5$. Entre $t = 0{,}3$ et $0{,}5$, l'ICL préfère déjà le joint
  pour sa meilleure description de la loi de $(w^\mu, w^\Sigma)$, avant tout gain sur les
  partitions.
- **Le modèle de l'article se dégrade quand la dépendance augmente** (ARI μ de 0,78 à 0,69), alors
  que les marges et les paramètres de blocs ne changent pas : c'est l'effet de la mauvaise
  spécification. Le joint fait l'inverse (0,78 à 0,96), parce que $w^\Sigma$ l'informe de plus
  en plus sur $w^\mu$.
- Quand l'indépendance est vraie ($t = 0$), les deux modèles donnent les mêmes partitions, et
  le joint ne perd que sa pénalité (−9,7).

![ICL et ARI selon l'intensité de la dépendance](figures/e6e_dependence.png)

Tableau complet (tous les niveaux, ARI Σ et lignes) : `results/e6e/table.md`. Calcul : 40 s
avec 11 processus.

#### E6 (d) : la loi jointe sur Fashion-MNIST

Mêmes sous-échantillons et même grille, avec un troisième modèle : la loi jointe de
$(w^\mu_j, w^\Sigma_j)$. Il n'y a pas de vrai modèle : on regarde quelle structure l'ICL préfère
et ce que la loi jointe estimée révèle.

| Modèle choisi par l'ICL | ICL − ICL article | meilleur ICL des 3 | combinaisons $(\ell_\mu, \ell_\Sigma)$ occupées | ARI lignes |
|---|---|---|---|---|
| LBM classique | −32 884 (11 656) | 0 / 25 | 7,9 | 0.826 (0.140) |
| parameter-wise, indépendant (article) | 0 | 0 / 25 | 23,2 | 0.708 (0.199) |
| parameter-wise, loi jointe | +863 (755) | 25 / 25 | 21,8 | 0.697 (0.191) |

- **L'ICL préfère la loi jointe sur les 25 sous-échantillons**, de 863 en moyenne. La dépendance
  estimée est forte : l'information mutuelle de $\hat\rho$ vaut 0,83 nat en moyenne (au minimum
  0,63), loin au-dessus du seuil de E6 (e) pour $8 \times 8$ groupes,
  $\frac{49}{2} \log p \,/\, p \approx 0{,}21$ nat. Le LBM classique, lui, est très loin derrière.
- **La loi estimée est creuse.** Sur les 64 cases possibles, 22 sont occupées en moyenne, alors
  que le produit $\hat\rho^\mu (\hat\rho^\Sigma)^\top$ du modèle de l'article met de la masse
  partout. Sur le sous-échantillon 0 (figure ci-dessous), les pixels de plus forte moyenne sont
  tous dans le groupe de plus forte variance, tandis que les pixels de faible moyenne se
  répartissent sur toutes les variances.
- **Le gain ne porte pas sur les lignes.** L'ARI est le même (0,70 contre 0,71) et la partition
  des lignes est identique sur 23 sous-échantillons sur 25 : la chaîne retenue part presque
  toujours de la solution du modèle de l'article, et le modèle joint réorganise les colonnes sans
  toucher aux lignes. C'est cohérent avec E6 (e), où le gain en ICL précède le gain en
  partitions ; ici, sans vérité sur les colonnes, on ne peut pas mesurer ce dernier.
- **Piège des cases vides.** Avec $8 \times 8$ cases, la plupart des proportions
  $\rho_{\ell_\mu \ell_\Sigma}$ tombent à zéro dès les premières itérations. Une case vide a une
  probabilité nulle et n'est plus jamais tirée : le modèle joint reste bloqué dans une mauvaise
  partition des colonnes. Avec les 5 chaînes habituelles, son meilleur ICL est **inférieur de
  9 339 (8 207)** à celui du modèle de l'article, en dessous sur 22 sous-échantillons sur 25,
  alors qu'il le contient comme cas particulier. Nous ajoutons donc, pour chaque taille, une
  6e chaîne partie de la solution du modèle de l'article (`extra_starts`). Elle l'emporte sur
  les 5 autres pour 27 des 36 tailles de la grille. En pratique, la loi jointe libre a besoin de
  ce départ (ou d'un lissage de $\rho$, par exemple un a priori de Dirichlet, non testé ici).

![Loi jointe estimée contre produit des marges](figures/e6d_rho.png)

Tableaux complets : `results/e5/table.md` ; tous les ajustements de la grille :
`results/e5/all_fits.csv`. Calcul : 36 modèles par famille et par sous-échantillon (72 pour le
joint, qui réajuste le modèle de l'article pour ses départs), environ 65 min avec 11 processus.

#### E9 : Jester, le jeu de données qui a motivé la loi jointe

Dans l'article (Sect. 5.2), le modèle ajusté sur Jester avec $G = 11$ et
$L_\mu = L_\Sigma = 6$ n'occupe que 17 des 36 combinaisons $(\ell_\mu, \ell_\Sigma)$. C'est ce
qui nous a fait douter de l'hypothèse d'indépendance entre $w^\mu_j$ et $w^\Sigma_j$. Il y a aussi
une raison a priori : les notes sont bornées dans $[-10, 10]$, donc une blague de moyenne extrême
ne peut pas avoir une forte variance. E9 compare, sur ces données, le LBM classique, le modèle
de l'article et la loi jointe.

**Données.** Jeu 1 de Jester (Goldberg et al., 2001), fichier `jester-data-1.xls`. On garde les
utilisateurs qui ont noté les 100 blagues : il y en a exactement 7200, comme dans l'article
(le fichier 2 en contient 6 916 autres, qu'il faut donc écarter). Notes brutes, sans
transformation. Aucune vérité, ni en lignes ni en colonnes.

**Modèles.** Les tailles de l'article, chacune ajustée 5 fois avec des graines différentes (5
chaînes par ajustement, réglages de E1, étape M ECM) :

- LBM classique, $G = 11$, $L = 6$, et modèle de l'article, $(11, 6, 6)$ : la comparaison de
  l'article ;
- modèle de l'article aux tailles trouvées par sa recherche gloutonne, $(12, 5, 3)$ ;
- loi jointe, $(11, 6, 6)$ et $(12, 5, 3)$, avec une chaîne supplémentaire partie de la
  solution du modèle de l'article (voir le piège des cases vides, E6 d) ;
- LBM classique avec $L = K$, le nombre de combinaisons occupées par le modèle de l'article
  ($K = 17$ sur 4 répétitions, 20 sur la cinquième), avec une chaîne supplémentaire partie de ces
  combinaisons. C'est le LBM qui a autant de groupes de colonnes que le modèle de l'article en
  utilise réellement.

| Modèle | nb param. | ICL article | ICL ici (meilleure répétition) | ICL − ICL article (6, 6), même répétition |
|---|---|---|---|---|
| LBM classique, $L = 6$ | 147 | −2 029 196 | −2 044 846 | −1 080 (320) |
| modèle de l'article, (11, 6, 6) | 152 | −2 027 419 | −2 043 857 | 0 |
| modèle de l'article, (12, 5, 3) | 113 | −2 027 378 | −2 044 388 | −500 (401) |
| **loi jointe, (11, 6, 6)** | 177 | — | −2 043 751 | **+140 (78)**, 5 / 5 positifs |
| loi jointe, (12, 5, 3) | 121 | — | −2 044 189 | −334 (507) |
| **LBM classique, $L = K$** | 400 | — | **−2 041 713** | **+2 225 (436)**, 5 / 5 positifs |

| Partitions des colonnes du modèle de l'article | (11, 6, 6) | (12, 5, 3) |
|---|---|---|
| combinaisons occupées | 17 sur 36 | 11 sur 15 |
| attendues sous indépendance (permutation, IC 95 %) | 27,8 [25 ; 30] | 14,7 [14 ; 15] |
| information mutuelle $I(w^\mu; w^\Sigma)$ (nats) | 0,694 | 0,449 |
| attendue sous indépendance | 0,139 | 0,043 |
| seuil de E6 (e), $\frac{(L_\mu - 1)(L_\Sigma - 1)}{2} \log p \,/\, p$ | 0,576 | 0,184 |

La permutation mélange $w^\Sigma$ entre les colonnes (2000 tirages) : elle garde la taille des
groupes et casse l'association. Les deux p-valeurs valent 1/2001, la plus petite possible.

- **Nous retrouvons la creusité vue dans l'article, et elle n'est pas un artefact.** Le modèle
  de l'article occupe 17 combinaisons sur 36, comme dans l'article. Avec 100 colonnes pour 36
  cases, on attendrait des cases vides même sous indépendance, mais seulement 8 en moyenne
  (27,8 occupées), jamais 19. L'information mutuelle de ses propres partitions est 5 fois
  celle attendue sous indépendance, alors que ce modèle tire $w^\mu$ et $w^\Sigma$ comme
  s'ils étaient indépendants. La figure montre la forme de la dépendance : les groupes de
  moyenne élevée n'ont que des variances faibles, et les blagues mal notées se répartissent sur
  les variances plus fortes. La corrélation entre |moyenne| et variance des 100 blagues vaut
  −0,69.
- **La loi jointe bat le modèle de l'article aux mêmes tailles sur les 5 répétitions** (+140
  d'ICL en moyenne), comme le prévoit E6 (e) : l'information mutuelle (0,69) dépasse le seuil
  (0,58). Les partitions des colonnes sont identiques (ARI de 1 sur $w^\mu$ et $w^\Sigma$) et
  celle des lignes change peu (ARI 0,87) : le gain vient de la description de la loi de
  $(w^\mu, w^\Sigma)$, pas de nouvelles partitions. Aux tailles $(12, 5, 3)$, la loi jointe bat
  aussi le modèle de l'article aux mêmes tailles, mais les deux restent sous le $(11, 6, 6)$.
- **Le piège des cases vides se retrouve.** Sans la chaîne partie de la solution du modèle de
  l'article, le meilleur ICL de la loi jointe $(11, 6, 6)$ est inférieur de 642 (376) à celui du
  modèle de l'article. Cette chaîne l'emporte sur les 5 répétitions, aux deux tailles.
- **Le meilleur ICL revient au LBM classique avec $L = K$**, très au-dessus des deux autres
  modèles (+2 225 sur le modèle de l'article, sur les 5 répétitions), malgré ses 400 paramètres.
  Il réorganise les colonnes (ARI 0,59 avec les combinaisons dont il part). L'avantage du modèle
  de l'article sur le LBM, dans l'article, tient donc au choix $L = 6$ pour le LBM : avec autant
  de groupes de colonnes que de combinaisons utilisées, le LBM fait mieux. Ce que le modèle
  parameter-wise garde, c'est la lisibilité : 6 + 6 groupes et une table de combinaisons, au lieu
  de 17 groupes sans structure. La loi jointe rend cette table explicite.
- **Écart de niveau avec l'article.** Nos ICL sont environ 16 000 en dessous de ceux de l'article
  pour les trois modèles comparables, soit 0,02 par case de la matrice. Nous n'en connaissons pas
  la cause (version des notes, meilleurs optima dans l'article). Les écarts entre modèles vont
  dans le même sens pour le LBM : modèle de l'article moins LBM $L = 6$, +989 entre nos
  meilleures répétitions contre +1 777 dans l'article. Ils divergent pour les tailles gloutonnes :
  dans l'article, $(12, 5, 3)$ dépasse $(11, 6, 6)$ de 41 ; chez nous, il reste 531 en dessous.

![Loi de (wμ, wΣ) sur Jester](figures/e9_rho.png)

![Les 100 blagues de Jester](figures/e9_jokes.png)

Tableau complet, avec l'accord (ARI) entre les partitions des modèles : `results/e9/table.md` ;
tous les ajustements : `results/e9/all_fits.csv`. Calcul : 30 ajustements, environ 40 s
chacun, 2 min au total avec 11 processus.

## Reproduire les résultats

Chaque commande se lance depuis la racine du dépôt. Les scripts reprennent là où ils se sont
arrêtés (un fichier JSON par jeu de données dans `results/<expérience>/datasets/`) ; `--force`
recalcule tout. La graine du jeu $k$ de l'expérience $e$ est $1000e + k$.

| # | Commande | Résultat | Article | État |
|---|---|---|---|---|
| E1 | `python experiments/e1_sim1.py` | `results/e1/table_vs_paper.md`, `figures/e1_*` | Tables 1–2, Fig. 1–2 | fait |
| E1 bis | `python experiments/e1_sim1.py --m-rule ecm --no-figures`, idem `e2_sim2.py`, puis `python experiments/e1bis_compare.py` | `results/e1bis/table.md`, `figures/e1bis_*` (+ `results/e1_ecm/`, `results/e2_ecm/`) | — (correction de l'étape M) | fait |
| E2 | `python experiments/e2_sim2.py` | `results/e2/table_vs_paper.md`, `figures/e2_*` | Tables 3–4, Fig. 3–4 | fait |
| E3 | `python experiments/e3_sim3_selection.py` (10 jeux ; `--n-datasets 50` pour le protocole complet) | `results/e3/table.md`, `figures/e3_icl_gap.*` | Table 5 (Table 6, glouton : non fait) | fait (réduit) |
| E4 | pas de script : couvert par E5 (Fashion-MNIST) et E6 (c) (données simulées), qui comparent le modèle de l'article au LBM | — | — | abandonné |
| E5 | `python experiments/e5_fashion_mnist.py`, puis `python experiments/e5_diagnostic.py` | `results/e5/table.md`, `results/e5/diagnostic.md`, `figures/e5_column_clusters.*` | Table 7 | fait |
| E6 (a, b) | `python experiments/e6_joint_vs_independent.py` | `results/e6/table.md`, `figures/e6_rho.*`, `figures/e6_ari.*` | — (extension) | fait |
| E6 (c) | `python experiments/e6c_selection.py`, puis idem avec `--scenario b_indep` | `results/e6c/table.md`, `results/e6c_b_indep/table.md`, `figures/e6c_selection*` | — (extension) | fait |
| E6 (e) | `python experiments/e6e_dependence.py` | `results/e6e/table.md`, `figures/e6e_dependence.*` | — (extension) | fait |
| E6 (d) | même script que E5 | `results/e5/table.md`, `figures/e6d_rho.*` | — (extension) | fait |
| E8 | `python experiments/e8_init_sensitivity.py` | `results/e8/table.md`, `figures/e8_init.*` | — (initialisation non décrite) | fait |
| E9 | `python experiments/e9_jester.py` | `results/e9/table.md`, `figures/e9_rho.*`, `figures/e9_jokes.*` | Sect. 5.2 (Jester) + extension | fait |

## Choix d'implémentation et écarts à l'article

L'article laisse plusieurs points de l'algorithme non spécifiés. Nos choix, tous paramétrables :

- **Initialisation** (non décrite dans l'article). `n_init` chaînes : la première part d'un
  k-means sur les lignes, puis, $z$ fixé, d'un k-means des colonnes sur leurs profils de
  moyennes intra-groupe (→ $w^\mu$) et de log-variances intra-groupe (→ $w^\Sigma$) ; les
  suivantes partent de partitions aléatoires. On garde la chaîne de plus grande
  log-vraisemblance complétée finale.
- **Changement d'étiquettes.** $\hat\theta$ est la moyenne des itérations après chauffe ;
  l'article moyenne sans aligner les étiquettes. Nous ré-étiquetons chaque état sur celui de fin
  de chauffe (algorithme hongrois sur les tables de contingence des partitions) avant de
  moyenner ; le nombre de corrections est enregistré (`fit.n_switches`).
- **Groupes vides.** Un tirage qui vide un groupe est retiré (au plus `max_resample` fois), puis
  on garde les étiquettes précédentes ; compteur `fit.n_empty`.
- **Dégénérescence.** Les variances sont bornées inférieurement par $10^{-6}\,\mathrm{Var}(x)$.
- **Étape M.** Dans un super-bloc $(g, \ell_\mu)$, les colonnes n'ont pas toutes la même variance
  ($\sigma^2_{g, w^\Sigma_j}$) : le maximiseur en $\mu_{g\ell_\mu}$ est une moyenne pondérée par
  $1/\sigma^2$, pas la moyenne simple de l'article. `m_rule="ecm"` (défaut) alterne
  $\mu \mid \sigma^2$ et $\sigma^2 \mid \mu$ (ECM, la vraisemblance complétée ne peut que croître) ;
  `m_rule="paper"` reproduit l'article et sert pour E1 et E2. Les deux règles coïncident pour le
  LBM classique.
- **Échantillonneur des colonnes.** `col_sampler="alternate"` tire $w^\mu \mid w^\Sigma$ puis
  $w^\Sigma \mid w^\mu$ (article) ; `"pair"` tire le couple $(w^\mu_j, w^\Sigma_j)$ parmi les
  $L_\mu L_\Sigma$ combinaisons (Gibbs par blocs). Le second est indispensable pour la loi
  jointe : si $\rho$ a des cases vides, le tirage alterné ne peut pas passer d'une combinaison
  occupée à une autre qui diffère sur les deux coordonnées.
- **Vote majoritaire final en loi jointe.** L'article vote séparément pour $w^\mu_j$ et
  $w^\Sigma_j$. Avec la loi jointe, ces deux votes peuvent produire un couple
  $(\ell_\mu, \ell_\Sigma)$ jamais tiré, de proportion estimée $\hat\rho_{\ell_\mu \ell_\Sigma} = 0$ :
  la log-vraisemblance complétée et l'ICL valent alors $-\infty$. En mode `joint`, nous votons
  donc sur le couple, qui a forcément été tiré au moins une fois. Les modes `independent` et
  `tied` gardent les votes séparés de l'article.
- **Départs supplémentaires** (`SEMGibbs.fit(x, extra_starts=[...])`, `exhaustive(..., starts=...)`).
  Des chaînes partant de partitions données s'ajoutent aux `n_init` chaînes habituelles, sans
  les modifier. Sur Fashion-MNIST, le modèle joint en a besoin pour sortir du piège des cases
  vides (voir E6 (d)) : on lui donne la solution du modèle de l'article à la même taille.
- **Simulation à tailles exactes.** Les erreurs $\Delta\rho \approx 10^{-15}$ des Tables 1 et 3
  ne sont possibles que si les proportions empiriques égalent exactement les vraies : les auteurs
  fixent donc les tailles des groupes. `simulate(..., exact_sizes=True)` fait de même (défaut) ;
  `exact_sizes=False` tire des tailles multinomiales.
- **Erreurs $\Delta$.** $\Delta\mu = \sum_{g,\ell} |\hat\mu_{g\ell} - \mu_{g\ell}|$ (idem pour les
  autres paramètres), calculées après alignement des groupes estimés sur les vrais.

## Implémentations existantes

À notre connaissance (décembre 2026), les auteurs n'ont pas publié de code pour le modèle
parameter-wise. Les logiciels de co-clustering à base de modèle traitent le LBM classique :

| Logiciel | Langage | Données continues | Algorithmes | Parameter-wise |
|---|---|---|---|---|
| [blockcluster](https://CRAN.R-project.org/package=blockcluster) (Singh Bhatia, Iovleff & Govaert, 2017) | R / C++ | oui (gaussien) | VEM, CEM, SEM-Gibbs | non |
| [blockmodels](https://CRAN.R-project.org/package=blockmodels) (Leger, Barbillon & Chiquet) | R | oui (gaussien) | VEM | non |
| mixedClust (Selosse, Jacques & Biernacki, 2021) | R | oui (données mixtes) | SEM-Gibbs | non |
| `pwcoclust` (ce dépôt) | Python | oui (gaussien) | SEM-Gibbs | **oui** (+ LBM classique, + loi jointe) |

Le mode `tied` de `pwcoclust` donne le LBM gaussien classique, ce qui permet de comparer les deux
modèles avec le même code, la même initialisation et le même critère.

## Organisation du dépôt

```
pw_coclustering/
├── src/pwcoclust/
│   ├── model.py        # statistiques exhaustives, log-vraisemblance complétée, ré-étiquetage
│   ├── sem_gibbs.py    # SE-étape (lois conditionnelles), étape M, classe SEMGibbs
│   ├── simulate.py     # simulation (lois indépendantes ou jointe, tailles exactes ou non)
│   ├── init.py         # initialisations k-means et aléatoire
│   ├── criteria.py     # ARI, taux d'erreur, nombre de paramètres, ICL-BIC, erreurs Δ
│   ├── plotting.py     # traces (Fig. 1) et heatmaps réordonnées (Fig. 2)
│   ├── utils.py        # tirage catégoriel vectorisé, appariement hongrois, one-hot
│   └── selection.py    # sélection par ICL : recherche exhaustive sur une grille (glouton à venir)
├── experiments/        # un script par expérience, common.py (paramètres de l'article)
├── tests/              # pytest
├── results/            # sorties des expériences (CSV, JSON, tableaux)
├── figures/            # figures (PDF + PNG)
├── data/               # jeux réels, non versionnés (voir data/README.md)
└── PLAN.md
```

## Remarque

L'article n'est pas redistribué ici ; il est accessible via le DOI ou la prépublication arXiv ci-dessus.
