"""E5 and E6 (d) - Fashion-MNIST, t-shirt vs sandal (paper Sect. 5.1, Table 7).

Protocol of the paper: 500 + 500 random training images of classes 0 (t-shirt)
and 5 (sandal), vectorised into a 1000 x 784 matrix, N(0, 0.01^2) noise added on
every zero pixel, G = 2 row clusters, exhaustive search by ICL-BIC over 3-8
column clusters, 25 subsamples. The paper does not say whether the intensities
are rescaled: we divide them by 255 (so the noise is small but not negligible,
and the variance floor 1e-6 * var(x) stays below the noise variance 1e-4).

Three families are fitted on every subsample (same data, same grid):

    tied         classical Gaussian LBM, L in 3..8          (Table 7, "Traditional")
    independent  the paper's model, (Lmu, Lsig) in 3..8 x 3..8 (Table 7, "Parameter-wise")
    joint        joint law of (wmu_j, wsig_j), same grid    (E6 (d), extension)

E5 compares the first two with Table 7 (ARI, misclassification rate and number
of parameters of the model selected by ICL). E6 (d) adds the joint law: on real
data, without a true model, which structure does ICL choose, and how sparse is
the estimated table rho_joint?

SEM-Gibbs settings of E1 / E2 (20 + 100 + 20 iterations, 5 chains), ECM M-step.
Empty cells trap the joint sampler here (with 8 x 8 cells, most of them die in
the first iterations, see E6), so for every grid point the joint model also gets
a 6th chain started from the paper's model fitted at the same sizes (which the
joint model contains); ``icl_default_starts`` keeps the ICL without that chain.

    python experiments/e5_fashion_mnist.py                     # 25 subsamples
    python experiments/e5_fashion_mnist.py --n-subsamples 2    # quick pilot

Data: data/fashion_mnist.npz (written on the first run from OpenML, not versioned).
Outputs: results/e5/{table.md, all_fits.csv, selected.csv, subsamples/*.json},
         figures/e5_column_clusters.{pdf,png}, figures/e6d_rho.{pdf,png}
"""

import argparse
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import ListedColormap

from common import FIGURES, PAPER, RESULTS, ROOT, default_n_jobs, fmt, to_jsonable
from e6_joint_vs_independent import _heat
from pwcoclust import ari, mcr
from pwcoclust.plotting import INK_2, savefig, use_style
from pwcoclust.selection import exhaustive

EXP_ID = 5
OUT = RESULTS / "e5"
DATA = ROOT / "data" / "fashion_mnist.npz"
CLASSES = (0, 5)                   # t-shirt, sandal
N_PER_CLASS, NOISE_SD, G = 500, 0.01, 2
L_VALUES = [3, 4, 5, 6, 7, 8]
SEM_KWARGS = dict(n_burn=20, n_iter=100, n_final=20, n_init=5)
FAMILIES = {"tied": "LBM classique (article : « Traditional »)",
            "independent": "parameter-wise, indépendant (article)",
            "joint": "parameter-wise, loi jointe (E6 d)"}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_fashion_mnist():
    """Training images (60000 x 784, uint8) and labels, cached in data/fashion_mnist.npz."""
    if not DATA.exists():
        from sklearn.datasets import fetch_openml
        # parser="liac-arff": the pandas parser of scikit-learn 1.9 fails on this file
        X, y = fetch_openml("Fashion-MNIST", version=1, as_frame=False, return_X_y=True,
                            data_home=str(DATA.parent), parser="liac-arff")
        np.savez_compressed(DATA, X=X.astype(np.uint8), y=y.astype(int))
    d = np.load(DATA)
    return d["X"][:60000], d["y"][:60000]


def subsample(k):
    """(x, labels in {0, 1}) of subsample k: 500 + 500 images, /255, noise on the zeros."""
    X, y = load_fashion_mnist()
    rng = np.random.default_rng(np.random.SeedSequence(1000 * EXP_ID + k).spawn(2)[0])
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), N_PER_CLASS, replace=False)
                          for c in CLASSES])
    x = X[idx] / 255.0
    x = np.where(x == 0, rng.normal(0.0, NOISE_SD, x.shape), x)
    return x, np.repeat([0, 1], N_PER_CLASS)


# --------------------------------------------------------------------------
# One subsample, one family: the whole grid
# --------------------------------------------------------------------------
def fit_family(k, family, path):
    x, labels = subsample(k)
    fam_seeds = np.random.SeedSequence(1000 * EXP_ID + k).spawn(2)[1].spawn(len(FAMILIES))
    seed = fam_seeds[list(FAMILIES).index(family)]
    starts = None
    if family == "joint":
        # the paper's model on the same grid, same seed as its own job (same fits)
        ind = exhaustive(x, [G], L_VALUES, L_VALUES, mode="independent",
                         seed=fam_seeds[list(FAMILIES).index("independent")], keep_fits=True,
                         **SEM_KWARGS)
        starts = {(r.G, r.Lmu, r.Lsig): [(r.fit.z, r.fit.wmu, r.fit.wsig)]
                  for r in ind.itertuples(index=False)}
    res = exhaustive(x, [G], L_VALUES, L_VALUES, mode=family, seed=seed, keep_fits=True,
                     starts=starts, **SEM_KWARGS)
    rows = []
    for i, r in enumerate(res.itertuples(index=False)):
        fit = r.fit
        row = dict(subsample=k, family=family, G=r.G, Lmu=r.Lmu, Lsig=r.Lsig, icl=r.icl,
                   loglik=r.loglik, n_params=r.n_params, n_combined=r.n_combined, time=r.time,
                   ari=ari(labels, fit.z), mcr=mcr(labels, fit.z),
                   best_init=r.best_init,
                   icl_default_starts=getattr(r, "icl_default_starts", np.nan))
        if i == 0:   # selected model: keep what the figures need
            row.update(wmu=fit.wmu, wsig=fit.wsig, theta=fit.theta)
        rows.append(row)
    path.write_text(json.dumps(to_jsonable(rows)), encoding="utf-8")


def run(n_sub, n_jobs, force):
    load_fashion_mnist()   # download once, before the workers start
    sub_dir = OUT / "subsamples"
    sub_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, f, sub_dir / f"{f}_{k:02d}.json") for k in range(n_sub) for f in FAMILIES]
    todo = [job for job in jobs if force or not job[2].exists()]
    print(f"[e5] {len(jobs) - len(todo)} (subsample, family) grids done, {len(todo)} to run "
          f"(n_jobs={n_jobs})")
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(fit_family)(*job) for job in todo)
    return pd.DataFrame([row for job in jobs
                         for row in json.loads(job[2].read_text(encoding="utf-8"))])


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def sizes(r):
    return f"L = {r.Lmu}" if r.family == "tied" else f"({r.Lmu}, {r.Lsig})"


def make_tables(df):
    n_sub = df.subsample.nunique()
    sel = df.loc[df.groupby(["subsample", "family"])["icl"].idxmax()].reset_index(drop=True)
    paper = PAPER["fashion_mnist"]

    lines = [f"### E5 : reproduction de la Table 7 ({n_sub} sous-échantillons, G = 2, "
             "modèle choisi par l'ICL)", "",
             "| Modèle | ARI article | ARI ce dépôt | taux d'erreur article | taux d'erreur ce dépôt "
             "| nb param. article | nb param. ce dépôt |", "|---|---|---|---|---|---|---|"]
    for f, key in [("tied", "traditional"), ("independent", "parameter_wise")]:
        s, p = sel[sel.family == f], paper[key]
        lines.append(f"| {FAMILIES[f]} | {p['ari'][0]:.2f} ({p['ari'][1]:.2f}) | "
                     f"{s.ari.mean():.3f} ({s.ari.std():.3f}) | {fmt(*p['mcr'])} | "
                     f"{fmt(s.mcr.mean(), s.mcr.std())} | {fmt(*p['n_params'])} | "
                     f"{fmt(s.n_params.mean(), s.n_params.std())} |")

    lines += ["", "### Tailles choisies et structure (E5 et E6 d)", "",
              "| Famille | tailles choisies (nb de sous-échantillons) | au bord de la grille (8) "
              "| combinaisons occupées | ICL − ICL indépendant | ARI lignes | taux d'erreur "
              "| meilleur ICL des 3 |", "|---|---|---|---|---|---|---|---|"]
    ref = sel[sel.family == "independent"].set_index("subsample")["icl"]
    winner = Counter(sel.loc[sel.groupby("subsample")["icl"].idxmax(), "family"])
    for f in FAMILIES:
        s = sel[sel.family == f]
        chosen = " ; ".join(f"{k} : {v}" for k, v in
                            Counter(sizes(r) for r in s.itertuples()).most_common())
        edge = int(((s.Lmu == max(L_VALUES)) | (s.Lsig == max(L_VALUES))).sum())
        gap = s.icl.to_numpy() - ref.loc[s.subsample].to_numpy()
        lines.append(f"| {FAMILIES[f]} | {chosen} | {edge} / {n_sub} | "
                     f"{fmt(s.n_combined.mean(), s.n_combined.std())} | "
                     f"{fmt(gap.mean(), gap.std())} | {s.ari.mean():.3f} ({s.ari.std():.3f}) | "
                     f"{fmt(s.mcr.mean(), s.mcr.std())} | {winner.get(f, 0)} / {n_sub} |")
    j = df[df.family == "joint"]
    cold = j.groupby("subsample")["icl_default_starts"].max()
    warm_wins = j.groupby("subsample")["best_init"].apply(
        lambda b: int((b == SEM_KWARGS["n_init"]).sum()))
    gap_cold = cold.to_numpy() - ref.loc[cold.index].to_numpy()
    lines += ["", "**Piège des cases vides (loi jointe).** Sans la chaîne partie de la solution du "
                  "modèle de l'article, le meilleur ICL du modèle joint est inférieur de "
                  f"{fmt(-gap_cold.mean(), gap_cold.std())} à celui du modèle de l'article (en "
                  f"dessous sur {int((gap_cold < 0).sum())} / {n_sub} sous-échantillons). Cette "
                  f"chaîne l'emporte sur les 5 autres pour {fmt(warm_wins.mean(), warm_wins.std())}"
                  f" des {len(L_VALUES) ** 2} tailles de la grille.", ""]
    lines += ["", "Moyenne (écart-type) sur les sous-échantillons. Tailles (Lμ, LΣ) pour les "
                  "modèles parameter-wise, L pour le LBM ; grille 3 à 8 comme dans l'article. "
                  "« au bord de la grille » : l'ICL choisit la plus grande valeur permise pour au "
                  "moins une des tailles. « combinaisons occupées » : nombre de couples "
                  "(wμ, wΣ) distincts dans la partition finale (L pour le LBM)."]
    return "\n".join(lines), sel


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _order(values, labels, L):
    """Relabelling sending cluster l to its rank by ``values[l]`` (0 = smallest)."""
    rank = np.empty(L, dtype=int)
    rank[np.argsort(values)] = np.arange(L)
    return rank[np.asarray(labels)], rank


def _cluster_image(ax, labels, L, title, cmap_name):
    cmap = ListedColormap(plt.get_cmap(cmap_name)(np.linspace(0.15, 0.95, L)))
    im = ax.imshow(np.asarray(labels).reshape(28, 28), cmap=cmap, vmin=-0.5, vmax=L - 0.5)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=range(L))
    cb.ax.tick_params(labelsize=10)


def figure_columns(sel, k=0):
    """Column clusters of the selected models on subsample k, folded back into 28 x 28 images.

    Groups are numbered by increasing mean (wmu, LBM) or variance (wsig), averaged over
    the two row clusters weighted by pi, so that the colour scale reads dark = high.
    """
    use_style()
    d = sel[sel.subsample == k].set_index("family")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    ind = d.loc["independent"]
    pi = np.array(ind.theta["pi"])
    wmu, _ = _order(pi @ np.array(ind.theta["mu"]), ind.wmu, ind.Lmu)
    wsig, _ = _order(pi @ np.log(np.array(ind.theta["sig2"])), ind.wsig, ind.Lsig)
    _cluster_image(axes[0], wmu, ind.Lmu, f"$w^\\mu$ (L$_\\mu$ = {ind.Lmu}),\npar moyenne "
                   "croissante", "Blues")
    _cluster_image(axes[1], wsig, ind.Lsig, f"$w^\\Sigma$ (L$_\\Sigma$ = {ind.Lsig}),\npar "
                   "variance croissante", "Oranges")
    lbm = d.loc["tied"]
    pi = np.array(lbm.theta["pi"])
    w, _ = _order(pi @ np.array(lbm.theta["mu"]), lbm.wmu, lbm.Lmu)
    _cluster_image(axes[2], w, lbm.Lmu, f"LBM classique (L = {lbm.Lmu}),\npar moyenne "
                   "croissante", "Greens")
    fig.suptitle(f"Fashion-MNIST (t-shirt / sandale), sous-échantillon {k} : groupes de "
                 "colonnes (pixels) des modèles choisis par l'ICL", color=INK_2, fontsize=14)
    fig.tight_layout()
    savefig(fig, FIGURES / "e5_column_clusters")
    plt.close(fig)


def figure_rho(sel, k=0):
    """Estimated law of (wmu, wsig): joint model vs product of margins of the paper's model."""
    use_style()
    d = sel[sel.subsample == k].set_index("family")
    panels = []
    for f, title in [("joint", "$\\hat\\rho$ loi jointe"),
                     ("independent", "$\\hat\\rho^\\mu\\,(\\hat\\rho^\\Sigma)^\\top$ "
                                     "indépendant (article)")]:
        r = d.loc[f]
        th = r.theta
        pi = np.array(th["pi"])
        _, rmu = _order(pi @ np.array(th["mu"]), r.wmu, r.Lmu)
        _, rsig = _order(pi @ np.log(np.array(th["sig2"])), r.wsig, r.Lsig)
        rho = (np.array(th["rho_joint"]) if f == "joint"
               else np.outer(th["rho_mu"], th["rho_sig"]))
        table = np.zeros_like(rho)
        table[np.ix_(rmu, rsig)] = rho          # rows / columns sorted by mean / variance
        panels.append((table, f"{title}\n(L$_\\mu$ = {r.Lmu}, L$_\\Sigma$ = {r.Lsig}, "
                              f"ICL = {r.icl:.0f})"))
    vmax = max(t.max() for t, _ in panels)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, (table, title) in zip(axes, panels):
        _heat(ax, table, title, vmax)
        for txt in ax.texts:
            txt.set_fontsize(10)
    axes[0].set_ylabel("groupe de colonnes par moyennes  $w^\\mu$ (moyenne croissante)")
    for ax in axes:
        ax.set_xlabel("groupe de colonnes par variances  $w^\\Sigma$ (variance croissante)")
    fig.suptitle(f"Fashion-MNIST, sous-échantillon {k} : loi estimée de $(w^\\mu, w^\\Sigma)$ "
                 "des modèles choisis par l'ICL", color=INK_2, fontsize=14)
    fig.tight_layout()
    savefig(fig, FIGURES / "e6d_rho")
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-subsamples", type=int, default=25)
    ap.add_argument("--n-jobs", type=int, default=default_n_jobs())
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    df = run(args.n_subsamples, args.n_jobs, args.force)
    table, sel = make_tables(df)
    (OUT / "table.md").write_text(table + "\n", encoding="utf-8")
    drop = ["wmu", "wsig", "theta"]
    df.drop(columns=drop, errors="ignore").to_csv(OUT / "all_fits.csv", index=False)
    sel.drop(columns=drop).to_csv(OUT / "selected.csv", index=False)
    print(table)
    figure_columns(sel)
    figure_rho(sel)
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
