"""E9 - Jester: classical LBM, the paper's model and the joint law (paper Sect. 5.2).

Data: Jester dataset 1 (Goldberg et al., 2001), file jester-data-1.xls, users who
rated all 100 jokes: exactly the 7200 x 100 matrix of the paper. Ratings in
[-10, 10], used raw (the paper's ICL values, about -2.03e6, are on that scale).

Jester is what suggested the joint law: the paper's model at G = 11, Lmu = Lsig = 6
occupies only 17 of the 36 combinations (wmu, wsig), and on a bounded scale a joke
with an extreme mean cannot have a large variance. Fitted models (sizes of the paper):

    lbm_6         classical LBM, G = 11, L = 6                     (paper: ICL -2 029 196)
    ind_11_6_6    the paper's model, G = 11, Lmu = Lsig = 6         (paper: ICL -2 027 419)
    joint_11_6_6  joint law, same sizes, + 1 chain started from ind_11_6_6
    ind_12_5_3    the paper's model at the sizes of its greedy search (paper: -2 027 378)
    joint_12_5_3  joint law, same sizes, + 1 chain started from ind_12_5_3
    lbm_K         classical LBM, G = 11, L = K = number of combinations occupied by
                  ind_11_6_6, + 1 chain started from those combinations

There is no ground truth: the models are compared by ICL, by the dependence between
wmu and wsig (number of occupied combinations and mutual information, against a
permutation baseline that keeps the margins and breaks the association), and by
the agreement (ARI) of their partitions. Each model is fitted ``--n-replicates``
times with independent seeds (5 chains each, SEM-Gibbs settings of E1 / E2, ECM
M-step), to show how much the conclusions depend on the run.

    python experiments/e9_jester.py                  # 5 replicates, ~15 min with 11 processes
    python experiments/e9_jester.py --n-replicates 1 # quick pilot

Data: data/jester/jester1.npz (written on the first run, not versioned; the first
run downloads jester-data-1.zip and needs ``xlrd`` to read the .xls file).
Outputs: results/e9/{table.md, all_fits.csv, fits/*.json},
         figures/e9_rho.{pdf,png}, figures/e9_jokes.{pdf,png}
"""

import argparse
import json
import urllib.request
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.lines import Line2D

from common import FIGURES, PAPER, RESULTS, ROOT, default_n_jobs, fmt, to_jsonable
from e6_joint_vs_independent import _heat
from pwcoclust import SEMGibbs, ari
from pwcoclust.plotting import INK_2, savefig, use_style
from pwcoclust.utils import contingency

EXP_ID = 9
OUT = RESULTS / "e9"
DATA_DIR = ROOT / "data" / "jester"
CACHE = DATA_DIR / "jester1.npz"
URL = "https://goldberg.berkeley.edu/jester-data/jester-data-1.zip"   # eigentaste.berkeley.edu is down
SEM_KWARGS = dict(n_burn=20, n_iter=100, n_final=20, n_init=5)
N_PERM = 2000

# key: (mode, G, Lmu, Lsig, fit it starts from, label)
MODELS = {
    "lbm_6": ("tied", 11, 6, 6, None, "LBM classique, L = 6"),
    "ind_11_6_6": ("independent", 11, 6, 6, None, "article, (6, 6)"),
    "ind_12_5_3": ("independent", 12, 5, 3, None, "article, (5, 3), G = 12"),
    "joint_11_6_6": ("joint", 11, 6, 6, "ind_11_6_6", "loi jointe, (6, 6)"),
    "joint_12_5_3": ("joint", 12, 5, 3, "ind_12_5_3", "loi jointe, (5, 3), G = 12"),
    "lbm_K": ("tied", 11, None, None, "ind_11_6_6", "LBM classique, L = K"),
}
PAPER_KEYS = {"lbm_6": "lbm_G11_L6", "ind_11_6_6": "pw_G11_L6_L6",
              "ind_12_5_3": "pw_greedy_G12_L5_L3"}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_jester():
    """7200 x 100 ratings of the users of jester-data-1.xls who rated every joke."""
    if not CACHE.exists():
        xls = DATA_DIR / "raw" / "jester-data-1.xls"
        if not xls.exists():
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            zpath = DATA_DIR / "jester-data-1.zip"
            if not zpath.exists():
                urllib.request.urlretrieve(URL, zpath)
            with zipfile.ZipFile(zpath) as zf:
                zf.extract("jester-data-1.xls", DATA_DIR / "raw")
        import xlrd   # only needed once, to build the cache
        sheet = xlrd.open_workbook(str(xls)).sheet_by_index(0)
        a = np.array([sheet.row_values(r) for r in range(sheet.nrows)], dtype=float)
        keep = a[:, 0] == 100        # column 0: number of jokes rated; 99 = not rated
        np.savez_compressed(CACHE, x=a[keep, 1:], user=np.flatnonzero(keep))
    return np.load(CACHE)["x"]


# --------------------------------------------------------------------------
# Fits: one JSON file per (replicate, model)
# --------------------------------------------------------------------------
def _path(rep, key):
    return OUT / "fits" / f"{key}_{rep:02d}.json"


def _read(rep, key):
    return json.loads(_path(rep, key).read_text(encoding="utf-8"))


def _combined(wmu, wsig, Lsig):
    """Combinations (wmu, wsig) relabelled 0..K-1."""
    return np.unique(np.asarray(wmu) * Lsig + np.asarray(wsig), return_inverse=True)[1]


def fit_model(rep, key):
    mode, G, Lmu, Lsig, source, _ = MODELS[key]
    x = load_jester()
    seed = np.random.SeedSequence(1000 * EXP_ID + rep).spawn(len(MODELS))[list(MODELS).index(key)]
    extra = None
    if source is not None:
        src = _read(rep, source)
        if mode == "tied":      # LBM with one column cluster per occupied combination
            w = _combined(src["wmu"], src["wsig"], src["Lsig"])
            Lmu = Lsig = int(w.max()) + 1
            extra = [(src["z"], w, w)]
        else:
            extra = [(src["z"], src["wmu"], src["wsig"])]
    fit = SEMGibbs(G, Lmu, Lsig, mode=mode, seed=seed, **SEM_KWARGS).fit(x, extra_starts=extra)
    row = dict(replicate=rep, model=key, mode=mode, G=G, Lmu=Lmu, Lsig=Lsig, icl=fit.icl,
               loglik=fit.loglik, n_params=fit.n_params, n_combined=fit.n_combined,
               time=fit.time, best_init=fit.best_init, n_chains=len(fit.init_logliks),
               icl_default_starts=(fit.icl - fit.loglik
                                   + fit.init_logliks[:SEM_KWARGS["n_init"]].max()),
               z=fit.z, wmu=fit.wmu, wsig=fit.wsig, theta=fit.theta)
    _path(rep, key).write_text(json.dumps(to_jsonable(row)), encoding="utf-8")


def run(n_rep, n_jobs, force):
    load_jester()   # download / convert once, before the workers start
    (OUT / "fits").mkdir(parents=True, exist_ok=True)
    stages = [[k for k, m in MODELS.items() if m[4] is None],
              [k for k, m in MODELS.items() if m[4] is not None]]
    for i, keys in enumerate(stages, 1):
        todo = [(r, k) for r in range(n_rep) for k in keys if force or not _path(r, k).exists()]
        print(f"[e9] stage {i}: {len(todo)} fits to run (n_jobs={n_jobs})")
        Parallel(n_jobs=n_jobs, verbose=5)(delayed(fit_model)(r, k) for r, k in todo)
    return pd.DataFrame([_read(r, k) for r in range(n_rep) for k in MODELS])


# --------------------------------------------------------------------------
# Dependence between wmu and wsig
# --------------------------------------------------------------------------
def mutual_information(table):
    """I(wmu; wsig) in nats of a joint probability table."""
    t = np.asarray(table, dtype=float)
    t = t / t.sum()
    outer = t.sum(1, keepdims=True) * t.sum(0, keepdims=True)
    nz = t > 0
    return float(np.sum(t[nz] * np.log(t[nz] / outer[nz])))


def mi_threshold(Lmu, Lsig, p):
    """MI above which the joint law pays its extra (Lmu-1)(Lsig-1) column proportions in ICL.

    The joint law gains about p * I in complete log-likelihood (the column labels) and
    pays (Lmu-1)(Lsig-1)/2 * log p more than the independent model (E6 e: 2 log p / p
    for Lmu = Lsig = 3).
    """
    return (Lmu - 1) * (Lsig - 1) * np.log(p) / (2 * p)


def dependence(r, rng):
    """Occupied combinations and MI of the column partitions of fit r, with a permutation
    baseline (wsig shuffled across columns: same margins, no association)."""
    wmu, wsig = np.asarray(r.wmu), np.asarray(r.wsig)
    obs_table = contingency(wmu, wsig, r.Lmu, r.Lsig)
    perm_comb, perm_mi = np.empty(N_PERM), np.empty(N_PERM)
    for b in range(N_PERM):
        ws = rng.permutation(wsig)
        perm_comb[b] = np.unique(wmu * r.Lsig + ws).size
        perm_mi[b] = mutual_information(contingency(wmu, ws, r.Lmu, r.Lsig))
    mi = mutual_information(obs_table)
    return dict(n_combined=r.n_combined, mi=mi,
                comb_perm=perm_comb.mean(), comb_lo=np.quantile(perm_comb, 0.025),
                comb_hi=np.quantile(perm_comb, 0.975),
                p_comb=(1 + np.sum(perm_comb <= r.n_combined)) / (N_PERM + 1),
                mi_perm=perm_mi.mean(), p_mi=(1 + np.sum(perm_mi >= mi)) / (N_PERM + 1),
                threshold=mi_threshold(r.Lmu, r.Lsig, len(wmu)))


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def make_tables(df):
    n_rep = df.replicate.nunique()
    best = df.loc[df.groupby("model")["icl"].idxmax()].set_index("model")
    ref = df[df.model == "ind_11_6_6"].set_index("replicate")["icl"]
    paper = PAPER["jester"]

    lines = [f"### E9 : Jester (7200 × 100), {n_rep} répétitions de chaque ajustement", "",
             "| Modèle | (G, Lμ, LΣ) | nb param. | ICL article | ICL ce dépôt (meilleure "
             "répétition) | ICL − ICL article (6, 6), même répétition | combinaisons occupées "
             "| temps (s) |", "|---|---|---|---|---|---|---|---|"]
    for key, (mode, G, *_rest, label) in MODELS.items():
        s = df[df.model == key].set_index("replicate")
        b = best.loc[key]
        sizes = (f"({G}, L = {b.Lmu})" if mode == "tied" else f"({G}, {b.Lmu}, {b.Lsig})")
        if key == "lbm_K" and s.Lmu.nunique() > 1:
            sizes += f" ; K = {', '.join(map(str, sorted(s.Lmu.unique())))}"
        p = paper.get(PAPER_KEYS.get(key), {})
        icl_paper = f"{p['icl']:,}".replace(",", " ") if p else "—"
        icl_here = f"{b.icl:,.0f}".replace(",", " ")
        gap = s.icl - ref.loc[s.index]
        gap_txt = fmt(gap.mean(), gap.std()) if key != "ind_11_6_6" else "0"
        lines.append(f"| {label} | {sizes} | {b.n_params} | {icl_paper} | {icl_here} | "
                     f"{gap_txt} | {b.n_combined} | {s.time.mean():.0f} |")

    lines += ["", "Moyenne (écart-type) sur les répétitions pour l'écart d'ICL ; ICL, nombre de "
                  "paramètres et combinaisons occupées de la meilleure répétition. « combinaisons "
                  "occupées » : couples (wμ, wΣ) distincts dans la partition finale (L pour le "
                  "LBM). Article : 17 combinaisons pour (11, 6, 6), 11 pour (12, 5, 3)."]

    # empty-cell trap of the joint model
    lines += ["", "**Départs du modèle joint.** Sans la chaîne partie de la solution du modèle "
                  "de l'article, ICL − ICL du modèle de l'article :"]
    for key in ("joint_11_6_6", "joint_12_5_3"):
        j = df[df.model == key].set_index("replicate")
        src = df[df.model == MODELS[key][4]].set_index("replicate")["icl"]
        cold = j.icl_default_starts - src.loc[j.index]
        warm = int((j.best_init == SEM_KWARGS["n_init"]).sum())
        lines.append(f"- {MODELS[key][5]} : {fmt(cold.mean(), cold.std())} ; la chaîne partie "
                     f"du modèle de l'article l'emporte sur {warm} / {n_rep} répétitions.")

    # dependence
    rng = np.random.default_rng(1000 * EXP_ID + 999)
    lines += ["", "### Dépendance entre wμ et wΣ (meilleure répétition)", "",
              "| Partition des colonnes | combinaisons occupées | sous indépendance "
              "(permutation, IC 95 %) | p | information mutuelle (nats) | sous indépendance "
              "| p | seuil ICL (Lμ−1)(LΣ−1) log p / 2p |", "|---|---|---|---|---|---|---|---|"]
    dep = {}
    for key in ("ind_11_6_6", "joint_11_6_6", "ind_12_5_3", "joint_12_5_3"):
        d = dep[key] = dependence(best.loc[key], rng)
        lines.append(f"| {MODELS[key][5]} | {d['n_combined']} | {d['comb_perm']:.1f} "
                     f"[{d['comb_lo']:.0f} ; {d['comb_hi']:.0f}] | {d['p_comb']:.3g} | "
                     f"{d['mi']:.3f} | {d['mi_perm']:.3f} | {d['p_mi']:.3g} | "
                     f"{d['threshold']:.3f} |")
    lines += ["", f"Permutation : wΣ est permuté entre les colonnes ({N_PERM} tirages), ce qui "
                  "garde les tailles des groupes et casse l'association. L'information mutuelle "
                  "est celle de la table de contingence (wμ, wΣ) / p de la partition finale. "
                  "Seuil : gain de log-vraisemblance complétée ≈ p · I contre pénalité "
                  "supplémentaire (Lμ−1)(LΣ−1)/2 · log p (voir E6 e)."]

    # agreement between models
    def a(k1, a1, k2, a2):
        return ari(np.asarray(best.loc[k1, a1]), np.asarray(best.loc[k2, a2]))

    comb = {k: _combined(best.loc[k, "wmu"], best.loc[k, "wsig"], best.loc[k, "Lsig"])
            for k in ("ind_11_6_6", "joint_11_6_6")}
    lines += ["", "### Accord entre les partitions (ARI, meilleure répétition)", "",
              "| Comparaison | lignes z | colonnes |", "|---|---|---|",
              f"| LBM L = 6 / article (6, 6) | {a('lbm_6', 'z', 'ind_11_6_6', 'z'):.3f} | "
              f"wμ : {a('lbm_6', 'wmu', 'ind_11_6_6', 'wmu'):.3f} ; "
              f"wΣ : {a('lbm_6', 'wmu', 'ind_11_6_6', 'wsig'):.3f} |",
              f"| loi jointe (6, 6) / article (6, 6) | "
              f"{a('joint_11_6_6', 'z', 'ind_11_6_6', 'z'):.3f} | "
              f"wμ : {a('joint_11_6_6', 'wmu', 'ind_11_6_6', 'wmu'):.3f} ; "
              f"wΣ : {a('joint_11_6_6', 'wsig', 'ind_11_6_6', 'wsig'):.3f} ; "
              f"combinées : {ari(comb['joint_11_6_6'], comb['ind_11_6_6']):.3f} |",
              f"| LBM L = K / article (6, 6) | {a('lbm_K', 'z', 'ind_11_6_6', 'z'):.3f} | "
              f"w / combinées : {ari(np.asarray(best.loc['lbm_K', 'wmu']), comb['ind_11_6_6']):.3f} |",
              f"| article (5, 3) / article (6, 6) | {a('ind_12_5_3', 'z', 'ind_11_6_6', 'z'):.3f} | "
              f"wμ : {a('ind_12_5_3', 'wmu', 'ind_11_6_6', 'wmu'):.3f} ; "
              f"wΣ : {a('ind_12_5_3', 'wsig', 'ind_11_6_6', 'wsig'):.3f} |"]
    return "\n".join(lines), best, dep


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _ranks(r):
    """Relabellings of wmu by increasing mean and of wsig by increasing variance
    (averaged over the row clusters, weighted by pi)."""
    th = r.theta
    pi = np.array(th["pi"])
    rmu = np.empty(r.Lmu, dtype=int)
    rmu[np.argsort(pi @ np.array(th["mu"]))] = np.arange(r.Lmu)
    rsig = np.empty(r.Lsig, dtype=int)
    rsig[np.argsort(pi @ np.log(np.array(th["sig2"])))] = np.arange(r.Lsig)
    return rmu, rsig


def figure_rho(best):
    """Law of (wmu, wsig) at (11, 6, 6): what the paper's model finds, what it assumes,
    and what the joint law estimates."""
    use_style()
    ind, joint = best.loc["ind_11_6_6"], best.loc["joint_11_6_6"]
    panels = []
    rmu, rsig = _ranks(ind)
    for table, title in [
            (contingency(np.asarray(ind.wmu), np.asarray(ind.wsig), ind.Lmu, ind.Lsig)
             / len(ind.wmu),
             f"partition du modèle de l'article\n({ind.n_combined} combinaisons occupées sur "
             f"{ind.Lmu * ind.Lsig})"),
            (np.outer(ind.theta["rho_mu"], ind.theta["rho_sig"]),
             f"loi supposée par l'article\n$\\hat\\rho^\\mu\\,(\\hat\\rho^\\Sigma)^\\top$ "
             f"(ICL = {ind.icl:,.0f})".replace(",", " "))]:
        t = np.zeros_like(table)
        t[np.ix_(rmu, rsig)] = table
        panels.append((t, title))
    rmu, rsig = _ranks(joint)
    t = np.zeros((joint.Lmu, joint.Lsig))
    t[np.ix_(rmu, rsig)] = np.array(joint.theta["rho_joint"])
    panels.append((t, f"loi jointe estimée $\\hat\\rho$\n(ICL = {joint.icl:,.0f})"
                      .replace(",", " ")))
    vmax = max(t.max() for t, _ in panels)
    fig, axes = plt.subplots(1, 3, figsize=(19, 7))
    for ax, (table, title) in zip(axes, panels):
        _heat(ax, table, title, vmax)
        for txt in ax.texts:
            txt.set_fontsize(10)
        ax.set_xlabel("groupe $w^\\Sigma$ (variance croissante)")
    axes[0].set_ylabel("groupe $w^\\mu$ (moyenne croissante)")
    fig.suptitle("Jester (7200 × 100), G = 11, L$_\\mu$ = L$_\\Sigma$ = 6 : loi de "
                 "$(w^\\mu, w^\\Sigma)$ sur les 100 blagues", color=INK_2, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    savefig(fig, FIGURES / "e9_rho")
    plt.close(fig)


def figure_jokes(best, x):
    """Each joke at (mean rating, variance of its ratings), coloured by its wmu group and
    by its wsig group in the paper's model."""
    use_style()
    ind = best.loc["ind_11_6_6"]
    rmu, rsig = _ranks(ind)
    m, v = x.mean(0), x.var(0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, labels, L, cmap, name, title in [
            (axes[0], rmu[np.asarray(ind.wmu)], ind.Lmu, "Blues", "\\mu",
             "groupes par moyennes $w^\\mu$"),
            (axes[1], rsig[np.asarray(ind.wsig)], ind.Lsig, "Oranges", "\\Sigma",
             "groupes par variances $w^\\Sigma$")]:
        colors = plt.get_cmap(cmap)(np.linspace(0.3, 0.95, L))
        ax.scatter(m, v, c=colors[labels], s=60, edgecolors="white", linewidths=1)
        ax.set_title(title)
        ax.set_xlabel("note moyenne de la blague")
        handles = [Line2D([], [], ls="", marker="o", ms=8, mfc=colors[l], mec="white",
                          label=f"${name}_{l + 1}$") for l in range(L)]
        ax.legend(handles=handles, loc="upper right", fontsize=11, ncol=2,
                  title="du plus bas au plus haut", title_fontsize=10)
    axes[0].set_ylabel("variance des notes de la blague")
    r = f"{np.corrcoef(np.abs(m), v)[0, 1]:.2f}".replace(".", ",")
    fig.suptitle("Jester : les 100 blagues, partitions du modèle de l'article (11, 6, 6). "
                 f"Corrélation entre |moyenne| et variance : {r}", color=INK_2, fontsize=14)
    fig.tight_layout()
    savefig(fig, FIGURES / "e9_jokes")
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-replicates", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=default_n_jobs())
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    df = run(args.n_replicates, args.n_jobs, args.force)
    table, best, _ = make_tables(df)
    (OUT / "table.md").write_text(table + "\n", encoding="utf-8")
    df.drop(columns=["z", "wmu", "wsig", "theta"]).to_csv(OUT / "all_fits.csv", index=False)
    print(table)
    figure_rho(best)
    figure_jokes(best, load_jester())
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
