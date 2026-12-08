"""E6 (c) - Selection of the sizes and of the structure by ICL-BIC, sparse joint law.

E6 (a, b) fixes (G, Lmu, Lsig) at the true values. Here they are selected by
ICL-BIC, separately in three families of models, on the 20 datasets of E6
scenario (a) hard (same data seeds: n = 100, p = 200, G = 3, Lmu = Lsig = 3,
4 occupied (wmu, wsig) cells out of 9, means divided by 2):

    independent  the paper's model (alternate column sampler), (G, Lmu, Lsig) in {2,3,4}^3
    joint        joint law of (wmu_j, wsig_j) (pair sampler),   (G, Lmu, Lsig) in {2,3,4}^3
    tied         classical Gaussian LBM, one column partition,  G in {2,3,4}, L in {2,...,6}

The LBM is a serious competitor: with L = 4 column clusters it represents the
4 occupied combinations exactly (each with its own means and variances), at
the cost of 2 * G * 4 = 24 block parameters instead of G * (3 + 3) = 18.

Column partitions are compared through the *combined* partition (the couple
(wmu_j, wsig_j), or w_j for the LBM), which all three families estimate; the
truth has 4 combined clusters. SEM-Gibbs settings of E6 (20 + 100 + 20
iterations, 5 chains, ECM M-step).

``--scenario b_indep`` runs the same selection on the datasets of E6 scenario
(b) (Simulation 1, where independence holds: true sizes (3, 2, 3), 6 occupied
combinations, i.e. an LBM with L = 6); there the paper's model should win.

    python experiments/e6c_selection.py                       # scenario (a) hard, 20 datasets
    python experiments/e6c_selection.py --scenario b_indep    # scenario (b)
    python experiments/e6c_selection.py --n-datasets 1        # quick pilot

Outputs: results/e6c/ (scenario (a) hard) or results/e6c_b_indep/:
         {table.md, all_fits.csv, selected.csv, datasets/*.json},
         figures/e6c_selection.{pdf,png} or figures/e6c_selection_b_indep.{pdf,png}
"""

import argparse
import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import FIGURES, RESULTS, default_n_jobs, fmt, seeds, to_jsonable
from e6_joint_vs_independent import EXP_ID, SCENARIOS, SEM_KWARGS
from pwcoclust import ari, simulate
from pwcoclust.plotting import INK_2, ROW_COLORS, savefig, use_style
from pwcoclust.selection import exhaustive

G_VALUES, L_VALUES = [2, 3, 4], [2, 3, 4]
TIED_L_VALUES = {"a_creux": [2, 3, 4, 5, 6], "b_indep": [2, 3, 4, 5, 6, 7, 8]}   # truth inside
SETTINGS = {   # scenario: (output name, label, true (G, Lmu, Lsig), true LBM L, description)
    "a_creux": ("e6c", "scénario (a) difficile", (3, 3, 3), 4,
                "G = 3, Lμ = LΣ = 3 avec 4 combinaisons occupées, soit un LBM à L = 4 "
                "groupes de colonnes"),
    "b_indep": ("e6c_b_indep", "scénario (b), indépendance vraie (Sim. 1)", (3, 2, 3), 6,
                "G = 3, Lμ = 2, LΣ = 3, loi produit (les 6 combinaisons occupées), soit un "
                "LBM à L = 6 groupes de colonnes"),
}
FAMILY_MODES = {"independent": ("independent", "indépendant (article)"),
                "joint": ("joint", "joint"), "tied": ("tied", "LBM classique")}
SCENARIO = OUT = FAMILIES = None   # set by configure()


def configure(scenario):
    """Set the module-level scenario, output folder and grids (also in joblib workers)."""
    global SCENARIO, OUT, FAMILIES
    name, _, true, true_L, _ = SETTINGS[scenario]
    SCENARIO, OUT = scenario, RESULTS / name
    FAMILIES = {   # name: (mode, Lmu grid, Lsig grid, label, true sizes)
        f: (mode, TIED_L_VALUES[scenario] if f == "tied" else L_VALUES,
            TIED_L_VALUES[scenario] if f == "tied" else L_VALUES, label,
            (true[0], true_L, true_L) if f == "tied" else true)
        for f, (mode, label) in FAMILY_MODES.items()}


configure("a_creux")


def pair_labels(wmu, wsig, Lsig):
    return np.asarray(wmu) * Lsig + np.asarray(wsig)


# --------------------------------------------------------------------------
# One dataset, one family: the whole grid
# --------------------------------------------------------------------------
def fit_family(scenario, k, family, path):
    configure(scenario)
    data_seed, _ = seeds(EXP_ID, k)          # same data as E6, same scenario
    sim = simulate(seed=data_seed, **SCENARIOS[SCENARIO])
    true_pair = pair_labels(sim.wmu, sim.wsig, SETTINGS[SCENARIO][2][2])
    # 4th stream of dataset k (E6 uses the first three), one child per family
    fam_seeds = np.random.SeedSequence(1000 * EXP_ID + k).spawn(4)[3].spawn(len(FAMILIES))
    i = list(FAMILIES).index(family)
    mode, Lmu_values, Lsig_values, _, _ = FAMILIES[family]
    res = exhaustive(sim.x, G_VALUES, Lmu_values, Lsig_values, mode=mode, seed=fam_seeds[i],
                     keep_fits=True, **SEM_KWARGS)
    rows = []
    for r in res.itertuples(index=False):
        fit = r.fit
        rows.append(dict(dataset=k, family=family, G=r.G, Lmu=r.Lmu, Lsig=r.Lsig, icl=r.icl,
                         loglik=r.loglik, n_params=r.n_params, n_combined=r.n_combined,
                         time=r.time, ari_r=ari(sim.z, fit.z), ari_cmu=ari(sim.wmu, fit.wmu),
                         ari_csig=ari(sim.wsig, fit.wsig),
                         ari_cpair=ari(true_pair, pair_labels(fit.wmu, fit.wsig, r.Lsig)),
                         rho_joint=fit.theta.get("rho_joint")))
    path.write_text(json.dumps(to_jsonable(rows), indent=1), encoding="utf-8")


def run(n_datasets, n_jobs, force):
    ds_dir = OUT / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, f, ds_dir / f"{f}_{k:02d}.json") for k in range(n_datasets) for f in FAMILIES]
    todo = [job for job in jobs if force or not job[2].exists()]
    print(f"[{OUT.name}] {len(jobs) - len(todo)} (dataset, family) grids done, {len(todo)} to "
          f"run (n_jobs={n_jobs})")
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(fit_family)(SCENARIO, *job) for job in todo)
    return pd.DataFrame([row for job in jobs
                         for row in json.loads(job[2].read_text(encoding="utf-8"))])


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
METRICS = {"icl_gap": "ICL − ICL joint choisi", "n_params": "nb param.",
           "n_combined": "combinaisons occupées", "ari_r": "ARI lignes", "ari_cmu": "ARI μ",
           "ari_csig": "ARI Σ", "ari_cpair": "ARI colonnes combinées"}


def sizes(row, family):
    if family == "tied":
        return f"(G = {row.G}, L = {row.Lmu})"
    return f"({row.G}, {row.Lmu}, {row.Lsig})"


def cell(s):
    if s.name.startswith("ari"):
        return f"{s.mean():.3f} ({s.std():.3f})"
    return fmt(s.mean(), s.std())


def metric_table(d, ref_icl):
    d = d.assign(icl_gap=d.icl.to_numpy() - ref_icl.loc[d.dataset].to_numpy())
    lines = ["| Famille | " + " | ".join(METRICS.values()) + " |",
             "|---|" + "---|" * len(METRICS)]
    for f, (_, _, _, label, _) in FAMILIES.items():
        df = d[d.family == f]
        lines.append(f"| {label} | " + " | ".join(cell(df[c]) for c in METRICS) + " |")
    return lines


def make_tables(df):
    n_ds = df.dataset.nunique()
    sel = df.loc[df.groupby(["dataset", "family"])["icl"].idxmax()].reset_index(drop=True)
    ref_icl = sel[sel.family == "joint"].set_index("dataset")["icl"]
    winner = sel.loc[sel.groupby("dataset")["icl"].idxmax(), "family"]

    lines = [f"### Tailles choisies par l'ICL dans chaque famille ({n_ds} jeux, "
             f"{SETTINGS[SCENARIO][1]})", "",
             "| Famille | grille | tailles choisies (nb de jeux) | vraies tailles choisies |",
             "|---|---|---|---|"]
    for f, (_, Lmu_values, Lsig_values, label, true) in FAMILIES.items():
        s = sel[sel.family == f]
        counts = Counter(sizes(r, f) for r in s.itertuples())
        chosen = " ; ".join(f"{k} : {v}" for k, v in counts.most_common())
        n_true = int(((s.G == true[0]) & (s.Lmu == true[1]) & (s.Lsig == true[2])).sum())
        size_grid = (f"G ∈ {{2, 3, 4}}, L ∈ {{{', '.join(map(str, Lmu_values))}}}"
                     if f == "tied" else "(G, Lμ, LΣ) ∈ {2, 3, 4}³")
        lines.append(f"| {label} | {size_grid} | {chosen} | {n_true} / {n_ds} "
                     f"{sizes(pd.Series(dict(G=true[0], Lmu=true[1], Lsig=true[2])), f)} |")
    lines += ["", f"Tailles notées (G, Lμ, LΣ) ; vraie structure : {SETTINGS[SCENARIO][4]}.", "",
              "### Modèle choisi dans chaque famille", ""]
    lines += metric_table(sel, ref_icl)
    wins = Counter(winner)
    lines += ["", "Meilleur ICL toutes familles confondues : "
              + " ; ".join(f"{FAMILIES[f][3]} **{wins.get(f, 0)} / {n_ds}**" for f in FAMILIES)
              + ".", ""]

    true_rows = pd.concat([df[(df.family == f) & (df.G == t[0]) & (df.Lmu == t[1])
                              & (df.Lsig == t[2])] for f, (*_, t) in FAMILIES.items()])
    lines += ["### Pour référence : chaque famille aux vraies tailles", "",
              f"Indépendant et joint en {FAMILIES['joint'][4]}, LBM en "
              f"(G = {FAMILIES['tied'][4][0]}, L = {FAMILIES['tied'][4][1]}). L'écart d'ICL est "
              "toujours mesuré par rapport au modèle joint *choisi* sur le même jeu.", ""]
    lines += metric_table(true_rows, ref_icl)
    lines += ["", "Moyenne (écart-type) sur les jeux. « ARI colonnes combinées » : ARI entre la "
                  "partition des colonnes par couple (wμ_j, wΣ_j) (ou w_j pour le LBM) et la "
                  "vraie partition en combinaisons ; c'est la seule partition des colonnes que "
                  "les trois familles estiment toutes. « combinaisons occupées » : nombre de "
                  "couples (wμ, wΣ) distincts dans la partition finale (L pour le LBM)."]
    return "\n".join(lines), sel


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def figure(sel):
    use_style()
    ref = sel[sel.family == "joint"].set_index("dataset")["icl"]
    sel = sel.assign(icl_gap=sel.icl.to_numpy() - ref.loc[sel.dataset].to_numpy())
    colors = {"independent": INK_2, "joint": ROW_COLORS[0], "tied": ROW_COLORS[1]}
    panels = [("icl_gap", "ICL − ICL du joint choisi"), ("ari_cmu", "ARI colonnes (μ)"),
              ("ari_cpair", "ARI colonnes combinées")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    rng = np.random.default_rng(0)   # horizontal jitter only
    for ax, (metric, title) in zip(axes, panels):
        for i, f in enumerate(FAMILIES):
            vals = sel[sel.family == f][metric].to_numpy()
            c = colors[f]
            ax.boxplot(vals, positions=[i], widths=0.55, showfliers=False,
                       medianprops=dict(color=c, lw=2), boxprops=dict(color=c),
                       whiskerprops=dict(color=c), capprops=dict(color=c))
            ax.scatter(i + rng.uniform(-0.15, 0.15, vals.size), vals, s=18, color=c, alpha=0.6,
                       linewidth=0)
        ax.set_xticks(range(len(FAMILIES)), [lab for _, _, _, lab, _ in FAMILIES.values()])
        ax.set_title(title)
    axes[0].axhline(0, color=INK_2, lw=0.8, ls=":")
    label = SETTINGS[SCENARIO][1]
    fig.suptitle(f"{label[0].upper() + label[1:]}, tailles choisies par l'ICL dans chaque "
                 f"famille ({sel.dataset.nunique()} jeux, un point par jeu)", color=INK_2,
                 fontsize=14)
    fig.tight_layout()
    savefig(fig, FIGURES / OUT.name.replace("e6c", "e6c_selection"))
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=list(SETTINGS), default="a_creux")
    ap.add_argument("--n-datasets", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=default_n_jobs())
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    configure(args.scenario)

    df = run(args.n_datasets, args.n_jobs, args.force)
    table, sel = make_tables(df)
    (OUT / "table.md").write_text(table + "\n", encoding="utf-8")
    df.drop(columns=["rho_joint"]).to_csv(OUT / "all_fits.csv", index=False)
    sel.drop(columns=["rho_joint"]).to_csv(OUT / "selected.csv", index=False)
    print(table)
    figure(sel)
    print(f"figure written to {FIGURES}")


if __name__ == "__main__":
    main()
