"""E3 - Model selection with ICL-BIC on Simulation 3 (paper Sect. 4.2, Table 5).

n = 2000, p = 500, true sizes G = Lmu = Lsig = 3. Exhaustive search over
(G, Lmu, Lsig) in {2, 3, 4}^3 (27 models per dataset), model of the paper
(independent mode, alternate column sampler, M-step of the paper), same
SEM-Gibbs settings as E1 / E2 (20 + 100 + 20 iterations, 5 chains). The
selected model is the one with the largest ICL-BIC.

Reduced version (PLAN.md): 10 datasets instead of 50, no greedy search
(Simulation 4, Table 6). ``--n-datasets 50`` gives the full protocol; finished
fits are kept, so the run can be extended without recomputing.

    python experiments/e3_sim3_selection.py                   # 10 datasets
    python experiments/e3_sim3_selection.py --n-datasets 1    # quick pilot

Outputs: results/e3/{table.md, all_fits.csv, selected.csv, fits/*.json},
         figures/e3_icl_gap.{pdf,png}
"""

import argparse
import json
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (FIGURES, PAPER, RESULTS, SIMULATIONS, default_n_jobs, fmt, seeds,
                    to_jsonable)
from pwcoclust import SEMGibbs, ari, simulate
from pwcoclust.plotting import INK_2, ROW_COLORS, savefig, use_style

EXP_ID, SIM_KEY = 3, "sim3"
VALUES = [2, 3, 4]
GRID = list(product(VALUES, VALUES, VALUES))       # (G, Lmu, Lsig)
TRUE = (3, 3, 3)
SEM_KWARGS = dict(mode="independent", n_burn=20, n_iter=100, n_final=20, n_init=5,
                  m_rule="paper")
OUT = RESULTS / "e3"


def model_labels(d, sep=", "):
    """'(G, Lmu, Lsig)' for each row (row-wise apply would turn the sizes into floats)."""
    return ("(" + d.G.astype(int).astype(str) + sep + d.Lmu.astype(int).astype(str) + sep
            + d.Lsig.astype(int).astype(str) + ")")


def fit_one(k, i, path):
    """Dataset k, grid point i: fit, ARI against the truth, write one JSON file."""
    data_seed, algo_seed = seeds(EXP_ID, k)
    sim = simulate(seed=data_seed, **SIMULATIONS[SIM_KEY])
    G, Lmu, Lsig = GRID[i]
    # one child per grid point, as selection.exhaustive does: independent of n_jobs
    fit = SEMGibbs(G, Lmu, Lsig, seed=algo_seed.spawn(len(GRID))[i], **SEM_KWARGS).fit(sim.x)
    row = dict(dataset=k, G=G, Lmu=Lmu, Lsig=Lsig, icl=fit.icl, loglik=fit.loglik,
               n_params=fit.n_params, time=fit.time, n_empty=fit.n_empty,
               best_init=fit.best_init, ari_r=ari(sim.z, fit.z), ari_cmu=ari(sim.wmu, fit.wmu),
               ari_csig=ari(sim.wsig, fit.wsig), config=SEM_KWARGS)
    path.write_text(json.dumps(to_jsonable(row), indent=1), encoding="utf-8")


def run(n_datasets, n_jobs, force):
    fit_dir = OUT / "fits"
    fit_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, i, fit_dir / f"ds{k:02d}_G{G}_Lmu{Lmu}_Lsig{Lsig}.json")
            for k in range(n_datasets) for i, (G, Lmu, Lsig) in enumerate(GRID)]
    todo = [job for job in jobs if force or not job[2].exists()]
    print(f"[e3] {len(jobs) - len(todo)} fits done, {len(todo)} to run "
          f"({n_datasets} datasets x {len(GRID)} models, n_jobs={n_jobs})")
    # largest models first: better load balancing at the end of the run
    todo.sort(key=lambda job: -np.prod(GRID[job[1]]))
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(fit_one)(*job) for job in todo)
    rows = [json.loads(job[2].read_text(encoding="utf-8")) for job in jobs]
    return pd.DataFrame(rows).drop(columns=["config"])


# --------------------------------------------------------------------------
def make_table(df):
    n_ds = df.dataset.nunique()
    sel = df.loc[df.groupby("dataset")["icl"].idxmax()].reset_index(drop=True)
    true = df[(df.G == TRUE[0]) & (df.Lmu == TRUE[1]) & (df.Lsig == TRUE[2])].set_index("dataset")
    sel["icl_gap_true"] = sel.icl.to_numpy() - true.loc[sel.dataset, "icl"].to_numpy()

    paper = PAPER["sim3_selection"]
    lines = [f"### Tailles choisies par l'ICL-BIC, Simulation 3 (vraies tailles G = Lμ = LΣ = 3)",
             "", "Nombre de jeux où chaque valeur est choisie, recherche exhaustive sur "
             "(G, Lμ, LΣ) ∈ {2, 3, 4}³ (27 modèles par jeu).", "",
             f"| | Article : 2 / 3 / 4 (50 jeux) | Ce dépôt : 2 / 3 / 4 ({n_ds} jeux) |",
             "|---|---|---|"]
    for key, label in [("G", "G"), ("Lmu", "Lμ"), ("Lsig", "LΣ")]:
        ours = [int((sel[key] == v).sum()) for v in VALUES]
        lines.append(f"| {label} | {' / '.join(map(str, paper[key]))} | "
                     f"{' / '.join(map(str, ours))} |")
    n_exact = int(((sel.G == 3) & (sel.Lmu == 3) & (sel.Lsig == 3)).sum())
    chosen = model_labels(sel).value_counts()
    lines += ["", f"Modèle exact (3, 3, 3) choisi : **{n_exact} / {n_ds}** jeux. Modèles choisis : "
              + " ; ".join(f"{m} : {c}" for m, c in chosen.items()) + ".", ""]

    # runner-up: how far the second-best model is (a small margin = a fragile choice)
    second = (df.sort_values("icl", ascending=False).groupby("dataset").nth(1)
              .set_index("dataset"))
    margin = sel.set_index("dataset").icl - second.icl
    runner = model_labels(second).value_counts()
    time_ds = df.groupby("dataset").time.sum()
    lines += ["| | moyenne (écart-type) |", "|---|---|",
              f"| ARI lignes, modèle choisi | {sel.ari_r.mean():.3f} ({sel.ari_r.std():.3f}) |",
              f"| ARI colonnes (μ), modèle choisi | {sel.ari_cmu.mean():.3f} "
              f"({sel.ari_cmu.std():.3f}) |",
              f"| ARI colonnes (Σ), modèle choisi | {sel.ari_csig.mean():.3f} "
              f"({sel.ari_csig.std():.3f}) |",
              f"| écart d'ICL entre le 1er et le 2e modèle | {fmt(margin.mean(), margin.std())} |",
              f"| temps d'une recherche exhaustive (27 modèles × 5 chaînes, s, un cœur) | "
              f"{fmt(time_ds.mean(), time_ds.std())} |",
              f"| temps d'un modèle (5 chaînes, s) | {fmt(df.time.mean(), df.time.std())} |",
              "", "Deuxième modèle le plus fréquent : "
              + " ; ".join(f"{m} : {c}" for m, c in runner.items()) + ".",
              "", "Article : 50 jeux ; ici version réduite à "
              f"{n_ds} jeux (PLAN.md), même plan de simulation, même étape M (`m_rule=\"paper\"`), "
              "20 + 100 + 20 itérations, 5 chaînes par modèle (première initialisée par k-means). "
              "L'article ne donne ni le nombre de départs ni les temps de calcul."]
    return "\n".join(lines), sel


def figure(df):
    """ICL of every model minus ICL of the true model (3, 3, 3), one point per dataset."""
    use_style()
    true = df[(df.G == 3) & (df.Lmu == 3) & (df.Lsig == 3)].set_index("dataset").icl
    d = df.assign(gap=df.icl.to_numpy() - true.loc[df.dataset].to_numpy(),
                  model=model_labels(df, sep=","))
    order = d.groupby("model").gap.median().sort_values(ascending=False).index
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(16, 5.5))
    for x, m in enumerate(order):
        vals = d[d.model == m].gap.to_numpy()
        under = any(int(a) < 3 for a in m.strip("()").split(","))
        c = ROW_COLORS[1] if under else ROW_COLORS[0]
        if m == "(3,3,3)":
            c = INK_2
        ax.scatter(x + rng.uniform(-0.2, 0.2, vals.size), vals, s=20, color=c, alpha=0.7,
                   linewidth=0)
    ax.axhline(0, color=INK_2, lw=0.8, ls=":")
    ax.set_yscale("symlog", linthresh=100)
    ax.set_xticks(range(len(order)), order, rotation=60)
    ax.set_xlabel("modèle (G, Lμ, LΣ)")
    ax.set_ylabel("ICL − ICL du vrai modèle (3, 3, 3)")
    ax.scatter([], [], color=ROW_COLORS[0], label="toutes tailles ≥ 3 (sur-paramétré)")
    ax.scatter([], [], color=ROW_COLORS[1], label="au moins une taille = 2 (sous-paramétré)")
    ax.legend(loc="lower left", frameon=False)
    ax.set_title(f"Simulation 3 : ICL des 27 modèles relativement au vrai modèle "
                 f"({df.dataset.nunique()} jeux, un point par jeu ; échelle symlog)",
                 color=INK_2, fontsize=14)
    fig.tight_layout()
    savefig(fig, FIGURES / "e3_icl_gap")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-datasets", type=int, default=10)
    ap.add_argument("--n-jobs", type=int, default=default_n_jobs())
    ap.add_argument("--force", action="store_true", help="recompute every fit")
    args = ap.parse_args()

    df = run(args.n_datasets, args.n_jobs, args.force)
    table, sel = make_table(df)
    (OUT / "table.md").write_text(table + "\n", encoding="utf-8")
    df.to_csv(OUT / "all_fits.csv", index=False)
    sel.to_csv(OUT / "selected.csv", index=False)
    print(table)
    figure(df)
    print(f"figure written to {FIGURES}")


if __name__ == "__main__":
    main()
