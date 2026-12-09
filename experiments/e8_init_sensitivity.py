"""E8 - Sensitivity to the starting partition (the paper does not describe it).

On the datasets of E2 (Simulation 2, same data seeds), single SEM-Gibbs chains
(20 + 100 + 20 iterations, M-step of the paper) are started from three kinds of
partitions:

    random         uniform labels (30 chains per dataset)
    kmeans         the package default: k-means on the rows -> z, then k-means of
                   the columns on their within-row-cluster mean profiles -> wmu and
                   log-variance profiles -> wsig (10 chains, different k-means seeds)
    kmeans_rawvar  same z and wmu, but wsig from k-means on the raw (log) variance
                   of each column, which mixes the row clusters (10 chains)

For each chain: quality of the start (ARI against the truth), final complete
log-likelihood, its gap to the best chain of the dataset, final ARIs, number of
rejected draws (empty clusters). The PLAN asked for one dataset; chains are cheap,
so the default is 10 datasets. ``--sim sim1`` runs the same on the data of E1.

    python experiments/e8_init_sensitivity.py                 # Simulation 2, 10 datasets
    python experiments/e8_init_sensitivity.py --sim sim1      # Simulation 1

Outputs: results/e8/ (or results/e8_sim1/): {table.md, chains.csv, datasets/*.json},
         figures/e8_init.{pdf,png} (or figures/e8_init_sim1.{pdf,png})
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (FIGURES, RESULTS, SIMULATIONS, default_n_jobs, dims, fmt, seeds,
                    to_jsonable)
from pwcoclust import SEMGibbs, ari, simulate
from pwcoclust.init import _kmeans, column_profiles, kmeans_init, random_init
from pwcoclust.plotting import INK_2, ROW_COLORS, savefig, use_style

EXP_ID = 8
DATA_EXP = {"sim1": 1, "sim2": 2}          # data of E1 / E2
SEM_KWARGS = dict(n_burn=20, n_iter=100, n_final=20, n_init=1, m_rule="paper")
STARTS = {   # kind: (number of chains, label)
    "random": (30, "aléatoire"),
    "kmeans": (10, "k-means, profils intra-groupe"),
    "kmeans_rawvar": (10, "k-means, variance brute"),
}
GAP_SAME = 10.0   # a chain within this of the best log-likelihood found the same maximum
FROZEN = 1000     # rejected draws: (max_resample + 1) per draw, about 11 x 120 if every draw fails


def kmeans_rawvar_init(x, G, Lmu, Lsig, rng):
    """As kmeans_init, but wsig from k-means on the log-variance of each whole column."""
    z = _kmeans(x, G, rng)
    means, _ = column_profiles(x, z, G)
    return z, _kmeans(means, Lmu, rng), _kmeans(np.log(x.var(axis=0))[:, None], Lsig, rng)


def start_partition(kind, x, G, Lmu, Lsig, rng):
    if kind == "random":
        return random_init(*x.shape, G, Lmu, Lsig, "independent", rng)
    if kind == "kmeans":
        return kmeans_init(x, G, Lmu, Lsig, "independent", rng)
    return kmeans_rawvar_init(x, G, Lmu, Lsig, rng)


def run_dataset(sim_key, k, path):
    """All the chains of dataset k (one JSON file)."""
    data_seed, _ = seeds(DATA_EXP[sim_key], k)
    sim = simulate(seed=data_seed, **SIMULATIONS[sim_key])
    G, Lmu, Lsig = dims(sim_key)
    algo = np.random.SeedSequence([1000 * EXP_ID + k, DATA_EXP[sim_key]])
    rows = []
    kind_seeds = algo.spawn(len(STARTS))
    for (kind, (n_chains, _)), ks in zip(STARTS.items(), kind_seeds):
        for c, s in enumerate(ks.spawn(n_chains)):
            s_start, s_chain = s.spawn(2)
            z0, wmu0, wsig0 = start_partition(kind, sim.x, G, Lmu, Lsig,
                                              np.random.default_rng(s_start))
            fit = SEMGibbs(G, Lmu, Lsig, seed=s_chain, **SEM_KWARGS).fit(
                sim.x, init_partition=(z0, wmu0, wsig0))
            rows.append(dict(
                dataset=k, kind=kind, chain=c,
                start_ari_r=ari(sim.z, z0), start_ari_cmu=ari(sim.wmu, wmu0),
                start_ari_csig=ari(sim.wsig, wsig0),
                loglik=fit.loglik, ari_r=ari(sim.z, fit.z), ari_cmu=ari(sim.wmu, fit.wmu),
                ari_csig=ari(sim.wsig, fit.wsig), n_empty=fit.n_empty,
                n_switches=fit.n_switches, time=fit.time,
                trace_loglik=fit.trace["loglik"]))
    path.write_text(json.dumps(to_jsonable(rows)), encoding="utf-8")


def run(sim_key, out, n_datasets, n_jobs, force):
    ds_dir = out / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, ds_dir / f"dataset_{k:02d}.json") for k in range(n_datasets)]
    todo = [job for job in jobs if force or not job[1].exists()]
    print(f"[{out.name}] {len(jobs) - len(todo)} datasets done, {len(todo)} to run "
          f"(n_jobs={n_jobs})")
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_dataset)(sim_key, *job) for job in todo)
    df = pd.DataFrame([r for _, path in jobs
                       for r in json.loads(path.read_text(encoding="utf-8"))])
    df["gap"] = df.groupby("dataset").loglik.transform("max") - df.loglik
    df["same_max"] = df.gap <= GAP_SAME
    return df


# --------------------------------------------------------------------------
def make_table(df, sim_key):
    n_ds = df.dataset.nunique()
    cols = {"start_ari_r": "ARI départ lignes", "start_ari_cmu": "ARI départ μ",
            "start_ari_csig": "ARI départ Σ", "ari_r": "ARI final lignes",
            "ari_cmu": "ARI final μ", "ari_csig": "ARI final Σ"}
    lines = [f"### Sensibilité au départ, {sim_key.replace('sim', 'Simulation ')} "
             f"({n_ds} jeux, chaînes uniques de 20 + 100 + 20 itérations)", "",
             "| Départ | chaînes | au meilleur maximum | écart de log-vrais. (si raté) | "
             + " | ".join(cols.values()) + " | tirages rejetés (groupe vide) |",
             "|---|---|---|---|" + "---|" * len(cols) + "---|"]
    for kind, (_, label) in STARTS.items():
        d = df[df.kind == kind]
        miss = d[~d.same_max].gap
        miss_txt = (f"médiane {miss.median():.0f}, max {miss.max():.0f}" if len(miss) else "—")
        lines.append(f"| {label} | {len(d)} | {int(d.same_max.sum())} / {len(d)} "
                     f"({100 * d.same_max.mean():.0f} %) | {miss_txt} | "
                     + " | ".join(f"{d[c].mean():.3f}" for c in cols)
                     + f" | {fmt(d.n_empty.mean(), d.n_empty.std())} |")
    per_ds = df.groupby(["dataset", "kind"]).same_max.mean().unstack()
    lines += ["", f"« au meilleur maximum » : log-vraisemblance complétée finale à moins de "
              f"{GAP_SAME:.0f} de la meilleure chaîne du même jeu (toutes catégories confondues). "
              "ARI : moyennes sur les chaînes. Tirages rejetés : moyenne (écart-type) par chaîne.",
              "", "Part des chaînes au meilleur maximum, par jeu :", "",
              "| jeu | " + " | ".join(STARTS[k][1] for k in STARTS) + " |",
              "|---|" + "---|" * len(STARTS)]
    for k, r in per_ds.iterrows():
        lines.append(f"| {k} | " + " | ".join(f"{r[kind]:.2f}" for kind in STARTS) + " |")
    # Why chains fail: (i) the k-means row partition merges two clusters; (ii) the
    # empty-cluster guard rejects every draw and the chain stops moving.
    km = df[df.kind != "random"]
    bad_rows = km.start_ari_r <= 0.5
    frozen = df.n_empty >= FROZEN
    lines += ["", "Départs k-means selon la qualité de la partition des lignes de départ :", "",
              "| ARI lignes au départ | chaînes | au meilleur maximum |", "|---|---|---|"]
    for name, mask in [("≤ 0,5 (deux groupes fusionnés)", bad_rows), ("> 0,5", ~bad_rows)]:
        d = km[mask]
        lines.append(f"| {name} | {len(d)} | {int(d.same_max.sum())} / {len(d)} |")
    n_frozen_ok = int((frozen & df.same_max).sum())
    lines += ["", f"Chaînes figées par le garde-fou (au moins {FROZEN} tirages rejetés sur "
              f"≈ {11 * (SEM_KWARGS['n_burn'] + SEM_KWARGS['n_iter'])} possibles : les étiquettes "
              "ne bougent presque plus) : "
              + " ; ".join(f"{STARTS[k][1]} {int(frozen[df.kind == k].sum())} / "
                           f"{int((df.kind == k).sum())}" for k in STARTS)
              + f" ; dont {n_frozen_ok} au meilleur maximum.",
              "", f"Plus petit écart d'une chaîne ratée : {df[~df.same_max].gap.min():.0f} ; "
              f"plus grand écart d'une chaîne réussie : {df[df.same_max].gap.max():.1f}."]
    reached = df[df.same_max].groupby("dataset").kind.nunique()
    n_all = int((reached.reindex(range(n_ds), fill_value=0) == len(STARTS)).sum())
    t = df.groupby("kind").time.mean()
    lines += ["", f"Jeux où les trois types de départ atteignent le meilleur maximum : "
              f"{n_all} / {n_ds} (les chaînes réussies sont à égalité, au bruit de Monte-Carlo "
              "près).", "", "Temps moyen d'une chaîne (s, processus parallèles) : "
              + " ; ".join(f"{STARTS[k][1]} {t[k]:.2f}" for k in STARTS) + "."]
    return "\n".join(lines)


def figure(df, sim_key, path):
    use_style()
    colors = {"random": INK_2, "kmeans": ROW_COLORS[0], "kmeans_rawvar": ROW_COLORS[1]}
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2),
                             gridspec_kw=dict(width_ratios=[1, 1.15, 1.25]))

    ax = axes[0]   # final gap to the best chain
    for i, kind in enumerate(STARTS):
        v = df[df.kind == kind].gap.to_numpy()
        ax.scatter(i + rng.uniform(-0.25, 0.25, v.size), np.maximum(v, 0), s=14,
                   color=colors[kind], alpha=0.55, linewidth=0)
    ax.set_yscale("symlog", linthresh=10)
    ax.axhline(GAP_SAME, color=INK_2, lw=0.8, ls=":")
    ax.set_xticks(range(len(STARTS)), [STARTS[k][1].replace(", ", ",\n") for k in STARTS])
    ax.set_title("Écart à la meilleure log-vrais.\ncomplétée du jeu (une chaîne = un point)")

    ax = axes[1]   # start ARI vs final ARI, column partitions by variances
    for kind in STARTS:
        d = df[df.kind == kind]
        ax.scatter(d.start_ari_csig + rng.uniform(-0.01, 0.01, len(d)), d.ari_csig, s=16,
                   color=colors[kind], alpha=0.6, linewidth=0, label=STARTS[kind][1])
    ax.plot([0, 1], [0, 1], color=INK_2, lw=0.8, ls=":")
    ax.set_xlabel("ARI de la partition de départ (Σ)")
    ax.set_ylabel("ARI final (Σ)")
    ax.set_title("Colonnes par variances : départ → arrivée")
    ax.legend(loc="lower right", frameon=False, fontsize=11)

    ax = axes[2]   # log-likelihood traces on the dataset with the most failures
    k = df.groupby("dataset").same_max.mean().idxmin()
    d = df[df.dataset == k]
    best = d.loglik.max()
    for kind in ["random", "kmeans_rawvar", "kmeans"]:
        for tr in d[d.kind == kind].trace_loglik:
            tr = np.asarray(tr)
            ax.plot(np.arange(1, tr.size + 1), np.maximum(best - tr, 1e-1), color=colors[kind],
                    lw=0.9, alpha=0.5)
    ax.set_yscale("log")
    ax.axvline(SEM_KWARGS["n_burn"], color=INK_2, lw=0.8, ls=":")
    ax.set_xlabel("itération")
    ax.set_ylabel("meilleure log-vrais. finale − log-vrais. courante")
    ax.set_title(f"Trajectoires, jeu {k} (le plus difficile)")
    fig.suptitle(f"{sim_key.replace('sim', 'Simulation ')} : sensibilité au départ de SEM-Gibbs "
                 f"({df.dataset.nunique()} jeux)", color=INK_2, fontsize=14)
    fig.tight_layout()
    savefig(fig, path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim", choices=list(DATA_EXP), default="sim2")
    ap.add_argument("--n-datasets", type=int, default=10)
    ap.add_argument("--n-jobs", type=int, default=default_n_jobs())
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    suffix = "" if args.sim == "sim2" else f"_{args.sim}"
    out = RESULTS / f"e8{suffix}"

    df = run(args.sim, out, args.n_datasets, args.n_jobs, args.force)
    table = make_table(df, args.sim)
    (out / "table.md").write_text(table + "\n", encoding="utf-8")
    df.drop(columns=["trace_loglik"]).to_csv(out / "chains.csv", index=False)
    print(table)
    figure(df, args.sim, FIGURES / f"e8_init{suffix}")
    print(f"figure written to {FIGURES}")


if __name__ == "__main__":
    main()
