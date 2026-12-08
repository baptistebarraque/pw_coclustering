"""E6 - Joint law of (wmu_j, wsig_j) vs independence (extension of the paper).

The paper assumes wmu and wsig independent: P(wmu_j = l, wsig_j = m) = rho_mu[l] rho_sig[m].
The joint mode replaces this by a free table rho_joint (Lmu x Lsig). Four variants
are fitted on every dataset, with the same algorithm seed (paired comparison):

    ind_alt    mode="independent", col_sampler="alternate"   (the paper)
    ind_pair   mode="independent", col_sampler="pair"
    joint_pair mode="joint",       col_sampler="pair"
    joint_alt  mode="joint",       col_sampler="alternate"

Scenarios (G = 3, 20 datasets each):
    a_creux   sparse joint law (4 occupied cells out of 9), n = 100, p = 200,
              means divided by 2 so that the problem is hard;
    a_facile  same joint law, n = 500, p = 300, means not divided;
    b_indep   Simulation 1 of the paper (independence holds).

SEM-Gibbs settings of E1 / E2 (20 burn-in, 100 iterations, 20 final SE-steps,
5 chains), ECM M-step (default of the package) for every variant.

Empty cells: in joint mode, a cell of rho_joint that becomes empty during the
chain gets rho = 0, hence log rho = -inf, and is never drawn again. For each
fit we record how many truly occupied cells are lost (rho^ = 0 after alignment
on the truth) and how many cells die during the kept chain.
Since the kept chain (best of 5) can hide trapped chains, 5 single chains
from random starts are also run on each dataset of a_creux (joint_pair,
joint_alt, and ind_alt as a reference) and recorded one by one.

    python experiments/e6_joint_vs_independent.py                 # 20 datasets per scenario
    python experiments/e6_joint_vs_independent.py --n-datasets 2  # quick pilot

Outputs: results/e6/{table.md, per_dataset.csv, chains.csv, datasets/*.json, chains/*.json},
         figures/e6_rho.{pdf,png}, figures/e6_ari.{pdf,png}
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import FIGURES, RESULTS, SIMULATIONS, default_n_jobs, fmt, seeds, to_jsonable
from pwcoclust import SEMGibbs, ari, perms_to_truth, simulate
from pwcoclust.model import relabel_theta
from pwcoclust.plotting import INK, INK_2, ROW_COLORS, savefig, use_style

EXP_ID = 6
OUT = RESULTS / "e6"
SEM_KWARGS = dict(n_burn=20, n_iter=100, n_final=20, n_init=5)   # same as E1 / E2

# --------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------
MU = [[1, 1.25, 0], [2, 1.2, 1], [1.5, 1.9, 0.5]]
SIG2 = [[1, 0.5, 0.25], [2, 1.75, 0.5], [1.5, 2.25, 1]]
RHO_JOINT = [[0.30, 0, 0],           # wmu = 1 always with wsig = 1
             [0, 0.25, 0.15],        # wmu = 2 with wsig = 2 or 3
             [0, 0, 0.30]]           # wmu = 3 always with wsig = 3
SCENARIOS = {
    "a_creux": dict(n=100, p=200, mu=(0.5 * np.array(MU)).tolist(), sig2=SIG2,
                    pi=[0.3, 0.3, 0.4], rho_joint=RHO_JOINT),
    "a_facile": dict(n=500, p=300, mu=MU, sig2=SIG2, pi=[0.3, 0.3, 0.4], rho_joint=RHO_JOINT),
    "b_indep": SIMULATIONS["sim1"],
}
SCENARIO_LABELS = {"a_creux": "(a) loi jointe creuse, difficile (n = 100, p = 200)",
                   "a_facile": "(a) loi jointe creuse, facile (n = 500, p = 300)",
                   "b_indep": "(b) indépendance vraie (Sim. 1)"}

VARIANTS = {   # name: (mode, col_sampler, label)
    "ind_alt": ("independent", "alternate", "indépendant, alterné (article)"),
    "ind_pair": ("independent", "pair", "indépendant, par couple"),
    "joint_pair": ("joint", "pair", "joint, par couple"),
    "joint_alt": ("joint", "alternate", "joint, alterné"),
}


def true_joint(theta):
    """True law of (wmu_j, wsig_j) as an Lmu x Lsig table (outer product if independent)."""
    if "rho_joint" in theta:
        return np.asarray(theta["rho_joint"])
    return np.outer(theta["rho_mu"], theta["rho_sig"])


# --------------------------------------------------------------------------
# One dataset, one variant
# --------------------------------------------------------------------------
def fit_one(scenario, k, variant, path):
    cfg = SCENARIOS[scenario]
    data_seed, algo_seed = seeds(EXP_ID, k)
    sim = simulate(seed=data_seed, **cfg)
    G, Lmu, Lsig = len(cfg["pi"]), len(cfg["mu"][0]), len(cfg["sig2"][0])
    mode, sampler, _ = VARIANTS[variant]
    fit = SEMGibbs(G, Lmu, Lsig, mode=mode, col_sampler=sampler, seed=algo_seed,
                   **SEM_KWARGS).fit(sim.x)

    # Labels of the fit sent onto the true labels (Hungarian algorithm on the partitions)
    perms = perms_to_truth(fit.z, fit.wmu, fit.wsig, sim.z, sim.wmu, sim.wsig, G, Lmu, Lsig)
    theta = relabel_theta(fit.theta, *perms, mode)
    if mode == "joint":
        rho_hat = theta["rho_joint"]
    else:   # the law of (wmu, wsig) assumed by the independent model
        rho_hat = np.outer(theta["rho_mu"], theta["rho_sig"])

    # Empty cells. rho^ is the mean over the post-burn-in iterations: rho^ = 0 means the
    # cell stayed empty during the whole post-burn-in phase.
    truth = true_joint(sim.theta)
    lost_true = int(((truth > 0) & (rho_hat == 0)).sum())
    if mode == "joint":
        rho_trace = fit.trace["rho_joint"]
        died = int(((rho_trace[0] > 0) & (rho_trace[-1] == 0)).sum())
    else:
        died = 0   # rho_mu (x) rho_sig has no empty cell as long as no cluster is empty

    row = dict(scenario=scenario, dataset=k, variant=variant, mode=mode, col_sampler=sampler,
               icl=fit.icl, loglik=fit.loglik, n_params=fit.n_params,
               ari_r=ari(sim.z, fit.z), ari_cmu=ari(sim.wmu, fit.wmu),
               ari_csig=ari(sim.wsig, fit.wsig),
               n_combined=fit.n_combined, n_true_cells=int((truth > 0).sum()),
               lost_true=lost_true, cells_died=died,
               n_empty=fit.n_empty, n_switches=fit.n_switches, best_init=fit.best_init,
               time=fit.time, time_per_chain=fit.time / SEM_KWARGS["n_init"],
               rho_hat=rho_hat, rho_true=truth, theta_hat=theta)
    path.write_text(json.dumps(to_jsonable(row), indent=1), encoding="utf-8")


# --------------------------------------------------------------------------
# Single chains from random starts (scenario a_creux): does a true cell get lost?
# The kept chain of a 5-chain fit hides the chains that got trapped, so here every
# chain is run and recorded on its own.
# --------------------------------------------------------------------------
CHAIN_VARIANTS = ["joint_pair", "joint_alt", "ind_alt"]
N_CHAINS = 5


def chains_one(k, variant, path):
    cfg = SCENARIOS["a_creux"]
    data_seed, _ = seeds(EXP_ID, k)
    # third stream of dataset k (the first two are the data and the 5-chain fit)
    chain_seeds = np.random.SeedSequence(1000 * EXP_ID + k).spawn(3)[2].spawn(N_CHAINS)
    sim = simulate(seed=data_seed, **cfg)
    truth = true_joint(sim.theta)
    mode, sampler, _ = VARIANTS[variant]
    rows = []
    for r, seed in enumerate(chain_seeds):
        fit = SEMGibbs(3, 3, 3, mode=mode, col_sampler=sampler, init="random", seed=seed,
                       **{**SEM_KWARGS, "n_init": 1}).fit(sim.x)
        perms = perms_to_truth(fit.z, fit.wmu, fit.wsig, sim.z, sim.wmu, sim.wsig, 3, 3, 3)
        theta = relabel_theta(fit.theta, *perms, mode)
        lost = 0
        if mode == "joint":
            lost = int(((truth > 0) & (theta["rho_joint"] == 0)).sum())
        rows.append(dict(dataset=k, variant=variant, chain=r, lost_true=lost, loglik=fit.loglik,
                         ari_r=ari(sim.z, fit.z), ari_cmu=ari(sim.wmu, fit.wmu),
                         ari_csig=ari(sim.wsig, fit.wsig)))
    path.write_text(json.dumps(to_jsonable(rows), indent=1), encoding="utf-8")


def run_chains(n_datasets, n_jobs, force):
    ch_dir = OUT / "chains"
    ch_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, v, ch_dir / f"a_creux_{v}_{k:02d}.json")
            for k in range(n_datasets) for v in CHAIN_VARIANTS]
    todo = [job for job in jobs if force or not job[2].exists()]
    print(f"[e6] single chains: {len(jobs) - len(todo)} datasets done, {len(todo)} to run")
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(chains_one)(*job) for job in todo)
    return pd.DataFrame([row for job in jobs
                         for row in json.loads(job[2].read_text(encoding="utf-8"))])


def chains_table(ch):
    ch = ch.copy()
    # Is the chain the best of its dataset (highest complete log-likelihood)?
    ch["is_best"] = ch.groupby(["variant", "dataset"])["loglik"].transform("max") == ch["loglik"]
    lines = ["", f"### Chaînes uniques depuis une partition aléatoire, scénario (a) difficile "
                 f"({N_CHAINS} chaînes × {ch.dataset.nunique()} jeux par variante)", "",
             "| Variante | chaînes ayant perdu une vraie case | ARI μ (chaînes intactes) "
             "| ARI μ (chaînes avec perte) | chaînes avec perte gardées (meilleure log-vrais.) |",
             "|---|---|---|---|---|"]
    for v in CHAIN_VARIANTS:
        d = ch[ch.variant == v]
        lost = d[d.lost_true > 0]
        ok = d[d.lost_true == 0]
        lost_ari = f"{lost.ari_cmu.mean():.3f}" if len(lost) else "—"
        lines.append(f"| {VARIANTS[v][2]} | {len(lost)} / {len(d)} | {ok.ari_cmu.mean():.3f} "
                     f"| {lost_ari} | {int(lost.is_best.sum())} / {len(lost)} |")
    lines += ["", "Une vraie case perdue a ρ̂ = 0 : elle était vide pendant toute la phase après "
                  "chauffe, donc elle est morte pendant les 20 itérations de chauffe, et ne revient "
                  "jamais (ρ = 0, log ρ = −∞). En mode indépendant, aucune case ne peut mourir."]
    return lines


def run(n_datasets, n_jobs, force):
    ds_dir = OUT / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, k, v, ds_dir / f"{s}_{v}_{k:02d}.json")
            for s in SCENARIOS for k in range(n_datasets) for v in VARIANTS]
    todo = [job for job in jobs if force or not job[3].exists()]
    print(f"[e6] {len(jobs) - len(todo)} fits already done, {len(todo)} to run (n_jobs={n_jobs})")
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(fit_one)(*job) for job in todo)
    return pd.DataFrame([json.loads(job[3].read_text(encoding="utf-8")) for job in jobs])


# --------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------
COLUMNS = {"icl_gap": "ICL − ICL article", "loglik": "log-vrais. complétée",
           "n_params": "nb param.", "ari_r": "ARI lignes", "ari_cmu": "ARI μ",
           "ari_csig": "ARI Σ", "n_combined": "combinaisons occupées",
           "lost_true": "vraies cases perdues", "cells_died": "cases mortes",
           "n_empty": "n_empty", "n_switches": "n_switches",
           "time_per_chain": "temps / chaîne (s)"}


def cell(s):
    if s.name.startswith("ari"):
        return f"{s.mean():.3f} ({s.std():.3f})"
    return fmt(s.mean(), s.std())


def make_table(df):
    # ICL relative to the paper's variant on the same dataset (paired)
    ref = df[df.variant == "ind_alt"].set_index(["scenario", "dataset"])["icl"]
    df = df.assign(icl_gap=df["icl"] - ref.loc[list(zip(df.scenario, df.dataset))].to_numpy())
    # Variant with the best ICL on each dataset
    best = df.loc[df.groupby(["scenario", "dataset"])["icl"].idxmax(), ["scenario", "variant"]]

    lines = []
    for s in SCENARIOS:
        d = df[df.scenario == s]
        n_ds = d.dataset.nunique()
        lines += [f"### {SCENARIO_LABELS[s]}, {n_ds} jeux", "",
                  "| Variante | meilleur ICL (nb de jeux) | " + " | ".join(COLUMNS.values()) + " |",
                  "|---|---|" + "---|" * len(COLUMNS)]
        for v, (_, _, label) in VARIANTS.items():
            dv = d[d.variant == v]
            n_best = int((best[best.scenario == s].variant == v).sum())
            lines.append(f"| {label} | {n_best} / {n_ds} | "
                         + " | ".join(cell(dv[c]) for c in COLUMNS) + " |")
        b = best[best.scenario == s]
        n_joint = int(b.variant.str.startswith("joint").sum())
        wins = (d[d.variant == "joint_pair"].set_index("dataset")["icl"]
                > d[d.variant == "ind_alt"].set_index("dataset")["icl"]).sum()
        lines += ["", f"Le mode joint (l'un ou l'autre échantillonneur) a le meilleur ICL des "
                      f"4 variantes sur **{n_joint} / {n_ds}** jeux ; joint par couple bat "
                      f"l'article sur **{int(wins)} / {n_ds}** jeux.", ""]
    lines += ["Moyenne (écart-type) sur les jeux. « ICL − ICL article » : écart apparié à la "
              "variante de l'article sur le même jeu. « vraies cases perdues » : cases de la "
              "vraie loi jointe avec ρ̂ = 0 (vides pendant toute la phase après chauffe). "
              "« cases mortes » : cases occupées au début de la chaîne gardée et vides à la fin "
              "(une case vide ne peut plus être tirée en mode joint). « meilleur ICL » : en cas "
              "d'égalité exacte (même partition finale), le jeu est compté pour la première "
              "variante du tableau."]
    return "\n".join(lines), df


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _heat(ax, table, title, vmax):
    ax.imshow(table, cmap="Blues", vmin=0, vmax=vmax)
    L1, L2 = table.shape
    for i in range(L1):
        for j in range(L2):
            v = table[i, j]
            # exactly 0 = empty cell; "< 0,01" = a cell occupied only briefly after burn-in
            txt = "0" if v == 0 else "< 0,01" if v < 0.005 else f"{v:.2f}".replace(".", ",")
            ax.text(j, i, txt, ha="center", va="center", fontsize=14,
                    color="white" if v > 0.6 * vmax else INK)
    ax.set_xticks(range(L2), [f"{m + 1}" for m in range(L2)])
    ax.set_yticks(range(L1), [f"{l + 1}" for l in range(L1)])
    ax.set_xlabel("groupe de colonnes par variances  $w^\\Sigma$")
    ax.set_title(title)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def figure_rho(df, k=0):
    use_style()
    d = df[(df.scenario == "a_creux") & (df.dataset == k)].set_index("variant")
    truth = np.array(d.loc["joint_pair", "rho_true"])
    panels = [(truth, "vraie loi jointe $\\rho$\n"),
              (np.array(d.loc["joint_pair", "rho_hat"]),
               f"$\\hat\\rho$ joint, par couple\n(ICL = {d.loc['joint_pair', 'icl']:.0f})"),
              (np.array(d.loc["ind_alt", "rho_hat"]),
               "$\\hat\\rho^\\mu\\,(\\hat\\rho^\\Sigma)^\\top$ indépendant (article)\n"
               f"(ICL = {d.loc['ind_alt', 'icl']:.0f})")]
    vmax = max(p[0].max() for p in panels)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (table, title) in zip(axes, panels):
        _heat(ax, table, title, vmax)
    axes[0].set_ylabel("groupe de colonnes par moyennes  $w^\\mu$")
    fig.suptitle(f"Scénario (a) difficile, jeu {k} : loi de $(w^\\mu, w^\\Sigma)$, "
                 "groupes alignés sur la vérité", color=INK_2, fontsize=14, y=1.03)
    fig.tight_layout()
    savefig(fig, FIGURES / "e6_rho")
    plt.close(fig)


def figure_ari(df):
    """Box plots of the column ARIs per variant, scenario (a) hard. Colour = mode."""
    use_style()
    d = df[df.scenario == "a_creux"]
    colors = {"independent": INK_2, "joint": ROW_COLORS[0]}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    rng = np.random.default_rng(0)   # horizontal jitter only
    for ax, (metric, title) in zip(axes, [("ari_cmu", "ARI colonnes (μ)"),
                                          ("ari_csig", "ARI colonnes (Σ)")]):
        for i, (v, (mode, _, _)) in enumerate(VARIANTS.items()):
            vals = d[d.variant == v][metric].to_numpy()
            c = colors[mode]
            ax.boxplot(vals, positions=[i], widths=0.55, showfliers=False,
                       medianprops=dict(color=c, lw=2), boxprops=dict(color=c),
                       whiskerprops=dict(color=c), capprops=dict(color=c))
            ax.scatter(i + rng.uniform(-0.15, 0.15, vals.size), vals, s=18, color=c,
                       alpha=0.6, linewidth=0, marker="o" if mode == "independent" else "s")
        ax.set_xticks(range(len(VARIANTS)),
                      [lab.replace(", ", ",\n") for _, _, lab in VARIANTS.values()])
        ax.set_title(title)
    axes[0].set_ylabel("ARI (un point par jeu)")
    fig.suptitle(f"Scénario (a) difficile : loi jointe creuse, n = 100, p = 200, "
                 f"{d.dataset.nunique()} jeux", color=INK_2, fontsize=14)
    fig.tight_layout()
    savefig(fig, FIGURES / "e6_ari")
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-datasets", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=default_n_jobs())
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    df = run(args.n_datasets, args.n_jobs, args.force)
    table, df = make_table(df)
    ch = run_chains(args.n_datasets, args.n_jobs, args.force)
    ch.to_csv(OUT / "chains.csv", index=False)
    table += "\n" + "\n".join(chains_table(ch))
    (OUT / "table.md").write_text(table + "\n", encoding="utf-8")
    df.drop(columns=["rho_hat", "rho_true", "theta_hat"]).to_csv(OUT / "per_dataset.csv",
                                                                 index=False)
    print(table)
    figure_rho(df)
    figure_ari(df)
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
