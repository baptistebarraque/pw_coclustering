"""E1 bis - M-step of the paper vs ECM correction.

In a super-block (g, l_mu) the columns do not all have the same variance, so the
maximiser in mu is a 1/sig2-weighted mean, not the plain mean of the paper
(see ``m_step`` in sem_gibbs.py). This script compares the two rules on:

1. Simulation 1 and 2: results of ``e1_sim1.py`` / ``e2_sim2.py`` run with
   ``--m-rule paper`` (results/e1, results/e2) and ``--m-rule ecm``
   (results/e1_ecm, results/e2_ecm). Run those four commands first.
2. A third scenario, computed here, where the difference should show: Simulation 1
   with very contrasted variances inside each row cluster (ratio up to 40).
   20 datasets, both rules on the same data and with the same algorithm seed,
   so the comparison is paired.
3. Does the M-step matter when the co-clustering is hard? Scenario 3 with the
   means multiplied by c in {1, 0.5, 0.2, 0.1, 0.05, 0.02} (the smaller c, the
   closer the means), for n = 1000 and n = 200, 20 datasets per level. For a
   given dataset k the seed is the same at every level: the partitions and the
   noise are identical, only the means shrink.
   Two designs: "separees" (sig2 of scenario 3: the variances also differ between
   row clusters, so they carry information on the rows) and "egales" (the same
   variances 0.1 / 1 / 4 for every row cluster: the rows are separated by their
   means only, so the estimation of mu matters directly for z).

    python experiments/e1bis_compare.py              # computes what is missing
    python experiments/e1bis_compare.py --force      # recompute scenarios 3 and 4

Output: results/e1bis/table.md, results/e1bis/per_dataset.csv, results/e1bis/difficulte.csv,
        results/e1bis/datasets/*.json,
        figures/e1bis_gain.{pdf,png} (what ECM gains on mu),
        figures/e1bis_difficulte.{pdf,png} (both rules when the means get closer),
        figures/e1bis_difficulte_egales.{pdf,png} (same, variances equal across row clusters)
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (FIGURES, RESULTS, SIMULATIONS, default_n_jobs, dims, fmt, seeds,
                    to_jsonable)
from pwcoclust import SEMGibbs, align_theta_to_truth, ari, parameter_errors, simulate
from pwcoclust.plotting import INK_2, ROW_COLORS, TRUTH, savefig, use_style

OUT = RESULTS / "e1bis"
RULES = ["paper", "ecm"]
SEM_KWARGS = dict(n_burn=20, n_iter=100, n_final=20, n_init=5)   # same as E1 / E2

# Scenario 3: Simulation 1, only the variances change (one row of sig2 per row cluster).
CONTRAST = {**SIMULATIONS["sim1"],
            "sig2": [[0.1, 1, 4], [0.2, 2, 5], [0.1, 3, 6]]}
EXP_ID = 1   # seeds 1000 * 1 + k, as E1 (the data differ since sig2 differs)

# Scenario 4: scenario 3 with the means multiplied by c (difficulty sweep), two designs
# for the variances. Key = design, value = (sig2, prefix of the JSON files).
DESIGNS = {
    "separees": (CONTRAST["sig2"], "difficulte"),
    "egales": ([[0.1, 1, 4], [0.1, 1, 4], [0.1, 1, 4]], "difficulte_egales"),
}
SHRINK = [1, 0.5, 0.2, 0.1, 0.05, 0.02]
SWEEP_N = [1000, 200]

# Colours of the two rules: the paper as the grey reference, ECM in blue (+ marker shape)
STYLE = {"paper": dict(color=INK_2, marker="o", label="étape M de l'article"),
         "ecm": dict(color=ROW_COLORS[0], marker="s", label="ECM")}


# --------------------------------------------------------------------------
# One dataset, one rule (scenarios 3 and 4)
# --------------------------------------------------------------------------
def fit_one(cfg, k, rule, path, tags):
    """Simulate dataset k of ``cfg``, fit SEM-Gibbs with ``rule``, save one JSON."""
    data_seed, algo_seed = seeds(EXP_ID, k)
    sim = simulate(seed=data_seed, **cfg)
    fit = SEMGibbs(*dims("sim1"), m_rule=rule, seed=algo_seed, **SEM_KWARGS).fit(sim.x)
    theta_al = align_theta_to_truth(fit.theta, fit.z, fit.wmu, fit.wsig, sim.z, sim.wmu, sim.wsig)
    row = dict(dataset=k, m_rule=rule, **tags,
               ari_r=ari(sim.z, fit.z), ari_cmu=ari(sim.wmu, fit.wmu),
               ari_csig=ari(sim.wsig, fit.wsig),
               **parameter_errors(theta_al, sim.theta),
               loglik=fit.loglik, time=fit.time,
               time_per_chain=fit.time / SEM_KWARGS["n_init"], theta_hat=theta_al)
    path.write_text(json.dumps(to_jsonable(row), indent=1), encoding="utf-8")


def run_jobs(name, jobs, n_jobs, force):
    """jobs: list of (cfg, k, rule, path, tags). Runs the missing ones, returns all results."""
    todo = [job for job in jobs if force or not job[3].exists()]
    print(f"[e1bis] {name}: {len(jobs) - len(todo)} fits already done, {len(todo)} to run")
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(fit_one)(*job) for job in todo)
    return pd.DataFrame([json.loads(job[3].read_text(encoding="utf-8")) for job in jobs])


def run_contrast(n_datasets, n_jobs, force):
    ds_dir = OUT / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(CONTRAST, k, rule, ds_dir / f"contraste_{rule}_{k:02d}.json", {})
            for rule in RULES for k in range(n_datasets)]
    return run_jobs("scenario 3", jobs, n_jobs, force)


def run_difficulty(design, n_datasets, n_jobs, force):
    sig2, prefix = DESIGNS[design]
    ds_dir = OUT / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for n in SWEEP_N:
        for c in SHRINK:
            cfg = {**CONTRAST, "sig2": sig2, "n": n,
                   "mu": (c * np.array(CONTRAST["mu"])).tolist()}
            for rule in RULES:
                for k in range(n_datasets):
                    path = ds_dir / f"{prefix}_n{n}_c{c}_{rule}_{k:02d}.json"
                    jobs.append((cfg, k, rule, path, {"n": n, "c": c}))
    df = run_jobs(f"scenario 4 ({design})", jobs, n_jobs, force)
    # Delta mu relative to the size of the means, so that the levels of c can be compared
    df["rel_d_mu"] = df["d_mu"] / (df["c"] * np.abs(CONTRAST["mu"]).sum())
    return df.assign(design=design)


# --------------------------------------------------------------------------
# Simulation 1 and 2: read the results of e1_sim1.py / e2_sim2.py
# --------------------------------------------------------------------------
def read_recovery(exp_name, rule):
    files = sorted((RESULTS / exp_name / "datasets").glob("dataset_*.json"))
    if not files:
        raise SystemExit(f"results/{exp_name} is empty: run the E1 / E2 script with "
                         f"--m-rule {rule} first")
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return pd.DataFrame(rows).assign(m_rule=rule)


# --------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------
COLUMNS = {"d_mu": "Δμ", "d_sig2": "Δσ²", "ari_r": "ARI lignes", "ari_cmu": "ARI μ",
           "ari_csig": "ARI Σ", "loglik": "log-vrais. complétée", "time_per_chain": "temps / chaîne (s)"}


def cell(series):
    if series.name.startswith("ari"):
        return f"{series.mean():.3f} ({series.std():.3f})"
    return fmt(series.mean(), series.std())


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def figure_gain(scenarios):
    """(a) Delta mu per dataset, paper vs ECM, linked by a grey line (paired);
    (b) signed errors mu^ - mu with contrasted variances: both centred on 0, ECM narrower."""
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [3, 2]})
    rng = np.random.default_rng(0)   # horizontal jitter only

    for i, (name, df) in enumerate(scenarios.items()):
        wide = df.pivot(index="dataset", columns="m_rule", values="d_mu")
        jit = rng.uniform(-0.04, 0.04, len(wide))
        x_paper, x_ecm = i - 0.18 + jit, i + 0.18 + jit
        for xp, xe, yp, ye in zip(x_paper, x_ecm, wide["paper"], wide["ecm"]):
            ax_a.plot([xp, xe], [yp, ye], color=TRUTH, lw=0.6, alpha=0.6, zorder=1)
        for rule, xs in (("paper", x_paper), ("ecm", x_ecm)):
            st = STYLE[rule]
            ax_a.scatter(xs, wide[rule], s=28, color=st["color"], marker=st["marker"],
                         edgecolor="white", linewidth=0.6, zorder=2,
                         label=st["label"] if i == 0 else None)
    ax_a.set_xticks(range(len(scenarios)))
    ax_a.set_xticklabels([n.replace(", ", ",\n") for n in scenarios])
    ax_a.set_ylim(bottom=0)
    ax_a.set_ylabel("Δμ = Σ |μ̂ − μ| (un point par jeu)")
    ax_a.set_title("(a) Erreur sur μ, jeu par jeu")
    ax_a.legend(loc="upper left")

    df = scenarios["Sim. 1, variances contrastées"]
    mu_true = np.array(CONTRAST["mu"])
    for j, rule in enumerate(RULES):
        err = np.concatenate([np.array(t["mu"]) - mu_true
                              for t in df[df.m_rule == rule]["theta_hat"]]).ravel()
        st = STYLE[rule]
        ax_b.boxplot(err, positions=[j], widths=0.5, showfliers=False,
                     medianprops=dict(color=st["color"], lw=2),
                     boxprops=dict(color=st["color"]), whiskerprops=dict(color=st["color"]),
                     capprops=dict(color=st["color"]))
        ax_b.scatter(j + rng.uniform(-0.18, 0.18, err.size), err, s=10, color=st["color"],
                     marker=st["marker"], alpha=0.5, linewidth=0)
        ax_b.annotate(f"écart-type {err.std():.3f}", (j, err.max()), xytext=(0, 8),
                      textcoords="offset points", ha="center", color=INK_2, fontsize=12)
    ax_b.axhline(0, color=TRUTH, lw=1)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels([STYLE[r]["label"].replace("de l'", "de\nl'") for r in RULES])
    ax_b.set_xlim(-0.6, 1.6)
    ax_b.margins(y=0.15)
    ax_b.set_ylabel("μ̂ − μ (6 coefficients × 20 jeux)")
    ax_b.set_title("(b) Variances contrastées : erreurs signées")
    fig.tight_layout()
    savefig(fig, FIGURES / "e1bis_gain")
    plt.close(fig)


def figure_difficulty(diff, design):
    """ARI (w_mu, rows) and relative error on mu when the means get closer, both rules."""
    use_style()
    rows = [("ari_cmu", "ARI colonnes (μ)"), ("ari_r", "ARI lignes"),
            ("rel_d_mu", "erreur relative sur μ")]
    fig, axes = plt.subplots(len(rows), len(SWEEP_N), figsize=(12, 10), sharex=True, sharey="row")
    for col, n in enumerate(SWEEP_N):
        for row, (metric, label) in enumerate(rows):
            ax = axes[row, col]
            for rule in RULES:
                g = diff[(diff.n == n) & (diff.m_rule == rule)].groupby("c")[metric]
                mean, se = g.mean(), g.std() / np.sqrt(g.count())
                st = STYLE[rule]
                ax.errorbar(mean.index, mean, yerr=se, color=st["color"], marker=st["marker"],
                            markersize=7, capsize=3, label=st["label"])
            ax.set_xscale("log")
            ax.set_xticks(SHRINK, [str(c).replace(".", ",") for c in SHRINK])
            ax.minorticks_off()
            if metric == "rel_d_mu":
                ax.set_yscale("log")
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"n = {n}, p = 100")
        axes[-1, col].set_xlabel("facteur c appliqué aux moyennes")
    axes[0, 0].invert_xaxis()   # shared x: easy (c = 1) on the left, hard on the right
    axes[0, 0].legend(loc="lower left")
    variances = ("variances différentes d'un groupe de lignes à l'autre" if design == "separees"
                 else "mêmes variances (0,1 ; 1 ; 4) pour tous les groupes de lignes")
    fig.suptitle(f"Moyennes multipliées par c, {variances}\n(20 jeux par point, ± erreur-type ; "
                 "ARI colonnes (Σ) = "
                 f"{diff['ari_csig'].min():.2f}".replace(".", ",") + " au minimum)",
                 fontsize=13, color=INK_2)
    fig.tight_layout()
    savefig(fig, FIGURES / ("e1bis_difficulte" if design == "separees"
                            else "e1bis_difficulte_egales"))
    plt.close(fig)


def difficulty_table(diff, design):
    """Mean per (n, c, rule), and per-dataset comparison of the ARIs (ECM better / equal / worse)."""
    variances = ("sig2 = [[0.1, 1, 4], [0.2, 2, 5], [0.1, 3, 6]], variances différentes "
                 "d'un groupe de lignes à l'autre" if design == "separees" else
                 "sig2 = [[0.1, 1, 4]] × 3, mêmes variances pour tous les groupes de lignes")
    lines = ["", f"Scénario 4 ({design}) : {variances} ; moyennes multipliées par c "
             "(20 jeux par ligne, mêmes jeux pour les deux règles) :", "",
             "| n | c | ARI lignes (article / ECM) | ARI μ (article / ECM) "
             "| erreur relative μ (article / ECM) | ARI lignes : ECM meilleur / égal / pire "
             "| ARI μ : ECM meilleur / égal / pire |",
             "|---|---|---|---|---|---|---|"]
    for n in SWEEP_N:
        for c in SHRINK:
            d = diff[(diff.n == n) & (diff.c == c)]
            m = d.groupby("m_rule")[["ari_r", "ari_cmu", "rel_d_mu"]].mean()
            counts = []
            for metric in ("ari_r", "ari_cmu"):
                wide = d.pivot(index="dataset", columns="m_rule", values=metric)
                delta = wide["ecm"] - wide["paper"]
                better, worse = int((delta > 1e-9).sum()), int((delta < -1e-9).sum())
                counts.append(f"{better} / {len(delta) - better - worse} / {worse}")
            lines.append(
                f"| {n} | {c} | {m.loc['paper', 'ari_r']:.3f} / {m.loc['ecm', 'ari_r']:.3f} "
                f"| {m.loc['paper', 'ari_cmu']:.3f} / {m.loc['ecm', 'ari_cmu']:.3f} "
                f"| {fmt(m.loc['paper', 'rel_d_mu'])} / {fmt(m.loc['ecm', 'rel_d_mu'])} "
                f"| {counts[0]} | {counts[1]} |")
    return lines


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-datasets", type=int, default=20, help="datasets of scenarios 3 and 4")
    ap.add_argument("--n-jobs", type=int, default=default_n_jobs())
    ap.add_argument("--force", action="store_true", help="recompute scenarios 3 and 4")
    args = ap.parse_args()

    scenarios = {
        "Sim. 1": pd.concat([read_recovery("e1", "paper"), read_recovery("e1_ecm", "ecm")]),
        "Sim. 2": pd.concat([read_recovery("e2", "paper"), read_recovery("e2_ecm", "ecm")]),
        "Sim. 1, variances contrastées": run_contrast(args.n_datasets, args.n_jobs, args.force),
    }
    sweeps = {design: run_difficulty(design, args.n_datasets, args.n_jobs, args.force)
              for design in DESIGNS}

    # Table 1: mean (sd) of each metric, per scenario and rule
    lines = ["| Scénario | Étape M | jeux | " + " | ".join(COLUMNS.values()) + " |",
             "|---|---|---|" + "---|" * len(COLUMNS)]
    for name, df in scenarios.items():
        for rule in RULES:
            d = df[df.m_rule == rule]
            lines.append(f"| {name} | {rule} | {len(d)} | "
                         + " | ".join(cell(d[c]) for c in COLUMNS) + " |")

    # Table 2: paired differences, ECM minus paper, on the same datasets
    lines += ["", "Différences appariées ECM − article, jeu par jeu (moyenne (écart-type)) :", "",
              "| Scénario | Δμ (ecm − paper) | Δσ² (ecm − paper) | log-vrais. (ecm − paper) "
              "| jeux où ECM a la meilleure log-vrais. |",
              "|---|---|---|---|---|"]
    per_dataset = []
    for name, df in scenarios.items():
        wide = df.pivot(index="dataset", columns="m_rule", values=["d_mu", "d_sig2", "loglik"])
        delta = {m: wide[(m, "ecm")] - wide[(m, "paper")] for m in ["d_mu", "d_sig2", "loglik"]}
        wins = int((delta["loglik"] > 0).sum())
        lines.append(f"| {name} | {fmt(delta['d_mu'].mean(), delta['d_mu'].std())} "
                     f"| {fmt(delta['d_sig2'].mean(), delta['d_sig2'].std())} "
                     f"| {fmt(delta['loglik'].mean(), delta['loglik'].std())} "
                     f"| {wins} / {len(wide)} |")
        per_dataset.append(df.assign(scenario=name))

    # Tables 3 and 4: difficulty sweeps
    for design, diff in sweeps.items():
        lines += difficulty_table(diff, design)

    table = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table.md").write_text(table + "\n", encoding="utf-8")
    cols = ["scenario", "m_rule", "dataset"] + list(COLUMNS)
    pd.concat(per_dataset)[cols].to_csv(OUT / "per_dataset.csv", index=False)
    pd.concat(sweeps.values()).drop(columns=["theta_hat"]).to_csv(OUT / "difficulte.csv",
                                                                   index=False)
    print(table)

    figure_gain(scenarios)
    for design, diff in sweeps.items():
        figure_difficulty(diff, design)
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
