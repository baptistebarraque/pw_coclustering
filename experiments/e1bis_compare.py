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

    python experiments/e1bis_compare.py              # 20 datasets for scenario 3
    python experiments/e1bis_compare.py --force      # recompute scenario 3

Output: results/e1bis/table.md, results/e1bis/per_dataset.csv,
        results/e1bis/datasets/contraste_<rule>_<k>.json
"""

import argparse
import json

import pandas as pd
from joblib import Parallel, delayed

from common import (RESULTS, SIMULATIONS, default_n_jobs, dims, fmt, seeds, to_jsonable)
from pwcoclust import SEMGibbs, align_theta_to_truth, ari, parameter_errors, simulate

OUT = RESULTS / "e1bis"
RULES = ["paper", "ecm"]
SEM_KWARGS = dict(n_burn=20, n_iter=100, n_final=20, n_init=5)   # same as E1 / E2

# Scenario 3: Simulation 1, only the variances change (one row of sig2 per row cluster).
CONTRAST = {**SIMULATIONS["sim1"],
            "sig2": [[0.1, 1, 4], [0.2, 2, 5], [0.1, 3, 6]]}
EXP_ID = 1   # seeds 1000 * 1 + k, as E1 (the data differ since sig2 differs)


# --------------------------------------------------------------------------
# Scenario 3: one dataset, one rule
# --------------------------------------------------------------------------
def fit_contrast(k, rule, path):
    data_seed, algo_seed = seeds(EXP_ID, k)
    sim = simulate(seed=data_seed, **CONTRAST)
    fit = SEMGibbs(*dims("sim1"), m_rule=rule, seed=algo_seed, **SEM_KWARGS).fit(sim.x)
    theta_al = align_theta_to_truth(fit.theta, fit.z, fit.wmu, fit.wsig, sim.z, sim.wmu, sim.wsig)
    row = dict(dataset=k, m_rule=rule,
               ari_r=ari(sim.z, fit.z), ari_cmu=ari(sim.wmu, fit.wmu),
               ari_csig=ari(sim.wsig, fit.wsig),
               **parameter_errors(theta_al, sim.theta),
               loglik=fit.loglik, time=fit.time,
               time_per_chain=fit.time / SEM_KWARGS["n_init"], theta_hat=theta_al)
    path.write_text(json.dumps(to_jsonable(row), indent=1), encoding="utf-8")


def run_contrast(n_datasets, n_jobs, force):
    ds_dir = OUT / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, rule, ds_dir / f"contraste_{rule}_{k:02d}.json")
            for rule in RULES for k in range(n_datasets)]
    todo = [job for job in jobs if force or not job[2].exists()]
    print(f"[e1bis] scenario 3: {len(jobs) - len(todo)} fits already done, {len(todo)} to run")
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(fit_contrast)(*job) for job in todo)
    return pd.DataFrame([json.loads(path.read_text(encoding="utf-8")) for _, _, path in jobs])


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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-datasets", type=int, default=20, help="datasets of scenario 3")
    ap.add_argument("--n-jobs", type=int, default=default_n_jobs())
    ap.add_argument("--force", action="store_true", help="recompute scenario 3")
    args = ap.parse_args()

    scenarios = {
        "Sim. 1": pd.concat([read_recovery("e1", "paper"), read_recovery("e1_ecm", "ecm")]),
        "Sim. 2": pd.concat([read_recovery("e2", "paper"), read_recovery("e2_ecm", "ecm")]),
        "Sim. 1, variances contrastées": run_contrast(args.n_datasets, args.n_jobs, args.force),
    }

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
        diff = {m: wide[(m, "ecm")] - wide[(m, "paper")] for m in ["d_mu", "d_sig2", "loglik"]}
        wins = int((diff["loglik"] > 0).sum())
        lines.append(f"| {name} | {fmt(diff['d_mu'].mean(), diff['d_mu'].std())} "
                     f"| {fmt(diff['d_sig2'].mean(), diff['d_sig2'].std())} "
                     f"| {fmt(diff['loglik'].mean(), diff['loglik'].std())} "
                     f"| {wins} / {len(wide)} |")
        per_dataset.append(df.assign(scenario=name))

    table = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table.md").write_text(table + "\n", encoding="utf-8")
    cols = ["scenario", "m_rule", "dataset"] + list(COLUMNS)
    pd.concat(per_dataset)[cols].to_csv(OUT / "per_dataset.csv", index=False)
    print(table)


if __name__ == "__main__":
    main()
