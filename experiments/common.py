"""Shared settings and helpers for the experiment scripts.

* SIMULATIONS: the four simulation designs of the paper (Sect. 4).
* PAPER: the numbers reported in the paper, to compare with.
* run_recovery: protocol of E1 / E2 (parameter and partition recovery).

Conventions: the seed of dataset k in experiment e is ``1000 * e + k``; it is split
into one stream for the data and one for the algorithm. Each dataset writes its
own JSON file in ``results/<experiment>/datasets/``, so a crash loses nothing and
a re-run only computes what is missing (``--force`` recomputes everything).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Multi-threaded OpenBLAS is ~20x slower than one thread on the thin products of
# SEM-Gibbs (Z^T x with Z of shape n x G): 0.3 s instead of 0.015 s for n = 2000,
# p = 500. joblib workers already get one thread each; this covers the main process.
# Must be set before numpy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib

matplotlib.use("Agg")
# Windows consoles default to cp1252, which cannot print the Greek letters of the tables.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from pwcoclust import (SEMGibbs, align_theta_to_truth, ari, parameter_errors,  # noqa: E402
                       perms_to_truth, relabel_trace, simulate)
from pwcoclust.plotting import plot_coclustering, plot_traces, savefig, use_style  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# --------------------------------------------------------------------------
# Simulation designs of the paper (Sect. 4.1.1, 4.1.2, 4.2, 4.3)
# --------------------------------------------------------------------------
SIMULATIONS = {
    "sim1": dict(
        n=1000, p=100,
        mu=[[1, -1], [2, -2], [3, -3]],
        sig2=[[1, 0.5, 0.75], [2, 1.75, 0.25], [1.5, 2.25, 2.5]],
        pi=[0.3, 0.3, 0.4], rho_mu=[0.4, 0.6], rho_sig=[0.3, 0.3, 0.4],
    ),
    "sim2": dict(
        n=200, p=500,
        mu=[[1, 1.25, 0], [2, 1.2, 1], [1.5, 1.9, 0.5]],
        sig2=[[1, 0.5], [2, 1.75], [1.5, 2.25]],
        pi=[0.3, 0.3, 0.4], rho_mu=[0.3, 0.5, 0.2], rho_sig=[0.4, 0.6],
    ),
    "sim3": dict(
        n=2000, p=500,
        mu=[[1, 1.25, 0], [2, 1.2, 1], [1.5, 1.9, 0.5]],
        sig2=[[1, 0.5, 0.25], [2, 1.75, 0.5], [1.5, 2.25, 1]],
        pi=[0.3, 0.3, 0.4], rho_mu=[0.3, 0.4, 0.3], rho_sig=[0.4, 0.3, 0.3],
    ),
    "sim4": dict(
        n=100, p=200,
        mu=[[1, -0.25, 0.3, -1], [1.25, 0, 0.1, -0.3], [0.5, -1, 0, 0.1]],
        sig2=[[1, 0.5, 0.25], [2, 1.75, 0.5], [1.5, 2.25, 1]],
        pi=[0.3, 0.3, 0.4], rho_mu=[0.2, 0.3, 0.25, 0.25], rho_sig=[0.5, 0.25, 0.25],
    ),
}

# --------------------------------------------------------------------------
# Results reported in the paper: (mean, standard deviation) over the datasets
# --------------------------------------------------------------------------
PAPER = {
    "sim1": {  # Tables 1 and 2, 50 datasets
        "d_mu": (0.14, 0.70), "d_sig2": (0.24, 0.75), "d_pi": (0.012, 0.082),
        "d_rho_mu": (1.44e-15, 5.61e-16), "d_rho_sig": (1.33e-15, 4.59e-16),
        "ari_r": (0.99, 0.068), "ari_cmu": (1.00, 0.00), "ari_csig": (1.00, 0.00),
    },
    "sim2": {  # Tables 3 and 4, 50 datasets
        "d_mu": (0.15, 0.50), "d_sig2": (0.085, 0.046), "d_pi": (1.29e-15, 3.91e-16),
        "d_rho_mu": (0.015, 0.088), "d_rho_sig": (0.0079, 0.0054),
        "ari_r": (1.00, 0.00), "ari_cmu": (0.98, 0.080), "ari_csig": (0.96, 0.018),
    },
    # Table 5 (exhaustive search, 50 datasets): counts of the selected values 2 / 3 / 4
    "sim3_selection": {"G": (0, 49, 1), "Lmu": (0, 48, 2), "Lsig": (0, 48, 2)},
    # Table 6 (greedy search, 25 datasets): counts of the selected values 2 / 3 / 4
    "sim4_selection": {"G": (0, 24, 1), "Lmu": (0, 0, 25), "Lsig": (1, 24, 0)},
    # Table 7 (Fashion-MNIST, 25 subsamples): ARI, MCR, number of parameters
    "fashion_mnist": {
        "traditional": {"ari": (0.62, 0.14), "mcr": (0.11, 0.044), "n_params": (38.6, 5.9)},
        "parameter_wise": {"ari": (0.80, 0.15), "mcr": (0.056, 0.046), "n_params": (44.4, 5.5)},
    },
    # Sect. 5.2 (Jester, 7200 x 100)
    "jester": {
        "lbm_G11_L6": {"icl": -2029196, "n_params": 147},
        "pw_G11_L6_L6": {"icl": -2027419, "n_params": 152, "n_combined": 17},
        "pw_greedy_G12_L5_L3": {"icl": -2027378, "n_params": 113, "n_combined": 11},
    },
}

METRIC_LABELS = {
    "d_mu": "Δμ", "d_sig2": "ΔΣ", "d_pi": "Δπ", "d_rho_mu": "Δρμ", "d_rho_sig": "ΔρΣ",
    "ari_r": "ARI lignes", "ari_cmu": "ARI colonnes (μ)", "ari_csig": "ARI colonnes (Σ)",
}


# --------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------
def dims(sim_key: str) -> tuple[int, int, int]:
    cfg = SIMULATIONS[sim_key]
    return len(cfg["pi"]), len(cfg["rho_mu"]), len(cfg["rho_sig"])


def seeds(exp_id: int, k: int):
    """(data seed, algorithm seed) of dataset k of experiment exp_id."""
    return np.random.SeedSequence(1000 * exp_id + k).spawn(2)


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.ndarray, list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def fmt(mean: float, sd: float | None = None) -> str:
    """Format like the paper: 0.14 (0.70), 1.44e-15 (5.61e-16)."""
    def one(v):
        if v == 0:
            return "0"
        if abs(v) < 1e-3:
            return f"{v:.2e}"
        return f"{v:#.2g}" if abs(v) < 10 else f"{v:.1f}"
    return one(mean) if sd is None else f"{one(mean)} ({one(sd)})"


def default_n_jobs() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


# --------------------------------------------------------------------------
# E1 / E2: parameter and partition recovery
# --------------------------------------------------------------------------
def _fit_dataset(sim_key, exp_id, k, sem_kwargs):
    data_seed, algo_seed = seeds(exp_id, k)
    cfg = SIMULATIONS[sim_key]
    sim = simulate(seed=data_seed, **cfg)
    fit = SEMGibbs(*dims(sim_key), seed=algo_seed, **sem_kwargs).fit(sim.x)
    return sim, fit


def _one_dataset(sim_key, exp_id, k, sem_kwargs, path):
    sim, fit = _fit_dataset(sim_key, exp_id, k, sem_kwargs)
    theta_al = align_theta_to_truth(fit.theta, fit.z, fit.wmu, fit.wsig, sim.z, sim.wmu, sim.wsig)
    row = dict(
        dataset=k, seed=1000 * exp_id + k, config=sem_kwargs,
        ari_r=ari(sim.z, fit.z), ari_cmu=ari(sim.wmu, fit.wmu), ari_csig=ari(sim.wsig, fit.wsig),
        **parameter_errors(theta_al, sim.theta),
        time=fit.time, time_per_chain=fit.time / sem_kwargs["n_init"],
        loglik=fit.loglik, icl=fit.icl, n_params=fit.n_params, n_combined=fit.n_combined,
        n_empty=fit.n_empty, n_switches=fit.n_switches, best_init=fit.best_init,
        init_logliks=fit.init_logliks, theta_hat=theta_al,
    )
    path.write_text(json.dumps(to_jsonable(row), indent=1), encoding="utf-8")
    return row


def run_recovery(sim_key: str, exp_id: int, exp_name: str, *, n_datasets: int, n_jobs: int,
                 force: bool, sem_kwargs: dict) -> pd.DataFrame:
    """Simulate ``n_datasets`` datasets of ``sim_key``, fit SEM-Gibbs, compare with the paper."""
    out = RESULTS / exp_name
    ds_dir = out / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)

    def done(k):
        path = ds_dir / f"dataset_{k:02d}.json"
        if force or not path.exists():
            return False
        return json.loads(path.read_text(encoding="utf-8"))["config"] == to_jsonable(sem_kwargs)

    todo = [k for k in range(n_datasets) if not done(k)]
    print(f"[{exp_name}] {n_datasets - len(todo)} datasets already done, {len(todo)} to run "
          f"(n_jobs={n_jobs})")
    Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_one_dataset)(sim_key, exp_id, k, sem_kwargs, ds_dir / f"dataset_{k:02d}.json")
        for k in todo)

    rows = [json.loads((ds_dir / f"dataset_{k:02d}.json").read_text(encoding="utf-8"))
            for k in range(n_datasets)]
    df = pd.DataFrame(rows).drop(columns=["config", "theta_hat", "init_logliks"])
    df.to_csv(out / "per_dataset.csv", index=False)

    metrics = list(METRIC_LABELS)
    extra = ["time_per_chain", "n_empty", "n_switches", "n_combined"]
    summary = pd.DataFrame({"mean": df[metrics + extra].mean(), "sd": df[metrics + extra].std()})
    summary.index.name = "metric"
    summary.to_csv(out / "summary.csv")

    paper = PAPER[sim_key]
    lines = [f"| | Article ({sim_key}, 50 jeux) | Ce dépôt ({n_datasets} jeux) |", "|---|---|---|"]
    for m in metrics:
        mean, sd = summary.loc[m, "mean"], summary.loc[m, "sd"]
        if m.startswith("ari"):   # 3 decimals, so that 0.995 is not shown as 1.0
            ours, ref = f"{mean:.3f} ({sd:.3f})", f"{paper[m][0]:.2f} ({fmt(paper[m][1])})"
        else:
            ours, ref = fmt(mean, sd), fmt(*paper[m])
        lines.append(f"| {METRIC_LABELS[m]} | {ref} | {ours} |")
    lines.append(f"| temps / chaîne (s), {n_jobs} processus en parallèle | non rapporté | "
                 f"{fmt(summary.loc['time_per_chain', 'mean'], summary.loc['time_per_chain', 'sd'])} |")
    table = "\n".join(lines)
    (out / "table_vs_paper.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    worst = df.nsmallest(3, "ari_r")[["dataset", "ari_r", "ari_cmu", "ari_csig", "d_mu"]]
    print("\nWorst datasets (row ARI):\n" + worst.to_string(index=False))
    return df


def recovery_figures(sim_key: str, exp_id: int, exp_name: str, sem_kwargs: dict, k: int = 0):
    """Traces (Fig. 1) and reordered heatmaps (Fig. 2) for dataset ``k``.

    The k-means start is usually already at the solution, so its trace is flat.
    To show what burn-in does (the point of Fig. 1 in the paper), the trace is
    the one of a single chain started from a random partition. Labels are then
    aligned on the truth, so colour g is the true row cluster g in every figure.
    """
    use_style()
    G, Lmu, Lsig = dims(sim_key)
    sim, fit = _fit_dataset(sim_key, exp_id, k, sem_kwargs)

    rnd_kwargs = {**sem_kwargs, "n_init": 1, "init": "random"}
    _, fit_rnd = _fit_dataset(sim_key, exp_id, k, rnd_kwargs)
    perms = perms_to_truth(fit_rnd.z, fit_rnd.wmu, fit_rnd.wsig, sim.z, sim.wmu, sim.wsig,
                           G, Lmu, Lsig)
    trace = relabel_trace(fit_rnd.trace, *perms, "independent")
    fig = plot_traces(trace, sem_kwargs["n_burn"], sim.theta,
                      title=f"{sim_key.replace('sim', 'Simulation ')}, jeu {k} : "
                            f"une chaîne partie d'une partition aléatoire "
                            f"(ARI lignes final = {ari(sim.z, fit_rnd.z):.2f})")
    savefig(fig, FIGURES / f"{exp_name}_traces")
    plt.close(fig)

    perms = perms_to_truth(fit.z, fit.wmu, fit.wsig, sim.z, sim.wmu, sim.wsig, G, Lmu, Lsig)
    z, wmu, wsig = perms[0][fit.z], perms[1][fit.wmu], perms[2][fit.wsig]
    fig = plot_coclustering(sim.x, z, wmu, wsig, Lmu, Lsig,
                            title=f"{sim_key.replace('sim', 'Simulation ')}, jeu {k} : "
                                  f"co-clustering estimé")
    savefig(fig, FIGURES / f"{exp_name}_coclustering")
    plt.close(fig)


def recovery_cli(sim_key: str, exp_id: int, exp_name: str, description: str) -> None:
    """Command line shared by e1_sim1.py and e2_sim2.py."""
    import argparse

    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--n-datasets", type=int, default=50)
    ap.add_argument("--n-init", type=int, default=5)
    ap.add_argument("--m-rule", choices=["paper", "ecm"], default="paper",
                    help="M-step of the paper (default, for reproduction) or ECM correction")
    ap.add_argument("--n-jobs", type=int, default=default_n_jobs())
    ap.add_argument("--force", action="store_true", help="recompute every dataset")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    sem_kwargs = dict(n_burn=20, n_iter=100, n_final=20, n_init=args.n_init, m_rule=args.m_rule)
    name = exp_name if args.m_rule == "paper" else f"{exp_name}_ecm"
    run_recovery(sim_key, exp_id, name, n_datasets=args.n_datasets, n_jobs=args.n_jobs,
                 force=args.force, sem_kwargs=sem_kwargs)
    if not args.no_figures:
        recovery_figures(sim_key, exp_id, name, sem_kwargs)
        print(f"figures written to {FIGURES}")
