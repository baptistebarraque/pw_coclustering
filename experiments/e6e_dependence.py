"""E6 (e) - Strength of the dependence between wmu and wsig: when does the joint law pay off?

Scenario (a) hard of E6 (n = 100, p = 200, G = 3, Lmu = Lsig = 3, means divided
by 2), but the law of (wmu_j, wsig_j) moves from independence to the sparse
joint law of E6 while keeping the same margins:

    rho_t = (1 - t) * rho_mu (x) rho_sig + t * rho_sparse,   t in [0, 1]

with rho_mu, rho_sig the margins of rho_sparse. t = 0 is independence (the
paper's model is true), t = 1 is the sparse law of E6 (a). The dependence is
measured by the mutual information I(wmu; wsig) of rho_t (in nats).

Sizes fixed at the true values (3, 3, 3); on every dataset the paper's model
(independent, alternate sampler) and the joint model (pair sampler) are
fitted with the same seed. 20 datasets per level, SEM-Gibbs settings of E6.

    python experiments/e6e_dependence.py
    python experiments/e6e_dependence.py --n-datasets 2   # quick pilot

Outputs: results/e6e/{table.md, per_dataset.csv, datasets/*.json},
         figures/e6e_dependence.{pdf,png}
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import FIGURES, RESULTS, default_n_jobs, to_jsonable
from e6_joint_vs_independent import MU, RHO_JOINT, SEM_KWARGS, SIG2
from pwcoclust import SEMGibbs, ari, simulate
from pwcoclust.plotting import INK_2, ROW_COLORS, savefig, use_style

EXP_ID = 65   # dataset k of level t: SeedSequence([65, round(100 t), k]), distinct from E6
OUT = RESULTS / "e6e"
LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0]
VARIANTS = {"independent": ("independent", "alternate", "indépendant (article)"),
            "joint": ("joint", "pair", "joint")}

RHO_SPARSE = np.array(RHO_JOINT)
RHO_MU, RHO_SIG = RHO_SPARSE.sum(axis=1), RHO_SPARSE.sum(axis=0)


def rho_t(t):
    return (1 - t) * np.outer(RHO_MU, RHO_SIG) + t * RHO_SPARSE


def mutual_information(rho):
    prod = np.outer(rho.sum(axis=1), rho.sum(axis=0))
    m = rho > 0
    return float((rho[m] * np.log(rho[m] / prod[m])).sum())


def fit_one(t, k, variant, path):
    data_seed, algo_seed = np.random.SeedSequence([EXP_ID, round(100 * t), k]).spawn(2)
    sim = simulate(n=100, p=200, mu=(0.5 * np.array(MU)).tolist(), sig2=SIG2,
                   pi=[0.3, 0.3, 0.4], rho_joint=rho_t(t), seed=data_seed)
    mode, sampler, _ = VARIANTS[variant]
    fit = SEMGibbs(3, 3, 3, mode=mode, col_sampler=sampler, seed=algo_seed,
                   **SEM_KWARGS).fit(sim.x)
    row = dict(level=t, mi=mutual_information(rho_t(t)), dataset=k, variant=variant,
               icl=fit.icl, loglik=fit.loglik, n_params=fit.n_params,
               ari_r=ari(sim.z, fit.z), ari_cmu=ari(sim.wmu, fit.wmu),
               ari_csig=ari(sim.wsig, fit.wsig), n_combined=fit.n_combined, time=fit.time)
    path.write_text(json.dumps(to_jsonable(row), indent=1), encoding="utf-8")


def run(n_datasets, n_jobs, force):
    ds_dir = OUT / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(t, k, v, ds_dir / f"t{round(100 * t):03d}_{v}_{k:02d}.json")
            for t in LEVELS for k in range(n_datasets) for v in VARIANTS]
    todo = [job for job in jobs if force or not job[3].exists()]
    print(f"[e6e] {len(jobs) - len(todo)} fits done, {len(todo)} to run (n_jobs={n_jobs})")
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(fit_one)(*job) for job in todo)
    return pd.DataFrame([json.loads(job[3].read_text(encoding="utf-8")) for job in jobs])


def summarise(df):
    key = ["level", "mi", "dataset"]
    ind = df[df.variant == "independent"].set_index(key)
    joint = df[df.variant == "joint"].set_index(key)
    gap = (joint["icl"] - ind["icl"]).rename("icl_gap")
    w = pd.concat([gap, ind[["ari_cmu", "ari_csig", "ari_r"]].add_suffix("_ind"),
                   joint[["ari_cmu", "ari_csig", "ari_r"]].add_suffix("_joint")], axis=1)
    g = w.groupby(level=["level", "mi"])
    s = g.mean().drop(columns="icl_gap").assign(
        icl_gap=g["icl_gap"].mean(), icl_gap_sd=g["icl_gap"].std(),
        joint_wins=g["icl_gap"].agg(lambda v: int((v > 0).sum())), n=g["icl_gap"].size())
    return s.reset_index()


def make_table(s):
    lines = ["| t | I(wμ ; wΣ) (nats) | ICL joint − ICL article | jeux où l'ICL préfère le joint "
             "| ARI μ article | ARI μ joint | ARI Σ article | ARI Σ joint | ARI lignes article "
             "| ARI lignes joint |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s.itertuples():
        lines.append(f"| {r.level:g} | {r.mi:.3f} | {r.icl_gap:.1f} ({r.icl_gap_sd:.1f}) | "
                     f"{r.joint_wins} / {r.n} | {r.ari_cmu_ind:.3f} | {r.ari_cmu_joint:.3f} | "
                     f"{r.ari_csig_ind:.3f} | {r.ari_csig_joint:.3f} | {r.ari_r_ind:.3f} | "
                     f"{r.ari_r_joint:.3f} |")
    lines += ["", "ρ_t = (1 − t) ρμ ⊗ ρΣ + t ρ_creuse, mêmes marges pour tout t ; t = 0 : "
                  "indépendance, t = 1 : loi creuse de E6 (a). Moyenne (écart-type) sur les jeux. "
                  "Tailles fixées aux vraies valeurs (3, 3, 3). Le modèle joint a 4 paramètres "
                  "de proportions de plus, soit une pénalité ICL de 2 log p ≈ 10,6."]
    return "\n".join(lines)


def figure(df, s):
    use_style()
    colors = {"independent": INK_2, "joint": ROW_COLORS[0]}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    w = df.pivot_table(index=["mi", "dataset"], columns="variant", values="icl").reset_index()
    gap = w["joint"] - w["independent"]
    axes[0].scatter(w["mi"], gap, s=14, color=ROW_COLORS[0], alpha=0.4, linewidth=0)
    axes[0].plot(s.mi, s.icl_gap, color=ROW_COLORS[0], lw=2, marker="o")
    axes[0].axhline(0, color=INK_2, lw=0.8, ls=":")
    axes[0].set_xlabel("information mutuelle I(wμ ; wΣ) (nats)")
    axes[0].set_title("ICL joint − ICL article (un point par jeu)")
    for v, col in [("independent", "ari_cmu_ind"), ("joint", "ari_cmu_joint")]:
        axes[1].plot(s.mi, s[col], color=colors[v], lw=2, marker="o", label=VARIANTS[v][2])
        d = df[df.variant == v]
        axes[1].scatter(d.mi, d.ari_cmu, s=12, color=colors[v], alpha=0.3, linewidth=0)
    axes[1].set_xlabel("information mutuelle I(wμ ; wΣ) (nats)")
    axes[1].set_title("ARI colonnes (μ)")
    axes[1].legend(frameon=False, loc="lower right")
    # ICL prefers the joint law, roughly, when p * I exceeds the extra penalty
    # (Lmu - 1)(Lsig - 1) / 2 * log p = 2 log p (partitions assumed equal)
    threshold = 2 * np.log(200) / 200
    shown = s[s.level.isin([0, 0.4, 0.6, 0.75, 0.9, 1.0])]
    for ax in axes:
        ax.axvline(threshold, color=INK_2, lw=0.8, ls="--")
        top = ax.secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
        top.set_ticks(shown.mi.tolist(), labels=[f"t = {t:g}" for t in shown.level])
        top.tick_params(labelsize=10, colors=INK_2)
    axes[0].annotate("p · I = 2 log p", (threshold, axes[0].get_ylim()[1]), xytext=(4, -16),
                     textcoords="offset points", color=INK_2, fontsize=11)
    fig.suptitle("Scénario (a) difficile, de l'indépendance (t = 0) à la loi creuse (t = 1), "
                 f"tailles connues, {int(s.n.iloc[0])} jeux par niveau", color=INK_2,
                 fontsize=14)
    fig.tight_layout()
    savefig(fig, FIGURES / "e6e_dependence")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-datasets", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=default_n_jobs())
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    df = run(args.n_datasets, args.n_jobs, args.force)
    s = summarise(df)
    table = make_table(s)
    (OUT / "table.md").write_text(table + "\n", encoding="utf-8")
    df.to_csv(OUT / "per_dataset.csv", index=False)
    print(table)
    figure(df, s)
    print(f"figure written to {FIGURES}")


if __name__ == "__main__":
    main()
