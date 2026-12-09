"""E5, diagnostic: why ICL selects fits with a low row ARI on Fashion-MNIST.

For a few subsamples of E5 (same data, same seeds), we refit the grid of the
paper's model (and of the classical LBM), then restart one chain from the true
classes at the size chosen by ICL and at (8, 8). If that chain ends with a
lower ICL than the selected fit, the criterion itself prefers a partition that
does not follow the classes; if higher, the SEM-Gibbs runs missed it.

The same is done on the raw 0-255 scale (the paper does not say whether the
intensities are rescaled; E5 divides them by 255).

    python experiments/e5_diagnostic.py                  # subsamples 15, 3, 0
    python experiments/e5_diagnostic.py --subsamples 1 2

Output: results/e5/diagnostic.md (a few minutes with 11 processes).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_fashion_mnist as E  # noqa: E402
from pwcoclust.criteria import ari  # noqa: E402
from pwcoclust.selection import exhaustive  # noqa: E402
from pwcoclust.sem_gibbs import SEMGibbs  # noqa: E402

OUT = E.ROOT / "results" / "e5" / "diagnostic.md"
FAMILY_NAMES = {"tied": "LBM classique", "independent": "modèle de l'article"}


def subsample(k, scale):
    """Subsample k of E5; scale "255" keeps the raw intensities (same images, same noise draw)."""
    if scale == "0-1":
        return E.subsample(k)
    X, y = E.load_fashion_mnist()
    rng = np.random.default_rng(np.random.SeedSequence(1000 * E.EXP_ID + k).spawn(2)[0])
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), E.N_PER_CLASS, replace=False)
                          for c in E.CLASSES])
    x = X[idx].astype(float)
    x = np.where(x == 0, rng.normal(0.0, E.NOISE_SD, x.shape), x)
    return x, np.repeat([0, 1], E.N_PER_CLASS)


def class_start(x, labels, fit_row, family):
    """One chain from (true classes, columns of the grid fit), same SEM-Gibbs settings."""
    kw = {k: v for k, v in E.SEM_KWARGS.items() if k != "n_init"}
    g = SEMGibbs(E.G, fit_row.Lmu, fit_row.Lsig, mode=family, seed=123, **kw)
    g.fit(x, init_partition=(labels, fit_row.fit.wmu, fit_row.fit.wsig))
    return g


def run(k, scale, family, n_jobs):
    x, labels = subsample(k, scale)
    fam_seeds = np.random.SeedSequence(1000 * E.EXP_ID + k).spawn(2)[1].spawn(len(E.FAMILIES))
    seed = fam_seeds[list(E.FAMILIES).index(family)]
    res = exhaustive(x, [E.G], E.L_VALUES, E.L_VALUES, mode=family, seed=seed,
                     keep_fits=True, n_jobs=n_jobs, **E.SEM_KWARGS)
    res["ari"] = [ari(labels, f.z) for f in res.fit]
    best = res.iloc[0]
    sizes = [(best.Lmu, best.Lsig)]
    if family == "independent" and sizes[0] != (8, 8):
        sizes.append((8, 8))
    rows = []
    for lm, ls in sizes:
        r = res[(res.Lmu == lm) & (res.Lsig == ls)].iloc[0]
        g = class_start(x, labels, r, family)
        z = r.fit.z
        bright = x.mean(1)
        mixed = (labels == 1) & (z == np.bincount(z[labels == 0], minlength=2).argmax())
        rows.append(dict(
            subsample=k, scale=scale, family=FAMILY_NAMES[family],
            size=f"L = {lm}" if family == "tied" else f"({lm}, {ls})",
            selected="oui" if (lm, ls) == sizes[0] else "non",
            ari=r.ari, icl=r.icl, ari_class=ari(labels, g.z), icl_class=g.icl,
            sandals_with_tshirts=int(mixed.sum()),
            bright_mixed=bright[mixed].mean() if mixed.any() else np.nan,
            bright_other=bright[(labels == 1) & ~mixed].mean(),
            best_ari_grid=res.ari.max()))
    return rows


def write(df):
    lines = ["### E5, diagnostic : l'ICL préfère-t-il la partition en classes ?", "",
             "| échelle | sous-éch. | modèle | taille | choisie par l'ICL | ARI | ICL "
             "| ARI départ classes | ICL départ classes − ICL | sandales avec les t-shirts "
             "| intensité de ces sandales / des autres | meilleur ARI de la grille |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples(index=False):
        lines.append(
            f"| {r.scale} | {r.subsample} | {r.family} | {r.size} | {r.selected} | {r.ari:.3f} "
            f"| {r.icl:.0f} | {r.ari_class:.3f} | {r.icl_class - r.icl:+.0f} "
            f"| {r.sandals_with_tshirts} | {r.bright_mixed:.3f} / {r.bright_other:.3f} "
            f"| {r.best_ari_grid:.3f} |")
    lines += ["", "« départ classes » : une chaîne partie des vraies classes (colonnes du fit de la "
              "grille), mêmes réglages. Un écart d'ICL négatif signifie que le critère préfère la "
              "partition retenue à la partition en classes. Intensité : moyenne des pixels de "
              "l'image (échelle de la ligne)."]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subsamples", type=int, nargs="+", default=[15, 3, 0])
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    E.load_fashion_mnist()
    rows = []
    for scale in ["0-1", "255"]:
        for k in args.subsamples:
            for family in ["independent", "tied"]:
                rows += run(k, scale, family, args.n_jobs)
                print(rows[-1], flush=True)
    write(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
