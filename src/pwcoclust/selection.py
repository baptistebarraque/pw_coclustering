"""Model selection with ICL-BIC (paper, Sect. 3.3).

``exhaustive`` fits SEM-Gibbs on every point of a grid of sizes and returns
one row per fit, sorted by decreasing ICL-BIC: the first row is the selected
model. In tied mode (classical LBM) there is a single column partition, so
the grid is over (G, L) with L taken from ``Lmu_values`` (``Lsig_values`` is
ignored).

The greedy search of the paper (Sect. 4.3) is not implemented yet.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .sem_gibbs import SEMGibbs


def grid(G_values, Lmu_values, Lsig_values, mode: str = "independent") -> list[tuple]:
    """List of (G, Lmu, Lsig) explored by :func:`exhaustive`."""
    if mode == "tied":
        return [(G, L, L) for G, L in product(G_values, Lmu_values)]
    return list(product(G_values, Lmu_values, Lsig_values))


def _fit(x, G, Lmu, Lsig, mode, seed, keep_fit, sem_kwargs):
    fit = SEMGibbs(G, Lmu, Lsig, mode=mode, seed=seed, **sem_kwargs).fit(x)
    row = dict(mode=mode, G=G, Lmu=Lmu, Lsig=Lsig, icl=fit.icl, loglik=fit.loglik,
               n_params=fit.n_params, n_combined=fit.n_combined, time=fit.time)
    if keep_fit:
        row["fit"] = fit
    return row


def exhaustive(x: np.ndarray, G_values, Lmu_values, Lsig_values, mode: str = "independent",
               *, seed=None, n_jobs: int = 1, keep_fits: bool = False,
               **sem_kwargs) -> pd.DataFrame:
    """Fit every model of the grid and rank them by ICL-BIC.

    Returns a DataFrame with columns mode, G, Lmu, Lsig, icl, loglik, n_params,
    n_combined, time (and ``fit``, the fitted :class:`SEMGibbs`, if ``keep_fits``),
    sorted by decreasing ICL. Each grid point gets its own child of ``seed``,
    so the result does not depend on ``n_jobs``.
    """
    points = grid(G_values, Lmu_values, Lsig_values, mode)
    seeds = np.random.SeedSequence(seed).spawn(len(points)) if not isinstance(
        seed, np.random.SeedSequence) else seed.spawn(len(points))
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_fit)(x, G, Lmu, Lsig, mode, s, keep_fits, sem_kwargs)
        for (G, Lmu, Lsig), s in zip(points, seeds))
    return pd.DataFrame(rows).sort_values("icl", ascending=False, ignore_index=True)
