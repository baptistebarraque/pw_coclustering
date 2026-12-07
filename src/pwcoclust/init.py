"""Starting partitions for SEM-Gibbs.

The paper does not say how the algorithm is initialised. Two strategies:

* ``kmeans_init``: k-means on the rows gives z; then, z being fixed, each
  column j is described by its G within-row-cluster means (s1[g, j] / n_g) and
  by its G within-row-cluster log-variances, and k-means on these two profiles
  gives wmu and wsig. Clustering the columns on their *raw* variance instead
  recovers wsig poorly (the variance of a column mixes the row clusters).
* ``random_init``: uniform labels (every cluster non-empty).
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .utils import ensure_nonempty


def _kmeans(features: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    if K == 1:
        return np.zeros(features.shape[0], dtype=int)
    km = KMeans(n_clusters=K, n_init=10, random_state=int(rng.integers(2**31 - 1)))
    return ensure_nonempty(km.fit_predict(features).astype(int), K, rng)


def column_profiles(x: np.ndarray, z: np.ndarray, G: int, eps: float = 1e-12):
    """Within-row-cluster means and log-variances of each column, both (p, G)."""
    means = np.empty((x.shape[1], G))
    logvars = np.empty((x.shape[1], G))
    for g in range(G):
        xg = x[z == g]
        means[:, g] = xg.mean(axis=0)
        logvars[:, g] = np.log(xg.var(axis=0) + eps)
    return means, logvars


def kmeans_init(x: np.ndarray, G: int, Lmu: int, Lsig: int, mode: str,
                rng: np.random.Generator):
    """(z, wmu, wsig) from k-means on rows, then on column mean / log-variance profiles."""
    z = _kmeans(x, G, rng)
    means, logvars = column_profiles(x, z, G)
    if mode == "tied":
        feats = StandardScaler().fit_transform(np.hstack([means, logvars]))
        wmu = _kmeans(feats, Lmu, rng)
        return z, wmu, wmu.copy()
    return z, _kmeans(means, Lmu, rng), _kmeans(logvars, Lsig, rng)


def random_init(n: int, p: int, G: int, Lmu: int, Lsig: int, mode: str,
                rng: np.random.Generator):
    """(z, wmu, wsig) drawn uniformly, every cluster non-empty."""
    z = ensure_nonempty(rng.integers(G, size=n), G, rng)
    wmu = ensure_nonempty(rng.integers(Lmu, size=p), Lmu, rng)
    if mode == "tied":
        return z, wmu, wmu.copy()
    return z, wmu, ensure_nonempty(rng.integers(Lsig, size=p), Lsig, rng)
