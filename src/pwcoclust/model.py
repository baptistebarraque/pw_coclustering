"""The parameter-wise Gaussian latent block model: shared quantities.

Notation (same everywhere in the package)
-----------------------------------------
x      : (n, p) data
z      : (n,)  row labels in {0..G-1}
wmu    : (p,)  column labels "by means" in {0..Lmu-1}
wsig   : (p,)  column labels "by variances" in {0..Lsig-1}
theta  : dict with
         pi (G,), mu (G, Lmu), sig2 (G, Lsig) and
         rho_mu (Lmu,), rho_sig (Lsig,)   for mode "independent" (the paper) and "tied"
         rho_joint (Lmu, Lsig)           for mode "joint" (extension)

Modes
-----
independent : the model of Gallaugher et al. (2023), wmu and wsig independent.
joint       : (wmu_j, wsig_j) drawn from a joint law rho_joint on Lmu x Lsig cells.
tied        : wmu = wsig (Lmu = Lsig = L): the classical Gaussian LBM, used as a
              baseline and as an internal check. rho_mu and rho_sig are then equal.

"Unfolded" parameters: ``M = mu[:, wmu]`` and ``S = sig2[:, wsig]`` are (G, p)
matrices giving the mean and variance of column j in row cluster g.

Sufficient statistics of a row partition (they do not depend on the columns):
    n_g = #{i : z_i = g},  s1[g, j] = sum_{i in g} x_ij,  s2[g, j] = sum_{i in g} x_ij^2
and the within-block residual sum of squares for given column means M:
    R[g, j] = sum_{i in g} (x_ij - M[g, j])^2 = s2 - 2 M s1 + n_g M^2.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.special import xlogy

from .utils import counts, inverse_perm, one_hot

MODES = ("independent", "joint", "tied")
LOG_2PI = np.log(2.0 * np.pi)


class BlockStats(NamedTuple):
    """Row-cluster sufficient statistics: n (G,), s1 (G, p), s2 (G, p)."""

    n: np.ndarray
    s1: np.ndarray
    s2: np.ndarray


def block_stats(x: np.ndarray, x2: np.ndarray, z: np.ndarray, G: int) -> BlockStats:
    """Sufficient statistics of the row partition ``z`` (``x2 = x**2`` is precomputed)."""
    Z = one_hot(z, G)
    return BlockStats(n=Z.sum(axis=0), s1=Z.T @ x, s2=Z.T @ x2)


def residuals(stats: BlockStats, M: np.ndarray) -> np.ndarray:
    """R[g, j] = sum_{i in g} (x_ij - M[g, j])^2, computed from the statistics."""
    return stats.s2 - 2.0 * M * stats.s1 + stats.n[:, None] * M * M


def theta_keys(mode: str) -> tuple[str, ...]:
    if mode == "joint":
        return ("pi", "rho_joint", "mu", "sig2")
    return ("pi", "rho_mu", "rho_sig", "mu", "sig2")


def column_log_prior(wmu: np.ndarray, wsig: np.ndarray, theta: dict, mode: str) -> float:
    """log p(wmu, wsig; rho), summed over columns."""
    if mode == "joint":
        Lmu, Lsig = theta["rho_joint"].shape
        return float(xlogy(counts(wmu * Lsig + wsig, Lmu * Lsig), theta["rho_joint"].ravel()).sum())
    lp = xlogy(counts(wmu, theta["rho_mu"].size), theta["rho_mu"]).sum()
    if mode == "independent":
        lp += xlogy(counts(wsig, theta["rho_sig"].size), theta["rho_sig"]).sum()
    return float(lp)


def complete_loglik(stats: BlockStats, wmu: np.ndarray, wsig: np.ndarray, theta: dict,
                    mode: str) -> float:
    """Complete-data log-likelihood log p(x, z, wmu, wsig; theta), constant included.

        sum_i log pi_{z_i} + log p(wmu, wsig; rho)
        - 1/2 sum_{i,j} [ log(2 pi) + log S[z_i, j] + (x_ij - M[z_i, j])^2 / S[z_i, j] ]

    The data term is computed from the block statistics in O(G p).
    """
    n = stats.n.sum()
    p = wmu.size
    M = theta["mu"][:, wmu]
    S = theta["sig2"][:, wsig]
    R = residuals(stats, M)
    gauss = -0.5 * (n * p * LOG_2PI + (stats.n[:, None] * np.log(S)).sum() + (R / S).sum())
    rows = xlogy(stats.n, theta["pi"]).sum()
    return float(rows + column_log_prior(wmu, wsig, theta, mode) + gauss)


def complete_loglik_x(x: np.ndarray, z: np.ndarray, wmu: np.ndarray, wsig: np.ndarray,
                      theta: dict, mode: str) -> float:
    """Same as :func:`complete_loglik`, starting from the data matrix."""
    G = theta["pi"].size
    return complete_loglik(block_stats(x, x * x, z, G), wmu, wsig, theta, mode)


def relabel_theta(theta: dict, perm_z: np.ndarray, perm_mu: np.ndarray, perm_sig: np.ndarray,
                  mode: str) -> dict:
    """Parameters after the relabelling ``z -> perm_z[z]``, ``wmu -> perm_mu[wmu]``, ...

    A label k becomes perm[k], so the new parameter at position perm[k] is the
    old one at position k, i.e. ``new = old[inverse_perm(perm)]``.
    """
    iz, imu, isig = inverse_perm(perm_z), inverse_perm(perm_mu), inverse_perm(perm_sig)
    out = dict(pi=theta["pi"][iz], mu=theta["mu"][iz][:, imu], sig2=theta["sig2"][iz][:, isig])
    if mode == "joint":
        out["rho_joint"] = theta["rho_joint"][imu][:, isig]
    else:
        out["rho_mu"] = theta["rho_mu"][imu]
        out["rho_sig"] = theta["rho_sig"][isig]
    return out


def relabel_trace(trace: dict, perm_z: np.ndarray, perm_mu: np.ndarray, perm_sig: np.ndarray,
                  mode: str) -> dict:
    """:func:`relabel_theta` applied to every iteration of a SEM-Gibbs trace."""
    keys = theta_keys(mode)
    T = trace["pi"].shape[0]
    steps = [relabel_theta({k: trace[k][t] for k in keys}, perm_z, perm_mu, perm_sig, mode)
             for t in range(T)]
    out = {k: np.stack([s[k] for s in steps]) for k in keys}
    out["loglik"] = trace["loglik"]
    return out
