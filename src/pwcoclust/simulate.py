"""Simulation of data from the parameter-wise Gaussian latent block model.

    z_i ~ M(1; pi)                        (row clusters)
    (wmu_j, wsig_j) ~ rho_mu (x) rho_sig  (independent column partitions, as in the paper)
                   or rho_joint           (joint law, extension of this repository)
    x_ij | z, wmu, wsig ~ N(mu[z_i, wmu_j], sig2[z_i, wsig_j])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import as_rng, exact_labels


@dataclass
class SimulatedData:
    """Data matrix, true partitions and true parameters."""

    x: np.ndarray
    z: np.ndarray
    wmu: np.ndarray
    wsig: np.ndarray
    theta: dict
    mode: str  # "independent" or "joint"


def _draw_labels(N, probs, exact, rng):
    probs = np.asarray(probs, dtype=float)
    if exact:
        return exact_labels(N, probs, rng)
    return rng.choice(probs.size, size=N, p=probs / probs.sum())


def simulate(n: int, p: int, mu, sig2, pi, rho_mu=None, rho_sig=None, rho_joint=None,
             exact_sizes: bool = True, seed=None) -> SimulatedData:
    """Simulate an ``n x p`` matrix from the parameter-wise model.

    Parameters
    ----------
    mu : (G, Lmu) array of block means.
    sig2 : (G, Lsig) array of block variances.
    pi : (G,) row proportions.
    rho_mu, rho_sig : (Lmu,), (Lsig,) column proportions (independent mode).
    rho_joint : (Lmu, Lsig) joint law of (wmu_j, wsig_j). If given, the column
        labels are drawn jointly and ``rho_mu``/``rho_sig`` must be omitted.
    exact_sizes : if True (default), cluster sizes are fixed to ``round(N * prop)``
        instead of being multinomial. This is what the paper must have done: its
        errors on the proportions are of order 1e-15 (Tables 1 and 3), which is
        impossible with multinomial sizes.
    """
    rng = as_rng(seed)
    mu = np.asarray(mu, dtype=float)
    sig2 = np.asarray(sig2, dtype=float)
    pi = np.asarray(pi, dtype=float)
    G, Lmu = mu.shape
    Lsig = sig2.shape[1]
    if sig2.shape[0] != G or pi.size != G:
        raise ValueError("mu, sig2 and pi must have the same number of row clusters")

    z = _draw_labels(n, pi, exact_sizes, rng)
    if rho_joint is not None:
        if rho_mu is not None or rho_sig is not None:
            raise ValueError("give either (rho_mu, rho_sig) or rho_joint, not both")
        rho_joint = np.asarray(rho_joint, dtype=float)
        if rho_joint.shape != (Lmu, Lsig):
            raise ValueError(f"rho_joint must have shape {(Lmu, Lsig)}")
        pair = _draw_labels(p, rho_joint.ravel(), exact_sizes, rng)
        wmu, wsig = np.divmod(pair, Lsig)
        theta = dict(pi=pi, rho_joint=rho_joint / rho_joint.sum(), mu=mu, sig2=sig2)
        mode = "joint"
    else:
        rho_mu = np.asarray(rho_mu, dtype=float)
        rho_sig = np.asarray(rho_sig, dtype=float)
        if rho_mu.size != Lmu or rho_sig.size != Lsig:
            raise ValueError("rho_mu / rho_sig sizes do not match mu / sig2")
        wmu = _draw_labels(p, rho_mu, exact_sizes, rng)
        wsig = _draw_labels(p, rho_sig, exact_sizes, rng)
        theta = dict(pi=pi, rho_mu=rho_mu, rho_sig=rho_sig, mu=mu, sig2=sig2)
        mode = "independent"

    mean = mu[z][:, wmu]
    sd = np.sqrt(sig2[z][:, wsig])
    x = mean + sd * rng.standard_normal((n, p))
    return SimulatedData(x=x, z=z, wmu=wmu, wsig=wsig, theta=theta, mode=mode)
