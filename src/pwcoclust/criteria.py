"""Evaluation criteria: ARI, misclassification rate, parameter errors, ICL-BIC."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score

from .model import relabel_theta, theta_keys
from .utils import match_labels


def ari(true: np.ndarray, est: np.ndarray) -> float:
    """Adjusted Rand index (Hubert & Arabie, 1985)."""
    return float(adjusted_rand_score(true, est))


def mcr(true: np.ndarray, est: np.ndarray) -> float:
    """Misclassification rate after the best one-to-one matching of the labels."""
    perm = match_labels(true, est)
    return float(np.mean(perm[est] != true))


def n_params(G: int, Lmu: int, Lsig: int, mode: str = "independent") -> int:
    """Number of free parameters.

    independent (paper, Sect. 3.1):  (G-1) + (Lmu-1) + (Lsig-1) + G*Lmu + G*Lsig
    joint:                           (G-1) + (Lmu*Lsig-1)       + G*Lmu + G*Lsig
    tied (classical LBM, L = Lmu):   (G-1) + (L-1) + 2*G*L       (paper, eq. (4))
    """
    if mode == "independent":
        return (G - 1) + (Lmu - 1) + (Lsig - 1) + G * (Lmu + Lsig)
    if mode == "joint":
        return (G - 1) + (Lmu * Lsig - 1) + G * (Lmu + Lsig)
    if mode == "tied":
        if Lmu != Lsig:
            raise ValueError("tied mode requires Lmu == Lsig")
        return (G - 1) + (Lmu - 1) + 2 * G * Lmu
    raise ValueError(f"unknown mode {mode!r}")


def icl_bic(loglik_c: float, n: int, p: int, G: int, Lmu: int, Lsig: int,
            mode: str = "independent") -> float:
    """ICL-BIC of the paper (Sect. 3.3), with each parameter group penalised by its sample size.

        ICL = log p(x, z^, wmu^, wsig^; theta^)
              - (G-1)/2 log n - (#column proportions)/2 log p - (#block parameters)/2 log(np)

    #column proportions = Lmu+Lsig-2 (independent), Lmu*Lsig-1 (joint), L-1 (tied);
    #block parameters  = G*(Lmu+Lsig) (independent, joint), 2*G*L (tied).
    """
    if mode == "independent":
        k_col, k_block = Lmu + Lsig - 2, G * (Lmu + Lsig)
    elif mode == "joint":
        k_col, k_block = Lmu * Lsig - 1, G * (Lmu + Lsig)
    elif mode == "tied":
        k_col, k_block = Lmu - 1, 2 * G * Lmu
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return float(loglik_c - 0.5 * (G - 1) * np.log(n) - 0.5 * k_col * np.log(p)
                 - 0.5 * k_block * np.log(n * p))


def perms_to_truth(z_hat, wmu_hat, wsig_hat, z, wmu, wsig, G: int, Lmu: int, Lsig: int,
                   mode: str = "independent"):
    """(perm_z, perm_mu, perm_sig) sending the estimated labels onto the true ones.

    The matching is done on the partitions (Hungarian algorithm on the
    contingency tables), separately for rows, columns by means and columns
    by variances. Requires the same numbers of clusters as the truth.
    """
    perm_z = match_labels(z, z_hat, G, G)
    perm_mu = match_labels(wmu, wmu_hat, Lmu, Lmu)
    perm_sig = perm_mu if mode == "tied" else match_labels(wsig, wsig_hat, Lsig, Lsig)
    return perm_z, perm_mu, perm_sig


def align_theta_to_truth(theta_hat: dict, z_hat, wmu_hat, wsig_hat, z, wmu, wsig,
                         mode: str = "independent") -> dict:
    """Relabel the estimated parameters so that their clusters match the true ones."""
    G, Lmu = theta_hat["mu"].shape
    Lsig = theta_hat["sig2"].shape[1]
    perms = perms_to_truth(z_hat, wmu_hat, wsig_hat, z, wmu, wsig, G, Lmu, Lsig, mode)
    return relabel_theta(theta_hat, *perms, mode)


def parameter_errors(theta_hat: dict, theta_true: dict, mode: str = "independent") -> dict:
    """Sum of absolute errors per parameter group, as in the paper:

        Delta_mu = sum_{g, l} |mu^_{gl} - mu_{gl}|   (same for sig2, pi, rho_mu, rho_sig)

    ``theta_hat`` must already be aligned on the truth (see :func:`align_theta_to_truth`).
    """
    names = {"pi": "d_pi", "mu": "d_mu", "sig2": "d_sig2", "rho_mu": "d_rho_mu",
             "rho_sig": "d_rho_sig", "rho_joint": "d_rho_joint"}
    return {names[k]: float(np.abs(np.asarray(theta_hat[k]) - np.asarray(theta_true[k])).sum())
            for k in theta_keys(mode)}
