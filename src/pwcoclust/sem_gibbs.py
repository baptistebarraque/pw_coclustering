"""SEM-Gibbs for the parameter-wise Gaussian latent block model.

Algorithm (Gallaugher, Biernacki & McNicholas, 2023, Sect. 3.2). From a
starting partition, repeat n_burn + n_iter times:

    SE-step  z    ~ p(z    | x, wmu, wsig; theta)     rows, independent given the columns
             wmu  ~ p(wmu  | x, z, wsig;  theta)      columns by means
             wsig ~ p(wsig | x, z, wmu;   theta)      columns by variances
    M-step   theta = argmax log p(x, z, wmu, wsig; theta)

then theta^ = mean of the n_iter post-burn-in values, and the final partitions
are the most frequent labels over n_final SE-steps run at theta^ fixed.

What this implementation adds to the paper (each point is a choice the paper
leaves unspecified, or a correction):

* ``col_sampler="pair"`` draws the couple (wmu_j, wsig_j) at once among the
  Lmu * Lsig combinations (blocked Gibbs). It is the default for the joint
  law: with empty cells in rho_joint, the alternate sampler cannot move between
  two occupied cells that differ on both coordinates.
* ``m_rule="ecm"``: in a super-block (g, l_mu) the columns have different
  variances sig2[g, wsig_j], so the maximiser in mu is a 1/sig2-weighted mean,
  not the plain mean used in the paper; mu and sig2 are then updated in turn
  (ECM). ``m_rule="paper"`` gives the M-step of the paper. Both coincide in the
  tied (classical LBM) mode.
* Label switching: after burn-in, every state is relabelled to agree with the
  state at the end of burn-in (Hungarian algorithm on the contingency tables)
  before theta is averaged. The paper averages without mentioning it.
* Empty clusters: a draw that empties a cluster is redrawn (up to
  ``max_resample`` times), then the previous labels are kept; the number of
  rejected draws is reported in ``n_empty``.
* Variances are floored at ``rel_var_floor * var(x)`` (degeneracy).
* Several chains (``n_init``), the one with the highest complete-data
  log-likelihood at (z^, wmu^, wsig^, theta^) is kept.
"""

from __future__ import annotations

import time

import numpy as np

from .criteria import icl_bic, n_params
from .init import kmeans_init, random_init
from .model import (MODES, BlockStats, block_stats, complete_loglik, relabel_theta,
                    residuals)
from .utils import as_rng, counts, ensure_nonempty, match_labels, one_hot, sample_categorical


def _log(a):
    """log with log(0) = -inf and no warning (empty cells of rho_joint)."""
    with np.errstate(divide="ignore"):
        return np.log(a)


# ---------------------------------------------------------------------------
# SE-step: conditional log-probabilities (each up to a constant per row)
# ---------------------------------------------------------------------------
def logp_z(x: np.ndarray, x2: np.ndarray, wmu: np.ndarray, wsig: np.ndarray,
           theta: dict) -> np.ndarray:
    """log P(z_i = g | x, wmu, wsig; theta) + const_i, shape (n, G).

        log t_ig = log pi_g - 1/2 sum_j log S_gj
                   - 1/2 [ x^2 (1/S)^T - 2 x (M/S)^T + sum_j M_gj^2 / S_gj ]_ig

    with M = mu[:, wmu] and S = sig2[:, wsig] (both G x p).
    """
    M = theta["mu"][:, wmu]
    S = theta["sig2"][:, wsig]
    invS = 1.0 / S
    quad = x2 @ invS.T - 2.0 * (x @ (M * invS).T) + (M * M * invS).sum(axis=1)
    return _log(theta["pi"]) - 0.5 * np.log(S).sum(axis=1) - 0.5 * quad


def loglik_wmu(stats: BlockStats, wsig: np.ndarray, theta: dict) -> np.ndarray:
    """Data term of log P(wmu_j = l | x, z, wsig; theta) + const_j, shape (p, Lmu).

        sum_g ( mu_gl s1_gj - 1/2 n_g mu_gl^2 ) / S_gj

    (the term in s2_gj does not depend on l and is dropped).
    """
    mu = theta["mu"]
    invS = 1.0 / theta["sig2"][:, wsig]
    return (stats.s1 * invS).T @ mu - 0.5 * ((stats.n[:, None] * invS).T @ (mu * mu))


def loglik_wsig(stats: BlockStats, wmu: np.ndarray, theta: dict) -> np.ndarray:
    """Data term of log P(wsig_j = m | x, z, wmu; theta) + const_j, shape (p, Lsig).

        -1/2 sum_g [ n_g log sig2_gm + R_gj / sig2_gm ],   R = s2 - 2 M s1 + n_g M^2
    """
    sig2 = theta["sig2"]
    R = residuals(stats, theta["mu"][:, wmu])
    return -0.5 * (stats.n @ np.log(sig2))[None, :] - 0.5 * (R.T @ (1.0 / sig2))


def loglik_wpair(stats: BlockStats, theta: dict) -> np.ndarray:
    """Data term of log P((wmu_j, wsig_j) = (l, m) | x, z; theta) + const_j, shape (p, Lmu, Lsig).

        -1/2 sum_g [ n_g log sig2_gm + (s2_gj - 2 mu_gl s1_gj + n_g mu_gl^2) / sig2_gm ]
    """
    mu, sig2 = theta["mu"], theta["sig2"]
    G, Lmu = mu.shape
    Lsig = sig2.shape[1]
    inv = 1.0 / sig2
    a = stats.n @ np.log(sig2)                                   # (Lsig,)
    b = stats.s2.T @ inv                                         # (p, Lsig)
    mu_over_sig2 = (mu[:, :, None] * inv[:, None, :]).reshape(G, Lmu * Lsig)
    c = (stats.s1.T @ mu_over_sig2).reshape(-1, Lmu, Lsig)       # (p, Lmu, Lsig)
    d = np.einsum("g,gl,gm->lm", stats.n, mu * mu, inv)          # (Lmu, Lsig)
    return c - 0.5 * (a[None, None, :] + b[:, None, :] + d[None, :, :])


# ---------------------------------------------------------------------------
# M-step
# ---------------------------------------------------------------------------
def _sig2_given_mu(stats: BlockStats, mu: np.ndarray, wmu: np.ndarray, Wsig: np.ndarray,
                   var_floor: float) -> np.ndarray:
    """sig2_gm = sum_{j: wsig_j = m} R_gj / (n_g d_m), R computed with M = mu[:, wmu]."""
    R = residuals(stats, mu[:, wmu])
    return np.maximum((R @ Wsig) / np.outer(stats.n, Wsig.sum(axis=0)), var_floor)


def m_step(stats: BlockStats, wmu: np.ndarray, wsig: np.ndarray, Lmu: int, Lsig: int,
           mode: str = "independent", m_rule: str = "ecm", n_ecm: int = 5,
           var_floor: float = 0.0) -> dict:
    """Parameters maximising the complete-data log-likelihood given (z, wmu, wsig).

    Proportions: pi = n_g / n, rho_mu = d_mu / p, rho_sig = d_sig / p,
    rho_joint = Wmu^T Wsig / p (joint mode).

    m_rule="paper":  mu_gl = (Z^T x Wmu)_gl / (n_g d_l)            (plain block mean)
                     sig2_gm = (Z^T (x - M)^2 Wsig)_gm / (n_g d_m)
    m_rule="ecm":    start from the paper's values, then n_ecm cycles of
                     mu_gl = ((s1 / S) Wmu)_gl / ((n_g / S) Wmu)_gl  (1/sig2-weighted mean)
                     sig2 given mu as above.
    Each conditional update increases the complete log-likelihood, so "ecm" is
    never below "paper".
    """
    p = wmu.size
    Wmu, Wsig = one_hot(wmu, Lmu), one_hot(wsig, Lsig)
    theta = {"pi": stats.n / stats.n.sum()}
    if mode == "joint":
        theta["rho_joint"] = (Wmu.T @ Wsig) / p
    else:
        theta["rho_mu"] = Wmu.sum(axis=0) / p
        theta["rho_sig"] = Wsig.sum(axis=0) / p
    mu = (stats.s1 @ Wmu) / np.outer(stats.n, Wmu.sum(axis=0))
    sig2 = _sig2_given_mu(stats, mu, wmu, Wsig, var_floor)
    if m_rule == "ecm" and mode != "tied":
        for _ in range(n_ecm):
            invS = 1.0 / sig2[:, wsig]
            mu = ((stats.s1 * invS) @ Wmu) / ((stats.n[:, None] * invS) @ Wmu)
            sig2 = _sig2_given_mu(stats, mu, wmu, Wsig, var_floor)
    theta["mu"] = mu
    theta["sig2"] = sig2
    return theta


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------
class SEMGibbs:
    """SEM-Gibbs estimation of the parameter-wise Gaussian co-clustering model.

    Parameters
    ----------
    G, Lmu, Lsig : numbers of row clusters, column clusters by means and by variances.
    mode : "independent" (the paper), "joint" (joint law of (wmu_j, wsig_j)) or
        "tied" (classical Gaussian LBM, wmu = wsig; needs Lmu == Lsig).
    col_sampler : "alternate" (wmu | wsig, then wsig | wmu, as in the paper) or
        "pair" (the couple (wmu_j, wsig_j) at once). Default: "pair" in joint mode,
        "alternate" otherwise. Ignored in tied mode.
    m_rule : "ecm" (default) or "paper", see :func:`m_step`.
    n_ecm : number of ECM cycles when m_rule="ecm".
    n_burn, n_iter, n_final : burn-in iterations, iterations averaged into theta^,
        SE-steps at theta^ for the final partitions (paper: 20, 100, 20).
    n_init : number of chains; the one with the highest complete log-likelihood is kept.
    init : "mixed" (first chain k-means, the others random), "kmeans" or "random".
    max_resample : a draw that empties a cluster is redrawn up to this many times,
        after which the previous labels are kept.
    rel_var_floor : variances are floored at ``rel_var_floor * var(x)``.
    seed : int, SeedSequence or Generator.

    Attributes after :meth:`fit`
    ----------------------------
    z, wmu, wsig : final partitions (majority vote over the n_final SE-steps).
    theta : estimated parameters (mean over post-burn-in iterations, labels aligned).
    trace : dict of arrays with one row per iteration (burn-in included): every
        parameter of theta plus "loglik" (complete-data log-likelihood).
    loglik : complete-data log-likelihood at (z, wmu, wsig, theta).
    icl : ICL-BIC criterion.  n_params : number of free parameters.
    n_combined : number of non-empty (wmu, wsig) combinations.
    n_empty : draws rejected because they emptied a cluster (kept chain).
    n_switches : post-burn-in iterations where a label switch was undone (kept chain).
    init_logliks : final complete log-likelihood of every chain.  best_init : kept chain.
    time : wall-clock time of :meth:`fit` in seconds, all chains included.
    """

    def __init__(self, G: int, Lmu: int, Lsig: int, mode: str = "independent", *,
                 col_sampler: str | None = None, m_rule: str = "ecm", n_ecm: int = 5,
                 n_burn: int = 20, n_iter: int = 100, n_final: int = 20, n_init: int = 5,
                 init: str = "mixed", max_resample: int = 10, rel_var_floor: float = 1e-6,
                 seed=None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "tied" and Lmu != Lsig:
            raise ValueError("tied mode (classical LBM) requires Lmu == Lsig")
        if col_sampler is None:
            col_sampler = "pair" if mode == "joint" else "alternate"
        if col_sampler not in ("alternate", "pair"):
            raise ValueError("col_sampler must be 'alternate' or 'pair'")
        if m_rule not in ("paper", "ecm"):
            raise ValueError("m_rule must be 'paper' or 'ecm'")
        if init not in ("mixed", "kmeans", "random"):
            raise ValueError("init must be 'mixed', 'kmeans' or 'random'")
        if n_iter < 1 or n_init < 1 or n_burn < 0 or n_final < 0:
            raise ValueError("need n_iter >= 1, n_init >= 1, n_burn >= 0, n_final >= 0")
        self.G, self.Lmu, self.Lsig, self.mode = G, Lmu, Lsig, mode
        self.col_sampler, self.m_rule, self.n_ecm = col_sampler, m_rule, n_ecm
        self.n_burn, self.n_iter, self.n_final = n_burn, n_iter, n_final
        self.n_init, self.init, self.max_resample = n_init, init, max_resample
        self.rel_var_floor, self.seed = rel_var_floor, seed

    # ----------------------------------------------------------------- fit
    def fit(self, x: np.ndarray, init_partition=None, extra_starts=None) -> "SEMGibbs":
        """Fit the model to ``x`` (n x p).

        ``init_partition=(z, wmu, wsig)`` starts a single chain from the given
        partition instead of the ``n_init`` default starts.
        ``extra_starts``: list of partitions (z, wmu, wsig), each starting one more
        chain after the ``n_init`` default ones (which are unchanged by it). Used to
        start the joint model from a fit of the independent one, which it contains.
        """
        t0 = time.perf_counter()
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("x must be a finite 2-D array")
        n, p = x.shape
        x2 = x * x
        var_floor = self.rel_var_floor * x.var()
        extra = list(extra_starts or [])
        if init_partition is not None and extra:
            raise ValueError("give init_partition or extra_starts, not both")
        rngs = as_rng(self.seed).spawn(1 if init_partition is not None
                                       else self.n_init + len(extra))

        chains = []
        for k, rng in enumerate(rngs):
            given = init_partition if init_partition is not None else (
                extra[k - self.n_init] if k >= self.n_init else None)
            start = self._start(x, k, rng, given)
            chains.append(self._run_chain(x, x2, *start, rng=rng, var_floor=var_floor))

        self.init_logliks = np.array([c["loglik"] for c in chains])
        self.best_init = int(np.argmax(self.init_logliks))
        best = chains[self.best_init]
        for key in ("z", "wmu", "wsig", "theta", "trace", "loglik", "n_empty", "n_switches"):
            setattr(self, key, best[key])
        self.n_params = n_params(self.G, self.Lmu, self.Lsig, self.mode)
        self.icl = icl_bic(self.loglik, n, p, self.G, self.Lmu, self.Lsig, self.mode)
        self.n_combined = int(np.unique(self.wmu * self.Lsig + self.wsig).size)
        self.time = time.perf_counter() - t0
        return self

    # ------------------------------------------------------------ internals
    def _start(self, x, k, rng, init_partition):
        if init_partition is not None:
            z, wmu, wsig = (np.asarray(a, dtype=int).copy() for a in init_partition)
            return z, wmu, (wmu.copy() if self.mode == "tied" else wsig)
        if self.init == "kmeans" or (self.init == "mixed" and k == 0):
            return kmeans_init(x, self.G, self.Lmu, self.Lsig, self.mode, rng)
        return random_init(*x.shape, self.G, self.Lmu, self.Lsig, self.mode, rng)

    def _m_step(self, stats, wmu, wsig, var_floor):
        return m_step(stats, wmu, wsig, self.Lmu, self.Lsig, self.mode, self.m_rule,
                      self.n_ecm, var_floor)

    def _run_chain(self, x, x2, z, wmu, wsig, rng, var_floor) -> dict:
        G, Lmu, Lsig, mode = self.G, self.Lmu, self.Lsig, self.mode
        n, p = x.shape
        z = ensure_nonempty(z, G, rng)
        wmu = ensure_nonempty(wmu, Lmu, rng)
        wsig = wmu.copy() if mode == "tied" else ensure_nonempty(wsig, Lsig, rng)
        theta = self._m_step(block_stats(x, x2, z, G), wmu, wsig, var_floor)

        T = self.n_burn + self.n_iter
        trace = {k: np.empty((T,) + v.shape) for k, v in theta.items()}
        trace["loglik"] = np.empty(T)
        n_empty = n_switches = 0
        ref = (z.copy(), wmu.copy(), wsig.copy()) if self.n_burn == 0 else None

        for t in range(T):
            z, wmu, wsig, stats, n_bad = self._se_step(x, x2, z, wmu, wsig, theta, rng, guard=True)
            n_empty += n_bad
            theta = self._m_step(stats, wmu, wsig, var_floor)
            trace["loglik"][t] = complete_loglik(stats, wmu, wsig, theta, mode)
            if t == self.n_burn - 1:
                ref = (z.copy(), wmu.copy(), wsig.copy())
            elif t >= self.n_burn:
                z, wmu, wsig, theta, switched = self._align(ref, z, wmu, wsig, theta)
                n_switches += switched
            for k, v in theta.items():
                trace[k][t] = v

        theta_hat = {k: trace[k][self.n_burn:].mean(axis=0) for k in theta}

        # Final partitions: SE-steps at theta^ fixed, then majority vote.
        votes_z, votes_mu, votes_sig = np.zeros((n, G)), np.zeros((p, Lmu)), np.zeros((p, Lsig))
        votes_pair = np.zeros((p, Lmu * Lsig))
        rows, cols = np.arange(n), np.arange(p)
        for _ in range(self.n_final):
            z, wmu, wsig, _, _ = self._se_step(x, x2, z, wmu, wsig, theta_hat, rng, guard=False)
            votes_z[rows, z] += 1
            votes_mu[cols, wmu] += 1
            votes_sig[cols, wsig] += 1
            votes_pair[cols, wmu * Lsig + wsig] += 1
        if self.n_final > 0:
            z = votes_z.argmax(axis=1)
            if mode == "joint":
                # vote on the couple: two separate votes can create a combination never drawn
                wmu, wsig = np.divmod(votes_pair.argmax(axis=1), Lsig)
            else:
                wmu, wsig = votes_mu.argmax(axis=1), votes_sig.argmax(axis=1)

        loglik = complete_loglik(block_stats(x, x2, z, G), wmu, wsig, theta_hat, mode)
        return dict(z=z, wmu=wmu, wsig=wsig, theta=theta_hat, trace=trace, loglik=loglik,
                    n_empty=n_empty, n_switches=n_switches)

    def _draw(self, logp, rng, guard, valid):
        """Draw labels; with ``guard``, redraw when ``valid(labels)`` fails (None if it keeps failing)."""
        n_bad = 0
        for _ in range(self.max_resample + 1 if guard else 1):
            labels = sample_categorical(logp, rng)
            if not guard or valid(labels):
                return labels, n_bad
            n_bad += 1
        return None, n_bad

    def _se_step(self, x, x2, z, wmu, wsig, theta, rng, guard):
        """One Gibbs sweep: rows, then columns. Returns (z, wmu, wsig, stats, n_bad)."""
        G, Lmu, Lsig, mode = self.G, self.Lmu, self.Lsig, self.mode
        p = wmu.size
        n_bad = 0

        # Rows: z | wmu, wsig
        new, k = self._draw(logp_z(x, x2, wmu, wsig, theta), rng, guard,
                            lambda lab: counts(lab, G).all())
        n_bad += k
        if new is not None:
            z = new
        stats = block_stats(x, x2, z, G)

        # Columns
        if mode == "tied":
            # Single partition: the (l, l) diagonal of the pair conditional.
            lp = _log(theta["rho_mu"])[None, :] + np.diagonal(loglik_wpair(stats, theta),
                                                                axis1=1, axis2=2)
            new, k = self._draw(lp, rng, guard, lambda lab: counts(lab, Lmu).all())
            n_bad += k
            if new is not None:
                wmu, wsig = new, new.copy()
        elif self.col_sampler == "pair":
            if mode == "joint":
                prior = _log(theta["rho_joint"])
            else:
                prior = _log(theta["rho_mu"])[:, None] + _log(theta["rho_sig"])[None, :]
            lp = (prior[None] + loglik_wpair(stats, theta)).reshape(p, Lmu * Lsig)

            def valid(lab):
                a, b = np.divmod(lab, Lsig)
                return counts(a, Lmu).all() and counts(b, Lsig).all()

            new, k = self._draw(lp, rng, guard, valid)
            n_bad += k
            if new is not None:
                wmu, wsig = np.divmod(new, Lsig)
        else:  # alternate: wmu | wsig, then wsig | (new) wmu
            if mode == "joint":
                prior_mu = _log(theta["rho_joint"])[:, wsig].T            # (p, Lmu)
            else:
                prior_mu = _log(theta["rho_mu"])[None, :]
            new, k = self._draw(prior_mu + loglik_wmu(stats, wsig, theta), rng, guard,
                                lambda lab: counts(lab, Lmu).all())
            n_bad += k
            if new is not None:
                wmu = new
            if mode == "joint":
                prior_sig = _log(theta["rho_joint"])[wmu, :]              # (p, Lsig)
            else:
                prior_sig = _log(theta["rho_sig"])[None, :]
            new, k = self._draw(prior_sig + loglik_wsig(stats, wmu, theta), rng, guard,
                                lambda lab: counts(lab, Lsig).all())
            n_bad += k
            if new is not None:
                wsig = new
        return z, wmu, wsig, stats, n_bad

    def _align(self, ref, z, wmu, wsig, theta):
        """Relabel the current state to agree with ``ref`` (undo label switching)."""
        G, Lmu, Lsig = self.G, self.Lmu, self.Lsig
        pz = match_labels(ref[0], z, G, G)
        pmu = match_labels(ref[1], wmu, Lmu, Lmu)
        psig = pmu if self.mode == "tied" else match_labels(ref[2], wsig, Lsig, Lsig)
        if (np.array_equal(pz, np.arange(G)) and np.array_equal(pmu, np.arange(Lmu))
                and np.array_equal(psig, np.arange(Lsig))):
            return z, wmu, wsig, theta, False
        theta = relabel_theta(theta, pz, pmu, psig, self.mode)
        return pz[z], pmu[wmu], psig[wsig], theta, True
