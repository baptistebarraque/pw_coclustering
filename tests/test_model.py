"""Likelihood, conditional probabilities, M-step and criteria against naive implementations."""

import numpy as np
import pytest
from scipy.stats import norm

from pwcoclust import complete_loglik_x, icl_bic, m_step, n_params, simulate
from pwcoclust.model import block_stats, relabel_theta
from pwcoclust.sem_gibbs import logp_z, loglik_wmu, loglik_wpair, loglik_wsig
from pwcoclust.utils import normalize_log

from conftest import SIM1


def _theta(sim):
    return {k: np.asarray(v, dtype=float) for k, v in sim.theta.items()}


def _logpdf(x, mean, var):
    return norm.logpdf(x, loc=mean, scale=np.sqrt(var))


# --------------------------------------------------------- complete likelihood
def test_complete_loglik_matches_naive(small_sim):
    s, th = small_sim, _theta(small_sim)
    naive = (np.log(th["pi"][s.z]).sum() + np.log(th["rho_mu"][s.wmu]).sum()
             + np.log(th["rho_sig"][s.wsig]).sum()
             + _logpdf(s.x, th["mu"][s.z][:, s.wmu], th["sig2"][s.z][:, s.wsig]).sum())
    got = complete_loglik_x(s.x, s.z, s.wmu, s.wsig, th, "independent")
    assert got == pytest.approx(naive, rel=1e-12)


def test_tied_loglik_is_the_classical_lbm(small_sim):
    """Plan test 3: with wmu = wsig, the complete likelihood is the one of the Gaussian LBM."""
    s = small_sim
    rng = np.random.default_rng(3)
    G, L = 3, 2
    w = rng.integers(L, size=s.x.shape[1])
    th = dict(pi=np.array([0.2, 0.3, 0.5]), rho_mu=np.array([0.6, 0.4]),
              rho_sig=np.array([0.6, 0.4]), mu=rng.normal(size=(G, L)),
              sig2=rng.uniform(0.5, 2, size=(G, L)))
    lbm = 0.0
    for i in range(s.x.shape[0]):
        lbm += np.log(th["pi"][s.z[i]])
        for j in range(s.x.shape[1]):
            g, l = s.z[i], w[j]
            lbm += _logpdf(s.x[i, j], th["mu"][g, l], th["sig2"][g, l])
    lbm += np.log(th["rho_mu"][w]).sum()
    assert complete_loglik_x(s.x, s.z, w, w, th, "tied") == pytest.approx(lbm, rel=1e-12)


def test_loglik_invariant_under_relabelling(small_sim):
    s, th = small_sim, _theta(small_sim)
    pz, pmu, psig = np.array([2, 0, 1]), np.array([1, 0]), np.array([1, 2, 0])
    th2 = relabel_theta(th, pz, pmu, psig, "independent")
    a = complete_loglik_x(s.x, s.z, s.wmu, s.wsig, th, "independent")
    b = complete_loglik_x(s.x, pz[s.z], pmu[s.wmu], psig[s.wsig], th2, "independent")
    assert a == pytest.approx(b, rel=1e-12)


# --------------------------------------------- conditionals (plan tests 2 and 6)
def test_logp_z_matches_naive(small_sim):
    s, th = small_sim, _theta(small_sim)
    n, G = s.x.shape[0], 3
    naive = np.empty((n, G))
    for i in range(n):
        for g in range(G):
            naive[i, g] = np.log(th["pi"][g]) + _logpdf(
                s.x[i], th["mu"][g, s.wmu], th["sig2"][g, s.wsig]).sum()
    got = logp_z(s.x, s.x ** 2, s.wmu, s.wsig, th)
    np.testing.assert_allclose(normalize_log(got), normalize_log(naive), atol=1e-9)


def test_loglik_wmu_matches_naive(small_sim):
    s, th = small_sim, _theta(small_sim)
    p, Lmu = s.x.shape[1], 2
    naive = np.empty((p, Lmu))
    for j in range(p):
        for l in range(Lmu):
            naive[j, l] = _logpdf(s.x[:, j], th["mu"][s.z, l], th["sig2"][s.z, s.wsig[j]]).sum()
    got = loglik_wmu(block_stats(s.x, s.x ** 2, s.z, 3), s.wsig, th)
    np.testing.assert_allclose(normalize_log(got), normalize_log(naive), atol=1e-9)


def test_loglik_wsig_matches_naive(small_sim):
    s, th = small_sim, _theta(small_sim)
    p, Lsig = s.x.shape[1], 3
    naive = np.empty((p, Lsig))
    for j in range(p):
        for m in range(Lsig):
            naive[j, m] = _logpdf(s.x[:, j], th["mu"][s.z, s.wmu[j]], th["sig2"][s.z, m]).sum()
    got = loglik_wsig(block_stats(s.x, s.x ** 2, s.z, 3), s.wmu, th)
    np.testing.assert_allclose(normalize_log(got), normalize_log(naive), atol=1e-9)


def test_loglik_wpair_matches_naive(small_sim):
    s, th = small_sim, _theta(small_sim)
    p, Lmu, Lsig = s.x.shape[1], 2, 3
    naive = np.empty((p, Lmu, Lsig))
    for j in range(p):
        for l in range(Lmu):
            for m in range(Lsig):
                naive[j, l, m] = _logpdf(s.x[:, j], th["mu"][s.z, l], th["sig2"][s.z, m]).sum()
    got = loglik_wpair(block_stats(s.x, s.x ** 2, s.z, 3), th)
    np.testing.assert_allclose(normalize_log(got.reshape(p, -1)),
                               normalize_log(naive.reshape(p, -1)), atol=1e-9)


def test_pair_slice_equals_wmu_conditional(small_sim):
    """For wsig_j = m, the slice [:, :, m] of the pair conditional is the wmu conditional."""
    s, th = small_sim, _theta(small_sim)
    stats = block_stats(s.x, s.x ** 2, s.z, 3)
    pair = loglik_wpair(stats, th)
    for m in range(3):
        wsig_m = np.full(s.x.shape[1], m)
        np.testing.assert_allclose(normalize_log(loglik_wmu(stats, wsig_m, th)),
                                   normalize_log(pair[:, :, m]), atol=1e-9)


# ------------------------------------------------------------ M-step (tests 1, 7)
@pytest.mark.parametrize("m_rule", ["paper", "ecm"])
def test_m_step_recovers_theta_with_true_partitions(m_rule):
    sim = simulate(2000, 200, seed=2, **SIM1)
    stats = block_stats(sim.x, sim.x ** 2, sim.z, 3)
    th = m_step(stats, sim.wmu, sim.wsig, 2, 3, "independent", m_rule)
    for k in ("pi", "rho_mu", "rho_sig", "mu", "sig2"):
        np.testing.assert_allclose(th[k], sim.theta[k], atol=0.05, err_msg=k)


def test_ecm_never_below_paper_m_step():
    """Plan test 7, on a scenario where variances within a row cluster are very contrasted."""
    sim = simulate(300, 120, mu=[[0.0, 1.0], [2.0, -1.0]], sig2=[[0.05, 5.0], [4.0, 0.1]],
                   pi=[0.5, 0.5], rho_mu=[0.5, 0.5], rho_sig=[0.5, 0.5], seed=4)
    stats = block_stats(sim.x, sim.x ** 2, sim.z, 2)
    th_p = m_step(stats, sim.wmu, sim.wsig, 2, 2, "independent", "paper")
    th_e = m_step(stats, sim.wmu, sim.wsig, 2, 2, "independent", "ecm")
    ll_p = complete_loglik_x(sim.x, sim.z, sim.wmu, sim.wsig, th_p, "independent")
    ll_e = complete_loglik_x(sim.x, sim.z, sim.wmu, sim.wsig, th_e, "independent")
    assert ll_e >= ll_p
    assert not np.allclose(th_p["mu"], th_e["mu"])       # the correction does something here


def test_m_step_rules_coincide_in_tied_mode(small_sim):
    s = small_sim
    stats = block_stats(s.x, s.x ** 2, s.z, 3)
    a = m_step(stats, s.wmu, s.wmu, 2, 2, "tied", "paper")
    b = m_step(stats, s.wmu, s.wmu, 2, 2, "tied", "ecm")
    for k in a:
        np.testing.assert_allclose(a[k], b[k])


# ------------------------------------------------------------- criteria (test 4)
def test_n_params_examples_of_the_paper():
    assert n_params(4, 5, 5, "tied") == 47           # Sect. 3.1
    assert n_params(4, 3, 3, "independent") == 31    # Sect. 3.1
    assert n_params(11, 6, 6, "tied") == 147         # Jester, Sect. 5.2.1
    assert n_params(11, 6, 6, "independent") == 152  # Jester, Sect. 5.2.1
    assert n_params(12, 5, 3, "independent") == 113  # Jester, Sect. 5.2.2
    assert n_params(4, 3, 3, "joint") == 3 + 8 + 24


def test_icl_bic_formula():
    n, p, G, Lmu, Lsig = 1000, 100, 3, 2, 3
    expected = -5000 - (G - 1) / 2 * np.log(n) - (Lmu + Lsig - 2) / 2 * np.log(p) \
        - G * (Lmu + Lsig) / 2 * np.log(n * p)
    assert icl_bic(-5000, n, p, G, Lmu, Lsig) == pytest.approx(expected)
