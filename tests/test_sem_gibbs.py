"""End-to-end behaviour of SEMGibbs."""

import numpy as np
import pytest

from pwcoclust import SEMGibbs, ari, simulate
from pwcoclust.model import block_stats

from conftest import SIM1

FAST = dict(n_burn=10, n_iter=30, n_final=10, n_init=2)


@pytest.fixture(scope="module")
def sim():
    return simulate(300, 60, seed=5, **SIM1)


def test_recovers_partitions_on_simulation_1(sim):
    fit = SEMGibbs(3, 2, 3, seed=0, **FAST).fit(sim.x)
    assert ari(sim.z, fit.z) > 0.95
    assert ari(sim.wmu, fit.wmu) > 0.95
    assert ari(sim.wsig, fit.wsig) > 0.95
    assert fit.n_params == 2 + 1 + 2 + 3 * 5
    assert np.isfinite(fit.icl) and fit.icl < fit.loglik


def test_trace_shapes(sim):
    fit = SEMGibbs(3, 2, 3, seed=0, **FAST).fit(sim.x)
    T = FAST["n_burn"] + FAST["n_iter"]
    assert fit.trace["mu"].shape == (T, 3, 2)
    assert fit.trace["sig2"].shape == (T, 3, 3)
    assert fit.trace["loglik"].shape == (T,)
    np.testing.assert_allclose(fit.theta["mu"], fit.trace["mu"][FAST["n_burn"]:].mean(axis=0))
    assert len(fit.init_logliks) == FAST["n_init"]


def test_same_seed_same_result(sim):
    a = SEMGibbs(3, 2, 3, seed=42, **FAST).fit(sim.x)
    b = SEMGibbs(3, 2, 3, seed=42, **FAST).fit(sim.x)
    np.testing.assert_array_equal(a.z, b.z)
    np.testing.assert_array_equal(a.wsig, b.wsig)
    assert a.loglik == b.loglik


@pytest.mark.parametrize("mode,sampler", [("independent", "pair"), ("joint", "pair"),
                                          ("joint", "alternate"), ("tied", None)])
def test_all_modes_run(sim, mode, sampler):
    L = 3 if mode == "tied" else 2
    fit = SEMGibbs(3, L, 3, mode=mode, col_sampler=sampler, seed=1, **FAST).fit(sim.x)
    assert ari(sim.z, fit.z) > 0.9
    if mode == "tied":
        np.testing.assert_array_equal(fit.wmu, fit.wsig)
    if mode == "joint":
        assert fit.theta["rho_joint"].shape == (2, 3)
        assert fit.theta["rho_joint"].sum() == pytest.approx(1.0)


@pytest.mark.parametrize("sampler", ["pair", "alternate"])
def test_joint_with_product_law_equals_independent(sim, sampler):
    """Plan test 5: with rho_joint = rho_mu (x) rho_sig, the joint SE-step is the independent one."""
    th_ind = {k: np.asarray(v, float) for k, v in sim.theta.items()}
    th_joint = dict(pi=th_ind["pi"], mu=th_ind["mu"], sig2=th_ind["sig2"],
                    rho_joint=np.outer(th_ind["rho_mu"], th_ind["rho_sig"]))
    ind = SEMGibbs(3, 2, 3, mode="independent", col_sampler=sampler)
    joint = SEMGibbs(3, 2, 3, mode="joint", col_sampler=sampler)
    x, x2 = sim.x, sim.x ** 2
    out_ind = ind._se_step(x, x2, sim.z, sim.wmu, sim.wsig, th_ind, np.random.default_rng(7), True)
    out_joint = joint._se_step(x, x2, sim.z, sim.wmu, sim.wsig, th_joint,
                               np.random.default_rng(7), True)
    for a, b in zip(out_ind[:3], out_joint[:3]):
        np.testing.assert_array_equal(a, b)


def test_joint_vote_never_creates_an_empty_combination():
    """Regression: separate votes on wmu and wsig could yield a cell with rho_joint^ = 0
    (log-likelihood -inf); the joint mode now votes on the couple. Seed 18 triggered the bug."""
    rho = np.array([[0.25, 0, 0], [0, 0.25, 0], [0, 0.25, 0.25]])
    mu = [[0.0, 0.15, 0.3], [0.1, 0.0, 0.2], [0.2, 0.3, 0.0]]
    sig2 = [[1.0, 1.2, 1.4], [1.3, 1.0, 1.2], [1.1, 1.4, 1.0]]
    for k in (16, 17, 18, 19):
        sim = simulate(60, 150, mu=mu, sig2=sig2, pi=[0.3, 0.3, 0.4], rho_joint=rho, seed=k)
        fit = SEMGibbs(3, 3, 3, mode="joint", n_burn=10, n_iter=40, n_final=20, n_init=1,
                       seed=k).fit(sim.x)
        assert np.all(fit.theta["rho_joint"][fit.wmu, fit.wsig] > 0)
        assert np.isfinite(fit.loglik) and np.isfinite(fit.icl)


def test_init_partition_and_true_start(sim):
    fit = SEMGibbs(3, 2, 3, seed=0, **FAST).fit(sim.x, init_partition=(sim.z, sim.wmu, sim.wsig))
    assert len(fit.init_logliks) == 1
    assert ari(sim.z, fit.z) > 0.95


def test_empty_cluster_guard_keeps_all_clusters():
    """Too many row clusters for the data: no cluster may be empty during the chain."""
    sim = simulate(60, 30, seed=3, **SIM1)
    fit = SEMGibbs(8, 2, 3, n_burn=5, n_iter=20, n_final=0, n_init=1, init="random",
                   seed=0).fit(sim.x)
    assert np.all(np.bincount(fit.z, minlength=8) > 0)
    stats = block_stats(sim.x, sim.x ** 2, fit.z, 8)
    assert np.all(stats.n > 0)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        SEMGibbs(3, 2, 3, mode="tied")
    with pytest.raises(ValueError):
        SEMGibbs(3, 2, 3, mode="unknown")
    with pytest.raises(ValueError):
        SEMGibbs(3, 2, 3, m_rule="other")


def test_extra_starts_add_chains_without_changing_the_default_ones(sim):
    base = SEMGibbs(3, 2, 3, seed=7, **FAST).fit(sim.x)
    truth = (sim.z, sim.wmu, sim.wsig)
    more = SEMGibbs(3, 2, 3, seed=7, **FAST).fit(sim.x, extra_starts=[truth])
    assert len(more.init_logliks) == FAST["n_init"] + 1
    np.testing.assert_allclose(more.init_logliks[:FAST["n_init"]], base.init_logliks)
    assert more.loglik >= base.loglik
    with pytest.raises(ValueError):
        SEMGibbs(3, 2, 3, seed=7, **FAST).fit(sim.x, init_partition=truth, extra_starts=[truth])
