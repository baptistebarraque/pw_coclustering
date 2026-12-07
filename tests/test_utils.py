import numpy as np

from pwcoclust import simulate
from pwcoclust.utils import (ensure_nonempty, exact_labels, match_labels, one_hot,
                             sample_categorical)

from conftest import SIM1


def test_one_hot():
    np.testing.assert_array_equal(one_hot(np.array([0, 2, 1]), 3),
                                  [[1, 0, 0], [0, 0, 1], [0, 1, 0]])


def test_sample_categorical_frequencies_and_zero_mass(rng):
    probs = np.array([0.0, 0.2, 0.0, 0.8])
    with np.errstate(divide="ignore"):
        logp = np.tile(np.log(probs), (200_000, 1))
    draws = sample_categorical(logp, rng)
    freq = np.bincount(draws, minlength=4) / draws.size
    assert freq[0] == 0 and freq[2] == 0
    np.testing.assert_allclose(freq, probs, atol=5e-3)


def test_match_labels_recovers_permutation(rng):
    ref = rng.integers(4, size=500)
    perm = np.array([2, 0, 3, 1])
    est = np.argsort(perm)[ref]          # est = perm^{-1}(ref)
    np.testing.assert_array_equal(match_labels(ref, est, 4, 4)[est], ref)


def test_match_labels_rectangular():
    ref = np.array([0, 0, 1, 1])
    est = np.array([2, 2, 0, 1])          # 3 estimated clusters for 2 true ones
    perm = match_labels(ref, est, 2, 3)
    assert sorted(perm) == [0, 1, 2]
    assert perm[2] == 0


def test_ensure_nonempty(rng):
    labels = ensure_nonempty(np.zeros(10, dtype=int), 3, rng)
    assert np.all(np.bincount(labels, minlength=3) > 0)


def test_exact_labels_sizes(rng):
    labels = exact_labels(1000, [0.3, 0.3, 0.4], rng)
    np.testing.assert_array_equal(np.bincount(labels), [300, 300, 400])
    labels = exact_labels(7, [0.5, 0.5], rng)          # remainder handled
    assert np.bincount(labels).sum() == 7


def test_simulate_exact_proportions():
    sim = simulate(1000, 100, seed=0, **SIM1)
    np.testing.assert_array_equal(np.bincount(sim.z), [300, 300, 400])
    np.testing.assert_array_equal(np.bincount(sim.wmu), [40, 60])
    np.testing.assert_array_equal(np.bincount(sim.wsig), [30, 30, 40])
    assert sim.x.shape == (1000, 100)


def test_simulate_joint_law():
    rho = np.array([[0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.25, 0.25]])
    sim = simulate(50, 400, mu=np.zeros((2, 3)), sig2=np.ones((2, 3)), pi=[0.5, 0.5],
                   rho_joint=rho, seed=0)
    table = np.zeros((3, 3))
    np.add.at(table, (sim.wmu, sim.wsig), 1)
    np.testing.assert_array_equal(table, 400 * rho)
    assert sim.mode == "joint"
